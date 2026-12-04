"""SLAI v2.4 system/load benchmark with real commercial API comparisons.

Run from the SLAI repository root::

    python -m src.full_system_benchmark doctor
    python -m src.full_system_benchmark run --use-apis

This is a bounded, reproducible stress harness. Increasing explicit load limits
tests larger capacities; the tool never declares a universal 'absolute maximum'
from one machine or fabricates scores for disabled/unreachable providers.
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import csv
import hashlib
import json
import multiprocessing
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from .full_system_benchmark_adapters import (
    PROVIDERS, CommandBackend, HttpBackend, Reply, load_environment,
    discover_models, native_call, provider_config, safe_error,
)
from .full_system_benchmark_cases import SCHEMA, Case, default_cases, load_cases, score


VERSION = "1.0.0"
REPORT_SCHEMA = "slai.full_system_benchmark.results.v1"
ROOT = Path(__file__).resolve().parent.parent


def parse_levels(value: str, *, ceiling: int = 16) -> list[int]:
    try:
        levels = [int(piece.strip()) for piece in value.split(",")]
    except ValueError as exc:
        raise ValueError("Concurrency levels must be comma-separated integers") from exc
    if not levels or any(level < 1 or level > ceiling for level in levels):
        raise ValueError(f"Concurrency levels must be between 1 and {ceiling}")
    if sorted(set(levels)) != levels:
        raise ValueError("Concurrency levels must increase without duplicates")
    return levels


def parse_models(specs: list[str]) -> dict[str, str]:
    models: dict[str, str] = {}
    for item in specs:
        if "=" not in item:
            raise ValueError("--api-model must look like provider=model-id")
        provider, model = (chunk.strip() for chunk in item.split("=", 1))
        if provider not in PROVIDERS or not model:
            raise ValueError(f"Unsupported provider/model selection: {item}")
        models[provider] = model
    return models


def json_response(obj: Mapping[str, Any]) -> str:
    return json.dumps(dict(obj), ensure_ascii=False, sort_keys=True)


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _git(args: list[str]) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "logical_cpus": os.cpu_count(),
        "architecture": platform.machine(),
        "total_ram_mb": None,
    }
    try:
        import psutil
        info["total_ram_mb"] = round(psutil.virtual_memory().total / (1024 * 1024))
    except (ImportError, OSError):
        pass
    return info


def _percentile(samples: list[float], fraction: float) -> float | None:
    if not samples:
        return None
    data = sorted(samples)
    position = max(0, min(len(data) - 1, int(len(data) * fraction + 0.9999999) - 1))
    return round(data[position], 3)


def _metrics(records: list[dict[str, Any]], duration_s: float) -> dict[str, Any]:
    good = [row for row in records if row["ok"]]
    latencies = [float(row["latency_ms"]) for row in good]
    scored = [row["score"] for row in records if row["phase"] == "quality" and row["score"] is not None and row["ok"]]
    qualified = [row for row in records if row["phase"] == "quality" and row["score"] is not None]
    agent_counts: Counter[str] = Counter()
    for row in good:
        agents = row.get("metadata", {}).get("agents", [])
        if isinstance(agents, list):
            agent_counts.update(str(agent) for agent in set(agents) if isinstance(agent, str))
    # Errors on objective quality questions count against accuracy. Manual
    # tasks never contribute to the accuracy denominator.
    return {
        "requests": len(records),
        "successful": len(good),
        "errors": len(records) - len(good),
        "success_rate": round(len(good) / len(records), 4) if records else None,
        "elapsed_seconds": round(duration_s, 4),
        "throughput_requests_per_second": round(len(records) / duration_s, 3) if duration_s > 0 else None,
        "latency_p50_ms": _percentile(latencies, 0.5),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "latency_p99_ms": _percentile(latencies, 0.99),
        "objective_scored": len(qualified),
        "objective_accuracy": round(sum(float(v) for v in scored) / len(qualified), 4) if qualified else None,
        "input_tokens_reported": sum(row.get("usage_input") or 0 for row in records),
        "output_tokens_reported": sum(row.get("usage_output") or 0 for row in records),
        "requests_with_token_usage": sum(row.get("usage_input") is not None for row in records),
        "participating_agent_request_counts": dict(sorted(agent_counts.items())),
    }


class ResourceMonitor:
    """Best-effort process-tree memory guard for bounded local test stages."""

    def __init__(self, limit_mb: int, period: float = 0.2) -> None:
        self.limit_mb = limit_mb
        self.period = period
        self.peak_mb = 0.0
        self.exceeded = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.limit_mb <= 0:
            return
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("psutil is required for --max-memory-mb") from exc

        def sample() -> None:
            parent = psutil.Process()
            while not self._stop.is_set():
                total = 0
                try:
                    processes = [parent, *parent.children(recursive=True)]
                    for process in processes:
                        try:
                            total += process.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                self.peak_mb = max(self.peak_mb, total / (1024 * 1024))
                if self.peak_mb > self.limit_mb:
                    self.exceeded = True
                    self._stop.set()
                    break
                self._stop.wait(self.period)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


class Evidence:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=False)
        self._file = (directory / "responses.jsonl").open("w", encoding="utf-8", buffering=1)
        self.records: list[dict[str, Any]] = []

    def add(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def close(self) -> None:
        self._file.close()


def _record(backend: str, phase: str, level: int, case: Case, reply: Reply,
            latency_ms: float, index: int) -> dict[str, Any]:
    grading = score(case, reply.text) if reply.error is None else {"status": "error", "score": 0.0 if case.kind != "manual" else None}
    return {
        "backend": backend, "phase": phase, "concurrency": level,
        "index": index, "case_id": case.id, "category": case.category,
        "ok": reply.error is None, "error": reply.error,
        "latency_ms": round(latency_ms, 3), "text": reply.text,
        "score": grading["score"], "scoring_status": grading["status"],
        "usage_input": reply.usage_input, "usage_output": reply.usage_output,
        "metadata": reply.metadata,
    }


def _thread_call(backend: HttpBackend | CommandBackend, case: Case) -> tuple[Reply, float]:
    started = time.perf_counter()
    try:
        reply = backend.call(case.prompt)
    except Exception as exc:
        reply = Reply(error="unhandled_adapter_error: " + safe_error(exc, [getattr(backend, "key", "")]))
    return reply, (time.perf_counter() - started) * 1000


def _run_threads(backend: HttpBackend | CommandBackend, items: list[Case], *,
                 phase: str, level: int, deadline: float, timeout: float,
                 monitor: ResourceMonitor) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    output = []
    # Do not enqueue an unbounded number of billable requests when a low
    # concurrency target is selected. Each wave contains at most `level` jobs.
    with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
        for offset in range(0, len(items), level):
            if monitor.exceeded or time.monotonic() >= deadline:
                break
            futures = [pool.submit(_thread_call, backend, case) for case in items[offset:offset + level]]
            for subindex, (case, future) in enumerate(zip(items[offset:offset + level], futures)):
                remaining = min(timeout + 2, max(0.01, deadline - time.monotonic()))
                try:
                    reply, elapsed = future.result(timeout=remaining)
                except concurrent.futures.TimeoutError:
                    reply, elapsed = Reply(error="request_timeout"), timeout * 1000
                except Exception as exc:
                    reply, elapsed = Reply(error=f"worker_exception: {type(exc).__name__}"), 0.0
                output.append(_record(backend.name, phase, level, case, reply, elapsed, offset + subindex))
            if monitor.exceeded or time.monotonic() >= deadline:
                break
    return output, time.perf_counter() - started


def _run_native(items: list[Case], *, phase: str, level: int, deadline: float,
                timeout: float, settings: dict[str, Any], monitor: ResourceMonitor) -> tuple[list[dict[str, Any]], float]:
    # Spawn is portable on Windows and prevents unsafe inherited model state.
    started = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    pool = ctx.Pool(processes=level)
    output = []
    interrupted = False
    try:
        # Exclude startup from the main timed cohort. Each worker owns its own
        # SLAI-LM session; case history is not guaranteed independent.
        warms = [pool.apply_async(native_call, ((items[0].prompt, settings),)) for _ in range(level)]
        for warm in warms:
            result = warm.get(timeout=timeout + 30)
            if result.get("error"):
                raise RuntimeError("Native SLAI initialization/warmup failed: " + result["error"])
        jobs = [(case, time.perf_counter(), pool.apply_async(native_call, ((case.prompt, settings),))) for case in items]
        for index, (case, submitted, async_result) in enumerate(jobs):
            try:
                result = async_result.get(timeout=min(timeout, max(0.01, deadline - time.monotonic())))
                reply = Reply(**result)
                elapsed_ms = (time.perf_counter() - submitted) * 1000
            except multiprocessing.TimeoutError:
                reply, elapsed_ms = Reply(error="native_worker_timeout"), timeout * 1000
                interrupted = True
            output.append(_record("slai-native", phase, level, case, reply, elapsed_ms, index))
            if interrupted or monitor.exceeded or time.monotonic() >= deadline:
                interrupted = True
                break
        if interrupted:
            pool.terminate()
        else:
            pool.close()
        pool.join()
    except Exception:
        pool.terminate()
        pool.join()
        raise
    return output, time.perf_counter() - started


def _system_checks(python_executable: str, timeout: float = 120) -> dict[str, Any]:
    """Actual configured foundation gate, reported separately from AI quality."""
    result: dict[str, Any] = {"foundation": None, "agent_module_imports": []}
    try:
        child = subprocess.run(
            [python_executable, "-m", "src.benchmarks", "--no-enforce"],
            cwd=ROOT, capture_output=True, text=True, timeout=timeout,
        )
        result["foundation"] = json.loads(child.stdout) if child.returncode == 0 else {
            "error": child.stderr[-300:], "returncode": child.returncode,
        }
    except Exception as exc:
        result["foundation"] = {"error": f"{type(exc).__name__}: {exc}"}

    for path in sorted((ROOT / "src/agents").glob("*_agent.py")):
        if path.stem == "base_agent":
            continue
        module = "src.agents." + path.stem
        try:
            child = subprocess.run(
                [python_executable, "-c", "import importlib,sys; importlib.import_module(sys.argv[1])", module],
                cwd=ROOT, capture_output=True, text=True, timeout=min(timeout, 15),
            )
            status = "pass" if child.returncode == 0 else "fail"
            detail = child.stderr.strip().splitlines()[-1] if child.stderr.strip() else None
        except subprocess.TimeoutExpired:
            status, detail = "timeout", "15s import timeout"
        entry = {"module": module, "status": status, "error": detail if status != "pass" else None}
        if status == "pass" and detail:
            entry["warning"] = detail
        result["agent_module_imports"].append(entry)
    return result


def _summary_for_backend(rows: list[dict[str, Any]], timings: dict[tuple[str, int], float]) -> dict[str, Any]:
    backend_name = rows[0]["backend"] if rows else "unknown"
    quality = [row for row in rows if row["phase"] == "quality"]
    levels = {}
    for level in sorted({row["concurrency"] for row in rows if row["phase"] == "stress"}):
        subset = [row for row in rows if row["phase"] == "stress" and row["concurrency"] == level]
        levels[str(level)] = _metrics(subset, timings.get(("stress", level), 0.0))
    return {
        "backend": backend_name,
        "quality": _metrics(quality, timings.get(("quality", 1), 0.0)),
        "stress": levels,
    }


def _report_sldc(output: Path, manifest: dict[str, Any], summaries: list[dict[str, Any]]) -> None:
    from src.utils import sldc

    blocks = [
        sldc.make_block("heading", "SLAI v2.4 — Full-system stress and API comparison", attributes={"level": 1}),
        sldc.make_block("paragraph", f"Run ID: {manifest['run_id']} | Git revision: {manifest.get('commit') or 'unknown'}"),
        sldc.make_block("paragraph", "Measured results only. A missing or blocked model receives no synthetic score. API comparisons are text-only, while SLAI may use configured local agents."),
        sldc.make_block("heading", "Quality and stress summary", attributes={"level": 2}),
    ]
    table = [["Backend", "Objective accuracy", "Scored / requests", "Stress p95 (ms)", "Requests / second (peak)"]]
    for item in summaries:
        q = item["quality"]
        stress = list(item["stress"].values())
        p95 = max((v["latency_p95_ms"] for v in stress if v["latency_p95_ms"] is not None), default=None)
        peak = max((v["throughput_requests_per_second"] for v in stress if v["throughput_requests_per_second"] is not None), default=None)
        table.append([
            item["backend"],
            "unscored" if q["objective_accuracy"] is None else f"{q['objective_accuracy']:.1%}",
            f"{q['objective_scored']} / {q['requests']}",
            "n/a" if p95 is None else f"{p95:.1f}",
            "n/a" if peak is None else f"{peak:.2f}",
        ])
    blocks.append(sldc.make_table(table, header_rows=1))
    blocks.append(sldc.make_block("heading", "Method and limitations", attributes={"level": 2}))
    for sentence in (
        "Quality: the same seeded cases are run once against every selected backend; only exact, numeric, and JSON tasks receive automatic scores.",
        "Stress: bounded, fixed-request concurrency ramps; reported throughput is for completed requests, including failures. Native mode runs each concurrency level in separate SLAI-LM worker processes.",
        "Manual programming, writing and safety cases remain unscored pending blind expert review.",
        "API credentials, prices, and hidden provider system prompts are never exported. No per-token monetary cost is asserted without authoritative price data.",
        "Native SLAI-LM is stateful and may persist memory. A direct comparison with stateless API calls is an end-to-end system comparison, not an intrinsic language-model ranking.",
        "This report does not prove global absolute capacity; hardware, checkpoint, external services, throttling and workload mix affect every result.",
        "Raw outputs and per-request latencies are saved separately to responses.jsonl; machine-readable aggregates and environment facts are in results.json.",
    ):
        blocks.append(sldc.make_block("paragraph", sentence))
    if manifest.get("aborted_reason"):
        blocks.append(sldc.make_block("paragraph", "RUN INCOMPLETE: " + manifest["aborted_reason"]))
    package = sldc.new_package("SLAI v2.4 system benchmark", blocks, metadata={
        "subject": "Full system load and commercial API comparison",
        "keywords": ["SLAI", "v2.4", "benchmark", "API"],
    })
    target = output / "benchmark_report.sldc"
    sldc.write_package(target, package, overwrite=False)
    assert sldc.read_package(target).document == package.document


def _write_outputs(output: Path, manifest: dict[str, Any], summaries: list[dict[str, Any]], records: list[dict[str, Any]]) -> None:
    (output / "results.json").write_text(json.dumps({"manifest": manifest, "summaries": summaries}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["backend", "phase", "concurrency", "requests", "success_rate", "objective_accuracy", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "throughput_requests_per_second"])
        for item in summaries:
            for phase, level, metrics in [("quality", 1, item["quality"]), *[("stress", int(level), stats) for level, stats in item["stress"].items()]]:
                writer.writerow([item["backend"], phase, level, metrics["requests"], metrics["success_rate"], metrics["objective_accuracy"], metrics["latency_p50_ms"], metrics["latency_p95_ms"], metrics["latency_p99_ms"], metrics["throughput_requests_per_second"]])
    _report_sldc(output, manifest, summaries)


def _resolve_backend(args: argparse.Namespace, env: dict[str, str]) -> HttpBackend | CommandBackend | None:
    if args.slai_mode == "native":
        from slailm import resolve_checkpoint
        # Validate checkpoint before issuing paid requests or starting workers.
        resolved = resolve_checkpoint(args.checkpoint)
        args.checkpoint = str(resolved)
        return None
    if args.slai_mode == "http":
        if not args.slai_url:
            raise ValueError("--slai-url is required with --slai-mode http")
        return HttpBackend(provider="slai-http", model=args.slai_model, key=env.get("SLAI_BENCHMARK_API_KEY", ""),
                           url=args.slai_url, timeout=args.request_timeout, token_limit=args.max_output_tokens)
    if not args.slai_command:
        raise ValueError("--slai-command is required with --slai-mode command")
    argv = json.loads(args.slai_command)
    if not isinstance(argv, list):
        raise ValueError("--slai-command must decode to a JSON array")
    return CommandBackend(argv, timeout=args.request_timeout, token_limit=args.max_output_tokens)


def run(args: argparse.Namespace) -> int:
    if args.max_output_tokens < 1 or args.max_output_tokens > 8192:
        raise ValueError("--max-output-tokens must be between 1 and 8192")
    if not 1 <= args.requests_per_level <= 500 or not 1 <= args.api_requests_per_level <= 100:
        raise ValueError("Requests per level exceed configured safe bounds")
    if not 1 <= args.max_duration_seconds <= 86400 or not 1 <= args.request_timeout <= 300:
        raise ValueError("Runtime limits must be positive and bounded")
    if not 1 <= args.max_api_requests_per_model <= 10000:
        raise ValueError("API request limit must be 1..10000")
    if not 0 < args.abort_error_rate <= 1:
        raise ValueError("--abort-error-rate must be >0 and <=1")
    if args.max_memory_mb < 0:
        raise ValueError("--max-memory-mb cannot be negative")

    local_levels = parse_levels(args.local_levels)
    api_levels = parse_levels(args.api_levels)
    cases = load_cases(args.cases, limit=args.case_limit)
    env = load_environment(ROOT, Path(args.env_file).resolve() if args.env_file else None)
    model_selections = parse_models(args.api_model)
    selected = provider_config(env, model_selections)
    enabled_apis = [item for item in selected if item["ready"]] if args.use_apis else []
    if args.use_apis and not enabled_apis:
        raise ValueError("No providers have both a key and model ID. Run 'doctor', then set PROVIDER_MODEL or --api-model provider=id.")
    projected_calls = len(cases) + len(api_levels) * args.api_requests_per_level
    if enabled_apis and projected_calls > args.max_api_requests_per_model:
        raise ValueError(f"API plan requires {projected_calls} calls per model but cap is {args.max_api_requests_per_model}; reduce cases/levels or explicitly raise cap")
    slai_backend = _resolve_backend(args, env)

    output = Path(args.output_dir).resolve() if args.output_dir else ROOT / "benchmark_runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing benchmark output: {output}")
    evidence = Evidence(output)
    seed = int(args.seed)
    rng = random.Random(seed)
    deadline = time.monotonic() + args.max_duration_seconds
    manifest: dict[str, Any] = {
        "schema": REPORT_SCHEMA, "version": VERSION, "run_id": str(uuid.uuid4()), "started_utc": _now(),
        "branch": _git(["branch", "--show-current"]), "commit": _git(["rev-parse", "HEAD"]),
        "python": sys.version.split()[0], "platform": sys.platform, "seed": seed,
        "hardware": _hardware(), "native_device": args.device if args.slai_mode == "native" else None,
        "case_count": len(cases), "cases_sha256": hashlib.sha256(json.dumps([case.to_dict() for case in cases], sort_keys=True).encode("utf-8")).hexdigest(),
        "slai_mode": args.slai_mode, "local_levels": local_levels, "api_levels": api_levels,
        "api_providers": [{"provider": p["provider"], "model": p["model"]} for p in enabled_apis],
        "api_authorized": bool(args.use_apis), "api_call_cap_per_model": args.max_api_requests_per_model,
        "max_output_tokens": args.max_output_tokens, "timeout_seconds": args.request_timeout,
        "max_duration_seconds": args.max_duration_seconds, "max_memory_mb": args.max_memory_mb,
        "system_checks": None, "aborted_reason": None,
    }
    summaries: list[dict[str, Any]] = []
    try:
        if args.system_checks:
            print("System checks: foundation budgets and agent imports", flush=True)
            manifest["system_checks"] = _system_checks(sys.executable)

        backends: list[tuple[str, HttpBackend | CommandBackend | None, list[int], int]] = [
            ("slai-native" if slai_backend is None else slai_backend.name,
             slai_backend, local_levels, args.requests_per_level)
        ]
        for item in enabled_apis:
            name = str(item["provider"])
            contract = PROVIDERS[name]
            key = next((env.get(k, "") for k in contract["keys"] if env.get(k, "")), "")
            adapter = HttpBackend(provider=name, model=str(item["model"]), key=key,
                                  timeout=args.request_timeout, token_limit=args.max_output_tokens)
            backends.append((adapter.name, adapter, api_levels, args.api_requests_per_level))

        for backend_name, adapter, levels, samples in backends:
            print(f"Benchmarking {backend_name} ({len(cases)} quality cases; stress levels {levels})", flush=True)
            rows: list[dict[str, Any]] = []
            timings: dict[tuple[str, int], float] = {}
            phases = [("quality", 1, list(cases))]
            for level in levels:
                picks = [cases[(index + seed) % len(cases)] for index in range(samples)]
                rng.shuffle(picks)
                phases.append(("stress", level, picks))

            for phase, level, items in phases:
                if time.monotonic() >= deadline:
                    manifest["aborted_reason"] = "global_run_deadline_exceeded"
                    break
                print(f"  {phase}: concurrency={level}, planned_requests={len(items)}", flush=True)
                monitor = ResourceMonitor(args.max_memory_mb)
                monitor.start()
                try:
                    if adapter is None:
                        batch, elapsed = _run_native(
                            items, phase=phase, level=level, deadline=deadline,
                            timeout=args.request_timeout,
                            settings={"checkpoint": args.checkpoint, "device": args.device, "max_output_tokens": args.max_output_tokens},
                            monitor=monitor,
                        )
                    else:
                        batch, elapsed = _run_threads(adapter, items, phase=phase, level=level,
                                                      deadline=deadline, timeout=args.request_timeout,
                                                      monitor=monitor)
                finally:
                    monitor.stop()
                for entry in batch:
                    evidence.add(entry)
                    rows.append(entry)
                timings[(phase, level)] = elapsed
                successes = sum(record["ok"] for record in batch)
                print(f"    completed={len(batch)}, successful={successes}, elapsed={elapsed:.2f}s", flush=True)
                if len(batch) < len(items):
                    manifest["aborted_reason"] = f"stage_incomplete_at_{backend_name}_{phase}_level_{level}"
                    break
                if monitor.exceeded:
                    manifest["aborted_reason"] = f"memory_guard_exceeded: {monitor.peak_mb:.0f}MiB > {args.max_memory_mb}MiB"
                    break
                if phase == "stress":
                    bad = sum(not row["ok"] for row in batch)
                    if batch and bad / len(batch) >= args.abort_error_rate:
                        manifest["aborted_reason"] = f"saturation_error_rate_at_{backend_name}_level_{level}"
                        break
            if rows:
                summaries.append(_summary_for_backend(rows, timings))
            if manifest["aborted_reason"]:
                break
    except (KeyboardInterrupt, Exception) as exc:
        manifest["aborted_reason"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        print("Benchmark stopped: " + manifest["aborted_reason"], file=sys.stderr)
    finally:
        evidence.close()
        manifest["finished_utc"] = _now()
        _write_outputs(output, manifest, summaries, evidence.records)
    print("Report:", output / "benchmark_report.sldc", flush=True)
    print("Raw results:", output / "responses.jsonl", flush=True)
    print("Summary:", output / "results.json", flush=True)
    return 2 if manifest["aborted_reason"] else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Full SLAI v2.4 stress runner and real LLM API comparison")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Check configured API keys and model IDs without making paid calls")
    doctor.add_argument("--env-file", help="Optional additional .env path")
    doctor.add_argument("--api-model", action="append", default=[], metavar="PROVIDER=MODEL")
    discover = sub.add_parser("discover-models", help="List IDs via read-only provider catalog APIs; makes no inference calls")
    discover.add_argument("--env-file", help="Optional additional .env path")
    discover.add_argument("--provider", action="append", choices=sorted(PROVIDERS), help="Select providers (default: all configured)")
    discover.add_argument("--limit", type=int, default=25, help="Maximum IDs printed per provider (1..200)")
    export = sub.add_parser("export-cases", help="Write the versioned built-in evaluation dataset")
    export.add_argument("path")
    benchmark = sub.add_parser("run", help="Run system quality and load tests; export JSON/CSV/SLDC")
    benchmark.add_argument("--slai-mode", choices=("native", "http", "command"), default="native")
    benchmark.add_argument("--checkpoint", help="LANTRA checkpoint for native SLAI-LM")
    benchmark.add_argument("--device", default="cpu", help="Native LANTRA execution device (default: cpu)")
    benchmark.add_argument("--slai-url", help="OpenAI-compatible SLAI HTTP chat-completion endpoint")
    benchmark.add_argument("--slai-model", default="slai", help="Model identifier for SLAI HTTP endpoint")
    benchmark.add_argument("--slai-command", help='JSON argv accepting JSON stdin and producing JSON {"text":...}')
    benchmark.add_argument("--cases", help="JSON cases file exported with export-cases")
    benchmark.add_argument("--case-limit", type=int, default=None)
    benchmark.add_argument("--output-dir", help="New directory for this run; existing paths are never overwritten")
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--local-levels", default="1,2", help="Local SLAI concurrency ramp, e.g. 1,2,4,8")
    benchmark.add_argument("--api-levels", default="1,2", help="Paid API concurrency ramp, e.g. 1,2")
    benchmark.add_argument("--requests-per-level", type=int, default=12)
    benchmark.add_argument("--api-requests-per-level", type=int, default=6)
    benchmark.add_argument("--use-apis", action="store_true", help="Explicitly authorize billable model requests")
    benchmark.add_argument("--api-model", action="append", default=[], metavar="PROVIDER=MODEL")
    benchmark.add_argument("--max-api-requests-per-model", type=int, default=36)
    benchmark.add_argument("--env-file", help="Optional additional .env path; process environment has priority")
    benchmark.add_argument("--max-output-tokens", type=int, default=192)
    benchmark.add_argument("--request-timeout", type=float, default=60)
    benchmark.add_argument("--max-duration-seconds", type=int, default=900)
    benchmark.add_argument("--max-memory-mb", type=int, default=8192, help="Best-effort process-tree RSS circuit breaker")
    benchmark.add_argument("--abort-error-rate", type=float, default=0.5)
    benchmark.add_argument("--no-system-checks", dest="system_checks", action="store_false")
    benchmark.set_defaults(system_checks=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            env = load_environment(ROOT, Path(args.env_file).resolve() if args.env_file else None)
            configurations = provider_config(env, parse_models(args.api_model))
            print(json.dumps({"version": VERSION, "branch": _git(["branch", "--show-current"]),
                              "providers": configurations, "network_called": False}, indent=2))
            return 0
        if args.command == "discover-models":
            env = load_environment(ROOT, Path(args.env_file).resolve() if args.env_file else None)
            providers = args.provider or list(PROVIDERS)
            listings = []
            for name in dict.fromkeys(providers):
                key = next((env.get(k, "").strip() for k in PROVIDERS[name]["keys"] if env.get(k, "").strip()), "")
                listings.append(discover_models(name, key, limit=args.limit))
            print(json.dumps({"providers": listings, "inference_requests": 0}, indent=2))
            return 0 if all("error" not in listing for listing in listings) else 1
        if args.command == "export-cases":
            destination = Path(args.path)
            if destination.exists():
                raise FileExistsError("Refusing to overwrite existing case file")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps({"schema": SCHEMA, "cases": [case.to_dict() for case in default_cases()]}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(destination)
            return 0
        return run(args)
    except (ValueError, FileNotFoundError, FileExistsError, ImportError) as exc:
        print(f"Benchmark configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

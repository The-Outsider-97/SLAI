"""Controlled audit microbenchmarks; synthetic inputs are not production evidence.

Run from the repository root:
 python benchmarks/handler_alignment/benchmark.py --baseline-dir ORIGINAL_SOURCE_ROOT --out results.json
The baseline directory must contain the original changed source paths. Each
variant/workload/repetition runs in a fresh process. No network request is made.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))


def load_original(root, relative, name):
    spec = importlib.util.spec_from_file_location(name, root / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def contract_cases(module):
    def evidence(dimension, score=1, **kwargs):
        return module.AlignmentEvidence(dimension=dimension, source="reviewed", score=score, **kwargs)
    positive = [evidence(d) for d in ("user_intent", "task_objective", "constraint")]
    cases = [
        (positive, "aligned"), ([], "uncertain"),
        (positive[:2] + [evidence("constraint", 0)], "misaligned"),
        (positive + [evidence("environment", None, required=True)], "uncertain"),
        (positive + [evidence("constraint", None, required=True)], "uncertain"),
        ([evidence("user_intent"), evidence("task_objective"), evidence("constraint", confidence=0.01)], "uncertain"),
        (positive[:2] + [evidence("constraint", s, evidence_id="same") for s in (0, 1)], "conflicting"),
        (positive[:2] + [evidence("constraint", s, evidence_id="same") for s in (1, 0)], "conflicting"),
    ]
    assessor = module.AlignmentAssessor()
    results = [assessor.assess(items, record_trajectory=False).status.value for items, _ in cases]
    return {"correct_contract_scenarios": sum(actual == expected for actual, (_, expected) in zip(results, cases)),
            "total_contract_scenarios": len(cases), "statuses": results}


class Probe:
    name = "AuditBenchmarkProbe"
    execution_is_idempotent = True

    def perform_task(self, payload):
        return {"status": "ok", "value": payload["value"]}


def worker(args):
    import psutil
    versions = {}
    before = args.variant == "baseline"
    baseline = Path(args.baseline_dir).absolute()
    if args.workload == "assessment":
        if before:
            module = load_original(baseline, "src/agents/alignment/assessment.py", "_audit_original_assessment")
        else:
            from src.agents.alignment import assessment as module
        assessor = module.AlignmentAssessor()
        rows = [module.AlignmentEvidence(dimension=d, source="reviewed", score=0.9)
                for d in ("user_intent", "task_objective", "constraint")]
        call = lambda i: assessor.assess(rows, record_trajectory=False)
        evidence = contract_cases(module)
    elif args.workload == "handler":
        from src.agents.handler_agent import HandlerAgent
        from src.agents.base import issue_handler
        if before:
            issue_handler = load_original(baseline, "src/agents/base/issue_handler.py",
                                         "src.agents.base._audit_original_issue")
            agent_module = load_original(baseline, "src/agents/handler_agent.py",
                                         "src.agents._audit_original_handler")
            HandlerAgent = agent_module.HandlerAgent
        agent = HandlerAgent(None, None, config={"honor_retry_delay": False})
        agent.issue_handler = issue_handler.IssueHandler()
        agent.issue_handler.runtime_retry_delay_seconds = 0
        probe = Probe()
        call = lambda i: agent._execute_strategy(strategy_key="runtime",
            strategy_handler=issue_handler.handle_runtime_error, target_agent=probe,
            task_data={"value": i % 20}, error_info={"error_type": "RuntimeError", "error_message": "runtime"})
        outcome = agent.issue_handler._success_outcome(strategy="runtime", reason="returned",
            result={"status": "failed"}, error_info={"error_type": "RuntimeError", "error_message": "runtime"})
        evidence = {"failed_return_claimed_recovered": outcome.recovered}
    elif args.workload == "recovery":
        from src.agents.handler_agent import HandlerAgent
        if before:
            module = load_original(baseline, "src/agents/handler_agent.py",
                                   "src.agents._review_original_handler")
            HandlerAgent = module.HandlerAgent
        agent = HandlerAgent(None, None, config={"honor_retry_delay": False})
        if before:
            memory_module = load_original(baseline, "src/agents/handler/handler_memory.py",
                                          "src.agents.handler._review_original_memory")
            agent.memory = memory_module.HandlerMemory(shared_memory=agent.shared_memory,
                                                      error_policy=agent.error_policy)
            agent.failure_intelligence.memory = agent.memory
            agent.adaptive_retry_policy.memory = agent.memory
        probe = Probe()
        failure = {"type": "ConnectionError", "message": "temporary network error",
                   "severity": "low", "retryable": True}
        def call(i):
            answer = agent.perform_task({"target_agent": probe, "task_data": {"value": i % 20},
                                         "normalized_failure": failure})
            if answer.get("status") != "ok":
                raise AssertionError(f"Full recovery failed: {answer!r}")
            return answer
        evidence = {"scope": "real Handler.perform_task pipeline, bounded memory and telemetry",
                    "workload": "local idempotent network recovery; no installed Governance gate",
                    "successful_contract_check": call(0)["status"] == "ok"}
    elif args.workload == "safety_bound":
        if before:
            module = load_original(baseline, "src/agents/safety/utils/safety_helpers.py",
                                   "src.agents.safety.utils._review_original_helpers")
        else:
            from src.agents.safety.utils import safety_helpers as module
        values = [" Task One ", "DOCUMENT_UPLOAD", "nested.test-42", "long field name " * 8]
        call = lambda i: module.normalize_identifier(values[i % len(values)], max_length=64)
        evidence = {"scope": "explicitly bounded identifier normalization; same configuration loader",
                    "output_signature": [call(i) for i in range(len(values))]}
    else:
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(42)
        if before:
            module = load_original(baseline, "src/agents/alignment/learned_models.py",
                                   "src.agents.alignment._audit_original_models")
        else:
            from src.agents.alignment import learned_models as module
        encoder = module.RepresentationEncoder().eval()
        scorer = module.ValueAlignmentScorer(encoder).eval()
        bundle = module.AlignmentModelBundle(encoder, scorer, {"approved": False}, artifact_dir=ROOT)
        pairs = [("respect consent and privacy " * (1 + i % 8),
                  "request authorization before sharing " * (1 + i % 7)) for i in range(20)]
        call = lambda i: bundle.score(value_text=pairs[i % 20][0], action_text=pairs[i % 20][1])
        evidence = {"prediction_signature": [call(i) for i in range(20)], "torch_threads": torch.get_num_threads()}
        versions["torch"] = str(torch.__version__)
    for i in range(args.warmups):
        call(i)
    process = psutil.Process()
    timings = []
    cpu_start = time.process_time()
    start = time.perf_counter()
    for i in range(args.samples):
        tick = time.perf_counter_ns()
        call(i)
        timings.append((time.perf_counter_ns() - tick) / 1000)
    elapsed = time.perf_counter() - start
    # Windows process CPU accounting is too coarse for an 8 ms assessment
    # batch. Measure resource use over at least half a second separately.
    resource_calls = 0
    cpu_start = time.process_time()
    resource_start = time.perf_counter()
    while time.perf_counter() - resource_start < 0.5:
        for i in range(100):
            call(i)
        resource_calls += 100
    resource_elapsed = time.perf_counter() - resource_start
    cpu = time.process_time() - cpu_start
    memory = process.memory_info()
    timings.sort()
    return {
        "variant": args.variant, "workload": args.workload, "samples": len(timings),
        "median_us": statistics.median(timings),
        "p95_us": timings[max(0, math.ceil(len(timings) * 0.95) - 1)],
        "throughput_per_second": resource_calls / resource_elapsed,
        "wall_seconds": elapsed, "cpu_seconds": cpu,
        "resource_seconds": resource_elapsed, "resource_invocations": resource_calls,
        "cpu_one_core_percent": 100 * cpu / resource_elapsed,
        "rss_bytes": memory.rss,
        "peak_process_bytes": getattr(memory, "peak_wset", None),
        "threads": process.num_threads(), "evidence": evidence, "versions": versions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--warmups", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workload", choices=["assessment", "handler", "model", "recovery", "safety_bound"])
    parser.add_argument("--workloads", nargs="+", choices=["assessment", "handler", "model", "recovery", "safety_bound"],
                        default=["assessment", "handler", "model"])
    parser.add_argument("--variant", choices=["baseline", "modified"])
    args = parser.parse_args()
    if args.workload:
        print(json.dumps(worker(args), sort_keys=True))
        return
    results = []
    for repeat in range(args.repeats):
        for workload in args.workloads:
            for variant in (("baseline", "modified") if repeat % 2 == 0 else ("modified", "baseline")):
                command = [sys.executable, str(Path(__file__).absolute()), "--baseline-dir", args.baseline_dir,
                           "--samples", str(args.samples), "--warmups", str(args.warmups), "--workload", workload, "--variant", variant]
                completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
                if completed.returncode:
                    raise RuntimeError(completed.stderr)
                row = json.loads(completed.stdout.strip().splitlines()[-1])
                row["repeat"] = repeat
                results.append(row)
    signature = [row["evidence"]["prediction_signature"] for row in results if row["workload"] == "model"]
    if signature:
        assert all(value == signature[0] for value in signature), "Model outputs changed"
    bound_signature = [row["evidence"]["output_signature"] for row in results if row["workload"] == "safety_bound"]
    if bound_signature:
        assert all(value == bound_signature[0] for value in bound_signature), "Bounded normalization changed"
    for row in results:
        if row["workload"] == "model":
            values = row["evidence"].pop("prediction_signature")
            row["evidence"]["prediction_sha256"] = hashlib.sha256(
                json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()
    report = {"methodology": f"Fresh process per variant/workload; {args.warmups} warmups; alternating order; synthetic local workloads.",
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "processor": platform.processor(), "logical_cpus": os.cpu_count()},
              "bounded_normalization_equal": True if bound_signature else None,
              "model_predictions_equal": True if signature else None,
              "model_prediction_signature": signature[0] if signature else None, "runs": results}
    if args.out is None:
        raise ValueError("An --out result path is required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for workload in args.workloads:
        print(workload, {variant: {metric: statistics.median(row[metric] for row in results
            if row["workload"] == workload and row["variant"] == variant)
            for metric in ("median_us", "p95_us", "throughput_per_second", "peak_process_bytes")}
            for variant in ("baseline", "modified")})


if __name__ == "__main__":
    main()

"""Paired local benchmarks; no services, downloaded models or training labels.

Run against two checkouts. Each repetition uses a fresh process, with identical
inputs, warmup, timers and memory instrumentation. RSS includes interpreter and
imports; tracemalloc measures a separate additional allocation pass.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType


WORKLOADS = ("normalize_32", "sanitize_32", "sanitize_large", "signature_hot",
             "factory_reuse", "factory_parallel_cold", "collaboration_route")
SOURCE_PATHS = ("src/agents/orchestrator_agent.py", "src/agents/agent_factory.py",
                "src/agents/factory/runtime_ownership.py", "src/agents/runtime_contracts.py",
                "src/agents/collaborative/collaboration_manager.py", "src/agents/collaborative/task_router.py",
                "src/agents/collaborative/reliability.py", "src/agents/collaborative/utils/collaborative_helpers.py")


def make_factory():
    from src.agents.agent_factory import AgentFactory
    return AgentFactory(config={"auto_register_default_agents": False,
        "probe_torch_runtime": False, "discovery_enabled": False,
        "publish_observability_events": False, "record_creation_history": False})


def setup(name):
    from src.agents.factory.factory_cache import FactoryCache
    from src.agents.orchestrator_agent import OrchestratorAgent
    if name == "collaboration_route":
        from src.agents.collaborative.shared_memory import SharedMemory
        from src.agents.collaborative.registry import AgentRegistry
        from src.agents.collaborative.task_router import TaskRouter
        from src.agents.collaborative.reliability import ReliabilityManager, RetryPolicy
        from src.agents.collaborative.collaboration_manager import CollaborationManager
        memory = SharedMemory()
        registry = AgentRegistry(shared_memory=memory, auto_discover=False)
        class Worker:
            execution_is_idempotent = True
            def execute(self, payload): return {"status": "success", "value": payload["value"]}
        registry.register_instance("worker", Worker(), ["compute"])
        reliability = ReliabilityManager(retry_policy=RetryPolicy(max_attempts=1, sleep_enabled=False), shared_memory=memory)
        reliability._audit_enabled = False
        reliability._publish_status_enabled = False
        router = TaskRouter(registry=registry, shared_memory=memory, reliability_manager=reliability,
            config={"audit_enabled": False, "task_events_enabled": False, "publish_status": False,
                "publish_heartbeats": False, "route_history_limit": 64, "include_ranking_report": False,
                "policy_evaluation_enabled": False, "contract_validation_enabled": False})
        manager = CollaborationManager(shared_memory=memory, registry=registry, router=router,
            config={"auto_discover_agents": False, "initialize_policy_engine": False,
                "initialize_contract_registry": False, "enforce_load_limit": False,
                "audit_enabled": False, "publish_status": False, "task_history_limit": 64})
        def close(): manager.shutdown(); memory.close()
        return lambda i: manager.run_task("compute", {"value": i}), close, 1
    if name.startswith(("normalize", "sanitize")):
        owner = OrchestratorAgent.__new__(OrchestratorAgent)
        owner.cache = FactoryCache(max_size=128, default_ttl_seconds=600, name="benchmark")
        size = 4096 if name == "sanitize_large" else 64
        fields = 4 if name == "sanitize_large" else 32
        inputs = [{"payload": {f" Field {i} ": f" {k}:" + "x"*size + "\x01 "
                              for i in range(fields)}} for k in range(32)]
        task_type = "normalize_payload" if name.startswith("normalize") else "sanitize_payload"
        return lambda i: owner._execute_micro_task(task_type, inputs[i % len(inputs)]), lambda: None, 1
    owner = make_factory()
    if name == "signature_hot":
        class Probe:
            def __init__(self, shared_memory=None, config=None, value=0): pass
        return lambda _: owner._get_constructor_signature(Probe), owner.shutdown, 1
    from src.agents.factory.agent_meta_data import AgentMetaData
    module = ModuleType("src.agents._coordination_benchmark_probe")
    class Probe:
        def __init__(self, shared_memory=None):
            if name == "factory_parallel_cold": time.sleep(0.002)
        def execute(self, payload): return {"status": "success", "value": payload}
    module.Probe = Probe
    sys.modules[module.__name__] = module
    names = [f"probe{i}" for i in range(8 if name == "factory_parallel_cold" else 1)]
    for agent_type in names:
        owner.register_agent(AgentMetaData(name=agent_type, class_name="Probe",
            module_path=module.__name__, version="1.0.0"))
    memory = object()
    if name == "factory_reuse":
        return lambda _: owner.create(names[0], memory), owner.shutdown, 1
    pool = ThreadPoolExecutor(max_workers=4)
    def create(agent_type):
        instance = owner.create(agent_type, memory, _ephemeral=True)
        owner.release_instance(instance, ephemeral_only=True)
    def operation(_): list(pool.map(create, names))
    def close(): pool.shutdown(); owner.shutdown()
    return operation, close, 8


def peak_rss_bytes():
    import psutil
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"): return info.peak_wset
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def worker(args):
    os.chdir(args.root)
    sys.path.insert(0, str(args.root))
    os.environ["SLAI_MODEL_SOURCE"] = "local"
    operation, close, units = setup(args.workload)
    n = (40 if args.workload == "factory_parallel_cold" else
         1000 if args.workload == "collaboration_route" else args.samples)
    warmup = 4 if units > 1 else 256
    try:
        for i in range(warmup): operation(i)
        gc.collect()
        times = []
        start = time.perf_counter_ns()
        for i in range(n):
            tick = time.perf_counter_ns()
            operation(i)
            times.append(time.perf_counter_ns()-tick)
        elapsed = (time.perf_counter_ns()-start)/1e9
        ordered = sorted(times)
        # Windows process CPU accounting can tick at ~15.6 ms. Measure it in a
        # separate >=0.5 s pass instead of dividing a tick by a microbenchmark.
        cpu_start = time.process_time_ns()
        cpu_wall_start = time.perf_counter()
        cpu_operations = 0
        while time.perf_counter()-cpu_wall_start < 0.5:
            for i in range(8 if units > 1 else 128):
                operation(i)
                cpu_operations += 1
        cpu_elapsed = time.perf_counter()-cpu_wall_start
        cpu = (time.process_time_ns()-cpu_start)/1e9
        gc.collect()
        tracemalloc.start()
        allocation_operations = 4 if units > 1 else 32 if args.workload == "collaboration_route" else 512
        for i in range(allocation_operations): operation(i)
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        result = {"workload": args.workload, "samples": n, "units_per_operation": units,
            "median_us": statistics.median(times)/1000,
            "p95_us": ordered[math.ceil(0.95*n)-1]/1000,
            "throughput_units_per_second": n*units/elapsed,
            "elapsed_seconds": elapsed, "cpu_seconds": cpu,
            "cpu_measurement_wall_seconds": cpu_elapsed, "cpu_measurement_operations": cpu_operations,
            "cpu_percent_one_core": 100*cpu/cpu_elapsed,
            "tracemalloc_peak_bytes": peak, "process_peak_rss_bytes": peak_rss_bytes(),
            "allocation_pass_operations": allocation_operations,
            "torch_imported": "torch" in sys.modules}
        print("BENCHMARK_JSON="+json.dumps(result))
    finally:
        close()


def retention(root):
    os.chdir(root)
    sys.path.insert(0, str(root))
    from src.agents.factory.factory_cache import FactoryCache
    owner = make_factory()
    owner.cache = FactoryCache(max_size=64, default_ttl_seconds=600, name="retention")
    references = []
    gc.collect()
    tracemalloc.start()
    try:
        for i in range(1000):
            cls = type(f"Probe{i}", (), {})
            references.append(weakref.ref(cls))
            owner._get_constructor_signature(cls)
        del cls
        gc.collect()
        retained, peak = tracemalloc.get_traced_memory()
        print("BENCHMARK_JSON="+json.dumps({"classes_created": 1000, "cache_limit": 64,
            "live_classes": sum(ref() is not None for ref in references),
            "python_retained_bytes": retained, "python_peak_bytes": peak}))
    finally:
        tracemalloc.stop()
        owner.shutdown()


def run_child(script, root, *extra):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8",
               SLAI_MODEL_SOURCE="local", SLAI_MODEL_OFFLINE="1")
    result = subprocess.run([sys.executable, str(script), "--root", str(root), *extra],
        cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:]+result.stderr[-2000:])
    rows = [line.partition("=")[2] for line in result.stdout.splitlines() if line.startswith("BENCHMARK_JSON=")]
    if len(rows) != 1: raise RuntimeError("Worker did not emit exactly one result")
    return json.loads(rows[0])


def main(args):
    import psutil
    script = Path(__file__).resolve()
    roots = {"baseline": args.baseline_root.resolve(), "candidate": args.candidate_root.resolve()}
    evidence = {"baseline_commit": args.baseline_commit,
        "method": "fresh processes; alternating order per repetition; identical warmup and inputs; nearest-rank P95",
        "limitations": ["Synthetic local workloads, not a production traffic sample",
            "Parallel constructor workload contains an explicit 2 ms simulated blocking wait",
            "One host; no cross-hardware or service-level inference",
            "Tracemalloc pass is separate from timing; process RSS includes imports"],
        "environment": {"python": sys.version, "platform": platform.platform(),
            "processor": platform.processor(), "logical_cpus": os.cpu_count(),
            "physical_cpus": psutil.cpu_count(logical=False), "memory_bytes": psutil.virtual_memory().total,
            "psutil": psutil.__version__, "hash_seed": "0"},
        "source_sha256": {label: {p: hashlib.sha256((root/p).read_bytes()).hexdigest()
                                 for p in SOURCE_PATHS} for label, root in roots.items()},
        "runs": [], "summary": {}, "signature_retention": {}, "measurement_phases": []}
    if args.append and args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        assert previous["baseline_commit"] == args.baseline_commit
        # Older partial runs recorded the common four source hashes.
        for label in roots:
            assert all(evidence["source_sha256"][label][p] == digest
                       for p, digest in previous["source_sha256"][label].items())
        evidence["runs"] = previous["runs"]
        evidence["summary"] = previous["summary"]
        evidence["measurement_phases"] = previous.get("measurement_phases", [{
            "workloads": list(previous["summary"]), "source_sha256": previous["source_sha256"]}])
    evidence["measurement_phases"].append({"workloads": list(args.workloads),
        "source_sha256": evidence["source_sha256"]})
    for workload in args.workloads:
        if workload in evidence["summary"]:
            raise ValueError(f"Refusing duplicate workload evidence: {workload}")
        for repeat in range(args.repeats):
            labels = ("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")
            for label in labels:
                row = run_child(script, roots[label], "--worker", "--workload", workload,
                                "--samples", str(args.samples))
                row.update(variant=label, repeat=repeat)
                evidence["runs"].append(row)
        evidence["summary"][workload] = {}
        for label in roots:
            rows = [r for r in evidence["runs"] if r["workload"] == workload and r["variant"] == label]
            metrics = ("median_us", "p95_us", "throughput_units_per_second", "cpu_percent_one_core",
                       "tracemalloc_peak_bytes", "process_peak_rss_bytes")
            evidence["summary"][workload][label] = {m: statistics.median(r[m] for r in rows) for m in metrics}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
        print("Finished", workload, flush=True)
    for label, root in roots.items():
        evidence["signature_retention"][label] = run_child(script, root, "--retention")
    args.output.write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--candidate-root", type=Path)
    parser.add_argument("--baseline-commit", default="3feae98120880453912f6bb49e2fc47ba3ef9104")
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--workload", choices=WORKLOADS)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--retention", action="store_true")
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    if args.worker: worker(args)
    elif args.retention: retention(args.root)
    else: main(args)

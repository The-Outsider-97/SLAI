"""Offline paired microbenchmarks; no claims about threat-detection accuracy.

Run once per variant in a fresh process. --baseline-root may be a checkout or
a directory containing the three original source files at their repo paths.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SLAI_MODEL_SOURCE", "local")

import numpy as np
import psutil


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def measure(operation, count, repeats):
    for index in range(100):
        operation(index)
    trials = []
    latencies = []
    for _ in range(repeats):
        cpu_start = time.process_time()
        start = time.perf_counter()
        for index in range(count):
            before = time.perf_counter_ns()
            operation(index)
            latencies.append((time.perf_counter_ns() - before) / 1000)
        elapsed = time.perf_counter() - start
        cpu = time.process_time() - cpu_start
        trials.append({"wall_seconds": elapsed, "cpu_seconds": cpu,
                       "operations_per_second": count / elapsed,
                       "cpu_percent_one_core": 100 * cpu / elapsed})
    tracemalloc.start()
    for index in range(min(count, 500)):
        operation(index)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    memory = psutil.Process().memory_info()
    return {"operations": count * repeats, "median_us": statistics.median(latencies),
            "p95_us": float(np.percentile(latencies, 95)),
            "median_throughput_per_second": statistics.median(t["operations_per_second"] for t in trials),
            "peak_python_bytes_separate_pass": peak,
            "process_peak_rss_bytes": getattr(memory, "peak_wset", memory.rss),
            "trials": trials}


def run(args):
    # Imports are excluded from hot-path timings, retained in process peak RSS.
    from src.agents.safety.modules import neural_network as current_nn
    from src.agents import safety_agent as current_safety
    from src.agents import evaluation_agent as current_evaluation
    from src.agents.safety.utils import config_loader as current_loader
    from src.agents.base.utils.main_config_loader import get_config_section

    baseline = Path(args.baseline_root) if args.baseline_root else ROOT
    nn = current_nn
    safety = current_safety
    evaluation = current_evaluation
    loader = current_loader
    paths = ["src/agents/safety/modules/neural_network.py", "src/agents/safety_agent.py", "src/agents/evaluation_agent.py",
             "src/agents/safety/utils/config_loader.py"]
    if args.variant == "baseline":
        nn = load_source("src.agents.safety.modules._audit_baseline_nn", baseline / paths[0])
        safety = load_source("src.agents._audit_baseline_safety", baseline / paths[1])
        evaluation = load_source("src.agents._audit_baseline_evaluation", baseline / paths[2])
        loader = load_source("src.agents.safety.utils._audit_baseline_loader", baseline / paths[3])
        # Default configuration must resolve relative to the installed package,
        # independent of where the preserved baseline source file lives.
        loader.__file__ = str(ROOT / paths[3])
    rng = random.Random(2026)
    networks, inputs, artifacts = [], [], []
    max_difference = 0.0
    for path in sorted((ROOT / "src/agents/safety/models").glob("*.json")):
        state = json.loads(path.read_text(encoding="utf-8"))
        if "trained_weights_biases" not in state:
            continue
        network = nn.NeuralNetwork(state["num_inputs"], layer_config=state["layer_config_original"])
        network.set_weights_biases(state["trained_weights_biases"])
        # Scalar reference path retains the original math for parity checking.
        features = [[rng.uniform(0, 1) for _ in range(state["num_inputs"])] for _ in range(128)]
        for row in features:
            network._set_training_mode(False)
            reference = network.feed_forward_sample(row)
            prediction = network.predict(row)
            max_difference = max(max_difference, max(abs(a - b) for a, b in zip(reference, prediction)))
        networks.append(network)
        inputs.append(features)
        artifacts.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "inputs": state["num_inputs"], "layers": state["layer_config_original"]})
    assert networks and max_difference <= 1e-12
    agent = safety.SafetyAgent.__new__(safety.SafetyAgent)
    agent.safety_config = get_config_section("safety_agent")
    agent.enabled_components = agent.safety_config["components"]
    agent.risk_thresholds = agent.safety_config["risk_thresholds"]
    agent.fail_closed_on_component_error = True
    agent._state_lock = RLock()
    agent.component_metrics = defaultdict(lambda: dict(calls=0, errors=0, degraded=0, total_duration_ms=0, max_duration_ms=0))
    evaluator = evaluation.EvaluationAgent.__new__(evaluation.EvaluationAgent)
    evaluator.initialization_issues = []
    evaluator.protocol = SimpleNamespace(static_analysis={"security": {"max_critical": 0}})
    evidence = {"behavioral": {"status": "pass", "summary": {"total_cases": 5, "passed": 5, "failed": 0, "errored": 0}},
                "resource": {"health_status": {"cpu": "NORMAL"}},
                "performance": {"metrics": {"accuracy": 1.0}, "threshold_assessment": {"warnings": []}}}
    report = {"risk_score": 0.1, "decision": "allow", "metadata": {"model_evidentiary": True}}
    def native(index):
        selected = index % len(networks)
        return networks[selected].predict(inputs[selected][(index // len(networks)) % 128])
    result = {"schema_version": 1, "variant": args.variant,
              "environment": {"python": sys.version, "platform": platform.platform(),
                              "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                              "numpy": np.__version__, "physical_memory_bytes": psutil.virtual_memory().total},
              "count_per_trial": args.count, "repeats": args.repeats, "seed": 2026,
              "parity": {"samples": 128 * len(networks), "max_absolute_difference": max_difference, "tolerance": 1e-12},
              "source_sha256": {path: hashlib.sha256(((baseline if args.variant == "baseline" else ROOT) / path).read_bytes()).hexdigest() for path in paths},
              "model_artifacts": artifacts, "workloads": {}}
    for name, operation in (("native_inference", native),
                            ("safety_component_evidence", lambda i: agent._execute_component("safety_guard", lambda: report)),
                            ("evaluation_health", lambda i: evaluator._evaluate_validation_health(evidence)),
                            ("safety_configuration_lookup", lambda i: loader.get_config_section("helpers"))):
        count = min(args.count, 200) if name == "safety_configuration_lookup" else args.count
        result["workloads"][name] = measure(operation, count, args.repeats)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"variant": args.variant, "parity": result["parity"], "workloads": {k: {m: v[m] for m in ["median_us", "p95_us", "median_throughput_per_second"]} for k, v in result["workloads"].items()}}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "current"], required=True)
    parser.add_argument("--baseline-root")
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())

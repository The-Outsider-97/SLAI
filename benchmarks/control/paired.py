"""Paired closed-loop comparison of the Control strategies against a tuned PID baseline.

Run from the repository root::

    python -m benchmarks.control.paired

SLAI had no feedback-control workflow before this subsystem, so the reference point is a PID whose gains are
chosen by grid search on *tuning* seeds that are never used for scoring.  Every controller then runs the same
plants, initial states and disturbance sequences (paired design) through ``ControlEngine.evaluate_controller``.

Pre-declared gates (fixed before the first run; the process exits non-zero when one is not met):

* G1  zero state-bound violation steps and zero input-bound violations in every run of every controller
* G2  every LQR, MPC and robust MPC run completes all of its steps
* G3  on each plant, MPC quadratic cost minus tuned-PID quadratic cost: upper bound of the paired 95% interval <= 0
* G4  p95 compute time per step <= half of the sample period and zero deadline misses
* G5  peak traced memory of one rollout <= ``PEAK_BYTES``

The quadratic cost ``sum(x'Qx + u'Ru)`` is what LQR and MPC minimise, so G3 favours them by construction;
tracking error, overshoot (first output, relative to its initial error) and effort are printed so that the
comparison can be read without it.  The gates were not changed after the first run; the PID search grid was
widened afterwards, because the first grid had no zero-derivative gains and gave a weak baseline.  Results are
synthetic model-based simulation: they establish mechanics, not performance on physical equipment.  Latency
depends on the machine.
"""
from __future__ import annotations

import sys
import tracemalloc
from typing import Any

import numpy as np
from scipy import stats

from src.agents.control.control_engine import ControlEngine

TENANT = "bench"
TUNING_SEEDS, TEST_SEEDS = range(100, 108), range(0, 20)
STEPS = 120
PEAK_BYTES = 64 * 1024 * 1024
PID_GRID = [(kp, kd) for kp in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0) for kd in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0)]

def _plant(system_id: str, A: list, B: list, units: list, input_units: list, bound: list, limits: dict) -> dict[str, Any]:
    return {"system_id": system_id, "sample_period": 0.1, "A": A, "B": B, "time_base": "simulation",
            "units": {"state": units, "input": input_units, "output": units}, "disturbance_bound": bound, "constraints": limits}


PLANTS: dict[str, dict[str, Any]] = {
    "double_integrator": {
        "spec": _plant("double_integrator", [[1, 0.1], [0, 1]], [[0.005], [0.1]], ["m", "m/s"], ["m/s^2"], [0.0, 0.005],
                       {"input_lower": [-1], "input_upper": [1], "state_lower": [-5, -1], "state_upper": [5, 1]}),
        "Q": [[1, 0], [0, 1]], "R": [[0.1]], "x0_scale": [0.6, 0.3], "disturbance_std": [0.0, 0.002],
        "pid": [{"input": 0, "output": 0}],
    },
    "unstable_scalar": {
        "spec": _plant("unstable_scalar", [[1.1]], [[0.1]], ["m"], ["m/s"], [0.01],
                       {"input_lower": [-10], "input_upper": [10], "state_lower": [-2], "state_upper": [2]}),
        "Q": [[1]], "R": [[0.1]], "x0_scale": [1.0], "disturbance_std": [0.004],
        "pid": [{"input": 0, "output": 0}],
    },
    "coupled_mimo": {
        "spec": _plant("coupled_mimo", [[0.95, 0.1], [0.05, 0.9]], [[0.1, 0.02], [0.01, 0.1]], ["K", "K"], ["W", "W"],
                       [0.01, 0.01],
                       {"input_lower": [-2, -2], "input_upper": [2, 2], "state_lower": [-3, -3], "state_upper": [3, 3]}),
        "Q": [[1, 0], [0, 1]], "R": [[0.1, 0], [0, 0.1]], "x0_scale": [1.0, 1.0], "disturbance_std": [0.004, 0.004],
        "pid": [{"input": 0, "output": 0}, {"input": 1, "output": 1}],
    },
}


def profiles(plant: dict[str, Any]) -> dict[str, dict[str, Any]]:
    weights = {"Q": plant["Q"], "R": plant["R"]}
    return {
        "lqr": {"controller": {"type": "lqr", **weights, "saturation": "saturate"}},
        "mpc": {"controller": {"type": "mpc", **weights, "horizon": 15}},
        "robust_mpc": {"controller": {"type": "robust_mpc", **weights, "horizon": 15}},
    }


def pid_profile(plant: dict[str, Any], kp: float, kd: float) -> dict[str, Any]:
    return {"controller": {"type": "pid", "loops": [{**loop, "kp": kp, "kd": kd} for loop in plant["pid"]]}}


def rollout(engine: ControlEngine, plant: dict[str, Any], profile: dict[str, Any], seed: int) -> dict[str, Any]:
    spec = plant["spec"]
    rng = np.random.default_rng(10_000 + seed)
    x0 = (rng.uniform(-1.0, 1.0, len(plant["x0_scale"])) * plant["x0_scale"]).tolist()
    bound = np.asarray(spec["disturbance_bound"])
    w = np.clip(rng.standard_normal((STEPS, len(spec["A"]))) * plant["disturbance_std"], -bound, bound)
    result = engine.evaluate_controller(TENANT, {"system_id": spec["system_id"], "profile": profile, "scenario": {
        "x0": x0, "reference": {"state": [0.0] * len(spec["A"])}, "steps": STEPS, "seed": seed,
        "disturbances": w.tolist(), "include_trajectory": True}})
    x = np.asarray(result["trajectory"]["x"], dtype=float).reshape(-1, len(spec["A"]))
    u = np.asarray(result["trajectory"]["u"], dtype=float).reshape(-1, len(spec["B"][0]))
    limits = spec["constraints"]
    result["cost"] = float(sum(a @ np.array(plant["Q"]) @ a + b @ np.array(plant["R"]) @ b for a, b in zip(x, u, strict=True)))
    result["input_violations"] = int(np.sum((u < np.array(limits["input_lower"]) - 1e-6) | (u > np.array(limits["input_upper"]) + 1e-6)))
    result["complete"] = result["status"] == "completed"
    return result


def tune_pid(engine: ControlEngine, plant: dict[str, Any]) -> tuple[float, float]:
    def score(gains: tuple[float, float]) -> tuple[int, float]:
        runs = [rollout(engine, plant, pid_profile(plant, *gains), seed) for seed in TUNING_SEEDS]
        return sum(not r["complete"] for r in runs), float(np.mean([r["cost"] for r in runs]))

    return min(PID_GRID, key=score)


def describe(label: str, runs: list[dict[str, Any]]) -> str:
    done = [r for r in runs if r["complete"]]
    if not done:
        return f"  {label:<11} completed 0/{len(runs)}"
    mean = lambda f: float(np.mean([f(r) for r in done]))
    worst = lambda q: max(r["summary"]["compute_seconds"][q] for r in done) * 1000
    overshoot = [r["metrics"]["overshoot_fraction"][0] for r in done if r["metrics"]["overshoot_fraction"][0] is not None]
    return (f"  {label:<11} completed {len(done)}/{len(runs)}  cost {mean(lambda r: r['cost']):8.3f}"
            f"  rmse {mean(lambda r: float(np.mean(r['metrics']['rmse']))):.4f}"
            f"  overshoot(median) {np.median(overshoot) if overshoot else 0.0:.3f}"
            f"  effort {mean(lambda r: float(np.sum(r['metrics']['control_effort']))):7.3f}"
            f"  violations {sum(r['state_violation_steps'] + r['input_violations'] for r in runs)}"
            f"  ms p50/p95/p99 {worst('p50'):.2f}/{worst('p95'):.2f}/{worst('p99'):.2f}"
            f"  misses {sum(r['summary']['deadline_misses'] for r in runs)}")


def main() -> int:
    engine = ControlEngine()
    failed: list[str] = []
    for name, plant in PLANTS.items():
        engine.register_system(TENANT, {"system": plant["spec"]})
        gains = tune_pid(engine, plant)
        candidates = {"pid": pid_profile(plant, *gains), **profiles(plant)}
        results = {label: [rollout(engine, plant, profile, seed) for seed in TEST_SEEDS] for label, profile in candidates.items()}
        print(f"{name}  (PID gains from tuning seeds: kp={gains[0]} kd={gains[1]})")
        for label, runs in results.items():
            print(describe(label, runs))
        if any(r["state_violation_steps"] or r["input_violations"] for runs in results.values() for r in runs):
            failed.append(f"G1 {name}")
        for label in ("lqr", "mpc", "robust_mpc"):
            if not all(r["complete"] for r in results[label]):
                failed.append(f"G2 {name} {label}")
        paired = np.array([m["cost"] - p["cost"] for m, p in zip(results["mpc"], results["pid"], strict=True) if m["complete"] and p["complete"]])
        if paired.size < 2:
            failed.append(f"G3 {name} (too few paired runs)")
        else:
            half = float(stats.t.ppf(0.975, paired.size - 1) * stats.sem(paired))
            low, high = paired.mean() - half, paired.mean() + half
            print(f"  mpc - pid cost: {paired.mean():+.4f}  95% interval [{low:+.4f}, {high:+.4f}]  n={paired.size}")
            if high > 0:
                failed.append(f"G3 {name}")
        budget = plant["spec"]["sample_period"] / 2
        for label, runs in results.items():
            if any(r["summary"]["compute_seconds"]["p95"] > budget or r["summary"]["deadline_misses"] for r in runs):
                failed.append(f"G4 {name} {label}")
        tracemalloc.start()
        rollout(engine, plant, candidates["robust_mpc"], 0)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(f"  peak traced memory, one robust MPC rollout: {peak / 1024 / 1024:.2f} MiB")
        if peak > PEAK_BYTES:
            failed.append(f"G5 {name}")
    print("gates:", "all met" if not failed else "NOT met: " + "; ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

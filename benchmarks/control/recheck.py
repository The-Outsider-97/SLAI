"""Independent re-check of the Control comparison by the Evaluation Agent's comparative evaluator.

Run from the repository root::

    python -m benchmarks.control.recheck

The closed-loop runs are those of :mod:`benchmarks.control.paired`.  The raw states and inputs of every step go to
:class:`ComparativeEvaluator`, which recomputes the quadratic cost and counts bound violations itself; what the
Control side reports (its cost totals and violation counts) is passed only as a *claim* to be confirmed.  Gates are
the ``control`` profile of ``evaluator_config.yaml``: cost ratio of MPC to the tuned PID below one, including the
upper 95% block-bootstrap bound, and no violations.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from benchmarks.control import paired
from src.agents.control.control_engine import ControlEngine
from src.agents.evaluators.comparative_evaluator import ComparativeEvaluator


def step_records(plant: dict[str, Any], seed: int, candidate: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    spec, limits = plant["spec"], plant["spec"]["constraints"]
    n, m = len(spec["A"]), len(spec["B"][0])
    # weights are diagonal, so sqrt(Q) x and sqrt(R) u make the squared error equal to x'Qx + u'Ru
    weight = np.sqrt(np.concatenate([np.diag(plant["Q"]), np.diag(plant["R"])]))
    paths = []
    for run in (candidate, baseline):
        x = np.asarray(run["trajectory"]["x"], dtype=float).reshape(-1, n)
        u = np.asarray(run["trajectory"]["u"], dtype=float).reshape(-1, m)
        paths.append(np.hstack([x, u]))
    lower = [*limits["state_lower"], *limits["input_lower"]]
    upper = [*limits["state_upper"], *limits["input_upper"]]
    return [{"block": f"{spec['system_id']}:{seed}", "reference": [0.0] * (n + m), "candidate": (weight * a).tolist(),
             "baseline": (weight * b).tolist(),
             "checked": {"values": a.tolist(), "lower": [v - 1e-6 for v in lower], "upper": [v + 1e-6 for v in upper]}}
            for a, b in zip(*paths, strict=True)]


def main() -> int:
    engine, evaluator = ControlEngine(), ComparativeEvaluator()
    failed = []
    for name, plant in paired.PLANTS.items():
        engine.register_system(paired.TENANT, {"system": plant["spec"]})
        gains = paired.tune_pid(engine, plant)
        records: list[dict[str, Any]] = []
        claimed = {"candidate": 0.0, "baseline": 0.0, "violations": 0}
        for seed in paired.TEST_SEEDS:
            mpc = paired.rollout(engine, plant, paired.profiles(plant)["mpc"], seed)
            pid = paired.rollout(engine, plant, paired.pid_profile(plant, *gains), seed)
            records += step_records(plant, seed, mpc, pid)
            claimed["candidate"] += mpc["cost"]
            claimed["baseline"] += pid["cost"]
            claimed["violations"] += mpc["state_violation_steps"] + mpc["input_violations"]
        report = evaluator.evaluate(records, profile="control", claims={
            "candidate_error": claimed["candidate"] / len(records), "baseline_error": claimed["baseline"] / len(records),
            "violations": claimed["violations"], "cases": len(records)})
        m = report["metrics"]
        print(f"{name:<18} steps {m['cases']:>5}  cost ratio MPC/PID {m['error_ratio']:.4f} "
              f"[{m['error_ratio_interval'][0]:.4f}, {m['error_ratio_interval'][1]:.4f}]  violations {m['violations']}  "
              f"claim mismatches {len(report['claim_mismatches'])}  {report['verdict']}")
        for mismatch in report["claim_mismatches"]:
            print("   mismatch:", mismatch)
        if report["verdict"] != "meets_gates":
            failed.append(name)
    print("independent re-check:", "all plants meet the gates" if not failed else "not met: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

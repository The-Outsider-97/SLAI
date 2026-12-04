"""Shared fixtures for the Experimentation tests (real engine, real statistics; fixed seeds so failures reproduce)."""
from __future__ import annotations

import copy

import numpy as np

from src.agents.experimentation.experimentation_engine import ExperimentationEngine
from src.agents.experimentation.experimentation_types import ExperimentationSettings, RuntimeLimits
from src.agents.experimentation.utils.config_loader import load_global_config

HYPOTHESIS = {
    "question": "Does the treatment raise y?", "null": "effect <= 0.2", "alternative": "effect > 0.2", "type": "superiority", "population": "synthetic users",
    "unit": "user", "intervention": "treatment", "comparator": "control", "endpoint": "y", "direction": "greater", "smallest_effect": 0.2, "smallest_effect_unit": "ms",
    "falsification_criterion": "the 95% CI upper bound is below 0.2", "assumptions": ["units are independent"], "competing_explanations": ["novelty effect"],
}


def protocol(**over) -> dict:
    base = {
        "title": "synthetic two-arm experiment", "hypothesis": copy.deepcopy(HYPOTHESIS),
        "endpoints": [{"name": "y", "type": "continuous", "unit": "ms", "direction": "greater", "role": "primary"}],
        "design": {"type": "two_arm"}, "assignment": {"algorithm": "permuted_block", "seed": 7, "block_size": 4},
        "analysis": {"method": "welch_t", "alpha": 0.05, "confidence_level": 0.95, "multiplicity": {"method": "holm"}},
        "stopping": {"kind": "fixed_horizon"}, "sample_size": {"planned_units": 200, "basis": "resource_constraint"},
        "environment": {"kind": "simulated", "risk_class": "offline_sandbox", "runner_id": "sim", "code_version": "test-1"}, "causal": {"interference": "none"},
    }
    base.update(over)
    return base


def units(n: int, prefix: str = "u", **cov) -> list[dict]:
    return [{"unit_id": f"{prefix}{i:05d}", **({"covariates": {k: v(i) for k, v in cov.items()}} if cov else {})} for i in range(n)]


def sim_runner(effect: float = 0.5, sd: float = 1.0, *, binary: bool = False, cost: float = 0.0):
    """Deterministic simulated system: the unit's seed fully determines its outcome."""
    def run(unit, arm, ctx):
        rng = np.random.default_rng(ctx["seed"])
        mu = effect if arm == "treatment" else 0.0
        value = float(rng.random() < mu) if binary else float(rng.normal(mu, sd))
        return {"values": {"y": value}, "cost": cost}
    return run


def engine(runner=None, **bind) -> ExperimentationEngine:
    eng = ExperimentationEngine()
    eng.bind_trusted_runtime(runners={"sim": runner or sim_runner()}, **bind)
    return eng


def settings(**limits) -> ExperimentationSettings:
    return ExperimentationSettings.from_mapping(load_global_config(), RuntimeLimits(**limits))


def prepare(eng: ExperimentationEngine, proto: dict | None = None, n: int = 200, eid: str = "exp-1", prefix: str = "u", **extra) -> tuple[str, str]:
    """Register, authorize and randomize; returns (experiment_id, run_id)."""
    eng.register_protocol({"protocol": proto or protocol(), "experiment_id": eid})
    eng.authorize({"experiment_id": eid})
    run = eng.randomize({"experiment_id": eid, "units": units(n, prefix), **extra})["run"]["run_id"]
    return eid, run


def run_and_analyze(eng: ExperimentationEngine, proto: dict | None = None, n: int = 200, eid: str = "exp-1") -> dict:
    eid, run = prepare(eng, proto, n, eid)
    eng.execute_run({"experiment_id": eid, "run_id": run})
    out = eng.analyze({"experiment_id": eid, "run_id": run})
    out["run_id"], out["experiment_id"] = run, eid
    return out

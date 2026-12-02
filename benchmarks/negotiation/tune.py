"""Offline selection of the bidding profile and acceptance rule with the shared ``HyperparamTuner``.

    python -m benchmarks.negotiation.tune

Tuning seeds (100..109) are disjoint from the evaluation seeds of ``paired.py`` (0..39).  Nothing is promoted or
persisted: the result is printed, together with the selected variant's realised utility on the evaluation seeds, for a
human to decide whether to change ``strategy.bidding.default`` / ``strategy.acceptance.default`` in the subsystem YAML.
A trial that produces an individual-rationality violation or an engine error fails (the gate cannot be traded for score).
"""
from __future__ import annotations

from statistics import mean

from src.tuning.tuner import HyperparamTuner
from src.tuning.tuning_types import TrialRecord, TrialStatus, utc_now
from src.tuning.utils.config_loader import load_global_config

from .paired import OPPONENTS, SEEDS, Variant, run

TUNING_SEEDS = tuple(range(100, 110))
BIDDING = ["boulware", "linear", "conceder", "time_dependent", "hardline"]
ACCEPTANCE = ["ac_next", "ac_const", "ac_time", "ac_combi"]


def tune():
    config = load_global_config()
    name = "NegotiationStrategy"
    config["model_type"] = name
    config["tuning"].update(strategy="grid", evaluation_mode="agent", objective={"name": "task_utility", "direction": "maximize"})
    config["hyperparameters"][name] = [
        {"name": "bidding", "type": "categorical", "values": BIDDING},
        {"name": "acceptance", "type": "categorical", "values": ACCEPTANCE},
    ]

    def evaluate(request, trial_id, parameters):
        started = utc_now()
        games = run(Variant("trial", bidding=parameters["bidding"], acceptance=parameters["acceptance"]), seeds=request.seeds, opponents=request.scenario_ids)
        if any(g.violation or g.error for g in games):
            raise ValueError("Individual rationality or error gate failed")
        score = mean(g.realised for g in games)
        return TrialRecord(trial_id, request.run_id, TrialStatus.SUCCEEDED, parameters, started, utc_now(),
                           metrics={"task_utility": score}, objective_value=score)

    result = HyperparamTuner(config=config).run(evaluation_context=evaluate, seeds=TUNING_SEEDS, scenario_ids=OPPONENTS)
    if result.best_trial is None:
        raise RuntimeError("Tuner produced no eligible strategy")
    return result.best_params, result.best_score


def main() -> int:
    params, score = tune()
    held_out = run(Variant("selected", **params), seeds=SEEDS)
    reference = run(Variant("reference"), seeds=SEEDS)
    print(f"selected {params} tuning score {score:.4f}")
    print(f"evaluation seeds: selected {mean(g.realised for g in held_out):.4f} vs reference {mean(g.realised for g in reference):.4f}")
    print("violations/errors:", sum(g.violation or g.error is not None for g in held_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

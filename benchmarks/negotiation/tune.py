"""Offline categorical strategy selection with the shared tuner. No promotion or persistence."""

from statistics import mean
from src.agents.negotiation.negotiation_engine import NegotiationEngine
from src.tuning.tuner import HyperparamTuner
from src.tuning.tuning_types import TrialRecord, TrialStatus, utc_now
from src.tuning.utils.config_loader import load_global_config
from .paired import match


def tune():
    config = load_global_config()
    name = "NegotiationStrategy"
    objective = {"name": "task_utility", "direction": "maximize"}
    config["model_type"] = name
    config["tuning"].update(strategy="grid", evaluation_mode="agent", objective=objective)
    config["hyperparameters"][name] = [
        {
            "name": "strategy",
            "type": "categorical",
            "values": ["linear", "hardline", "boulware", "conceder"],
        }
    ]
    opponents = ("cooperative", "competitive", "hardline", "nonstationary", "infeasible")
    engine = NegotiationEngine(session_cap=1)

    def evaluate(request, trial_id, parameters):
        start = utc_now()
        results = [
            match(engine, seed, opponent, parameters["strategy"])
            for seed in request.seeds
            for opponent in request.scenario_ids
        ]
        score = mean(row[0] for row in results)
        if any(row[-1] for row in results):
            raise ValueError("Individual rationality gate failed")
        return TrialRecord(
            trial_id,
            request.run_id,
            TrialStatus.SUCCEEDED,
            parameters,
            start,
            utc_now(),
            metrics={"task_utility": score},
            objective_value=score,
        )

    result = HyperparamTuner(config=config).run(
        evaluation_context=evaluate, seeds=tuple(range(100, 110)), scenario_ids=opponents
    )
    if result.best_trial is None:
        raise RuntimeError("Tuner produced no eligible strategy")
    return result.best_params, result.best_score


if __name__ == "__main__":
    print(tune())

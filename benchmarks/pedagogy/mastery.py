"""How well does the learner model predict answers, and how often does it call someone competent who is not?

    python -m benchmarks.pedagogy.mastery

SIMULATED learners. They do not follow the tracing model: their chance of a correct answer rises along a logistic curve with
practice, with a talent and a learning speed of their own. That makes the comparison fair to the baseline, but it is still a
simulation: nothing here shows that a person learns more. Seeds were fixed beforehand.

The first run of the mastery comparison led to the rule "5 of the latest 6 answers": with the earlier rule (3 answers and a high
estimate) someone who is right half the time was called competent in 64% of the runs. Its numbers are therefore development data.

* prediction: log loss and Brier score of the next answer, against the learner's own running average
* mastery: of 2000 learners per skill level who never improve, how many are ever called "demonstrated" within 12 answers,
  against the common rule "three correct in a row"
"""
from __future__ import annotations

__version__ = "2.5.0"

import json
import math

from random import Random
from statistics import fmean
from typing import Any

from src.agents.pedagogy.modules import knowledge_tracing as kt
from src.agents.pedagogy.modules.learner_model import LearnerModel, empty_state
from src.agents.pedagogy.pedagogy_types import Exercise, PedagogySettings
from src.agents.pedagogy.utils.config_loader import load_global_config

LEARNERS, ANSWERS = 2000, 12


def logistic_learners(seed: int) -> list[list[bool]]:
    rng, out = Random(seed), []
    for _ in range(LEARNERS):
        talent, speed = rng.gauss(-0.8, 1.0), abs(rng.gauss(0.35, 0.2))
        out.append([rng.random() < 1 / (1 + math.exp(-(talent + speed * n))) for n in range(ANSWERS)])
    return out


def average_baseline(sequences: list[list[bool]]) -> dict[str, float]:
    losses, squares = [], []
    for answers in sequences:
        for n, right in enumerate(answers):
            p = (1 + sum(answers[:n])) / (2 + n)
            losses.append(-math.log(p if right else 1 - p))
            squares.append((p - right) ** 2)
    return {"log_loss": fmean(losses), "brier": fmean(squares)}


def ever_mastered(model: LearnerModel, settings: PedagogySettings, exercises: list[Exercise], answers: list[bool]) -> bool:
    state = empty_state(settings.tracing.prior)
    for n, right in enumerate(answers):
        state = model.observe(state, exercises[n], right, None, {"score": float(right)}, 1e9 + 60.0 * n, feedback=True, goal_days=None)
        if model.report("c", state)["status"] == "demonstrated":
            return True
    return False


def main() -> dict[str, Any]:
    settings = PedagogySettings.from_mapping(load_global_config())
    model = LearnerModel(settings)
    held_out = logistic_learners(20261)
    exercises = [Exercise.from_mapping({"item_id": f"i{n}", "competency_ids": ["c"], "type": "boolean", "prompt": "?", "key": True}, 100) for n in range(ANSWERS)]
    mastery = {}
    for ability in (0.3, 0.5, 0.7, 0.9):
        rng = Random(77)
        sequences = [[rng.random() < ability for _ in range(ANSWERS)] for _ in range(LEARNERS)]
        mastery[f"correct {ability:.0%} of the time"] = {"pedagogy": fmean(ever_mastered(model, settings, exercises, s) for s in sequences), "three_in_a_row": fmean(any(all(s[n:n + 3]) for n in range(ANSWERS - 2)) for s in sequences)}
    scored = kt.score(held_out, settings.tracing)
    return {"data": "simulated learners", "parameters": settings.knowledge_tracing.calibration, "prediction": {"pedagogy": {k: round(scored[k], 4) for k in ("log_loss", "brier")}, "running_average": {k: round(v, 4) for k, v in average_baseline(held_out).items()}},
            "ever_called_competent": mastery}


if __name__ == "__main__":
    print("RESULT " + json.dumps(main(), indent=1))

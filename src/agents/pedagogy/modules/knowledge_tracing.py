"""Bayesian Knowledge Tracing after Corbett & Anderson (1994), kept deterministic and transparent.

Evidence and learning are separate steps: an answer changes what is believed about the learner, a learning opportunity
changes the learner.  Classical BKT knows neither forgetting nor transfer, so those are tracked as evidence elsewhere and
never read from this number.  The estimate is a model state, not a measured ability and not a confidence interval.
"""
from __future__ import annotations

__version__ = "2.5.0"

import math

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..pedagogy_types import TracingParameters
from ..utils.pedagogy_errors import PedagogyValidationError
from ..utils.pedagogy_helpers import probability


def posterior(p: float, correct: bool, k: TracingParameters) -> float:
    """Belief after one answer. An answer the model holds impossible leaves the belief unchanged."""
    p = probability(p, "mastery")
    hit, miss = (p * (1.0 - k.slip), (1.0 - p) * k.guess) if correct else (p * k.slip, (1.0 - p) * (1.0 - k.guess))
    total = hit + miss
    return p if total <= 0.0 else hit / total


def after_opportunity(p: float, k: TracingParameters) -> float:
    """Belief after a chance to learn (feedback was given)."""
    p = probability(p, "mastery")
    return p + (1.0 - p) * k.learn


def update(p: float, correct: bool, k: TracingParameters, *, opportunity: bool) -> float:
    q = posterior(p, correct, k)
    return after_opportunity(q, k) if opportunity else q


def predict_correct(p: float, k: TracingParameters) -> float:
    p = probability(p, "mastery")
    return p * (1.0 - k.slip) + (1.0 - p) * k.guess


def score(sequences: Sequence[Sequence[bool]], k: TracingParameters) -> dict[str, float]:
    """Next-answer prediction on whole sequences: log loss and Brier score, lower is better."""
    loss = brier = 0.0
    count = 0
    for answers in sequences:
        p = k.prior
        for correct in answers:
            if not isinstance(correct, bool):
                raise PedagogyValidationError("Answer sequences hold booleans")
            chance = min(1.0 - 1e-9, max(1e-9, predict_correct(p, k)))
            loss -= math.log(chance if correct else 1.0 - chance)
            brier += (chance - float(correct)) ** 2
            count += 1
            p = update(p, correct, k, opportunity=True)
    if not count:
        raise PedagogyValidationError("There are no answers to score")
    return {"log_loss": loss / count, "brier": brier / count, "answers": float(count)}


def calibration_evaluator(training: Sequence[Sequence[bool]]) -> Callable[..., Any]:
    """Candidate evaluator for ``src.tuning``: mean log loss of BKT parameters on training sequences.

    Split by learner first, judge the result with :func:`score` on learners that were held out, and let a person approve it.
    Nothing here writes a configuration or learns from live sessions.
    """
    from src.agents.control.control_interface import tuning_evaluator

    def evaluate(parameters: Mapping[str, Any], seed: int) -> Mapping[str, float]:
        return score(training, TracingParameters(**{n: float(parameters[n]) for n in ("prior", "learn", "guess", "slip")}))

    return tuning_evaluator(evaluate, objective="log_loss")


__all__ = ["after_opportunity", "calibration_evaluator", "posterior", "predict_correct", "score", "update"]

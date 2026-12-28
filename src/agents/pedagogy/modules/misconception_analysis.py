"""Candidate explanations of wrong answers. One error never establishes a misconception."""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Optional

from ..pedagogy_types import Exercise


class MisconceptionAnalyzer:
    @staticmethod
    def candidates(exercise: Exercise, response: Any, same: Callable[[Exercise, Any, Any], bool]) -> list[Mapping[str, Any]]:
        """Listed misconceptions whose typical wrong answer was given; ``same`` compares answers as the grader does."""
        return [m for m in exercise.misconceptions if same(exercise, response, m["answer"])]

    @staticmethod
    def record(state: Mapping[str, Any], found: Iterable[Mapping[str, Any]], exercise: Exercise) -> dict[str, Any]:
        """Count each candidate once per exercise."""
        held = {k: dict(v) for k, v in state["misconceptions"].items()}
        for m in found:
            old = held.get(m["code"], {"description": m["description"], "seen_in": []})
            seen = sorted({*old["seen_in"], exercise.item_id})
            held[m["code"]] = {"description": old["description"], "seen_in": seen, "standing": "recurring" if len(seen) > 1 else "candidate"}
        return {**state, "misconceptions": held}

    @staticmethod
    def explain(found: Iterable[Mapping[str, Any]], estimate: float) -> list[dict[str, Any]]:
        """Hypotheses with their alternatives. After earlier good work a slip is the more likely reading."""
        other = ["a slip: earlier answers were mostly right", "the exercise was misread"] if estimate >= 0.7 else ["the exercise was misread", "a guess"]
        return [{"code": m["code"], "hypothesis": m["description"], "standing": "candidate", "alternatives": other} for m in found]

    @staticmethod
    def resolved(state: Mapping[str, Any], exercise: Exercise) -> dict[str, Any]:
        """A right, independent answer to an item made to probe a misconception removes that candidate."""
        return {**state, "misconceptions": {k: v for k, v in state["misconceptions"].items() if k != exercise.probes}}

    @staticmethod
    def probe(state: Mapping[str, Any], unused: Iterable[Exercise]) -> Optional[Exercise]:
        return next((x for x in unused if x.probes in state["misconceptions"]), None)


__all__ = ["MisconceptionAnalyzer"]

"""What is known about one learner per competency, and how well it is supported.

Independent and assisted work are kept apart, because performance with help says little about performance without it
(Bastani et al. 2025).  A high estimate alone never means mastery: it also takes enough independent answers on different
exercises.  Retention and transfer are separate observations.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any, Optional

from ..pedagogy_types import Exercise, PedagogySettings
from ..utils.pedagogy_helpers import iso
from .knowledge_tracing import update
from .review_scheduler import ReviewScheduler


def empty_state(prior: float) -> dict[str, Any]:
    return {"p": prior, "independent": 0, "independent_correct": 0, "assisted": 0, "assisted_correct": 0, "unscored": 0, "items": [], "recent": [], "contexts": [], "streak": 0, "last_practice": None, "last_independent": None,
            "retained_at": None, "transfer_context": None, "teaching_steps": 0, "misconceptions": {}, "review": None}


class LearnerModel:
    def __init__(self, settings: PedagogySettings) -> None:
        self._s, self._scheduler = settings, ReviewScheduler(settings)

    def eligibility(self, exercise: Exercise, validated: bool, assisted: bool, outcome: Mapping[str, Any], state: Optional[Mapping[str, Any]]) -> tuple[Optional[bool], Optional[str]]:
        """``(right or wrong, None)`` when an answer may change the estimate, else ``(None, reason)``."""
        e = self._s.evidence
        if outcome["score"] is None:
            return None, "unscored"
        if exercise.shows is None:
            return None, "ambiguous_skill"
        if not validated:
            return None, "unvalidated"
        if assisted:
            return None, "assisted"
        if state is not None and exercise.ref in state["items"]:
            return None, "repeated"
        if outcome["score"] in (0.0, 1.0):
            return outcome["score"] == 1.0, None
        if e.partial_credit == "threshold" and outcome["score"] >= e.partial_correct_from:
            return True, None
        if e.partial_credit == "threshold" and outcome["score"] <= e.partial_incorrect_to:
            return False, None
        return None, "partial"

    def observe(self, state: Mapping[str, Any], exercise: Exercise, right: Optional[bool], reason: Optional[str], outcome: Mapping[str, Any], now: float, *, feedback: bool, goal_days: Optional[float]) -> dict[str, Any]:
        """A new state after one finished answer. Only an eligible answer moves the estimate."""
        new = {**state, "last_practice": now, "teaching_steps": 0}
        if right is None:
            if reason == "assisted":
                new["assisted"] += 1
                new["assisted_correct"] += int(outcome["score"] == 1.0)
            elif reason == "unscored":
                new["unscored"] += 1
            return new
        gap = None if state["last_practice"] is None else now - state["last_practice"]
        if right and state["independent_correct"] and gap is not None and gap >= self._s.review.retention_gap_hours * 3600.0:
            new["retained_at"] = now
        if not right and state["retained_at"] is not None:
            new["retained_at"] = None                   # a later independent failure ends the claim of retention
        if exercise.context is not None:
            unfamiliar = bool(state["contexts"]) and exercise.context not in state["contexts"]
            if right and unfamiliar and self.report(exercise.shows, state)["status"] == "demonstrated":      # transfer of a skill that was shown before
                new["transfer_context"] = exercise.context
            new["contexts"] = sorted({*state["contexts"], exercise.context})
        new.update(p=update(state["p"], right, self._s.tracing, opportunity=feedback), independent=state["independent"] + 1, independent_correct=state["independent_correct"] + int(right),
                   items=[*state["items"], exercise.ref], recent=[*state["recent"], bool(right)][-self._s.evidence.recent_window:], streak=(max(0, state["streak"]) + 1) if right else (min(0, state["streak"]) - 1), last_independent=now,
                   review=self._scheduler.after(state["review"], right, now, goal_days))
        return new

    def report(self, cid: str, state: Optional[Mapping[str, Any]]) -> dict[str, Any]:
        """Status with every condition that is not met; ``demonstrated`` still says nothing about later or elsewhere."""
        e, k = self._s.evidence, self._s.knowledge_tracing
        if state is None or not (state["independent"] or state["assisted"] or state["unscored"]):
            return {"competency_id": cid, "status": "unknown", "estimate": None, "unmet": ["no evidence yet"], "independent": 0, "assisted": 0, "retention": "not_checked", "transfer": "not_checked", "misconceptions": []}
        distinct = len({ref.split("@")[0] for ref in state["items"]})
        unmet = []
        if state["independent"] < e.min_independent:
            unmet.append(f"{state['independent']} of {e.min_independent} independent answers")
        if distinct < e.min_distinct_items:
            unmet.append(f"{distinct} of {e.min_distinct_items} different exercises")
        enough = not unmet
        if sum(state["recent"]) < e.recent_correct:
            unmet.append(f"{sum(state['recent'])} of the latest {e.recent_window} answers correct, {e.recent_correct} needed")
        if state["p"] < e.mastery_probability:
            unmet.append(f"estimate {state['p']:.2f} is below {e.mastery_probability}")
        status = "insufficient_evidence" if not enough else "demonstrated" if not unmet else "developing"
        return {"competency_id": cid, "status": status, "estimate": round(state["p"], 4), "estimate_kind": f"BKT model state with {k.calibration} parameters", "unmet": unmet, "independent": state["independent"],
                "independent_correct": state["independent_correct"], "assisted": state["assisted"], "assisted_correct": state["assisted_correct"], "unscored": state["unscored"], "different_exercises": distinct,
                "retention": "not_checked" if state["retained_at"] is None else "shown", "retained_at": iso(state["retained_at"]), "transfer": "not_checked" if state["transfer_context"] is None else "shown",
                "misconceptions": [{"code": c, **m} for c, m in sorted(state["misconceptions"].items())], "last_independent_at": iso(state["last_independent"])}


__all__ = ["LearnerModel", "empty_state"]

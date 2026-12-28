"""The next teaching step: one bounded decision with its reason.

Help is contingent (Wood, Bruner & Ross 1976): the least intrusive step that fits the evidence, withdrawn after independent
success and offered again after failure.  The learner can choose another competency; the choice is followed and noted.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping, Sequence
from typing import Any, Optional

from ..pedagogy_types import Exercise, PedagogySettings, load_template
from .misconception_analysis import MisconceptionAnalyzer


class InstructionalStrategy:
    def __init__(self, settings: PedagogySettings) -> None:
        self._s = settings
        self._reasons = load_template("lesson.yaml")["reasons"]

    def decide(self, *, order: Sequence[str], ready: set[str], statuses: Mapping[str, str], states: Mapping[str, Mapping[str, Any]], due: Sequence[str], unused: Mapping[str, Sequence[Exercise]],
               explained: set[str], mode: str, chosen: Optional[str]) -> dict[str, Any]:
        """``order`` lists the competencies towards the goals, prerequisites first."""
        skipped = []
        for cid, forced in self._candidates(order, ready, statuses, due, chosen):
            action, item = self._step(cid, statuses[cid], states.get(cid), list(unused.get(cid, ())), cid in explained, mode, cid in due)
            if action == "complete":
                continue                                    # nothing left here; a later competency may still need something
            if action is not None:
                reasons = [self._reasons[action]] + ([self._reasons["learner_choice"]] if forced else [])
                return {"action": action, "competency_id": cid, "exercise": item, "reasons": reasons, "without_content": skipped}
            skipped.append(cid)
        action = "needs_content" if skipped else "complete"
        return {"action": action, "competency_id": skipped[0] if skipped else None, "exercise": None, "reasons": [self._reasons[action]], "without_content": skipped}

    @staticmethod
    def _candidates(order: Sequence[str], ready: set[str], statuses: Mapping[str, str], due: Sequence[str], chosen: Optional[str]) -> list[tuple[str, bool]]:
        if chosen is not None:
            return [(chosen, True)]
        open_ones = [c for c in order if statuses[c] != "demonstrated" and c in ready]
        return [(c, False) for c in dict.fromkeys([*(c for c in due if c in statuses), *open_ones, *(c for c in order if statuses[c] == "demonstrated")])]

    def _step(self, cid: str, status: str, state: Optional[Mapping[str, Any]], items: list[Exercise], explained: bool, mode: str, due: bool) -> tuple[Optional[str], Optional[Exercise]]:
        t = self._s.tutoring
        if mode == "independent_assessment":
            item = self._pick(items, state)
            return (("diagnose" if status == "unknown" else "independent_practice"), item) if item and status != "demonstrated" else (None, None) if status != "demonstrated" else self._keep(state, items, due)
        if status == "demonstrated":
            return self._keep(state, items, due)
        more = explained and (state is None or state["teaching_steps"] < t.max_teaching_steps)
        if state is None or status == "unknown":
            item = self._pick(items, state)
            return ("diagnose", item) if item else ("teach", None) if more else (None, None)
        if state["streak"] <= -t.remediation_after_failures and more:
            return "teach", None
        probe = MisconceptionAnalyzer.probe(state, items)
        item = probe or self._pick(items, state)
        if item is None:
            return None, None
        return ("guided_practice" if state["streak"] < 0 or state["last_independent"] is None else "independent_practice"), item

    def _keep(self, state: Optional[Mapping[str, Any]], items: list[Exercise], due: bool) -> tuple[Optional[str], Optional[Exercise]]:
        """After mastery: reviews when due, then one exercise in an unfamiliar setting. Otherwise the learner is done here."""
        item = self._pick(items, state)
        if due and item is not None:
            return "review", item
        fresh = [x for x in items if x.context is not None and state is not None and state["contexts"] and x.context not in state["contexts"]]
        if state is not None and state["transfer_context"] is None and fresh:
            return "transfer_check", self._pick(fresh, state)
        return (None, None) if due else ("complete", None)

    def _pick(self, items: list[Exercise], state: Optional[Mapping[str, Any]]) -> Optional[Exercise]:
        """The unused exercise closest to the wanted difficulty; harder only after repeated independent success.

        A setting the learner has met comes first, so that a new one stays available to check transfer after mastery.
        """
        if not items:
            return None
        wanted, known = 2, set() if state is None else set(state["contexts"])
        if state is not None:
            wanted = 1 if state["streak"] < 0 else min(5, 2 + max(0, state["streak"]) // self._s.tutoring.fade_after_successes)
        return min(items, key=lambda x: (bool(known) and x.context is not None and x.context not in known, abs(x.difficulty - wanted), x.difficulty, x.item_id, x.version))


__all__ = ["InstructionalStrategy"]

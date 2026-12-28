"""Analogy and distinction between a situation and decided cases, by material factors.

Factor-based reasoning after Bench-Capon & Sartor (2003): a precedent supports a side *a fortiori* only when the new situation
is at least as strong for that side.  The result is a set of arguments for and against with their distinctions.  It never
predicts an outcome and never ranks cases by textual similarity.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping, Sequence
from typing import Any

from ..legal_types import LegalContext, LegalSettings, Precedent


class CaseReasoner:
    def __init__(self, settings: LegalSettings) -> None:
        self._s = settings

    def analyse(self, situation: Mapping[str, str], cases: Sequence[Precedent], context: LegalContext) -> dict[str, Any]:
        """``situation`` maps each factor to ``present``, ``absent`` or ``unknown``. ``pro`` is the side asking the question."""
        rows = [self._compare(situation, c, context) for c in sorted(cases, key=lambda c: c.case_id)]
        usable = [r for r in rows if r["usable"]]
        return {"arguments": {side: [r for r in usable if r["favours"] == side] for side in ("pro", "con")}, "set_aside": [r for r in rows if not r["usable"]],
                "unknown_factors": sorted({f for r in usable for f in r["depends_on_unknown"]}), "value_preferences": self._values(cases, {r["case_id"] for r in usable}),
                "note": "Arguments from precedent, not a prediction. Whether a factor is material and present is for a lawyer to judge."}

    def _compare(self, situation: Mapping[str, str], case: Precedent, context: LegalContext) -> dict[str, Any]:
        present = {f for f, s in situation.items() if s == "present"}
        unknown = {f for f, s in situation.items() if s == "unknown"} | ((set(case.pro) | set(case.con)) - situation.keys())
        asked = {f for f, s in situation.items() if s == "unknown"}      # raised here, but not known; others were never mentioned
        winning, losing = (case.pro, case.con) if case.outcome == "pro" else (case.con, case.pro)
        sides = {f: s for c in (case,) for s, fs in (("pro", c.pro), ("con", c.con)) for f in fs}
        shared = sorted(present & (set(case.pro) | set(case.con)))
        lacking = sorted(set(winning) - present - unknown)              # the winner relied on it and it is absent here
        extra = sorted(present - set(sides))                             # present here, not considered there
        weaker = sorted(set(losing) - present - unknown)                 # the loser had it there and it is absent here: stronger now
        open_factors = sorted(unknown & set(sides))
        force, why = self._force(case, context)
        overruled = [t for t in case.treatment if t["type"] == "overruled" and (context.assessment_date is None or t["on"] <= context.assessment_date)]
        later = context.assessment_date is not None and case.decided_on > context.assessment_date
        reason = f"overruled by {overruled[0]['by']} on {overruled[0]['on']}" if overruled else "decided after the assessment date" if later else "" if set(winning) & (present | asked) else "shares no factor the winner relied on"
        distinctions = [f"{f} supported the {case.outcome} side there and is absent here" for f in lacking] + [f"{f} is present here and was not considered there" for f in extra]
        strength = "a_fortiori" if not lacking and not extra and not open_factors else "open" if not lacking and not extra else "distinguishable"
        return {"case_id": case.case_id, "court": case.court, "decided_on": case.decided_on.isoformat(), "favours": case.outcome, "holding": case.holding, "usable": not reason, "reason": reason or None,
                "authority": force, "authority_reason": why, "shared_factors": shared, "distinctions": distinctions, "stronger_here": [f"{f} supported the other side there and is absent here" for f in weaker],
                "depends_on_unknown": open_factors, "analogy": strength, "treatment": [{**t, "on": t["on"].isoformat()} for t in case.treatment]}

    def _force(self, case: Precedent, context: LegalContext) -> tuple[str, str]:
        """Binding only when it is stated and the court belongs to this legal system; otherwise persuasive or unknown."""
        if context.jurisdiction is None:
            return "unknown", "no jurisdiction was given"
        if case.jurisdiction not in self._s.within(context.jurisdiction):
            return "persuasive", f"decided under the law of {case.jurisdiction}"
        if case.binding is None:
            return "unknown", "it is not stated whether this court's decisions bind here"
        return ("binding", "stated as binding for this court") if case.binding else ("persuasive", "stated as not binding")

    @staticmethod
    def _values(cases: Sequence[Precedent], usable: set[str]) -> list[dict[str, Any]]:
        """Which values a usable case put first, as its parties can argue; two cases may point in opposite directions."""
        return [{"case_id": c.case_id, "preferred": list(c.values), "for_side": c.outcome} for c in sorted(cases, key=lambda c: c.case_id) if c.case_id in usable and c.values]


__all__ = ["CaseReasoner"]

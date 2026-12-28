"""Acceptance criteria in EARS-style form, and their mapping to Verification's formal types.

Nothing is invented: a criterion copies conditions, outcome and bounds from its requirement, and lists what is missing as
``unresolved``.  The formal export covers only what a stated numeric bound supports; predicates compare declared data and
never evaluate text.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

from src.utils import normative_text as nt

from ..specification_types import BINDING_KINDS, Criterion, Measure, Requirement, load_template
from ..utils.specification_errors import SpecificationValidationError
from ..utils.specification_helpers import bounds, next_id, states_bound, to_base

_PATTERN_OF = {"event": "event_driven", "state": "state_driven", "option": "optional_feature", "if": "unwanted_behaviour"}


class CriteriaBuilder:
    def __init__(self) -> None:
        self._t = load_template("acceptance_criteria.yaml")

    def derive(self, requirements: Iterable[Requirement], findings: Sequence[Mapping[str, Any]], used: Iterable[str] = ()) -> list[Criterion]:
        """One criterion per stated bound, or one for the outcome when the requirement states no bound."""
        ids, out = list(used), []
        for req in requirements:
            if req.kind not in BINDING_KINDS or req.info_status == "rejected":
                continue
            own = [f for f in findings if f["subject"] == req.id]
            for measure in [m for m in req.measures if states_bound(m)] or [None]:
                ids.append(next_id("AC", ids))
                out.append(self._criterion(ids[-1], req, measure, own))
        return out

    def _criterion(self, cid: str, req: Requirement, measure: Optional[Measure], findings: Sequence[Mapping[str, Any]]) -> Criterion:
        by_kind: dict[str, list[str]] = {}
        for c in req.conditions:
            by_kind.setdefault(c["kind"], []).append(c["text"])
        kinds = [k for k in _PATTERN_OF if k in by_kind]
        pattern = "ubiquitous" if not kinds else _PATTERN_OF[kinds[0]] if len(kinds) == 1 else "complex"
        trigger = "; ".join(by_kind.get("event", []) + by_kind.get("if", [])) or None
        limits = by_kind.get("proviso", []) + by_kind.get("exception", []) + by_kind.get("override", [])
        precondition = "; ".join(by_kind.get("state", []) + by_kind.get("option", [])) or None
        if pattern == "complex" and (trigger is None or precondition is None):
            pattern = "event_driven" if trigger else "state_driven"
        lang = req.language or "en"
        expected = nt.main_clause(req.statement, nt.conditions(req.statement, lang)) or req.statement
        shown = expected[0].lower() + expected[1:] if pattern != "ubiquitous" and expected[1:2].islower() else expected
        text = self._t["patterns"][pattern].format(precondition=precondition, trigger=trigger, response=shown, measure=measure.text if measure else "")
        if limits:
            precondition = "; ".join(filter(None, (precondition, *limits)))
            text = f"{text}, {'; '.join(limits)}"
        text = text[:1].upper() + text[1:]
        unresolved = [f["question"] or f["message"] for f in findings if f["severity"] in ("blocking", "major") and f["code"] in
                      ("vague_term", "escape_clause", "placeholder", "missing_threshold", "nonbinding_wording", "missing_actor", "multiple_obligations")
                      or f["code"] == "unstated_relation" and measure is not None and measure.relation is None]
        method = self._t["verification_methods"][req.category]
        return Criterion(cid, req.id, pattern, text.rstrip(".") + ".", expected, precondition, trigger, measure, method, self._t["evidence"][method], tuple(dict.fromkeys(unresolved))[:32])

    # ------------------------------------------------------------------ formal mapping
    def formal_properties(self, criteria: Iterable[Criterion]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Declarative property candidates for bounded criteria, and the criteria that have no formal form with the reason."""
        properties, skipped = [], []
        for c in criteria:
            b = bounds(c.measure) if c.measure is not None else None
            if b is None or not c.complete:
                skipped.append({"criterion_id": c.id, "reason": "open questions" if not c.complete else "no stated numeric bound"})
                continue
            low, high = (None if abs(v) == float("inf") else v for v in b[1:3])
            properties.append({"criterion_id": c.id, "name": f"{c.requirement_id}.{c.id}", "property_pattern": self._t["property_patterns"][c.pattern], "scope": "globally",
                               "variable": (c.measure.metric if c.measure and c.measure.metric else c.id), "dimension": b[0], "low": low, "high": high, "low_open": b[3], "high_open": b[4],
                               "trigger": c.trigger, "precondition": c.precondition, "status": "candidate, not verified"})
        return properties, skipped

    @staticmethod
    def to_formal_specification(name: str, properties: Sequence[Mapping[str, Any]]) -> Any:
        """Verification's ``FormalSpecification`` with one invariant per property over a state ``{variable: base-unit value}``.

        The invariants state the bound itself.  Triggers and preconditions stay descriptive: whoever builds the transition
        system decides in which states they hold.
        """
        from src.agents.verification.formal.specifications import FormalSpecification, Invariant

        if not properties:
            raise SpecificationValidationError("There is no criterion with a stated numeric bound")
        return FormalSpecification(name=name, invariants=tuple(Invariant(p["name"], _bound_predicate(dict(p)), description=str(p["property_pattern"])) for p in properties))


def measure_holds(measure: Measure, value: float, unit: Optional[str]) -> bool:
    """Whether an observed value satisfies the bound; an observation in another dimension is an error, not a failure."""
    b = bounds(measure)
    if b is None:
        raise SpecificationValidationError("The criterion has no exact bound to compare with")
    dimension, observed = to_base(value, unit)
    if dimension != b[0]:
        raise SpecificationValidationError("The observation has another dimension than the criterion", context={"observed": dimension, "required": b[0]})
    return _within(observed, b[1], b[2], b[3], b[4])


def _within(x: float, low: float, high: float, low_open: bool, high_open: bool) -> bool:
    return (x > low if low_open else x >= low) and (x < high if high_open else x <= high)


def _bound_predicate(p: Mapping[str, Any]) -> Any:
    low, high = (float("-inf") if p["low"] is None else p["low"]), (float("inf") if p["high"] is None else p["high"])
    return lambda state: _within(float(state[p["variable"]]), low, high, p["low_open"], p["high_open"])


__all__ = ["CriteriaBuilder", "measure_holds"]

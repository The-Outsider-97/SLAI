"""Testable hypotheses: estimand, direction, smallest meaningful effect, falsification criterion, rivals.

This module structures and validates a hypothesis; it does **not** interpret natural language (Knowledge/Language own
semantic interpretation and literature) and invents no data, citation or prior.  A hypothesis is *confirmatory-ready*
only when every element needed for a preregistered test is stated explicitly (Nosek et al. 2018); otherwise it is
reported as exploratory together with the list of missing elements.

Potential-outcomes framing (Rubin 1974): the estimand is a contrast ``E[Y(treatment)] - E[Y(comparator)]`` over a named
population and experimental unit, with the endpoint expressed in an explicit unit.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any

from ..experimentation_types import (
    AnalysisMode,
    Endpoint,
    Estimand,
    ExperimentationSettings,
    Hypothesis,
    HypothesisType,
    OutcomeType,
)
from ..utils.experimentation_errors import InvalidProtocolError
from ..utils.experimentation_helpers import convert, fields, number, one_of, same_dimension, sequence, text

_REQUIRED = ("question", "null", "alternative", "type", "population", "unit", "intervention", "comparator", "endpoint", "direction")
_OPTIONAL = ("smallest_effect", "smallest_effect_unit", "falsification_criterion", "assumptions", "competing_explanations", "scope")
_CONFIRMATORY_NEEDS = ("smallest_effect", "smallest_effect_unit", "falsification_criterion", "assumptions", "competing_explanations")
_SCOPES = ("ITT", "per_protocol", "CACE")


class HypothesisEngine:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings

    # ------------------------------------------------------------------ parsing
    def parse(self, raw: Any, endpoints: Mapping[str, Endpoint], mode: AnalysisMode) -> Hypothesis:
        """Strictly validate ``raw``; a confirmatory hypothesis must state every preregistration element."""
        data = fields(raw, _REQUIRED, _OPTIONAL, "hypothesis")
        cap = self._s.protocol.max_text_chars
        kind = HypothesisType(one_of(data["type"], [t.value for t in HypothesisType], "hypothesis.type"))
        endpoint_name = text(data["endpoint"], "hypothesis.endpoint", 96)
        if endpoint_name not in endpoints:
            raise InvalidProtocolError("Primary endpoint is not a declared endpoint", context={"field": "hypothesis.endpoint"})
        endpoint = endpoints[endpoint_name]
        if endpoint.role != "primary":
            raise InvalidProtocolError("The hypothesis endpoint must be the primary endpoint", context={"field": "hypothesis.endpoint"})
        direction = one_of(data["direction"], ("greater", "less", "two_sided"), "hypothesis.direction")
        if kind in (HypothesisType.EQUIVALENCE, HypothesisType.TWO_SIDED) and direction != "two_sided":
            raise InvalidProtocolError("Equivalence and two-sided hypotheses require direction 'two_sided'")
        if kind in (HypothesisType.SUPERIORITY, HypothesisType.NON_INFERIORITY) and direction == "two_sided":
            raise InvalidProtocolError("Superiority and non-inferiority require a direction ('greater' or 'less')")
        if endpoint.direction != direction:
            raise InvalidProtocolError("Hypothesis direction must equal the primary endpoint direction")
        if mode is AnalysisMode.CONFIRMATORY:
            missing = [name for name in _CONFIRMATORY_NEEDS if name not in data]
            if missing:
                raise InvalidProtocolError("A confirmatory hypothesis must state every preregistration element", context={"missing": ",".join(missing)})
        scope = one_of(data.get("scope", "ITT"), _SCOPES, "hypothesis.scope")
        effect_unit = text(data.get("smallest_effect_unit", endpoint.unit), "hypothesis.smallest_effect_unit", 32)
        if not same_dimension(effect_unit, endpoint.unit):
            raise InvalidProtocolError("smallest_effect_unit is not commensurable with the endpoint unit")
        raw_effect = number(data.get("smallest_effect", 0.0), 0.0, 1e15, "hypothesis.smallest_effect")
        # Everything downstream is expressed in the endpoint's own unit.
        effect = convert(raw_effect, effect_unit) / convert(1.0, endpoint.unit)
        if kind in (HypothesisType.EQUIVALENCE, HypothesisType.NON_INFERIORITY) and effect <= 0.0:
            raise InvalidProtocolError("Equivalence and non-inferiority require a strictly positive predeclared margin")
        if endpoint.type is OutcomeType.BINARY and effect >= 1.0:
            raise InvalidProtocolError("A risk-difference threshold must be below 1")
        assumptions = tuple(text(a, "hypothesis.assumptions", cap) for a in sequence(data.get("assumptions", []), 0, 32, "hypothesis.assumptions"))
        rivals = tuple(text(a, "hypothesis.competing_explanations", cap) for a in sequence(data.get("competing_explanations", []), 0, 32, "hypothesis.competing_explanations"))
        if mode is AnalysisMode.CONFIRMATORY and not rivals:
            raise InvalidProtocolError("A confirmatory hypothesis must list at least one competing explanation")
        estimand = Estimand(
            summary="proportion" if endpoint.type is OutcomeType.BINARY else "mean", contrast="treatment_minus_comparator", scope=scope,
            population=text(data["population"], "hypothesis.population", cap), unit=text(data["unit"], "hypothesis.unit", 96),
            treatment=text(data["intervention"], "hypothesis.intervention", 96), comparator=text(data["comparator"], "hypothesis.comparator", 96),
            endpoint=endpoint_name,
        )
        return Hypothesis(
            question=text(data["question"], "hypothesis.question", cap), null=text(data["null"], "hypothesis.null", cap),
            alternative=text(data["alternative"], "hypothesis.alternative", cap), kind=kind, mode=mode, estimand=estimand,
            direction=direction, smallest_effect=effect, smallest_effect_unit=endpoint.unit,
            falsification_criterion=text(data.get("falsification_criterion", "not stated"), "hypothesis.falsification_criterion", cap),
            assumptions=assumptions, competing_explanations=rivals, intervention=estimand.treatment, comparator=estimand.comparator,
        )

    # ------------------------------------------------------------------ formulation report
    def formulate(self, raw: Any, endpoints: Mapping[str, Endpoint]) -> dict[str, Any]:
        """Validate and report readiness. Never raises for *missing preregistration elements*: those make it exploratory."""
        missing = [name for name in _CONFIRMATORY_NEEDS if not isinstance(raw, Mapping) or name not in raw]
        if isinstance(raw, Mapping) and not raw.get("competing_explanations"):
            missing = sorted(set(missing) | {"competing_explanations"})
        mode = AnalysisMode.CONFIRMATORY if not missing else AnalysisMode.EXPLORATORY
        hypothesis = self.parse(raw, endpoints, mode)
        return {
            "hypothesis": hypothesis.to_dict(), "mode": mode.value, "confirmatory_ready": not missing,
            "missing_for_confirmatory": missing, "decision_rule": self.decision_rule(hypothesis),
            "notes": ["Exploratory hypotheses cannot support a confirmatory claim; preregister a separate confirmatory test."] if missing else [],
        }

    @staticmethod
    def decision_rule(h: Hypothesis) -> str:
        """Deterministic textual restatement of the formal decision rule (for the report; not an interpretation)."""
        sign = "" if h.direction != "less" else "(-1) x "
        d = h.smallest_effect
        if h.kind is HypothesisType.SUPERIORITY:
            return f"Reject H0 when the multiplicity-adjusted one-sided p-value for {sign}effect > 0 is <= alpha; the effect is called practically relevant only if the confidence interval's oriented lower bound is >= {d:g}."
        if h.kind is HypothesisType.NON_INFERIORITY:
            return f"Claim non-inferiority only if the oriented lower confidence bound exceeds -{d:g} (one-sided test of effect > -{d:g})."
        if h.kind is HypothesisType.EQUIVALENCE:
            return f"Claim equivalence only if both one-sided tests (TOST) reject at alpha, i.e. the interval lies inside (-{d:g}, {d:g})."
        return "Reject H0: effect = 0 when the multiplicity-adjusted two-sided p-value is <= alpha; practical relevance is judged separately."


__all__ = ["HypothesisEngine"]

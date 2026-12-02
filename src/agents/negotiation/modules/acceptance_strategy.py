"""Acceptance strategy: the "A" of the BOA decomposition (Baarslag et al., 2014).

Decides whether a received complete offer should be *recommended for acceptance*.  The result is a
:class:`StrategyDecision`; it is a recommendation, never a party acceptance and never an authorised
commitment (those are recorded by ``negotiation_protocol`` and ``negotiation_agreement``).

Hard gates run before any strategy rule and cannot be overridden by it:

1. the offer must be complete and satisfy every domain constraint;
2. the party's preference profile must be complete, and -- unless
   ``preferences.unconfirmed_blocks_acceptance`` is disabled -- confirmed or elicited from the user
   (estimated preferences can support a counter-offer but never an accept recommendation);
3. the offer's utility must reach the effective floor (reservation, or BATNA when higher and respected).

Rules (Baarslag, Hindriks & Jonker 2014):

* ``ac_next``  -- accept when the offer is at least as good as the party's own next bid;
* ``ac_const`` -- accept when the offer reaches ``constant_threshold`` times the best feasible utility;
* ``ac_time``  -- accept any floor-feasible offer from normalised time ``time_threshold`` on;
* ``ac_combi`` -- ``ac_next`` or the time rule.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping
from typing import Any

from ..negotiation_types import DecisionKind, NegotiationSettings, StrategyDecision
from ..utils.negotiation_errors import NegotiationValidationError
from ..utils.negotiation_helpers import EPSILON, number, one_of
from .preference_model import PreferenceModel

_RULES = ("ac_next", "ac_const", "ac_time", "ac_combi")


class AcceptanceStrategy:
    def __init__(self, settings: NegotiationSettings) -> None:
        self._cfg = settings.strategy.acceptance
        self._block_unconfirmed = settings.preferences.unconfirmed_blocks_acceptance

    def decide(
        self,
        prefs: PreferenceModel,
        offer: Mapping[str, Any],
        t: float,
        *,
        next_bid_utility: float | None,
        best_utility: float | None,
        rule: str | None = None,
    ) -> StrategyDecision:
        rule = one_of(rule or self._cfg.default, _RULES, "acceptance rule")
        t = number(t, 0.0, 1.0, "t")
        if set(offer) != set(prefs.domain.names):
            return StrategyDecision(DecisionKind.CLARIFY, ("offer_incomplete",), None, {"outstanding": sorted(set(prefs.domain.names) - set(offer))})
        try:
            terms = prefs.domain.terms(offer)
        except NegotiationValidationError:
            return StrategyDecision(DecisionKind.REJECT, ("offer_outside_domain",))
        violated = prefs.domain.violations(terms)
        if violated:
            return StrategyDecision(DecisionKind.REJECT, ("constraint_violated",), None, {"constraints": violated})
        if not prefs.complete:
            return StrategyDecision(DecisionKind.CLARIFY, ("preferences_incomplete",), None, {"missing": list(prefs.missing)})
        utility = prefs.utility(terms)
        floor, source = prefs.floors(respect_batna=self._cfg.respect_batna)
        info = {"rule": rule, "offer_utility": utility, "floor": floor, "floor_source": source, "t": t}
        if utility + EPSILON < floor:
            return StrategyDecision(DecisionKind.COUNTER, (f"below_{source}",), None, info)
        met = self._rule_met(rule, utility, t, next_bid_utility, best_utility)
        if not met:
            return StrategyDecision(DecisionKind.COUNTER, (f"{rule}_not_met",), None, info)
        if self._block_unconfirmed and not prefs.confirmed:
            return StrategyDecision(DecisionKind.REVIEW, ("preferences_unconfirmed", f"{rule}_met"), None, info)
        return StrategyDecision(DecisionKind.ACCEPT, (f"{rule}_met",), dict(terms), info)

    def _rule_met(self, rule: str, utility: float, t: float, next_bid: float | None, best: float | None) -> bool:
        next_ok = next_bid is not None and utility + EPSILON >= next_bid
        const_ok = best is not None and utility + EPSILON >= self._cfg.constant_threshold * best
        time_ok = t + EPSILON >= self._cfg.time_threshold
        return {"ac_next": next_ok, "ac_const": const_ok, "ac_time": time_ok, "ac_combi": next_ok or time_ok}[rule]


__all__ = ["AcceptanceStrategy"]

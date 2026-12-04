"""Own-party preferences: utility, interactions, reservation value, BATNA and elicitation.

Model
-----
Utility of a complete offer ``x`` is ``u(x) = sum_i w_i * s_i(x_i) + sum_k b_k * 1[when_k holds]``
with every ``s_i`` in [0, 1] and every weight non-negative.  For a *complete* profile the weights
(issue weights plus interaction weights) sum to one, so ``u`` lies in [0, 1].  Additive utility is
appropriate when issues are preferentially independent; dependencies are expressed through an
explicitly bounded number of interaction terms (``preferences.max_interactions``).

Three notions are kept apart on purpose:

* ``origin``      -- where the numbers come from (confirmed, elicited or estimated);
* ``reservation`` -- the party's own acceptance threshold in utility units;
* ``batna``       -- the utility of the party's outside alternative.

A reservation value is never inferred from a BATNA (or the reverse), and a counterpart's private
limit is never an input here: counterpart beliefs live in ``opponent_model``.

References: Faratin, Sierra & Jennings (2002) for additive multi-issue utility; Baarslag & Gerding
(2015) motivate incremental elicitation of missing own-user preferences.  This module implements a
simple impact-ordered elicitation heuristic, not the optimal elicitation policy of that paper.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum
from typing import Any

from ..negotiation_types import EvidenceOrigin, IssueDomain, NegotiationSettings
from ..utils.negotiation_errors import NegotiationUtilityError, NegotiationValidationError
from ..utils.negotiation_helpers import EPSILON, fields, identifier, number, same_value, sequence, utility_value

_DIRECTIONS = ("increasing", "decreasing")


@dataclass(frozen=True)
class Interaction:
    when: Mapping[str, Any]
    weight: float


@dataclass(frozen=True)
class PreferenceModel:
    domain: IssueDomain
    weights: Mapping[str, float]                 # known issues only
    scores: Mapping[str, tuple[float, ...]]      # aligned with ``domain.issue(name).values``
    interactions: tuple[Interaction, ...]
    reservation: float | None
    batna: float | None
    batna_ref: str | None
    origin: EvidenceOrigin

    # ------------------------------------------------------------------ construction
    @classmethod
    def parse(cls, domain: IssueDomain, raw: Any, settings: NegotiationSettings) -> "PreferenceModel":
        fields(raw, ["issues"], ["interactions", "reservation", "batna", "batna_ref", "origin"], "preferences")
        known = raw["issues"]
        if not isinstance(known, Mapping) or not set(known) <= set(domain.names):
            raise NegotiationValidationError("Preferences reference an unknown issue")
        weights: dict[str, float] = {}
        scores: dict[str, tuple[float, ...]] = {}
        for name, entry in known.items():
            issue = domain.issue(name)
            fields(entry, ["weight"], ["scores", "direction"], name)
            if ("scores" in entry) == ("direction" in entry):
                raise NegotiationUtilityError("Give exactly one of scores or direction", context={"issue": name})
            weights[name] = number(entry["weight"], 0.0, 1.0, name)
            scores[name] = cls._scores(issue, entry)
        interactions = []
        for term in sequence(raw.get("interactions", []), 0, settings.preferences.max_interactions, "interactions"):
            fields(term, ["when", "weight"], (), "interaction")
            when = domain.terms(term["when"], partial=True)
            interactions.append(Interaction(when, number(term["weight"], 0.0, 1.0, "interaction")))
        total = fsum(weights.values()) + fsum(i.weight for i in interactions)
        complete = set(known) == set(domain.names)
        if (complete and abs(total - 1.0) > EPSILON) or (not complete and total > 1.0 + EPSILON):
            raise NegotiationUtilityError("Preference weights must sum to one (or to at most one while incomplete)")
        origin = raw.get("origin", EvidenceOrigin.ESTIMATED.value)
        try:
            origin = EvidenceOrigin(origin)
        except ValueError as exc:
            raise NegotiationValidationError("Unknown evidence origin", cause=exc) from exc
        reservation = utility_value(raw["reservation"], "reservation") if "reservation" in raw else None
        batna = utility_value(raw["batna"], "batna") if "batna" in raw else None
        batna_ref = identifier(raw["batna_ref"], "batna_ref") if "batna_ref" in raw else None
        return cls(domain, weights, scores, tuple(interactions), reservation, batna, batna_ref, origin)

    @staticmethod
    def _scores(issue: Any, entry: Mapping[str, Any]) -> tuple[float, ...]:
        if "direction" in entry:
            if issue.is_text or entry["direction"] not in _DIRECTIONS:
                raise NegotiationUtilityError("direction requires a numeric issue and increasing/decreasing", context={"issue": issue.name})
            low, high = min(map(float, issue.values)), max(map(float, issue.values))
            span = high - low or 1.0
            base = [(float(v) - low) / span for v in issue.values]
            return tuple(base if entry["direction"] == "increasing" else [1.0 - b for b in base])
        raw = entry["scores"]
        if isinstance(raw, Mapping):
            if not issue.is_text or set(raw) != set(issue.values):
                raise NegotiationUtilityError("Score mapping must cover exactly the issue values", context={"issue": issue.name})
            return tuple(utility_value(raw[v], issue.name) for v in issue.values)
        values = sequence(raw, issue.size, issue.size, issue.name)
        return tuple(utility_value(v, issue.name) for v in values)

    # ------------------------------------------------------------------ status
    @property
    def missing(self) -> tuple[str, ...]:
        names = [n for n in self.domain.names if n not in self.weights]
        if self.reservation is None:
            names.append("reservation")
        return tuple(names)

    @property
    def complete(self) -> bool:
        return not self.missing

    @property
    def confirmed(self) -> bool:
        return self.origin in (EvidenceOrigin.CONFIRMED, EvidenceOrigin.ELICITED)

    def elicitation_requests(self, settings: NegotiationSettings) -> list[dict[str, Any]]:
        """Impact-ordered questions for the *own user*; bounded by ``max_elicitation_questions``."""
        unknown_issues = [n for n in self.domain.names if n not in self.weights]
        spare = max(0.0, 1.0 - fsum(self.weights.values()) - fsum(i.weight for i in self.interactions))
        share = spare / len(unknown_issues) if unknown_issues else 0.0
        asks: list[tuple[float, dict[str, Any]]] = []
        if self.reservation is None:
            asks.append((1.0, {"item": "reservation", "reason": "hard_acceptance_limit_required"}))
        for name in unknown_issues:
            asks.append((max(share, EPSILON), {"item": "issue", "issue": name, "reason": "weight_and_value_scores_missing"}))
        if self.batna is None and self.reservation is not None:
            asks.append((EPSILON, {"item": "batna", "reason": "outside_alternative_not_declared"}))
        asks.sort(key=lambda pair: -pair[0])
        return [dict(entry, impact=round(impact, 6)) for impact, entry in asks[: settings.preferences.max_elicitation_questions]]

    # ------------------------------------------------------------------ utility
    def _matches(self, when: Mapping[str, Any], terms: Mapping[str, Any]) -> bool:
        return all(k in terms and same_value(terms[k], v) for k, v in when.items())

    def utility(self, terms: Mapping[str, Any]) -> float:
        """Utility of a complete offer under a complete profile."""
        if not self.complete:
            raise NegotiationUtilityError("Utility needs a complete preference profile")
        if set(terms) != set(self.domain.names):
            raise NegotiationUtilityError("Utility needs a complete offer")
        total = 0.0
        for name, weight in self.weights.items():
            issue = self.domain.issue(name)
            total += weight * self.scores[name][issue.index_of(terms[name])]
        total += fsum(i.weight for i in self.interactions if self._matches(i.when, terms))
        return min(1.0, max(0.0, total))

    def utility_bounds(self, terms: Mapping[str, Any]) -> tuple[float, float]:
        """Best/worst utility over every completion of a partial offer (known issues only)."""
        lo = hi = 0.0
        for name, weight in self.weights.items():
            issue = self.domain.issue(name)
            if name in terms:
                s = self.scores[name][issue.index_of(terms[name])]
                lo, hi = lo + weight * s, hi + weight * s
            else:
                lo, hi = lo + weight * min(self.scores[name]), hi + weight * max(self.scores[name])
        for i in self.interactions:
            fixed_match = self._matches(i.when, terms)
            compatible = all(k not in terms or same_value(terms[k], v) for k, v in i.when.items())
            lo += i.weight if fixed_match else 0.0
            hi += i.weight if compatible else 0.0
        return min(1.0, max(0.0, lo)), min(1.0, max(0.0, hi))

    def floors(self, *, respect_batna: bool) -> tuple[float, str]:
        """Effective acceptance floor and which limit binds (``reservation`` or ``batna``)."""
        reservation = self.reservation if self.reservation is not None else 0.0
        if respect_batna and self.batna is not None and self.batna > reservation:
            return self.batna, "batna"
        return reservation, "reservation"


__all__ = ["Interaction", "PreferenceModel"]

"""Analytical bargaining references: the Nash bargaining solution and Rubinstein alternating offers.

These are *reference points for analysis and mediation*, not predictions of what a real counterpart
will do.  Both rest on strong assumptions that are stated in every result:

* **Nash solution** (Nash, 1950) -- maximises ``prod_i (u_i - d_i)`` over feasible outcomes with
  ``u_i > d_i``, computed as ``sum_i log(u_i - d_i)``.  It needs every party's *own* utility profile
  and disagreement point, so it can only be evaluated for profiles whose owners disclosed them (a
  neutral mediator with consent, or one party's own estimate of everybody, labelled as such).  The
  disagreement point is the profile's BATNA; when absent it defaults to zero and the result is
  flagged ``disagreement_assumed``.  The search is a bounded, seeded scan: ``exhaustive`` reports
  whether the whole domain was checked.  When no outcome gives every party a strictly positive gain
  the result is ``no_agreement_zone`` -- a valid outcome, not an error.
* **Rubinstein bargaining** (Rubinstein, 1982) -- two parties alternately propose splits of a unit
  pie with per-period discount factors ``delta_1, delta_2`` in (0, 1).  The unique subgame-perfect
  equilibrium gives the first proposer ``(1 - delta_2) / (1 - delta_1 * delta_2)`` and agreement in
  the first period.  Assumptions: infinite horizon, complete information, rational parties.

``pareto_front`` reuses the Optimization subsystem's ``ParetoEfficiency`` for dominance; only a
bounded number of de-duplicated utility vectors is passed to it and truncation is reported.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum
from typing import Any

from ..negotiation_types import IssueDomain, NegotiationSettings
from ..utils.negotiation_errors import NegotiationDependencyError, NegotiationUtilityError
from ..utils.negotiation_helpers import EPSILON, number, terms_key, terms_projection
from .preference_model import PreferenceModel


@dataclass(frozen=True)
class NashResult:
    status: str                                   # solved | no_agreement_zone
    terms: Mapping[str, Any] | None
    utilities: tuple[float, ...]
    disagreement: tuple[float, ...]
    log_welfare: float | None
    checked: int
    feasible: int
    exhaustive: bool
    disagreement_assumed: tuple[bool, ...]

    def projection(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "method": "nash_bargaining_solution",
            "terms": terms_projection(self.terms) if self.terms is not None else None,
            "utilities": list(self.utilities),
            "disagreement": list(self.disagreement),
            "log_welfare": self.log_welfare,
            "candidates_checked": self.checked,
            "feasible_found": self.feasible,
            "exhaustive": self.exhaustive,
            "disagreement_assumed": list(self.disagreement_assumed),
            "assumptions": ["parties' utility profiles and disagreement points are known", "bounded scan unless exhaustive"],
            "reference_only": True,
        }


@dataclass(frozen=True)
class FrontPoint:
    terms: Mapping[str, Any]
    utilities: tuple[float, ...]


@dataclass(frozen=True)
class Front:
    points: tuple[FrontPoint, ...]
    candidates: int
    considered: int
    truncated: bool
    exhaustive: bool

    def projection(self) -> dict[str, Any]:
        return {
            "points": [{"terms": terms_projection(p.terms), "utilities": list(p.utilities)} for p in self.points],
            "candidates_checked": self.candidates,
            "vectors_considered": self.considered,
            "frontier_truncated": self.truncated,
            "exhaustive": self.exhaustive,
        }


class BargainingEngine:
    def __init__(self, settings: NegotiationSettings) -> None:
        self._cfg = settings.bargaining
        self._pareto: Any = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def check_profiles(profiles: Sequence[PreferenceModel]) -> IssueDomain:
        if len(profiles) < 2:
            raise NegotiationUtilityError("At least two utility profiles are required")
        domain = profiles[0].domain
        for profile in profiles:
            if profile.domain.fingerprint != domain.fingerprint:
                raise NegotiationUtilityError("Utility profiles must share one issue domain")
            if not profile.complete:
                raise NegotiationUtilityError("Every utility profile must be complete")
        return domain

    def _scan(self, profiles: Sequence[PreferenceModel], seed: int) -> tuple[list[tuple[Mapping[str, Any], tuple[float, ...]]], int, bool]:
        domain = self.check_profiles(profiles)
        candidates, checked, exhaustive = domain.bounded_candidates(self._cfg.max_candidates, seed)
        return [(c, tuple(p.utility(c) for p in profiles)) for c in candidates], checked, exhaustive

    # ------------------------------------------------------------------ Nash
    @staticmethod
    def disagreement_point(profiles: Sequence[PreferenceModel], explicit: Sequence[float] | None = None) -> tuple[tuple[float, ...], tuple[bool, ...]]:
        """Disagreement utilities and whether each was assumed (zero) rather than declared (BATNA or explicit)."""
        if explicit is not None:
            if len(explicit) != len(profiles):
                raise NegotiationUtilityError("One disagreement value per profile is required")
            return tuple(number(v, 0.0, 1.0, "disagreement") for v in explicit), tuple(False for _ in profiles)
        return tuple(p.batna if p.batna is not None else 0.0 for p in profiles), tuple(p.batna is None for p in profiles)

    @staticmethod
    def welfare(utilities: Sequence[float], disagreement: Sequence[float], tolerance: float) -> float | None:
        """Log Nash welfare, or ``None`` when some party would not gain strictly more than its disagreement value."""
        gains = [u - d for u, d in zip(utilities, disagreement)]
        if any(g <= tolerance for g in gains):
            return None
        return fsum(math.log(g) for g in gains)

    def nash(
        self,
        profiles: Sequence[PreferenceModel],
        *,
        seed: int,
        disagreement: Sequence[float] | None = None,
    ) -> NashResult:
        scanned, checked, exhaustive = self._scan(profiles, seed)
        d, assumed = self.disagreement_point(profiles, disagreement)
        best: tuple[float, tuple[tuple[str, Any], ...], Mapping[str, Any], tuple[float, ...]] | None = None
        feasible = 0
        for terms, utilities in scanned:
            welfare = self.welfare(utilities, d, self._cfg.zero_gain_tolerance)
            if welfare is None:
                continue
            feasible += 1
            entry = (welfare, terms_key(terms), terms, utilities)
            if best is None or welfare > best[0] + EPSILON or (abs(welfare - best[0]) <= EPSILON and entry[1] < best[1]):
                best = entry
        if best is None:
            return NashResult("no_agreement_zone", None, (), d, None, checked, 0, exhaustive, assumed)
        return NashResult("solved", dict(best[2]), best[3], d, best[0], checked, feasible, exhaustive, assumed)

    # ------------------------------------------------------------------ Pareto front
    def pareto_front(self, profiles: Sequence[PreferenceModel], *, seed: int) -> Front:
        """Non-dominated feasible offers (maximising every party's utility), via Optimization ``ParetoEfficiency``."""
        scanned, checked, exhaustive = self._scan(profiles, seed)
        unique: dict[tuple[float, ...], Mapping[str, Any]] = {}
        for terms, utilities in sorted(scanned, key=lambda item: terms_key(item[0])):
            unique.setdefault(tuple(round(u, 9) for u in utilities), terms)
        ranked = sorted(unique.items(), key=lambda kv: (-fsum(kv[0]), kv[0]))
        truncated = len(ranked) > self._cfg.frontier_limit
        considered = ranked[: self._cfg.frontier_limit]
        pareto, candidate_type, objective_type, sense = self._pareto_types()
        names = [f"u{i}" for i in range(len(profiles))]
        objectives = [objective_type(name=n, sense=sense.MAXIMIZE, linear={n: 1.0}) for n in names]
        items = [candidate_type(values=dict(terms), objectives=dict(zip(names, vector))) for vector, terms in considered]
        front = pareto.non_dominated(items, objectives)
        points = sorted(
            (FrontPoint(dict(c.values), tuple(c.objectives[n] for n in names)) for c in front),
            key=lambda p: (-fsum(p.utilities), terms_key(p.terms)),
        )
        return Front(tuple(points), checked, len(considered), truncated, exhaustive)

    def _pareto_types(self) -> tuple[Any, Any, Any, Any]:
        try:
            from src.agents.optimization.modules.pareto_efficiency import Candidate, ParetoEfficiency
            from src.agents.optimization.optimization_types import Objective, ObjectiveSense
        except Exception as exc:  # pragma: no cover - dependency presence is verified by tests
            raise NegotiationDependencyError("Optimization Pareto services are unavailable", cause=exc) from exc
        if self._pareto is None:
            self._pareto = ParetoEfficiency()
        return self._pareto, Candidate, Objective, ObjectiveSense

    # ------------------------------------------------------------------ Rubinstein
    @staticmethod
    def rubinstein(delta_first: float, delta_second: float, *, pie: float = 1.0) -> dict[str, Any]:
        d1 = number(delta_first, EPSILON, 1.0 - EPSILON, "delta_first")
        d2 = number(delta_second, EPSILON, 1.0 - EPSILON, "delta_second")
        size = number(pie, EPSILON, 1e12, "pie")
        first = (1.0 - d2) / (1.0 - d1 * d2)
        return {
            "method": "rubinstein_alternating_offers",
            "first_proposer_share": first * size,
            "second_proposer_share": (1.0 - first) * size,
            "agreement_period": 1,
            "assumptions": ["infinite horizon", "complete information", "rational parties", "constant per-period discount factors"],
            "reference_only": True,
        }


__all__ = ["BargainingEngine", "Front", "FrontPoint", "NashResult"]

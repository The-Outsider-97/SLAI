"""Bidding strategy: the "B" of the BOA decomposition (Baarslag et al., 2014).

Given the party's own utility model and the normalised time ``t`` in [0, 1], the strategy chooses
the next offer in two steps:

1. **Target utility** -- time-dependent concession (Faratin, Sierra & Jennings, 1998):
   ``target(t) = r + (u_max - r) * (1 - t ** (1 / beta))`` where ``r`` is the effective floor
   (reservation, or the BATNA when it is higher and respected) and ``u_max`` the best feasible utility
   found.  ``beta < 1`` is Boulware (holds firm), ``beta = 1`` linear, ``beta > 1`` Conceder;
   ``hardline`` never concedes.
2. **Offer selection** -- among feasible offers, those inside ``tradeoff_band`` of the target are
   equally good for the proposer; with ``tradeoff`` enabled and a usable opponent estimate the one
   with the highest *estimated* opponent utility wins (multi-issue trade-off, Faratin et al. 2002).
   Without an estimate the offer closest to the target wins.

The search is bounded: at most ``max_candidates`` indices of the (possibly astronomically large)
domain are scanned with a deterministic seed, then ``refinement_steps`` single-issue local-search
steps improve the choice.  The result reports how many candidates were checked and whether the
search was exhaustive, so a caller never mistakes a sampled optimum for a proven one.  An offer
below the floor is never produced; when none exists the strategy reports so instead.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..negotiation_types import NegotiationSettings
from ..utils.negotiation_errors import NegotiationUtilityError
from ..utils.negotiation_helpers import EPSILON, number, one_of, terms_key, terms_projection
from .preference_model import PreferenceModel

_PROFILES = ("hardline", "linear", "boulware", "conceder", "time_dependent")


@dataclass(frozen=True)
class Bid:
    """Recommended next offer, or ``terms=None`` when no feasible offer reaches the floor."""

    terms: Mapping[str, Any] | None
    own_utility: float | None
    target: float
    floor: float
    floor_source: str
    best_utility: float | None
    opponent_estimate: float | None
    profile: str
    beta: float | None
    checked: int
    feasible: int
    exhaustive: bool

    def projection(self) -> dict[str, Any]:
        return {
            "terms": terms_projection(self.terms) if self.terms is not None else None,
            "own_utility": self.own_utility,
            "target_utility": self.target,
            "floor": self.floor,
            "floor_source": self.floor_source,
            "best_feasible_utility": self.best_utility,
            "opponent_estimate": self.opponent_estimate,
            "profile": self.profile,
            "beta": self.beta,
            "candidates_checked": self.checked,
            "feasible_found": self.feasible,
            "exhaustive": self.exhaustive,
        }


class BiddingStrategy:
    def __init__(self, settings: NegotiationSettings) -> None:
        self._cfg = settings.strategy.bidding
        self._respect_batna = settings.strategy.acceptance.respect_batna

    # ------------------------------------------------------------------ concession
    def beta(self, profile: str) -> float | None:
        profile = one_of(profile, _PROFILES, "bidding profile")
        return None if profile == "hardline" else float(self._cfg[f"beta_{profile}"])

    @staticmethod
    def concession(t: float, beta: float | None) -> float:
        """Fraction of the gap between ``u_max`` and the floor that has been conceded at time ``t``."""
        t = number(t, 0.0, 1.0, "t")
        if beta is None:
            return 0.0
        return min(1.0, max(0.0, t ** (1.0 / beta)))

    def target(self, t: float, best: float, floor: float, profile: str | None = None) -> float:
        floor = min(floor, best)
        beta = self.beta(profile or self._cfg.default)
        return best - (best - floor) * self.concession(t, beta)

    # ------------------------------------------------------------------ selection
    def propose(
        self,
        prefs: PreferenceModel,
        t: float,
        *,
        seed: int,
        profile: str | None = None,
        opponent: Callable[[Mapping[str, Any]], float] | None = None,
    ) -> Bid:
        if not prefs.complete:
            raise NegotiationUtilityError("Bidding needs a complete preference profile")
        profile = one_of(profile or self._cfg.default, _PROFILES, "bidding profile")
        floor, source = prefs.floors(respect_batna=self._respect_batna)
        candidates, checked, exhaustive = prefs.domain.bounded_candidates(self._cfg.max_candidates, seed)
        scored = [(prefs.utility(c), c) for c in candidates]
        viable = [(u, c) for u, c in scored if u + EPSILON >= floor]
        beta = self.beta(profile)
        if not viable:
            return Bid(None, None, floor, floor, source, max((u for u, _ in scored), default=None), None, profile, beta, checked, len(scored), exhaustive)
        best = max(u for u, _ in viable)
        target = self.target(t, best, floor, profile)
        band = self._cfg.tradeoff_band
        use_opponent = bool(self._cfg.tradeoff and opponent is not None)

        def key(entry: tuple[float, Mapping[str, Any]]) -> tuple[Any, ...]:
            u, terms = entry
            gap = abs(u - target)
            inside = gap <= band + EPSILON
            guess = opponent(terms) if (use_opponent and inside) else None
            return (0 if inside else 1, -guess if guess is not None else gap, gap, terms_key(terms))

        chosen = min(viable, key=key)
        if not exhaustive:
            chosen = self._refine(prefs, chosen, floor, key)
        guess = opponent(chosen[1]) if opponent is not None else None
        return Bid(dict(chosen[1]), chosen[0], target, floor, source, best, guess, profile, beta, checked, len(scored), exhaustive)

    def _refine(
        self,
        prefs: PreferenceModel,
        start: tuple[float, Mapping[str, Any]],
        floor: float,
        key: Callable[[tuple[float, Mapping[str, Any]]], tuple[Any, ...]],
    ) -> tuple[float, Mapping[str, Any]]:
        """Bounded single-issue hill climbing around the best sampled offer."""
        current = start
        names = prefs.domain.names
        for step in range(self._cfg.refinement_steps):
            issue = prefs.domain.issue(names[step % len(names)])
            improved = current
            for value in issue.values:
                if value == current[1][issue.name]:
                    continue
                terms = {**current[1], issue.name: value}
                if not prefs.domain.is_feasible(terms):
                    continue
                u = prefs.utility(terms)
                if u + EPSILON < floor:
                    continue
                if key((u, terms)) < key(improved):
                    improved = (u, terms)
            current = improved
        return current


__all__ = ["Bid", "BiddingStrategy"]

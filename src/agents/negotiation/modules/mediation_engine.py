"""Neutral mediation: a single-text proposal built from consenting parties' disclosed profiles.

The mediator never invents preferences.  It only uses profiles whose owners consented to disclosure
(``mediation.require_consent``); a missing consent yields ``consent_missing`` and nothing is
computed.  The proposal is the Nash-welfare maximiser of a bounded scan (see ``bargaining_engine``),
then improved by *package* coordinate ascent: up to ``max_package_size`` interacting issues are
re-optimised jointly while the others are held fixed, for at most ``max_package_iterations`` sweeps
and within an evaluation budget.  This is a deliberately modest take on the mediated-negotiation
literature (Klein et al., 2003 -- mediated single-text negotiation; Ito, Hattori & Klein, 2007 -- issue-package
search): it does not implement voting rounds, and it does not prove optimality unless the scan was
exhaustive (reported as ``exhaustive``).

Disclosure control: the mediator-private result holds every party's utility; ``party_view`` returns
what one party may see -- the recommended terms and that party's *own* utility only.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any

from ..negotiation_types import IssueDomain, NegotiationSettings
from ..utils.negotiation_errors import NegotiationUtilityError
from ..utils.negotiation_helpers import EPSILON, identifier, terms_key, terms_projection
from .bargaining_engine import BargainingEngine
from .preference_model import PreferenceModel


@dataclass(frozen=True)
class MediationResult:
    status: str                                   # proposed | no_agreement_zone | consent_missing
    parties: tuple[str, ...]
    terms: Mapping[str, Any] | None
    utilities: tuple[float, ...]
    welfare: float | None
    scan_welfare: float | None
    sweeps: int
    evaluations: int
    budget_exhausted: bool
    exhaustive: bool
    missing_consent: tuple[str, ...] = ()

    def projection(self) -> dict[str, Any]:
        """Mediator-private view (all utilities)."""
        return {
            "status": self.status,
            "method": "single_text_nash_with_package_ascent",
            "parties": list(self.parties),
            "terms": terms_projection(self.terms) if self.terms is not None else None,
            "utilities": dict(zip(self.parties, self.utilities)),
            "log_welfare": self.welfare,
            "scan_log_welfare": self.scan_welfare,
            "package_sweeps": self.sweeps,
            "package_evaluations": self.evaluations,
            "budget_exhausted": self.budget_exhausted,
            "exhaustive": self.exhaustive,
            "missing_consent": list(self.missing_consent),
            "recommendation_only": True,
        }

    def party_view(self, party: str) -> dict[str, Any]:
        """What ``party`` may see: the proposal and its own utility, never another party's."""
        if party not in self.parties:
            raise NegotiationUtilityError("Unknown party")
        if self.terms is None:
            return {"status": self.status, "terms": None}
        return {
            "status": self.status,
            "terms": terms_projection(self.terms),
            "own_utility": self.utilities[self.parties.index(party)],
            "exhaustive": self.exhaustive,
            "recommendation_only": True,
        }


class MediationEngine:
    def __init__(self, settings: NegotiationSettings, bargaining: BargainingEngine) -> None:
        self._cfg = settings.mediation
        self._zero_gain = settings.bargaining.zero_gain_tolerance
        self._bargaining = bargaining

    def mediate(
        self,
        profiles: Mapping[str, PreferenceModel],
        consents: Sequence[str],
        *,
        seed: int,
    ) -> MediationResult:
        parties = tuple(identifier(p, "party") for p in sorted(profiles))
        if len(parties) < 2:
            raise NegotiationUtilityError("Mediation needs at least two parties")
        missing = tuple(p for p in parties if p not in set(consents)) if self._cfg.require_consent else ()
        if missing:
            return MediationResult("consent_missing", parties, None, (), None, None, 0, 0, False, False, missing)
        ordered = [profiles[p] for p in parties]
        domain = self._bargaining.check_profiles(ordered)
        d, _ = self._bargaining.disagreement_point(ordered)
        start = self._bargaining.nash(ordered, seed=seed)
        if start.terms is None:
            return MediationResult("no_agreement_zone", parties, None, (), None, None, 0, start.checked, False, start.exhaustive)
        current = dict(start.terms)
        welfare = self._bargaining.welfare(start.utilities, d, self._zero_gain)
        scan_welfare = welfare
        evaluations = sweeps = 0
        exhausted = False
        if not start.exhaustive:
            budget = self._cfg.max_candidates * self._cfg.max_package_iterations
            for _ in range(self._cfg.max_package_iterations):
                sweeps += 1
                improved = False
                for size in range(1, min(self._cfg.max_package_size, len(domain.names)) + 1):
                    for names in combinations(domain.names, size):
                        pool = [domain.issue(n).values for n in names]
                        count = 1
                        for values in pool:
                            count *= len(values)
                        if count > self._cfg.max_candidates:
                            continue  # package too large for the per-package budget
                        if evaluations + count > budget:
                            exhausted = True
                            break
                        for combo in product(*pool):
                            evaluations += 1
                            trial = {**current, **dict(zip(names, combo))}
                            if not domain.is_feasible(trial):
                                continue
                            utilities = tuple(p.utility(trial) for p in ordered)
                            value = self._bargaining.welfare(utilities, d, self._zero_gain)
                            if value is not None and (value > welfare + EPSILON or (abs(value - welfare) <= EPSILON and terms_key(trial) < terms_key(current))):
                                if value > welfare + EPSILON:
                                    improved = True
                                current, welfare = trial, value
                    if exhausted:
                        break
                if exhausted or not improved:
                    break
        utilities = tuple(p.utility(current) for p in ordered)
        return MediationResult("proposed", parties, current, utilities, welfare, scan_welfare, sweeps, evaluations, exhausted, start.exhaustive)


__all__ = ["MediationEngine", "MediationResult"]

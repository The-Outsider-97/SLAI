"""Evidence-based estimates of a counterpart's preferences from its observed offers.

Everything produced here is a *belief* about the counterpart, derived only from offers that the
counterpart itself made inside the session.  It is labelled as such, never stored across sessions,
never treated as a fact about the counterpart's private limit, and never used for protected-attribute
or psychological inference.

Methods
-------
* **Frequency baseline** -- smoothed relative frequency of each issue value in the retained window.
  This is the conservative estimator and the fallback when the Bayesian one is not trusted.
* **Bayesian weight hypotheses** (adapted from Hindriks & Tykhonov, 2008).  A finite set of
  hypotheses about the counterpart's issue weights is updated with every observed offer.  The
  likelihood of an offer ``b`` made at normalised time ``t`` under hypothesis ``h`` is Gaussian in
  ``u_h(b)`` around the utility the counterpart would offer if it conceded linearly:
  ``1 - c * t`` (``c = opponent.assumed_concession_rate``).  Default hypotheses are "all issues
  equal" and "one issue dominant"; callers may *declare* their own hypotheses instead.
  Deviation from the paper: value scores are plug-in frequency estimates (empirical Bayes) rather
  than a second hypothesis dimension, and the concession model is linear.  The model is therefore a
  heuristic ranking aid, not a replication of the published algorithm.

Safeguards: the model abstains below ``opponent.min_observations``; the window bounds memory and ages
out stale evidence; drift (total-variation distance between old and recent offers above
``opponent.drift_threshold``) discards the old half and lowers confidence; zero likelihoods are
floored by ``opponent.probability_floor`` before normalisation in log space.

Reference: Baarslag, Hendrikx, Hindriks & Jonker (2016) survey of opponent modelling techniques.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import fsum
from typing import Any

from ..negotiation_types import IssueDomain, NegotiationSettings
from ..utils.negotiation_errors import NegotiationUtilityError
from ..utils.negotiation_helpers import EPSILON, fields, identifier, log_sum_exp, number, sequence
from .preference_model import PreferenceModel


@dataclass(frozen=True)
class OpponentEstimate:
    """Result of one estimation pass. ``predict`` is ``None`` whenever the model abstains."""

    usable: bool
    source: str                                   # insufficient_evidence | frequency | weight_hypotheses | declared_hypotheses
    observations: int
    confidence: float
    drift: bool
    posterior: tuple[tuple[str, float], ...]
    predict: Callable[[Mapping[str, Any]], float] | None
    origin: str = "belief"

    def summary(self) -> dict[str, Any]:
        return {
            "origin": self.origin,
            "source": self.source,
            "usable": self.usable,
            "observations": self.observations,
            "confidence": round(self.confidence, 6),
            "drift": self.drift,
            "posterior": [[name, round(p, 6)] for name, p in self.posterior],
        }


@dataclass(frozen=True)
class _Hypothesis:
    name: str
    prior: float
    model: PreferenceModel | None = None          # declared hypotheses carry their own utility model
    weights: Mapping[str, float] | None = None    # default hypotheses use these weights with frequency scores


class OpponentModel:
    """Per-(session, counterpart) belief state. Not shared across sessions."""

    def __init__(self, domain: IssueDomain, settings: NegotiationSettings) -> None:
        self._domain = domain
        self._cfg = settings.opponent
        self._window: deque[tuple[float, dict[str, Any]]] = deque(maxlen=self._cfg.window)
        self._declared: tuple[_Hypothesis, ...] = ()
        self._max_hypotheses = self._cfg.max_hypotheses
        self._settings = settings
        self._discarded_for_drift = 0

    # ------------------------------------------------------------------ evidence
    @property
    def observations(self) -> int:
        return len(self._window)

    def observe(self, terms: Mapping[str, Any], t: float) -> None:
        """Record one *counterpart* offer at normalised time ``t`` in [0, 1]; partial offers are kept as stated."""
        self._window.append((number(t, 0.0, 1.0, "t"), dict(terms)))

    def reset(self) -> None:
        self._window.clear()

    def export(self) -> list[list[Any]]:
        """JSON-safe retained evidence (``[t, terms]`` pairs) for session recovery; beliefs are recomputed from it."""
        return [[t, dict(terms)] for t, terms in self._window]

    def load(self, evidence: Any) -> None:
        """Restore evidence exported by :meth:`export`; every entry is re-validated against the domain."""
        self._window.clear()
        for entry in sequence(evidence, 0, self._cfg.window, "evidence"):
            t, terms = sequence(entry, 2, 2, "evidence entry")
            self.observe(self._domain.terms(terms, partial=True), t)

    def declare(self, hypotheses: Any) -> None:
        """Replace the default hypotheses by caller-declared ones: ``[{name, prior, profile}]``."""
        items = sequence(hypotheses, 1, self._max_hypotheses, "hypotheses")
        parsed: list[_Hypothesis] = []
        for item in items:
            fields(item, ["name", "prior", "profile"], (), "hypothesis")
            profile = dict(item["profile"]) if isinstance(item["profile"], Mapping) else {}
            profile.setdefault("origin", "estimated")
            model = PreferenceModel.parse(self._domain, profile, self._settings)
            if set(model.weights) != set(self._domain.names):
                raise NegotiationUtilityError("A declared hypothesis needs a complete utility model")
            parsed.append(_Hypothesis(identifier(item["name"], "hypothesis"), number(item["prior"], 0.0, 1.0, "prior"), model=model))
        if abs(fsum(h.prior for h in parsed) - 1.0) > 1e-9:
            raise NegotiationUtilityError("Hypothesis priors must sum to one")
        if len({h.name for h in parsed}) != len(parsed):
            raise NegotiationUtilityError("Hypothesis names must be unique")
        self._declared = tuple(parsed)

    # ------------------------------------------------------------------ statistics
    def _counts(self, observations: list[tuple[float, dict[str, Any]]]) -> dict[str, dict[Any, int]]:
        counts: dict[str, dict[Any, int]] = {n: {} for n in self._domain.names}
        for _, terms in observations:
            for name, value in terms.items():
                counts[name][value] = counts[name].get(value, 0) + 1
        return counts

    def _distribution(self, observations: list[tuple[float, dict[str, Any]]]) -> dict[str, dict[Any, float]]:
        total = max(1, len(observations))
        return {n: {v: c / total for v, c in per.items()} for n, per in self._counts(observations).items()}

    def _drift(self) -> bool:
        items = list(self._window)
        if len(items) < 4:
            return False
        half = len(items) // 2
        old, recent = self._distribution(items[:half]), self._distribution(items[half:])
        distances = []
        for name in self._domain.names:
            keys = set(old[name]) | set(recent[name])
            if keys:
                distances.append(0.5 * fsum(abs(old[name].get(k, 0.0) - recent[name].get(k, 0.0)) for k in keys))
        return bool(distances) and fsum(distances) / len(distances) > self._cfg.drift_threshold

    def _value_scores(self, observations: list[tuple[float, dict[str, Any]]]) -> dict[str, dict[Any, float]]:
        alpha = self._cfg.value_smoothing
        scores: dict[str, dict[Any, float]] = {}
        for name, per in self._counts(observations).items():
            peak = max(per.values(), default=0)
            scores[name] = {v: (per.get(v, 0) + alpha) / (peak + alpha) for v in self._domain.issue(name).values}
        return scores

    def _default_hypotheses(self) -> tuple[_Hypothesis, ...]:
        names = self._domain.names
        if len(names) == 1:
            return (_Hypothesis("uniform", 1.0, weights={names[0]: 1.0}),)
        uniform = {n: 1.0 / len(names) for n in names}
        rest = (1.0 - self._cfg.uniform_prior_mass) / len(names)
        out = [_Hypothesis("uniform", self._cfg.uniform_prior_mass, weights=uniform)]
        other = (1.0 - self._cfg.dominant_weight) / (len(names) - 1)
        for n in names:
            out.append(_Hypothesis(f"dominant:{n}", rest, weights={m: (self._cfg.dominant_weight if m == n else other) for m in names}))
        return tuple(out)

    # ------------------------------------------------------------------ estimation
    def estimate(self) -> OpponentEstimate:
        items = list(self._window)
        n = len(items)
        if n < self._cfg.min_observations:
            return OpponentEstimate(False, "insufficient_evidence", n, 0.0, False, (), None)
        drift = self._drift()
        if drift:  # nonstationary counterpart: keep only the recent half
            items = items[len(items) // 2:]
            self._discarded_for_drift += n - len(items)
        scores = self._value_scores(items)
        distribution = self._distribution(items)
        hypotheses = self._declared or self._default_hypotheses()
        sigma, floor, rate = self._cfg.likelihood_sigma, math.log(self._cfg.probability_floor), self._cfg.assumed_concession_rate

        def utility(h: _Hypothesis, terms: Mapping[str, Any]) -> float:
            if h.model is not None:
                partial_lo, partial_hi = h.model.utility_bounds(terms)
                return 0.5 * (partial_lo + partial_hi)
            return fsum(h.weights[k] * scores[k].get(v, 0.0) for k, v in terms.items() if k in h.weights) / max(EPSILON, fsum(h.weights[k] for k in terms if k in h.weights))

        logs: list[float] = []
        for h in hypotheses:
            total = math.log(max(h.prior, self._cfg.probability_floor))
            for t, terms in items:
                target = 1.0 - rate * t
                z = (utility(h, terms) - target) / sigma
                total += max(-0.5 * z * z, floor)
            logs.append(total)
        norm = log_sum_exp(logs)
        posterior = [math.exp(v - norm) for v in logs] if norm != float("-inf") else [h.prior for h in hypotheses]
        entropy = -fsum(p * math.log(p) for p in posterior if p > 0)
        spread = 1.0 - (entropy / math.log(len(posterior)) if len(posterior) > 1 else 0.0)
        confidence = max(0.0, min(1.0, spread * min(1.0, n / (2.0 * self._cfg.min_observations)) * (0.5 if drift else 1.0)))
        named = tuple(sorted(((h.name, p) for h, p in zip(hypotheses, posterior)), key=lambda kv: (-kv[1], kv[0])))
        declared = bool(self._declared)

        def frequency(terms: Mapping[str, Any]) -> float:
            vals = [distribution[k].get(v, 0.0) for k, v in terms.items() if k in distribution]
            return fsum(vals) / len(vals) if vals else 0.0

        def mixture(terms: Mapping[str, Any]) -> float:
            return min(1.0, max(0.0, fsum(p * utility(h, terms) for h, p in zip(hypotheses, posterior))))

        if confidence >= self._cfg.min_confidence:
            return OpponentEstimate(True, "declared_hypotheses" if declared else "weight_hypotheses", n, confidence, drift, named, mixture)
        return OpponentEstimate(True, "frequency", n, confidence, drift, named, frequency)


__all__ = ["OpponentEstimate", "OpponentModel"]

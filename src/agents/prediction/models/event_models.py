"""Event probability and time-to-event models.

The categorical baseline is the Dirichlet-multinomial posterior predictive: with pseudo-count ``a``
and ``K`` categories, ``P(k) = (n_k + a) / (n + K a)``.  Survival uses Kaplan and Meier (1958) with
Greenwood's variance and log-log intervals, and assumes censoring is independent of the event time.
Where follow-up does not reach the requested time, the quantity is reported as not identified rather
than extrapolated.  Covariate effects use Cox's (1972) proportional-hazards model, whose assumption
is screened with Schoenfeld residuals before any answer is given.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri, stdtr
from scipy.stats import rankdata


def category_probabilities(codes: Sequence[int], categories: int, smoothing: float) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed probabilities and raw counts."""
    counts = np.bincount(np.asarray(codes, dtype=int), minlength=categories).astype(float)
    total = counts.sum() + smoothing * categories
    if total <= 0:
        raise ValueError("no observations and no smoothing")
    return (counts + smoothing) / total, counts


@dataclass(frozen=True)
class SurvivalCurve:
    times: np.ndarray    # distinct event times
    at_risk: np.ndarray
    events: np.ndarray
    survival: np.ndarray
    max_follow_up: float

    def at(self, t: float) -> float:
        index = int(np.searchsorted(self.times, t, side="right"))
        return 1.0 if index == 0 else float(self.survival[index - 1])

    def at_risk_at(self, durations: np.ndarray, t: float) -> int:
        return int(np.sum(durations >= t))

    def identified(self, t: float) -> bool:
        """S(t) is estimable up to the longest follow-up, or anywhere once the curve reaches zero."""
        return t <= self.max_follow_up or (len(self.survival) > 0 and self.survival[-1] == 0.0)

    def interval(self, start: float, end: float, coverage: float) -> tuple[float, float, float]:
        """``P(T > end | T > start)`` with a log-log Greenwood interval."""
        inside = (self.times > start) & (self.times <= end)
        d, n = self.events[inside].astype(float), self.at_risk[inside].astype(float)
        point = float(np.prod(1.0 - d / n)) if inside.any() else 1.0
        if point <= 0.0 or point >= 1.0:
            return point, point, point
        greenwood = float(np.sum(d / (n * (n - d))))
        half = float(ndtri(0.5 + coverage / 2.0)) * np.sqrt(greenwood) / abs(np.log(point))
        return point, float(point ** np.exp(half)), float(point ** np.exp(-half))

    def median(self) -> float | None:
        below = np.flatnonzero(self.survival <= 0.5)
        return float(self.times[below[0]]) if len(below) else None


def kaplan_meier(durations: np.ndarray, observed: np.ndarray) -> SurvivalCurve:
    """Product-limit estimate.  Events at a time precede censorings at the same time."""
    times = np.unique(durations[observed])
    at_risk = np.asarray([np.sum(durations >= t) for t in times], dtype=int)
    events = np.asarray([np.sum((durations == t) & observed) for t in times], dtype=int)
    survival = np.cumprod(1.0 - events / at_risk) if len(times) else np.empty(0)
    return SurvivalCurve(times, at_risk, events, survival, float(durations.max()) if len(durations) else 0.0)


class CoxNotIdentified(Exception):
    """The partial likelihood has no usable maximum (separation or collinear covariates)."""


@dataclass(frozen=True)
class CoxModel:
    """Proportional-hazards fit (Cox, 1972) with Breslow's handling of ties and baseline hazard."""

    coefficients: np.ndarray
    covariance: np.ndarray
    centre: np.ndarray
    times: np.ndarray          # distinct event times
    increments: np.ndarray     # baseline hazard increments at ``centre``
    events: np.ndarray
    risk_means: np.ndarray     # weighted covariate mean of each risk set
    ph_p_values: np.ndarray    # Schoenfeld residuals against the rank of event time, per covariate
    max_follow_up: float

    def interval(self, x: np.ndarray, start: float, end: float, coverage: float) -> tuple[float, float, float]:
        """``P(T > end | T > start, x)`` with a log-log interval from the Tsiatis variance."""
        inside = (self.times > start) & (self.times <= end)
        if not inside.any():
            return 1.0, 1.0, 1.0
        relative = x - self.centre
        risk = float(np.exp(relative @ self.coefficients))
        hazard = self.increments[inside] * risk
        total = float(hazard.sum())
        baseline_variance = float(np.sum(self.increments[inside] ** 2 / self.events[inside])) * risk * risk
        gradient = ((relative - self.risk_means[inside]) * hazard[:, None]).sum(axis=0)
        variance = baseline_variance + float(gradient @ self.covariance @ gradient)
        half = float(ndtri(0.5 + coverage / 2.0)) * np.sqrt(max(variance, 0.0)) / total
        return float(np.exp(-total)), float(np.exp(-total * np.exp(half))), float(np.exp(-total * np.exp(-half)))


def cox_fit(durations: np.ndarray, observed: np.ndarray, covariates: np.ndarray, *, ridge: float = 1e-8,
            max_iterations: int = 60) -> CoxModel:
    """Maximise Breslow's partial likelihood by Newton's method with step halving."""
    order = np.argsort(durations, kind="stable")
    t, seen, X = durations[order], observed[order], covariates[order]
    centre, spread = X.mean(axis=0), X.std(axis=0)
    if np.any(spread <= 1e-12 * (1.0 + np.abs(centre))):
        raise CoxNotIdentified("a covariate does not vary")
    Z = (X - centre) / spread
    times = np.unique(t[seen])
    start = np.searchsorted(t, times, side="left")  # first record still at risk
    events = np.asarray([np.sum((t == u) & seen) for u in times], dtype=float)
    totals = np.asarray([Z[(t == u) & seen].sum(axis=0) for u in times])
    p = Z.shape[1]

    def evaluate(beta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w = np.exp(np.clip(Z @ beta, -500.0, 500.0))
        S0 = np.cumsum(w[::-1])[::-1][start]
        S1 = np.cumsum((w[:, None] * Z)[::-1], axis=0)[::-1][start]
        S2 = np.cumsum((w[:, None, None] * Z[:, :, None] * Z[:, None, :])[::-1], axis=0)[::-1][start]
        means = S1 / S0[:, None]
        value = float(np.sum(totals @ beta) - np.sum(events * np.log(S0))) - 0.5 * ridge * float(beta @ beta)
        gradient = (totals - events[:, None] * means).sum(axis=0) - ridge * beta
        information = (events[:, None, None] * (S2 / S0[:, None, None] - means[:, :, None] * means[:, None, :])).sum(axis=0)
        return value, gradient, information + ridge * np.eye(p), S0, means

    beta = np.zeros(p)
    value, gradient, information, S0, means = evaluate(beta)
    for _ in range(max_iterations):
        try:
            direction = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError as exc:
            raise CoxNotIdentified("the covariates are collinear") from exc
        if float(np.max(np.abs(direction))) < 1e-9:
            break
        for shrink in range(30):
            candidate = beta + direction / 2.0 ** shrink
            trial = evaluate(candidate)
            if trial[0] >= value - 1e-12:
                break
        beta = candidate
        value, gradient, information, S0, means = trial
        if float(np.max(np.abs(beta))) > 15.0:  # a hazard ratio of e^15 per standard deviation
            raise CoxNotIdentified("a covariate separates the events")
    else:
        raise CoxNotIdentified("the fit did not converge")
    if np.linalg.matrix_rank(information) < p or np.linalg.cond(information) > 1e10:
        raise CoxNotIdentified("the covariates are collinear")
    # Under separation the likelihood flattens out and only the tiny ridge term stops the climb.
    if float(np.linalg.eigvalsh(information)[0]) < 1e-3 * float(events.sum()):
        raise CoxNotIdentified("a covariate (almost) separates the events")
    covariance_z = np.linalg.inv(information)
    scale = np.diag(1.0 / spread)
    return CoxModel(beta / spread, scale @ covariance_z @ scale, centre, times, events / S0, events,
                    means * spread, _schoenfeld_p(t, seen, Z, times, means), float(t.max()))


def _schoenfeld_p(t: np.ndarray, seen: np.ndarray, Z: np.ndarray, times: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Screen for non-proportional hazards: correlation of Schoenfeld residuals with the rank of event time."""
    when = t[seen]
    residuals = Z[seen] - means[np.searchsorted(times, when)]
    n = len(when)
    if n < 4:
        return np.ones(Z.shape[1])
    ranks = rankdata(when)
    ranks = ranks - ranks.mean()
    out = []
    for column in residuals.T:
        column = column - column.mean()
        scale = float(np.sqrt(np.sum(column ** 2) * np.sum(ranks ** 2)))
        r = 0.0 if scale == 0 else float(np.clip(column @ ranks / scale, -1 + 1e-12, 1 - 1e-12))
        out.append(float(2.0 * stdtr(n - 2, -abs(r) * np.sqrt((n - 2) / (1.0 - r * r)))))
    return np.asarray(out)


__all__ = ["CoxModel", "CoxNotIdentified", "SurvivalCurve", "category_probabilities", "cox_fit", "kaplan_meier"]

"""Turning evidence into intervals and probabilities, or declining to.

Intervals for series models come from out-of-sample residuals (split conformal ranks, Vovk et al.).
Time series are not exchangeable, so this is empirical calibration, not a guarantee; adaptive
conformal inference (Gibbs and Candes, 2021) adjusts the level online for shift.  Parametric
intervals are only offered by models that state a distribution.  Temperature scaling follows Guo et
al. (2017) and needs held-out logits.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.special import ndtri, stdtrit

from .utils.prediction_errors import PredictionValidationError


def conformal_bounds(residuals: np.ndarray, coverage: float) -> tuple[float, float] | None:
    """Two-sided residual bounds, or ``None`` when there are too few residuals for this coverage."""
    ordered = np.sort(np.asarray(residuals, dtype=float))
    n, alpha = len(ordered), 1.0 - coverage
    low_rank = math.floor((n + 1) * alpha / 2.0 + 1e-9)
    high_rank = math.ceil((n + 1) * (1.0 - alpha / 2.0) - 1e-9)
    if low_rank < 1 or high_rank > n:
        return None
    return float(ordered[low_rank - 1]), float(ordered[high_rank - 1])


def residual_quantiles(residuals: np.ndarray, levels: Sequence[float]) -> dict[str, float] | None:
    """Conformal-rank quantiles; a level the sample cannot support is omitted."""
    ordered = np.sort(np.asarray(residuals, dtype=float))
    n, out = len(ordered), {}
    for level in levels:
        rank = math.floor((n + 1) * level + 1e-9) if level < 0.5 else math.ceil((n + 1) * level - 1e-9)
        if 1 <= rank <= n:
            out[f"{level:g}"] = float(ordered[rank - 1])
    return out or None


def adaptive_level(residuals: np.ndarray, coverage: float, gamma: float, warmup: int) -> dict[str, Any]:
    """Run adaptive conformal inference over residuals in time order; return the level to use next."""
    target = 1.0 - coverage
    alpha, hits, steps = target, 0, 0
    for t in range(warmup, len(residuals)):
        floor = 2.0 / (t + 1)
        bounds = conformal_bounds(residuals[:t], 1.0 - min(0.99, max(floor, alpha)))
        if bounds is None:
            continue
        inside = bounds[0] <= residuals[t] <= bounds[1]
        if alpha <= floor:
            inside = inside or alpha <= 0.0  # an exhausted budget means "cover everything"
        hits, steps = hits + int(inside), steps + 1
        alpha += gamma * (target - (0.0 if inside else 1.0))
    floor = 2.0 / (len(residuals) + 1)
    return {"coverage": 1.0 - min(0.99, max(floor, alpha)), "realised_coverage": hits / steps if steps else None,
            "evaluated": steps, "saturated": bool(alpha < floor)}


def gaussian(mean: float, standard_deviation: float, coverage: float, levels: Sequence[float]) -> dict[str, Any]:
    z = float(ndtri(0.5 + coverage / 2.0))
    return {"interval": [mean - z * standard_deviation, mean + z * standard_deviation],
            "quantiles": {f"{q:g}": mean + float(ndtri(q)) * standard_deviation for q in levels}}


def student_t(loc: float, scale: float, df: float, coverage: float, levels: Sequence[float]) -> dict[str, Any]:
    z = float(stdtrit(df, 0.5 + coverage / 2.0))
    return {"interval": [loc - z * scale, loc + z * scale],
            "quantiles": {f"{q:g}": loc + float(stdtrit(df, q)) * scale for q in levels}}


def out_of_support(values: np.ndarray, ranges: float) -> bool:
    """Do the latest points sit far outside everything the earlier history covered?"""
    if len(values) < 8:
        return False
    history, recent = values[:-3], values[-3:]
    low, high = float(history.min()), float(history.max())
    spread = max(high - low, 1e-9 * max(1.0, abs(low), abs(high)))
    return bool(recent.max() > high + ranges * spread or recent.min() < low - ranges * spread)


def check_probabilities(value: Sequence[float], size: int) -> np.ndarray:
    p = np.asarray(value, dtype=float)
    if p.shape != (size,) or not np.all(np.isfinite(p)) or np.any(p < 0) or abs(float(p.sum()) - 1.0) > 1e-6:
        raise PredictionValidationError("Probabilities must be non-negative, one per category, and sum to one", context={"field": "probabilities"})
    return p / p.sum()


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=float) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def fit_temperature(logits: np.ndarray, codes: np.ndarray) -> dict[str, float]:
    """Golden-section search for the temperature that minimises held-out negative log-likelihood."""
    def loss(log_t: float) -> float:
        p = softmax(logits, math.exp(log_t))[np.arange(len(codes)), codes]
        return float(-np.mean(np.log(np.clip(p, 1e-12, 1.0))))

    low, high, ratio = -3.0, 3.0, (math.sqrt(5.0) - 1.0) / 2.0
    a, b = high - ratio * (high - low), low + ratio * (high - low)
    fa, fb = loss(a), loss(b)
    for _ in range(60):
        if fa <= fb:
            high, b, fb = b, a, fa
            a = high - ratio * (high - low)
            fa = loss(a)
        else:
            low, a, fa = a, b, fb
            b = low + ratio * (high - low)
            fb = loss(b)
    best = (low + high) / 2.0
    return {"temperature": math.exp(best), "nll_before": loss(0.0), "nll_after": loss(best)}


__all__ = [
    "adaptive_level", "check_probabilities", "conformal_bounds", "fit_temperature", "gaussian", "out_of_support",
    "residual_quantiles", "softmax", "student_t",
]

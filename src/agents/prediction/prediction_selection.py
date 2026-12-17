"""Choose among eligible series models on earlier origins; leave later origins for calibration.

A candidate replaces the best simple baseline only if it improves the earlier-origin error by the
configured margin.  Ensemble weights are inverse mean squared errors (Bates and Granger, 1969,
ignoring error correlation), computed on the same earlier origins.  No tuning framework lives here.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .models import temporal_models
from .prediction_evaluation import Origins, origin_losses
from .prediction_types import PredictionSettings

_BASELINES = ("naive", "seasonal_naive", "drift")


def model_params(settings: PredictionSettings, seasonal_period: int | None) -> dict[str, Any]:
    keys = ("smoothing_alphas", "smoothing_betas", "damping_phis", "ar_order", "ridge_lambda", "prior_precision",
            "gp_lags", "gp_window", "gp_lengthscales", "gp_noise")
    return {**{k: settings.models[k] for k in keys}, "seasonal_period": seasonal_period}


def eligible(candidates: Sequence[str], settings: PredictionSettings, params: Mapping[str, Any], length: int) -> tuple[str, ...]:
    out = []
    for name in candidates:
        if name not in settings.models["enabled"] or name in settings.models["experimental"]:
            continue
        if name == "seasonal_naive" and not params.get("seasonal_period"):
            continue
        if length >= temporal_models.min_history(name, params):
            out.append(name)
    return tuple(out)


def forecasts_at(origins: Origins, model_id: str, horizon: int, params: Mapping[str, Any],
                 check: Callable[[], None] = lambda: None) -> np.ndarray:
    """One forecast per origin, shape ``(origins, horizon)``."""
    check()
    if not len(origins):
        return np.empty((0, horizon))
    if model_id == "holt" and origins.prefix_stable:
        longest = origins.histories[int(np.argmax(origins.lengths))]
        return temporal_models.rolling(model_id, longest, origins.lengths, horizon, params)
    rows = []
    forecaster = temporal_models.FORECASTERS[model_id]
    for history in origins.histories:
        check()
        rows.append(forecaster(history, horizon, params))
    return np.vstack(rows)


@dataclass
class Selection:
    model_id: str
    weights: dict[str, float] | None
    scores: dict[str, float]
    selection_origins: int
    calibration: slice
    predictions: dict[str, np.ndarray] = field(default_factory=dict)
    reason: str = ""


def select(origins: Origins, candidates: Sequence[str], horizon: int, params: Mapping[str, Any],
           settings: PredictionSettings, *, ensemble: bool = False, check: Callable[[], None] = lambda: None) -> Selection:
    """Pick a model (or weights) using only the earlier origins; ``calibration`` covers the rest."""
    cfg = settings.selection
    count = len(origins)
    split = int(count * cfg["selection_fraction"])
    embargo = split + horizon - 1  # outcomes scored for selection are not reused for calibration
    baselines = [c for c in candidates if c in _BASELINES] or [candidates[0]]
    predictions = {c: forecasts_at(origins, c, horizon, params, check) for c in candidates}
    if split < cfg["min_folds"]:
        return Selection(baselines[0], None, {}, split, slice(0, None), predictions,
                         "too few origins to compare models; the simplest baseline was used")
    scores, squared = {}, {}
    for name in candidates:
        loss = origin_losses(predictions[name][:split], origins.actuals[:split])
        scores[name] = float(np.nanmean(loss))
        squared[name] = float(np.nanmean(loss ** 2))
    calibration = slice(min(embargo, count), None)
    if ensemble:
        floor = max(1e-24, 1e-12 * max(squared.values()))
        inverse = {name: 1.0 / max(value, floor) for name, value in squared.items()}
        total = sum(inverse.values())
        weights = {name: value / total for name, value in inverse.items()}
        return Selection("ensemble", weights, scores, split, calibration, predictions, "inverse squared error weights")
    best_baseline = min(baselines, key=lambda n: (scores[n], baselines.index(n)))
    best = min(candidates, key=lambda n: (scores[n], list(candidates).index(n)))
    if best != best_baseline and scores[best] <= scores[best_baseline] * (1.0 - cfg["min_relative_improvement"]):
        return Selection(best, None, scores, split, calibration, predictions, f"improves on {best_baseline} on earlier origins")
    return Selection(best_baseline, None, scores, split, calibration, predictions, "no candidate beat the baseline by the required margin")


def combine(forecasts: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> np.ndarray:
    return sum(weights[name] * forecasts[name] for name in weights)


__all__ = ["Selection", "combine", "eligible", "forecasts_at", "model_params", "select"]

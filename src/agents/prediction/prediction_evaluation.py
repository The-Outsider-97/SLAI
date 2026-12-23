"""Proper scores, calibration diagnostics and leak-free rolling-origin evaluation.

Rolling-origin evaluation follows Tashman (2000); MASE follows Hyndman and Koehler (2006); Brier,
log and CRPS are the strictly proper scores surveyed by Gneiting and Raftery (2007).  A backtest
origin is a decision time: the model sees the vintage of the data available then, and is scored
against values that were not yet known.  Outcomes of neighbouring origins are dependent, so
uncertainty of a difference is bootstrapped in blocks.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtr

from .prediction_data import Record, Series, is_prefix_stable, regularise, vintage
from .prediction_types import PredictionSettings, Target


@dataclass(frozen=True)
class Origins:
    """Backtest origins.  ``actuals[i, k]`` is NaN where step ``k + 1`` of origin ``i`` cannot be scored."""

    histories: tuple[np.ndarray, ...]
    lengths: tuple[int, ...]
    times: np.ndarray
    actuals: np.ndarray
    prefix_stable: bool

    def __len__(self) -> int:
        return len(self.lengths)

    def subset(self, index: slice) -> "Origins":
        return Origins(self.histories[index], self.lengths[index], self.times[index], self.actuals[index], self.prefix_stable)


def rolling_origins(records: Sequence[Record], series: Series, settings: PredictionSettings, target: Target,
                    horizon: int, min_train: int, check: Callable[[], None] = lambda: None) -> Origins:
    """Up to ``max_backtest_origins`` most recent origins with at least one scorable step."""
    n, skew = len(series), settings.time["max_clock_skew_seconds"]
    stable = is_prefix_stable(records, series, skew)
    histories, lengths, times, actuals = [], [], [], []
    limit = settings.limits["max_backtest_origins"]
    for index in range(n - 2, max(min_train, 1) - 2, -1):
        if len(lengths) >= limit:
            break
        check()
        if stable:
            history, length, decided = series.values[: index + 1], index + 1, float(series.first_available[index])
        else:
            decided = float(series.first_available[index])
            seen, _ = regularise(vintage(records, decided, skew), series.step, settings, target)
            if seen is None:
                continue
            offset = int(round((seen.times[0] - series.times[0]) / series.step))
            history, length, decided = seen.values, offset + len(seen), decided
            if len(seen) < min_train:
                continue
        if length < min_train:
            continue
        row = np.full(horizon, np.nan)
        for k in range(horizon):
            position = length + k
            if position < n and not series.imputed[position]:
                row[k] = series.values[position]
        if not np.isfinite(row).any():
            continue
        histories.append(history)
        lengths.append(len(history))
        times.append(decided)
        actuals.append(row)
    order = slice(None, None, -1)
    return Origins(tuple(histories)[order], tuple(lengths)[order], np.asarray(times)[order],
                   np.asarray(actuals).reshape(len(lengths), horizon)[order], stable)


@dataclass(frozen=True)
class LevelShift:
    """A lasting jump in level that starts at ``position``."""

    position: int
    size: float
    points_since: int


def find_level_shift(values: np.ndarray, lengths: Sequence[int], one_step: np.ndarray, forecast: Callable[[np.ndarray, int], np.ndarray],
                     *, run: int, quantile: float, minimum: int, longest: int) -> LevelShift | None:
    """The latest place where the model kept missing in one direction by more than it used to.

    ``one_step[i]`` is actual minus forecast for the point after ``lengths[i]`` values.  A shift starts where ``run``
    consecutive errors share a sign and each exceeds the ``quantile`` of the absolute errors before them.  Its size is the
    mean gap between the values since then and what the model forecast from just before the shift, so trend and season do
    not count as a jump.  A model that adapts by itself produces no such run, and then nothing is reported.
    """
    errors = np.asarray(one_step, dtype=float)
    for start in range(len(errors) - run, minimum - 1, -1):
        window = errors[start: start + run]
        if not np.all(np.isfinite(window)) or not (np.all(window > 0) or np.all(window < 0)):
            continue
        earlier = np.abs(errors[:start])
        earlier = earlier[np.isfinite(earlier)]
        if len(earlier) < minimum:
            return None
        if np.min(np.abs(window)) <= np.quantile(earlier, quantile):
            continue
        position = int(lengths[start])
        since = len(values) - position
        used = min(since, longest)
        gap = values[position: position + used] - forecast(values[:position], used)
        return LevelShift(position, float(np.mean(gap)), since)
    return None


def align_level(origins: Origins, values: np.ndarray, shift: LevelShift) -> tuple[Origins, np.ndarray]:
    """Move the values before the shift to the level after it (intervention adjustment); needs a prefix-stable series."""
    aligned = values.copy()
    aligned[: shift.position] += shift.size
    actuals = origins.actuals.copy()
    for i, length in enumerate(origins.lengths):
        before = max(0, min(shift.position - length, actuals.shape[1]))
        actuals[i, :before] += shift.size
    return Origins(tuple(aligned[:length] for length in origins.lengths), origins.lengths, origins.times, actuals, True), aligned


def point_metrics(predicted: np.ndarray, actual: np.ndarray, scale: float | None = None) -> dict[str, Any]:
    mask = np.isfinite(actual) & np.isfinite(predicted)
    count = int(mask.sum())
    if not count:
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "mase": None}
    error = predicted[mask] - actual[mask]
    mae = float(np.mean(np.abs(error)))
    return {"n": count, "mae": mae, "rmse": float(np.sqrt(np.mean(error * error))), "bias": float(np.mean(error)),
            "mase": mae / scale if scale else None}


def mase_scale(history: np.ndarray, season: int = 1) -> float | None:
    """In-sample one-season naive MAE; undefined (``None``) for short or constant history."""
    if len(history) <= season:
        return None
    scale = float(np.mean(np.abs(history[season:] - history[:-season])))
    return scale if scale > 0 else None


def pinball(predicted: float, level: float, actual: float) -> float:
    difference = actual - predicted
    return float(max(level * difference, (level - 1.0) * difference))


def brier(probabilities: np.ndarray, codes: np.ndarray) -> float:
    onehot = np.eye(probabilities.shape[1])[codes]
    return float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1)))


def log_loss(probabilities: np.ndarray, codes: np.ndarray, epsilon: float) -> float:
    chosen = probabilities[np.arange(len(codes)), codes]
    return float(-np.mean(np.log(np.clip(chosen, epsilon, 1.0))))


def reliability(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> dict[str, Any]:
    edges = np.minimum((np.asarray(confidence) * bins).astype(int), bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        inside = edges == b
        if inside.any():
            mean_confidence, accuracy = float(confidence[inside].mean()), float(correct[inside].mean())
            table.append({"bin": b, "n": int(inside.sum()), "confidence": mean_confidence, "frequency": accuracy})
            ece += inside.mean() * abs(mean_confidence - accuracy)
    return {"expected_calibration_error": float(ece), "bins": table}


def crps_gaussian(mean: float, standard_deviation: float, actual: float) -> float:
    if standard_deviation <= 0:
        return abs(actual - mean)
    z = (actual - mean) / standard_deviation
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return float(standard_deviation * (z * (2.0 * float(ndtr(z)) - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi)))


def crps_samples(samples: np.ndarray, actual: float) -> float:
    """CRPS of the empirical distribution of ``samples``: E|X - y| - E|X - X'| / 2."""
    x = np.sort(np.asarray(samples, dtype=float))
    n = len(x)
    spread = 2.0 * float(np.sum((2 * np.arange(1, n + 1) - n - 1) * x)) / (n * n)
    return float(np.mean(np.abs(x - actual)) - 0.5 * spread)


def block_bootstrap(differences: np.ndarray, block: int, *, repetitions: int = 2000, seed: int = 0,
                    coverage: float = 0.95) -> dict[str, float] | None:
    """Moving-block bootstrap interval for the mean of dependent differences."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 8:
        return None
    block = max(1, min(int(block), n // 2))
    rng = np.random.default_rng(seed)
    count = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(repetitions, count))
    offsets = (starts[:, :, None] + np.arange(block)).reshape(repetitions, -1)[:, :n]
    means = d[offsets].mean(axis=1)
    tail = (1.0 - coverage) / 2.0
    return {"mean": float(d.mean()), "low": float(np.quantile(means, tail)), "high": float(np.quantile(means, 1 - tail)),
            "block": block, "n": n}


def origin_losses(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Mean absolute error of each origin over its scorable steps."""
    error = np.abs(predicted - actual)
    mask = np.isfinite(error)
    return np.where(mask.any(axis=1), np.where(mask, error, 0.0).sum(axis=1) / np.maximum(mask.sum(axis=1), 1), np.nan)


__all__ = [
    "LevelShift", "Origins", "align_level", "block_bootstrap", "brier", "crps_gaussian", "crps_samples", "find_level_shift", "log_loss", "mase_scale",
    "origin_losses", "pinball", "point_metrics", "reliability", "rolling_origins",
]

"""Univariate forecasters on a regular grid: baselines, exponential smoothing and autoregression.

Every function sees only the array it is given, so a model fitted at a forecast origin cannot use
later values.  Sources: Hyndman et al. (2002) for the damped-trend state-space recursions; Hoerl and
Kennard (1970) for ridge regression; the Bayesian variant is the conjugate normal / inverse-gamma
linear model, fitted directly for each horizon so that its predictive distribution is closed-form.
The Gaussian process follows Rasmussen and Williams (2006), algorithm 2.1.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ..utils.prediction_errors import PredictionNumericalError, PredictionValidationError

_PRIOR_SHAPE = _PRIOR_SCALE = 1e-2


def min_history(model_id: str, params: Mapping[str, Any]) -> int:
    season = int(params.get("seasonal_period") or 0)
    ar_ridge = season + 12 if season else 10  # with a season it models seasonal differences
    gp_needs = max(int(params.get("gp_lags") or 1), season) + 20
    return {"naive": 2, "seasonal_naive": season + 1, "drift": 3, "holt": 6, "ar_ridge": ar_ridge, "bayesian_ar": 12,
            "gp": gp_needs}[model_id]


def _finite(forecast: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(forecast)):
        raise PredictionNumericalError("A model produced a non-finite forecast")
    return forecast


def naive(y: np.ndarray, h: int, params: Mapping[str, Any]) -> np.ndarray:
    return np.full(h, y[-1])


def seasonal_naive(y: np.ndarray, h: int, params: Mapping[str, Any]) -> np.ndarray:
    m = int(params.get("seasonal_period") or 0)
    if m < 2 or len(y) < m:
        raise PredictionValidationError("seasonal_naive needs a seasonal_period no longer than the history", context={"field": "seasonal_period"})
    return y[len(y) - m + (np.arange(h) % m)].copy()


def drift(y: np.ndarray, h: int, params: Mapping[str, Any]) -> np.ndarray:
    slope = (y[-1] - y[0]) / (len(y) - 1) if len(y) > 1 else 0.0
    return _finite(y[-1] + slope * np.arange(1, h + 1))


def _holt_grid(params: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    combos = []
    for alpha in params["smoothing_alphas"]:
        for beta_star in params["smoothing_betas"]:
            if beta_star == 0.0:
                combos.append((alpha, 0.0, 1.0))  # simple exponential smoothing, no trend
            else:
                combos.extend((alpha, alpha * beta_star, phi) for phi in params["damping_phis"])
    alpha, beta, phi = (np.asarray(c, dtype=float) for c in zip(*sorted(set(combos))))
    return alpha, beta, phi


def _holt_pass(y: np.ndarray, h: int, params: Mapping[str, Any], record: Sequence[int]) -> tuple[np.ndarray, list[dict[str, float]]]:
    """One pass over ``y``; after each prefix length in ``record`` forecast with the best parameters so far.

    ETS(A,Ad,N) error-correction form.  Level starts at the first value and, where there is a trend,
    the trend at the first difference; the smoothing parameters minimise one-step squared error.
    """
    alpha, beta, phi = _holt_grid(params)
    level = np.full(alpha.shape, y[0])
    trend = np.where(beta > 0, y[1] - y[0], 0.0)
    sse = np.zeros_like(alpha)
    wanted = {length: i for i, length in enumerate(record)}
    out = np.empty((len(record), h))
    chosen: list[dict[str, float]] = [{} for _ in record]
    for t in range(1, len(y)):
        fitted = level + phi * trend
        error = y[t] - fitted
        level = fitted + alpha * error
        trend = phi * trend + beta * error
        sse += error * error
        index = wanted.get(t + 1)
        if index is not None:
            best = int(np.nanargmin(sse))
            damping = np.cumsum(phi[best] ** np.arange(1, h + 1))
            out[index] = level[best] + damping * trend[best]
            chosen[index] = {"alpha": float(alpha[best]), "beta": float(beta[best]), "phi": float(phi[best])}
    return out, chosen


def holt(y: np.ndarray, h: int, params: Mapping[str, Any]) -> np.ndarray:
    forecast, _ = _holt_pass(y, h, params, [len(y)])
    return _finite(forecast[0])


def holt_parameters(y: np.ndarray, params: Mapping[str, Any]) -> dict[str, float]:
    return _holt_pass(y, 1, params, [len(y)])[1][0]


def _lag_order(length: int, params: Mapping[str, Any]) -> int:
    return max(1, min(int(params["ar_order"]), (length - 2) // 4))


def _standardise(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean, scale = float(np.mean(y)), float(np.std(y))
    scale = scale if scale > 1e-12 * max(1.0, abs(mean)) else 0.0
    return ((y - mean) / scale if scale else np.zeros_like(y)), mean, scale


def _lag_matrix(z: np.ndarray, order: int) -> np.ndarray:
    """Row ``t`` holds ``z[t], z[t-1], ..., z[t-order+1]`` for ``t >= order - 1``."""
    return np.stack([z[order - 1 - j: len(z) - j] for j in range(order)], axis=1)


def ar_ridge(y: np.ndarray, h: int, params: Mapping[str, Any]) -> np.ndarray:
    """Ridge AR; with a declared ``seasonal_period`` it models seasonal differences and adds them back."""
    season = int(params.get("seasonal_period") or 0)
    if season < 2 or len(y) < season + 12:
        return _ar_ridge_levels(y, h, params)
    changes = _ar_ridge_levels(y[season:] - y[:-season], h, params)
    extended = list(y[-season:])
    for change in changes:
        extended.append(extended[-season] + change)
    return _finite(np.asarray(extended[season:]))


def _ar_ridge_levels(y: np.ndarray, h: int, params: Mapping[str, Any]) -> np.ndarray:
    """AR on values standardised by the training window; the intercept is not penalised."""
    z, mean, scale = _standardise(y)
    if not scale:
        return np.full(h, y[-1])
    order = _lag_order(len(y), params)
    X, target = _lag_matrix(z, order)[:-1], z[order:]
    x_mean, t_mean = X.mean(axis=0), target.mean()
    Xc = X - x_mean
    coefficients = np.linalg.solve(Xc.T @ Xc + params["ridge_lambda"] * np.eye(order), Xc.T @ (target - t_mean))
    intercept = t_mean - x_mean @ coefficients
    window = list(z[-order:][::-1])
    out = np.empty(h)
    for k in range(h):
        out[k] = intercept + float(np.dot(coefficients, window))
        window = [out[k], *window[:-1]]
    return _finite(out * scale + mean)


def bayesian_ar_predictive(y: np.ndarray, h: int, params: Mapping[str, Any]) -> list[dict[str, float]]:
    """Student-t predictive ``{loc, scale, df}`` for each horizon from a direct conjugate regression."""
    z, mean, scale = _standardise(y)
    if not scale:
        return [{"loc": float(y[-1]), "scale": 0.0, "df": float(len(y))} for _ in range(h)]
    order = _lag_order(len(y), params)
    lags = _lag_matrix(z, order)
    out = []
    for k in range(1, h + 1):
        rows = len(lags) - k
        if rows < order + 2:
            raise PredictionValidationError("History is too short for the requested horizon", context={"field": "horizon.steps"})
        X = np.column_stack([np.ones(rows), lags[:rows]])
        target = z[order - 1 + k:]
        prior = np.diag([1e-6] + [params["prior_precision"]] * order)
        precision = prior + X.T @ X
        covariance = np.linalg.inv(precision)
        location = covariance @ (X.T @ target)
        shape = _PRIOR_SHAPE + rows / 2.0
        rate = _PRIOR_SCALE + 0.5 * max(0.0, float(target @ target - location @ precision @ location))
        x_new = np.concatenate([[1.0], lags[-1]])
        variance = rate / shape * (1.0 + float(x_new @ covariance @ x_new))
        out.append({"loc": float(x_new @ location) * scale + mean, "scale": float(np.sqrt(variance)) * scale, "df": 2.0 * shape})
    return out


def bayesian_ar(y: np.ndarray, h: int, params: Mapping[str, Any]) -> np.ndarray:
    return _finite(np.asarray([p["loc"] for p in bayesian_ar_predictive(y, h, params)]))


def gaussian_process(y: np.ndarray, h: int, params: Mapping[str, Any]) -> np.ndarray:
    """Gaussian-process autoregression on recent (and one seasonal) lags, iterated over the horizon.

    Kernel: squared exponential plus linear.  Length scale and noise are chosen from the configured
    grid by log marginal likelihood on at most ``gp_window`` training pairs.
    """
    season = int(params.get("seasonal_period") or 0)
    lags = list(range(1, int(params["gp_lags"]) + 1))
    if season and season not in lags:
        lags.append(season)
    recent = y[-(int(params["gp_window"]) + max(lags)):]
    mean, scale = float(recent.mean()), float(recent.std())
    if scale <= 1e-12 * (1.0 + abs(mean)):
        return np.full(h, y[-1])
    z = list((recent - mean) / scale)
    series = np.asarray(z)
    X = np.column_stack([series[max(lags) - k: len(series) - k] for k in lags])
    target = series[max(lags):]
    squared = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    linear = X @ X.T / len(lags)
    best = None
    for length in params["gp_lengthscales"]:
        kernel = np.exp(-0.5 * squared / (length * length * len(lags))) + linear
        for noise in params["gp_noise"]:
            try:
                factor = np.linalg.cholesky(kernel + noise * np.eye(len(X)))
            except np.linalg.LinAlgError:
                continue
            alpha = np.linalg.solve(factor.T, np.linalg.solve(factor, target))
            evidence = -0.5 * float(target @ alpha) - float(np.sum(np.log(np.diag(factor))))
            if best is None or evidence > best[0]:
                best = (evidence, length, alpha)
    if best is None:
        raise PredictionNumericalError("The Gaussian-process kernel could not be factorised")
    _, length, alpha = best
    out = []
    for _ in range(h):
        query = np.asarray([z[-k] for k in lags])
        similarity = np.exp(-0.5 * np.sum((X - query) ** 2, axis=1) / (length * length * len(lags))) + X @ query / len(lags)
        z.append(float(similarity @ alpha))
        out.append(z[-1] * scale + mean)
    return _finite(np.asarray(out))


FORECASTERS: dict[str, Callable[[np.ndarray, int, Mapping[str, Any]], np.ndarray]] = {
    "naive": naive, "seasonal_naive": seasonal_naive, "drift": drift, "holt": holt,
    "ar_ridge": ar_ridge, "bayesian_ar": bayesian_ar, "gp": gaussian_process,
}

ASSUMPTIONS: dict[str, str] = {
    "naive": "The series stays at its latest value.",
    "seasonal_naive": "The latest season repeats.",
    "drift": "The average change over the history continues.",
    "holt": "Level and damped trend evolve smoothly; parameters minimise one-step error on the history.",
    "ar_ridge": "Stationary linear dependence on recent values, or on recent seasonal changes when a season is declared.",
    "bayesian_ar": "Linear dependence on recent values with independent Gaussian errors at each horizon.",
    "gp": "The next value depends smoothly on recent values, as it did within the training window.",
}


def rolling(model_id: str, y: np.ndarray, lengths: Sequence[int], h: int, params: Mapping[str, Any]) -> np.ndarray:
    """Forecasts from each prefix ``y[:length]``; exponential smoothing does it in one pass."""
    if model_id == "holt":
        return _finite(_holt_pass(y[: max(lengths)], h, params, list(lengths))[0])
    return np.vstack([FORECASTERS[model_id](y[:length], h, params) for length in lengths])


__all__ = [
    "ASSUMPTIONS", "FORECASTERS", "ar_ridge", "bayesian_ar", "bayesian_ar_predictive", "drift", "gaussian_process", "holt",
    "holt_parameters", "min_history", "naive", "rolling", "seasonal_naive",
]

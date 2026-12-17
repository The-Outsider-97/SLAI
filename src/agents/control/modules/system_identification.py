"""Bounded least-squares identification of ``x[k+1] = A x[k] + B u[k]`` from supplied records (Ljung, 2010).

Requires measured states.  Data are split in time (no shuffling) into training and held-out validation
blocks; a model is ``accepted`` only when the regression is well conditioned, sufficiently excited and
predicts the held-out block within the configured error.  The result is a *candidate*: it is never
registered, promoted or applied automatically.  No excitation signal is ever sent to equipment.

``RecursiveLeastSquares`` is the exponentially weighted recursion for offline or shadow use.
"""
from __future__ import annotations

__version__ = "2.4.0"

from typing import Any

import numpy as np

from ..control_types import ControlSettings
from ..utils.control_errors import ControlBudgetError, ControlNumericalError, ControlValidationError
from ..utils.control_helpers import fields, integer, matrix, number

_MULTI_STEP = 20


def _nrmse(predicted: np.ndarray, actual: np.ndarray) -> float:
    spread = np.std(actual, axis=0)
    error = np.sqrt(np.mean((predicted - actual) ** 2, axis=0))
    return float(np.max(error / np.where(spread > 1e-12, spread, 1.0)))


def _multi_step(A: np.ndarray, B: np.ndarray, x: np.ndarray, u: np.ndarray, window: int) -> float:
    """Free-run prediction error over consecutive windows, restarted from the measured state."""
    predicted = np.empty_like(x[1:])
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, u.shape[0], window):
            state = x[start]
            for k in range(start, min(start + window, u.shape[0])):
                state = A @ state + B @ u[k]
                predicted[k] = state
        value = _nrmse(predicted, x[1:])
    return value if np.isfinite(value) else 1e12


def identify(data: Any, settings: ControlSettings) -> dict[str, Any]:
    """``data = {"states": (K+1) x n, "inputs": K x m}`` sampled at one fixed period."""
    spec = fields(data, ("states", "inputs"), (), "data")
    limit = settings.limits["max_identification_samples"]
    for name in ("states", "inputs"):
        if not isinstance(spec[name], (list, tuple)) or not spec[name]:
            raise ControlValidationError("Identification data must be non-empty arrays", context={"field": f"data.{name}"})
        if len(spec[name]) > limit + 1:
            raise ControlBudgetError("Identification record exceeds the sample budget")
    x = matrix(spec["states"], None, None, "data.states", max_size=limit + 1)
    u = matrix(spec["inputs"], None, None, "data.inputs", max_size=limit + 1)
    n, m, K = x.shape[1], u.shape[1], u.shape[0]
    if n > settings.limits["max_state_dim"] or m > settings.limits["max_input_dim"]:
        raise ControlBudgetError("Identification dimensions exceed the configured limits")
    if x.shape[0] != K + 1:
        raise ControlValidationError("states must have exactly one more sample than inputs", context={"field": "data.states"})

    options = settings.identification
    holdout = max(2, int(round(K * options["validation_fraction"])))
    train = K - holdout
    parameters = n + m
    base = {"candidate_only": True, "samples": K, "training_samples": train, "validation_samples": holdout}
    if train < options["min_samples_per_parameter"] * parameters:
        return {**base, "status": "rejected", "reasons": ["too_few_samples"]}

    regressors, targets = np.hstack([x[:train], u[:train]]), x[1:train + 1]
    scale = np.sqrt(np.mean(regressors ** 2, axis=0))
    if np.any(scale <= 1e-12):
        return {**base, "status": "rejected", "reasons": ["insufficient_excitation: a regressor is identically zero"]}
    normalised = regressors / scale
    singular = np.linalg.svd(normalised, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf")
    rank = int(np.sum(singular > singular[0] * 1e-9))
    base.update(rank=rank, parameters_per_state=parameters, condition_number=min(condition, 1e300))
    if rank < parameters or condition > options["max_condition_number"]:
        return {**base, "status": "rejected", "reasons": ["not_identifiable: regressors are collinear or poorly excited"]}

    theta = np.linalg.lstsq(normalised, targets, rcond=None)[0] / scale[:, None]     # (n+m, n)
    A, B = theta[:n].T, theta[n:].T
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise ControlNumericalError("Identification produced non-finite parameters")
    residual = targets - regressors @ theta
    variance = np.sum(residual ** 2, axis=0) / max(1, train - parameters)
    information = np.linalg.pinv(normalised.T @ normalised) / np.outer(scale, scale)
    errors = np.sqrt(np.outer(variance, np.clip(np.diag(information), 0.0, None)))     # (n, n+m)

    xv, uv = x[train:], u[train:]
    one_step = _nrmse(xv[:-1] @ A.T + uv @ B.T, xv[1:])
    multi_step = _multi_step(A, B, xv, uv, min(_MULTI_STEP, holdout))
    reasons = []
    if one_step > options["max_validation_nrmse"]:
        reasons.append("held_out_one_step_error_too_large")
    if multi_step > options["max_validation_nrmse"]:
        reasons.append("held_out_multi_step_error_too_large")
    return {
        **base, "status": "rejected" if reasons else "accepted", "reasons": reasons,
        "A": A.tolist(), "B": B.tolist(), "residual_std": np.sqrt(variance).tolist(),
        "A_std_error": errors[:, :n].tolist(), "B_std_error": errors[:, n:].tolist(),
        "validation": {"one_step_nrmse": one_step, "multi_step_nrmse": multi_step, "window": min(_MULTI_STEP, holdout)},
        "assumptions": ["linear time-invariant, no offset", "states measured", "residuals uncorrelated with regressors"],
    }


class RecursiveLeastSquares:
    def __init__(self, n: int, m: int, *, forgetting: float = 1.0, initial_covariance: float = 1e6,
                 max_covariance_trace: float = 1e12) -> None:
        self.n, self.m = integer(n, "n", 1, 256), integer(m, "m", 1, 256)
        self.forgetting = number(forgetting, "forgetting", 0.95, 1.0)
        size = self.n + self.m
        self.theta = np.zeros((self.n, size))
        self.P = np.eye(size) * number(initial_covariance, "initial_covariance", 1e-9)
        self.max_trace = float(max_covariance_trace)
        self.samples = 0

    def update(self, x: Any, u: Any, x_next: Any) -> str:
        """Absorb one transition; returns ``"covariance_windup"`` (and changes nothing) when unbounded."""
        z = np.concatenate([np.asarray(x, dtype=float).reshape(self.n), np.asarray(u, dtype=float).reshape(self.m)])
        target = np.asarray(x_next, dtype=float).reshape(self.n)
        if not (np.all(np.isfinite(z)) and np.all(np.isfinite(target))):
            raise ControlValidationError("Identification sample must be finite", context={"field": "sample"})
        Pz = self.P @ z
        gain = Pz / (self.forgetting + z @ Pz)
        covariance = (self.P - np.outer(gain, Pz)) / self.forgetting
        covariance = (covariance + covariance.T) / 2.0
        if float(np.trace(covariance)) > self.max_trace:
            return "covariance_windup"
        self.theta = self.theta + np.outer(target - self.theta @ z, gain)
        self.P = covariance
        self.samples += 1
        return "updated"

    @property
    def A(self) -> np.ndarray:
        return self.theta[:, :self.n].copy()

    @property
    def B(self) -> np.ndarray:
        return self.theta[:, self.n:].copy()


__all__ = ["RecursiveLeastSquares", "identify"]

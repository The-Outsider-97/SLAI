"""Kalman filtering (Kalman, 1960) with Joseph-form update, gating and missing measurements.

Predict:  ``x = A x + B u``,  ``P = A P A' + Q_w``
Update:   ``S = C P C' + R``,  ``K`` from a linear solve of ``S K' = C P``,
          ``P = (I-KC) P (I-KC)' + K R K'``

``u`` is the input actually applied over the preceding interval; it is never assumed.  A measurement
whose normalised innovation squared exceeds the chi-square gate is not absorbed.  Covariances are
validated, never silently repaired.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping
from typing import Any

import numpy as np

from scipy.special import chdtri

from ..control_types import ControlSettings, StateEstimate, SystemDefinition
from ..utils.control_errors import ControlModelError, ControlNumericalError, ControlValidationError
from ..utils.control_helpers import fields, symmetric, vector


def predict(A: np.ndarray, B: np.ndarray, x: np.ndarray, P: np.ndarray, u: np.ndarray, Qw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    covariance = A @ P @ A.T + Qw
    return A @ x + B @ u, (covariance + covariance.T) / 2.0


def innovation(C: np.ndarray, x: np.ndarray, P: np.ndarray, y: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    nu = y - C @ x
    S = C @ P @ C.T + R
    try:
        nis = float(nu @ np.linalg.solve(S, nu))
    except np.linalg.LinAlgError as exc:
        raise ControlNumericalError("Innovation covariance is singular", cause=exc) from exc
    return nu, S, nis


def update(C: np.ndarray, x: np.ndarray, P: np.ndarray, y: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    nu, S, nis = innovation(C, x, P, y, R)
    K = np.linalg.solve(S, C @ P).T
    identity_minus = np.eye(x.size) - K @ C
    covariance = identity_minus @ P @ identity_minus.T + K @ R @ K.T
    return x + K @ nu, (covariance + covariance.T) / 2.0, nis


class Estimator:
    """Per-session estimation policy; the mutable part is a JSON-safe state dictionary."""

    def __init__(self, system: SystemDefinition, spec: Any, settings: ControlSettings) -> None:
        self.system, self.settings = system, settings
        self.direct = system.direct_state
        options = {} if spec is None else fields(spec, (), ("x0", "P0"), "estimator")
        if self.direct:
            if options:
                raise ControlValidationError("A directly measured state takes no estimator prior", context={"field": "estimator"})
            self.x0, self.P0 = None, None
            return
        if np.any(system.D):
            raise ControlModelError("Estimation in a session requires D = 0")
        if system.process_noise is None or system.measurement_noise is None:
            raise ControlModelError("Output-feedback estimation requires declared process and measurement noise")
        if "x0" not in options or "P0" not in options:
            raise ControlValidationError("Output-feedback estimation requires a prior x0 and P0", context={"field": "estimator"})
        self.x0 = vector(options["x0"], system.n, "x0")
        self.P0 = symmetric(options["P0"], system.n, "P0", definite=False, tolerance=settings.numerics["symmetry_tolerance"])

    def initial_state(self) -> dict[str, Any]:
        return {"x": None if self.x0 is None else self.x0.tolist(), "P": None if self.P0 is None else self.P0.tolist(),
                "started": False, "missing": 0, "inconsistent": 0}

    def step(self, state: Mapping[str, Any], y: np.ndarray, applied: np.ndarray | None, periods: int) -> tuple[StateEstimate, dict[str, Any]]:
        """Advance ``periods`` sample periods under ``applied`` and absorb the available channels of ``y``."""
        out = dict(state)
        missing = int(np.count_nonzero(np.isnan(y)))
        if self.direct:
            return self._direct(out, y, applied, periods, missing)
        system, limits = self.system, self.settings.estimation
        x, P = np.asarray(out["x"], dtype=float), np.asarray(out["P"], dtype=float)
        if out["started"]:
            if applied is None:
                return StateEstimate("uncertain", None, missing_channels=missing, reason="applied_input_unknown"), dict(state)
            for _ in range(periods):
                x, P = predict(system.A, system.B, x, P, applied, system.process_noise)
        available = ~np.isnan(y)
        status, reason, nis = "predicted", None, None
        if np.any(available):
            C = system.C[available]
            R = system.measurement_noise[np.ix_(available, available)]
            _, _, nis = innovation(C, x, P, y[available], R)
            if nis > chdtri(int(available.sum()), 1.0 - limits["nis_probability"]):
                out["inconsistent"] = out["inconsistent"] + 1
                reason = "innovation_gate_rejected_measurement"
            else:
                x, P, _ = update(C, x, P, y[available], R)
                out["inconsistent"], status = 0, "ok"
        out["missing"] = 0 if status == "ok" else out["missing"] + max(1, periods)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(P))):
            raise ControlNumericalError("Estimator produced non-finite values")
        if float(np.linalg.eigvalsh(P)[0]) < -self.settings.numerics["symmetry_tolerance"] * max(1.0, float(np.abs(P).max())):
            raise ControlNumericalError("Estimator covariance lost positive semidefiniteness")
        out.update(x=x.tolist(), P=P.tolist(), started=True)
        if out["inconsistent"] >= limits["max_inconsistent_updates"]:
            status, reason = "uncertain", "innovations_inconsistent"
        elif out["missing"] > limits["max_missing_updates"]:
            status, reason = "uncertain", "too_many_missing_measurements"
        elif float(np.trace(P)) > limits["max_covariance_trace"]:
            status, reason = "uncertain", "covariance_too_large"
        return StateEstimate(status, x, P, nis, missing, reason), out

    def _direct(self, out: dict[str, Any], y: np.ndarray, applied: np.ndarray | None, periods: int, missing: int) -> tuple[StateEstimate, dict[str, Any]]:
        if missing == 0:
            out.update(x=y.tolist(), started=True, missing=0)
            return StateEstimate("ok", np.array(y)), out
        if not out["started"] or applied is None:
            return StateEstimate("uncertain", None, missing_channels=missing, reason="no_basis_for_prediction"), out
        x = np.asarray(out["x"], dtype=float)
        for _ in range(periods):
            x = self.system.A @ x + self.system.B @ applied
        available = ~np.isnan(y)
        x[available] = y[available]
        out.update(x=x.tolist(), missing=out["missing"] + max(1, periods))
        status = "predicted" if out["missing"] <= self.settings.estimation["max_missing_updates"] else "uncertain"
        return StateEstimate(status, x, None, None, missing, None if status == "predicted" else "too_many_missing_measurements"), out


__all__ = ["Estimator", "innovation", "predict", "update"]

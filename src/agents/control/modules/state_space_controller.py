"""Linear state-space analysis, discrete LQR and steady-state targets.

LQR solves the discrete algebraic Riccati equation::

    P = A'PA - A'PB (R + B'PB)^-1 B'PA + Q,      K = (R + B'PB)^-1 B'PA,      u = u_s - K (x - x_s)

The solver is ``scipy.linalg.solve_discrete_are`` (generalised Schur method in the line of Laub, 1979).
Every solution is accepted only after a residual and closed-loop spectral-radius check.  The stability
claim is for the *unconstrained* loop on the declared model; it is not a constraint guarantee.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from scipy.linalg import solve_discrete_are

from ..control_types import ControllerOutput, ControlSettings, ProposalStatus, SystemDefinition
from ..utils.control_errors import ControlModelError, ControlNumericalError, ControlValidationError
from ..utils.control_helpers import fields, one_of, symmetric

_RANK_TOLERANCE = 1e-9


def spectral_radius(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def _pbh(A: np.ndarray, B: np.ndarray, *, unstable_only: bool) -> bool:
    """Popov-Belevitch-Hautus rank test, on all modes or only on those with ``|lambda| >= 1``."""
    n = A.shape[0]
    scale = max(1.0, float(np.linalg.norm(A)), float(np.linalg.norm(B)))
    for eigenvalue in np.linalg.eigvals(A):
        if unstable_only and abs(eigenvalue) < 1.0 - 1e-9:
            continue
        pencil = np.hstack([eigenvalue * np.eye(n) - A, B.astype(complex)])
        if np.linalg.svd(pencil, compute_uv=False)[n - 1] <= _RANK_TOLERANCE * scale:
            return False
    return True


def analyze(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> dict[str, Any]:
    radius = spectral_radius(A)
    return {
        "spectral_radius": radius, "open_loop_stable": radius < 1.0,
        "controllable": _pbh(A, B, unstable_only=False), "stabilizable": _pbh(A, B, unstable_only=True),
        "observable": _pbh(A.T, C.T, unstable_only=False), "detectable": _pbh(A.T, C.T, unstable_only=True),
        "method": "PBH rank test",
    }


@dataclass(frozen=True)
class LQRDesign:
    K: np.ndarray
    P: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    residual: float
    closed_loop_radius: float

    def evidence(self) -> dict[str, Any]:
        return {"riccati_residual": self.residual, "closed_loop_spectral_radius": self.closed_loop_radius,
                "stability_margin": 1.0 - self.closed_loop_radius}


def weights(system: SystemDefinition, Q: Any, R: Any, settings: ControlSettings) -> tuple[np.ndarray, np.ndarray]:
    tol = settings.numerics["symmetry_tolerance"]
    return (symmetric(Q, system.n, "Q", definite=False, tolerance=tol),
            symmetric(R, system.m, "R", definite=True, tolerance=tol))


def design_lqr(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, settings: ControlSettings) -> LQRDesign:
    if not _pbh(A, B, unstable_only=True):
        raise ControlModelError("(A, B) is not stabilizable")
    values, vectors = np.linalg.eigh(Q)
    root = (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T
    if not _pbh(A.T, root.T, unstable_only=True):
        raise ControlModelError("(A, sqrt(Q)) is not detectable: an unstable mode is not penalised")
    if np.linalg.cond(R) > settings.numerics["max_condition_number"]:
        raise ControlNumericalError("R is too ill-conditioned")
    try:
        P = solve_discrete_are(A, B, Q, R)
        P = (P + P.T) / 2.0
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    except (np.linalg.LinAlgError, ValueError) as exc:
        raise ControlNumericalError("Discrete Riccati equation could not be solved", cause=exc) from exc
    residual_matrix = A.T @ P @ A - A.T @ P @ B @ K + Q - P
    residual = float(np.linalg.norm(residual_matrix) / (1.0 + np.linalg.norm(P)))
    radius = spectral_radius(A - B @ K)
    if not np.isfinite(residual) or residual > settings.numerics["riccati_residual_tolerance"]:
        raise ControlNumericalError("Riccati residual exceeds tolerance")
    if float(np.linalg.eigvalsh(P)[0]) < -settings.numerics["symmetry_tolerance"] * max(1.0, float(np.abs(P).max())):
        raise ControlNumericalError("Riccati solution is not positive semidefinite")
    if not radius < 1.0 - settings.numerics["stability_margin"]:
        raise ControlNumericalError("Closed loop is not asymptotically stable")
    return LQRDesign(K, P, Q, R, residual, radius)


def steady_state_target(A: np.ndarray, B: np.ndarray, H: np.ndarray, target: np.ndarray,
                        tolerance: float = 1e-8) -> tuple[np.ndarray, np.ndarray] | None:
    """``(x_s, u_s)`` with ``x_s = A x_s + B u_s`` and ``H x_s = target``; ``None`` when unattainable."""
    n, m = A.shape[0], B.shape[1]
    system = np.block([[A - np.eye(n), B], [H, np.zeros((H.shape[0], m))]])
    rhs = np.concatenate([np.zeros(n), target])
    solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
    if np.linalg.norm(system @ solution - rhs) > tolerance * (1.0 + np.linalg.norm(rhs)):
        return None
    return solution[:n], solution[n:]


class LQRController:
    kind = "lqr"
    needs_state_estimate = True

    def __init__(self, system: SystemDefinition, params: Any, settings: ControlSettings, **_: Any) -> None:
        spec = fields(params, ("Q", "R"), ("saturation",), "controller")
        Q, R = weights(system, spec["Q"], spec["R"], settings)
        self.design = design_lqr(system.A, system.B, Q, R, settings)
        self.saturation = one_of(spec.get("saturation", "reject"), ("reject", "saturate"), "saturation")

    def initial_state(self, bumpless_input: np.ndarray | None = None) -> dict[str, Any]:
        return {}

    def evidence(self) -> dict[str, Any]:
        return {"controller": self.kind, **self.design.evidence(), "stability_claim": "unconstrained nominal loop only"}

    def compute(self, state: Mapping[str, Any], context: Any) -> ControllerOutput:
        reference = context.reference
        if reference.states is None:
            raise ControlValidationError("LQR requires a reference expressible as a state target", context={"field": "reference"})
        u = reference.inputs[0] - self.design.K @ (context.state - reference.states[0])
        saturated = False
        reasons: tuple[str, ...] = ()
        if self.saturation == "saturate":
            lower, upper = context.envelope.input_window(context.previous_input, context.dt)
            if np.any(lower > upper):
                return ControllerOutput(ProposalStatus.INFEASIBLE, None, {}, reasons=("input_window_empty",))
            limited = np.clip(u, lower, upper)
            saturated = bool(np.any(limited != u))
            u = limited
            reasons = ("saturated: unconstrained stability claim does not apply",) if saturated else ()
        return ControllerOutput(ProposalStatus.PROPOSED, u, {}, saturated=saturated, reasons=reasons)


__all__ = ["LQRController", "LQRDesign", "analyze", "design_lqr", "spectral_radius", "steady_state_target", "weights"]

"""Robust linear MPC by constraint tightening for bounded additive disturbances.

Plant: ``x+ = A x + B u + w`` with ``|w_i| <= wbar_i`` and a directly measured state.  Predictions are
nominal from ``z0 = x``; the constraints at step ``k`` are tightened by the reach of the disturbance
under the disturbance feedback ``-K`` (the LQR gain)::

    state:  |e_i' sum_{j<k} |Acl^j| wbar        input:  |K_r Acl^j| wbar summed over j<k

and ``z_N`` must lie in the maximal disturbance-invariant admissible set (Kolmanovsky & Gilbert, 1998).
This is the tightening scheme of Chisci, Rossiter & Zappa (2001), in the tube-MPC family of Mayne,
Seron & Rakovic (2005) *without* the free initial nominal state.  Under these assumptions it gives
recursive feasibility and constraint satisfaction for every admissible disturbance sequence.

Unsupported (reported, never silently replaced by nominal MPC): output feedback, measurement noise,
slew limits, parametric model error, missing disturbance bounds, time-varying references.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping
from dataclasses import dataclass
from threading import RLock
from typing import Any

import numpy as np

from ..control_types import ControllerOutput, ControlSettings, ProposalStatus, SystemDefinition
from ..utils.control_errors import ControlBudgetError, ControlInfeasibleError, ControlModelError
from ..utils.control_helpers import digest, fields, integer
from .predictive_controller import Horizon, admissible_set, prediction_matrices, state_input_rows, tracking_cost
from .state_space_controller import design_lqr, weights

_STATUS = {"infeasible": ProposalStatus.INFEASIBLE, "timeout": ProposalStatus.TIMEOUT, "failed": ProposalStatus.REJECTED}


@dataclass(frozen=True)
class DisturbanceTube:
    """Outer bound of the disturbance reach set under ``Acl``: exact terms plus a norm bound on the tail."""

    powers: np.ndarray            # (terms, n, n): I, Acl, Acl^2, ...
    Acl: np.ndarray
    wbar: np.ndarray
    tail: float                   # bound on sum_{k >= terms} ||Acl^k w||_inf

    def partial(self, rows: np.ndarray, steps: int) -> np.ndarray:
        """``max rows . e`` after ``steps`` disturbances starting from ``e = 0`` (exact support)."""
        total = np.zeros(rows.shape[0])
        if not np.any(self.wbar):
            return total
        power = self.powers[0]
        for index in range(steps):
            if index:
                power = self.powers[index] if index < len(self.powers) else self.Acl @ power
            total += np.abs(rows @ power) @ self.wbar
        return total

    def limit(self, rows: np.ndarray) -> np.ndarray:
        """Upper bound of the support of the minimal robust invariant set."""
        if not np.any(self.wbar):
            return np.zeros(rows.shape[0])
        return self.partial(rows, len(self.powers)) + np.abs(rows).sum(axis=1) * self.tail


def disturbance_tube(Acl: np.ndarray, wbar: np.ndarray, settings: ControlSettings) -> DisturbanceTube:
    """Truncate the infinite reach sum where its remainder is below ``tube_alpha_max`` of ``max(wbar)``.

    With ``a = ||Acl^s||_inf < 1`` and ``S = sum_{i<s} ||Acl^i||_inf`` the remainder is at most
    ``max(wbar) * S * a / (1 - a)`` (submultiplicativity).
    """
    n = Acl.shape[0]
    if not np.any(wbar):
        return DisturbanceTube(np.eye(n)[None], Acl, np.zeros(n), 0.0)
    powers, total = [np.eye(n)], 1.0
    for _ in range(settings.numerics["tube_max_terms"]):
        power = Acl @ powers[-1]
        a = float(np.linalg.norm(power, np.inf))
        if a < 1.0 and total * a / (1.0 - a) <= settings.numerics["tube_alpha_max"]:
            return DisturbanceTube(np.stack(powers), Acl, wbar, float(wbar.max()) * total * a / (1.0 - a))
        powers.append(power)
        total += a
    raise ControlInfeasibleError("Disturbance tube did not contract within the configured number of terms")


class TubeDesign:
    """Offline ingredients shared by robust MPC and the predictive safety filter."""

    def __init__(self, system: SystemDefinition, Q: np.ndarray, R: np.ndarray, horizon: int, settings: ControlSettings,
                 envelope: Any, *, require_disturbance: bool) -> None:
        if not system.direct_state:
            raise ControlModelError("Tube tightening requires a directly measured, noise-free state")
        if envelope.has_rate_limits:
            raise ControlModelError("Slew limits are not supported by the tube formulation")
        wbar = system.disturbance_bound
        if require_disturbance and (wbar is None or not np.any(wbar)):
            raise ControlModelError("Robust MPC requires a declared non-zero disturbance bound")
        if horizon * system.m > settings.limits["max_decision_variables"]:
            raise ControlBudgetError("horizon x inputs exceeds the decision-variable budget")
        self.system, self.settings, self.envelope, self.horizon = system, settings, envelope, horizon
        self.lqr = design_lqr(system.A, system.B, Q, R, settings)
        self.Acl = system.A - system.B @ self.lqr.K
        self.tube = disturbance_tube(self.Acl, np.zeros(system.n) if wbar is None else wbar, settings)
        self.Phi, self.Gamma = prediction_matrices(system.A, system.B, horizon)
        identity, K = np.eye(system.n), self.lqr.K
        state_margin = np.array([self.tube.partial(identity, k) for k in range(1, horizon + 1)])
        input_margin = np.array([self.tube.partial(K, k) for k in range(horizon)])
        self.state_lower = envelope.state_lower + state_margin
        self.state_upper = envelope.state_upper - state_margin
        self.input_lower = envelope.input_lower + input_margin
        self.input_upper = envelope.input_upper - input_margin
        if (np.any(envelope.state_lower + self.tube.limit(identity) >= envelope.state_upper - self.tube.limit(identity))
                or np.any(envelope.input_lower + self.tube.limit(K) >= envelope.input_upper - self.tube.limit(K))):
            raise ControlInfeasibleError("Constraints are too tight for the declared disturbance bound")
        self._cache: dict[str, Any] = {}
        self._lock = RLock()

    def terminal_set(self, x_s: np.ndarray, u_s: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        key = digest([np.round(x_s, 12).tolist(), np.round(u_s, 12).tolist()])
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        e = self.envelope
        H, h = state_input_rows(self.system.n, self.lqr.K, e.state_lower, e.state_upper, e.input_lower, e.input_upper, x_s, u_s)
        if H.shape[0] and np.any(h - self.tube.limit(H) < 0):
            result = None
        else:
            result = admissible_set(self.Acl, H, lambda t: h - self.tube.partial(H, self.horizon + t),
                                    self.settings.numerics["max_admissible_set_steps"], self.settings.limits["max_constraint_rows"])
        with self._lock:
            if len(self._cache) >= 32:
                self._cache.clear()
            self._cache[key] = result
        return result

    def horizon_data(self) -> Horizon:
        return Horizon(self.Phi, self.Gamma, self.state_lower, self.state_upper, self.input_lower, self.input_upper,
                       np.full(self.system.m, np.inf))

    def guarantee(self) -> str:
        kind = "robust" if np.any(self.tube.wbar) else "nominal"
        return f"{kind} recursive feasibility and constraint satisfaction under the declared model assumptions"


class RobustMPCController:
    kind = "robust_mpc"
    needs_state_estimate = True

    def __init__(self, system: SystemDefinition, params: Any, settings: ControlSettings, *, envelope: Any = None, **_: Any) -> None:
        spec = fields(params, ("Q", "R", "horizon"), (), "controller")
        horizon = integer(spec["horizon"], "horizon", 1, settings.limits["max_horizon"])
        Q, R = weights(system, spec["Q"], spec["R"], settings)
        self.design = TubeDesign(system, Q, R, horizon, settings, envelope or system.constraints, require_disturbance=True)
        self.system, self.settings, self.horizon = system, settings, horizon

    def initial_state(self, bumpless_input: np.ndarray | None = None) -> dict[str, Any]:
        return {}

    def evidence(self) -> dict[str, Any]:
        return {"controller": self.kind, "horizon": self.horizon, "tube_terms": int(len(self.design.tube.powers)),
                "tube_tail_bound": self.design.tube.tail, "guarantee": self.design.guarantee(), **self.design.lqr.evidence()}

    def compute(self, state: Mapping[str, Any], context: Any) -> ControllerOutput:
        design, N, system = self.design, self.horizon, self.system
        reference, tolerance = context.reference, self.settings.numerics["constraint_tolerance"]
        if not reference.constant or reference.states is None:
            return ControllerOutput(ProposalStatus.UNSUPPORTED, None, {}, reasons=("robust_mpc_requires_a_constant_reference",))
        x = context.state
        if context.envelope.state_violations(x, tolerance):
            return ControllerOutput(ProposalStatus.INFEASIBLE, None, {}, reasons=("current_state_violates_constraints",))
        x_s, u_s = reference.states[0], reference.inputs[0]
        admissible = design.terminal_set(x_s, u_s)
        if admissible is None:
            return ControllerOutput(ProposalStatus.INFEASIBLE, None, {}, reasons=("no_robust_terminal_set_for_reference",))
        horizon = design.horizon_data()
        x_ref, u_ref = np.tile(x_s, (N + 1, 1)), np.tile(u_s, (N, 1))
        H, f = tracking_cost(horizon, x, x_ref, u_ref, design.lqr.Q, design.lqr.R, design.lqr.P)
        result = context.solver(H, f, time_limit=context.time_limit, **horizon.constraints(x, (*admissible, x_s), None))
        evidence = {"solver": dict(result.diagnostics), "guarantee": design.guarantee(), "horizon": N}
        if result.status != "optimal":
            return ControllerOutput(_STATUS[result.status], None, {}, evidence=evidence, reasons=(f"qp_{result.status}",))
        U = result.x.reshape(N, system.m)
        problems = horizon.verify(system.A, system.B, x, U, None, np.full(system.m, np.inf), 10 * tolerance)
        if problems:
            return ControllerOutput(ProposalStatus.REJECTED, None, {}, evidence=evidence, reasons=tuple(problems[:5]))
        return ControllerOutput(ProposalStatus.PROPOSED, U[0].copy(), {}, evidence=evidence)


__all__ = ["DisturbanceTube", "RobustMPCController", "TubeDesign", "disturbance_tube"]

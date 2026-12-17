"""Linear constrained receding-horizon MPC (Mayne, Rawlings, Rao & Scokaert, 2000).

At each step, with ``z0 = x`` (the current estimate), solve over ``u_0 .. u_{N-1}``::

    min  sum_{k<N} |z_k - x_r|_Q^2 + |u_k - u_r|_R^2  +  |z_N - x_r|_P^2
    s.t. z_{k+1} = A z_k + B u_k,  state, input and slew bounds,  terminal condition

and apply only ``u_0``.  ``P`` is the LQR Riccati solution.  Terminal conditions:

* ``invariant`` -- ``z_N`` lies in the maximal admissible set of the LQR law (Gilbert & Tan, 1991).
  With an exact model, no disturbance, a constant reference, no slew limits and a directly measured
  state this gives recursive feasibility and asymptotic stability;
* ``equality``  -- ``z_N = x_r`` (same guarantee, smaller region of attraction);
* ``cost_only`` -- terminal penalty only; **no** feasibility or stability guarantee.

The QP is condensed and handed to the Optimization subsystem through ``context.solver``.  The returned
sequence is re-simulated and re-checked here before its first element is proposed.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import RLock
from typing import Any

import numpy as np

from scipy.optimize import linprog

from ..control_types import ControllerOutput, ControlSettings, ProposalStatus, SystemDefinition
from ..utils.control_errors import ControlBudgetError, ControlNumericalError, ControlValidationError
from ..utils.control_helpers import digest, fields, integer, one_of
from .state_space_controller import design_lqr, weights

TERMINAL_MODES = ("invariant", "equality", "cost_only")
_STATUS = {"infeasible": ProposalStatus.INFEASIBLE, "timeout": ProposalStatus.TIMEOUT, "failed": ProposalStatus.REJECTED}


def prediction_matrices(A: np.ndarray, B: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """``Phi[k]``, ``Gamma[k]`` with ``z_{k+1} = Phi[k] x + Gamma[k] U`` for ``k = 0 .. horizon-1``."""
    n, m = A.shape[0], B.shape[1]
    Phi = np.zeros((horizon, n, n))
    Gamma = np.zeros((horizon, n, horizon * m))
    power, row = np.eye(n), np.zeros((n, horizon * m))
    for k in range(horizon):
        power = A @ power
        row = A @ row
        row[:, k * m:(k + 1) * m] += B
        Phi[k], Gamma[k] = power, row
    return Phi, Gamma


def admissible_set(Acl: np.ndarray, H: np.ndarray, bound_at: Callable[[int], np.ndarray], max_steps: int,
                   max_rows: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Maximal set ``{z : H Acl^t z <= bound_at(t) for all t}`` or ``None`` when not finitely determined.

    Finite determination (Gilbert & Tan, 1991; Kolmanovsky & Gilbert, 1998 for tightened bounds) is
    reached when every constraint of the next step is implied by those already held, verified by LP.
    """
    G, g = H.copy(), np.asarray(bound_at(0), dtype=float)
    if G.shape[0] == 0:
        return G, g
    power = np.eye(Acl.shape[0])
    for step in range(1, max_steps + 1):
        power = Acl @ power
        rows, bounds = H @ power, np.asarray(bound_at(step), dtype=float)
        added_rows, added_bounds = [], []
        for row, bound in zip(rows, bounds, strict=True):
            result = linprog(-row, A_ub=G, b_ub=g, bounds=(None, None), method="highs")
            if result.status == 2:
                return None                                    # the set is empty
            if result.status == 0 and -result.fun <= bound + 1e-9:
                continue
            if result.status not in (0, 3):
                raise ControlNumericalError("Admissible-set linear program failed", context={"lp_status": int(result.status)})
            added_rows.append(row)
            added_bounds.append(bound)
        if not added_rows:
            return G, g
        G, g = np.vstack([G, added_rows]), np.concatenate([g, added_bounds])
        if G.shape[0] > max_rows:
            raise ControlBudgetError("Admissible set exceeds the constraint budget")
    return None


def state_input_rows(n: int, K: np.ndarray, state_lower: np.ndarray, state_upper: np.ndarray, input_lower: np.ndarray,
                     input_upper: np.ndarray, x_s: np.ndarray, u_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``H dz <= h`` for ``dz = z - x_s`` under ``u = u_s - K dz``; unbounded faces are omitted."""
    H = np.vstack([np.eye(n), -np.eye(n), -K, K])
    h = np.concatenate([state_upper - x_s, x_s - state_lower, input_upper - u_s, u_s - input_lower])
    finite = np.isfinite(h)
    return H[finite], h[finite]


@dataclass(frozen=True)
class Horizon:
    """Constraint data of one finite-horizon problem.  Bound arrays are indexed by step."""

    Phi: np.ndarray
    Gamma: np.ndarray
    state_lower: np.ndarray       # (N, n) on z_1 .. z_N
    state_upper: np.ndarray
    input_lower: np.ndarray       # (N, m) on u_0 .. u_{N-1}
    input_upper: np.ndarray
    rate_step: np.ndarray         # (m,) admissible change between consecutive inputs, inf when free

    def constraints(self, x0: np.ndarray, terminal: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
                    equality: np.ndarray | None) -> dict[str, np.ndarray | None]:
        N, m = self.input_lower.shape
        rows: list[np.ndarray] = []
        rhs: list[float] = []
        for k in range(N):
            free = self.Phi[k] @ x0
            for i in np.flatnonzero(np.isfinite(self.state_upper[k])):
                rows.append(self.Gamma[k][i]); rhs.append(self.state_upper[k, i] - free[i])
            for i in np.flatnonzero(np.isfinite(self.state_lower[k])):
                rows.append(-self.Gamma[k][i]); rhs.append(free[i] - self.state_lower[k, i])
        for k in range(1, N):
            for j in np.flatnonzero(np.isfinite(self.rate_step)):
                row = np.zeros(N * m)
                row[k * m + j], row[(k - 1) * m + j] = 1.0, -1.0
                rows.append(row); rhs.append(self.rate_step[j])
                rows.append(-row); rhs.append(self.rate_step[j])
        if terminal is not None and terminal[0].shape[0]:
            G, g, x_s = terminal
            rows.extend(G @ self.Gamma[N - 1])
            rhs.extend(g - G @ (self.Phi[N - 1] @ x0 - x_s))
        A_eq = b_eq = None
        if equality is not None:
            A_eq, b_eq = self.Gamma[N - 1], equality - self.Phi[N - 1] @ x0
        return {
            "lb": self.input_lower.reshape(-1), "ub": self.input_upper.reshape(-1),
            "A_ub": np.asarray(rows) if rows else None, "b_ub": np.asarray(rhs) if rows else None,
            "A_eq": A_eq, "b_eq": b_eq,
        }

    def verify(self, A: np.ndarray, B: np.ndarray, x0: np.ndarray, U: np.ndarray, previous: np.ndarray | None,
               first_rate: np.ndarray, tolerance: float) -> list[str]:
        """Independent forward simulation of the solver's sequence against every bound."""
        problems: list[str] = []
        z, last = np.array(x0), previous
        for k, u in enumerate(U):
            if np.any(u < self.input_lower[k] - tolerance) or np.any(u > self.input_upper[k] + tolerance):
                problems.append(f"horizon_input_bound@{k}")
            limit = first_rate if k == 0 else self.rate_step
            if last is not None and np.any(np.abs(u - last) > limit + tolerance):
                problems.append(f"horizon_rate_bound@{k}")
            z, last = A @ z + B @ u, u
            if np.any(z < self.state_lower[k] - tolerance) or np.any(z > self.state_upper[k] + tolerance):
                problems.append(f"horizon_state_bound@{k + 1}")
        return problems


def tracking_cost(horizon: Horizon, x0: np.ndarray, x_ref: np.ndarray, u_ref: np.ndarray, Q: np.ndarray,
                  R: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Condensed ``0.5 U'HU + f'U`` of the tracking objective."""
    N, m = horizon.input_lower.shape
    H = np.kron(np.eye(N), 2.0 * R)
    f = -2.0 * (u_ref @ R).reshape(-1)
    for k in range(N):
        weight = P if k == N - 1 else Q
        gamma = horizon.Gamma[k]
        H += 2.0 * gamma.T @ weight @ gamma
        f += 2.0 * gamma.T @ weight @ (horizon.Phi[k] @ x0 - x_ref[k + 1])
    return (H + H.T) / 2.0, f


class MPCController:
    kind = "mpc"
    needs_state_estimate = True

    def __init__(self, system: SystemDefinition, params: Any, settings: ControlSettings, *, envelope: Any = None, **_: Any) -> None:
        spec = fields(params, ("Q", "R", "horizon"), ("terminal",), "controller")
        self.system, self.settings = system, settings
        self.envelope = envelope or system.constraints
        self.horizon = integer(spec["horizon"], "horizon", 1, settings.limits["max_horizon"])
        if self.horizon * system.m > settings.limits["max_decision_variables"]:
            raise ControlBudgetError("horizon x inputs exceeds the decision-variable budget")
        Q, R = weights(system, spec["Q"], spec["R"], settings)
        self.design = design_lqr(system.A, system.B, Q, R, settings)
        self.terminal = one_of(spec.get("terminal", "invariant"), TERMINAL_MODES, "terminal")
        self.Phi, self.Gamma = prediction_matrices(system.A, system.B, self.horizon)
        self._terminal_cache: dict[str, Any] = {}
        self._lock = RLock()
        if self.terminal == "invariant":
            origin = (np.zeros(system.n), np.zeros(system.m))
            if self._origin_admissible():
                self._terminal_set(*origin)               # surface design failures at initialisation

    def _origin_admissible(self) -> bool:
        e = self.envelope
        return bool(np.all(e.state_lower < 0) and np.all(e.state_upper > 0) and np.all(e.input_lower < 0) and np.all(e.input_upper > 0))

    def initial_state(self, bumpless_input: np.ndarray | None = None) -> dict[str, Any]:
        return {}

    def evidence(self) -> dict[str, Any]:
        return {"controller": self.kind, "horizon": self.horizon, "terminal": self.terminal, **self.design.evidence()}

    def _terminal_set(self, x_s: np.ndarray, u_s: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        key = digest([np.round(x_s, 12).tolist(), np.round(u_s, 12).tolist()])
        with self._lock:
            if key in self._terminal_cache:
                return self._terminal_cache[key]
        e = self.envelope
        H, h = state_input_rows(self.system.n, self.design.K, e.state_lower, e.state_upper, e.input_lower, e.input_upper, x_s, u_s)
        if np.any(h < 0):
            result = None
        else:
            result = admissible_set(self.system.A - self.system.B @ self.design.K, H, lambda _: h,
                                    self.settings.numerics["max_admissible_set_steps"], self.settings.limits["max_constraint_rows"])
        with self._lock:
            if len(self._terminal_cache) >= 32:
                self._terminal_cache.clear()
            self._terminal_cache[key] = result
        return result

    def guarantee(self, constant_reference: bool, envelope: Any) -> str:
        if self.terminal == "cost_only":
            return "none: terminal cost only"
        if not constant_reference:
            return "none: time-varying reference"
        if envelope.has_rate_limits:
            return "not certified with slew limits"
        if not self.system.direct_state:
            return "nominal only: assumes the estimate equals the true state"
        return "recursive feasibility and asymptotic stability for the exact, undisturbed model"

    def compute(self, state: Mapping[str, Any], context: Any) -> ControllerOutput:
        reference, envelope, N = context.reference, context.envelope, self.horizon
        if reference.states is None or reference.states.shape[0] < N + 1:
            raise ControlValidationError("MPC requires a state reference over the whole horizon", context={"field": "reference"})
        x = context.state
        if envelope.state_violations(x, self.settings.numerics["constraint_tolerance"]):
            return ControllerOutput(ProposalStatus.INFEASIBLE, None, {}, reasons=("current_state_violates_constraints",))
        first_lower, first_upper = envelope.input_window(context.previous_input, context.dt)
        if np.any(first_lower > first_upper):
            return ControllerOutput(ProposalStatus.INFEASIBLE, None, {}, reasons=("input_window_empty",))
        input_lower, input_upper = np.tile(envelope.input_lower, (N, 1)), np.tile(envelope.input_upper, (N, 1))
        input_lower[0], input_upper[0] = first_lower, first_upper
        horizon = Horizon(self.Phi, self.Gamma, np.tile(envelope.state_lower, (N, 1)), np.tile(envelope.state_upper, (N, 1)),
                          input_lower, input_upper, envelope.input_rate_limit * self.system.sample_period)
        x_ref, u_ref = reference.states[:N + 1], reference.inputs[:N]
        terminal = equality = None
        if self.terminal == "equality":
            equality = x_ref[N]
        elif self.terminal == "invariant" and reference.constant:
            admissible = self._terminal_set(x_ref[N], u_ref[-1])
            if admissible is None:
                return ControllerOutput(ProposalStatus.INFEASIBLE, None, {}, reasons=("no_admissible_terminal_set_for_reference",))
            terminal = (admissible[0], admissible[1], x_ref[N])
        H, f = tracking_cost(horizon, x, x_ref, u_ref, self.design.Q, self.design.R, self.design.P)
        constraints = horizon.constraints(x, terminal, equality)
        result = context.solver(H, f, time_limit=context.time_limit, **constraints)
        evidence = {"solver": dict(result.diagnostics), "guarantee": self.guarantee(reference.constant, envelope),
                    "horizon": N, "terminal": self.terminal}
        if result.status != "optimal":
            return ControllerOutput(_STATUS[result.status], None, {}, evidence=evidence, reasons=(f"qp_{result.status}",))
        U = result.x.reshape(N, self.system.m)
        first_rate = envelope.input_rate_limit * context.dt
        problems = horizon.verify(self.system.A, self.system.B, x, U, context.previous_input, first_rate,
                                  10 * self.settings.numerics["constraint_tolerance"])
        if problems:
            return ControllerOutput(ProposalStatus.REJECTED, None, {}, evidence=evidence, reasons=tuple(problems[:5]))
        evidence["predicted_terminal_state"] = (self.Phi[N - 1] @ x + self.Gamma[N - 1] @ result.x).tolist()
        return ControllerOutput(ProposalStatus.PROPOSED, U[0].copy(), {}, evidence=evidence)


__all__ = ["Horizon", "MPCController", "TERMINAL_MODES", "admissible_set", "prediction_matrices", "state_input_rows", "tracking_cost"]

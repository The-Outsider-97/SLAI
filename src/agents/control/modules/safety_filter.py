"""Minimal-modification safety filters for discrete-time linear plants.

``predictive`` (after Wabersich & Zeilinger, 2021, specialised to linear dynamics): choose the input
closest to the proposed one for which a tightened, invariant-terminal backup sequence exists.  With the
tube assumptions of ``robust_controller`` this is recursively feasible, hence safe for all future steps.

``cbf`` (discrete-time barrier form of Ames et al., 2017): each state face ``h(x) = c'x + d >= 0`` must
satisfy ``h(x+) >= (1 - gamma) h(x)`` for every admissible disturbance.  It constrains **one sampled
step** of the declared model; control invariance of the box is *not* certified, so it may later become
infeasible.  Continuous-time barrier conditions are not used as evidence.

An infeasible filter returns no input.  It never approves the unfiltered command, and it is a numerical
tool, not the Safety or Governance authority.
"""
from __future__ import annotations

__version__ = "2.4.0"

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..control_types import ControlSettings, SystemDefinition
from ..utils.control_errors import ControlModelError
from ..utils.control_helpers import fields, integer, number, one_of
from .robust_controller import TubeDesign
from .state_space_controller import weights

_REGULARISATION = 1e-6


@dataclass(frozen=True)
class FilterResult:
    status: str                    # "unchanged" | "modified" | "infeasible" | "timeout" | "failed"
    input: np.ndarray | None
    evidence: dict[str, Any]


class SafetyFilter:
    def __init__(self, system: SystemDefinition, params: Any, settings: ControlSettings, *, envelope: Any = None) -> None:
        spec = fields(params, ("method",), ("horizon", "Q", "R", "gamma"), "safety_filter")
        self.method = one_of(spec["method"], ("predictive", "cbf"), "safety_filter.method")
        self.system, self.settings = system, settings
        self.envelope = envelope or system.constraints
        if not self.envelope.has_state_bounds:
            raise ControlModelError("A safety filter needs a declared safe set (state bounds)")
        if self.method == "predictive":
            fields(spec, ("method", "horizon", "Q", "R"), (), "safety_filter")
            horizon = integer(spec["horizon"], "safety_filter.horizon", 1, settings.limits["max_horizon"])
            Q, R = weights(system, spec["Q"], spec["R"], settings)
            self.design = TubeDesign(system, Q, R, horizon, settings, self.envelope, require_disturbance=False)
        else:
            fields(spec, ("method", "gamma"), (), "safety_filter")
            self.gamma = number(spec["gamma"], "safety_filter.gamma", 1e-6, 1.0)
            if not system.direct_state:
                raise ControlModelError("The barrier filter requires a directly measured state")

    def apply(self, x: np.ndarray, nominal: np.ndarray, previous: np.ndarray | None, dt: float, solver: Any,
              time_limit: float) -> FilterResult:
        tolerance = self.settings.numerics["constraint_tolerance"]
        evidence: dict[str, Any] = {"method": self.method,
                                    "recursive_feasibility": self.design.guarantee() if self.method == "predictive" else "not certified"}
        if self.envelope.state_violations(x, tolerance):
            return FilterResult("infeasible", None, {**evidence, "reason": "current_state_outside_safe_set"})
        if self.method == "predictive":
            return self._predictive(x, nominal, solver, time_limit, evidence)
        return self._barrier(x, nominal, previous, dt, solver, time_limit, evidence)

    def _finish(self, nominal: np.ndarray, u: np.ndarray, evidence: dict[str, Any]) -> FilterResult:
        change = float(np.max(np.abs(u - nominal)))
        evidence["modification"] = change
        if change <= 1e-5 * (1.0 + float(np.max(np.abs(nominal)))):
            return FilterResult("unchanged", u, evidence)
        return FilterResult("modified", u, evidence)

    def _predictive(self, x: np.ndarray, nominal: np.ndarray, solver: Any, time_limit: float, evidence: dict[str, Any]) -> FilterResult:
        design, system = self.design, self.system
        N, m = design.horizon, system.m
        origin = (np.zeros(system.n), np.zeros(m))
        admissible = design.terminal_set(*origin)
        if admissible is None:
            return FilterResult("infeasible", None, {**evidence, "reason": "no_terminal_set_at_origin"})
        horizon = design.horizon_data()
        H = np.eye(N * m) * (2.0 * _REGULARISATION)
        H[:m, :m] = np.eye(m) * 2.0
        f = np.zeros(N * m)
        f[:m] = -2.0 * nominal
        result = solver(H, f, time_limit=time_limit, **horizon.constraints(x, (*admissible, origin[0]), None))
        evidence["solver"] = dict(result.diagnostics)
        if result.status != "optimal":
            return FilterResult(result.status, None, evidence)
        U = result.x.reshape(N, m)
        if horizon.verify(system.A, system.B, x, U, None, np.full(m, np.inf), 10 * self.settings.numerics["constraint_tolerance"]):
            return FilterResult("failed", None, {**evidence, "reason": "independent_check_failed"})
        return self._finish(nominal, U[0].copy(), evidence)

    def _barrier(self, x: np.ndarray, nominal: np.ndarray, previous: np.ndarray | None, dt: float, solver: Any,
                 time_limit: float, evidence: dict[str, Any]) -> FilterResult:
        system, envelope = self.system, self.envelope
        wbar = np.zeros(system.n) if system.disturbance_bound is None else system.disturbance_bound
        rows, rhs = [], []
        identity = np.eye(system.n)
        for face, bound, sign in ((identity, envelope.state_lower, 1.0), (identity, envelope.state_upper, -1.0)):
            for i in np.flatnonzero(np.isfinite(bound)):
                c = sign * face[i]
                d = -sign * bound[i]
                h_now = float(c @ x + d)
                minimum = (1.0 - self.gamma) * h_now - d + float(np.abs(c) @ wbar)
                rows.append(-(c @ system.B))
                rhs.append(float(c @ system.A @ x) - minimum)
        lower, upper = envelope.input_window(previous, dt)
        if np.any(lower > upper):
            return FilterResult("infeasible", None, {**evidence, "reason": "input_window_empty"})
        A_ub, b_ub = np.asarray(rows), np.asarray(rhs)
        result = solver(2.0 * np.eye(system.m), -2.0 * nominal, lb=lower, ub=upper, A_ub=A_ub, b_ub=b_ub,
                        A_eq=None, b_eq=None, time_limit=time_limit)
        evidence["solver"] = dict(result.diagnostics)
        if result.status != "optimal":
            return FilterResult(result.status, None, evidence)
        if np.any(A_ub @ result.x > b_ub + 10 * self.settings.numerics["constraint_tolerance"]):
            return FilterResult("failed", None, {**evidence, "reason": "independent_check_failed"})
        return self._finish(nominal, result.x.copy(), evidence)


__all__ = ["FilterResult", "SafetyFilter"]

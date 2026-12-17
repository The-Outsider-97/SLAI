"""Adapters from Control to existing SLAI services and trusted runtime ports.  No direct I/O.

* quadratic programs  -> ``optimization.solvers.QuadraticSolver`` (with LP feasibility and KKT checks here)
* plant rollouts      -> ``simulation.BaseEngine`` / ``CallableSimulationModel``
* offline gain tuning -> the ``src.tuning`` candidate-evaluator contract
* effects             -> an injected, trusted ``EffectPort`` (the existing Execution ``CommandGateway``)
* approvals           -> an injected ``ApprovalPort`` (the existing Governance ``OversightManager``)

Heavy dependencies are imported on first use.
"""
from __future__ import annotations

__version__ = "2.4.0"

import time

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Protocol

import numpy as np

from scipy.optimize import linprog, nnls

from .control_types import ControlSettings, QPResult
from .utils.control_errors import ControlDependencyError, ControlNumericalError, ControlValidationError
from .utils.control_helpers import digest, identifier, integer


# --------------------------------------------------------------------------- trusted ports
class ApprovalPort(Protocol):
    """Human/Governance approval bound to one exact dispatch binding."""

    def request(self, binding: Mapping[str, Any], *, ttl: int, summary: Mapping[str, Any]) -> tuple[str, float]: ...
    def verify(self, approval_id: str, binding: Mapping[str, Any]) -> tuple[bool, str]: ...
    def consume(self, approval_id: str, binding: Mapping[str, Any]) -> None: ...


@dataclass(frozen=True)
class EffectReceipt:
    status: str                                   # "applied" | "rejected" | "unknown"
    reference: str | None = None
    applied_input: tuple[float, ...] | None = None


class EffectPort(Protocol):
    """The existing authorised effect boundary; the only path from a proposal to an actuator."""

    def apply(self, command: Mapping[str, Any], *, idempotency_key: str) -> EffectReceipt: ...
    def inspect(self, command: Mapping[str, Any], *, idempotency_key: str) -> EffectReceipt | None: ...


class ProtectionPort(Protocol):
    """Independent interlock/watchdog owned outside Control."""

    def healthy(self, system_id: str) -> bool: ...


class SafetyReviewPort(Protocol):
    """Existing Safety/Governance authority; it may veto a proposal, never widen one."""

    def review(self, summary: Mapping[str, Any]) -> tuple[bool, str]: ...
    def escalate(self, summary: Mapping[str, Any]) -> None: ...


class OversightApprovalPort:
    """Binds approval to the exact dispatch through the existing ``OversightManager`` (material-change detecting).

    Approvals are single-use: one approval authorises one actuation.  A composition root that wants a
    human to authorise a bounded run must say so with ``max_uses``; the binding is re-checked every time.
    """

    def __init__(self, manager: Any, requester: Any, *, agent_id: str | None = None, max_uses: int | None = None) -> None:
        for name in ("request_approval", "verify", "consume"):
            if not callable(getattr(manager, name, None)):
                raise ControlDependencyError("Approval manager lacks the required interface", context={"missing": name})
        self._manager, self._requester, self._agent = manager, requester, agent_id
        self._max_uses = None if max_uses is None else integer(max_uses, "max_uses", 1, 100_000)

    def _context(self, binding: Mapping[str, Any]) -> Any:
        from src.agents.governance.processing_context import Confidentiality, DataClass, Operation, ProcessingContext

        return ProcessingContext(
            operation=Operation.EXECUTE, purpose="control_actuation", data_class=DataClass.UNCLASSIFIED,
            confidentiality=Confidentiality.CONFIDENTIAL, tenant_id=binding["tenant_id"],
            resource=f"control:system:{binding['system_id']}", capability="control.actuate", identity=self._requester,
            agent_id=self._agent, significant_effect=True, attributes={"binding_digest": digest(dict(binding))},
        )

    def request(self, binding: Mapping[str, Any], *, ttl: int, summary: Mapping[str, Any]) -> tuple[str, float]:
        from src.agents.governance.human_oversight import DecisionDossier

        dossier = DecisionDossier(
            summary=f"Actuation authority for control session {binding['session_id']} on system {binding['system_id']}",
            evidence_refs=(f"system:{binding['system_version']}", f"config:{binding['config_revision'][:16]}",
                           f"constraints:{binding['constraint_revision']}"),
            uncertainty="Model-based proposals; stability and safety claims hold only for the declared model.",
            alternatives=("keep the session advisory", "reject"),
            risks=("physical effect on the controlled system",),
            limitations=("not a safety certification", "no hard real-time guarantee"),
            explanation=str(summary.get("explanation", ""))[:400],
        )
        reuse = {} if self._max_uses is None else {"single_use": False, "max_uses": self._max_uses}
        approval_id = self._manager.request_approval(self._context(binding), dossier, self._requester, ttl=float(ttl), **reuse)
        return approval_id, time.time() + min(float(ttl), float(getattr(self._manager, "max_approval_ttl", ttl)))

    def verify(self, approval_id: str, binding: Mapping[str, Any]) -> tuple[bool, str]:
        return self._manager.verify(approval_id, self._context(binding))

    def consume(self, approval_id: str, binding: Mapping[str, Any]) -> None:
        self._manager.consume(approval_id, self._context(binding))


class GatewayEffectPort:
    """Dispatch through the existing Execution ``CommandGateway`` (durable idempotent journal, indeterminate outcomes).

    The trusted runtime registers the ``operation`` handler that talks to the system-specific actuator.
    ``applied_input`` is left unknown: a command acknowledgement is not a measurement of what was applied.
    """

    def __init__(self, gateway: Any, request_context: Any, *, operation: str, principal: str) -> None:
        if not callable(getattr(gateway, "execute", None)) or not callable(getattr(gateway, "inspect", None)):
            raise ControlDependencyError("Command gateway lacks the required interface")
        self._gateway, self._context = gateway, request_context
        self._operation, self._principal = operation, identifier(principal, "principal")

    def apply(self, command: Mapping[str, Any], *, idempotency_key: str) -> EffectReceipt:
        from src.agents.execution.command_gateway import Command, Outcome

        result = self._gateway.execute(Command(
            command_id=f"cmd-{idempotency_key[:32]}", idempotency_key=idempotency_key, operation=self._operation,
            resource=f"control:system:{command['system_id']}", parameters=dict(command), trace_id=command["session_id"],
            deadline=float(command["valid_until"]),
        ), request_context=self._context)
        if result.status in (Outcome.SUCCEEDED, Outcome.COMMITTED):
            return EffectReceipt("applied", result.command_id)
        if result.status in (Outcome.DENIED, Outcome.REJECTED, Outcome.FAILED):
            return EffectReceipt("rejected", result.command_id)
        return EffectReceipt("unknown", result.command_id)

    def inspect(self, command: Mapping[str, Any], *, idempotency_key: str) -> EffectReceipt | None:
        from src.agents.execution.command_gateway import Outcome

        status = self._gateway.inspect(self._principal, f"control:system:{command['system_id']}", idempotency_key)
        if status in (Outcome.SUCCEEDED, Outcome.COMMITTED):
            return EffectReceipt("applied")
        if status in (Outcome.FAILED, Outcome.DENIED, Outcome.REJECTED):
            return EffectReceipt("rejected")
        return None


# --------------------------------------------------------------------------- quadratic programs
_SOLVERS: dict[tuple[str, float, float], Any] = {}
_SOLVER_LOCK = RLock()


def _solver(method: str, feasibility: float, optimality: float) -> Any:
    key = (method, feasibility, optimality)
    with _SOLVER_LOCK:
        if key not in _SOLVERS:
            from ..optimization.solvers.quadratic_solver import QuadraticSolver

            _SOLVERS[key] = QuadraticSolver({"method": method, "feasibility_tolerance": feasibility,
                                             "optimality_tolerance": optimality, "max_iterations": 500})
        return _SOLVERS[key]


def kkt_residual(H: np.ndarray, f: np.ndarray, x: np.ndarray, lb: np.ndarray, ub: np.ndarray, A_ub: np.ndarray,
                 b_ub: np.ndarray, A_eq: np.ndarray, active_tolerance: float) -> float:
    """Relative stationarity residual with non-negative inequality multipliers (independent of the solver)."""
    identity = np.eye(x.size)
    slack = b_ub - A_ub @ x
    scale = 1.0 + np.abs(b_ub)
    columns = [A_ub[slack <= active_tolerance * scale].T,
               identity[np.isfinite(ub) & (ub - x <= active_tolerance * (1.0 + np.abs(ub)))].T,
               -identity[np.isfinite(lb) & (x - lb <= active_tolerance * (1.0 + np.abs(lb)))].T,
               A_eq.T, -A_eq.T]
    active = np.hstack(columns) if columns else np.zeros((x.size, 0))
    gradient = H @ x + f
    if active.shape[1] == 0:
        residual = float(np.linalg.norm(gradient))
    else:
        residual = float(nnls(active, -gradient, maxiter=20 * (active.shape[1] + 10))[1])
    return residual / (1.0 + float(np.linalg.norm(f)) + float(np.linalg.norm(H @ x)))


def solve_qp(H: np.ndarray, f: np.ndarray, *, lb: np.ndarray, ub: np.ndarray, A_ub: np.ndarray | None,
             b_ub: np.ndarray | None, A_eq: np.ndarray | None, b_eq: np.ndarray | None, time_limit: float,
             settings: ControlSettings) -> QPResult:
    """Minimise ``0.5 x'Hx + f'x`` for convex ``H``.

    ``optimal`` is returned only when the solver converged *and* bounds, constraints and KKT stationarity
    check out here.  A phase-1 linear program separates infeasibility from numerical failure.
    """
    started = time.monotonic()
    n = f.size
    H = np.asarray(H, dtype=float)
    scale = max(float(np.max(np.abs(np.diag(H)))), 1e-12)
    H, f = H / scale, np.asarray(f, dtype=float) / scale
    lb, ub = np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)
    A_ub = np.zeros((0, n)) if A_ub is None else np.asarray(A_ub, dtype=float)
    b_ub = np.zeros(0) if b_ub is None else np.asarray(b_ub, dtype=float)
    A_eq = np.zeros((0, n)) if A_eq is None else np.asarray(A_eq, dtype=float)
    b_eq = np.zeros(0) if b_eq is None else np.asarray(b_eq, dtype=float)
    tolerance = settings.numerics["constraint_tolerance"]
    optimality = settings.numerics["optimality_tolerance"]
    info: dict[str, Any] = {"variables": n, "inequalities": int(b_ub.size), "equalities": int(b_eq.size)}

    def done(status: str, x: np.ndarray | None = None) -> QPResult:
        info["runtime_seconds"] = time.monotonic() - started
        return QPResult(status, x, info)

    if not all(np.all(np.isfinite(v)) for v in (H, f, A_ub, b_ub, A_eq, b_eq)) or np.any(np.isnan(lb)) or np.any(np.isnan(ub)):
        return done("failed")
    if b_ub.size + b_eq.size > settings.limits["max_constraint_rows"]:
        info["reason"] = "constraint_budget_exceeded"
        return done("failed")
    if np.any(lb > ub):
        return done("infeasible")

    bounds = [(None if not np.isfinite(lo) else lo, None if not np.isfinite(hi) else hi) for lo, hi in zip(lb, ub, strict=True)]
    phase1 = linprog(np.zeros(n), A_ub=A_ub if b_ub.size else None, b_ub=b_ub if b_ub.size else None,
                     A_eq=A_eq if b_eq.size else None, b_eq=b_eq if b_eq.size else None, bounds=bounds,
                     method="highs", options={"time_limit": max(time_limit, 1e-3)})
    if phase1.status == 2:
        info["certificate"] = "phase-1 linear program is infeasible"
        return done("infeasible")
    if time.monotonic() - started > time_limit:
        return done("timeout")
    x0 = phase1.x if phase1.status == 0 else np.clip(np.zeros(n), lb, ub)

    from ..optimization.optimization_types import (Constraint, ConstraintSense, Objective, OptimizationProblem, ProblemClass,
                                                   SolverStatus, Variable, VariableDomain)

    names = [f"v{i}" for i in range(n)]
    margin = 0.5 * tolerance                              # tightened so the returned point satisfies the true rows
    constraints = []
    for prefix, rows, values, sense in (("u", A_ub, b_ub - margin, ConstraintSense.LE), ("e", A_eq, b_eq, ConstraintSense.EQ)):
        for index, (row, value) in enumerate(zip(rows, values, strict=True)):
            linear = {names[j]: float(row[j]) for j in np.flatnonzero(row)}
            if not linear:
                if (sense is ConstraintSense.LE and value < -tolerance) or (sense is ConstraintSense.EQ and abs(value) > tolerance):
                    return done("infeasible")
                continue
            constraints.append(Constraint(f"{prefix}{index}", sense, float(value), linear=linear, tolerance=tolerance))
    quadratic: dict[tuple[str, str], float] = {}
    for i in range(n):
        for j in range(i, n):
            coefficient = 0.5 * H[i, i] if i == j else 0.5 * (H[i, j] + H[j, i])
            if coefficient != 0.0:
                quadratic[(names[i], names[j])] = float(coefficient)
    problem = OptimizationProblem(
        "control_qp",
        tuple(Variable(names[i], VariableDomain.real(bounds[i][0], bounds[i][1])) for i in range(n)),
        (Objective("tracking", linear={names[i]: float(f[i]) for i in range(n)}, quadratic=quadratic),),
        tuple(constraints), problem_class=ProblemClass.QP, known_convex=True,
    )
    for method in ("SLSQP", "trust-constr"):
        remaining = time_limit - (time.monotonic() - started)
        if remaining <= 0:
            return done("timeout")
        try:
            solution = _solver(method, tolerance, 1e-10).solve(problem, x0=x0, time_limit_seconds=remaining)
        except Exception as exc:                       # backend failures are reported, never treated as a solution
            info[f"{method}_error"] = type(exc).__name__
            continue
        info.update(method=method, solver_status=solution.status.value, iterations=solution.iteration_count)
        if solution.status is SolverStatus.TIMEOUT or time.monotonic() - started > time_limit:
            return done("timeout")
        if solution.primal_solution is None:
            continue
        x = np.array([solution.primal_solution[name] for name in names], dtype=float)
        violation = max(float(np.max(A_ub @ x - b_ub, initial=0.0)), float(np.max(np.abs(A_eq @ x - b_eq), initial=0.0)),
                        float(np.max(lb - x, initial=0.0)), float(np.max(x - ub, initial=0.0)))
        residual = kkt_residual(H, f, x, lb, ub, A_ub, b_ub, A_eq, max(10 * tolerance, 1e-6))
        info.update(violation=violation, kkt_residual=residual)
        if violation <= tolerance and residual <= optimality:
            return done("optimal", np.clip(x, lb, ub))     # removes round-off only; violation already checked
        x0 = x
    return done("failed")


def bound_solver(settings: ControlSettings) -> Callable[..., QPResult]:
    def solver(H: np.ndarray, f: np.ndarray, **kwargs: Any) -> QPResult:
        return solve_qp(H, f, settings=settings, **kwargs)
    return solver


# --------------------------------------------------------------------------- simulation
def simulate(step: Callable[[dict[str, Any], int], tuple[dict[str, Any], dict[str, Any]]], initial: Mapping[str, Any],
             disturbances: Sequence[Mapping[str, Any]], *, sample_period: float, seed: int, timeout: float,
             model_id: str, version: str, cancelled: Callable[[], bool] | None = None) -> Any:
    """Roll a closed loop through the existing Simulation engine.

    ``step(state, k)`` returns the next JSON-safe state and a record; disturbances are the external actions.
    """
    from ..simulation.engine.base_engine import BaseEngine
    from ..simulation.simulation_models import CallableSimulationModel
    from ..simulation.simulation_types import SimulationRequest, TransitionOutcome

    def transition(*, state: Any, action: Any, step_index: Any = None, **kwargs: Any) -> Any:
        k = int(state["k"])
        following, record = step({**state, "disturbance": action}, k)
        following["k"] = k + 1
        following.pop("disturbance", None)
        return TransitionOutcome(following, terminal=bool(record.get("terminal")), metadata=record)

    model = CallableSimulationModel(transition, model_id=model_id, version=version)
    request = SimulationRequest(
        initial_state={**initial, "k": 0}, actions=list(disturbances), time_step=sample_period, seed=seed,
        timeout_seconds=timeout, cancellation_check=cancelled,
    )
    return BaseEngine().run(request, model)


# --------------------------------------------------------------------------- offline tuning
def tuning_evaluator(evaluate: Callable[[Mapping[str, Any], int], Mapping[str, float]], *, objective: str = "cost",
                     constraints: Mapping[str, float] | None = None, default_seeds: Sequence[int] = (0,)) -> Callable[..., Any]:
    """Wrap ``evaluate(parameters, seed) -> metrics`` as a ``src.tuning`` candidate evaluator.

    Scores the mean objective over the training seeds; ``constraints`` are worst-case upper limits.  It
    promotes nothing: held-out evaluation and approval stay with Evaluation and Governance.
    """
    if not callable(evaluate):
        raise ControlValidationError("evaluate must be callable", context={"field": "evaluate"})

    def candidate(request: Any, trial_id: str, parameters: Mapping[str, Any]) -> Any:
        from src.tuning.tuning_types import (ConstraintEvaluation, ConstraintOperator, ErrorRecord, TrialRecord, TrialStatus)

        started = datetime.now(timezone.utc)
        seeds = tuple(request.seeds) or tuple(default_seeds)
        try:
            results = [dict(evaluate(dict(parameters), seed)) for seed in seeds]
            names = set.intersection(*(set(r) for r in results))
            metrics = {name: float(np.mean([r[name] for r in results])) for name in names}
            if objective not in metrics or not np.isfinite(metrics[objective]):
                raise ControlNumericalError("Evaluation did not produce a finite objective")
            checks = tuple(
                ConstraintEvaluation(f"max_{name}", name, ConstraintOperator.LESS_THAN_OR_EQUAL, float(limit),
                                     float(max(r[name] for r in results)), bool(max(r[name] for r in results) <= limit))
                for name, limit in (constraints or {}).items()
            )
        except Exception as exc:
            return TrialRecord(trial_id, request.run_id, TrialStatus.FAILED, dict(parameters), started,
                               datetime.now(timezone.utc), error=ErrorRecord(type(exc).__name__, "control evaluation failed"))
        return TrialRecord(trial_id, request.run_id, TrialStatus.SUCCEEDED, dict(parameters), started,
                           datetime.now(timezone.utc), metrics=metrics, objective_value=metrics[objective], constraints=checks)

    return candidate


__all__ = [
    "ApprovalPort", "EffectPort", "EffectReceipt", "GatewayEffectPort", "OversightApprovalPort", "ProtectionPort",
    "SafetyReviewPort", "bound_solver", "kkt_residual", "simulate", "solve_qp", "tuning_evaluator",
]

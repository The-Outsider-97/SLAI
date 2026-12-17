"""Deterministic coordination of control steps and sessions.

One pipeline (:func:`control_step`) serves advisory calls and Simulation rollouts::

    observation -> estimate -> reference -> control law -> safety filter -> independent checks -> proposal

A proposal is data.  It reaches equipment only through :meth:`ControlEngine.dispatch_proposal`, which is
disabled unless the subsystem configuration enables live operation *and* a trusted runtime has bound an
effect boundary, an independent protection, approvals and persistent storage.  The engine schedules
nothing and starts no threads: the caller (the autonomous control loop or an application) owns cadence.
"""
from __future__ import annotations

__version__ = "2.4.0"

import time
import uuid

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from threading import RLock
from typing import Any

import numpy as np

from .control_constraints import ConstraintEnvelope
from .control_diagnostics import pid_closed_loop_radius, response_metrics, run_summary
from .control_interface import (ApprovalPort, EffectPort, ProtectionPort, SafetyReviewPort, bound_solver, simulate)
from .control_memory import ControlMemory
from .control_registry import ControlRegistry
from .control_session import ControlSession
from .control_types import (ControlContext, ControlProposal, ControlSettings, Mode, ProposalStatus, RuntimeLimits,
                            SessionStatus, StateEstimate, SystemDefinition)
from .modules.safety_filter import SafetyFilter
from .modules.state_estimation import Estimator
from .modules.state_space_controller import analyze
from .modules.system_identification import identify
from .modules.trajectory_tracking import ReferenceUnavailable, build_reference
from .utils.config_loader import load_global_config
from .utils.control_errors import (ControlAuthorizationError, ControlBudgetError, ControlDependencyError, ControlError,
                                   ControlModelError, ControlPersistenceError, ControlRevisionError, ControlSessionError,
                                   ControlValidationError)
from .utils.control_helpers import boolean, digest, fields, identifier, integer, matrix, number, one_of, to_list, vector
from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

logger = get_logger("Control Engine")
printer = PrettyPrinter()

_PROFILE_KEYS = ("estimator", "safety_filter", "constraints", "deadline_seconds")
_FILTER_STATUS = {"infeasible": ProposalStatus.INFEASIBLE, "timeout": ProposalStatus.TIMEOUT, "failed": ProposalStatus.REJECTED}
_ESCALATE = {ProposalStatus.INFEASIBLE, ProposalStatus.UNCERTAIN, ProposalStatus.TIMEOUT, ProposalStatus.REJECTED,
             ProposalStatus.UNSUPPORTED}
_SCOPE = "control.actuate"


# --------------------------------------------------------------------------- the pure step
@dataclass(frozen=True)
class Runtime:
    """Everything built from a plant and a profile.  Holds no per-tick state."""

    envelope: ConstraintEnvelope
    controller: Any
    estimator: Estimator | None
    safety_filter: SafetyFilter | None
    deadline: float
    needs_applied: bool

    @property
    def horizon(self) -> int:
        return int(getattr(self.controller, "horizon", 1))


@dataclass(frozen=True)
class StepResult:
    status: ProposalStatus
    input: np.ndarray | None
    estimate: StateEstimate | None
    loop: Mapping[str, Any]
    evidence: Mapping[str, Any] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()
    saturated: bool = False
    reference_output: np.ndarray | None = None


def initial_loop(runtime: Runtime, initial_input: list[float] | None) -> dict[str, Any]:
    bumpless = None if initial_input is None else np.asarray(initial_input, dtype=float)
    return {
        "controller": runtime.controller.initial_state(bumpless),
        "estimator": None if runtime.estimator is None else runtime.estimator.initial_state(),
        "applied": None if initial_input is None else list(initial_input),
        "stepped": False, "sequence": None, "timestamp": None,
    }


def control_step(plant: SystemDefinition, runtime: Runtime, loop: Mapping[str, Any], settings: ControlSettings, *,
                 measurement: np.ndarray, applied: np.ndarray | None, time_now: float, periods: int, dt: float,
                 reference: Any) -> StepResult:
    """One control computation.  Pure with respect to ``loop``; the returned loop is the state to commit."""
    started = time.monotonic()
    tolerance = settings.numerics["constraint_tolerance"]
    if applied is None and loop.get("applied") is not None:
        applied = np.asarray(loop["applied"], dtype=float)
    if loop["stepped"] and runtime.needs_applied and applied is None:
        return StepResult(ProposalStatus.BLOCKED, None, None, loop, reasons=("applied_input_unknown",))

    observed = dict(loop, stepped=True, applied=None)        # what is true regardless of the outcome
    estimate: StateEstimate | None = None
    if runtime.estimator is not None:
        estimate, observed["estimator"] = runtime.estimator.step(loop["estimator"], measurement, applied, periods)
        if estimate.status == "uncertain":
            return StepResult(ProposalStatus.UNCERTAIN, None, estimate, observed, reasons=(estimate.reason or "estimate_uncertain",))

    model_based = runtime.controller.needs_state_estimate
    try:
        target = build_reference(reference, plant, time_now, runtime.horizon, settings, model_based=model_based)
    except ReferenceUnavailable as exc:
        return StepResult(ProposalStatus.INFEASIBLE, None, estimate, observed, reasons=(exc.reason,))

    solver = bound_solver(settings)
    context = ControlContext(
        state=None if estimate is None else estimate.x, measurement=measurement, previous_input=applied, dt=dt,
        reference=target, envelope=runtime.envelope, time_limit=runtime.deadline, solver=solver,
    )
    output = runtime.controller.compute(loop["controller"], context)
    evidence = dict(output.evidence)

    def fail(status: ProposalStatus, *reasons: str) -> StepResult:
        return StepResult(status, None, estimate, observed, evidence, reasons, False, target.output)

    if output.status is not ProposalStatus.PROPOSED:
        return fail(output.status, *output.reasons)
    u = np.array(output.input, dtype=float)
    controller_state = dict(output.state)
    reasons = list(output.reasons)

    if runtime.safety_filter is not None:
        remaining = max(runtime.deadline - (time.monotonic() - started), 1e-3)
        filtered = runtime.safety_filter.apply(estimate.x, u, applied, dt, solver, remaining)
        evidence["safety_filter"] = {"status": filtered.status, **filtered.evidence}
        if filtered.input is None:
            return fail(_FILTER_STATUS[filtered.status], f"safety_filter_{filtered.status}")
        if filtered.status == "modified":
            reasons.append("modified_by_safety_filter")
            u = filtered.input
            if "last_output" in controller_state:
                controller_state["last_output"] = u.tolist()

    if not np.all(np.isfinite(u)):
        return fail(ProposalStatus.REJECTED, "non_finite_input")
    violations = runtime.envelope.input_violations(u, applied, dt, 10 * tolerance)
    if estimate is not None and estimate.x is not None and runtime.envelope.has_state_bounds:
        predicted = plant.A @ estimate.x + plant.B @ u
        margin = 0.0 if plant.disturbance_bound is None else plant.disturbance_bound
        violations += [f"predicted_state[{i}].lower" for i in np.flatnonzero(predicted - margin < runtime.envelope.state_lower - 10 * tolerance)]
        violations += [f"predicted_state[{i}].upper" for i in np.flatnonzero(predicted + margin > runtime.envelope.state_upper + 10 * tolerance)]
    if violations:
        return fail(ProposalStatus.REJECTED, *(f"constraint_violation:{v}" for v in violations[:8]))
    if time.monotonic() - started > runtime.deadline:
        return fail(ProposalStatus.TIMEOUT, "deadline_exceeded")
    observed["controller"] = controller_state
    if runtime.envelope.has_rate_limits and applied is not None:
        evidence["previous_input"] = applied.tolist()           # the slew bound is re-checked at effect time
    return StepResult(ProposalStatus.PROPOSED, u, estimate, observed, evidence, tuple(reasons), output.saturated, target.output)


# --------------------------------------------------------------------------- engine
def _count_items(value: Any, budget: int, depth: int = 0) -> int:
    if depth > 12:
        raise ControlBudgetError("Payload is nested too deeply")
    if isinstance(value, Mapping):
        items = value.values()
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        return budget - 1
    budget -= len(value)
    if budget < 0:
        raise ControlBudgetError("Payload exceeds the item budget")
    for item in items:
        if isinstance(item, (Mapping, list, tuple)):
            budget = _count_items(item, budget, depth + 1)
    return budget


class ControlEngine:
    """Thread-safe, tenant-scoped control operations over plain dictionaries."""

    def __init__(self, settings: ControlSettings | None = None, *, memory_store: Any = None,
                 approvals: ApprovalPort | None = None, effects: EffectPort | None = None,
                 protection: ProtectionPort | None = None, safety: SafetyReviewPort | None = None,
                 provenance: Any = None, fallbacks: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.settings = settings or ControlSettings.from_mapping(load_global_config())
        self.registry = ControlRegistry(self.settings)
        self._clock = clock
        self._sessions: dict[tuple[str, str], ControlSession] = {}
        self._lock = RLock()
        self.memory = ControlMemory(self.settings)
        self._approvals = self._effects = self._protection = self._safety = self._provenance = None
        self._fallbacks: dict[tuple[str, str], dict[str, Any]] = {}
        self.bind_trusted_runtime(memory_store=memory_store, approvals=approvals, effects=effects, protection=protection,
                                  safety=safety, provenance=provenance, fallbacks=fallbacks)

    @classmethod
    def from_runtime_limits(cls, limits: RuntimeLimits | None = None, **bindings: Any) -> "ControlEngine":
        """Load and pin the subsystem configuration, narrowed (never widened) by the caller's limits."""
        return cls(ControlSettings.from_mapping(load_global_config(), limits), **bindings)

    def bind_trusted_runtime(self, *, memory_store: Any = None, approvals: ApprovalPort | None = None,
                             effects: EffectPort | None = None, protection: ProtectionPort | None = None,
                             safety: SafetyReviewPort | None = None, provenance: Any = None,
                             fallbacks: Mapping[tuple[str, str], Mapping[str, Any]] | None = None) -> None:
        """Install trusted ports (composition root only).  ``None`` leaves an existing binding unchanged."""
        for name, port, methods in (("approvals", approvals, ("request", "verify", "consume")),
                                    ("effects", effects, ("apply", "inspect")), ("protection", protection, ("healthy",)),
                                    ("safety", safety, ("review", "escalate")), ("provenance", provenance, ("record_event",))):
            if port is not None and not all(callable(getattr(port, method, None)) for method in methods):
                raise ControlDependencyError("A bound port lacks the required interface", context={"port": name})
        with self._lock:
            if memory_store is not None:
                self.memory = ControlMemory(self.settings, memory_store)
            self._approvals = approvals or self._approvals
            self._effects = effects or self._effects
            self._protection = protection or self._protection
            self._safety = safety or self._safety
            self._provenance = provenance or self._provenance
            if fallbacks is not None:
                self._fallbacks = {key: dict(value) for key, value in fallbacks.items()}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"sessions": self.session_count(), "config_revision": self.settings.revision,
                    "strategies": list(self.registry.strategies), "persistence": self.memory.enabled,
                    "safety_review_bound": self._safety is not None, "live_ready": self.live_ready}

    @property
    def live_ready(self) -> bool:
        return bool(self.settings.live_enabled and self._effects and self._protection and self._approvals and self.memory.enabled)

    def session_count(self) -> int:
        with self._lock:
            return sum(s.status is not SessionStatus.CLOSED for s in self._sessions.values())

    # ------------------------------------------------------------------ helpers
    def _request(self, tenant_id: str, payload: Any, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> tuple[str, dict[str, Any]]:
        tenant = identifier(tenant_id, "tenant_id")
        fields(payload, required, optional, "payload")
        _count_items(payload, self.settings.limits["max_payload_items"])
        return tenant, dict(payload)

    def _event(self, event_type: str, **payload: Any) -> None:
        if self._provenance is None:
            return
        # Provenance accepts only its own typed events; each control fact is registered as one artifact.
        record = {"artifact_id": f"control:{event_type}:{uuid.uuid4().hex}", "artifact_type": "control-event",
                  "label": event_type, "metadata": payload}
        try:
            self._provenance.record_event({"event_type": "artifact", "payload": record})
        except Exception as exc:                      # provenance is evidence, not a control dependency
            logger.warning("Provenance event failed | event=%s error=%s", event_type, type(exc).__name__)

    def _system(self, tenant: str, payload: Mapping[str, Any]) -> SystemDefinition:
        return self.registry.get_system(tenant, payload["system_id"], payload.get("system_version"))

    def _build(self, plant: SystemDefinition, profile: Any, mode: Mode | None = None) -> Runtime:
        fields(profile, ("controller",), _PROFILE_KEYS, "profile")
        envelope = plant.constraints.narrowed(profile["constraints"]) if profile.get("constraints") else plant.constraints
        controller = self.registry.build_controller(plant, profile["controller"], envelope)
        safety_filter = None
        if profile.get("safety_filter") is not None:
            safety_filter = SafetyFilter(plant, profile["safety_filter"], self.settings, envelope=envelope)
        needs_estimate = controller.needs_state_estimate or envelope.has_state_bounds or safety_filter is not None
        estimator = None
        if needs_estimate or profile.get("estimator") is not None:
            estimator = Estimator(plant, profile.get("estimator"), self.settings)
        deadline = self.settings.timing["solver_time_limit_seconds"]
        if profile.get("deadline_seconds") is not None:
            deadline = min(deadline, number(profile["deadline_seconds"], "deadline_seconds", 1e-4))
            if mode is Mode.LIVE and deadline > plant.sample_period:
                raise ControlValidationError("Live deadline must not exceed the sample period", context={"field": "deadline_seconds"})
        elif mode is Mode.LIVE:
            deadline = min(deadline, plant.sample_period)
        needs_applied = (envelope.has_rate_limits or (estimator is not None and not estimator.direct)
                         or any(loop.ki != 0.0 for loop in getattr(controller, "loops", ())))
        return Runtime(envelope, controller, estimator, safety_filter, deadline, needs_applied)

    def _session(self, tenant: str, session_id: Any) -> ControlSession:
        key = (tenant, identifier(session_id, "session_id"))
        with self._lock:
            session = self._sessions.get(key)
            if session is not None:
                return session
            data = self.memory.load(*key)
            if data is None:
                raise ControlSessionError("Unknown session", context={"session_id": key[1]})
            session = self._restore(data)
            self._sessions[key] = session
            return session

    def _restore(self, data: Mapping[str, Any]) -> ControlSession:
        try:
            plant = SystemDefinition.from_mapping(data["system"], self.settings)
            session = ControlSession(
                session_id=data["session_id"], tenant_id=data["tenant_id"], system=plant, profile=data["profile"],
                mode=Mode(data["mode"]), config_revision=data["config_revision"],
                constraint_revision=data["constraint_revision"], created_at=float(data["created_at"]),
                assume_applied=bool(data["assume_applied"]), initial_input=data.get("initial_input"),
                max_history=self.settings.limits["max_history"], max_request_cache=self.settings.limits["max_request_cache"],
            )
            stored = SessionStatus(data["status"])
            session.status = stored if stored is SessionStatus.CLOSED else SessionStatus.PAUSED
            session.revision = int(data["revision"]) + 1
            session.consumed.extend(data.get("consumed", ()))
            pending = data.get("pending_dispatch")
            session.pending_dispatch = None if pending is None else {**pending, "state": "unknown"}
        except (KeyError, TypeError, ValueError, ControlError) as exc:
            raise ControlPersistenceError("Stored session is invalid", cause=exc) from exc
        return session

    def _save(self, session: ControlSession) -> bool:
        return self.memory.save(session.snapshot())

    # ------------------------------------------------------------------ plant and analysis
    def register_system(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("system",))
        definition = self.registry.register_system(tenant, SystemDefinition.from_mapping(request["system"], self.settings))
        self._event("system_registered", tenant_id=tenant, system_id=definition.system_id, version=definition.version,
                    digest=definition.content_digest)
        return {"status": "registered", "system_id": definition.system_id, "system_version": definition.version,
                "digest": definition.content_digest, "analysis": analyze(definition.A, definition.B, definition.C)}

    def analyze_stability(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("system_id",), ("system_version", "profile"))
        plant = self._system(tenant, request)
        result: dict[str, Any] = {"status": "analyzed", "system_id": plant.system_id, "system_version": plant.version,
                                  "open_loop": analyze(plant.A, plant.B, plant.C)}
        if request.get("profile") is not None:
            runtime = self._build(plant, request["profile"])
            evidence = runtime.controller.evidence()
            if runtime.controller.kind == "pid":
                radius = pid_closed_loop_radius(plant, runtime.controller.loops)
                evidence.update(closed_loop_spectral_radius=radius,
                                stability_claim="unsaturated nominal loop only" if radius is not None else "not analyzed (D != 0)")
            radius = evidence.get("closed_loop_spectral_radius")
            result["closed_loop"] = {**evidence, "linear_loop_stable": None if radius is None else radius < 1.0}
        return result

    def identify_system(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("data",))
        result = identify(request["data"], self.settings)
        self._event("identification", tenant_id=tenant, status=result["status"], data_digest=digest(request["data"]))
        return {**result, "data_digest": digest(request["data"]), "config_revision": self.settings.revision}

    def evaluate_constraints(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("system_id",),
                                        ("system_version", "state", "input", "previous_input", "constraints", "safety_filter"))
        plant = self._system(tenant, request)
        envelope = plant.constraints.narrowed(request["constraints"]) if request.get("constraints") else plant.constraints
        tolerance = self.settings.numerics["constraint_tolerance"]
        state = None if request.get("state") is None else vector(request["state"], plant.n, "state")
        u = None if request.get("input") is None else vector(request["input"], plant.m, "input")
        previous = None if request.get("previous_input") is None else vector(request["previous_input"], plant.m, "previous_input")
        state_violations = [] if state is None else envelope.state_violations(state, tolerance)
        input_violations = [] if u is None else envelope.input_violations(u, previous, plant.sample_period, tolerance)
        result: dict[str, Any] = {
            "status": "evaluated", "constraint_revision": envelope.revision, "state_violations": state_violations,
            "input_violations": input_violations, "admissible": not state_violations and not input_violations,
        }
        if request.get("safety_filter") is not None:
            if state is None or u is None:
                raise ControlValidationError("Filtering needs both state and input", context={"field": "safety_filter"})
            safety_filter = SafetyFilter(plant, request["safety_filter"], self.settings, envelope=envelope)
            filtered = safety_filter.apply(state, u, previous, plant.sample_period, bound_solver(self.settings),
                                           self.settings.timing["solver_time_limit_seconds"])
            result["safety_filter"] = {"status": filtered.status, "input": to_list(filtered.input), **filtered.evidence}
        return result

    # ------------------------------------------------------------------ sessions
    def initialize_controller(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("system_id", "profile"),
                                        ("system_version", "mode", "session_id", "initial_input", "assume_applied"))
        plant = self._system(tenant, request)
        mode = Mode(one_of(request.get("mode", Mode.ADVISORY.value), [m.value for m in Mode], "mode"))
        assume = boolean(request.get("assume_applied", False), "assume_applied")
        if np.any(plant.D):
            raise ControlModelError("Closed-loop sessions require D = 0")
        if assume and mode is not Mode.SIMULATION:
            raise ControlValidationError("assume_applied is only valid for simulation sessions", context={"field": "assume_applied"})
        if mode is Mode.LIVE:
            if not self.live_ready:
                raise ControlAuthorizationError("Live operation is disabled or its trusted dependencies are not bound")
            if plant.time_base != "unix":
                raise ControlValidationError("Live operation requires the unix time base", context={"field": "time_base"})
        runtime = self._build(plant, request["profile"], mode)
        initial = None
        if request.get("initial_input") is not None:
            initial_vector = vector(request["initial_input"], plant.m, "initial_input")
            if runtime.envelope.input_violations(initial_vector, initial_vector, plant.sample_period, 1e-9):
                raise ControlValidationError("initial_input violates the input bounds", context={"field": "initial_input"})
            initial = initial_vector.tolist()
        elif runtime.envelope.has_rate_limits:
            raise ControlValidationError("Slew limits require the currently applied input", context={"field": "initial_input"})
        session_id = identifier(request.get("session_id") or f"ctl-{uuid.uuid4().hex[:20]}", "session_id")
        with self._lock:
            if (tenant, session_id) in self._sessions or self.memory.load(tenant, session_id) is not None:
                raise ControlSessionError("Session already exists", context={"session_id": session_id})
            if self.session_count() >= self.settings.limits["max_sessions"]:
                raise ControlBudgetError("Session limit reached")
            for key in [k for k, s in self._sessions.items() if s.status is SessionStatus.CLOSED]:
                if len(self._sessions) >= self.settings.limits["max_sessions"]:
                    del self._sessions[key]
            session = ControlSession(
                session_id=session_id, tenant_id=tenant, system=plant, profile=request["profile"], mode=mode,
                config_revision=self.settings.revision, constraint_revision=runtime.envelope.revision,
                created_at=self._clock(), assume_applied=assume, initial_input=initial,
                max_history=self.settings.limits["max_history"], max_request_cache=self.settings.limits["max_request_cache"],
            )
            session.runtime, session.loop = runtime, initial_loop(runtime, initial)
            self._save(session)
            self._sessions[(tenant, session_id)] = session
        self._event("session_initialized", tenant_id=tenant, session_id=session_id, system_id=plant.system_id,
                    system_version=plant.version, mode=mode.value, config_revision=session.config_revision)
        return {**session.public_status(), "evidence": runtime.controller.evidence(),
                "requires_applied_input": runtime.needs_applied}

    def get_status(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("session_id",))
        session = self._session(tenant, request["session_id"])
        with session.lock:
            return {**session.public_status(), "diagnostics": run_summary(list(session.history))}

    def _observation(self, session: ControlSession, spec: Any) -> tuple[dict[str, Any] | None, tuple[ProposalStatus, str] | None]:
        """Parse an observation; the second element reports why it cannot be used."""
        plant, timing = session.system, self.settings.timing
        fields(spec, ("sequence", "timestamp", "measurement"), ("applied_input",), "observation")
        parsed = {
            "sequence": integer(spec["sequence"], "observation.sequence", 0, 2**62),
            "timestamp": number(spec["timestamp"], "observation.timestamp", 0.0, 1e12),
            "measurement": vector(spec["measurement"], plant.p, "observation.measurement", allow_missing=True),
            "applied": None if spec.get("applied_input") is None else vector(spec["applied_input"], plant.m, "observation.applied_input"),
        }
        last_sequence, last_time = session.loop.get("sequence"), session.loop.get("timestamp")
        if plant.time_base == "unix":
            age = self._clock() - parsed["timestamp"]
            if age > timing["max_observation_age_seconds"]:
                return parsed, (ProposalStatus.STALE, "observation_too_old")
            if age < -timing["max_clock_skew_seconds"]:
                return parsed, (ProposalStatus.STALE, "observation_from_the_future")
        if last_sequence is not None and parsed["sequence"] <= last_sequence:
            return parsed, (ProposalStatus.STALE, "sequence_not_increasing")
        parsed["periods"], parsed["dt"] = 1, plant.sample_period
        if last_time is not None and session.loop.get("stepped"):
            elapsed = parsed["timestamp"] - last_time
            if elapsed <= 0:
                return parsed, (ProposalStatus.STALE, "timestamp_not_increasing")
            periods = int(round(elapsed / plant.sample_period))
            if periods > timing["max_missed_periods"]:
                return parsed, (ProposalStatus.UNCERTAIN, "observation_gap_too_large_reset_required")
            if periods < 1 or abs(elapsed - periods * plant.sample_period) > timing["period_tolerance"] * plant.sample_period:
                return parsed, (ProposalStatus.REJECTED, "irregular_sample_period")
            parsed["periods"], parsed["dt"] = periods, elapsed
        elif last_time is not None and parsed["timestamp"] <= last_time:
            return parsed, (ProposalStatus.STALE, "timestamp_not_increasing")
        return parsed, None

    def estimate_state(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Preview the estimate for an observation without advancing the session."""
        tenant, request = self._request(tenant_id, payload, ("session_id", "observation"))
        session = self._session(tenant, request["session_id"])
        with session.lock:
            session.require_computable()
            runtime: Runtime = session.runtime
            if runtime.estimator is None:
                raise ControlSessionError("This session has no state estimator", context={"session_id": session.session_id})
            observation, problem = self._observation(session, request["observation"])
            if problem:
                return {"status": problem[0].value, "reason": problem[1], "session_id": session.session_id}
            applied = observation["applied"]
            if applied is None and session.loop.get("applied") is not None:
                applied = np.asarray(session.loop["applied"], dtype=float)
            estimate, _ = runtime.estimator.step(session.loop["estimator"], observation["measurement"], applied, observation["periods"])
            return {"session_id": session.session_id, "session_revision": session.revision, "committed": False, **estimate.summary()}

    def compute_input(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("session_id", "observation", "reference"),
                                        ("request_id", "expected_revision"))
        session = self._session(tenant, request["session_id"])
        request_id = None if request.get("request_id") is None else identifier(request["request_id"], "request_id")
        payload_digest = digest({k: request[k] for k in ("observation", "reference")})
        started = time.monotonic()
        with session.lock:
            if request_id is not None:
                cached = session.cached(request_id, payload_digest)
                if cached is not None:
                    return {**cached, "replayed_response": True}
            session.require_computable()
            session.check_revision(request.get("expected_revision"))
            if session.config_revision != self.settings.revision:
                raise ControlRevisionError("Session is pinned to another configuration revision; reset with migrate")
            if self._clock() - session.created_at > self.settings.limits["max_session_lifetime_seconds"]:
                raise ControlSessionError("Session lifetime exceeded", context={"session_id": session.session_id})
            runtime: Runtime = session.runtime
            observation, problem = self._observation(session, request["observation"])
            if problem:
                result = StepResult(problem[0], None, None, session.loop, reasons=(problem[1],))
            elif session.cancelled.is_set():
                result = StepResult(ProposalStatus.CANCELLED, None, None, session.loop, reasons=("cancelled",))
            else:
                result = control_step(
                    session.system, runtime, session.loop, self.settings, measurement=observation["measurement"],
                    applied=observation["applied"], time_now=observation["timestamp"], periods=observation["periods"],
                    dt=observation["dt"], reference=request["reference"],
                )
                if session.cancelled.is_set():       # paused or closed while computing: discard
                    result = StepResult(ProposalStatus.CANCELLED, None, result.estimate, session.loop, reasons=("cancelled",))
            result = self._review(session, result)
            committed = result.loop is not session.loop
            if committed:
                session.loop = dict(result.loop, sequence=observation["sequence"], timestamp=observation["timestamp"])
                session.outstanding = None
                if session.status is SessionStatus.INITIALIZED:
                    session.transition(SessionStatus.ACTIVE)
                else:
                    session.revision += 1
            proposal = self._proposal(session, runtime, observation, result, time.monotonic() - started)
            if result.status is ProposalStatus.PROPOSED:
                session.outstanding = proposal
                if session.assume_applied:
                    session.loop["applied"] = list(proposal["input"])
            session.history.append({
                "status": result.status.value, "sequence": observation["sequence"], "saturated": result.saturated,
                "compute_seconds": proposal["evidence"]["compute_seconds"],
                "deadline_missed": proposal["evidence"]["deadline_missed"],
                "nis": None if result.estimate is None else result.estimate.nis,
                "solver_status": result.evidence.get("solver", {}).get("solver_status"),
            })
            if request_id is not None and committed:
                session.remember(request_id, payload_digest, proposal)
            return proposal

    def track_trajectory(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        fields(payload, ("session_id", "observation", "trajectory"), ("request_id", "expected_revision"), "payload")
        request = {key: value for key, value in payload.items() if key != "trajectory"}
        request["reference"] = {"trajectory": payload["trajectory"]}
        return self.compute_input(tenant_id, request)

    def _review(self, session: ControlSession, result: StepResult) -> StepResult:
        """The existing Safety/Governance authority may veto; any failure to consult it blocks."""
        if self._safety is None or result.status is not ProposalStatus.PROPOSED:
            return result
        try:
            allowed, reason = self._safety.review({
                "tenant_id": session.tenant_id, "session_id": session.session_id, "system_id": session.system.system_id,
                "mode": session.mode.value, "input": result.input.tolist(), "input_units": list(session.system.input_units),
            })
        except Exception as exc:
            logger.error("Safety review unavailable | session=%s error=%s", session.session_id, type(exc).__name__)
            allowed, reason = False, "safety_review_unavailable"
        if allowed is True:
            return result
        return StepResult(ProposalStatus.BLOCKED, None, result.estimate, dict(result.loop, controller=session.loop["controller"]),
                          result.evidence, (f"safety_veto:{str(reason)[:80]}",), False, result.reference_output)

    def _proposal(self, session: ControlSession, runtime: Runtime, observation: Mapping[str, Any], result: StepResult,
                  elapsed: float) -> dict[str, Any]:
        plant, status = session.system, result.status
        escalate = status in _ESCALATE or (session.mode is Mode.LIVE and status is not ProposalStatus.PROPOSED)
        fallback = None
        if escalate:
            candidate = self._fallbacks.get((session.tenant_id, plant.system_id))
            if candidate is not None:
                u = vector(candidate["input"], plant.m, "fallback.input")
                if not runtime.envelope.input_violations(u, u, plant.sample_period, 1e-9):
                    fallback = {"input": u.tolist(), "authorization": str(candidate.get("authorization", ""))[:120]}
        evidence = {**result.evidence, "compute_seconds": elapsed, "deadline_seconds": runtime.deadline,
                    "deadline_missed": elapsed > min(runtime.deadline, plant.sample_period)}
        proposal = ControlProposal(
            proposal_id=f"prop-{digest([session.tenant_id, session.session_id, observation['sequence'], session.revision])[:32]}",
            session_id=session.session_id, tenant_id=session.tenant_id, status=status,
            input=None if status is not ProposalStatus.PROPOSED else tuple(float(v) for v in result.input),
            input_units=plant.input_units, sequence=observation["sequence"], session_revision=session.revision,
            mode=session.mode.value, valid_from=observation["timestamp"],
            valid_until=observation["timestamp"] + self.settings.timing["proposal_validity_periods"] * plant.sample_period,
            revisions={"system_version": plant.version, "config": session.config_revision, "constraints": session.constraint_revision},
            estimate={} if result.estimate is None else result.estimate.summary(), evidence=evidence, reasons=result.reasons,
            saturated=result.saturated, fallback=fallback, escalation_required=escalate,
        ).to_dict()
        if escalate and self._safety is not None:
            try:
                self._safety.escalate({"tenant_id": session.tenant_id, "session_id": session.session_id,
                                       "status": status.value, "reasons": list(result.reasons)})
            except Exception as exc:
                logger.error("Escalation failed | session=%s error=%s", session.session_id, type(exc).__name__)
        return proposal

    def confirm_applied(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Record what was actually applied after a proposal (declared by the caller)."""
        tenant, request = self._request(tenant_id, payload, ("session_id", "proposal_id", "applied_input"))
        session = self._session(tenant, request["session_id"])
        with session.lock:
            session.require_computable()
            proposal = session.outstanding
            if proposal is None or proposal["proposal_id"] != request["proposal_id"]:
                raise ControlSessionError("No such outstanding proposal", context={"session_id": session.session_id})
            u = vector(request["applied_input"], session.system.m, "applied_input")
            session.loop["applied"] = u.tolist()
            session.outstanding = None
            session.revision += 1
            return {
                "status": "recorded", "session_id": session.session_id, "session_revision": session.revision,
                "differs_from_proposal": bool(np.max(np.abs(u - np.asarray(proposal["input"]))) > 1e-9),
                "violations": session.runtime.envelope.input_violations(
                    u, np.asarray(proposal["evidence"].get("previous_input", u), dtype=float), session.system.sample_period, 1e-7),
            }

    def pause_session(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("session_id",))
        session = self._session(tenant, request["session_id"])
        session.cancelled.set()                         # an in-flight computation is discarded or finishes first
        with session.lock:
            if session.status is not SessionStatus.PAUSED:
                session.transition(SessionStatus.PAUSED)
            session.outstanding = None
            self._save(session)
            return session.public_status()

    def reset_session(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Rebuild controller and estimator state.  Also the only route to a new plant version or profile."""
        tenant, request = self._request(tenant_id, payload, ("session_id",),
                                        ("system_version", "profile", "initial_input", "migrate"))
        session = self._session(tenant, request["session_id"])
        migrate = boolean(request.get("migrate", False), "migrate")
        with session.lock:
            if session.status is SessionStatus.CLOSED:
                raise ControlSessionError("A closed session cannot be reset", context={"session_id": session.session_id})
            if session.pending_dispatch is not None:
                raise ControlSessionError("A dispatch outcome is unknown; reconcile it first", context={"session_id": session.session_id})
            if session.config_revision != self.settings.revision and not migrate:
                raise ControlRevisionError("Configuration revision changed; pass migrate to accept it")
            plant = session.system
            if request.get("system_version") is not None:
                if not migrate:
                    raise ControlRevisionError("Changing the plant version requires migrate")
                plant = self.registry.get_system(tenant, plant.system_id, request["system_version"])
                if (plant.m, plant.p, plant.n) != (session.system.m, session.system.p, session.system.n):
                    raise ControlModelError("A migration cannot change plant dimensions")
            profile = request.get("profile") or session.profile
            runtime = self._build(plant, profile, session.mode)
            initial = request.get("initial_input")
            if initial is None:
                initial = session.loop.get("applied")    # bumpless transfer from the last known applied input
            if initial is not None:
                initial = vector(initial, plant.m, "initial_input").tolist()
            elif runtime.envelope.has_rate_limits:
                raise ControlValidationError("Slew limits require the currently applied input", context={"field": "initial_input"})
            previous = session.loop
            session.system, session.profile, session.runtime = plant, dict(profile), runtime
            session.config_revision, session.constraint_revision = self.settings.revision, runtime.envelope.revision
            session.loop = dict(initial_loop(runtime, initial), sequence=previous.get("sequence"), timestamp=previous.get("timestamp"))
            session.outstanding, session.approval = None, None
            session.forget_requests()
            session.cancelled.clear()
            if session.status is SessionStatus.INITIALIZED:
                session.revision += 1
            else:
                session.transition(SessionStatus.INITIALIZED)
            self._save(session)
            self._event("session_reset", tenant_id=tenant, session_id=session.session_id, system_version=plant.version)
            return session.public_status()

    def close_session(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("session_id",))
        session = self._session(tenant, request["session_id"])
        session.cancelled.set()
        with session.lock:
            if session.status is not SessionStatus.CLOSED:
                session.transition(SessionStatus.CLOSED)
                session.outstanding, session.approval = None, None
                self._save(session)
                self._event("session_closed", tenant_id=tenant, session_id=session.session_id)
            return session.public_status()

    # ------------------------------------------------------------------ evaluation
    def evaluate_controller(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Closed-loop rollout of a profile on the declared (or a deliberately mismatched) model."""
        tenant, request = self._request(tenant_id, payload, ("system_id", "profile", "scenario"), ("system_version",))
        plant = self._system(tenant, request)
        if np.any(plant.D):
            raise ControlModelError("Closed-loop rollouts require D = 0")
        scenario = fields(request["scenario"], ("x0", "reference", "steps"),
                          ("seed", "disturbance_std", "measurement_noise_std", "disturbances", "plant", "initial_input",
                           "start_time", "settling_band", "dwell", "include_trajectory"), "scenario")
        runtime = self._build(plant, request["profile"])
        steps = integer(scenario["steps"], "scenario.steps", 1, self.settings.limits["max_rollout_steps"])
        seed = integer(scenario.get("seed", 0), "scenario.seed", 0, 2**31 - 1)
        x0 = vector(scenario["x0"], plant.n, "scenario.x0")
        start = number(scenario.get("start_time", 0.0), "scenario.start_time", 0.0)
        A, B = plant.A, plant.B
        if scenario.get("plant") is not None:
            true_plant = fields(scenario["plant"], (), ("A", "B"), "scenario.plant")
            A = A if "A" not in true_plant else matrix(true_plant["A"], plant.n, plant.n, "scenario.plant.A")
            B = B if "B" not in true_plant else matrix(true_plant["B"], plant.n, plant.m, "scenario.plant.B")
        rng = np.random.default_rng(seed)
        if scenario.get("disturbances") is not None:
            w = matrix(scenario["disturbances"], steps, plant.n, "scenario.disturbances",
                       max_size=max(steps, self.settings.limits["max_state_dim"]))
        else:
            std = np.zeros(plant.n) if scenario.get("disturbance_std") is None else vector(scenario["disturbance_std"], plant.n, "scenario.disturbance_std")
            w = rng.standard_normal((steps, plant.n)) * std
        noise = np.zeros(plant.p) if scenario.get("measurement_noise_std") is None else vector(
            scenario["measurement_noise_std"], plant.p, "scenario.measurement_noise_std")
        v = rng.standard_normal((steps, plant.p)) * noise
        initial = None
        if scenario.get("initial_input") is not None:
            initial = vector(scenario["initial_input"], plant.m, "scenario.initial_input").tolist()
        elif runtime.envelope.has_rate_limits:
            initial = [0.0] * plant.m
        records: list[dict[str, Any]] = []
        tolerance = self.settings.numerics["constraint_tolerance"]

        def step(state: dict[str, Any], k: int) -> tuple[dict[str, Any], dict[str, Any]]:
            began = time.monotonic()
            x = np.asarray(state["x"], dtype=float)
            y = plant.C @ x + np.asarray(state["disturbance"]["v"])
            result = control_step(plant, runtime, state["loop"], self.settings, measurement=y, applied=None,
                                  time_now=start + k * plant.sample_period, periods=1, dt=plant.sample_period,
                                  reference=scenario["reference"])
            record: dict[str, Any] = {
                "status": result.status.value, "saturated": result.saturated, "compute_seconds": time.monotonic() - began,
                "nis": None if result.estimate is None else result.estimate.nis,
                "solver_status": result.evidence.get("solver", {}).get("solver_status"),
            }
            record["deadline_missed"] = record["compute_seconds"] > runtime.deadline
            if result.status is not ProposalStatus.PROPOSED:
                record.update(terminal=True, reasons=list(result.reasons))
                records.append(record)
                return dict(state), record
            following = A @ x + B @ result.input + np.asarray(state["disturbance"]["w"])
            record.update(x=x.tolist(), y=(plant.C @ x).tolist(), u=result.input.tolist(), r=result.reference_output.tolist(),
                          violations=runtime.envelope.state_violations(following, 10 * tolerance))
            diverged = not np.all(np.isfinite(following)) or float(np.max(np.abs(following))) > 1e11
            record["terminal"] = diverged
            records.append(record)
            loop = dict(result.loop, applied=result.input.tolist())
            return {"x": x.tolist() if diverged else following.tolist(), "loop": loop}, record

        simulate(step, {"x": x0.tolist(), "loop": initial_loop(runtime, initial)},
                 [{"w": w[k].tolist(), "v": v[k].tolist()} for k in range(steps)], sample_period=plant.sample_period,
                 seed=seed, timeout=600.0, model_id=f"control:{plant.system_id}", version=str(plant.version))

        applied = [r for r in records if "u" in r]
        completed = len(applied) == steps
        reference_spec = scenario["reference"]
        metrics = response_metrics(
            np.array([r["y"] for r in applied]).reshape(len(applied), plant.p),
            np.array([r["r"] for r in applied]).reshape(len(applied), plant.p),
            np.array([r["u"] for r in applied]).reshape(len(applied), plant.m), plant.sample_period,
            settling_band=number(scenario.get("settling_band", 0.02), "scenario.settling_band", 1e-6, 1.0),
            dwell=integer(scenario.get("dwell", 10), "scenario.dwell", 1, steps),
            constant_reference="trajectory" not in reference_spec,
        )
        summary = run_summary(records)
        violations = sum(bool(r.get("violations")) for r in records)
        result = {
            "status": "completed" if completed else "stopped", "steps_requested": steps, "steps_applied": len(applied),
            "stop_reasons": [] if completed else records[-1].get("reasons", ["diverged"]) if records else ["no_steps"],
            "metrics": metrics, "summary": summary, "state_violation_steps": violations,
            "system_version": plant.version, "config_revision": self.settings.revision,
            "constraint_revision": runtime.envelope.revision, "profile_digest": digest(request["profile"]),
            "seed": seed, "evidence": runtime.controller.evidence(),
            "limitations": ["model-based simulation; not evidence about physical equipment"],
        }
        if boolean(scenario.get("include_trajectory", False), "scenario.include_trajectory"):
            result["trajectory"] = {key: [r[key] for r in applied] for key in ("x", "y", "u", "r")}
        return result

    # ------------------------------------------------------------------ effects (disabled by default)
    def _binding(self, session: ControlSession) -> dict[str, Any]:
        return {
            "tenant_id": session.tenant_id, "session_id": session.session_id, "system_id": session.system.system_id,
            "system_version": session.system.version, "config_revision": session.config_revision,
            "constraint_revision": session.constraint_revision, "profile_digest": digest(session.profile),
            "input_envelope": session.runtime.envelope.to_dict(), "scope": _SCOPE,
        }

    def _require_live(self, session: ControlSession) -> None:
        if not self.live_ready or session.mode is not Mode.LIVE:
            raise ControlAuthorizationError("Dispatch is disabled for this session", context={"session_id": session.session_id})

    def request_dispatch_authorization(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("session_id",))
        session = self._session(tenant, request["session_id"])
        with session.lock:
            self._require_live(session)
            session.require_computable()
            binding = self._binding(session)
            ttl = self.settings.max_approval_ttl_seconds
            approval_id, expires_at = self._approvals.request(binding, ttl=ttl, summary={"explanation": "bounded control actuation"})
            session.approval = {"approval_id": approval_id, "expires_at": min(expires_at, self._clock() + ttl), "binding": binding}
            self._event("approval_requested", tenant_id=tenant, session_id=session.session_id, approval_id=approval_id)
            return {"status": "approval_requested", "approval_id": approval_id, "expires_at": session.approval["expires_at"],
                    "binding_digest": digest(binding)}

    def _dispatch_blockers(self, session: ControlSession, proposal_id: str, approval_id: str) -> str | None:
        """Every condition is re-checked at effect time."""
        proposal, approval = session.outstanding, session.approval
        if session.status is not SessionStatus.ACTIVE or session.cancelled.is_set():
            return "session_not_active"
        if session.pending_dispatch is not None:
            return "unreconciled_dispatch"
        if proposal_id in session.consumed:
            return "proposal_already_used"
        if proposal is None or proposal["proposal_id"] != proposal_id or proposal["status"] != ProposalStatus.PROPOSED.value:
            return "proposal_not_current"
        if self._clock() > proposal["valid_until"]:
            return "proposal_expired"
        if session.config_revision != self.settings.revision:
            return "configuration_revision_changed"
        if approval is None or approval["approval_id"] != approval_id or self._clock() >= approval["expires_at"]:
            return "approval_missing_or_expired"
        binding = self._binding(session)
        try:
            valid, reason = self._approvals.verify(approval_id, binding)
        except Exception:
            return "approval_unverifiable"
        if valid is not True:
            return f"approval_rejected:{str(reason)[:60]}"
        try:
            if self._protection.healthy(session.system.system_id) is not True:
                return "independent_protection_unhealthy"
        except Exception:
            return "independent_protection_unavailable"
        if self._safety is not None:
            try:
                allowed, reason = self._safety.review({"tenant_id": session.tenant_id, "session_id": session.session_id,
                                                       "system_id": session.system.system_id, "mode": "live",
                                                       "input": proposal["input"], "input_units": proposal["input_units"]})
            except Exception:
                return "safety_review_unavailable"
            if allowed is not True:
                return f"safety_veto:{str(reason)[:60]}"
        u = np.asarray(proposal["input"], dtype=float)
        previous = proposal["evidence"].get("previous_input")
        if session.runtime.envelope.input_violations(u, None if previous is None else np.asarray(previous), session.system.sample_period, 1e-6):
            return "constraint_violation"
        return None

    def dispatch_proposal(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tenant, request = self._request(tenant_id, payload, ("session_id", "proposal_id", "approval_id"))
        session = self._session(tenant, request["session_id"])
        proposal_id = identifier(request["proposal_id"], "proposal_id")
        with session.lock:
            self._require_live(session)
            blocker = self._dispatch_blockers(session, proposal_id, request["approval_id"])
            if blocker:
                self._event("dispatch_blocked", tenant_id=tenant, session_id=session.session_id, reason=blocker)
                return {"status": "blocked", "reason": blocker, "dispatched": False, "session_id": session.session_id}
            try:                                        # spend one use of the approval atomically, before any effect
                self._approvals.consume(request["approval_id"], session.approval["binding"])
            except Exception as exc:
                logger.warning("Approval could not be consumed | session=%s error=%s", session.session_id, type(exc).__name__)
                return {"status": "blocked", "reason": "approval_not_consumable", "dispatched": False,
                        "session_id": session.session_id}
            proposal = session.outstanding
            command = {
                "tenant_id": tenant, "session_id": session.session_id, "system_id": session.system.system_id,
                "system_version": session.system.version, "proposal_id": proposal_id, "sequence": proposal["sequence"],
                "input": list(proposal["input"]), "input_units": list(proposal["input_units"]),
                "valid_until": proposal["valid_until"], "approval_id": request["approval_id"],
            }
            session.pending_dispatch = {"state": "intent", "command": command}
            session.consumed.append(proposal_id)
            session.outstanding = None
            try:
                self._save(session)                     # write-ahead: no durable intent, no effect
            except ControlPersistenceError:
                session.pending_dispatch = None
                raise
            try:
                receipt = self._effects.apply(dict(command), idempotency_key=proposal_id)
                status = receipt.status
            except Exception as exc:
                logger.error("Effect outcome unknown | session=%s error=%s", session.session_id, type(exc).__name__)
                receipt, status = None, "unknown"
            self._settle(session, status if status in ("applied", "rejected") else "unknown", receipt)
            self._event("dispatched", tenant_id=tenant, session_id=session.session_id, proposal_id=proposal_id, outcome=status)
            return {"status": status if status in ("applied", "rejected") else "unknown", "dispatched": status == "applied",
                    "session_id": session.session_id, "proposal_id": proposal_id}

    def _settle(self, session: ControlSession, status: str, receipt: Any) -> None:
        if status == "unknown":
            session.pending_dispatch["state"] = "unknown"
            if session.status is SessionStatus.ACTIVE:
                session.transition(SessionStatus.PAUSED)
        else:
            session.pending_dispatch = None
            applied = getattr(receipt, "applied_input", None)
            if status == "applied" and applied is not None and session.loop:
                session.loop["applied"] = [float(v) for v in applied]
        try:
            self._save(session)
        except ControlPersistenceError as exc:
            # the durable record still shows the intent, so a restart reconciles instead of replaying
            logger.error("Dispatch outcome not persisted | session=%s error=%s", session.session_id, type(exc).__name__)

    def reconcile_dispatch(self, tenant_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Ask the effect boundary what happened.  A command is never sent again."""
        tenant, request = self._request(tenant_id, payload, ("session_id",))
        session = self._session(tenant, request["session_id"])
        with session.lock:
            if session.pending_dispatch is None:
                return {"status": "nothing_pending", "session_id": session.session_id}
            if self._effects is None:
                raise ControlDependencyError("No effect boundary is bound")
            command = session.pending_dispatch["command"]
            try:
                receipt = self._effects.inspect(dict(command), idempotency_key=command["proposal_id"])
            except Exception as exc:
                logger.error("Reconciliation failed | session=%s error=%s", session.session_id, type(exc).__name__)
                receipt = None
            status = getattr(receipt, "status", "unknown")
            if status not in ("applied", "rejected"):
                return {"status": "unknown", "session_id": session.session_id}
            self._settle(session, status, receipt)
            return {"status": status, "session_id": session.session_id}


__all__ = ["ControlEngine", "Runtime", "StepResult", "control_step", "initial_loop"]

"""Typed domain contracts of the Control subsystem: settings, plant definition, estimates and proposals.

Discrete-time convention used everywhere (sample period ``Ts``, zero-order hold)::

    x[k+1] = A x[k] + B u[k] + w[k]
    y[k]   = C x[k] + D u_held[k] + v[k]

``x[k]``/``y[k]`` are sampled at ``t[k]``; ``u[k]`` is held on ``[t[k], t[k+1])``.  ``u_held[k]`` is the
input still applied while ``y[k]`` is sampled, i.e. ``u[k-1]``.  Closed-loop sessions require ``D = 0``.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .control_constraints import ConstraintEnvelope
from .utils.control_errors import ControlConfigurationError, ControlModelError, ControlValidationError
from .utils.control_helpers import (
    boolean, digest, fields, frozen, identifier, integer, matrix, number, one_of, symmetric, to_list, units, vector,
)

TIME_BASES = ("unix", "simulation")


class Mode(str, Enum):
    SIMULATION = "simulation"
    ADVISORY = "advisory"
    LIVE = "live"


class SessionStatus(str, Enum):
    INITIALIZED = "initialized"
    ACTIVE = "active"
    PAUSED = "paused"
    CLOSED = "closed"


class ProposalStatus(str, Enum):
    PROPOSED = "proposed"        # an input passed every configured check
    INFEASIBLE = "infeasible"    # no input satisfies the constraints
    REJECTED = "rejected"        # the control law produced an inadmissible input
    BLOCKED = "blocked"          # a precondition is unknown or a veto applies
    STALE = "stale"
    UNCERTAIN = "uncertain"      # the state estimate is not trustworthy
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    UNSUPPORTED = "unsupported"


# --------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class RuntimeLimits:
    """Caller-side caps; each one can only narrow the subsystem configuration."""

    max_sessions: int | None = None
    max_horizon: int | None = None
    max_rollout_steps: int | None = None
    max_payload_items: int | None = None
    timeout_seconds: float | None = None


_LIMIT_KEYS = {
    "max_state_dim": (1, 64), "max_input_dim": (1, 32), "max_output_dim": (1, 64), "max_horizon": (1, 200),
    "max_decision_variables": (1, 600), "max_constraint_rows": (1, 20000), "max_systems": (1, 10000),
    "max_system_versions": (1, 1000), "max_sessions": (1, 10000), "max_rollout_steps": (1, 100000),
    "max_identification_samples": (10, 100000), "max_trajectory_points": (2, 100000), "max_history": (8, 100000),
    "max_request_cache": (1, 10000), "max_payload_items": (100, 10_000_000), "max_session_lifetime_seconds": (1, 31_536_000),
}
_TIMING_KEYS = {
    "solver_time_limit_seconds": (1e-3, 60.0), "max_observation_age_seconds": (1e-3, 86400.0),
    "max_clock_skew_seconds": (0.0, 60.0), "period_tolerance": (0.0, 0.49), "proposal_validity_periods": (0.1, 10.0),
}
_NUMERIC_KEYS = {
    "symmetry_tolerance": (1e-15, 1e-3), "max_condition_number": (1.0, 1e16), "constraint_tolerance": (1e-10, 1e-3),
    "optimality_tolerance": (1e-9, 1e-1), "riccati_residual_tolerance": (1e-12, 1e-3), "stability_margin": (0.0, 0.5),
    "tube_alpha_max": (1e-6, 0.5), "reference_tolerance": (1e-9, 0.1),
}
_ESTIMATION_KEYS = {"nis_probability": (0.5, 0.999999), "max_covariance_trace": (1e-12, 1e18)}
_IDENTIFICATION_KEYS = {"max_condition_number": (1.0, 1e16), "validation_fraction": (0.1, 0.6), "max_validation_nrmse": (1e-6, 10.0)}
_PERSISTENCE_TEXT = ("owner", "classification", "session_purpose", "session_tag")


@dataclass(frozen=True)
class ControlSettings:
    """One validated, immutable snapshot of ``control_config.yaml`` narrowed by :class:`RuntimeLimits`."""

    limits: Mapping[str, int]
    timing: Mapping[str, float]
    numerics: Mapping[str, float]
    estimation: Mapping[str, float]
    identification: Mapping[str, float]
    persistence: Mapping[str, Any]
    live_enabled: bool
    max_approval_ttl_seconds: int
    revision: str

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any], narrowing: RuntimeLimits | None = None) -> "ControlSettings":
        try:
            root = config["control"]
            sections = fields(root, ("schema_version", "limits", "timing", "numerics", "estimation", "identification", "persistence", "live"), name="control")
            integer(sections["schema_version"], "schema_version", 1, 1)

            limits = dict(fields(sections["limits"], _LIMIT_KEYS, name="limits"))
            for key, (low, high) in _LIMIT_KEYS.items():
                limits[key] = integer(limits[key], f"limits.{key}", low, high)

            timing = dict(fields(sections["timing"], (*_TIMING_KEYS, "max_missed_periods"), name="timing"))
            for key, (low, high) in _TIMING_KEYS.items():
                timing[key] = number(timing[key], f"timing.{key}", low, high)
            timing["max_missed_periods"] = integer(timing["max_missed_periods"], "timing.max_missed_periods", 1, 100)

            numerics = dict(fields(sections["numerics"], (*_NUMERIC_KEYS, "max_admissible_set_steps", "tube_max_terms"), name="numerics"))
            for key, (low, high) in _NUMERIC_KEYS.items():
                numerics[key] = number(numerics[key], f"numerics.{key}", low, high)
            numerics["max_admissible_set_steps"] = integer(numerics["max_admissible_set_steps"], "numerics.max_admissible_set_steps", 1, 500)
            numerics["tube_max_terms"] = integer(numerics["tube_max_terms"], "numerics.tube_max_terms", 1, 2000)

            estimation = dict(fields(sections["estimation"], (*_ESTIMATION_KEYS, "max_inconsistent_updates", "max_missing_updates"), name="estimation"))
            for key, (low, high) in _ESTIMATION_KEYS.items():
                estimation[key] = number(estimation[key], f"estimation.{key}", low, high)
            for key in ("max_inconsistent_updates", "max_missing_updates"):
                estimation[key] = integer(estimation[key], f"estimation.{key}", 1, 1000)

            identification = dict(fields(sections["identification"], (*_IDENTIFICATION_KEYS, "min_samples_per_parameter"), name="identification"))
            for key, (low, high) in _IDENTIFICATION_KEYS.items():
                identification[key] = number(identification[key], f"identification.{key}", low, high)
            identification["min_samples_per_parameter"] = integer(identification["min_samples_per_parameter"], "identification.min_samples_per_parameter", 2, 1000)

            persistence = dict(fields(sections["persistence"], (*_PERSISTENCE_TEXT, "session_ttl_seconds"), name="persistence"))
            for key in _PERSISTENCE_TEXT:
                persistence[key] = identifier(persistence[key], f"persistence.{key}")
            persistence["session_ttl_seconds"] = integer(persistence["session_ttl_seconds"], "persistence.session_ttl_seconds", 1, 31_536_000)

            live = fields(sections["live"], ("enabled", "max_approval_ttl_seconds"), name="live")
            live_enabled = boolean(live["enabled"], "live.enabled")
            approval_ttl = integer(live["max_approval_ttl_seconds"], "live.max_approval_ttl_seconds", 1, 86400)
        except (KeyError, TypeError, ControlValidationError) as exc:
            field_name = getattr(exc, "context", {}).get("field") if isinstance(exc, ControlValidationError) else str(exc)[:60]
            raise ControlConfigurationError("control_config.yaml is invalid", context={"field": field_name}, cause=exc) from exc

        revision = digest({k: v for k, v in config.items() if not str(k).startswith("__")})[:16]
        caps = narrowing or RuntimeLimits()
        for key in ("max_sessions", "max_horizon", "max_rollout_steps", "max_payload_items"):
            cap = getattr(caps, key)
            if cap is not None:
                limits[key] = min(limits[key], integer(cap, f"runtime.{key}", 1, 10_000_000))
        if caps.timeout_seconds is not None:
            timing["solver_time_limit_seconds"] = min(timing["solver_time_limit_seconds"], number(caps.timeout_seconds, "runtime.timeout_seconds", 1e-6, 3600.0))
        return cls(limits, timing, numerics, estimation, identification, persistence, live_enabled, approval_ttl, revision)


# --------------------------------------------------------------------------- plant
@dataclass(frozen=True)
class SystemDefinition:
    """A validated, versioned discrete-time linear plant with its operating constraints."""

    system_id: str
    sample_period: float
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    state_units: tuple[str, ...]
    input_units: tuple[str, ...]
    output_units: tuple[str, ...]
    time_base: str
    frame: str
    process_noise: np.ndarray | None
    measurement_noise: np.ndarray | None
    disturbance_bound: np.ndarray | None
    constraints: ConstraintEnvelope
    version: int = 0

    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return self.B.shape[1]

    @property
    def p(self) -> int:
        return self.C.shape[0]

    @property
    def direct_state(self) -> bool:
        """The measurement *is* the state: no observer is needed or used."""
        return (self.p == self.n and self.measurement_noise is None and bool(np.array_equal(self.C, np.eye(self.n)))
                and not np.any(self.D))

    @classmethod
    def from_mapping(cls, spec: Any, settings: ControlSettings) -> "SystemDefinition":
        fields(spec, ("system_id", "sample_period", "A", "B", "units", "time_base"),
               ("C", "D", "frame", "process_noise", "measurement_noise", "disturbance_bound", "constraints", "version"), "system")
        limits, tol = settings.limits, settings.numerics["symmetry_tolerance"]
        A = matrix(spec["A"], None, None, "A", max_size=limits["max_state_dim"])
        n = A.shape[0]
        if A.shape[1] != n:
            raise ControlModelError("A must be square", context={"field": "A"})
        B = matrix(spec["B"], n, None, "B", max_size=limits["max_input_dim"])
        m = B.shape[1]
        C = np.eye(n) if spec.get("C") is None else matrix(spec["C"], None, n, "C", max_size=limits["max_output_dim"])
        p = C.shape[0]
        D = np.zeros((p, m)) if spec.get("D") is None else matrix(spec["D"], p, m, "D")
        unit_spec = fields(spec["units"], ("state", "input"), ("output",), "units")
        output_units = unit_spec.get("output")
        if output_units is None:
            if spec.get("C") is not None:
                raise ControlValidationError("Output units are required when C is given", context={"field": "units.output"})
            output_units = unit_spec["state"]
        qw = None if spec.get("process_noise") is None else symmetric(spec["process_noise"], n, "process_noise", definite=False, tolerance=tol)
        rv = None if spec.get("measurement_noise") is None else symmetric(spec["measurement_noise"], p, "measurement_noise", definite=True, tolerance=tol)
        wbar = None
        if spec.get("disturbance_bound") is not None:
            wbar = vector(spec["disturbance_bound"], n, "disturbance_bound")
            if np.any(wbar < 0):
                raise ControlValidationError("Disturbance bounds must be non-negative", context={"field": "disturbance_bound"})
        return cls(
            system_id=identifier(spec["system_id"], "system_id"),
            sample_period=number(spec["sample_period"], "sample_period", 1e-6, 86400.0),
            A=frozen(A), B=frozen(B), C=frozen(C), D=frozen(D),
            state_units=units(unit_spec["state"], n, "units.state"),
            input_units=units(unit_spec["input"], m, "units.input"),
            output_units=units(output_units, p, "units.output"),
            time_base=one_of(spec["time_base"], TIME_BASES, "time_base"),
            frame=identifier(spec.get("frame", "unspecified"), "frame"),
            process_noise=None if qw is None else frozen(qw),
            measurement_noise=None if rv is None else frozen(rv),
            disturbance_bound=None if wbar is None else frozen(wbar),
            constraints=ConstraintEnvelope.from_mapping(spec.get("constraints"), n, m),
            version=integer(spec.get("version", 0), "version", 0, 1_000_000),
        )

    def to_spec(self) -> dict[str, Any]:
        """JSON-safe specification that :meth:`from_mapping` accepts again."""
        optional = lambda a: None if a is None else a.tolist()
        return {
            "system_id": self.system_id, "sample_period": self.sample_period, "A": self.A.tolist(), "B": self.B.tolist(),
            "C": self.C.tolist(), "D": self.D.tolist(),
            "units": {"state": list(self.state_units), "input": list(self.input_units), "output": list(self.output_units)},
            "time_base": self.time_base, "frame": self.frame, "process_noise": optional(self.process_noise),
            "measurement_noise": optional(self.measurement_noise), "disturbance_bound": optional(self.disturbance_bound),
            "constraints": self.constraints.to_dict(), "version": self.version,
        }

    @property
    def content_digest(self) -> str:
        return digest({k: v for k, v in self.to_spec().items() if k != "version"})


# --------------------------------------------------------------------------- control-law inputs
@dataclass(frozen=True)
class ReferenceHorizon:
    """Reference over a horizon: state/input targets for model-based laws, an output target for PID."""

    states: np.ndarray | None             # (H+1, n)
    inputs: np.ndarray | None             # (H, m)
    output: np.ndarray | None             # (p,)
    constant: bool = True                 # a fixed equilibrium (terminal ingredients apply)
    info: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QPResult:
    status: str                           # "optimal" | "infeasible" | "timeout" | "failed"
    x: np.ndarray | None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ControlContext:
    state: np.ndarray | None              # state estimate
    measurement: np.ndarray               # raw outputs, NaN where missing
    previous_input: np.ndarray | None     # input actually applied over the last interval
    dt: float
    reference: ReferenceHorizon
    envelope: ConstraintEnvelope
    time_limit: float
    solver: Any                           # callable returning a QPResult (bound by the engine)


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class StateEstimate:
    status: str                       # "ok" | "predicted" | "uncertain"
    x: np.ndarray | None
    covariance: np.ndarray | None = None
    nis: float | None = None
    missing_channels: int = 0
    reason: str | None = None

    def summary(self, *, include_values: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {"status": self.status, "nis": self.nis, "missing_channels": self.missing_channels, "reason": self.reason}
        if include_values:
            out["state"] = to_list(self.x)
            out["covariance"] = None if self.covariance is None else self.covariance.tolist()
        return out


@dataclass(frozen=True)
class ControllerOutput:
    """Result of one pure control-law evaluation.  ``state`` is committed only for accepted proposals."""

    status: ProposalStatus
    input: np.ndarray | None
    state: Mapping[str, Any] = field(default_factory=dict)
    saturated: bool = False
    evidence: Mapping[str, Any] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class ControlProposal:
    """An advisory command with its evidence.  It is never an actuator side effect."""

    proposal_id: str
    session_id: str
    tenant_id: str
    status: ProposalStatus
    input: tuple[float, ...] | None
    input_units: tuple[str, ...]
    sequence: int
    session_revision: int
    mode: str
    valid_from: float
    valid_until: float
    revisions: Mapping[str, Any]
    estimate: Mapping[str, Any]
    evidence: Mapping[str, Any]
    reasons: tuple[str, ...] = ()
    saturated: bool = False
    fallback: Mapping[str, Any] | None = None
    escalation_required: bool = False

    def __post_init__(self) -> None:
        if (self.status is ProposalStatus.PROPOSED) != (self.input is not None):
            raise ControlModelError("Only a proposed status may carry an input")
        if self.input is not None and not all(math.isfinite(v) for v in self.input):
            raise ControlModelError("Proposal input must be finite")

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id, "session_id": self.session_id, "tenant_id": self.tenant_id,
            "status": self.status.value, "input": None if self.input is None else list(self.input),
            "input_units": list(self.input_units), "sequence": self.sequence, "session_revision": self.session_revision,
            "mode": self.mode, "valid_from": self.valid_from, "valid_until": self.valid_until,
            "revisions": dict(self.revisions), "estimate": dict(self.estimate), "evidence": dict(self.evidence),
            "reasons": list(self.reasons), "saturated": self.saturated,
            "fallback": None if self.fallback is None else dict(self.fallback),
            "escalation_required": self.escalation_required,
        }


__all__ = [
    "ControlContext", "ControlProposal", "ControlSettings", "ControllerOutput", "Mode", "ProposalStatus", "QPResult",
    "ReferenceHorizon", "RuntimeLimits", "SessionStatus", "StateEstimate", "SystemDefinition", "TIME_BASES",
]

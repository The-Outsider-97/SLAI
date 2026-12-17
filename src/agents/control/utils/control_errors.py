"""Structured exception hierarchy for the SLAI Control subsystem.

Participates in SLAI's ``BaseError`` contract (stable code, severity, retryability, cause,
serialisation).  Context is reduced to short scalar values and telemetry-bearing keys are dropped,
so plant states, measurements, commands and credentials never travel inside an exception.

Expected operating outcomes (infeasible, blocked, no command, stale, uncertain) are typed proposal
results, not exceptions.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from typing import Any, Mapping

from src.agents.base.utils.base_errors import BaseError, BaseErrorType

_PRIVATE_KEYS = frozenset({
    "state", "states", "measurement", "measurements", "observation", "observations", "input", "inputs",
    "reference", "trajectory", "data", "payload", "telemetry", "covariance", "token", "secret",
    "password", "credential", "credentials", "api_key", "authorization",
})
_MAX_TEXT = 80
_MAX_ITEMS = 16


def safe_error_context(context: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a bounded, scalar-only copy of ``context`` with telemetry and secret keys removed."""
    if not isinstance(context, Mapping):
        return {}
    safe: dict[str, Any] = {}
    for key, value in list(context.items())[:_MAX_ITEMS]:
        name = str(key)[:_MAX_TEXT]
        if name.lower() in _PRIVATE_KEYS:
            continue
        if value is None or isinstance(value, (bool, int)):
            safe[name] = value
        elif isinstance(value, float):
            safe[name] = value if math.isfinite(value) else None
        elif isinstance(value, str):
            safe[name] = value[:_MAX_TEXT]
        else:
            safe[name] = type(value).__name__
    return safe


class ControlError(BaseError):
    """Root of every Control failure."""

    error_type = BaseErrorType.RUNTIME
    default_code = "CTL-1000"
    default_severity = "medium"
    default_retryable = False
    default_category = "control"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        context: Mapping[str, Any] | None = None,
        cause: BaseException | None = None,
        retryable: bool | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {
            "code": code or self.default_code,
            "context": safe_error_context(context),
            "cause": cause,
            "component": "control",
        }
        if retryable is not None:
            kwargs["retryable"] = retryable
        super().__init__(message, **kwargs)


class ControlConfigurationError(ControlError):
    error_type = BaseErrorType.CONFIGURATION
    default_code = "CTL-1100"
    default_category = "control.configuration"


class ControlValidationError(ControlError):
    """Malformed, out-of-range or non-finite caller input."""

    error_type = BaseErrorType.VALIDATION
    default_code = "CTL-1200"
    default_severity = "low"
    default_category = "control.validation"


class ControlModelError(ControlValidationError):
    """A plant model or controller design violates a structural requirement."""

    default_code = "CTL-1210"
    default_category = "control.model"


class ControlEstimationError(ControlError):
    default_code = "CTL-1220"
    default_category = "control.estimation"


class ControlNumericalError(ControlError):
    """A numerical kernel failed its residual, conditioning or finiteness check."""

    default_code = "CTL-1230"
    default_category = "control.numerical"


class ControlInfeasibleError(ControlError):
    """A *design* has no admissible solution (per-step infeasibility is a proposal status)."""

    default_code = "CTL-1240"
    default_category = "control.infeasible"


class ControlTimeoutError(ControlError):
    error_type = BaseErrorType.TIMEOUT
    default_code = "CTL-1250"
    default_retryable = True
    default_category = "control.timeout"


class ControlStaleObservationError(ControlValidationError):
    """An observation is replayed, out of order or not monotonic."""

    default_code = "CTL-1300"
    default_category = "control.observation"


class ControlSessionError(ControlError):
    error_type = BaseErrorType.STATE
    default_code = "CTL-1310"
    default_severity = "low"
    default_category = "control.session"


class ControlRevisionError(ControlSessionError):
    """The caller acted on a session, model or configuration revision that is no longer current."""

    default_code = "CTL-1311"
    default_category = "control.session.revision"


class ControlReplayError(ControlSessionError):
    """A request id or proposal id was reused with different content, or already dispatched."""

    default_code = "CTL-1312"
    default_category = "control.session.replay"


class ControlAuthorizationError(ControlError):
    """Approval, live-operation gate or independent protection is missing, stale or denied."""

    error_type = BaseErrorType.STATE
    default_code = "CTL-1400"
    default_severity = "high"
    default_category = "control.authorization"


class ControlDependencyError(ControlError):
    """A required SLAI dependency is absent or unavailable; the operation fails closed."""

    error_type = BaseErrorType.DEPENDENCY
    default_code = "CTL-1500"
    default_severity = "high"
    default_category = "control.dependency"


class ControlBudgetError(ControlError):
    error_type = BaseErrorType.RESOURCE
    default_code = "CTL-1510"
    default_retryable = True
    default_category = "control.budget"


class ControlPersistenceError(ControlError):
    error_type = BaseErrorType.IO
    default_code = "CTL-1600"
    default_severity = "high"
    default_category = "control.persistence"


__all__ = [
    "ControlAuthorizationError", "ControlBudgetError", "ControlConfigurationError", "ControlDependencyError",
    "ControlError", "ControlEstimationError", "ControlInfeasibleError", "ControlModelError",
    "ControlNumericalError", "ControlPersistenceError", "ControlReplayError", "ControlRevisionError",
    "ControlSessionError", "ControlStaleObservationError", "ControlTimeoutError", "ControlValidationError",
    "safe_error_context",
]

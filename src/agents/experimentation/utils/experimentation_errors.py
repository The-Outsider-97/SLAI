"""Structured exception hierarchy for the SLAI Experimentation subsystem.

Every exception participates in SLAI's ``BaseError`` contract (stable code, severity, retryability, cause,
serialisation).  Error context is reduced to short scalar values before it is stored, so a caller-controlled
payload, an observation, a participant identifier or a credential can never travel inside an exception.

Stable codes live in the ``EXP-1xxx`` range (no other SLAI subsystem uses the ``EXP`` prefix):

* 1100 configuration, 1200 validation (1210 invalid protocol, 1220 unsupported design/method),
* 1300 state (1301 stale revision, 1302 replay/idempotency conflict), 1400 statistical assumption,
* 1410 authorization, 1500 dependency unavailable, 1510 budget, 1520 timeout,
* 1600 evidence integrity, 1610 persistence.

An inconclusive or invalid *scientific* outcome is a normal, typed result -- never one of these exceptions.
"""
from __future__ import annotations

__version__ = "2.5.0"

import math
from typing import Any, Mapping

from src.agents.base.utils.base_errors import BaseError, BaseErrorType

# Keys whose values are never copied into error context, whatever their content.
_PRIVATE_KEYS = frozenset({
    "observations", "observation", "outcomes", "outcome", "data", "payload", "value", "values", "unit_ids", "units",
    "participants", "subjects", "covariates", "token", "secret", "password", "credential", "credentials", "api_key",
    "authorization", "approval", "protocol", "hypothesis", "rows",
})
_MAX_TEXT = 80
_MAX_ITEMS = 16


def safe_error_context(context: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a bounded, scalar-only copy of ``context`` with private keys removed."""
    if not isinstance(context, Mapping):
        return {}
    safe: dict[str, Any] = {}
    for key, value in list(context.items())[:_MAX_ITEMS]:
        name = str(key)[:_MAX_TEXT]
        if name.lower() in _PRIVATE_KEYS:
            continue
        if isinstance(value, bool) or value is None or isinstance(value, int):
            safe[name] = value
        elif isinstance(value, float):
            safe[name] = value if math.isfinite(value) else None
        elif isinstance(value, str):
            safe[name] = value[:_MAX_TEXT]
        else:
            safe[name] = type(value).__name__
    return safe


class ExperimentationError(BaseError):
    """Root of every experimentation failure."""

    error_type = BaseErrorType.RUNTIME
    default_code = "EXP-1000"
    default_severity = "medium"
    default_retryable = False
    default_category = "experimentation"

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
            "component": "experimentation",
        }
        if retryable is not None:
            kwargs["retryable"] = retryable
        super().__init__(message, **kwargs)


class ExperimentationConfigurationError(ExperimentationError):
    error_type = BaseErrorType.CONFIGURATION
    default_code = "EXP-1100"
    default_category = "experimentation.configuration"


class ExperimentationValidationError(ExperimentationError):
    """Malformed, out-of-range or non-finite caller input."""

    error_type = BaseErrorType.VALIDATION
    default_code = "EXP-1200"
    default_severity = "low"
    default_category = "experimentation.validation"


class InvalidProtocolError(ExperimentationValidationError):
    """The protocol or analysis plan is incomplete, internally inconsistent or violates a scientific rule."""

    default_code = "EXP-1210"
    default_category = "experimentation.protocol"


class UnsupportedDesignError(ExperimentationValidationError):
    """A design or statistical method that is not implemented and validated is requested; never silently substituted."""

    default_code = "EXP-1220"
    default_category = "experimentation.unsupported"


class ExperimentationStateError(ExperimentationError):
    """Invalid lifecycle transition, closed experiment or cancelled run."""

    error_type = BaseErrorType.STATE
    default_code = "EXP-1300"
    default_severity = "low"
    default_category = "experimentation.state"


class StaleRevisionError(ExperimentationStateError):
    """The caller acted on an experiment or protocol revision that is no longer current."""

    default_code = "EXP-1301"
    default_category = "experimentation.state.stale"


class ReplayError(ExperimentationStateError):
    """Idempotency key reused for a different request."""

    default_code = "EXP-1302"
    default_category = "experimentation.state.replay"


class StatisticalAssumptionError(ExperimentationError):
    """A declared or required statistical assumption does not hold, so the requested inference is not valid."""

    error_type = BaseErrorType.VALIDATION
    default_code = "EXP-1400"
    default_severity = "medium"
    default_category = "experimentation.assumption"


class ExperimentationAuthorizationError(ExperimentationError):
    """Approval is missing, stale, bound to another protocol digest, revoked or expired."""

    error_type = BaseErrorType.STATE
    default_code = "EXP-1410"
    default_severity = "high"
    default_category = "experimentation.authorization"


class ExperimentationDependencyError(ExperimentationError):
    """A required dependency is absent; the operation fails closed and is reported as unavailable."""

    error_type = BaseErrorType.DEPENDENCY
    default_code = "EXP-1500"
    default_severity = "high"
    default_category = "experimentation.dependency"


class ExperimentationBudgetError(ExperimentationError):
    """A sample, run, time, cost, compute or concurrency budget is exhausted or cannot be priced."""

    error_type = BaseErrorType.RESOURCE
    default_code = "EXP-1510"
    default_retryable = False
    default_category = "experimentation.budget"


class ExperimentationTimeoutError(ExperimentationError):
    error_type = BaseErrorType.TIMEOUT
    default_code = "EXP-1520"
    default_retryable = True
    default_category = "experimentation.timeout"


class EvidenceIntegrityError(ExperimentationError):
    """Evidence is incomplete, forged, replayed or does not match its recorded digest."""

    error_type = BaseErrorType.STATE
    default_code = "EXP-1600"
    default_severity = "high"
    default_category = "experimentation.evidence"


class ExperimentationPersistenceError(ExperimentationError):
    error_type = BaseErrorType.IO
    default_code = "EXP-1610"
    default_severity = "high"
    default_category = "experimentation.persistence"


__all__ = [
    "EvidenceIntegrityError", "ExperimentationAuthorizationError", "ExperimentationBudgetError",
    "ExperimentationConfigurationError", "ExperimentationDependencyError", "ExperimentationError",
    "ExperimentationPersistenceError", "ExperimentationStateError", "ExperimentationTimeoutError",
    "ExperimentationValidationError", "InvalidProtocolError", "ReplayError", "StaleRevisionError",
    "StatisticalAssumptionError", "UnsupportedDesignError", "safe_error_context",
]

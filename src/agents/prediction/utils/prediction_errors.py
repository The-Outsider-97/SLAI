"""Structured exception hierarchy for the SLAI Prediction subsystem.

Participates in SLAI's ``BaseError`` contract (stable code, severity, retryability, cause,
serialisation).  Context is reduced to short scalar values and data-bearing keys are dropped, so
observations, features, labels and credentials never travel inside an exception.

Honest abstention, insufficient evidence and an expired forecast are typed results, not exceptions.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from typing import Any, Mapping

from src.agents.base.utils.base_errors import BaseError, BaseErrorType

_PRIVATE_KEYS = frozenset({
    "data", "observations", "observation", "values", "value", "series", "features", "labels", "label",
    "payload", "records", "events", "state", "states", "logits", "residuals", "outcome", "outcomes",
    "token", "secret", "password", "credential", "credentials", "api_key", "authorization",
})
_MAX_TEXT = 80
_MAX_ITEMS = 16


def safe_error_context(context: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a bounded, scalar-only copy of ``context`` with data and secret keys removed."""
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


class PredictionError(BaseError):
    """Root of every Prediction failure."""

    error_type = BaseErrorType.RUNTIME
    default_code = "PRD-1000"
    default_severity = "medium"
    default_retryable = False
    default_category = "prediction"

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
            "component": "prediction",
        }
        if retryable is not None:
            kwargs["retryable"] = retryable
        super().__init__(message, **kwargs)


class PredictionConfigurationError(PredictionError):
    error_type = BaseErrorType.CONFIGURATION
    default_code = "PRD-1100"
    default_category = "prediction.configuration"


class PredictionValidationError(PredictionError):
    """Malformed, out-of-range or non-finite caller input."""

    error_type = BaseErrorType.VALIDATION
    default_code = "PRD-1200"
    default_severity = "low"
    default_category = "prediction.validation"


class UnsupportedModelError(PredictionValidationError):
    """The requested model does not exist, is not enabled or does not fit the target."""

    default_code = "PRD-1210"
    default_category = "prediction.model.unsupported"


class ModelArtifactError(PredictionError):
    """A registered model or calibration artifact is incompatible, unapproved or fails integrity."""

    error_type = BaseErrorType.VALIDATION
    default_code = "PRD-1220"
    default_severity = "high"
    default_category = "prediction.model.artifact"


class PredictionNumericalError(PredictionError):
    default_code = "PRD-1230"
    default_category = "prediction.numerical"


class PredictionBudgetError(PredictionError):
    error_type = BaseErrorType.RESOURCE
    default_code = "PRD-1300"
    default_retryable = True
    default_category = "prediction.budget"


class PredictionTimeoutError(PredictionError):
    error_type = BaseErrorType.TIMEOUT
    default_code = "PRD-1310"
    default_retryable = True
    default_category = "prediction.timeout"


class PredictionAuthorizationError(PredictionError):
    """Tenant scope or trusted authority does not permit the operation."""

    error_type = BaseErrorType.STATE
    default_code = "PRD-1400"
    default_severity = "high"
    default_category = "prediction.authorization"


class PredictionDependencyError(PredictionError):
    error_type = BaseErrorType.DEPENDENCY
    default_code = "PRD-1500"
    default_severity = "high"
    default_category = "prediction.dependency"


class PredictionPersistenceError(PredictionError):
    error_type = BaseErrorType.IO
    default_code = "PRD-1600"
    default_severity = "high"
    default_category = "prediction.persistence"


class ForecastNotFoundError(PredictionValidationError):
    default_code = "PRD-1700"
    default_category = "prediction.forecast.unknown"


class OutcomeConflictError(PredictionError):
    """An outcome replays with different content, or a correction does not follow the revision chain."""

    error_type = BaseErrorType.STATE
    default_code = "PRD-1710"
    default_category = "prediction.outcome.conflict"


__all__ = [
    "ForecastNotFoundError", "ModelArtifactError", "OutcomeConflictError", "PredictionAuthorizationError",
    "PredictionBudgetError", "PredictionConfigurationError", "PredictionDependencyError", "PredictionError",
    "PredictionNumericalError", "PredictionPersistenceError", "PredictionTimeoutError",
    "PredictionValidationError", "UnsupportedModelError", "safe_error_context",
]

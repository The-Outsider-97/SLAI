"""Structured exceptions of the SLAI Pedagogy subsystem (PED-1xxx codes).

All participate in SLAI's ``BaseError`` contract. Error context is reduced to short scalars without private keys, so
caller content, identities and credentials never travel inside an exception.
Uncertainty, insufficient evidence and an incorrect answer are ordinary results, not one of these exceptions.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any

from src.agents.base.utils.base_errors import BaseError, BaseErrorType
from src.agents.base.utils.request_validation import safe_error_context

# Keys whose values are never copied into error context, whatever their content.
_PRIVATE_KEYS = frozenset({
    "answer", "answers", "response", "responses", "learner", "learner_id", "learner_ref", "grade", "grades", "score", "feedback",
    "profile", "preferences", "prompt", "reference", "solution", "text", "payload", "token", "identity_token", "secret",
    "password", "credentials", "api_key", "authorization",
})


class PedagogyError(BaseError):
    """Root of every pedagogy failure."""

    error_type = BaseErrorType.RUNTIME
    default_code = "PED-1000"
    default_severity = "medium"
    default_retryable = False
    default_category = "pedagogy"

    def __init__(self, message: str, *, code: str | None = None, context: Mapping[str, Any] | None = None,
                 cause: BaseException | None = None, retryable: bool | None = None) -> None:
        extra: dict[str, Any] = {} if retryable is None else {"retryable": retryable}
        super().__init__(message, code=code or self.default_code, context=safe_error_context(context, _PRIVATE_KEYS), cause=cause,
                         component="pedagogy", **extra)


class PedagogyConfigurationError(PedagogyError):
    """The subsystem or agent configuration is missing, unknown or out of range."""

    error_type = BaseErrorType.CONFIGURATION
    default_code = "PED-1100"
    default_severity = "medium"
    default_category = "pedagogy.configuration"


class PedagogyValidationError(PedagogyError):
    """Malformed, oversized or non-finite caller input."""

    error_type = BaseErrorType.VALIDATION
    default_code = "PED-1200"
    default_severity = "low"
    default_category = "pedagogy.validation"


class CurriculumError(PedagogyError):
    """The competency graph has a cycle, an unknown prerequisite or no usable content."""

    error_type = BaseErrorType.VALIDATION
    default_code = "PED-1210"
    default_severity = "low"
    default_category = "pedagogy.curriculum"


class AssessmentError(PedagogyError):
    """An exercise, answer key or rubric cannot be used for assessment."""

    error_type = BaseErrorType.VALIDATION
    default_code = "PED-1220"
    default_severity = "low"
    default_category = "pedagogy.assessment"


class PedagogyStateError(PedagogyError):
    """The session is unknown, expired, closed or in another state."""

    error_type = BaseErrorType.STATE
    default_code = "PED-1300"
    default_severity = "low"
    default_category = "pedagogy.state"


class StaleRevisionError(PedagogyStateError):
    """The caller acted on a session revision that is no longer current."""

    error_type = BaseErrorType.STATE
    default_code = "PED-1301"
    default_severity = "low"
    default_category = "pedagogy.state.stale"


class ReplayError(PedagogyStateError):
    """An idempotency key was reused for a different request."""

    error_type = BaseErrorType.STATE
    default_code = "PED-1302"
    default_severity = "low"
    default_category = "pedagogy.state.replay"


class PedagogyAccessError(PedagogyError):
    """No verified identity covers this learner's records or session."""

    error_type = BaseErrorType.STATE
    default_code = "PED-1410"
    default_severity = "high"
    default_category = "pedagogy.access"


class PedagogyDependencyError(PedagogyError):
    """A required service is not bound or failed; the operation is unavailable."""

    error_type = BaseErrorType.DEPENDENCY
    default_code = "PED-1500"
    default_severity = "high"
    default_category = "pedagogy.dependency"


class PedagogyLimitError(PedagogyError):
    """A configured count, size or time budget was reached."""

    error_type = BaseErrorType.RESOURCE
    default_code = "PED-1510"
    default_severity = "medium"
    default_category = "pedagogy.limit"


class PedagogyPersistenceError(PedagogyError):
    """The protected store refused or failed the operation."""

    error_type = BaseErrorType.IO
    default_code = "PED-1610"
    default_severity = "high"
    default_category = "pedagogy.persistence"


__all__ = [
    "AssessmentError", "CurriculumError", "PedagogyAccessError", "PedagogyConfigurationError",
    "PedagogyDependencyError", "PedagogyError", "PedagogyLimitError", "PedagogyPersistenceError",
    "PedagogyStateError", "PedagogyValidationError", "ReplayError", "StaleRevisionError",
]

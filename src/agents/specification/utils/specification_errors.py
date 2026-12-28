"""Structured exceptions of the SLAI Specification subsystem (SPEC-1xxx codes).

All participate in SLAI's ``BaseError`` contract. Error context is reduced to short scalars without private keys, so
caller content, identities and credentials never travel inside an exception.
An ambiguous, conflicting or incomplete requirement is a finding in the result, not one of these exceptions.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any

from src.agents.base.utils.base_errors import BaseError, BaseErrorType
from src.agents.base.utils.request_validation import safe_error_context

# Keys whose values are never copied into error context, whatever their content.
_PRIVATE_KEYS = frozenset({
    "statement", "statements", "original", "quote", "text", "documents", "document", "content", "source", "sources",
    "requirements", "rationale", "decision", "payload", "token", "identity_token", "secret", "password", "credentials",
    "api_key", "authorization",
})


class SpecificationError(BaseError):
    """Root of every specification failure."""

    error_type = BaseErrorType.RUNTIME
    default_code = "SPEC-1000"
    default_severity = "medium"
    default_retryable = False
    default_category = "specification"

    def __init__(self, message: str, *, code: str | None = None, context: Mapping[str, Any] | None = None,
                 cause: BaseException | None = None, retryable: bool | None = None) -> None:
        extra: dict[str, Any] = {} if retryable is None else {"retryable": retryable}
        super().__init__(message, code=code or self.default_code, context=safe_error_context(context, _PRIVATE_KEYS), cause=cause,
                         component="specification", **extra)


class SpecificationConfigurationError(SpecificationError):
    """The subsystem or agent configuration is missing, unknown or out of range."""

    error_type = BaseErrorType.CONFIGURATION
    default_code = "SPEC-1100"
    default_severity = "medium"
    default_category = "specification.configuration"


class SpecificationValidationError(SpecificationError):
    """Malformed, oversized or non-finite caller input."""

    error_type = BaseErrorType.VALIDATION
    default_code = "SPEC-1200"
    default_severity = "low"
    default_category = "specification.validation"


class SpecificationStateError(SpecificationError):
    """The operation is not possible in the specification's current lifecycle state."""

    error_type = BaseErrorType.STATE
    default_code = "SPEC-1300"
    default_severity = "low"
    default_category = "specification.state"


class StaleRevisionError(SpecificationStateError):
    """The caller acted on a revision or baseline that is no longer current."""

    error_type = BaseErrorType.STATE
    default_code = "SPEC-1301"
    default_severity = "low"
    default_category = "specification.state.stale"


class ReplayError(SpecificationStateError):
    """An idempotency key was reused for a different request."""

    error_type = BaseErrorType.STATE
    default_code = "SPEC-1302"
    default_severity = "low"
    default_category = "specification.state.replay"


class TraceabilityError(SpecificationError):
    """A trace link is dangling, forbidden or would exceed the traversal limits."""

    error_type = BaseErrorType.VALIDATION
    default_code = "SPEC-1400"
    default_severity = "medium"
    default_category = "specification.traceability"


class SpecificationAuthorizationError(SpecificationError):
    """Approval or identity is missing, stale, revoked or bound to something else."""

    error_type = BaseErrorType.STATE
    default_code = "SPEC-1410"
    default_severity = "high"
    default_category = "specification.authorization"


class SpecificationDependencyError(SpecificationError):
    """A required service is not bound or failed; the operation is unavailable."""

    error_type = BaseErrorType.DEPENDENCY
    default_code = "SPEC-1500"
    default_severity = "high"
    default_category = "specification.dependency"


class SpecificationLimitError(SpecificationError):
    """A configured size, count or time limit was reached."""

    error_type = BaseErrorType.RESOURCE
    default_code = "SPEC-1510"
    default_severity = "medium"
    default_category = "specification.limit"


class SpecificationPersistenceError(SpecificationError):
    """The protected store refused or failed the operation."""

    error_type = BaseErrorType.IO
    default_code = "SPEC-1610"
    default_severity = "high"
    default_category = "specification.persistence"


__all__ = [
    "ReplayError", "SpecificationAuthorizationError", "SpecificationConfigurationError",
    "SpecificationDependencyError", "SpecificationError", "SpecificationLimitError",
    "SpecificationPersistenceError", "SpecificationStateError", "SpecificationValidationError",
    "StaleRevisionError", "TraceabilityError",
]

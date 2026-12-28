"""Structured exceptions of the SLAI Legal subsystem (LEG-1xxx codes).

All participate in SLAI's ``BaseError`` contract. Error context is reduced to short scalars without private keys, so
caller content, identities and credentials never travel inside an exception.
Unknown facts, competing interpretations and insufficient evidence are typed results, not one of these exceptions.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any

from src.agents.base.utils.base_errors import BaseError, BaseErrorType
from src.agents.base.utils.request_validation import safe_error_context

# Keys whose values are never copied into error context, whatever their content.
_PRIVATE_KEYS = frozenset({
    "facts", "fact", "text", "quote", "excerpt", "claim", "claims", "clause", "clauses", "contract", "document", "party",
    "parties", "content", "payload", "token", "identity_token", "secret", "password", "credentials", "api_key", "authorization",
})


class LegalError(BaseError):
    """Root of every legal failure."""

    error_type = BaseErrorType.RUNTIME
    default_code = "LEG-1000"
    default_severity = "medium"
    default_retryable = False
    default_category = "legal"

    def __init__(self, message: str, *, code: str | None = None, context: Mapping[str, Any] | None = None,
                 cause: BaseException | None = None, retryable: bool | None = None) -> None:
        extra: dict[str, Any] = {} if retryable is None else {"retryable": retryable}
        super().__init__(message, code=code or self.default_code, context=safe_error_context(context, _PRIVATE_KEYS), cause=cause,
                         component="legal", **extra)


class LegalConfigurationError(LegalError):
    """The subsystem or agent configuration is missing, unknown or out of range."""

    error_type = BaseErrorType.CONFIGURATION
    default_code = "LEG-1100"
    default_severity = "medium"
    default_category = "legal.configuration"


class LegalValidationError(LegalError):
    """Malformed, oversized or non-finite caller input."""

    error_type = BaseErrorType.VALIDATION
    default_code = "LEG-1200"
    default_severity = "low"
    default_category = "legal.validation"


class LegalStateError(LegalError):
    """The stored assessment is unknown, invalidated or in another state."""

    error_type = BaseErrorType.STATE
    default_code = "LEG-1300"
    default_severity = "low"
    default_category = "legal.state"


class LegalAuthorizationError(LegalError):
    """No verified identity covers this sensitive or persistent operation."""

    error_type = BaseErrorType.STATE
    default_code = "LEG-1410"
    default_severity = "high"
    default_category = "legal.authorization"


class LegalDependencyError(LegalError):
    """A required service is not bound or failed; the operation is unavailable."""

    error_type = BaseErrorType.DEPENDENCY
    default_code = "LEG-1500"
    default_severity = "high"
    default_category = "legal.dependency"


class LegalLimitError(LegalError):
    """A configured size, count, depth or time limit was reached."""

    error_type = BaseErrorType.RESOURCE
    default_code = "LEG-1510"
    default_severity = "medium"
    default_category = "legal.limit"


class LegalEvidenceIntegrityError(LegalError):
    """A source does not match the digest or identity it was supplied under."""

    error_type = BaseErrorType.STATE
    default_code = "LEG-1600"
    default_severity = "high"
    default_category = "legal.evidence"


class LegalPersistenceError(LegalError):
    """The protected store refused or failed the operation."""

    error_type = BaseErrorType.IO
    default_code = "LEG-1610"
    default_severity = "high"
    default_category = "legal.persistence"


__all__ = [
    "LegalAuthorizationError", "LegalConfigurationError", "LegalDependencyError", "LegalError",
    "LegalEvidenceIntegrityError", "LegalLimitError", "LegalPersistenceError", "LegalStateError",
    "LegalValidationError",
]

"""Structured exception hierarchy for the SLAI Negotiation subsystem.

The hierarchy participates in SLAI's ``BaseError`` contract (stable code, severity,
retryability, cause, serialisation) and only adds negotiation-specific categories.
Error context is reduced to short scalar values before it is stored, so a caller-controlled
payload, a private utility or a reservation value can never travel inside an exception.

A valid *no deal* outcome is a normal result, never one of these exceptions.
"""
from __future__ import annotations

__version__ = "2.4.0"

from typing import Any, Mapping

from src.agents.base.utils.base_errors import BaseError, BaseErrorType

# Keys whose values are never copied into error context, whatever their content.
_PRIVATE_KEYS = frozenset({
    "utility", "utilities", "reservation", "batna", "outside", "preferences", "profile", "profiles",
    "weights", "scores", "terms", "offer", "token", "secret", "password", "credential", "credentials",
    "payload", "value", "values", "hypotheses", "beliefs",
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
        if isinstance(value, bool) or value is None:
            safe[name] = value
        elif isinstance(value, int):
            safe[name] = value
        elif isinstance(value, float):
            safe[name] = value if value == value and abs(value) != float("inf") else None
        elif isinstance(value, str):
            safe[name] = value[:_MAX_TEXT]
        else:
            safe[name] = type(value).__name__
    return safe


class NegotiationError(BaseError):
    """Root of every negotiation failure."""

    error_type = BaseErrorType.RUNTIME
    default_code = "NEG-1000"
    default_severity = "medium"
    default_retryable = False
    default_category = "negotiation"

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
            "component": "negotiation",
        }
        if retryable is not None:
            kwargs["retryable"] = retryable
        super().__init__(message, **kwargs)


class NegotiationConfigurationError(NegotiationError):
    error_type = BaseErrorType.CONFIGURATION
    default_code = "NEG-1100"
    default_category = "negotiation.configuration"


class NegotiationValidationError(NegotiationError):
    """Malformed, out-of-range or non-finite caller input."""

    error_type = BaseErrorType.VALIDATION
    default_code = "NEG-1200"
    default_severity = "low"
    default_category = "negotiation.validation"


class NegotiationUtilityError(NegotiationValidationError):
    """Invalid utility model, constraint set or infeasible domain."""

    default_code = "NEG-1210"
    default_category = "negotiation.utility"


class NegotiationProtocolError(NegotiationError):
    """Invalid state transition, turn, role, membership or expired session."""

    error_type = BaseErrorType.STATE
    default_code = "NEG-1300"
    default_severity = "low"
    default_category = "negotiation.protocol"


class NegotiationStaleRevisionError(NegotiationProtocolError):
    """The caller acted on a session or offer revision that is no longer current."""

    default_code = "NEG-1301"
    default_category = "negotiation.protocol.stale"


class NegotiationReplayError(NegotiationProtocolError):
    """Duplicate event whose content conflicts with the recorded event."""

    default_code = "NEG-1302"
    default_category = "negotiation.protocol.replay"


class NegotiationAgreementError(NegotiationError):
    """Invalid agreement lifecycle step or stale agreement binding."""

    error_type = BaseErrorType.STATE
    default_code = "NEG-1400"
    default_category = "negotiation.agreement"


class NegotiationAuthorizationError(NegotiationAgreementError):
    """Approval, mandate or effect authorisation is missing, stale, revoked or denied."""

    default_code = "NEG-1410"
    default_severity = "high"
    default_category = "negotiation.authorization"


class NegotiationDependencyError(NegotiationError):
    """A required SLAI dependency is absent or unavailable; the operation fails closed."""

    error_type = BaseErrorType.DEPENDENCY
    default_code = "NEG-1500"
    default_severity = "high"
    default_category = "negotiation.dependency"


class NegotiationBudgetError(NegotiationError):
    """A search, session, message-size or rate budget was exhausted."""

    error_type = BaseErrorType.RESOURCE
    default_code = "NEG-1510"
    default_retryable = True
    default_category = "negotiation.budget"


class NegotiationTimeoutError(NegotiationError):
    error_type = BaseErrorType.TIMEOUT
    default_code = "NEG-1520"
    default_retryable = True
    default_category = "negotiation.timeout"


class NegotiationPersistenceError(NegotiationError):
    error_type = BaseErrorType.IO
    default_code = "NEG-1600"
    default_severity = "high"
    default_category = "negotiation.persistence"


__all__ = [
    "NegotiationAgreementError",
    "NegotiationAuthorizationError",
    "NegotiationBudgetError",
    "NegotiationConfigurationError",
    "NegotiationDependencyError",
    "NegotiationError",
    "NegotiationPersistenceError",
    "NegotiationProtocolError",
    "NegotiationReplayError",
    "NegotiationStaleRevisionError",
    "NegotiationTimeoutError",
    "NegotiationUtilityError",
    "NegotiationValidationError",
    "safe_error_context",
]

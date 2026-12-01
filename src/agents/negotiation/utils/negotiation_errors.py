"""Domain errors carry stable codes and omit caller-controlled values."""

from src.agents.base.utils.base_errors import BaseError, BaseErrorType


class NegotiationError(BaseError):
    error_type = BaseErrorType.VALIDATION
    default_code = "NEG-1001"
    default_category = "negotiation"

    def __init__(self, message, **kwargs):
        super().__init__(message, code=self.default_code, **kwargs)


class ProtocolError(NegotiationError):
    error_type = BaseErrorType.STATE
    default_code = "NEG-1002"


class NegotiationUnavailable(NegotiationError):
    error_type = BaseErrorType.DEPENDENCY
    default_code = "NEG-1003"

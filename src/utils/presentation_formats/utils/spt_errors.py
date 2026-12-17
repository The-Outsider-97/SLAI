"""Stable exception taxonomy for the SPT format."""

class SPTError(Exception):
    code = "spt.error"

    def __init__(self, message="SPT operation failed", *, path=None, context=None):
        super().__init__(message)
        self.path = path
        self.context = dict(context or {})


class ValidationError(SPTError):
    code = "spt.validation"


class SchemaError(ValidationError):
    code = "spt.schema"


class ReferenceError(ValidationError):
    code = "spt.reference"


class IntegrityError(SPTError):
    code = "spt.integrity"


class SecurityError(SPTError):
    code = "spt.security"


class ResourceLimitError(SecurityError):
    code = "spt.resource_limit"


class UnsupportedFeatureError(SPTError):
    code = "spt.unsupported"


class ConflictError(SPTError):
    code = "spt.conflict"


class ReadOnlyDocumentError(SPTError):
    code = "spt.read_only"


class ConversionLossError(SPTError):
    code = "spt.conversion_loss"


_BY_CODE = {c.code: c for c in (SPTError, ValidationError, SchemaError, ReferenceError,
             IntegrityError, SecurityError, ResourceLimitError, UnsupportedFeatureError,
             ConflictError, ReadOnlyDocumentError, ConversionLossError)}


def error_for_code(code):
    return _BY_CODE.get(code, SPTError)

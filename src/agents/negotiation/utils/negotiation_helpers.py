import math
from .negotiation_errors import NegotiationError


def number(value, lower=0.0, upper=1.0):
    if type(value) not in (int, float) or not lower <= value <= upper or not math.isfinite(value):
        raise NegotiationError("Expected finite number within domain bounds")
    return float(value)


def integer(value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise NegotiationError("Integer limit outside permitted range")
    return value


def identifier(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 80 or not value.isprintable():
        raise NegotiationError("Invalid domain identifier")
    return value


def fields(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() <= set(required) | set(
        optional
    ):
        raise NegotiationError("Missing or unsupported field")
    return obj


def sequence(value, minimum, maximum):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise NegotiationError("Invalid domain list size")
    return value

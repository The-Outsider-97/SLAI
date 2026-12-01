"""Analytical references for disclosed models only."""

from math import fsum, log
from ..utils.negotiation_helpers import number
from ..utils.negotiation_errors import NegotiationError


def nash_score(utilities, disagreement):
    gains = [u - d for u, d in zip(utilities, disagreement, strict=True)]
    if not gains or min(gains) < 0:
        return None
    if min(gains) == 0:
        return (0, 0.0)
    return (1, fsum(map(log, gains)))


def rubinstein(first_discount, second_discount):
    a, b = number(first_discount), number(second_discount)
    if not 0 < a < 1 or not 0 < b < 1:
        raise NegotiationError("Stationary infinite-horizon fixture needs strict discounts")
    first = (1 - b) / ((1 - b) + b * (1 - a))
    return first, 1 - first

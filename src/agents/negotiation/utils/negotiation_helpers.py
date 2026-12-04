"""Domain helpers shared by the Negotiation agent and its subsystem.

Only functions that are genuinely repeated across negotiation modules live here:
strict scalar/field validation, canonical offer encoding and digests, semantic term
comparison, deterministic bounded iteration over large finite domains and safe
projections.  Generic redaction is delegated to ``src.agents.base.utils.base_helpers``
and the wire-level identifier grammar to ``src.communication.communication_types``.
This module imports no other negotiation module except the error taxonomy.
"""
from __future__ import annotations

__version__ = "2.4.0"

import hashlib
import json
import math
import secrets

from collections.abc import Iterable, Iterator, Mapping, Sequence
from random import Random
from typing import Any

from src.agents.base.utils.base_helpers import redact_mapping
from src.communication.communication_types import identifier as _wire_identifier

from .negotiation_errors import NegotiationValidationError

#: Numeric tolerance for utilities, probabilities and weight sums.
EPSILON = 1e-9
#: Decimal places used to canonicalise grid values of numeric issues.
VALUE_DECIMALS = 12

PRIVATE_KEYS = (
    "utility", "utilities", "reservation", "batna", "outside", "preferences", "profile", "profiles",
    "weights", "scores", "beliefs", "hypotheses", "password", "secret", "token", "access_token",
    "api_key", "authorization", "credentials", "private_key", "chain_of_thought",
)


# --------------------------------------------------------------------------- scalar validation
def number(value: Any, lower: float, upper: float, name: str = "value") -> float:
    """Return ``value`` as a finite float inside ``[lower, upper]``; bool is rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NegotiationValidationError("Expected a number", context={"field": name})
    result = float(value)
    if not math.isfinite(result) or result < lower or result > upper:
        raise NegotiationValidationError("Number is not finite or outside its permitted range", context={"field": name})
    return result


def integer(value: Any, lower: int, upper: int, name: str = "value") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < lower or value > upper:
        raise NegotiationValidationError("Integer outside its permitted range", context={"field": name})
    return value


def boolean(value: Any, name: str = "value") -> bool:
    if not isinstance(value, bool):
        raise NegotiationValidationError("Expected a boolean", context={"field": name})
    return value


def probability(value: Any, name: str = "probability") -> float:
    return number(value, 0.0, 1.0, name)


def utility_value(value: Any, name: str = "utility") -> float:
    """Finite utility in ``[0, 1]``; values within ``EPSILON`` of the bounds are clamped."""
    result = number(value, -EPSILON, 1.0 + EPSILON, name)
    return min(1.0, max(0.0, result))


def identifier(value: Any, name: str = "identifier") -> str:
    """Identifier that is also valid on the communication wire (``slai.communication.v1``)."""
    if not isinstance(value, str):
        raise NegotiationValidationError("Expected an identifier string", context={"field": name})
    try:
        return _wire_identifier(value)
    except ValueError as exc:
        raise NegotiationValidationError("Invalid identifier", context={"field": name}, cause=exc) from exc


def one_of(value: Any, allowed: Iterable[str], name: str = "value") -> str:
    options = tuple(allowed)
    if not isinstance(value, str) or value not in options:
        raise NegotiationValidationError("Unsupported option", context={"field": name})
    return value


def fields(obj: Any, required: Iterable[str] = (), optional: Iterable[str] = (), name: str = "object") -> Mapping[str, Any]:
    """Strict mapping check: all ``required`` keys present, no key outside ``required | optional``."""
    need, may = set(required), set(optional)
    if not isinstance(obj, Mapping) or not all(isinstance(k, str) for k in obj):
        raise NegotiationValidationError("Expected an object with string keys", context={"field": name})
    keys = set(obj)
    if not need <= keys or not keys <= (need | may):
        raise NegotiationValidationError("Missing or unsupported field", context={"field": name, "unexpected": len(keys - need - may), "missing": len(need - keys)})
    return obj


def sequence(value: Any, minimum: int, maximum: int, name: str = "list") -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or not minimum <= len(value) <= maximum:
        raise NegotiationValidationError("List has an invalid size", context={"field": name, "minimum": minimum, "maximum": maximum})
    return list(value)


# --------------------------------------------------------------------------- canonical encoding
def canonical_json(value: Any) -> bytes:
    """Strict canonical JSON (sorted keys, no NaN/Infinity, ASCII) used for exact digests."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise NegotiationValidationError("Value cannot be canonically encoded", cause=exc) from exc


def digest(value: Any) -> str:
    """Full SHA-256 hex digest of the canonical encoding of ``value``."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def new_id(prefix: str = "neg") -> str:
    """Unguessable identifier valid on the communication wire."""
    return f"{prefix}-{secrets.token_urlsafe(18)}"


# --------------------------------------------------------------------------- terms
def normalize_value(value: Any) -> Any:
    """Canonical form of one issue value: grid floats are rounded, ints and strings are unchanged."""
    if isinstance(value, bool):
        raise NegotiationValidationError("Boolean is not a valid issue value")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise NegotiationValidationError("Issue value must be finite")
        return round(value, VALUE_DECIMALS)
    return value


def same_value(left: Any, right: Any) -> bool:
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    return normalize_value(float(left)) == normalize_value(float(right))


def terms_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Semantic equality of two (possibly partial) offers over the same issue names."""
    return left.keys() == right.keys() and all(same_value(left[k], right[k]) for k in left)


def terms_key(terms: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple((k, normalize_value(terms[k])) for k in sorted(terms))


def terms_projection(terms: Mapping[str, Any]) -> dict[str, Any]:
    """JSON-safe, canonical copy of a term mapping."""
    return {k: normalize_value(terms[k]) for k in sorted(terms)}


# --------------------------------------------------------------------------- bounded iteration
def decode_index(index: int, sizes: Sequence[int]) -> list[int]:
    """Mixed-radix decoding of ``index`` (arbitrary precision) into one value index per issue."""
    positions: list[int] = []
    for size in sizes:
        index, offset = divmod(index, size)
        positions.append(offset)
    return positions


def bounded_indices(total: int, cap: int, seed: int) -> Iterator[int]:
    """Yield at most ``cap`` distinct indices of ``range(total)``.

    Exhaustive and ordered when ``total <= cap``; otherwise a deterministic, seeded sample without
    replacement (virtual Fisher-Yates) that never materialises ``range(total)``, so it is safe for
    domains far larger than ``sys.maxsize``.
    """
    if total <= 0 or cap <= 0:
        return
    if total <= cap:
        yield from range(total)
        return
    rng = Random(seed)
    swapped: dict[int, int] = {}
    for position in range(cap):
        pick = rng.randrange(position, total)
        chosen = swapped.get(pick, pick)
        swapped[pick] = swapped.get(position, position)
        yield chosen


def log_sum_exp(values: Sequence[float]) -> float:
    peak = max(values)
    if peak == float("-inf"):
        return peak
    return peak + math.log(math.fsum(math.exp(v - peak) for v in values))


# --------------------------------------------------------------------------- projections
def redact_private(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Redact private negotiation keys (and generic secrets) before logging or publication."""
    return redact_mapping(mapping, secret_keys=PRIVATE_KEYS)


def project(mapping: Mapping[str, Any], allowed: Iterable[str]) -> dict[str, Any]:
    """Copy only ``allowed`` keys; used for public, bounded summaries."""
    keep = set(allowed)
    return {k: v for k, v in mapping.items() if k in keep}


__all__ = [
    "EPSILON", "PRIVATE_KEYS", "VALUE_DECIMALS", "boolean", "bounded_indices", "canonical_json", "decode_index",
    "digest", "fields", "identifier", "integer", "log_sum_exp", "new_id", "normalize_value", "number", "one_of",
    "probability", "project", "redact_private", "same_value", "sequence", "terms_equal", "terms_key",
    "terms_projection", "utility_value",
]

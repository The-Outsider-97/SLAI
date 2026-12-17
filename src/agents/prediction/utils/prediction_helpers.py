"""Small validation and formatting helpers shared by several Prediction modules.

Dependency-light: NumPy, the SLAI fingerprint and the Communication identifier rule.  No engine
imports and no mutable state.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

import numpy as np

from src.agents.base.utils.base_helpers import stable_fingerprint
from src.communication.communication_types import identifier as _wire_identifier

from .prediction_errors import PredictionValidationError

MAX_MAGNITUDE = 1e15
_MAX_EPOCH = 4_102_444_800.0 * 2  # year 2200
_MAX_TEXT = 64


def number(value: Any, name: str, lower: float = -MAX_MAGNITUDE, upper: float = MAX_MAGNITUDE) -> float:
    """``value`` as a finite float inside ``[lower, upper]``; bool is rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise PredictionValidationError("Expected a number", context={"field": name})
    result = float(value)
    if not math.isfinite(result) or result < lower or result > upper:
        raise PredictionValidationError("Number is not finite or outside its permitted range", context={"field": name})
    return result


def integer(value: Any, name: str, lower: int, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not lower <= value <= upper:
        raise PredictionValidationError("Integer outside its permitted range", context={"field": name})
    return int(value)


def boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise PredictionValidationError("Expected a boolean", context={"field": name})
    return value


def identifier(value: Any, name: str = "identifier") -> str:
    if not isinstance(value, str):
        raise PredictionValidationError("Expected an identifier string", context={"field": name})
    try:
        return _wire_identifier(value)
    except ValueError as exc:
        raise PredictionValidationError("Invalid identifier", context={"field": name}, cause=exc) from exc


def text(value: Any, name: str, maximum: int = _MAX_TEXT) -> str:
    if not isinstance(value, str) or not 0 < len(value) <= maximum or not value.isprintable():
        raise PredictionValidationError("Expected short printable text", context={"field": name})
    return value


def one_of(value: Any, allowed: Iterable[str], name: str) -> str:
    if not isinstance(value, str) or value not in tuple(allowed):
        raise PredictionValidationError("Unsupported option", context={"field": name})
    return value


def fields(obj: Any, required: Iterable[str] = (), optional: Iterable[str] = (), name: str = "object") -> Mapping[str, Any]:
    """Strict mapping check: all ``required`` keys present and no key outside ``required | optional``."""
    need, may = set(required), set(optional)
    if not isinstance(obj, Mapping) or not all(isinstance(k, str) for k in obj):
        raise PredictionValidationError("Expected an object with string keys", context={"field": name})
    keys = set(obj)
    if not need <= keys or not keys <= (need | may):
        raise PredictionValidationError("Missing or unsupported field", context={"field": name, "unexpected": len(keys - need - may), "missing": len(need - keys)})
    return obj


def sequence(value: Any, name: str, maximum: int, minimum: int = 0) -> list[Any]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or not minimum <= len(value) <= maximum:
        raise PredictionValidationError("Expected a bounded list", context={"field": name, "minimum": minimum, "maximum": maximum})
    return list(value)


def vector(value: Any, size: int | None, name: str, *, maximum: int = 256) -> np.ndarray:
    items = sequence(value, name, maximum if size is None else size, 1)
    if size is not None and len(items) != size:
        raise PredictionValidationError("Vector has the wrong dimension", context={"field": name, "expected": size})
    return np.asarray([number(item, name) for item in items], dtype=float)


def matrix(value: Any, rows: int | None, cols: int | None, name: str, *, max_size: int = 64) -> np.ndarray:
    outer = sequence(value, name, max_size if rows is None else rows, 1)
    if rows is not None and len(outer) != rows:
        raise PredictionValidationError("Matrix has the wrong number of rows", context={"field": name})
    width, data = cols, []
    for row in outer:
        items = sequence(row, name, max_size if width is None else width, 1)
        width = len(items) if width is None else width
        if len(items) != width:
            raise PredictionValidationError("Matrix rows must have equal, expected length", context={"field": name})
        data.append([number(item, name) for item in items])
    return np.asarray(data, dtype=float)


def covariance(value: Any, size: int, name: str, *, definite: bool = False, tolerance: float = 1e-9) -> np.ndarray:
    """Symmetric positive (semi-)definite matrix; asymmetry or negative curvature is rejected, never repaired."""
    m = matrix(value, size, size, name)
    scale = max(1.0, float(np.max(np.abs(m))))
    if float(np.max(np.abs(m - m.T))) > tolerance * scale:
        raise PredictionValidationError("Matrix must be symmetric", context={"field": name})
    low = float(np.linalg.eigvalsh((m + m.T) / 2.0)[0])
    if (definite and low <= tolerance * scale) or low < -tolerance * scale:
        raise PredictionValidationError("Covariance is not positive " + ("definite" if definite else "semidefinite"), context={"field": name})
    return (m + m.T) / 2.0


def probability_rows(value: Any, rows: int, cols: int, name: str) -> np.ndarray:
    """A row-stochastic matrix; rows must already sum to one (no silent renormalisation)."""
    m = matrix(value, rows, cols, name)
    if np.any(m < 0.0) or np.any(np.abs(m.sum(axis=1) - 1.0) > 1e-9):
        raise PredictionValidationError("Probabilities must be non-negative and sum to one", context={"field": name})
    return m


def timestamp(value: Any, name: str) -> float:
    """Epoch seconds from a number or an ISO-8601 string that names its time zone."""
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00") if value.endswith("Z") else value)
        except ValueError as exc:
            raise PredictionValidationError("Timestamp is not ISO-8601", context={"field": name}, cause=exc) from exc
        if parsed.tzinfo is None:
            raise PredictionValidationError("Timestamp must include a time zone", context={"field": name})
        value = parsed.timestamp()
    return number(value, name, -_MAX_EPOCH, _MAX_EPOCH)


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def digest(value: Any) -> str:
    return stable_fingerprint(value, length=64)


def finite_list(array: np.ndarray) -> list[float]:
    """A JSON-safe float list; a non-finite entry is a numerical failure, not data."""
    values = np.asarray(array, dtype=float)
    if not np.all(np.isfinite(values)):
        raise PredictionValidationError("A computation produced a non-finite value; inputs are out of numerical range")
    return [float(x) for x in values.tolist()]


__all__ = [
    "MAX_MAGNITUDE", "boolean", "covariance", "digest", "fields", "finite_list", "identifier", "integer", "iso",
    "matrix", "number", "one_of", "probability_rows", "sequence", "text", "timestamp", "vector",
]

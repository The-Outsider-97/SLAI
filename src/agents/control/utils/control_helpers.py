"""Validation and numerical glue repeated across Control modules.

Generic concerns are delegated: identifier grammar to ``communication_types``, fingerprints to
``base_helpers``.  Nothing here computes a control law.  Units are compared as exact strings; there is
no implicit unit conversion anywhere in the subsystem.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from src.agents.base.utils.base_helpers import stable_fingerprint
from src.communication.communication_types import identifier as _wire_identifier

from .control_errors import ControlValidationError

#: absolute magnitude above which a caller-supplied number is rejected as implausible
MAX_MAGNITUDE = 1e12
_MAX_UNIT_LENGTH = 32


def number(value: Any, name: str, lower: float = -MAX_MAGNITUDE, upper: float = MAX_MAGNITUDE) -> float:
    """``value`` as a finite float inside ``[lower, upper]``; bool is rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ControlValidationError("Expected a number", context={"field": name})
    result = float(value)
    if not math.isfinite(result) or result < lower or result > upper:
        raise ControlValidationError("Number is not finite or outside its permitted range", context={"field": name})
    return result


def integer(value: Any, name: str, lower: int, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not lower <= value <= upper:
        raise ControlValidationError("Integer outside its permitted range", context={"field": name})
    return int(value)


def boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ControlValidationError("Expected a boolean", context={"field": name})
    return value


def identifier(value: Any, name: str = "identifier") -> str:
    if not isinstance(value, str):
        raise ControlValidationError("Expected an identifier string", context={"field": name})
    try:
        return _wire_identifier(value)
    except ValueError as exc:
        raise ControlValidationError("Invalid identifier", context={"field": name}, cause=exc) from exc


def one_of(value: Any, allowed: Iterable[str], name: str) -> str:
    if not isinstance(value, str) or value not in tuple(allowed):
        raise ControlValidationError("Unsupported option", context={"field": name})
    return value


def fields(obj: Any, required: Iterable[str] = (), optional: Iterable[str] = (), name: str = "object") -> Mapping[str, Any]:
    """Strict mapping check: all ``required`` keys present and no key outside ``required | optional``."""
    need, may = set(required), set(optional)
    if not isinstance(obj, Mapping) or not all(isinstance(k, str) for k in obj):
        raise ControlValidationError("Expected an object with string keys", context={"field": name})
    keys = set(obj)
    if not need <= keys or not keys <= (need | may):
        raise ControlValidationError("Missing or unsupported field", context={"field": name, "unexpected": len(keys - need - may), "missing": len(need - keys)})
    return obj


def _sequence(value: Any, name: str, maximum: int) -> list[Any]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        raise ControlValidationError("Expected a bounded list", context={"field": name, "maximum": maximum})
    return list(value)


def vector(value: Any, size: int, name: str, *, allow_missing: bool = False, allow_none_as: float | None = None) -> np.ndarray:
    """A finite 1-D float array of length ``size``.

    ``allow_missing`` turns ``None`` entries into NaN (a missing measurement channel);
    ``allow_none_as`` turns ``None`` entries into the given bound (for example ``-inf``).
    """
    items = _sequence(value, name, size)
    if len(items) != size:
        raise ControlValidationError("Vector has the wrong dimension", context={"field": name, "expected": size, "received": len(items)})
    out = np.empty(size, dtype=float)
    for i, item in enumerate(items):
        if item is None and allow_missing:
            out[i] = np.nan
        elif item is None and allow_none_as is not None:
            out[i] = allow_none_as
        else:
            out[i] = number(item, name)
    return out


def matrix(value: Any, rows: int | None, cols: int | None, name: str, *, max_size: int = 256) -> np.ndarray:
    """A finite 2-D float array; ``None`` for a dimension accepts any size up to ``max_size``."""
    outer = _sequence(value, name, max_size if rows is None else rows)
    if not outer or (rows is not None and len(outer) != rows):
        raise ControlValidationError("Matrix has the wrong number of rows", context={"field": name})
    width = cols
    data: list[list[float]] = []
    for row in outer:
        items = _sequence(row, name, max_size if width is None else width)
        width = len(items) if width is None else width
        if not items or len(items) != width:
            raise ControlValidationError("Matrix rows must have equal, expected length", context={"field": name})
        data.append([number(item, name) for item in items])
    return np.asarray(data, dtype=float)


def symmetric(value: Any, size: int, name: str, *, definite: bool, tolerance: float) -> np.ndarray:
    """Symmetric positive (semi-)definite matrix; asymmetry or negative curvature is rejected, never repaired."""
    m = matrix(value, size, size, name)
    scale = max(1.0, float(np.max(np.abs(m))))
    if float(np.max(np.abs(m - m.T))) > tolerance * scale:
        raise ControlValidationError("Matrix must be symmetric", context={"field": name})
    low = float(np.linalg.eigvalsh((m + m.T) / 2.0)[0])
    if (definite and low <= tolerance * scale) or (not definite and low < -tolerance * scale):
        raise ControlValidationError("Matrix is not positive " + ("definite" if definite else "semidefinite"), context={"field": name})
    return (m + m.T) / 2.0


def units(value: Any, size: int, name: str) -> tuple[str, ...]:
    items = _sequence(value, name, size)
    if len(items) != size or not all(isinstance(u, str) and 0 < len(u) <= _MAX_UNIT_LENGTH for u in items):
        raise ControlValidationError("Units must name every channel", context={"field": name, "expected": size})
    return tuple(items)


def frozen(array: np.ndarray) -> np.ndarray:
    """Read-only copy, so a validated model cannot be mutated after validation."""
    copy = np.array(array, dtype=float)
    copy.setflags(write=False)
    return copy


def bounds_list(array: np.ndarray) -> list[float | None]:
    """JSON-safe representation of a bound vector (infinite entries become ``None``)."""
    return [float(x) if math.isfinite(x) else None for x in array]


def to_list(array: np.ndarray | None) -> list[Any] | None:
    if array is None:
        return None
    return [None if isinstance(x, float) and math.isnan(x) else x for x in np.asarray(array, dtype=float).tolist()]


def digest(value: Any) -> str:
    return stable_fingerprint(value, length=64)


__all__ = [
    "MAX_MAGNITUDE", "boolean", "bounds_list", "digest", "fields", "frozen", "identifier", "integer", "matrix",
    "number", "one_of", "symmetric", "to_list", "units", "vector",
]

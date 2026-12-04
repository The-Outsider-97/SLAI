"""Domain helpers shared by the Experimentation agent and its subsystem.

Only functions that are genuinely repeated across experimentation modules live here: strict scalar and field
validation, canonical encoding and exact digests, unit normalisation, revision checks, finite-sample extraction,
seed/stream derivation and small report helpers.  Generic redaction comes from ``src.agents.base.utils.base_helpers``,
the wire-level identifier grammar from ``src.communication.communication_types`` and explicit RNG construction from
the Simulation helpers.  This module imports no other experimentation module except the error taxonomy.

Digests deliberately do **not** use ``base_helpers.stable_fingerprint``: that helper serialises through
``to_json_safe`` which silently truncates collections above 50 items and strings above 2048 characters, so two
different datasets would share a fingerprint.  Integrity digests here are exact SHA-256 over strict canonical JSON.
"""
from __future__ import annotations

__version__ = "2.5.0"

import hashlib
import json
import math
import platform
import secrets
import sys

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from src.agents.base.utils.base_helpers import redact_mapping
from src.agents.simulation.utils.simulation_helpers import make_rng
from src.communication.communication_types import identifier as _wire_identifier

from .experimentation_errors import ExperimentationDependencyError, ExperimentationValidationError, StaleRevisionError

PRIVATE_KEYS = (
    "observations", "outcomes", "rows", "covariates", "participants", "subjects", "password", "secret", "token",
    "access_token", "api_key", "authorization", "credentials", "private_key", "chain_of_thought",
)
MAX_DEPTH = 12


# --------------------------------------------------------------------------- scalar validation
def number(value: Any, lower: float, upper: float, name: str = "value") -> float:
    """Return ``value`` as a finite float inside ``[lower, upper]``; bool is rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ExperimentationValidationError("Expected a number", context={"field": name})
    result = float(value)
    if not math.isfinite(result) or result < lower or result > upper:
        raise ExperimentationValidationError("Number is not finite or outside its permitted range", context={"field": name})
    return result


def integer(value: Any, lower: int, upper: int, name: str = "value") -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < lower or value > upper:
        raise ExperimentationValidationError("Integer outside its permitted range", context={"field": name})
    return int(value)


def boolean(value: Any, name: str = "value") -> bool:
    if not isinstance(value, bool):
        raise ExperimentationValidationError("Expected a boolean", context={"field": name})
    return value


def text(value: Any, name: str = "text", maximum: int = 512, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > maximum or (not allow_empty and not value.strip()):
        raise ExperimentationValidationError("Expected a bounded non-empty string", context={"field": name, "maximum": maximum})
    return value


def identifier(value: Any, name: str = "identifier") -> str:
    """Identifier that is also valid on the communication wire (``slai.communication.v1``)."""
    if not isinstance(value, str):
        raise ExperimentationValidationError("Expected an identifier string", context={"field": name})
    try:
        return _wire_identifier(value)
    except ValueError as exc:
        raise ExperimentationValidationError("Invalid identifier", context={"field": name}, cause=exc) from exc


def one_of(value: Any, allowed: Iterable[str], name: str = "value") -> str:
    options = tuple(allowed)
    if not isinstance(value, str) or value not in options:
        raise ExperimentationValidationError("Unsupported option", context={"field": name})
    return value


def fields(obj: Any, required: Iterable[str] = (), optional: Iterable[str] = (), name: str = "object") -> Mapping[str, Any]:
    """Strict mapping check: all ``required`` keys present, no key outside ``required | optional``."""
    need, may = set(required), set(optional)
    if not isinstance(obj, Mapping) or not all(isinstance(k, str) for k in obj):
        raise ExperimentationValidationError("Expected an object with string keys", context={"field": name})
    keys = set(obj)
    if not need <= keys or not keys <= (need | may):
        raise ExperimentationValidationError(
            "Missing or unsupported field", context={"field": name, "unexpected": len(keys - need - may), "missing": len(need - keys)}
        )
    return obj


def sequence(value: Any, minimum: int, maximum: int, name: str = "list") -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or not minimum <= len(value) <= maximum:
        raise ExperimentationValidationError("List has an invalid size", context={"field": name, "minimum": minimum, "maximum": maximum})
    return list(value)


def finite_values(values: Any, name: str = "values", *, minimum: int = 1, maximum: int = 10_000_000) -> list[float]:
    """Finite floats from a sequence; NaN/Inf/bool/non-numeric entries are rejected, never dropped silently."""
    items = sequence(values, minimum, maximum, name)
    out: list[float] = []
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)) or not math.isfinite(float(item)):
            raise ExperimentationValidationError("Values must be finite numbers", context={"field": name})
        out.append(float(item))
    return out


# --------------------------------------------------------------------------- canonical encoding
def _check_json(value: Any, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise ExperimentationValidationError("Value nesting exceeds the limit")
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, (int, np.integer)):
        return
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ExperimentationValidationError("Non-finite number cannot be canonically encoded")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ExperimentationValidationError("Mapping keys must be strings")
            _check_json(item, depth + 1)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_json(item, depth + 1)
        return
    raise ExperimentationValidationError("Value is not JSON-encodable", context={"type": type(value).__name__})


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def canonical_json(value: Any) -> bytes:
    """Strict canonical JSON (sorted keys, no NaN/Infinity, ASCII) used for exact digests."""
    _check_json(value)
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def digest(value: Any) -> str:
    """Full SHA-256 hex digest of the canonical encoding of ``value``."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def new_id(prefix: str = "exp") -> str:
    """Unguessable identifier valid on the communication wire."""
    return f"{prefix}-{secrets.token_urlsafe(18)}"


def json_safe(value: Any) -> Any:
    """Plain-JSON copy of a result (numpy scalars converted; non-finite floats become ``None``)."""
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if hasattr(value, "value") and isinstance(getattr(value, "value"), (str, int)):
        return value.value  # Enum
    return str(value)[:200]


# --------------------------------------------------------------------------- units
_UNITS: dict[str, tuple[str, float]] = {
    "1": ("dimensionless", 1.0), "ratio": ("dimensionless", 1.0), "proportion": ("dimensionless", 1.0),
    "fraction": ("dimensionless", 1.0), "%": ("dimensionless", 0.01), "percent": ("dimensionless", 0.01),
    "ns": ("time", 1e-9), "us": ("time", 1e-6), "ms": ("time", 1e-3), "s": ("time", 1.0), "sec": ("time", 1.0),
    "min": ("time", 60.0), "h": ("time", 3600.0),
    "count": ("count", 1.0), "tokens": ("tokens", 1.0), "usd": ("currency:usd", 1.0), "eur": ("currency:eur", 1.0),
}


def normalize_unit(unit: Any) -> tuple[str, float]:
    """``(dimension, factor to canonical unit)``. Unknown units are opaque dimensions: comparable only by identical name."""
    label = text(unit, "unit", 32).strip().lower()
    if label in _UNITS:
        return _UNITS[label]
    if not all(ch.isalnum() or ch in "_./^-" for ch in label):
        raise ExperimentationValidationError("Invalid unit label", context={"field": "unit"})
    return (f"opaque:{label}", 1.0)


def convert(value: float, unit: str) -> float:
    return float(value) * normalize_unit(unit)[1]


def same_dimension(left: str, right: str) -> bool:
    return normalize_unit(left)[0] == normalize_unit(right)[0]


# --------------------------------------------------------------------------- revisions and identity
def check_revision(expected: Any, actual: int, name: str = "revision") -> None:
    if isinstance(expected, bool) or not isinstance(expected, int) or expected != actual:
        raise StaleRevisionError("Caller acted on a stale revision", context={"field": name, "actual": actual})


def derive_seed(root: int, *labels: Any) -> int:
    """Independent, reproducible 64-bit stream seed for ``(root, labels...)``; never touches a global RNG."""
    material = canonical_json([int(root), [str(label) for label in labels]])
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def stream(root: int, *labels: Any) -> np.random.Generator:
    """Owned NumPy Generator for the scope ``labels`` (Simulation's ``make_rng``; no global state)."""
    return make_rng(derive_seed(root, *labels))[0]


def uniform_from_hash(root: int, *labels: Any) -> float:
    """Stable uniform in [0, 1) from ``(root, labels)``: independent of the order or number of other units."""
    return (derive_seed(root, *labels) >> 11) / float(1 << 53)


def environment_info() -> dict[str, str]:
    info = {"python": sys.version.split()[0], "platform": platform.system(), "machine": platform.machine(), "numpy": np.__version__}
    try:
        import scipy  # type: ignore

        info["scipy"] = scipy.__version__
    except Exception:  # pragma: no cover - optional
        info["scipy"] = "unavailable"
    return info


def scipy_stats() -> Any:
    """``scipy.stats`` or a typed dependency error: exact t / noncentral-t / exact-test mathematics is never approximated silently."""
    try:
        import scipy.stats as stats  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise ExperimentationDependencyError("scipy.stats is required for exact inference and power computation", cause=exc) from exc
    return stats


# --------------------------------------------------------------------------- projections and reporting
def redact_private(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Redact private experimentation keys (and generic secrets) before logging or publication."""
    return redact_mapping(mapping, secret_keys=PRIVATE_KEYS)


def project(mapping: Mapping[str, Any], allowed: Iterable[str]) -> dict[str, Any]:
    keep = set(allowed)
    return {k: v for k, v in mapping.items() if k in keep}


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return "n/a" if not math.isfinite(value) else f"{value:.{digits}g}"
    return str(value)


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(fmt(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


__all__ = [
    "MAX_DEPTH", "PRIVATE_KEYS", "boolean", "canonical_json", "check_revision", "convert", "derive_seed", "digest",
    "environment_info", "fields", "finite_values", "fmt", "identifier", "integer", "json_safe", "markdown_table",
    "new_id", "normalize_unit", "number", "one_of", "project", "redact_private", "same_dimension", "scipy_stats", "sequence", "stream",
    "text", "uniform_from_hash",
]

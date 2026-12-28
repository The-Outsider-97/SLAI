"""Domain helpers shared by the Specification agent and subsystem.

Generic checks, digests and identifiers come from ``src.agents.base.utils.request_validation``; this module binds them to
the subsystem's validation error and adds only what several specification modules need: stable numbered ids, whole-word term
matching, unit reduction through STEM and findings.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Any, Optional

from src.agents.base.utils.request_validation import RequestValidator, canonical_json, digest, new_id, text_digest
from src.utils.normative_text import EXTRA_UNITS

from .specification_errors import SpecificationValidationError

check = RequestValidator(SpecificationValidationError)

SEVERITIES = ("info", "minor", "major", "blocking")
_NUMBERED = re.compile(r"^([A-Z]+)-(\d+)$")


def next_id(prefix: str, used: Iterable[str]) -> str:
    """``REQ-0001`` style id above every id in ``used``; an id is never reused, also not after a removal."""
    highest = 0
    for item in used:
        m = _NUMBERED.match(item)
        if m and m.group(1) == prefix:
            highest = max(highest, int(m.group(2)))
    return f"{prefix}-{highest + 1:04d}"


def finding(code: str, severity: str, message: str, *, subject: Optional[str] = None, method: str = "rule", definitive: bool = False,
            evidence: Optional[Mapping[str, Any]] = None, question: Optional[str] = None, related: Iterable[str] = ()) -> dict[str, Any]:
    """One typed finding. Rule-based wording findings are review aids, so ``definitive`` is false unless proven."""
    out: dict[str, Any] = {"code": code, "severity": severity, "message": message, "subject": subject, "related": sorted(related),
                           "method": method, "definitive": definitive, "evidence": dict(evidence or {}), "question": question}
    out["id"] = "FND-" + digest([code, subject, out["related"], out["evidence"]])[:16]
    return out


@lru_cache(maxsize=512)
def term_pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile(r"(?<![\w\-])(?:" + "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in ordered) + r")(?![\w\-])", re.I)


@lru_cache(maxsize=1)
def _units() -> Any:
    from src.agents.stem.units.unit_system import UnitSystem

    return UnitSystem()


@lru_cache(maxsize=1024)
def unit_scale(unit: str) -> tuple[str, float, float]:
    """``(dimension, scale, offset)`` to the base unit. Units STEM does not know form their own dimension, never a guess."""
    if unit in EXTRA_UNITS:
        dimension, scale = EXTRA_UNITS[unit]
        return ("T", scale, 0.0) if dimension == "time" else (dimension, scale, 0.0)
    try:
        resolved = _units().resolve(unit)
    except Exception:                       # STEM raises its own error types for unknown symbols
        return f"unit:{unit}", 1.0, 0.0
    zero = float(_units().to_base(0.0, unit))
    return str(resolved.dimension), float(_units().to_base(1.0, unit)) - zero, zero


def to_base(value: float, unit: Optional[str]) -> tuple[str, float]:
    """``(dimension, value in base unit)``; a number without a unit is dimensionless."""
    if unit is None:
        return "1", value
    dimension, scale, offset = unit_scale(unit)
    return dimension, value * scale + offset


def bounds(measure: Any) -> Optional[tuple[str, float, float, bool, bool]]:
    """``(dimension, low, high, low_open, high_open)`` in base units, or ``None`` when no exact bound is stated.

    A value without a stated relation reads as "exactly"; the quality check asks about it separately.
    """
    if measure.value is None or measure.relation == "approx":
        return None
    dimension, value = to_base(measure.value, measure.unit)
    inf = float("inf")
    rel = measure.relation or "eq"
    if rel == "between":
        return dimension, value, to_base(measure.upper, measure.unit)[1], False, False
    if rel == "eq":
        half = abs(to_base(measure.value + (measure.tolerance or 0.0), measure.unit)[1] - value)
        return dimension, value - half, value + half, False, False
    return (dimension, -inf, value, False, rel == "lt") if rel in ("le", "lt") else (dimension, value, inf, rel == "gt", False)


def states_bound(measure: Any) -> bool:
    """A number that limits something. "for 1,000 records" describes the situation, not a bound on the result."""
    return measure.value is not None and (measure.relation is not None or measure.tolerance is not None or
                                          (measure.unit is not None and not unit_scale(measure.unit)[0].startswith("unit:")))


def disjoint(a: tuple[str, float, float, bool, bool], b: tuple[str, float, float, bool, bool]) -> bool:
    """No value satisfies both bounds (same dimension assumed)."""
    low, high = max(a[1], b[1]), min(a[2], b[2])
    if low < high:
        return False
    open_ends = (a[3] and a[1] == low) or (b[3] and b[1] == low) or (a[4] and a[2] == high) or (b[4] and b[2] == high)
    return low > high or open_ends


__all__ = ["SEVERITIES", "bounds", "disjoint", "canonical_json", "check", "digest", "finding", "new_id", "next_id", "states_bound", "term_pattern", "text_digest", "to_base", "unit_scale"]

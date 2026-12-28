"""Domain helpers shared by the Pedagogy agent and subsystem: bound validation, probabilities and time.

Generic checks, digests and identifiers come from ``src.agents.base.utils.request_validation``.
"""
from __future__ import annotations

__version__ = "2.5.0"

from datetime import datetime, timezone
from typing import Any, Optional

from src.agents.base.utils.request_validation import RequestValidator, canonical_json, digest, new_id

from .pedagogy_errors import PedagogyValidationError

check = RequestValidator(PedagogyValidationError)

DAY = 86400.0


def probability(value: Any, name: str, *, open_ends: bool = False) -> float:
    result = check.number(value, 0.0, 1.0, name)
    if open_ends and result in (0.0, 1.0):
        raise check.fail("Probability must be strictly between 0 and 1", name)
    return result


def iso(timestamp: Optional[float]) -> Optional[str]:
    """UTC time of an epoch value, or ``None``."""
    return None if timestamp is None else datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(timespec="seconds")


__all__ = ["DAY", "canonical_json", "check", "digest", "iso", "new_id", "probability"]

"""Domain helpers shared by the Legal agent and subsystem: bound validation, findings and term matching.

Generic checks, digests and identifiers come from ``src.agents.base.utils.request_validation``.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Any, Optional

from src.agents.base.utils.request_validation import RequestValidator, canonical_json, digest, new_id, text_digest

from .legal_errors import LegalValidationError

check = RequestValidator(LegalValidationError)

_SPACE = re.compile(r"\s+")


def finding(code: str, message: str, *, subject: Optional[str] = None, review: bool = False, method: str = "rule", related: Iterable[str] = (),
            evidence: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """One observation with a stable identifier. ``review`` marks what a qualified person has to look at."""
    out: dict[str, Any] = {"code": code, "message": message, "subject": subject, "related": sorted(related), "method": method, "review_required": review, "evidence": dict(evidence or {})}
    out["id"] = "LFN-" + digest([code, subject, out["related"], out["evidence"]])[:16]
    return out


def collapse(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


def contains_quote(text: str, quote: str) -> bool:
    """Whether the quote occurs word for word; only line breaks and spacing may differ."""
    return collapse(quote) in collapse(text)


@lru_cache(maxsize=256)
def term_pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"(?<![\w\-])(?:" + "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in sorted(terms, key=len, reverse=True)) + r")(?![\w\-])", re.I)


__all__ = ["canonical_json", "check", "collapse", "contains_quote", "digest", "finding", "new_id", "term_pattern", "text_digest"]

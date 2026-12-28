"""Norm sets: parsing, approval of their exact encoding, and unreviewed candidates read from text.

Turning a legal text into rules is itself an interpretation (Encoding legislation, 2023).  A candidate read from wording keeps
its anchor and is never used to draw a conclusion; only an encoding whose digest a reviewer approved may do that.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Sequence
from typing import Any, Optional, Protocol

from src.utils import normative_text as nt

from .legal_types import LegalSettings, Norm, Priority
from .utils.legal_helpers import check, digest

_KIND = {"mandatory": "obligation", "prohibited": "prohibition", "permitted": "permission", "exempt": "exemption", "recommended": "recommendation"}


class NormRegistryPort(Protocol):
    """Host registry of reviewed encodings."""

    def approval(self, norm_set_digest: str, profile: str) -> Optional[dict[str, str]]: ...


class NormSet:
    def __init__(self, settings: LegalSettings, norms: Any, priorities: Any) -> None:
        raw = check.sequence(norms, 0, settings.limits.max_norms, "norms")
        self.norms = [Norm.from_mapping(n) for n in raw]
        self.priorities = [Priority.from_mapping(p) for p in check.sequence(priorities, 0, settings.limits.max_priorities, "priorities")]
        ids = {n.norm_id for n in self.norms}
        if len(ids) != len(self.norms):
            raise check.fail("Norms need distinct identifiers", "norm_id")
        if any(p.superior not in ids or p.inferior not in ids for p in self.priorities):
            raise check.fail("A priority refers to an unknown norm", "priority")
        #: covers every field of every norm and priority, whatever order they were sent in
        self.digest = digest({"norms": sorted((dict(n) for n in raw), key=lambda n: str(n["norm_id"])), "priorities": sorted([p.superior, p.inferior, p.principle, p.source] for p in self.priorities)})

    def approval(self, settings: LegalSettings, profile: str, synthetic: bool, registry: Optional[NormRegistryPort]) -> dict[str, Any]:
        """Who reviewed this exact encoding for this jurisdiction. Synthetic law needs no reviewer and says so."""
        if synthetic:
            return {"status": "synthetic", "reviewer": None, "reviewed_at": None}
        found = next((dict(a) for a in settings.approved_norm_sets if a.digest == self.digest and a.profile == profile), None)
        if found is None and registry is not None:
            found = registry.approval(self.digest, profile)
        if found is None:
            return {"status": "unreviewed", "reviewer": None, "reviewed_at": None}
        return {"status": "approved", "reviewer": found.get("reviewer"), "reviewed_at": found.get("reviewed_at")}


def candidates(text: str, language: Optional[str], *, base: int = 0, segments: Optional[Sequence[nt.Segment]] = None) -> list[dict[str, Any]]:
    """Duties, bans, permissions and exemptions stated in a text, with offsets into it (shifted by ``base``)."""
    out: list[dict[str, Any]] = []
    parts = nt.segment(text) if segments is None else segments
    for seg in parts:
        lang = language or nt.detect_language(seg.text, minimum=3) or nt.detect_language(text)
        if seg.kind == "heading" or lang is None:
            continue
        sentence, verbs = seg.text, nt.modals(seg.text, lang)
        if not verbs and seg.lead is not None and nt.modals(parts[seg.lead].text, lang):
            sentence = parts[seg.lead].text.rstrip().rstrip(":") + " " + seg.text
            verbs = nt.modals(sentence, lang)
        conds = nt.conditions(sentence, lang)
        main = [v for v in verbs if v.modality in _KIND and not any(c.start <= v.start < c.end for c in conds)]
        for verb in main:
            before = nt.main_clause(sentence[:verb.start], [c for c in conds if c.end <= verb.start])
            following = min((v.start for v in main if v.start > verb.start), default=len(sentence))
            out.append({"kind": _KIND[verb.modality], "bearer": before[-200:] or None, "action": nt.main_clause(sentence[verb.end:following], [_shift(c, verb.end) for c in conds if verb.end <= c.start and c.end <= following])[:2000],
                        "conditions": [c.text for c in conds if c.kind not in ("exception", "override")], "exceptions": [c.text for c in conds if c.kind == "exception"],
                        "overrides": [c.text for c in conds if c.kind == "override"], "limits": [{"text": q.text, "relation": nt.required_relation(q, verb.modality), "value": q.value, "upper": q.upper, "unit": q.unit} for q in nt.quantities(sentence)],
                        "dates": [t for _, _, t in nt.date_spans(sentence)], "language": lang, "anchor": {"start": base + seg.start, "end": base + seg.end, "quote": seg.text}, "status": "unreviewed candidate"})
    return out


def _shift(c: nt.Condition, by: int) -> nt.Condition:
    return nt.Condition(c.kind, c.cue, c.start - by, c.end - by, c.text)


__all__ = ["NormRegistryPort", "NormSet", "candidates"]

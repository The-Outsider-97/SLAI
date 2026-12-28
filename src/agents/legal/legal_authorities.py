"""The sources of one question: identity, applicability and the exact text behind a norm.

Retrieval belongs to Knowledge, Browser or the host; a source arrives here with its text and is identified by its digest.
A digest shows that the text is the one that was checked, not that it is the law.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Sequence
from typing import Any, Optional

from .legal_types import Authority, LegalContext, LegalSettings, Norm, Priority
from .modules.applicability import Applicability
from .utils.legal_errors import LegalLimitError
from .utils.legal_helpers import check, contains_quote, finding


class AuthorityBook:
    def __init__(self, settings: LegalSettings, raw: Any, context: LegalContext, extra: Sequence[Authority] = ()) -> None:
        limit = settings.limits.max_authorities
        rows = [Authority.from_mapping(a, settings.limits.max_document_chars) for a in check.sequence(raw, 0, limit, "authorities")] + list(extra)
        if len(rows) > limit:
            raise LegalLimitError("Too many sources", context={"maximum": limit})
        self.items = {a.authority_id: a for a in rows}
        if len(self.items) != len(rows):
            raise check.fail("Sources need distinct identifiers", "authority_id")
        self._s = settings
        self.applicability = Applicability(settings)
        self.status = {k: self.applicability.assess(a, context) for k, a in sorted(self.items.items())}

    def ground(self, norm: Norm) -> tuple[Optional[str], Optional[dict[str, Any]]]:
        """``None`` and the anchor when the norm may be used; otherwise the reason why not."""
        authority, state = self.items.get(norm.authority_id), self.status.get(norm.authority_id)
        if authority is None or state is None:
            return "its source was not supplied", None
        if state["status"] != "applicable":
            return f"its source is {state['status'].replace('_', ' ')}: {'; '.join(state['reasons'])}", None
        version = authority.version(state["version"])
        assert version is not None                      # an applicable source always names one of its versions
        text = version.provisions.get(norm.provision_id)
        if text is None:
            return f"provision {norm.provision_id} does not occur in the version that applies", None
        if norm.quote is None and self._s.evidence.require_authority_text:
            return "it quotes no text from its provision", None
        if norm.quote is not None and not contains_quote(text, norm.quote):
            return "its quotation does not occur in the provision that applies", None
        return None, {"authority_id": authority.authority_id, "provision_id": norm.provision_id, "version": version.version, "sha256": version.sha256, "quote": norm.quote, "limitations": state["limitations"]}

    def default_priorities(self, norms: Sequence[Norm], stated: Sequence[Priority], context: LegalContext) -> list[Priority]:
        """Priorities that the jurisdiction profile accepts by default, never against a stated one for the same pair."""
        profile = self._s.profile(context.jurisdiction or "")
        if profile is None or not profile.precedence:
            return []
        taken = {frozenset((p.superior, p.inferior)) for p in stated}
        rank = {level: i for i, level in enumerate(profile.levels)}
        out = []
        for i, a in enumerate(norms):
            for b in norms[i + 1:]:
                if not a.opposes(b) or frozenset((a.norm_id, b.norm_id)) in taken:
                    continue
                x, y = self.items[a.authority_id], self.items[b.authority_id]
                if x.level not in rank or y.level not in rank:
                    continue
                if rank[x.level] != rank[y.level]:
                    if "lex_superior" in profile.precedence:
                        high, low = (a, b) if rank[x.level] < rank[y.level] else (b, a)
                        out.append(Priority(high.norm_id, low.norm_id, "lex_superior", f"default of profile {profile.id}"))
                elif "lex_posterior" in profile.precedence and x.authority_id != y.authority_id:
                    first, second = (self._start(n) for n in (a, b))
                    if first and second and first != second:
                        new, old = (a, b) if first > second else (b, a)
                        out.append(Priority(new.norm_id, old.norm_id, "lex_posterior", f"default of profile {profile.id}"))
        return out

    def _start(self, norm: Norm) -> Any:
        version = self.items[norm.authority_id].version(self.status[norm.authority_id]["version"] or "")
        return version.in_force_from if version else None

    def findings(self) -> list[dict[str, Any]]:
        return [finding("source_limitation", text, subject=k) for k, s in self.status.items() for text in s["limitations"]]


__all__ = ["AuthorityBook"]

"""From issue to conclusion: which norms may be used, what they amount to, what is missing and what opposes them.

A conclusion is only as good as its weakest part.  Its status says what follows from the stated norms and facts; its
qualifications say why somebody still has to look at it.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping, Sequence
from typing import Any, Optional

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from .legal_authorities import AuthorityBook
from .legal_context import open_points
from .legal_norms import NormSet
from .legal_types import Fact, LegalContext, LegalSettings
from .modules.argumentation import Theory
from .utils.legal_errors import LegalValidationError
from .utils.legal_helpers import check, finding

logger = get_logger("Legal Analysis")
printer = PrettyPrinter()


class IssueAnalyzer:
    def __init__(self, settings: LegalSettings) -> None:
        self._s = settings

    def facts(self, raw: Any) -> list[Fact]:
        rows = [Fact.from_mapping(f) for f in check.sequence(raw, 0, self._s.limits.max_facts, "facts")]
        if len({f.fact_id for f in rows}) != len(rows):
            raise LegalValidationError("Facts need distinct identifiers")
        return rows

    def analyse(self, context: LegalContext, facts: Sequence[Fact], norm_set: NormSet, book: AuthorityBook, approval: Mapping[str, Any], scope: Mapping[str, Any]) -> dict[str, Any]:
        """Conclusions with their norms, facts, sources, open points and qualifications."""
        anchors: dict[str, dict[str, Any]] = {}
        excluded: list[dict[str, str]] = []
        for norm in norm_set.norms:
            reason, anchor = book.ground(norm)
            if anchor is None:
                excluded.append({"norm_id": norm.norm_id, "reason": str(reason)})
            else:
                anchors[norm.norm_id] = anchor
        usable = [n for n in norm_set.norms if n.norm_id in anchors]
        priorities = [*norm_set.priorities, *book.default_priorities(usable, norm_set.priorities, context)]
        theory = Theory(facts, usable, priorities)
        findings = book.findings()
        findings += [finding("norm_not_used", f"Norm {e['norm_id']} was not used: {e['reason']}.", subject=e["norm_id"], review=True) for e in excluded]
        findings += [finding("circular_priority", "These priorities contradict each other and were set aside.", subject=p.superior, related=(p.inferior,), review=True) for p in theory.ignored_priorities]
        conclusions = [self._conclusion(c, anchors, approval) for c in theory.conclusions()]
        unknown = sorted({m for c in conclusions for m in c["missing"]})
        outcome = self._outcome(conclusions, excluded, approval, context)
        logger.info("Issue analysed | norms=%d | used=%d | conclusions=%d | outcome=%s", len(norm_set.norms), len(usable), len(conclusions), outcome)
        return {"disposition": outcome, "issue": context.issue, "scope": dict(scope), "conclusions": conclusions, "conflicts": [c for c in conclusions if c["status"] == "conflicted"],
                "open_questions": open_points(context) + [f"Is this the case: {m}?" for m in unknown], "unused_norms": excluded, "findings": findings[: self._s.limits.max_findings],
                "norm_set": {"digest": norm_set.digest, **approval}, "sources": [book.items[k].reference() | {"applicability": v} for k, v in book.status.items()]}

    @staticmethod
    def _conclusion(c: dict[str, Any], anchors: Mapping[str, Mapping[str, Any]], approval: Mapping[str, Any]) -> dict[str, Any]:
        limits = []
        if c["basis"] in ("asserted", "assumed"):
            limits.append("rests on facts that were only stated, not evidenced" if c["basis"] == "asserted" else "rests on an assumption")
        limits += c["presumptions"]
        limits += sorted({text for n in c["because_of"] for text in anchors.get(n, {}).get("limitations", ())})
        if approval["status"] == "unreviewed":
            limits.append("the encoding of these norms was not reviewed")
        return {"subject": c["subject"], "statement": c["text"], "status": c["status"], "reason": c["reason"], "because_of": c["because_of"], "against": c["against"], "settled_by": c["settled_by"],
                "missing": c["missing"], "fact_basis": c["basis"], "performance": c["performance"], "claimable_by": c["claimable_by"], "qualifications": limits,
                "sources": [dict(anchors[n]) for n in (*c["because_of"], *c["against"]) if n in anchors], "trace": c["trace"]}

    @staticmethod
    def _outcome(conclusions: Sequence[Mapping[str, Any]], excluded: Sequence[Any], approval: Mapping[str, Any], context: LegalContext) -> str:
        if approval["status"] == "unreviewed":
            return "review_required"
        if not conclusions or context.event_date is None or context.assessment_date is None:
            return "insufficient_evidence"
        states = {c["status"] for c in conclusions}
        if "conflicted" in states:
            return "review_required"
        if states <= {"undetermined", "not_derived"} and "undetermined" in states:
            return "insufficient_evidence"
        return "partial" if "undetermined" in states or excluded else "completed"

    # ------------------------------------------------------------------ conflicts between norms
    def conflicts(self, context: LegalContext, norm_set: NormSet, book: AuthorityBook) -> list[dict[str, Any]]:
        """Every opposing pair, whether both apply here, and which stated or default priority settles it."""
        usable = {n.norm_id for n in norm_set.norms if book.ground(n)[0] is None}
        active = [n for n in norm_set.norms if n.norm_id in usable]
        priorities = [*norm_set.priorities, *book.default_priorities(active, norm_set.priorities, context)]
        dropped = {(p.superior, p.inferior) for p in Theory((), norm_set.norms, priorities).ignored_priorities}
        out = []
        for i, a in enumerate(norm_set.norms):
            for b in norm_set.norms[i + 1:]:
                if not a.opposes(b):
                    continue
                pair = {a.norm_id, b.norm_id}
                rules = [p for p in priorities if {p.superior, p.inferior} == pair]
                live = [p for p in rules if (p.superior, p.inferior) not in dropped]
                both = pair <= usable
                status = "not_both_applicable" if not both else "settled" if live else "contradictory_priorities" if rules else "unsettled"
                out.append({"norms": sorted(pair), "subject": a.subject, "statements": [a.show(), b.show()], "status": status, "review_required": both and not live,
                            "priorities": [{"superior": p.superior, "principle": p.principle, "source": p.source} for p in rules],
                            "distinguishing_conditions": sorted({c.show() for c in (*a.conditions, *b.conditions)} - ({c.show() for c in a.conditions} & {c.show() for c in b.conditions}))})
        return out


def unsupported(context: LegalContext, scope: Mapping[str, Any], questions: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """The answer when this jurisdiction is not supported: no conclusion of any kind."""
    return {"disposition": "insufficient_evidence" if scope["status"] == "missing" else "unsupported_scope", "issue": context.issue, "scope": dict(scope), "conclusions": [], "conflicts": [],
            "open_questions": ["Which legal system applies, and which law did the parties choose?", *(questions or ())] if scope["status"] == "missing" else list(questions or ()), "findings": [], "sources": []}


__all__ = ["IssueAnalyzer", "unsupported"]

"""Whether a cited source exists, says what is quoted, applies, and bears on the claim.

A real citation is not yet support (Dahl et al. 2024; Magesh et al. 2025).  Existence, quotation and date are checked exactly.
Support is a wording comparison: it can show that a provision does not deal with a claim or says the opposite, but agreement
stays "wording agrees", to be confirmed by a person.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Mapping, Sequence
from typing import Any, Optional

from src.utils import normative_text as nt

from ..legal_types import Authority, LegalContext, LegalSettings
from ..utils.legal_helpers import check, contains_quote
from .applicability import Applicability

_DUTY = {"mandatory": "duty", "prohibited": "ban", "permitted": "freedom", "exempt": "freedom", "ability": "freedom"}
_NO_NOUN = re.compile(r"(?:no|geen|kein\w*|aucune?|ning[uú]n[oa]?)\s+(.+?)\s+\S+$", re.I)
#: Words of the modal wording; :func:`position` compares their meaning. English ones are stemmed like all other words.
_MODAL_WORDS = frozenset().union(*(nt.content_words(text, lang) for lang, text in {
    "en": "need needs required obliged obligated mandatory necessary allowed permitted entitled recommended advised prohibited forbidden ought no nobody",
    "nl": "hoeft hoeven verplicht vereist nodig noodzakelijk verboden toegestaan bevoegd gerechtigd niemand",
    "de": "verpflichtet erforderlich nötig notwendig verboten untersagt erlaubt zulässig berechtigt niemand keiner",
    "fr": "tenu tenue obligé obligée interdit interdite autorisé autorisée droit personne", "es": "obligado obligada prohibido prohibida derecho nadie"}.items()))


class EvidenceValidator:
    def __init__(self, settings: LegalSettings, applicability: Applicability) -> None:
        self._s, self._applicability = settings, applicability

    def validate(self, raw: Any, authorities: Mapping[str, Authority], context: LegalContext) -> dict[str, Any]:
        """One claim: ``{claim_id, text, authority_id, provision_id, quote?, version?}``."""
        c = check.fields(raw, ("claim_id", "text", "authority_id", "provision_id"), ("quote", "version"), "claim")
        out: dict[str, Any] = {"claim_id": check.identifier(c["claim_id"], "claim_id"), "authority_id": check.text(c["authority_id"], "authority_id", 200), "provision_id": check.text(c["provision_id"], "provision_id", 120),
                               "citation": "not_found", "quote": "not_given", "applicability": None, "wording": "not_compared", "verdict": "unsupported", "reasons": []}
        text = check.text(c["text"], "claim.text", 8000)
        authority = authorities.get(out["authority_id"])
        if authority is None:
            out["reasons"].append("the cited source was not supplied, so its existence cannot be confirmed")
            return out
        applies = self._applicability.assess(authority, context)
        out["applicability"] = {"status": applies["status"], "version": applies["version"], "reasons": applies["reasons"]}
        version = authority.version(c["version"]) if c.get("version") else authority.version(applies["version"] or "") or (authority.versions[0] if len(authority.versions) == 1 else None)
        if version is None or out["provision_id"] not in version.provisions:
            out["reasons"].append("the cited provision does not occur in the relevant version")
            return out
        provision = version.provisions[out["provision_id"]]
        out["citation"], out["version"], out["sha256"] = "exists", version.version, version.sha256
        if c.get("quote") is not None:
            out["quote"] = "exact" if contains_quote(provision, check.text(c["quote"], "quote", 20000)) else "not_in_provision"
            if out["quote"] == "not_in_provision":
                out["reasons"].append("the quotation does not occur in the cited provision")
        out["wording"], why = self._wording(text, provision, authority.language)
        out["reasons"] += why
        if applies["version"] and version.version != applies["version"]:
            out["reasons"].append(f"version {applies['version']} governs the event date, not the cited version {version.version}")
        if out["quote"] == "not_in_provision" or out["wording"] in ("contradicts", "different_subject"):
            out["verdict"] = "contradicted" if out["wording"] == "contradicts" else "unsupported"
        elif applies["status"] == "not_applicable" or (applies["version"] and version.version != applies["version"]):
            out["verdict"] = "unsupported"
        elif applies["status"] == "undetermined" or out["wording"] == "undetermined":
            out["verdict"] = "undetermined"
        else:
            out["verdict"] = "wording_agrees"
        return out

    def _wording(self, claim: str, provision: str, language: Optional[str]) -> tuple[str, list[str]]:
        lang_c = nt.detect_language(claim) or language
        lang_p = language or nt.detect_language(provision)
        if lang_c is None or lang_p is None or lang_c != lang_p:
            return "undetermined", ["the claim and the provision are not in the same recognised language"]
        words = nt.content_words(claim, lang_c)
        if not words:
            return "undetermined", ["the claim has no words to compare"]
        best: tuple[float, str] = max(((len(words & nt.content_words(s.text, lang_p)) / len(words), s.text) for s in nt.segment(provision)), default=(0.0, ""))
        overlap = max(best[0], len(words & nt.content_words(provision, lang_p)) / len(words))
        if overlap < self._s.evidence.support_overlap:
            return "different_subject", [f"only {overlap:.0%} of the claim's words occur in the provision"]
        sentence = best[1] if best[0] >= self._s.evidence.support_overlap else provision
        other = other_statement(claim, sentence, lang_p)
        if other is not None:
            return "undetermined", [other]
        a, b = position(claim, lang_c), position(sentence, lang_p)
        if a and b and a != b and {a, b} != {"freedom"}:
            return "contradicts", [f"the claim states a {a} and the provision a {b}"]
        if a and b is None:
            return "undetermined", ["the provision states no recognised duty, ban or freedom"]
        numbers, why = compare_numbers(claim, sentence, lang_p)
        if numbers != "agree":
            return numbers, [why]
        dropped = [c.text for c in nt.conditions(sentence, lang_p) if c.kind in ("exception", "proviso") and nt.content_words(c.text, lang_p) - words]
        return "agrees", [f"the provision adds: {d}" for d in dropped]


def position(text: str, lang: str) -> Optional[str]:
    """The duty, ban or freedom the main clause states; ``None`` for none or for more than one kind."""
    conds = nt.conditions(text, lang)
    kinds = {_DUTY[m.modality] for m in nt.modals(text, lang) if m.modality in _DUTY and not any(c.start <= m.start < c.end for c in conds)}
    return kinds.pop() if len(kinds) == 1 else None


def other_statement(claim: str, sentence: str, lang: str) -> Optional[str]:
    """Why the claim is about something else than the sentence, or ``None`` when they can be compared.

    Agreement and contradiction both presuppose the same subject and the same words. "The tenant must repair the roof" is neither
    confirmed nor denied by a duty of the landlord, however many words the two share.
    """
    missing = _words(claim, lang) - _words(sentence, lang)
    if missing:
        return f"the source does not mention: {', '.join(sorted(missing)[:5])}"
    a, b = _subject(claim, lang), _subject(sentence, lang)
    return None if a == b or (a and a < b) else "the claim and the source are about another subject"


def _words(text: str, lang: str) -> frozenset[str]:
    return nt.content_words(text, lang) - _MODAL_WORDS


def _subject(text: str, lang: str) -> frozenset[str]:
    """Content words before the main modal, without conditions; in "no tenant may" the noun is part of the modal wording."""
    conds = nt.conditions(text, lang)
    main = next((m for m in nt.modals(text, lang) if not any(c.start <= m.start < c.end for c in conds)), None)
    if main is None:
        return frozenset()
    noun = _NO_NOUN.match(main.text)
    return _words(nt.main_clause(text[: main.start], [c for c in conds if c.end <= main.start]) + (f" {noun.group(1)}" if noun else ""), lang)


def compare_numbers(claim: str, sentence: str, lang: str) -> tuple[str, str]:
    """``agree``, ``contradicts`` or ``undetermined``, with the reason.

    A stricter bound covers a laxer claim: "within 14 days" also means "within 30 days".  That holds for what somebody must do;
    a different number in a condition or in the subject changes when a rule applies, which wording alone cannot settle.
    """
    def outcome_numbers(text: str) -> list[tuple[nt.Quantity, Optional[str], bool]]:
        verbs, conds = nt.modals(text, lang), nt.conditions(text, lang)
        main = next((v for v in verbs if not any(c.start <= v.start < c.end for c in conds)), None)
        return [(q, nt.required_relation(q, main.modality if main else None), main is not None and q.start > main.start and not any(c.start <= q.start < c.end for c in conds)) for q in nt.quantities(text)]

    real = outcome_numbers(sentence)
    for q, relation, in_outcome in outcome_numbers(claim):
        same = [(r, rel, out) for r, rel, out in real if r.unit == q.unit]
        if not same:
            return "undetermined", f"'{q.text}' does not occur in the source"
        if any((r.value, r.upper, rel) == (q.value, q.upper, relation) or (r.value, r.upper) == (q.value, q.upper) and None in (rel, relation) for r, rel, _ in same):
            continue
        r, rel, out = same[0]
        if not (in_outcome and out):
            return "undetermined", f"the claim says '{q.text}' and the source '{r.text}', as part of when the rule applies"
        covered = rel == relation and ((rel in ("le", "lt") and r.value <= q.value) or (rel in ("ge", "gt") and r.value >= q.value))
        if not covered:
            return "contradicts", f"the claim says '{q.text}' and the source '{r.text}'"
    return "agree", ""


def evidence_gaps(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Claims that cannot carry a conclusion."""
    return [r["claim_id"] for r in rows if r["verdict"] in ("unsupported", "contradicted", "undetermined")]


__all__ = ["EvidenceValidator", "compare_numbers", "evidence_gaps", "other_statement", "position"]

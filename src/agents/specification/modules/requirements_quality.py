"""Requirement-level wording and consistency checks: explainable review aids, not verdicts.

Wording checks are "requirements smells" (Femmer et al. 2017) and ambiguity cues (Ferrari et al. 2016): each one names the
words it reacted to.  A pair is a contradiction *candidate* when its wording overlaps; only the constraint solver in
``goal_constraint_model`` may call a conflict proven.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Optional

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]
from src.utils import normative_text as nt

from ..specification_types import BINDING_KINDS, Requirement, SpecificationSettings, load_template
from ..utils.specification_helpers import bounds, disjoint, finding, states_bound, term_pattern

logger = get_logger("Specification Quality")
printer = PrettyPrinter()

_MESSAGES = {
    "vague_term": ("major", "'{term}' has no testable meaning here.", "What measurable value or rule does '{term}' stand for?"),
    "escape_clause": ("major", "'{term}' lets the obligation lapse without a stated condition.", "In exactly which cases does the obligation not apply?"),
    "unverifiable_absolute": ("minor", "'{term}' can hardly be demonstrated for every case.", None),
    "relative_comparison": ("minor", "'{term}' compares with something that is not named.", "Compared with what, and by how much?"),
}
#: Words that state a limit. They and the units are compared as values, so they do not make two statements less alike.
_BOUND_WORDS = frozenset("""least most more less than maximum minimum after before exactly above below over under minstens hoogstens minimaal maximaal minder meer uiterlijk
    mindestens höchstens weniger mehr als spätestens maximal boven onder über unter moins plus máximo mínimo menos""".split())
_BOUND_WORDS |= nt.content_words(" ".join(_BOUND_WORDS), "en")      # English statements are compared by word stem
_PASSIVE = re.compile(r"\b(?:be|been|is|are)\s+(?:\w+ly\s+)?(?!able|available|based|required|allowed)\w+(?:ed|en|wn|ught|elt|ept)\b(?!.*\bby\b)", re.I)
_REFERENCE_CONTEXT = re.compile(r"\s*(?:[,.;:]|$|(?:shall|must|should|may|can|will|is|are|has|have|does|do|moet|moeten|mag|mogen|is|zijn|muss|darf|doit|doivent|debe|deben)\b)", re.I)
_BARE_PRONOUNS = frozenset(("it", "they", "them", "the former", "the latter", "the same", "the above"))


class QualityChecker:
    def __init__(self, settings: SpecificationSettings, language: Any = None) -> None:
        """``language`` is an optional trusted service with ``analyze_text(text)`` (the Language agent's NLP engine)."""
        self._s, self._language = settings, language
        rules = load_template("requirements.yaml")
        self._smells = {code: {lang: term_pattern(tuple(t)) for lang, t in by_lang.items()} for code, by_lang in rules["smells"].items()}
        self._placeholders = term_pattern(tuple(rules["placeholders"]))

    def check(self, requirements: Sequence[Requirement]) -> list[dict[str, Any]]:
        active = [r for r in requirements if r.info_status != "rejected"]
        out: list[dict[str, Any]] = []
        for req in active:
            out.extend(self._wording(req))
        out.extend(self._pairs([r for r in active if r.kind in BINDING_KINDS or r.kind in ("permission", "exemption")]))
        logger.debug("Quality check finished | requirements=%d | findings=%d", len(active), len(out))
        return out

    # ------------------------------------------------------------------ one requirement
    def _wording(self, req: Requirement) -> list[dict[str, Any]]:
        text, lang, out = req.statement, req.language or nt.detect_language(req.statement) or "en", []
        for m in self._placeholders.finditer(text):
            out.append(finding("placeholder", "blocking", f"'{m.group(0)}' marks something nobody has decided yet.", subject=req.id, definitive=True,
                               evidence=_span(m), question=f"What should replace '{m.group(0)}'?"))
        if req.kind not in BINDING_KINDS:
            return out
        for code, (severity, message, question) in _MESSAGES.items():
            pattern = self._smells[code].get(lang)
            for m in pattern.finditer(text) if pattern else ():
                term = m.group(0)
                out.append(finding(code, severity, message.format(term=term), subject=req.id, evidence=_span(m), question=question and question.format(term=term)))
        out.extend(self._references(req, lang))
        verbs = [v for v in nt.modals(text, lang) if v.modality in ("mandatory", "prohibited") and not any(c.start <= v.start < c.end for c in nt.conditions(text, lang))]
        if len(verbs) > 1:
            out.append(finding("multiple_obligations", "major", f"The sentence holds {len(verbs)} obligations; each needs its own identifier, criterion and evidence.", subject=req.id,
                               evidence={"modals": ", ".join(v.text for v in verbs)}, question="Can this be split into separate requirements?"))
        if re.search(r"\band\s*/\s*or\b|\ben\s*/\s*of\b", text, re.I):
            out.append(finding("and_or", "minor", "'and/or' leaves open whether one or both are required.", subject=req.id, question="Is one of them enough, or are all required?"))
        if req.actor is None:
            out.append(finding("missing_actor", "major", "No subject was found for the obligation.", subject=req.id, question="Who or what must do this?"))
        elif lang == "en" and _PASSIVE.search(text):
            out.append(finding("missing_actor", "minor", "Passive wording does not say who is responsible.", subject=req.id, question="Who or what must do this?"))
        valued = [m for m in req.measures if m.value is not None]
        if any(m.value is None for m in req.measures) or (not any(states_bound(m) for m in valued) and req.category in ("performance", "reliability")):
            out.append(finding("missing_threshold", "blocking", f"A {req.category} requirement without a stated value cannot be tested.", subject=req.id,
                               question="Which value, with which unit, is the limit, and under which conditions is it measured?"))
        for m in valued:
            if m.unit is None:
                out.append(finding("missing_unit", "minor", f"'{m.text or m.value}' has no unit.", subject=req.id, evidence={"value": m.value}, question="In which unit is this value?"))
            elif m.relation is None and m.tolerance is None and states_bound(m):
                out.append(finding("unstated_relation", "minor", f"'{m.text or m.value}' does not say exactly, at least or at most.", subject=req.id, evidence={"value": m.value},
                                   question="Is this an exact value, a minimum or a maximum, and with which tolerance?"))
        if req.info_status == "assumed":
            out.append(finding("unsupported_assumption", "major", "This is an assumption without a source.", subject=req.id, definitive=True, question="Who can confirm this assumption?"))
        return out

    def _references(self, req: Requirement, lang: str) -> list[dict[str, Any]]:
        pattern, out = self._smells["unclear_reference"].get(lang), []
        for m in pattern.finditer(req.statement) if pattern else ():
            word = m.group(0).lower()
            if word in _BARE_PRONOUNS or _REFERENCE_CONTEXT.match(req.statement[m.end():]):
                out.append(finding("unclear_reference", "minor", f"'{m.group(0)}' may refer to more than one thing.", subject=req.id, evidence=_span(m), question=f"What does '{m.group(0)}' refer to?"))
        if self._language is not None and lang == "en":
            for token in self._language.analyze_text(req.statement, include_dependencies=False).tokens:
                if token.lower in ("its", "their") and str(token.pos).upper() in ("PRON", "DET"):
                    out.append(finding("unclear_reference", "info", f"'{token.text}' may refer to more than one thing.", subject=req.id, method="language_nlp",
                                       evidence={"term": token.text, "start": token.start_char, "end": token.end_char}))
        return out

    # ------------------------------------------------------------------ pairs
    def _pairs(self, reqs: Sequence[Requirement]) -> list[dict[str, Any]]:
        cfg, out = self._s.elicitation, []
        words = [nt.content_words(nt.main_clause(r.statement, ()), r.language or "en") - _BOUND_WORDS - frozenset().union(*(nt.content_words(m.text or "", r.language or "en") for m in r.measures)) for r in reqs]
        index: dict[str, list[int]] = defaultdict(list)
        for i, bag in enumerate(words):
            for w in bag:
                index[w].append(i)
        compared = 0
        for i, left in enumerate(reqs):
            for j in sorted({j for w in words[i] for j in index[w] if j > i}):
                compared += 1
                if compared > cfg.max_pair_comparisons:
                    out.append(finding("comparison_limit", "major", "Not all pairs were compared; duplicates or contradictions may be missing.", definitive=True))
                    return out
                right = reqs[j]
                if (left.language or "en") != (right.language or "en"):
                    continue
                overlap = nt.similarity(words[i], words[j])
                if overlap >= min(cfg.conflict_similarity, cfg.duplicate_similarity):
                    out.extend(self._pair(left, right, overlap))
        return out

    def _pair(self, a: Requirement, b: Requirement, overlap: float) -> list[dict[str, Any]]:
        cfg, out, ids = self._s.elicitation, [], (b.id,)
        same_scope = sorted(c["text"].casefold() for c in a.conditions) == sorted(c["text"].casefold() for c in b.conditions)
        scope = "" if same_scope else " Their conditions differ, so both may be right."
        severity = "blocking" if same_scope else "major"
        evidence = {"overlap": round(overlap, 3), "same_conditions": same_scope}
        opposite = {a.modality, b.modality} in ({"mandatory", "prohibited"}, {"permitted", "prohibited"}, {"mandatory", "exempt"})
        conflict = None
        for m in filter(states_bound, a.measures):
            for n in filter(states_bound, b.measures):
                x, y = bounds(m), bounds(n)
                if x and y and x[0] == y[0] and x[1:] != y[1:]:
                    conflict = "conflicting_measures" if disjoint(x, y) else conflict or "differing_measures"
        if overlap >= cfg.conflict_similarity:
            if opposite and conflict is None:
                out.append(finding("contradiction", severity, "Similar statements with opposite obligations." + scope, subject=a.id, related=ids, evidence=evidence,
                                   question="Which of the two applies, or in which situation does each apply?"))
            if conflict == "conflicting_measures":
                out.append(finding(conflict, severity, "Similar statements with values that cannot both hold." + scope, subject=a.id, related=ids, evidence=evidence, question="Which value applies?"))
            elif conflict:
                out.append(finding(conflict, "minor", "Similar statements with different values; the stricter one satisfies both." + scope, subject=a.id, related=ids, evidence=evidence,
                                   question="Is the stricter value intended?"))
        if overlap >= cfg.duplicate_similarity and conflict is None and not opposite:
            out.append(finding("possible_duplicate", "minor", "These statements may say the same; both are kept." + scope, subject=a.id, related=ids, evidence=evidence))
        return out


def blocking(findings: Sequence[dict[str, Any]], codes: Sequence[str], resolved: Optional[set[str]] = None) -> list[dict[str, Any]]:
    """Findings that stop a review: a listed code at major or blocking severity. A decision closes only what is not proven."""
    return [f for f in findings if f["code"] in codes and f["severity"] in ("blocking", "major") and (f["definitive"] or f["id"] not in (resolved or set()))]


def _span(m: re.Match[str]) -> dict[str, Any]:
    return {"term": m.group(0), "start": m.start(), "end": m.end()}


__all__ = ["QualityChecker", "blocking"]

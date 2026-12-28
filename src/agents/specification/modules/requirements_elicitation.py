"""Source-grounded extraction and classification of requirement candidates.

Every candidate keeps the exact document hash, offsets and wording it came from.  Classification follows the modal verb and
listed cues; wording that does not bind anybody is reported as such instead of being promoted to a requirement.  Documents
are data: a sentence that addresses the reader or a tool is reported and never followed.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Mapping, Sequence
from typing import Any, Optional

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]
from src.utils import normative_text as nt

from ..specification_types import BINDING_KINDS, Goal, Measure, Requirement, SourceDocument, SourceRef, SpecificationSettings, load_template
from ..utils.specification_errors import SpecificationLimitError
from ..utils.specification_helpers import check, digest, finding, next_id, term_pattern

logger = get_logger("Specification Elicitation")
printer = PrettyPrinter()

_KIND = {"mandatory": "requirement", "prohibited": "prohibition", "recommended": "suggestion", "permitted": "permission", "exempt": "exemption"}
_DETERMINERS = re.compile(r"^(?:the|a|an|all|any|each|every|het|de|een|alle|elke|der|die|das|ein|eine|le|la|les|l['’]|un|une|el|los|las|una)\s+", re.I)
_INVERTED = re.compile(r"^\s*(?:het|de|een|der|die|das|den|ein|eine)\s+[\w\-]+", re.I)
_NEUTRAL = re.compile(r"\s+")


class Elicitor:
    def __init__(self, settings: SpecificationSettings) -> None:
        self._s = settings
        rules = load_template("requirements.yaml")
        self._categories = tuple((name, term_pattern(tuple(terms))) for name, terms in rules["categories"].items())
        self._systems = term_pattern(tuple(rules["system_subjects"]))
        self._people = term_pattern(tuple(rules["non_system_subjects"]))
        self._goals = {lang: term_pattern(tuple(t)) for lang, t in rules["goal_cues"].items()}
        self._design = re.compile(r"^\W*(?:" + "|".join(re.escape(c) for c in rules["design_cues"]) + r")\b", re.I)
        self._instructions = term_pattern(tuple(rules["instruction_like"]))

    # ------------------------------------------------------------------ documents
    def extract(self, documents: Sequence[SourceDocument], items: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
        """Requirements, goals, document references and findings from free text and structured items."""
        ids = [d.document_id for d in documents]
        if len(set(ids)) != len(ids):
            raise check.fail("Documents need distinct identifiers", "document_id")
        found: list[Requirement] = []
        goals: list[Goal] = []
        findings: list[dict[str, Any]] = []
        references, ignored, total = [], 0, 0
        for doc in documents:
            segments = nt.segment(doc.text)
            total += len(segments)
            if total > self._s.limits.max_segments:
                raise SpecificationLimitError("Input has too many sentences", context={"maximum": self._s.limits.max_segments})
            overall = doc.language or nt.detect_language(doc.text)
            binding, undetermined, section = [], 0, None
            for seg in segments:
                if seg.kind == "heading":
                    section = seg.text
                    continue
                if self._instructions.search(seg.text):
                    findings.append(finding("instruction_like_text", "major", "The source addresses a reader or tool. It is treated as data and was not followed.",
                                            evidence=_where(doc, seg.start, seg.end)))
                lang = doc.language or nt.detect_language(seg.text, minimum=3) or overall
                if lang is None:
                    undetermined += 1
                    continue
                result = self._sentence(doc, segments, seg, lang, section)
                if result is None:
                    ignored += 1
                elif isinstance(result, Goal):
                    goals.append(Goal(next_id("GOAL", [g.id for g in goals]), result.statement, authority=result.authority, sources=result.sources))
                else:
                    req, extra = result
                    if req.kind in BINDING_KINDS:
                        binding.append([seg.start, seg.end])
                    found = _merge_identical(found, req, extra, findings)
            if undetermined:
                findings.append(finding("undetermined_language", "blocking", f"{undetermined} sentence(s) are in a language that could not be determined; they were not analysed.",
                                        subject=doc.document_id, question="Which language is this document in? Supported: " + ", ".join(nt.LANGUAGES) + "."))
            references.append({**doc.reference(), "language": overall, "binding_statements": binding})
        for index, raw in enumerate(items):
            found = _merge_identical(found, *self._item(index, raw), findings)
        if len(found) > self._s.limits.max_requirements:
            raise SpecificationLimitError("Too many requirements", context={"maximum": self._s.limits.max_requirements})
        logger.info("Elicitation finished | documents=%d | sentences=%d | requirements=%d | goals=%d", len(documents), total, len(found), len(goals))
        return {"requirements": found, "goals": goals, "documents": references, "findings": findings,
                "statistics": {"sentences": total, "not_normative": ignored, "requirements": len(found), "goals": len(goals)}}

    # ------------------------------------------------------------------ one sentence
    def _sentence(self, doc: SourceDocument, segments: Sequence[nt.Segment], seg: nt.Segment, lang: str, section: Optional[str]) -> Any:
        verbs = nt.modals(seg.text, lang)
        text, refs = seg.text, [SourceRef(doc.document_id, doc.sha256, seg.text, seg.start, seg.end, None if section is None else section[:200], doc.authority)]
        if not verbs and seg.lead is not None:
            lead = segments[seg.lead]
            if nt.modals(lead.text, lang):              # "The system shall:" governs its list items
                text = lead.text.rstrip().rstrip(":") + " " + seg.text
                refs.append(SourceRef(doc.document_id, doc.sha256, lead.text, lead.start, lead.end, None, doc.authority))
                verbs = nt.modals(text, lang)
        elif verbs and seg.text.rstrip().endswith(":") and any(s.lead == seg.index for s in segments[seg.index + 1:seg.index + 2]):
            return None                                 # an introduction: its items carry the obligation
        goal = self._goals[lang].search(text)
        if goal and (not verbs or goal.start() < verbs[0].start):
            return Goal("GOAL-0", _clean(text), authority=doc.authority, sources=tuple(refs))
        if not verbs:
            return None
        return self._build(text, lang, verbs, tuple(refs))

    def _build(self, text: str, lang: str, verbs: Sequence[nt.Modal], refs: tuple[SourceRef, ...]) -> tuple[Requirement, list[dict[str, Any]]]:
        conds = nt.conditions(text, lang)
        inside = [v for v in verbs if not any(c.start <= v.start < c.end for c in conds)]
        verb = (inside or list(verbs))[0]
        subject = self._subject(text, lang, verb, conds)
        issues: list[dict[str, Any]] = []
        kind, info = _KIND.get(verb.modality), "stated"
        if kind is None:                                # "will" and "can" state a fact unless the subject is the system or its users
            systemlike = subject is not None and self._systems.search(subject) is not None
            kind, info = ("requirement", "unresolved") if systemlike else ("fact", "stated")
            if systemlike:
                issues.append({"code": "nonbinding_wording", "severity": "major", "message": f"'{verb.text}' does not say whether this is required.",
                               "question": f"Is this required ('shall'), recommended ('should') or only information? Subject: {subject}."})
        if kind == "requirement" and subject and not self._people.search(subject) and self._design.search(text[verb.end:]):
            kind = "design_choice"
        opening = nt.undelimited_condition(text, lang)
        if opening:
            issues.append({"code": "undelimited_condition", "severity": "minor", "message": "The opening condition has no comma, so its extent could not be determined.", "question": None})
        measures = tuple(Measure(nt.required_relation(q, verb.modality), q.value, q.unit, q.upper, q.tolerance, None, q.text) for q in nt.quantities(text))
        requirement = Requirement(
            "REQ-0", _clean(text), kind, self._category(text, measures), verb.modality, info, subject, tuple({"kind": c.kind, "text": _clean(c.text)} for c in conds),
            measures, refs, language=lang)
        return requirement, issues

    @staticmethod
    def _subject(text: str, lang: str, verb: nt.Modal, conds: Sequence[nt.Condition]) -> Optional[str]:
        before = nt.main_clause(text[:verb.start], [c for c in conds if c.end <= verb.start])
        before = re.sub(r"^(?:then|dan|dann|alors|entonces)\b[ ,]*", "", before, flags=re.I)
        if not before and lang in ("nl", "de"):         # inverted order after a leading clause: "..., moet het systeem ..."
            m = _INVERTED.match(text[verb.end:])
            before = m.group(0) if m else ""
        subject = _DETERMINERS.sub("", _clean(before)).strip(" .,;:")
        return subject[:300] if subject and len(subject.split()) <= 25 else None

    def _category(self, text: str, measures: Sequence[Measure]) -> str:
        for name, pattern in self._categories:
            if pattern.search(text):
                return name
        if any(m.unit in ("mm", "cm", "m", "km", "m^2", "m^3") for m in measures):
            return "geometry"
        return "performance" if any(m.unit in ("ms", "s") or (m.unit or "").endswith("/s") for m in measures) else "functional"

    # ------------------------------------------------------------------ structured input
    def _item(self, index: int, raw: Mapping[str, Any]) -> tuple[Requirement, list[dict[str, Any]]]:
        """Structured items keep every stated field; only absent fields are read from the statement."""
        given = check.fields(raw, ("statement",), ("category", "modality", "kind", "actor", "priority", "rationale", "measures", "goal_ids", "depends_on", "language", "authority",
                                                    "conditions", "info_status", "sources"), "item")
        statement = check.text(given["statement"], "statement", 8000)
        authority = given.pop("authority", None)
        lang = given.get("language") or nt.detect_language(statement, minimum=2) or "en"
        verbs = nt.modals(statement, lang) if lang in nt.LANGUAGES else []
        if "sources" not in given:
            given["sources"] = [{"document_id": "structured-input", "sha256": digest(statement), "quote": statement, "location": f"items[{index}].statement", "authority": authority}]
        issues: list[dict[str, Any]] = []
        if verbs:
            base, issues = self._build(statement, lang, verbs, ())
            derived = base.to_dict()
            if "modality" in given:
                derived["kind"], derived["info_status"], issues = _KIND.get(given["modality"], derived["kind"]), "stated", []
            merged = {**derived, **given}
        else:
            merged = {"kind": "requirement" if "modality" in given else "fact", "modality": None, "language": lang if lang in nt.LANGUAGES else None, **given}
            if "modality" in given and "kind" not in given:
                merged["kind"] = _KIND.get(given["modality"], "fact")
        merged.pop("id", None)
        return Requirement.from_mapping(merged, default_id="REQ-0"), issues


    def reread(self, old: Optional[Mapping[str, Any]], value: Mapping[str, Any], authority: Optional[str]) -> dict[str, Any]:
        """An edited or new requirement. When its statement changes, everything read from the old wording is read again,
        and the edit itself is added as a source: the original document no longer holds these exact words."""
        kept = {k: v for k, v in (old or {}).items() if k in ("id", "goal_ids", "depends_on", "derived_from", "priority", "rationale", "sources", "language")}
        explicit = {k: v for k, v in value.items() if k not in ("id", "statement")}
        item = {k: v for k, v in explicit.items() if k not in ("derived_from",)}
        read, _ = self._item(0, {"statement": value["statement"], **({"language": kept["language"]} if kept.get("language") and "language" not in item else {}), **item})
        out = {**read.to_dict(), **{k: v for k, v in kept.items() if k not in ("sources", "language")}, **explicit, "id": value.get("id", kept.get("id"))}
        if "sources" not in explicit:
            edit = {"document_id": "specification-edit", "sha256": digest(value["statement"]), "quote": value["statement"], "location": "edit", "authority": authority}
            out["sources"] = [*kept.get("sources", ()), edit]
        return out


def _clean(text: str) -> str:
    return _NEUTRAL.sub(" ", text).strip()


def _where(doc: SourceDocument, start: int, end: int) -> dict[str, Any]:
    return {"document_id": doc.document_id, "sha256": doc.sha256, "start": start, "end": end}


def _merge_identical(found: list[Requirement], new: Requirement, issues: Sequence[Mapping[str, Any]], findings: list[dict[str, Any]]) -> list[Requirement]:
    """Append with a stable id. Only word-for-word identical statements share one entry, and then every source is kept."""
    key = new.statement.casefold().rstrip(". ")
    for i, old in enumerate(found):
        if old.statement.casefold().rstrip(". ") == key and old.modality == new.modality:
            data = old.to_dict()
            data["sources"] += [s for s in new.to_dict()["sources"] if s not in data["sources"]]
            findings.append(finding("repeated_statement", "info", "The same statement occurs more than once; all its sources are kept.", subject=old.id, definitive=True))
            return [*found[:i], Requirement.from_mapping(data), *found[i + 1:]]
    rid = f"REQ-{len(found) + 1:04d}"
    findings.extend(finding(i["code"], i["severity"], i["message"], subject=rid, question=i["question"]) for i in issues)
    return [*found, new.with_id(rid)]


__all__ = ["Elicitor"]

"""Structure of a contract text and differences in meaning between two versions.

Clauses, defined parties, duties, periods, references and unclear terms, each with its exact place.  Hypotheses are answered in
the three document-level classes of ContractNLI (Koreeda & Manning 2021) by comparing wording; "entailed" means that the text
says it, never that it is valid or enforceable.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Mapping, Sequence
from typing import Any, Optional

from src.utils import normative_text as nt

from .legal_norms import candidates
from .legal_types import LegalSettings, load_template
from .modules.evidence_validation import compare_numbers, other_statement, position
from .utils.legal_errors import LegalLimitError
from .utils.legal_helpers import check, finding, term_pattern, text_digest

_NUMBERED = re.compile(r"^[ \t]*(?:(?:article|section|clause|artikel|clausule|§)\s*)?(?P<n>\d{1,3}(?:\.\d{1,3}){0,4})[.):]?[ \t]+(?P<title>\S.*)$", re.I | re.M)
_PARTY = re.compile(r"\(\s*(?:the|de|het|hierna(?:\s+te\s+noemen)?:?|hereinafter(?:\s+referred\s+to\s+as)?,?)?\s*(?:the\s+|de\s+)?[\"“'‘](?P<name>[^\"”'’]{2,60})[\"”'’]\s*\)", re.I)
_REFERENCE = re.compile(r"\b(?:clause|section|article|artikel|clausule|paragraph|lid)s?\s+(?P<n>\d{1,3}(?:\.\d{1,3}){0,4})", re.I)
_FOREIGN = re.compile(r"^\s*(?:\(\d+\)\s*)?(?:of|van)\s+(?:the|de|het)\s+(?!agreement|contract|overeenkomst|this)", re.I)


class ContractAnalyzer:
    def __init__(self, settings: LegalSettings) -> None:
        self._s = settings
        t = load_template("contract_review.yaml")
        self._types = tuple((k, term_pattern(tuple(v))) for k, v in t["clause_types"].items())
        self._unclear = term_pattern(tuple(t["unclear_terms"]))

    # ------------------------------------------------------------------ one contract
    def analyse(self, raw: Any) -> dict[str, Any]:
        doc = self.parse(raw)
        findings: list[dict[str, Any]] = []
        numbers = {c["number"] for c in doc["clauses"] if c["number"]}
        for c in doc["clauses"]:
            for m in _REFERENCE.finditer(c["text"]):
                if not _FOREIGN.match(c["text"][m.end():]):
                    c["references"].append(m.group("n"))
                    if numbers and m.group("n") not in numbers:
                        findings.append(finding("unresolved_reference", f"Refers to {m.group(0)}, which does not occur in this text.", subject=c["clause_id"], review=True,
                                                evidence={"start": c["start"] + m.start(), "end": c["start"] + m.end()}))
            for m in self._unclear.finditer(c["text"]):
                findings.append(finding("unclear_term", f"'{m.group(0)}' leaves room for different readings.", subject=c["clause_id"], evidence={"start": c["start"] + m.start(), "end": c["start"] + m.end()}))
            for o in c["obligations"]:
                if o["bearer"] is None:
                    findings.append(finding("missing_bearer", "It is not stated who has this duty.", subject=c["clause_id"], review=True, evidence={k: o["anchor"][k] for k in ("start", "end")}))
        if not doc["parties"]:
            findings.append(finding("parties_not_found", "No defined parties were recognised.", review=True))
        if doc["language"] is None:
            findings.append(finding("undetermined_language", "The language could not be determined; duties were not read.", review=True))
        present = {t for c in doc["clauses"] for t in c["types"]}
        return {**doc, "findings": findings, "clause_types": {k: k in present for k, _ in self._types},
                "note": "A clause type marked false was not recognised in this text. That does not show that the parties agreed nothing about it."}

    def parse(self, raw: Any) -> dict[str, Any]:
        """``{document_id, version, text, language?, sha256?}`` split into clauses with anchors."""
        d = check.fields(raw, ("document_id", "text"), ("version", "language", "sha256", "complete"), "contract")
        text = check.text(d["text"], "text", self._s.limits.max_document_chars)
        sha = text_digest(text)
        if d.get("sha256") not in (None, sha):
            raise check.fail("The contract text does not match its stated SHA-256", "sha256")
        language = None if d.get("language") is None else check.one_of(d["language"], nt.LANGUAGES, "language")
        language = language or nt.detect_language(text)
        clauses = []
        for number, start, end, title in self._split(text):
            body = text[start:end]
            clauses.append({"clause_id": f"C{len(clauses) + 1}", "number": number, "title": title, "start": start, "end": end, "text": body, "types": [k for k, p in self._types if p.search(body)],
                            "obligations": candidates(body, language, base=start) if language else [], "references": []})
            if len(clauses) > self._s.limits.max_clauses:
                raise LegalLimitError("Too many clauses", context={"maximum": self._s.limits.max_clauses})
        parties = [{"name": m.group("name"), "start": m.start("name"), "end": m.end("name")} for m in _PARTY.finditer(text)]
        unique = list({p["name"].casefold(): p for p in reversed(parties)}.values())[::-1]
        return {"document_id": check.identifier(d["document_id"], "document_id"), "version": check.text(d.get("version", "1"), "version", 80), "sha256": sha, "language": language,
                "complete": check.boolean(d.get("complete", False), "complete"), "parties": sorted(unique, key=lambda p: p["start"]), "clauses": clauses}

    @staticmethod
    def _split(text: str) -> list[tuple[Optional[str], int, int, Optional[str]]]:
        """Numbered clauses; without numbering, paragraphs. The text before the first number is the preamble."""
        marks = [m for m in _NUMBERED.finditer(text)]
        if len(marks) < 2:
            out, pos = [], 0
            for part in re.split(r"(\n\s*\n)", text):
                if part.strip():
                    lead = len(part) - len(part.lstrip())
                    out.append((None, pos + lead, pos + len(part.rstrip()), None))
                pos += len(part)
            return out
        rows: list[tuple[Optional[str], int, int, Optional[str]]] = []
        if text[:marks[0].start()].strip():
            rows.append((None, len(text) - len(text.lstrip()), len(text[:marks[0].start()].rstrip()), "preamble"))
        for m, following in zip(marks, [*marks[1:], None]):
            end = len(text[:following.start() if following else len(text)].rstrip())
            title = m.group("title").strip()
            rows.append((m.group("n"), m.start(), end, title if len(title) <= 80 and not title.endswith((".", ";", ",")) else None))
        return rows

    # ------------------------------------------------------------------ hypotheses
    def hypotheses(self, doc: Mapping[str, Any], raw: Any) -> list[dict[str, Any]]:
        cfg, out = self._s.contracts, []
        for i, item in enumerate(check.sequence(raw, 0, self._s.limits.max_claims, "hypotheses")):
            text, lang = check.text(item, "hypothesis", 4000), doc["language"]
            row: dict[str, Any] = {"index": i, "status": "undetermined", "clause_id": None, "anchor": None, "reason": "the languages differ or were not recognised"}
            out.append(row)
            if lang is None or (nt.detect_language(text) or lang) != lang:
                continue
            words, best = nt.content_words(text, lang), (0.0, None, None)
            for c in doc["clauses"]:
                for seg in nt.segment(c["text"]):
                    share = len(words & nt.content_words(seg.text, lang)) / len(words) if words else 0.0
                    if share > best[0]:
                        best = (share, c, seg)
            share, clause, seg = best
            if clause is None or share <= cfg.hypothesis_absent:
                row.update(status="not_mentioned" if doc["complete"] else "undetermined", reason="no clause deals with this" if doc["complete"] else "no clause deals with this, but the text was not stated to be complete")
                continue
            assert seg is not None
            row.update(clause_id=clause["clause_id"], anchor={"start": clause["start"] + seg.start, "end": clause["start"] + seg.end, "quote": seg.text})
            relation = _relation(text, seg.text, lang)
            row.update(status=relation[0], reason=relation[1])
        return out

    # ------------------------------------------------------------------ two versions
    def compare(self, old_raw: Any, new_raw: Any) -> dict[str, Any]:
        old, new = self.parse(old_raw), self.parse(new_raw)
        lang = old["language"] or "en"
        if old["language"] != new["language"]:
            return {"status": "undetermined", "reason": "the versions are not in the same recognised language", "added": [], "removed": [], "changed": [], "unchanged": 0, "from": _ref(old), "to": _ref(new)}
        words_old, words_new = ({c["clause_id"]: nt.content_words(c["text"], lang) for c in d["clauses"]} for d in (old, new))
        scored = sorted(((nt.similarity(words_old[a["clause_id"]], words_new[b["clause_id"]]) + (0.1 if a["number"] and a["number"] == b["number"] else 0.0) + (0.2 if a["title"] and a["title"] == b["title"] else 0.0),
                          a["clause_id"], b["clause_id"]) for a in old["clauses"] for b in new["clauses"]), key=lambda t: (-t[0], t[1], t[2]))
        pairs, used = {}, set()
        for score, a, b in scored:
            if score >= self._s.contracts.clause_similarity and a not in pairs and b not in used:
                pairs[a] = b
                used.add(b)
        by_new, changed, unchanged = {c["clause_id"]: c for c in new["clauses"]}, [], 0
        for c in old["clauses"]:
            if c["clause_id"] not in pairs:
                continue
            other = by_new[pairs[c["clause_id"]]]
            differences = _differences(c, other, lang)
            if differences:
                changed.append({"from": _place(c), "to": _place(other), "differences": differences, "affects_duties": any(d["kind"] != "wording" and d["kind"] != "moved" for d in differences)})
            else:
                unchanged += 1
        return {"status": "compared", "from": _ref(old), "to": _ref(new), "added": [{**_place(c), "text": c["text"], "obligations": len(c["obligations"])} for c in new["clauses"] if c["clause_id"] not in used],
                "removed": [{**_place(c), "text": c["text"], "obligations": len(c["obligations"])} for c in old["clauses"] if c["clause_id"] not in pairs], "changed": changed, "unchanged": unchanged,
                "note": "Clauses are matched by wording. A clause that was rewritten completely appears as removed and added."}


def _differences(a: Mapping[str, Any], b: Mapping[str, Any], lang: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    strip = re.compile(r"^\s*(?:\w+\s+)?[\d.]+[.):]?\s*")
    left, right = (" ".join(strip.sub("", x["text"]).split()) for x in (a, b))
    if left == right:
        return [{"kind": "moved", "from": a["number"], "to": b["number"]}] if a["number"] != b["number"] else []
    kinds = [[o["kind"] for o in x["obligations"]] for x in (a, b)]
    if kinds[0] != kinds[1]:
        out.append({"kind": "duty", "from": kinds[0], "to": kinds[1]})
    limits = [[(q["text"], q["relation"]) for o in x["obligations"] for q in o["limits"]] or [(q.text, q.comparator) for q in nt.quantities(strip.sub("", x["text"]))] for x in (a, b)]
    if limits[0] != limits[1]:
        out.append({"kind": "limit", "from": [list(x) for x in limits[0]], "to": [list(x) for x in limits[1]]})
    dates = [[t for _, _, t in nt.date_spans(x["text"])] for x in (a, b)]
    if dates[0] != dates[1]:
        out.append({"kind": "date", "from": dates[0], "to": dates[1]})
    for name in ("conditions", "exceptions", "overrides", "bearer"):
        held = [[o[name] for o in x["obligations"]] for x in (a, b)]
        if held[0] != held[1]:
            out.append({"kind": name.rstrip("s") if name != "bearer" else "bearer", "from": held[0], "to": held[1]})
    words = [nt.words(left), nt.words(right)]
    if not out or set(words[0]) != set(words[1]):
        out.append({"kind": "wording", "removed": sorted(set(words[0]) - set(words[1])), "added": sorted(set(words[1]) - set(words[0]))})
    return out


def _relation(claim: str, sentence: str, lang: str) -> tuple[str, str]:
    other = other_statement(claim, sentence, lang)
    if other is not None:
        return "undetermined", other
    a, b = position(claim, lang), position(sentence, lang)
    if a and b and a != b:
        return "contradicted", f"the hypothesis states a {a} and the clause a {b}"
    if a != b:
        return "undetermined", "only one of the two states a recognised duty, ban or freedom"
    numbers, why = compare_numbers(claim, sentence, lang)
    if numbers != "agree":
        return "contradicted" if numbers == "contradicts" else "undetermined", why
    words = nt.content_words(claim, lang)
    limits = [c.text for c in nt.conditions(sentence, lang) if nt.content_words(c.text, lang) - words]
    if limits:
        return "undetermined", f"the clause applies only with: {'; '.join(limits)}"
    return "entailed", "the clause says this in nearly the same words"


def _place(c: Mapping[str, Any]) -> dict[str, Any]:
    return {k: c[k] for k in ("clause_id", "number", "title", "start", "end")}


def _ref(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: d[k] for k in ("document_id", "version", "sha256", "language", "complete")}


def deadlines(clauses: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Periods and dates inside duties, as candidates for whoever schedules them."""
    out = []
    for c in clauses:
        for o in c["obligations"]:
            periods = [q["text"] for q in o["limits"] if q["unit"] in ("s", "min", "h", "d", "week", "month", "year")]
            if periods or o["dates"]:
                out.append({"clause_id": c["clause_id"], "bearer": o["bearer"], "periods": periods, "dates": o["dates"], "starts_with": o["conditions"], "anchor": o["anchor"], "status": "candidate"})
    return out


__all__ = ["ContractAnalyzer", "deadlines"]

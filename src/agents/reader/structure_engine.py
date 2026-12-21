"""Document structure, requirement and consistency extraction for the Reader.

Takes a document the ``ParserEngine`` produced and reports what it contains, without interpreting beyond what the text says:
sections, tables, cross-references, requirement statements, quantities, declared gaps and *candidate* inconsistencies. It is
rule-based and deterministic: the same document always gives the same report, nothing is sent anywhere and no model is used.

Information states. Every item says which of these it is, so a reader of the report never has to guess:

``raw``        the document ``content`` itself; every item carries character offsets into it.
``stated``     said literally in the text (a heading, a sentence containing "shall", a number with its unit).
``uncertain``  stated, but hedged in the text itself ("approximately", "typically", "to be confirmed") or read from a
               source the parser flagged as degraded.
``inferred``   derived by this engine from stated items: a unit conversion, a reference resolved to its target, a
               contradiction candidate. Inferred items list what they were derived from.
``missing``    something the document itself says is absent or does not provide: a placeholder ("TBD"), a reference whose
               target is not defined in this document, an empty table cell, a heading with no content.

What a contradiction *candidate* is: two statements about similar things whose numbers cannot both hold (different exact
values for the same quantity; a lower bound above an upper bound; a requirement that something shall and shall not happen).
Similarity is lexical, so a candidate is a pointer for a person or a domain-aware agent to check, never a finding. The
engine does not decide which statement is right, and it cannot see a contradiction that is phrased differently enough.

Not done: no coreference resolution, no negation scope beyond the modal verbs listed here, no unit systems beyond the
table in this module, no European decimal commas, no image or OCR content. A document longer than ``max_content_chars`` is
analysed up to that length and says so.
"""
from __future__ import annotations

__version__ = "1.0.0"

import re
import time
from bisect import bisect_right
from hashlib import sha1
from itertools import combinations
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .utils.config_loader import get_config_section
from .utils.reader_error import ReaderCancelledError, ReaderTimeoutError
from .utils.reader_helpers import coerce_float, coerce_int
from logs.logger import get_logger  # pyright: ignore[reportMissingImports]

logger = get_logger("Structure Engine")

# ---------------------------------------------------------------------------------------------------------------------
# Vocabulary. Small on purpose: every entry is something the engine can honestly act on.
# ---------------------------------------------------------------------------------------------------------------------

# unit -> (dimension, factor to the dimension's base unit). Temperature offsets are not applied: compared only within a unit.
_UNITS: Dict[str, Tuple[str, float]] = {
    "mm": ("length", 1e-3), "cm": ("length", 1e-2), "m": ("length", 1.0), "km": ("length", 1e3), "ft": ("length", 0.3048),
    "ml": ("volume", 1e-3), "l": ("volume", 1.0), "m3": ("volume", 1e3),
    "mg": ("mass", 1e-6), "g": ("mass", 1e-3), "kg": ("mass", 1.0), "t": ("mass", 1e3), "lb": ("mass", 0.45359237),
    "ms": ("time", 1e-3), "s": ("time", 1.0), "min": ("time", 60.0), "h": ("time", 3600.0),
    "pa": ("pressure", 1.0), "kpa": ("pressure", 1e3), "mpa": ("pressure", 1e6), "mbar": ("pressure", 100.0), "bar": ("pressure", 1e5), "psi": ("pressure", 6894.757293168),
    "hz": ("frequency", 1.0), "khz": ("frequency", 1e3), "mhz": ("frequency", 1e6), "ghz": ("frequency", 1e9),
    "mv": ("voltage", 1e-3), "v": ("voltage", 1.0), "kv": ("voltage", 1e3),
    "ma": ("current", 1e-3), "a": ("current", 1.0),
    "mw": ("power", 1e-3), "w": ("power", 1.0), "kw": ("power", 1e3),
    "j": ("energy", 1.0), "kj": ("energy", 1e3), "wh": ("energy", 3600.0), "kwh": ("energy", 3.6e6),
    "l/min": ("volume_flow", 1e-3 / 60), "l/s": ("volume_flow", 1e-3), "m3/h": ("volume_flow", 1 / 3600), "ml/min": ("volume_flow", 1e-6 / 60),
    "m/s": ("speed", 1.0), "km/h": ("speed", 1 / 3.6),
    "%": ("percent", 1.0), "°c": ("temperature_c", 1.0), "degc": ("temperature_c", 1.0), "k": ("temperature_k", 1.0), "°f": ("temperature_f", 1.0),
    "°": ("angle_deg", 1.0), "deg": ("angle_deg", 1.0), "db": ("level_db", 1.0), "rpm": ("rotational_speed", 1.0),
}
_UNIT_PATTERN = "|".join(re.escape(u) for u in sorted({*_UNITS, "L/min", "L/s", "l/min", "l/s", "°C", "°F", "Hz", "kHz", "MHz", "GHz", "Pa", "kPa", "MPa", "kWh", "Wh", "kW", "mW", "mV", "kV", "mA", "kJ", "mL/min", "mbar", "dB", "°"}, key=len, reverse=True))
# Units that are also ordinary words or labels ("3 a", "5 s" in "5 s"?) are accepted only in their canonical spelling.
_CANONICAL_CASE = {"v": "V", "a": "A", "w": "W", "j": "J", "k": "K", "l": "L", "m": "m", "s": "s", "g": "g", "h": "h", "t": "t"}
_NUMBER = r"[-+\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
_QUANTITY = re.compile(rf"(?P<num>{_NUMBER})\s?(?P<unit>{_UNIT_PATTERN})(?![A-Za-z0-9])", re.IGNORECASE)


def _quantities(text: str, start: int = 0, end: Optional[int] = None) -> Iterable["re.Match[str]"]:
    for match in _QUANTITY.finditer(text, start, len(text) if end is None else end):
        unit = match.group("unit")
        wanted = _CANONICAL_CASE.get(unit.lower())
        if wanted is not None and unit != wanted:
            continue
        yield match


_LOWER = re.compile(r"\b(?:at least|minimum|min\.?|no less than|not less than|greater than or equal to|more than|greater than|above|over)\b|\u2265|>=|>", re.IGNORECASE)
_UPPER = re.compile(r"\b(?:at most|maximum|max\.?|no more than|not more than|not exceed(?:ing)?|less than or equal to|up to|less than|below|under)\b|\u2264|<=|<", re.IGNORECASE)
_STRICT = re.compile(r"\b(?:more than|greater than|above|over|less than|below|under)\b|(?<![<>])[<>](?!=)", re.IGNORECASE)
_EXACT = re.compile(r"\b(?:exactly|equal to|equals)\b|=", re.IGNORECASE)
_COMPARATOR_WORDS = frozenset("""least most minimum maximum exactly exceed exceeding equal equals above below under over greater less more than
    approximately about around roughly typically usually generally nominal nominally""".split())

_MODALS: Tuple[Tuple[re.Pattern, str, str], ...] = (
    (re.compile(r"\b(?:shall|must|will|may|should|can)\s+not\b|\bmust\s+never\b|\bshall\s+never\b|\bis\s+not\s+(?:allowed|permitted)\b|\bare\s+not\s+(?:allowed|permitted)\b|\bis\s+prohibited\b|\bare\s+prohibited\b|\bprohibited\s+from\b|\bforbidden\b", re.IGNORECASE), "prohibited", "prohibited"),
    (re.compile(r"\bshall\b|\bmust\b|\b(?:is|are)\s+required\s+to\b|\brequired\s+to\b|\bis\s+to\s+be\b|\bare\s+to\s+be\b", re.IGNORECASE), "mandatory", "mandatory"),
    (re.compile(r"\bshould\b|\bought\s+to\b|\brecommended\b", re.IGNORECASE), "recommended", "recommended"),
    (re.compile(r"\bmay\b|\bis\s+permitted\b|\bis\s+allowed\b|\bare\s+allowed\b|\bare\s+permitted\b", re.IGNORECASE), "permitted", "permitted"),
)
_MODAL_WORD = re.compile(r"\b(?:shall|must|should|may|can|will|not|never|required|permitted|allowed|prohibited)\b", re.IGNORECASE)
_HEDGE = re.compile(r"\b(?:approximately|approx\.?|about|around|roughly|circa|nominally|typically|usually|generally|probably|possibly|might|likely|estimated|to be confirmed|tbc)\b|[~\u2248]", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"\b(?:TBD|TBC|TBA|TBS|to be determined|to be confirmed|to be defined|to be agreed|not yet (?:defined|specified|decided))\b|\[\s*(?:\.{3}|\u2026|\?+|tbd|tbc|\s)?\s*\]|\bX{2,}\b|\?{3,}", re.IGNORECASE)
_STOP = frozenset("""the and for with that this from into onto over under than then when where which while within without each every any all both
    per its their there these those such also only more most less least not are was were has have had been being but can will may shall must should
    may use used using need needs""".split())
_ABBREVIATIONS = frozenset({"e.g", "i.e", "etc", "fig", "figs", "no", "nos", "approx", "vs", "cf", "eq", "eqs", "sec", "ref", "refs", "dr", "mr", "mrs", "ms", "inc", "ltd", "al"})

_REFERENCE = re.compile(r"\b(?P<kind>Tables?|Figures?|Fig\.|Sections?|Sec\.|Clauses?|Appendix|Appendices|Annex|Equations?|Eq\.)\s*(?P<label>[A-Z]?\d+(?:\.\d+)*[a-z]?|[A-Z](?![a-z]))|\u00a7\s*(?P<sym>\d+(?:\.\d+)*)", re.IGNORECASE)
_DEFINITION = re.compile(r"^\s*(?P<kind>Table|Figure|Fig\.|Appendix|Annex|Equation)\s+(?P<label>[A-Z]?\d+(?:\.\d+)*[a-z]?|[A-Z])\s*[:.\u2013\u2014-]", re.IGNORECASE)
_NUMBERED_HEADING = re.compile(r"^(?P<num>(?:\d+\.)*\d+)\.?\s+(?P<title>[A-Z\u00c0-\u017f][^\n]{0,100})$")
_MD_HEADING = re.compile(r"^(?P<marks>#{1,6})\s+(?P<title>\S[^\n]*?)\s*#*\s*$")
_MD_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\(?[a-z0-9]{1,3}[.)])\s+")

_KIND = {"table": "table", "tables": "table", "figure": "figure", "figures": "figure", "fig.": "figure", "section": "section", "sections": "section", "sec.": "section",
         "clause": "section", "clauses": "section", "\u00a7": "section", "appendix": "appendix", "appendices": "appendix", "annex": "appendix", "equation": "equation", "equations": "equation", "eq.": "equation"}


def _stable_id(prefix: str, text: str, seen: Dict[str, int]) -> str:
    base = f"{prefix}-{sha1(' '.join(text.lower().split()).encode('utf-8')).hexdigest()[:10]}"
    count = seen.get(base, 0)
    seen[base] = count + 1
    return base if count == 0 else f"{base}.{count + 1}"


def _tokens(text: str, extra_stop: Iterable[str] = ()) -> frozenset:
    stop = _STOP.union(extra_stop)
    return frozenset(w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in stop and w not in _UNITS)


class _Locator:
    """Maps a character offset to the line it is on and to the innermost native block (SLDC block, SPT element...) holding it."""

    def __init__(self, content: str, blocks: Sequence[Mapping[str, Any]]) -> None:
        self.line_starts = [0] + [m.end() for m in re.finditer("\n", content)]
        ordered = sorted((dict(b) for b in blocks if isinstance(b, Mapping) and "start" in b and "end" in b), key=lambda b: (b["start"], -b["end"]))
        self.blocks = ordered
        self.starts = [b["start"] for b in ordered]
        self.parent: List[int] = []
        stack: List[int] = []
        for index, block in enumerate(ordered):
            while stack and ordered[stack[-1]]["end"] < block["end"] and ordered[stack[-1]]["end"] <= block["start"]:
                stack.pop()
            while stack and not (ordered[stack[-1]]["start"] <= block["start"] and block["end"] <= ordered[stack[-1]]["end"]):
                stack.pop()
            self.parent.append(stack[-1] if stack else -1)
            stack.append(index)

    def line(self, offset: int) -> int:
        return bisect_right(self.line_starts, offset)

    def block_at(self, start: int, end: int) -> Optional[Mapping[str, Any]]:
        index = bisect_right(self.starts, start) - 1
        while index >= 0:
            block = self.blocks[index]
            if block["start"] <= start and max(start, end - 1) <= max(block["end"], block["start"]):
                return block
            index = self.parent[index]
        return None

    def source(self, start: int, end: int, document: str) -> Dict[str, Any]:
        found = self.block_at(start, end)
        result: Dict[str, Any] = {"document": document, "start": start, "end": end, "line_start": self.line(start), "line_end": self.line(max(start, end - 1))}
        if found is not None:
            result.update({"block_id": found.get("id"), "block_kind": found.get("kind"), "block_path": found.get("path")})
        return result


class StructureEngine:
    """Rule-based structure and requirement extraction. Thread-safe: no state is kept between calls."""

    def __init__(self) -> None:
        section = get_config_section("structure_engine") or {}
        known = {"max_content_chars", "max_items", "max_pair_checks", "max_candidates", "similarity_threshold", "relative_tolerance", "sentence_max_chars", "check_every"}
        unknown = sorted(set(section) - known)
        if unknown:
            logger.warning("structure_engine ignores unknown config keys: %s", unknown)
        self.max_content_chars = coerce_int(section.get("max_content_chars", 5_000_000), 5_000_000, minimum=1_000)
        self.max_items = coerce_int(section.get("max_items", 2000), 2000, minimum=1)
        self.max_pair_checks = coerce_int(section.get("max_pair_checks", 200_000), 200_000, minimum=1)
        self.max_candidates = coerce_int(section.get("max_candidates", 2000), 2000, minimum=1)
        self.similarity_threshold = min(1.0, max(0.1, coerce_float(section.get("similarity_threshold", 0.6), 0.6)))
        self.relative_tolerance = max(0.0, coerce_float(section.get("relative_tolerance", 1e-6), 1e-6))
        self.sentence_max_chars = coerce_int(section.get("sentence_max_chars", 1500), 1500, minimum=100)
        self.check_every = coerce_int(section.get("check_every", 256), 256, minimum=1)

    # ------------------------------------------------------------------ public

    def capabilities(self) -> Dict[str, Any]:
        return {
            "engine_version": __version__,
            "extracts": ["sections", "tables", "requirements", "quantities", "references", "gaps", "contradiction_candidates"],
            "information_states": ["raw", "stated", "inferred", "uncertain", "missing"],
            "contradiction_kinds": ["numeric_mismatch", "bound_conflict", "modal_conflict"],
            "method": "rule-based text analysis; candidates are leads to verify, not verdicts",
            "limits": {"max_content_chars": self.max_content_chars, "max_items": self.max_items, "max_pair_checks": self.max_pair_checks,
                       "max_candidates": self.max_candidates, "similarity_threshold": self.similarity_threshold},
        }

    def analyze(self, document: Mapping[str, Any], *, should_cancel: Optional[Callable[[], bool]] = None,
                deadline_seconds: Optional[float] = None) -> Dict[str, Any]:
        """Analyse one Reader document; see the module docstring for the shape of the report."""
        return self.analyze_many([document], should_cancel=should_cancel, deadline_seconds=deadline_seconds)["documents"][0]

    def analyze_many(self, documents: Sequence[Mapping[str, Any]], *, should_cancel: Optional[Callable[[], bool]] = None,
                     deadline_seconds: Optional[float] = None) -> Dict[str, Any]:
        """Analyse several documents and look for candidate inconsistencies across all of them."""
        started = time.monotonic()
        state = {"ticks": 0}

        def tick() -> None:
            state["ticks"] += 1
            if state["ticks"] % self.check_every:
                return
            if should_cancel is not None and should_cancel():
                raise ReaderCancelledError("structure_analysis")
            if deadline_seconds is not None and time.monotonic() - started > deadline_seconds:
                raise ReaderTimeoutError("structure_analysis", float(deadline_seconds))

        reports = [self._analyze_one(doc, tick) for doc in documents]
        statements = [s for report in reports for s in report.pop("_statements")]
        candidates, checks, pair_limits = self._contradictions(statements, tick)
        # candidates are attached to the report of the document holding the first statement and listed again across documents
        by_document: Dict[str, List[Dict[str, Any]]] = {}
        for candidate in candidates:
            for side in ("a", "b"):
                by_document.setdefault(candidate[side]["source"]["document"], []).append(candidate)
        for report in reports:
            own = by_document.get(report["source"]["path"], [])
            unique = {c["id"]: c for c in own}
            report["contradiction_candidates"] = list(unique.values())[: self.max_items]
            report["information_states"]["inferred"] += len(report["contradiction_candidates"])
        cross = [c for c in candidates if c["a"]["source"]["document"] != c["b"]["source"]["document"]]
        return {"documents": reports, "cross_document_candidates": cross[: self.max_items], "pair_checks": checks, "limits": pair_limits,
                "engine_version": __version__, "elapsed_seconds": round(time.monotonic() - started, 6)}

    # ----------------------------------------------------------------- one document

    def _analyze_one(self, document: Mapping[str, Any], tick: Callable[[], None]) -> Dict[str, Any]:
        content = str(document.get("content") or "")
        metadata = document.get("metadata") or {}
        parser_metadata = metadata.get("parser_metadata") or {}
        path = str(document.get("source") or document.get("filename") or "document")
        limits: List[str] = []
        if len(content) > self.max_content_chars:
            content = content[: self.max_content_chars]
            limits.append(f"content_truncated_to_{self.max_content_chars}_characters")
        blocks = [b for b in (parser_metadata.get("blocks") or ()) if isinstance(b, Mapping)]
        locator = _Locator(content, blocks)
        degraded = any(w in (document.get("warnings") or ()) for w in ("lossy_decode_fallback_used", "binary_signature_detected"))
        seen: Dict[str, int] = {}

        sections = self._sections(content, blocks, locator, path, seen, tick)
        tables = self._tables(content, document, blocks, locator, path, seen, tick)
        definitions = self._definitions(content, sections, tables, tick)
        sentences = list(self._sentences(content, tick))
        requirements, quantities, statements, gaps = self._statements(content, sentences, locator, sections, path, seen, degraded, tick, tables)
        references = self._references(content, definitions, locator, path, seen, gaps, tick)
        for section in sections:
            self._empty_section_gap(section, sections, content, locator, path, seen, gaps)
        for table in tables:
            if table["empty_cells"]:
                gaps.append({"id": _stable_id("gap", f"table-empty {table['id']}", seen), "kind": "empty_table_cells", "state": "missing",
                             "text": f"{table['empty_cells']} empty cell(s) in table {table['id']}", "source": table["source"]})

        def capped(name: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if len(items) > self.max_items:
                limits.append(f"{name}_truncated_at_{self.max_items}_of_{len(items)}")
            return items[: self.max_items]

        states = {"raw": len(content), "stated": 0, "inferred": 0, "uncertain": 0, "missing": 0}
        report: Dict[str, Any] = {
            "engine_version": __version__,
            "source": {"path": path, "raw_sha256": metadata.get("raw_sha256"), "content_sha256": metadata.get("content_sha256"), "char_count": len(content),
                       "native_format": (parser_metadata.get("native") or {}).get("format_id")},
            "sections": capped("sections", sections), "tables": capped("tables", tables), "references": capped("references", references),
            "requirements": capped("requirements", requirements), "quantities": capped("quantities", quantities), "gaps": capped("gaps", gaps),
            "contradiction_candidates": [], "limits": limits,
            "not_done": ["coreference", "negation beyond listed modals", "units outside the built-in table", "decimal commas", "images and OCR"],
            "_statements": statements,
        }
        for key in ("sections", "tables", "references", "requirements", "quantities", "gaps"):
            for item in report[key]:
                states[item.get("state", "stated")] = states.get(item.get("state", "stated"), 0) + 1
        report["information_states"] = states
        return report

    # ---------------------------------------------------------------- sections

    def _sections(self, content: str, blocks: Sequence[Mapping[str, Any]], locator: _Locator, path: str, seen: Dict[str, int], tick) -> List[Dict[str, Any]]:
        found: List[Dict[str, Any]] = []
        native_headings = [b for b in blocks if b.get("kind") == "heading"]
        if native_headings:
            for block in native_headings:
                tick()
                title = content[block["start"]:block["end"]].strip()
                numbered = _NUMBERED_HEADING.match(title)
                found.append({"level": int(block.get("level") or 1), "title": title, "number": numbered.group("num") if numbered else None,
                              "start": block["start"], "end": block["end"], "basis": "native_heading_block"})
        else:
            offset = 0
            for line in content.split("\n"):
                tick()
                start, offset = offset, offset + len(line) + 1
                if len(line) > 140 or not line.strip():
                    continue
                md = _MD_HEADING.match(line)
                if md:
                    title = md.group("title").strip()
                    numbered = re.match(r"^((?:\d+\.)*\d+)\.?\s+\S", title)
                    found.append({"level": len(md.group("marks")), "title": title, "number": numbered.group(1) if numbered else None, "start": start, "end": start + len(line), "basis": "markdown_heading"})
                    continue
                numbered = _NUMBERED_HEADING.match(line.strip())
                if numbered and not line.rstrip().endswith((".", ";", ",")) and not _BULLET.match(line) and "\t" not in line:
                    found.append({"level": numbered.group("num").count(".") + 1, "title": line.strip(), "number": numbered.group("num"), "start": start, "end": start + len(line), "basis": "numbered_line"})
        for index, item in enumerate(found):
            nxt = next((later["start"] for later in found[index + 1:] if later["level"] <= item["level"]), len(content))
            item.update({"id": _stable_id("sec", item["title"], seen), "state": "stated", "body_end": nxt,
                         "source": locator.source(item["start"], item["end"], path)})
        return found

    @staticmethod
    def _empty_section_gap(section: Dict[str, Any], sections: List[Dict[str, Any]], content: str, locator: _Locator, path: str, seen: Dict[str, int], gaps: List[Dict[str, Any]]) -> None:
        following = next((s for s in sections if s["start"] > section["start"]), None)
        if following is not None and following["level"] > section["level"]:
            return                                              # a heading that only introduces its subsections is not missing content
        own_end = following["start"] if following is not None else section["body_end"]
        if not content[section["end"]:own_end].strip():
            gaps.append({"id": _stable_id("gap", f"empty-section {section['id']}", seen), "kind": "empty_section", "state": "missing",
                         "text": f"section '{section['title']}' has no content before the next heading", "source": section["source"]})

    # ------------------------------------------------------------------ tables

    def _tables(self, content: str, document: Mapping[str, Any], blocks: Sequence[Mapping[str, Any]], locator: _Locator, path: str, seen: Dict[str, int], tick) -> List[Dict[str, Any]]:
        spans: List[Tuple[int, int, str]] = []
        native = [b for b in blocks if str(b.get("kind", "")).endswith("table")]
        if native:
            spans = [(b["start"], b["end"], "native_table") for b in native]
        elif str(document.get("extension", "")).lower() == ".csv" and content.strip():
            spans = [(0, len(content), "csv_document")]
        else:
            spans = self._text_table_spans(content, tick)
        tables = []
        for start, end, basis in spans:
            tick()
            rows = [self._split_row(line, basis) for line in content[start:end].split("\n") if line.strip() and not _MD_SEPARATOR.match(line)]
            if not rows:
                continue
            width = max(len(r) for r in rows)
            empty = sum(1 for r in rows for c in r + [""] * (width - len(r)) if not c.strip())
            tables.append({"id": _stable_id("tbl", content[start:end][:200], seen), "state": "stated", "basis": basis, "rows": len(rows), "columns": width,
                           "header": rows[0], "ragged": any(len(r) != width for r in rows), "empty_cells": empty, "start": start, "end": end,
                           "source": locator.source(start, end, path)})
        return tables

    @staticmethod
    def _split_row(line: str, basis: str) -> List[str]:
        if "|" in line and basis == "markdown_table":
            return [c.strip() for c in line.strip().strip("|").split("|")]
        if basis == "csv_document":
            import csv
            return next(csv.reader([line]), [])
        return [c.strip() for c in line.split("\t")]

    @staticmethod
    def _text_table_spans(content: str, tick) -> List[Tuple[int, int, str]]:
        lines, offset = [], 0
        for line in content.split("\n"):
            lines.append((offset, offset + len(line), line))
            offset += len(line) + 1
        spans: List[Tuple[int, int, str]] = []
        index = 0
        while index < len(lines):
            tick()
            start, _, line = lines[index]
            if line.count("|") >= 2 and index + 1 < len(lines) and _MD_SEPARATOR.match(lines[index + 1][2]):
                end_index = index + 2
                while end_index < len(lines) and lines[end_index][2].count("|") >= 1:
                    end_index += 1
                spans.append((start, lines[end_index - 1][1], "markdown_table"))
                index = end_index
                continue
            if "\t" in line:
                columns = line.count("\t")
                end_index = index
                while end_index < len(lines) and lines[end_index][2].count("\t") == columns:
                    end_index += 1
                if end_index - index >= 2:
                    spans.append((start, lines[end_index - 1][1], "tsv_block"))
                    index = end_index
                    continue
            index += 1
        return spans

    # ----------------------------------------------------------------- sentences

    def _sentences(self, content: str, tick) -> Iterable[Tuple[int, int, str]]:
        offset = 0
        for line in content.split("\n"):
            tick()
            line_start, offset = offset, offset + len(line) + 1
            if not line.strip():
                continue
            begin = 0
            for boundary in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\u201c\"])|(?<=;)\s+", line):
                chunk = line[begin:boundary.start()]
                tail = chunk.rsplit(None, 1)[-1].lower().rstrip(".") if chunk.strip() else ""
                if tail in _ABBREVIATIONS or re.fullmatch(r"[a-z]", tail or "ab"):
                    continue
                yield from self._emit(line_start, begin, boundary.start(), line)
                begin = boundary.end()
            yield from self._emit(line_start, begin, len(line), line)

    def _emit(self, line_start: int, begin: int, end: int, line: str) -> Iterable[Tuple[int, int, str]]:
        raw = line[begin:end]
        stripped = raw.strip()
        if not stripped:
            return
        lead = len(raw) - len(raw.lstrip())
        start = line_start + begin + lead
        yield start, start + len(stripped), stripped[: self.sentence_max_chars]

    # ----------------------------------------------------------------- statements

    def _statements(self, content: str, sentences: List[Tuple[int, int, str]], locator: _Locator, sections: List[Dict[str, Any]], path: str,
                    seen: Dict[str, int], degraded: bool, tick, tables: Sequence[Mapping[str, Any]] = ()):
        requirements, quantities, statements, gaps = [], [], [], []
        section_starts = [s["start"] for s in sections]
        for start, end, text in sentences:
            tick()
            owner = None
            if section_starts:
                position = bisect_right(section_starts, start) - 1
                owner = sections[position]["id"] if position >= 0 else None
            hedged = bool(_HEDGE.search(text)) or degraded
            found = [self._quantity(text, m) | {"_offset": m.start()} for m in _quantities(text)]
            table = next((t for t in tables if t["start"] <= start < t["end"]), None)
            if table is not None and found and start > table["start"]:
                for item in found:                              # a number in a table body is qualified by its column header, not by nearby words
                    qualified = self._header_comparator(table, text, item["_offset"])
                    if qualified:
                        item["comparator"], item["strict"] = qualified, False
            modality = None
            for pattern, name, _ in _MODALS:
                match = pattern.search(text)
                if match:
                    modality = (name, match)
                    break
            source = locator.source(start, end, path)
            state = "uncertain" if hedged else "stated"
            found_here = found
            for item in found:
                absolute = start + item.pop("_offset")
                item.update({"id": _stable_id("qty", f"{text[:80]} {item['raw']}", seen), "state": state, "source": locator.source(absolute, absolute + len(item["raw"]), path)})
                if hedged:
                    item["uncertain_because"] = "hedged wording in the sentence" if _HEDGE.search(text) else "degraded source"
                quantities.append(item)
            if modality:
                name, match = modality
                subject = text[: match.start()].strip(" ,;:-")
                requirement = {"id": _stable_id("req", text, seen), "text": text, "modality": name, "subject": subject[-120:], "hedged": hedged, "state": state,
                               "section_id": owner, "quantity_ids": [q["id"] for q in found_here], "source": source}
                requirements.append(requirement)
            for placeholder in _PLACEHOLDER.finditer(text):
                gaps.append({"id": _stable_id("gap", f"{text[:80]} {placeholder.group(0)}", seen), "kind": "placeholder", "state": "missing", "text": placeholder.group(0),
                             "context": text[:200], "source": locator.source(start + placeholder.start(), start + placeholder.end(), path)})
            if found or modality:
                statements.append({"text": text, "start": start, "end": end, "modality": modality[0] if modality else None, "hedged": hedged,
                                   "quantities": [dict(q) for q in found_here], "source": source,
                                   "tokens": _tokens(text, extra_stop=_COMPARATOR_WORDS)})
        return requirements, quantities, statements, gaps

    @staticmethod
    def _header_comparator(table: Mapping[str, Any], line: str, offset: int) -> Optional[str]:
        separator = "|" if table["basis"] == "markdown_table" else "\t"
        column = line[:offset].count(separator) - (1 if table["basis"] == "markdown_table" and line.lstrip().startswith("|") else 0)
        header = table["header"]
        if not 0 <= column < len(header):
            return None
        text = header[column].lower()
        if re.search(r"\bmin(?:imum)?\b", text):
            return "lower_bound"
        if re.search(r"\bmax(?:imum)?\b", text):
            return "upper_bound"
        return None

    def _quantity(self, text: str, match: "re.Match[str]") -> Dict[str, Any]:
        number = float(match.group("num").replace(",", "").replace("\u2212", "-"))
        unit_text = match.group("unit")
        key = unit_text.lower()
        dimension, factor = _UNITS.get(key, (key, 1.0))
        window_start = max(0, match.start() - 80)
        for earlier in _quantities(text, window_start, match.start()):    # only words after the previous number can qualify this one
            window_start = earlier.end()
        before = text[window_start: match.start()]
        nearest, comparator, strict = -1, "exact", False
        for kind, pattern in (("lower_bound", _LOWER), ("upper_bound", _UPPER), ("exact", _EXACT)):
            for hit in pattern.finditer(before):
                if hit.end() > nearest:
                    nearest, comparator = hit.end(), kind
                    strict = kind != "exact" and bool(_STRICT.fullmatch(hit.group(0)))
        return {"raw": match.group(0), "value": number, "unit": unit_text, "dimension": dimension, "comparator": comparator, "strict": strict,
                "base_value": number * factor if dimension in {v[0] for v in _UNITS.values()} else number,
                "base_value_note": "converted with the module's unit table (inferred)" if factor != 1.0 else None}

    # ---------------------------------------------------------------- references

    def _definitions(self, content: str, sections: List[Dict[str, Any]], tables: List[Dict[str, Any]], tick) -> Dict[Tuple[str, str], int]:
        defined: Dict[Tuple[str, str], int] = {}
        for section in sections:
            if section["number"]:
                defined[("section", section["number"].lower())] = section["start"]
            match = re.match(r"^(?:appendix|annex)\s+([A-Z0-9]+)\b", section["title"], re.IGNORECASE)
            if match:
                defined[("appendix", match.group(1).lower())] = section["start"]
        offset = 0
        for line in content.split("\n"):
            tick()
            match = _DEFINITION.match(line)
            if match:
                kind = _KIND.get(match.group("kind").lower(), match.group("kind").lower())
                defined.setdefault((kind, match.group("label").lower()), offset)
            offset += len(line) + 1
        return defined

    def _references(self, content: str, defined: Dict[Tuple[str, str], int], locator: _Locator, path: str, seen: Dict[str, int], gaps: List[Dict[str, Any]], tick) -> List[Dict[str, Any]]:
        references = []
        line_starts = locator.line_starts
        for match in _REFERENCE.finditer(content):
            tick()
            label = (match.group("label") or match.group("sym") or "").lower()
            kind = _KIND.get((match.group("kind") or "\u00a7").lower(), "section")
            line_start = line_starts[bisect_right(line_starts, match.start()) - 1]
            if _DEFINITION.match(content[line_start: content.find("\n", line_start) if content.find("\n", line_start) >= 0 else len(content)]) and match.start() - line_start < 4:
                continue                                      # the caption that defines the label is not a reference to it
            target = defined.get((kind, label))
            source = locator.source(match.start(), match.end(), path)
            item = {"id": _stable_id("ref", f"{kind} {label} {match.start()}", seen), "kind": kind, "label": label, "text": match.group(0),
                    "status": "resolved" if target is not None else "unresolved", "source": source}
            if target is not None:
                item.update({"state": "inferred", "derived_from": "definition of this label in the same document", "target_start": target})
            else:
                item.update({"state": "missing", "note": "no heading or caption in this document defines this label; the target may be in another document"})
                gaps.append({"id": _stable_id("gap", f"unresolved {kind} {label}", seen), "kind": "unresolved_reference", "state": "missing",
                             "text": match.group(0), "source": source})
            references.append(item)
        return references

    # ------------------------------------------------------------- contradictions

    def _contradictions(self, statements: List[Dict[str, Any]], tick) -> Tuple[List[Dict[str, Any]], int, List[str]]:
        index: Dict[str, List[int]] = {}
        for position, statement in enumerate(statements):
            for token in statement["tokens"]:
                index.setdefault(token, []).append(position)
        checked: set = set()
        candidates: List[Dict[str, Any]] = []
        seen: Dict[str, int] = {}
        checks = 0
        limits: List[str] = []
        for postings in index.values():
            if len(postings) > 400:                           # a word in nearly every sentence says nothing about similarity
                continue
            for i, j in combinations(postings, 2):
                if (i, j) in checked:
                    continue
                checked.add((i, j))
                tick()
                checks += 1
                if checks > self.max_pair_checks:
                    limits.append(f"pair_check_budget_exhausted_at_{self.max_pair_checks}")
                    return candidates, checks, limits
                a, b = statements[i], statements[j]
                if a["text"] == b["text"] or not a["tokens"] or not b["tokens"]:
                    continue
                shared = len(a["tokens"] & b["tokens"])
                similarity = shared / len(a["tokens"] | b["tokens"])
                overlap = shared / min(len(a["tokens"]), len(b["tokens"]))
                if not (similarity >= self.similarity_threshold or (shared >= 2 and overlap >= 0.8)):
                    continue
                for found in self._compare(a, b, similarity):
                    found["id"] = _stable_id("cand", f"{found['kind']} {a['text'][:60]} {b['text'][:60]}", seen)
                    candidates.append(found)
                if len(candidates) >= self.max_candidates:      # more leads than anyone can review: stop here and say so
                    limits.append(f"contradiction_candidates_capped_at_{self.max_candidates}")
                    return candidates, checks, limits
        return candidates, checks, limits

    def _compare(self, a: Dict[str, Any], b: Dict[str, Any], similarity: float) -> Iterable[Dict[str, Any]]:
        confidence = "medium" if similarity >= 0.8 and not (a["hedged"] or b["hedged"]) else "low"

        def side(statement: Dict[str, Any], quantity: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
            result = {"text": statement["text"], "source": statement["source"], "modality": statement["modality"], "hedged": statement["hedged"]}
            if quantity is not None:
                result["quantity"] = {k: quantity[k] for k in ("raw", "value", "unit", "comparator", "strict")}
            return result

        note = "Lexical similarity only: this is a pointer to check, not a finding."
        for qa in a["quantities"]:
            for qb in b["quantities"]:
                if qa["dimension"] != qb["dimension"]:
                    continue
                reason = self._numeric_conflict(qa, qb)
                if reason:
                    yield {"kind": "bound_conflict" if "bound" in (qa["comparator"], qb["comparator"]) or "_bound" in qa["comparator"] + qb["comparator"] else "numeric_mismatch",
                           "state": "inferred", "confidence": confidence, "similarity": round(similarity, 3), "reason": reason, "note": note,
                           "derived_from": [qa["id"], qb["id"]], "a": side(a, qa), "b": side(b, qb), "comparable_after_unit_conversion": qa["unit"].lower() != qb["unit"].lower()}
        if {a["modality"], b["modality"]} == {"mandatory", "prohibited"} and similarity >= max(self.similarity_threshold, 0.8):
            yield {"kind": "modal_conflict", "state": "inferred", "confidence": confidence, "similarity": round(similarity, 3),
                   "reason": "one statement requires what the other prohibits", "note": note, "derived_from": [], "a": side(a), "b": side(b),
                   "comparable_after_unit_conversion": False}

    def _numeric_conflict(self, qa: Mapping[str, Any], qb: Mapping[str, Any]) -> Optional[str]:
        va, vb = qa["base_value"], qb["base_value"]
        tolerance = self.relative_tolerance * max(abs(va), abs(vb), 1e-300)
        ca, cb = qa["comparator"], qb["comparator"]
        if ca == "exact" and cb == "exact":
            return None if abs(va - vb) <= tolerance else f"different values for similar statements: {qa['raw']} and {qb['raw']}"
        if ca == cb:
            return None                                       # two minimums or two maximums can both hold
        if "exact" in (ca, cb):
            exact, bound = (qa, qb) if ca == "exact" else (qb, qa)
            ev, bv = exact["base_value"], bound["base_value"]
            if bound["comparator"] == "lower_bound" and (ev < bv or (bound["strict"] and ev <= bv)):
                return f"{exact['raw']} violates the lower bound {bound['raw']}"
            if bound["comparator"] == "upper_bound" and (ev > bv or (bound["strict"] and ev >= bv)):
                return f"{exact['raw']} violates the upper bound {bound['raw']}"
            return None
        lower, upper = (qa, qb) if ca == "lower_bound" else (qb, qa)
        lv, uv = lower["base_value"], upper["base_value"]
        if lv > uv or (lv == uv and (lower["strict"] or upper["strict"])):
            return f"lower bound {lower['raw']} is above upper bound {upper['raw']}"
        return None


__all__ = ["StructureEngine"]

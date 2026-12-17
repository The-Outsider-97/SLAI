"""Format extractors, cleaning, language detection and the untrusted-text safety scan.

Downloaded content is always treated as data: it is parsed, never executed, and instruction-like
or secret-like text is detected and reported (``scan``) rather than obeyed.
"""
from __future__ import annotations

import io
import os
import re
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .sldc_builder import Block, text_to_blocks

MAX_XML_BYTES = 64 * 1024 * 1024


@dataclass
class Extracted:
    title: str
    text: str
    method: str
    metadata: dict = field(default_factory=dict)


class ExtractionError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------- XML
def extract_xml(data: bytes) -> Extracted:
    if len(data) > MAX_XML_BYTES:
        raise ExtractionError("XML too large")
    if re.search(rb"<!ENTITY", data):  # no entity expansion tricks (billion laughs / XXE)
        raise ExtractionError("XML with entity declarations refused")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ExtractionError(f"invalid XML: {exc}") from exc

    def local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1].lower()

    title = ""
    for el in root.iter():
        if local(el.tag) in {"article-title", "title"} and (el.text or "".join(el.itertext()).strip()):
            title = " ".join("".join(el.itertext()).split())
            break
    block_tags = {"p", "title", "article-title", "abstract", "sec", "para", "section", "li", "div"}
    skip = {"ref-list", "back", "xref", "table-wrap", "fig", "script", "style",
            "author-notes", "contrib-group", "aff"}  # author contact details are not article text
    out: list[str] = []
    ocr: list[str] = []  # scanned PMC articles: the whole article as OCR text

    def walk(el):
        name = local(el.tag)
        if name in skip:
            return
        if name == "preformat" and el.get("preformat-type") == "pmc-ocr-text":
            parts = re.split(r"\n\s*\n", "".join(el.itertext()))
            ocr.extend(t for t in (" ".join(p.split()) for p in parts) if t)
            return
        if name in {"title", "article-title"}:
            t = " ".join("".join(el.itertext()).split())
            if t:
                out.append("# " + t if name != "article-title" else "")
            return
        if name in {"p", "para", "li"}:
            t = " ".join("".join(el.itertext()).split())
            if t:
                out.append(t)
            return
        for child in el:
            walk(child)

    walk(root)
    text = "\n\n".join(ocr or [x for x in out if x])  # OCR text already includes any abstract
    return Extracted(title, text, "xml-etree")


# ----------------------------------------------------------------------------------- dispatch
def extract_bytes(data: bytes, kind: str, filename: str = "") -> Extracted:
    """``kind``: html|txt|md|xml|epub|pdf|sldc. Uses the repository's canonical extractors."""
    from src.training import lantra_corpus as lc
    kind = kind.lower().lstrip(".")
    if kind in {"xml"}:
        return extract_xml(data)
    if kind in {"htm", "xhtml"}:
        kind = "html"
    if kind in {"txt", "text"}:
        return Extracted("", lc._normalize_document_text(lc._decode_document_bytes(data)), "stdlib-text")
    if kind in {"md", "markdown"}:
        return Extracted("", lc._clean_markdown_text(lc._decode_document_bytes(data)), "stdlib-markdown")
    if kind == "html":
        text, title = lc._extract_html_text(lc._decode_document_bytes(data))
        return Extracted(title or "", text, "stdlib-html.parser")
    if kind in {"epub", "pdf", "sldc"}:
        with tempfile.TemporaryDirectory(prefix="slai-x-") as tmp:
            p = Path(tmp) / f"doc.{kind}"
            p.write_bytes(data)
            try:
                if kind == "epub":
                    t, ti, md = lc._extract_epub(p)
                elif kind == "pdf":
                    t, ti, md = lc._extract_pdf(p)
                else:
                    from src.utils import sldc
                    pkg = sldc.loads_package(data)
                    return Extracted(pkg.document["title"], sldc.extract_text(pkg, validate=False), "sldc")
            except Exception as exc:  # noqa: BLE001 - any parser failure is an extraction failure
                raise ExtractionError(f"{kind} extraction failed: {exc}") from exc
            return Extracted(ti or "", t, kind, md or {})
    raise ExtractionError(f"unsupported format {kind!r}")


# ------------------------------------------------------------------------------------ cleaning
_GB_START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", re.I)
_GB_END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.I)


def strip_gutenberg(text: str) -> str:
    m = _GB_START.search(text)
    if m:
        text = text[m.end():]
    e = _GB_END.search(text)
    if e:
        text = text[:e.start()]
    return text.strip()


_GOOGLE_START = re.compile(r"(?:Google\s+)?This\s+is\s+a\s+digital\s+copy\s+of\s+a\s+book\s+that\s+was\s+preserved|"
                           r"Usage\s+guidelines\s+Google\s+is\s+proud\s+to\s+partner", re.I)
_GOOGLE_END = re.compile(r"books\s*\.\s*google\s*\.\s*com\s*/?", re.I)
_SCAN_CREDIT = re.compile(r"(?im)^[ \t]*(?:Digitized\s+by\s+\S.{0,80}|Original\s+from\s+.{0,60}|Generated\s+on\s+.{0,60}|"
                          r".{0,30}\bGoogle[ \t]*\S{0,15})$")  # last branch: OCR-mangled 'Digitized by Google' page credits


def strip_archive_boilerplate(text: str) -> str:
    """Remove scanner/library boilerplate that repeats across thousands of scanned books (the Google Books
    preamble and its 'Usage guidelines' back page, 'Digitized by ...' credits). A block is removed only when
    its start phrase AND its closing books.google.com line are both found within 10,000 characters, so
    running text is never cut on a guess."""
    out, pos = [], 0
    for m in _GOOGLE_START.finditer(text):
        if m.start() < pos:
            continue
        e = _GOOGLE_END.search(text, m.end(), m.end() + 10_000)
        if not e:
            continue
        out.append(text[pos:m.start()])
        pos = e.end()
    out.append(text[pos:])
    return _SCAN_CREDIT.sub("", "".join(out)).strip()


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​‎‏‪-‮﻿]")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _CTRL.sub("", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # PDF/OCR hyphenation at line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def to_blocks(text: str) -> list[Block]:
    """Paragraphs; texts whose lines are the paragraphs (HTML/EPUB output) split per line."""
    lines = [l for l in text.split("\n") if l.strip()]
    blanks = text.count("\n\n")
    if lines and blanks < 0.1 * len(lines) and len(lines) > 3:
        text = "\n\n".join(lines)
    return text_to_blocks(text)


# ---------------------------------------------------------------------------- language and quality
_STOP = {
    "en": "the of and to in a is that it was for on with as he be at by this had not are but from or have an they which".split(),
    "fr": "le la les de des et en un une est que qui dans pour pas sur au avec ce il elle ne se par plus son".split(),
    "de": "der die das und in den von zu mit sich des auf für ist im dem nicht ein eine als auch es an".split(),
    "es": "el la los las de y en un una que es por con no para su al lo como más pero sus le ya o".split(),
    "it": "il lo la i gli le di e in un una che è per con non si da come più ma sono del della al".split(),
    "pt": "o a os as de e em um uma que é por com não para se do da no na como mais mas foi".split(),
    "nl": "de het een en van in is dat op te zijn met voor niet aan er ook als maar om bij".split(),
}


def detect_language(text: str) -> tuple[str, float]:
    """Stop-word profile (stdlib only). Returns (code, confidence 0..1); ('und', 0) if unsure."""
    words = re.findall(r"[^\W\d_]+", text[:200_000].casefold())
    if len(words) < 30:
        return "und", 0.0
    total = len(words)
    scores = {}
    for lang, stops in _STOP.items():
        s = set(stops)
        scores[lang] = sum(1 for w in words if w in s) / total
    best = max(scores, key=scores.get)
    ordered = sorted(scores.values(), reverse=True)
    if ordered[0] < 0.08:
        return "und", ordered[0]
    margin = ordered[0] - (ordered[1] if len(ordered) > 1 else 0)
    return best, min(1.0, ordered[0] * 4) * (0.5 + min(0.5, margin * 5))


def quality_metrics(text: str) -> dict:
    words = re.findall(r"\S+", text)
    n = len(words)
    if not n:
        return {"words": 0, "alpha_ratio": 0.0, "unique_ratio": 0.0, "mean_word_len": 0.0, "symbol_ratio": 1.0}
    letters = sum(ch.isalpha() for ch in text)
    nonspace = sum(not ch.isspace() for ch in text) or 1
    return {"words": n, "alpha_ratio": letters / nonspace,
            "unique_ratio": len({w.casefold() for w in words}) / n,
            "mean_word_len": sum(len(w) for w in words) / n,
            "symbol_ratio": sum((not ch.isalnum()) and (not ch.isspace()) for ch in text) / nonspace}


def quality_ok(text: str, *, min_words: int = 200, min_alpha: float = 0.6) -> tuple[bool, str]:
    m = quality_metrics(text)
    if m["words"] < min_words:
        return False, f"too short ({m['words']} words)"
    if m["alpha_ratio"] < min_alpha:
        return False, f"low alphabetic ratio {m['alpha_ratio']:.2f}"
    if m["words"] > 2000 and m["unique_ratio"] < 0.02:
        return False, "repetitive text"
    if not 2.0 <= m["mean_word_len"] <= 15.0:
        return False, f"implausible word length {m['mean_word_len']:.1f}"
    return True, "ok"


# --------------------------------------------------------------------------------------- safety
_SECRETS = [
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("api_key_assign", re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-/+]{20,}")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]{30,}=*")),
]
_PII = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("card", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
]
_INJECTION = re.compile(
    r"(?i)(ignore (?:all |any )?(?:previous|prior|above) (?:instructions|prompts)|disregard (?:the )?(?:system|previous) "
    r"(?:prompt|instructions)|you are now (?:in )?(?:developer|dan) mode|reveal (?:your )?system prompt|"
    r"<\s*/?\s*(?:system|assistant)\s*>|BEGIN (?:SYSTEM|NEW) INSTRUCTIONS)")


def _luhn(num: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", num)]
    if not 13 <= len(digits) <= 19:
        return False
    s = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            d -= 9 if d > 9 else 0
        s += d
    return s % 10 == 0


_CARD_ISSUER = re.compile(r"^(?:4\d{15}|5[1-5]\d{14}|2(?:2[2-9]\d|[3-6]\d\d|7[01]\d|720)\d{12}|3[47]\d{13}|6011\d{12}|65\d{14})$")


def _plausible_card(hit: str) -> bool:
    """Luhn-valid, a real issuer prefix, and at most 3 separators (rules out digit-by-digit OCR tables)."""
    hit = hit.strip(" -")
    digits = re.sub(r"\D", "", hit)
    return (len(hit) - len(digits)) <= 3 and bool(_CARD_ISSUER.match(digits)) and _luhn(digits)


@dataclass
class ScanResult:
    secrets: dict
    pii: dict
    injection: int
    reject: bool
    reason: str = ""


def scan(text: str, *, max_pii_per_10k_words: float = 8.0, min_pii_hits: int = 5) -> ScanResult:
    """Secrets reject the document; dense PII rejects it; a few emails/phones (typical of prose or
    reference works) pass. Injection phrases are counted and (outside quotes) reject only when
    repeated: such text is data and never reaches an agent as an instruction."""
    secrets = {n: len(p.findall(text)) for n, p in _SECRETS if p.search(text)}
    pii = {}
    for n, p in _PII:
        hits = [m for m in p.findall(text)]
        if n == "card":
            hits = [h for h in hits if _plausible_card(h)]
        if hits:
            pii[n] = len(hits)
    inj = len(_INJECTION.findall(text))
    words = max(1, len(text.split()))
    density = sum(pii.values()) / words * 10_000
    if secrets:
        return ScanResult(secrets, pii, inj, True, "secret-like material: " + ",".join(secrets))
    # Scanned books are full of long digit runs (tables, catalogue numbers, OCR noise) and about one in ten
    # random runs passes Luhn. One or two hits therefore prove nothing; a leaked-ID dataset has many.
    if pii.get("ssn", 0) >= 3 or pii.get("card", 0) >= 3:
        return ScanResult(secrets, pii, inj, True, "government-id/payment-card-like numbers")
    if sum(pii.values()) >= min_pii_hits and density > max_pii_per_10k_words:  # a few hits prove nothing in a short text
        kinds = ", ".join(f"{k}={v}" for k, v in sorted(pii.items()))
        return ScanResult(secrets, pii, inj, True, f"dense personal data ({density:.1f}/10k words; {kinds})")
    if inj >= 3:
        return ScanResult(secrets, pii, inj, True, "repeated prompt-injection phrasing")
    return ScanResult(secrets, pii, inj, False)

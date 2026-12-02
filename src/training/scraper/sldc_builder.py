"""Build SLAI Writer compatible ``.sldc`` documents: a title-only cover page, then the content.

Only the real SLDC implementation (``src.utils.sldc``) is used. Nothing but the title and the
content is written into the document; the only extra data is the reconstruction manifest of a
split document (part index/total and a digest of the whole text), kept under ``extensions``.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Iterable, Sequence

from src.utils import sldc

MAX_FILE_BYTES = 50_000_000
PAGE_MM = (210.0, 297.0)  # A4
MARGIN_MM = 15.0
COVER_FONT_PT = 24.0
COVER_LINE_HEIGHT = 1.25
PART_EXTENSION = "slai.parts"
# Conservative working limits below the SLDC hard limits (20,000 blocks / 8M chars / 16 MiB json).
DEFAULT_MAX_BLOCKS = 15_000
DEFAULT_MAX_CHARS = 5_000_000
DEFAULT_MAX_JSON_BYTES = 12 * 1024 * 1024

_WIN_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WIN_RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])$", re.I)


@dataclass(frozen=True)
class Block:
    kind: str  # "heading" | "paragraph" | "quote" | "list_item" | "code"
    text: str
    level: int = 1

    def weight(self) -> int:
        return len(self.text.encode("utf-8")) + 120


def safe_filename_stem(title: str, *, max_len: int = 150) -> str:
    """Windows-safe stem derived from the real title (no reserved names, no trailing dots/spaces)."""
    text = unicodedata.normalize("NFC", title or "").strip()
    text = _WIN_BAD.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    if len(text) > max_len:
        text = text[:max_len].rstrip(" .")
    if not text or _WIN_RESERVED.match(text):
        text = (text + " Untitled").strip() if text else "Untitled"
    return text


def part_stem(title: str, index: int, total: int) -> str:
    width = max(2, len(str(total)))
    suffix = f" (Part {index:0{width}d} of {total:0{width}d})"
    return safe_filename_stem(title, max_len=150 - len(suffix)) + suffix


def unique_path(directory: Path, stem: str, taken: set[str] | None = None) -> Path:
    """First non-colliding ``<stem>.sldc`` / ``<stem> (2).sldc`` (case-insensitive, like NTFS)."""
    taken = taken if taken is not None else set()
    existing = {p.name.lower() for p in directory.glob("*.sldc")} if directory.is_dir() else set()
    n = 1
    while True:
        name = f"{stem}.sldc" if n == 1 else f"{stem} ({n}).sldc"
        if name.lower() not in existing and name.lower() not in taken:
            taken.add(name.lower())
            return directory / name
        n += 1


def text_to_blocks(text: str) -> list[Block]:
    """Paragraphs on blank lines; a short line without final punctuation between blanks that
    looks like a heading ("Chapter ...", ALL CAPS, '#' markdown) becomes a heading."""
    blocks: list[Block] = []
    for chunk in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        chunk = chunk.strip("\n")
        if not chunk.strip():
            continue
        m = re.match(r"^(#{1,6})\s+(.+)$", chunk.strip())
        if m and "\n" not in chunk.strip():
            blocks.append(Block("heading", m.group(2).strip(), min(len(m.group(1)), 6)))
            continue
        one = chunk.strip()
        if "\n" not in one and len(one) <= 80 and not one.endswith((".", ",", ";", ":", "?", "!")) and (
                re.match(r"^(chapter|book|part|section|canto|act|scene)\b", one, re.I) or
                (one.isupper() and len(one) > 3)):
            blocks.append(Block("heading", one, 2))
            continue
        # Cap a single paragraph so one block cannot dominate a part.
        for piece in _cap_paragraph(chunk.strip()):
            blocks.append(Block("paragraph", piece))
    return blocks


def _cap_paragraph(text: str, limit: int = 200_000) -> Iterable[str]:
    while len(text) > limit:
        cut = max(text.rfind("\n", 0, limit), text.rfind(". ", 0, limit) + 1, text.rfind(" ", 0, limit))
        if cut <= 0:
            cut = limit
        yield text[:cut].rstrip()
        text = text[cut:].lstrip()
    if text:
        yield text


def cover_space_before_pt(title: str) -> float:
    """SLDC has no vertical alignment; centre the title with computed space before the paragraph."""
    usable_h_mm = PAGE_MM[1] - 2 * MARGIN_MM
    usable_w_mm = PAGE_MM[0] - 2 * MARGIN_MM
    char_mm = COVER_FONT_PT * 0.55 * 25.4 / 72
    per_line = max(1, int(usable_w_mm / char_mm))
    lines = sum(max(1, ceil(len(w) / per_line)) for w in _wrap(title, per_line)) or 1
    line_mm = COVER_FONT_PT * COVER_LINE_HEIGHT * 25.4 / 72
    free = max(0.0, usable_h_mm - lines * line_mm)
    return round(min(1000.0, free / 2 * 72 / 25.4), 1)


def _wrap(text: str, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return lines or [""]


def _page() -> dict:
    return {"size": "A4", "orientation": "portrait",
            "margins_mm": {"top": MARGIN_MM, "right": MARGIN_MM, "bottom": MARGIN_MM, "left": MARGIN_MM}}


def _styles() -> dict:
    body = {"font_family": "Times New Roman", "font_size_pt": 11, "line_height": 1.4, "space_after_pt": 6}
    return {"paragraph": {
        "Body Text": body,
        "Title": {"based_on": "Body Text", "font_size_pt": COVER_FONT_PT, "bold": True, "align": "center"},
    }}


def build_package(title: str, blocks: Sequence[Block], *, language: str = "en",
                  part: tuple[int, int] | None = None, whole_digest: str | None = None,
                  doc_id: str | None = None) -> sldc.SLDCPackage:
    """One document: section ``cover`` holds only the centred title; section ``body`` the content."""
    title = " ".join(title.split())
    if not title:
        raise ValueError("title must not be empty")
    sections = [{"id": "cover", "role": "cover", "numbering": {"show": False}, "page": _page()},
                {"id": "body", "page": _page()}]
    out = [{"type": "paragraph", "text": title, "section": "cover", "style": "Title", "attributes": {
        "align": "center", "space_before_pt": cover_space_before_pt(title),
        "line_height": COVER_LINE_HEIGHT}}]
    for b in blocks:
        item: dict = {"type": b.kind, "text": b.text, "section": "body"}
        if b.kind == "paragraph":
            item["style"] = "Body Text"
        if b.kind == "heading":
            item["attributes"] = {"level": max(1, min(6, b.level))}
        out.append(item)
    extensions = None
    if part is not None:
        extensions = {PART_EXTENSION: {"index": part[0], "total": part[1], "digest": whole_digest or ""}}
    pkg = sldc.new_package(title, out, language=language, sections=sections, styles=_styles(),
                           doc_id=doc_id, extensions=extensions)
    pkg.version = "1.1.0"  # cover pages and paragraph layout are SLDC 1.1 features (as SLAI Writer saves them)
    return pkg


def blocks_digest(blocks: Sequence[Block]) -> str:
    h = hashlib.sha256()
    for b in blocks:
        h.update(b.kind.encode() + b"\x00" + b.text.encode("utf-8") + b"\x01")
    return h.hexdigest()


def split_blocks(blocks: Sequence[Block], *, max_blocks: int = DEFAULT_MAX_BLOCKS,
                 max_chars: int = DEFAULT_MAX_CHARS, max_json: int = DEFAULT_MAX_JSON_BYTES) -> list[list[Block]]:
    """Split at block (chapter/paragraph) boundaries; prefer to start a part at a heading."""
    parts: list[list[Block]] = []
    cur: list[Block] = []
    chars = size = 0
    for b in blocks:
        w, c = b.weight(), len(b.text)
        if cur and (len(cur) + 1 > max_blocks or chars + c > max_chars or size + w > max_json):
            # back up to the last heading in the last quarter so a chapter starts the next part
            cut = None
            for i in range(len(cur) - 1, max(0, int(len(cur) * 0.4)) - 1, -1):
                if cur[i].kind == "heading" and i > 0:
                    cut = i
                    break
            if cut is not None:
                parts.append(cur[:cut])
                cur = cur[cut:]
            else:
                parts.append(cur)
                cur = []
            chars = sum(len(x.text) for x in cur)
            size = sum(x.weight() for x in cur)
        cur.append(b)
        chars += c
        size += w
    if cur:
        parts.append(cur)
    return parts


def build_files(title: str, blocks: Sequence[Block], *, language: str = "en",
                max_file_bytes: int = MAX_FILE_BYTES, **limits) -> list[tuple[str, bytes]]:
    """Return ``[(stem, sldc_bytes)]``; one file, or ``Title (Part 01 of NN)`` parts when needed.

    Every returned payload is re-read with the real SLDC reader; a part above ``max_file_bytes``
    is bisected until it fits."""
    if not blocks:
        raise ValueError("no content")
    digest = blocks_digest(blocks)
    groups = split_blocks(blocks, **limits)
    while True:
        total = len(groups)
        built: list[bytes] = []
        oversize = None
        for i, grp in enumerate(groups, 1):
            pkg = build_package(title, grp, language=language, part=(i, total) if total > 1 else None,
                                whole_digest=digest, doc_id=f"doc-{digest[:24]}-{i:03d}")
            data = sldc.dumps_package(pkg)
            if len(data) > max_file_bytes:
                oversize = i - 1
                break
            built.append(data)
        if oversize is None:
            break
        grp = groups[oversize]
        if len(grp) < 2:
            raise sldc.SLDCValidationError("a single block exceeds the file size limit")
        mid = len(grp) // 2
        groups[oversize:oversize + 1] = [grp[:mid], grp[mid:]]
    if total == 1:
        return [(safe_filename_stem(title), built[0])]
    return [(part_stem(title, i, total), data) for i, data in enumerate(built, 1)]


def read_blocks(data: bytes) -> tuple[str, list[Block], dict | None]:
    """Reopen bytes through the real implementation -> (title, body blocks, part manifest)."""
    pkg = sldc.loads_package(data)
    doc = pkg.document
    blocks = [Block(b["type"], b.get("text", ""), b.get("attributes", {}).get("level", 1))
              for b in doc["blocks"] if b.get("section") == "body"]
    return doc["title"], blocks, doc.get("extensions", {}).get(PART_EXTENSION)


def reassemble(parts: Sequence[bytes]) -> list[Block]:
    """Verify a split set (complete, ordered, digest-matching) and return the rebuilt content."""
    read = [read_blocks(p) for p in parts]
    manifests = [m for _, _, m in read]
    if any(m is None for m in manifests):
        raise ValueError("not a split document")
    total = manifests[0]["total"]
    if sorted(m["index"] for m in manifests) != list(range(1, total + 1)) or len(read) != total:
        raise ValueError("missing or duplicate parts")
    if len({m["digest"] for m in manifests}) != 1 or len({t for t, _, _ in read}) != 1:
        raise ValueError("parts belong to different documents")
    ordered = sorted(read, key=lambda r: r[2]["index"])
    blocks = [b for _, bl, _ in ordered for b in bl]
    if blocks_digest(blocks) != manifests[0]["digest"]:
        raise ValueError("reassembled text does not match digest")
    return blocks


def write_files(directory: Path, files: Sequence[tuple[str, bytes]]) -> list[Path]:
    """Atomic, collision-safe publish (never overwrites an existing library file)."""
    directory.mkdir(parents=True, exist_ok=True)
    taken: set[str] = set()
    written: list[Path] = []
    try:
        for stem, data in files:
            while True:
                dest = unique_path(directory, stem, taken)
                try:
                    sldc._write_bytes(dest, data, overwrite=False)
                    written.append(dest)
                    break
                except FileExistsError:
                    continue
    except BaseException:
        for p in written:
            p.unlink(missing_ok=True)
        raise
    return written

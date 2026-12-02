"""Corpus audit/indexing for the existing library (``data/library``, ``bin``): incremental,
streaming, read-only. Files are never modified, renamed or deleted."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from .dedup import DedupStore, Fingerprinter

SUPPORTED = {".txt", ".text", ".md", ".markdown", ".html", ".htm", ".xhtml", ".epub", ".pdf", ".docx", ".sldc", ".json", ".jsonl"}
_PART = re.compile(r"^(?P<stem>.*) \(Part (?P<i>\d+) of (?P<n>\d+)\)$")


def iter_files(*roots: Path) -> Iterator[Path]:
    for root in roots:
        if root and root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith(".sldc-"):
                    yield p


def logical_documents(paths: Iterable[Path]) -> int:
    """Count logical documents: parts of one split document count once."""
    seen: set[str] = set()
    n = 0
    for p in paths:
        m = _PART.match(p.stem) if p.suffix.lower() == ".sldc" else None
        if m:
            key = str(p.parent / m.group("stem")).lower()
            if key not in seen:
                seen.add(key)
                n += 1
        else:
            n += 1
    return n


def _docs_of(path: Path) -> Iterator[tuple[str, Fingerprinter, list[str]]]:
    """Yield (title, fingerprinter, headings) per logical document inside ``path``."""
    from src.training import lantra_corpus as lc
    fp: Optional[Fingerprinter] = None
    title = path.stem
    for item in lc.extract_raw_documents(path):
        if item.extractor == "stdlib-text":  # consecutive parts of one big file
            fp = fp or Fingerprinter(256)
            fp.feed(item.text)
            continue
        one = Fingerprinter(256)
        one.feed(item.text)
        yield (item.title or path.stem), one, []
    if fp is not None:
        yield title, fp, []


def index_library(store: DedupStore, roots: Iterable[Path], *, origin: str = "preexisting",
                  progress: Optional[Callable[[Path, int], None]] = None) -> dict:
    stats = {"files": 0, "skipped_unchanged": 0, "unreadable": 0, "documents": 0, "words": 0}
    unreadable: list[str] = []
    for path in iter_files(*roots):
        stats["files"] += 1
        if store.file_unchanged(path):
            stats["skipped_unchanged"] += 1
            continue
        try:
            store.forget_file(path)
            count = 0
            for title, fp, heads in _docs_of(path):
                f = fp.finish(heads)
                if f.tokens == 0:
                    continue
                store.add_existing(f, source="library", path=str(path), title=title,
                                   idents=[f"file:{path.name.lower()}"] if count == 0 else [], origin=origin)
                stats["documents"] += 1
                stats["words"] += f.tokens
                count += 1
            store.mark_file(path, count)
        except Exception as exc:  # noqa: BLE001
            stats["unreadable"] += 1
            unreadable.append(f"{path.name}: {type(exc).__name__}")
        if progress:
            progress(path, stats["files"])
    stats["unreadable_files"] = unreadable[:50]
    return stats


def verify_exports(directory: Path) -> dict:
    """Reopen every ``.sldc`` through the real SLDC reader; check the cover-title contract and
    that split sets are complete."""
    from src.utils import sldc
    from . import sldc_builder as sb
    ok, bad = 0, []
    groups: dict[str, list[tuple[bytes, Path]]] = {}
    for p in sorted(directory.glob("*.sldc")):
        try:
            data = p.read_bytes()
            if len(data) > sb.MAX_FILE_BYTES:
                raise ValueError("file exceeds 50,000,000 bytes")
            pkg = sldc.loads_package(data)
            doc = pkg.document
            first = doc["blocks"][0]
            secs = {s["id"]: s for s in doc.get("sections", [])}
            if first.get("section") not in secs or secs[first["section"]].get("role") != "cover":
                raise ValueError("first block is not in a cover section")
            if first["text"] != doc["title"] or any(b.get("section") == first.get("section") for b in doc["blocks"][1:]):
                raise ValueError("cover page must hold only the title")
            part = doc.get("extensions", {}).get(sb.PART_EXTENSION)
            if part:
                groups.setdefault(f"{doc['title']}|{part['digest']}", []).append((data, p))
            ok += 1
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{p.name}: {exc}")
    for key, members in groups.items():
        try:
            sb.reassemble([d for d, _ in members])
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{members[0][1].name}: split set invalid: {exc}")
    return {"checked": ok + len([b for b in bad if "split set" not in b]), "valid": ok, "problems": bad[:100]}

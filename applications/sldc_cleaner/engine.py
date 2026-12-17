"""Scan scraped documents, remember decisions, and write cleaned copies. Originals are only ever read."""
from __future__ import annotations

import csv
import json
import sqlite3
import threading
from collections import Counter
from pathlib import Path
from typing import Callable

from src.training.scraper import sldc_builder as sb

from . import lexicon as lx
from .rules import Hit, match_case, process
from .store import open_store

EXAMPLES_PER_DOC, EXAMPLES_PER_ITEM, CHANGES_PER_ITEM_DOC = 2, 12, 25


class Cleaner:
    def __init__(self, root: Path, *, data_dir: Path | None = None, ledger: Path | None = None, max_unknown: float = 0.05):
        self.root = Path(root)
        self.library = self.root / "data" / "library"
        self.data = Path(data_dir) if data_dir else self.root / "data" / "processed" / "lantra" / "cleaner"
        self.ledger = Path(ledger) if ledger else self.root / "data" / "processed" / "lantra" / "state" / "scraper_v24.sqlite3"
        self.data.mkdir(parents=True, exist_ok=True)
        self.output = self.data / "cleaned"
        self.max_unknown = max_unknown
        self.db = open_store(self.data / "cleaner.sqlite3")
        self.lock = threading.Lock()                 # one scan or apply at a time
        self._lexicon: lx.Lexicon | None = None

    # ------------------------------------------------------------------------------------------ inputs
    def ledger_rows(self, sources: tuple[str, ...] = (), limit: int = 0, newest: bool = False) -> list[tuple]:
        """(ident, source, title, [files]) in the order the scraper collected them."""
        if not self.ledger.is_file():
            raise FileNotFoundError(f"scraper ledger not found: {self.ledger}")
        con = sqlite3.connect(f"{self.ledger.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
        try:
            sql, args = "SELECT ident,source,title,files FROM ledger", []
            if sources:
                sql += " WHERE source IN (%s)" % ",".join("?" * len(sources))
                args = list(sources)
            sql += f" ORDER BY created {'DESC' if newest else 'ASC'}, rowid {'DESC' if newest else 'ASC'}"
            if limit:
                sql += f" LIMIT {int(limit)}"
            return [(i, s, t, json.loads(f)) for i, s, t, f in con.execute(sql, args)]
        finally:
            con.close()

    def read(self, files: list[str]) -> tuple[str, list[list]]:
        """Title and the blocks of every part of one document."""
        title, parts = "", []
        for name in files:
            title, blocks, _ = sb.read_blocks((self.library / name).read_bytes())
            parts.append(blocks)
        return title, parts

    def lexicon(self, clean_docs: int = 150, progress: Callable[[str], None] = lambda _m: None) -> lx.Lexicon:
        if self._lexicon is None:
            cache = self.data / "word_counts.json"
            if cache.is_file():
                counts = Counter(json.loads(cache.read_text(encoding="utf-8")))
            else:
                progress(f"counting words in up to {clean_docs} Project Gutenberg documents (only done once)")
                counts = Counter()
                for n, (_i, _s, _t, files) in enumerate(self.ledger_rows(("gutenberg",), clean_docs, newest=True), 1):
                    try:
                        _, parts = self.read(files)
                    except (OSError, ValueError):
                        continue
                    counts.update(lx.count_words(b.text for p in parts for b in p))
                    if n % 25 == 0:
                        progress(f"  {n} documents, {sum(counts.values()):,} words")
                counts = Counter({w: c for w, c in counts.items() if c >= 2})
                cache.write_text(json.dumps(counts), encoding="utf-8")
            words = self.root / "src" / "agents" / "language" / "library" / "structured_wordlist_en.json"
            self._lexicon = lx.Lexicon(lx.load_dictionary(words), counts)
        self._lexicon.keep = {r["old"].lower() for r in self.db.rows(
            "SELECT i.old FROM decisions d JOIN items i ON i.id=d.item WHERE i.kind='word' AND d.action='reject' AND d.doc=0 AND d.ctx=''")}
        return self._lexicon

    # ------------------------------------------------------------------------------------------- scan
    def scan(self, *, sources: tuple[str, ...] = (), limit: int = 100, progress: Callable[[str], None] = print) -> dict:
        """Look at the next ``limit`` documents that have not been scanned yet. Changes nothing but the cleaner's own database."""
        with self.lock:
            lexicon = self.lexicon(progress=progress)
            seen = {r["ident"] for r in self.db.rows("SELECT ident FROM docs")}
            todo = [r for r in self.ledger_rows(sources) if r[0] not in seen][:limit or None]
            done = failed = 0
            for ident, source, title, files in todo:
                try:
                    title, parts = self.read(files)
                except (OSError, ValueError) as exc:
                    progress(f"  skipped {ident}: {exc}")
                    failed += 1
                    continue
                self._scan_one(ident, source, title, files, parts, lexicon)
                done += 1
                if done % 10 == 0:
                    progress(f"  scanned {done}/{len(todo)}")
            return {"scanned": done, "failed": failed}

    def _scan_one(self, ident, source, title, files, parts, lexicon) -> None:
        found: Counter = Counter()
        meta: dict[str, Hit] = {}
        examples: dict[str, list[Hit]] = {}

        def decide(hit: Hit):
            found[hit.key] += 1
            meta.setdefault(hit.key, hit)
            kept = examples.setdefault(hit.key, [])
            if len(kept) < EXAMPLES_PER_DOC:
                kept.append(Hit(**vars(hit)))
            return hit.suggestion if hit.kind == "rule" else None    # later stages see text with markup removed

        unknown = total = 0
        process(title, source, lexicon, decide)
        for blocks in parts:
            for block in blocks:
                out = process(block.text, source, lexicon, decide)
                u, t = lx.unknown_rate(out, lexicon)
                unknown += u
                total += t
        with self.db.transaction():
            doc = self.db.execute("INSERT INTO docs(ident,source,title,files,words,unknown_before) VALUES(?,?,?,?,?,?)",
                                  (ident, source, title, json.dumps(files), total, unknown / total if total else 0.0)).lastrowid
            for key, n in found.items():
                hit = meta[key]
                self.db.execute(
                    "INSERT INTO items(key,kind,old,suggestion,safe,total,docs) VALUES(?,?,?,?,?,?,1) "
                    "ON CONFLICT(key) DO UPDATE SET total=total+excluded.total, docs=docs+1, safe=MIN(safe,excluded.safe)",
                    (key, hit.kind, hit.old if hit.kind != "word" else hit.old.lower(),
                     hit.suggestion if hit.kind != "word" or hit.suggestion is None else hit.suggestion.lower(), int(hit.safe), n))
                item = self.db.scalar("SELECT id FROM items WHERE key=?", (key,))
                room = EXAMPLES_PER_ITEM - self.db.scalar("SELECT COUNT(*) FROM examples WHERE item=?", (item,))
                for ex in examples[key][:max(0, room)]:
                    self.db.execute("INSERT INTO examples(item,doc,ctx,old,before,after) VALUES(?,?,?,?,?,?)",
                                    (item, doc, ex.ctx, ex.old, ex.before, ex.after))

    # --------------------------------------------------------------------------------------- decisions
    def decide(self, item: int, action: str, replacement: str | None = None, doc: int = 0, ctx: str = "") -> None:
        row = self.db.row("SELECT * FROM items WHERE id=?", (item,))
        if row is None:
            raise KeyError(item)
        if action not in ("approve", "reject", "reset"):
            raise ValueError("action must be approve, reject or reset")
        if action == "approve":
            if replacement is None:
                replacement = row["suggestion"]
            if replacement is None:
                raise ValueError("there is no suggestion: type the correct text")
        with self.db.transaction():
            self.db.execute("DELETE FROM decisions WHERE item=? AND doc=? AND ctx=?", (item, doc, ctx))
            if action != "reset":
                self.db.execute("INSERT INTO decisions(item,doc,ctx,action,replacement) VALUES(?,?,?,?,?)",
                                (item, doc, ctx, action, replacement if action == "approve" else None))

    def _decider(self):
        items = {r["key"]: r for r in self.db.rows("SELECT * FROM items")}
        decisions = {(r["item"], r["doc"], r["ctx"]): r for r in self.db.rows("SELECT * FROM decisions")}

        def for_doc(doc: int, log: list):
            def decide(hit: Hit):
                item = items.get(hit.key)
                if item is None:
                    return None
                chosen = None
                for where in ((item["id"], doc, hit.ctx), (item["id"], doc, ""), (item["id"], 0, "")):   # narrowest first
                    chosen = decisions.get(where)
                    if chosen:
                        break
                if chosen:
                    if chosen["action"] != "approve":
                        return None
                    new = chosen["replacement"]
                    if hit.kind == "word":
                        new = match_case(new, hit.old)
                    elif hit.kind == "join" and new.lower() == (item["suggestion"] or "").lower():
                        new = hit.suggestion
                    elif hit.kind == "rule":
                        new = hit.suggestion
                elif hit.safe:
                    new = hit.suggestion
                else:
                    return None
                log.append((item["id"], hit.ctx, hit.old, new, hit.before, hit.after))
                return new
            return decide
        return for_doc

    # ------------------------------------------------------------------------------------------ apply
    def apply(self, progress: Callable[[str], None] = lambda _m: None) -> dict:
        """Rebuild every cleaned copy from the originals using the current decisions.

        A document whose share of unknown words is still above the limit is not written; it is listed in quarantine.csv."""
        with self.lock:
            lexicon = self.lexicon()
            for_doc = self._decider()
            docs = self.db.rows("SELECT * FROM docs ORDER BY id")
            self.output.mkdir(parents=True, exist_ok=True)
            written = quarantined = failed = 0
            taken: set[str] = set()
            for n, row in enumerate(docs, 1):
                for old in filter(None, row["output"].split("\n")):
                    (self.output / old).unlink(missing_ok=True)      # only files this tool wrote
                try:
                    title, parts = self.read(json.loads(row["files"]))
                    log: list = []
                    decide = for_doc(row["id"], log)
                    new_title = " ".join(process(title, row["source"], lexicon, decide).split()) or title
                    unknown = total = 0
                    cleaned = []
                    for blocks in parts:
                        out = []
                        for b in blocks:
                            text = process(b.text, row["source"], lexicon, decide).strip()
                            u, t = lx.unknown_rate(text, lexicon)
                            unknown += u
                            total += t
                            if text:
                                out.append(sb.Block(b.kind, text, b.level))
                        cleaned.append(out)
                    rate = unknown / total if total else 0.0
                    names, state = [], "quarantined"
                    if rate <= self.max_unknown:
                        names = self._write(new_title, [p for p in cleaned if p], taken)
                        state = "cleaned"
                        written += 1
                    else:
                        quarantined += 1
                    self._log(row["id"], log, state, rate, names)
                except (OSError, ValueError) as exc:
                    failed += 1
                    progress(f"  failed {row['ident']}: {exc}")
                if n % 10 == 0:
                    progress(f"  processed {n}/{len(docs)}")
            with (self.data / "quarantine.csv").open("w", newline="", encoding="utf-8") as fh:
                out = csv.writer(fh)
                out.writerow(["ident", "source", "unknown_words_percent", "title", "files"])
                for r in self.db.rows("SELECT * FROM docs WHERE state='quarantined' ORDER BY unknown_after DESC"):
                    out.writerow([r["ident"], r["source"], f"{100 * r['unknown_after']:.1f}", r["title"], "; ".join(json.loads(r["files"]))])
            return {"cleaned": written, "quarantined": quarantined, "failed": failed, "folder": str(self.output)}

    def _write(self, title: str, parts: list[list], taken: set[str]) -> list[str]:
        language = "en"
        digest = sb.blocks_digest([b for p in parts for b in p])
        names = []
        for i, blocks in enumerate(parts, 1):
            total = len(parts)
            pkg = sb.build_package(title, blocks, language=language, part=(i, total) if total > 1 else None,
                                   whole_digest=digest, doc_id=f"doc-{digest[:24]}-{i:03d}")
            data = sb.sldc.dumps_package(pkg)
            if sb.blocks_digest(sb.read_blocks(data)[1]) != sb.blocks_digest(blocks):
                raise ValueError("verification of the cleaned copy failed")
            stem = sb.part_stem(title, i, total) if total > 1 else sb.safe_filename_stem(title)
            name, k = f"{stem}.sldc", 2
            while name.casefold() in taken or (self.output / name).exists():
                name, k = f"{stem} ({k}).sldc", k + 1
            sb.sldc._write_bytes(self.output / name, data, overwrite=False)
            taken.add(name.casefold())
            names.append(name)
        return names

    def _log(self, doc: int, log: list, state: str, rate: float, names: list[str]) -> None:
        kept: Counter = Counter()
        with self.db.transaction():
            self.db.execute("DELETE FROM changes WHERE doc=?", (doc,))
            for item, ctx, old, new, before, after in log:
                kept[item] += 1
                if kept[item] <= CHANGES_PER_ITEM_DOC:
                    self.db.execute("INSERT INTO changes(item,doc,ctx,old,new,before,after) VALUES(?,?,?,?,?,?,?)",
                                    (item, doc, ctx, old, new, before, after))
            self.db.execute("UPDATE docs SET state=?, unknown_after=?, output=? WHERE id=?", (state, rate, "\n".join(names), doc))

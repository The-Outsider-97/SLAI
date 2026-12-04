"""Unified, persistent, multi-level deduplication shared by every collector.

Levels (``Verdict.level``): ``source_identity``, ``exact``, ``near``, ``partial``,
``structural``; ``Verdict.cross_source`` marks matches whose earlier copy came from another
source. Fingerprints live only in this SQLite database (WAL, atomic check-and-reserve inside
``BEGIN IMMEDIATE``), never in exported documents.

Similarity uses a bottom-k sketch (k smallest 64-bit hashes of 5-word shingles). Jaccard uses the
standard union estimator; containment of A in B uses the part of A's sketch below B's k-th
smallest hash (B's sketch holds *every* B shingle under that threshold), so small documents
inside large ones are detected. Sketch estimates are probabilistic (std. error about 0.02 at
k=256); thresholds are configurable and exact checks use the full-text SHA-256 of normalised text.
"""
from __future__ import annotations

import hashlib
import heapq
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_MASK = (1 << 64) - 1
_BASE = 1_099_511_628_211
SHINGLE = 5


def _tok_hash(token: str, cache: dict[str, int]) -> int:
    h = cache.get(token)
    if h is None:
        h = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big") | 1
        if len(cache) < 2_000_000:
            cache[token] = h
    return h


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).replace("’", "'").casefold())


class Fingerprinter:
    """Streaming fingerprint: constant memory (k hashes + 4 tokens), chunk-boundary safe."""

    def __init__(self, k: int = 256):
        self.k = k
        self._cache: dict[str, int] = {}
        self._tail: list[int] = []
        self._heap: list[int] = []  # max-heap via negation
        self._seen: set[int] = set()
        self._sha = hashlib.sha256()
        self._first = True
        self.tokens = 0
        self._pow = pow(_BASE, SHINGLE - 1, 1 << 64)
        self._window: list[int] = []
        self._rolling = 0

    def feed(self, text: str) -> None:
        for tok in tokenize(text):
            self._sha.update((tok if self._first else " " + tok).encode("utf-8"))
            self._first = False
            self.tokens += 1
            t = _tok_hash(tok, self._cache)
            w = self._window
            w.append(t)
            if len(w) > SHINGLE:
                w.pop(0)
            if len(w) == SHINGLE:
                h = 0
                for x in w:
                    h = (h * _BASE + x) & _MASK
                h = (h ^ (h >> 29)) * 0xBF58476D1CE4E5B9 & _MASK
                h >>= 1  # 63-bit, fits sqlite INTEGER
                self._offer(h)

    def _offer(self, h: int) -> None:
        if h in self._seen:
            return
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, -h)
            self._seen.add(h)
        elif h < -self._heap[0]:
            out = -heapq.heapreplace(self._heap, -h)
            self._seen.discard(out)
            self._seen.add(h)

    def finish(self, headings: Sequence[str] = ()) -> "Fingerprint":
        if self.tokens and self.tokens < SHINGLE:  # tiny doc: one shingle from what exists
            h = 0
            for x in self._window:
                h = (h * _BASE + x) & _MASK
            self._offer((h ^ (h >> 29)) >> 1)
        heads = [" ".join(tokenize(x)) for x in headings if x.strip()]
        struct = hashlib.sha256("\x1f".join(heads).encode()).hexdigest() if len(heads) >= 3 else ""
        return Fingerprint(self._sha.hexdigest() if self.tokens else "", sorted(-x for x in self._heap),
                           self.tokens, struct, self.k)


@dataclass
class Fingerprint:
    exact: str
    sketch: list[int]
    tokens: int
    struct: str = ""
    k: int = 256

    @property
    def saturated(self) -> bool:
        return len(self.sketch) >= self.k


def fingerprint_text(text: str, headings: Sequence[str] = (), k: int = 256) -> Fingerprint:
    fp = Fingerprinter(k)
    fp.feed(text)
    return fp.finish(headings)


def jaccard(a: Fingerprint | Sequence[int], b: Fingerprint | Sequence[int], k: int = 256) -> float:
    sa = a.sketch if isinstance(a, Fingerprint) else a
    sb = b.sketch if isinstance(b, Fingerprint) else b
    if not sa or not sb:
        return 0.0
    union = sorted(set(sa) | set(sb))[:k]
    A, B = set(sa), set(sb)
    return sum(1 for x in union if x in A and x in B) / len(union) if union else 0.0


def containment(small: Sequence[int], big: Sequence[int], big_saturated: bool, k: int = 256) -> float:
    """Estimated fraction of ``small``'s shingles that also occur in ``big``."""
    if not small or not big:
        return 0.0
    limit = big[-1] if big_saturated else None
    pool = [x for x in small if limit is None or x <= limit]
    if len(pool) < 8:
        return 0.0
    B = set(big)
    return sum(1 for x in pool if x in B) / len(pool)


@dataclass
class Verdict:
    duplicate: bool
    level: str = ""
    matched: Optional[int] = None
    similarity: float = 0.0
    cross_source: bool = False
    detail: str = ""
    doc_id: Optional[int] = None  # set when reserve() accepted


_SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
  id INTEGER PRIMARY KEY, exact TEXT, tokens INTEGER, struct TEXT, k INTEGER, saturated INTEGER,
  source TEXT, origin TEXT, campaign TEXT, path TEXT, state TEXT, title TEXT, created REAL);
CREATE INDEX IF NOT EXISTS docs_exact ON docs(exact);
CREATE INDEX IF NOT EXISTS docs_struct ON docs(struct);
CREATE TABLE IF NOT EXISTS sketch(h INTEGER, doc INTEGER);
CREATE INDEX IF NOT EXISTS sketch_h ON sketch(h);
CREATE INDEX IF NOT EXISTS sketch_doc ON sketch(doc);
CREATE TABLE IF NOT EXISTS identities(source TEXT, ident TEXT, doc INTEGER, PRIMARY KEY(source, ident));
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, size INTEGER, mtime REAL, docs INTEGER);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


class DedupStore:
    """Cross-process safe: every mutation is a short ``BEGIN IMMEDIATE`` transaction."""

    def __init__(self, path: str | Path, *, k: int = 256, near: float = 0.85, partial: float = 0.80,
                 structural: float = 0.50, min_tokens_for_similarity: int = 40):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.k, self.near, self.partial, self.structural = k, near, partial, structural
        self.min_tokens = min_tokens_for_similarity
        self.db = sqlite3.connect(str(self.path), timeout=60, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=60000")
        self.db.executescript(_SCHEMA)

    def close(self) -> None:
        self.db.close()

    def __enter__(self): return self
    def __exit__(self, *a): self.close()

    # -- read-only checks -------------------------------------------------------------------
    def _check(self, fp: Fingerprint, source: str, idents: Sequence[str]) -> Verdict:
        q = self.db.execute
        for ident in idents:
            r = q("SELECT d.id,d.source FROM identities i JOIN docs d ON d.id=i.doc WHERE i.source=? AND i.ident=? "
                  "AND d.state!='released'", (source, ident)).fetchone()
            if r:
                return Verdict(True, "source_identity", r[0], 1.0, False, f"identity {ident}")
        if fp.exact:
            r = q("SELECT id,source FROM docs WHERE exact=? AND state!='released' LIMIT 1", (fp.exact,)).fetchone()
            if r:
                return Verdict(True, "exact", r[0], 1.0, r[1] != source)
        if fp.tokens < self.min_tokens or not fp.sketch:
            return Verdict(False)
        counts: dict[int, int] = {}
        covered = 0
        for h in fp.sketch:
            hit = False
            for (d,) in q("SELECT s.doc FROM sketch s JOIN docs d ON d.id=s.doc WHERE s.h=? AND d.state!='released'", (h,)):
                counts[d] = counts.get(d, 0) + 1
                hit = True
            covered += hit
        best: Optional[Verdict] = None
        if counts and covered / len(fp.sketch) >= self.partial:
            top = max(counts, key=counts.get)
            src = q("SELECT source FROM docs WHERE id=?", (top,)).fetchone()[0]
            best = Verdict(True, "partial", top, covered / len(fp.sketch), src != source,
                           "text is covered by one or more existing documents (union coverage)")
        for doc, shared in sorted(counts.items(), key=lambda kv: -kv[1])[:64]:
            row = q("SELECT tokens,struct,saturated,source,state FROM docs WHERE id=?", (doc,)).fetchone()
            if not row or row[4] == "released":
                continue
            theirs = [x for (x,) in q("SELECT h FROM sketch WHERE doc=? ORDER BY h", (doc,))]
            j = jaccard(fp.sketch, theirs, self.k)
            cross = row[3] != source
            if j >= self.near:
                return Verdict(True, "near", doc, j, cross)
            c_new_in_old = containment(fp.sketch, theirs, bool(row[2]), self.k)
            if c_new_in_old >= self.partial:
                v = Verdict(True, "partial", doc, c_new_in_old, cross, "new text largely inside existing document")
                best = best if best and best.similarity >= v.similarity else v
            elif fp.struct and row[1] == fp.struct and j >= self.structural:
                v = Verdict(True, "structural", doc, j, cross, "same heading structure and substantial overlap")
                best = best if best and best.similarity >= v.similarity else v
        return best or Verdict(False)

    def check(self, fp: Fingerprint, source: str = "", idents: Sequence[str] = ()) -> Verdict:
        return self._check(fp, source, list(idents))

    # -- atomic reserve / commit -------------------------------------------------------------
    def reserve(self, fp: Fingerprint, *, source: str, idents: Sequence[str], title: str = "",
                origin: str = "collected", campaign: str = "", path: str = "") -> Verdict:
        """Check and, if unique, record the document as ``reserved`` in one write transaction."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            v = self._check(fp, source, list(idents))
            if v.duplicate:
                self.db.execute("ROLLBACK")
                return v
            doc = self._insert(fp, source, idents, title, origin, campaign, path, "reserved")
            self.db.execute("COMMIT")
            v.doc_id = doc
            return v
        except BaseException:
            try: self.db.execute("ROLLBACK")
            except sqlite3.Error: pass
            raise

    def _insert(self, fp, source, idents, title, origin, campaign, path, state) -> int:
        cur = self.db.execute(
            "INSERT INTO docs(exact,tokens,struct,k,saturated,source,origin,campaign,path,state,title,created) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (fp.exact, fp.tokens, fp.struct, fp.k, int(fp.saturated), source, origin, campaign, path, state, title, time.time()))
        doc = cur.lastrowid
        self.db.executemany("INSERT INTO sketch(h,doc) VALUES(?,?)", [(h, doc) for h in fp.sketch])
        self.db.executemany("INSERT OR IGNORE INTO identities(source,ident,doc) VALUES(?,?,?)",
                            [(source, i, doc) for i in idents if i])
        return doc

    def commit(self, doc_id: int, path: str) -> None:
        self.db.execute("UPDATE docs SET state='committed', path=? WHERE id=?", (path, doc_id))

    def release(self, doc_id: int) -> None:
        """Abandon a reservation (failed export); the fingerprint stops counting immediately."""
        self.db.execute("BEGIN IMMEDIATE")
        self.db.execute("UPDATE docs SET state='released' WHERE id=?", (doc_id,))
        self.db.execute("DELETE FROM sketch WHERE doc=?", (doc_id,))
        self.db.execute("DELETE FROM identities WHERE doc=?", (doc_id,))
        self.db.execute("COMMIT")

    def recover_reserved(self) -> int:
        """After a crash: reservations whose file never appeared are released."""
        n = 0
        for doc, path in self.db.execute("SELECT id,path FROM docs WHERE state='reserved'").fetchall():
            if not path or not Path(path).exists():
                self.release(doc)
                n += 1
            else:
                self.commit(doc, path)
        return n

    # -- existing corpus ---------------------------------------------------------------------
    def add_existing(self, fp: Fingerprint, *, source: str, path: str, title: str = "", idents: Sequence[str] = (),
                     origin: str = "preexisting") -> int:
        """Register a document that is already on disk (never rejected: it is the baseline)."""
        self.db.execute("BEGIN IMMEDIATE")
        doc = self._insert(fp, source, idents, title, origin, "", path, "committed")
        self.db.execute("COMMIT")
        return doc

    def file_unchanged(self, path: Path) -> bool:
        st = path.stat()
        r = self.db.execute("SELECT size,mtime FROM files WHERE path=?", (str(path),)).fetchone()
        return bool(r and r[0] == st.st_size and abs(r[1] - st.st_mtime) < 1e-3)

    def mark_file(self, path: Path, docs: int) -> None:
        st = path.stat()
        self.db.execute("INSERT OR REPLACE INTO files(path,size,mtime,docs) VALUES(?,?,?,?)",
                        (str(path), st.st_size, st.st_mtime, docs))

    def forget_file(self, path: Path) -> None:
        self.db.execute("BEGIN IMMEDIATE")
        ids = [r[0] for r in self.db.execute("SELECT id FROM docs WHERE path=?", (str(path),))]
        for d in ids:
            self.db.execute("DELETE FROM sketch WHERE doc=?", (d,))
            self.db.execute("DELETE FROM identities WHERE doc=?", (d,))
            self.db.execute("DELETE FROM docs WHERE id=?", (d,))
        self.db.execute("DELETE FROM files WHERE path=?", (str(path),))
        self.db.execute("COMMIT")

    def stats(self, campaign: str | None = None) -> dict:
        q = self.db.execute
        out = {"documents": q("SELECT COUNT(*) FROM docs WHERE state!='released'").fetchone()[0]}
        for origin, n, t in q("SELECT origin,COUNT(*),COALESCE(SUM(tokens),0) FROM docs WHERE state!='released' GROUP BY origin"):
            out[origin] = {"documents": n, "words": t}
        if campaign:
            n, t = q("SELECT COUNT(*),COALESCE(SUM(tokens),0) FROM docs WHERE campaign=? AND state='committed'", (campaign,)).fetchone()
            out["campaign"] = {"documents": n, "words": t}
        return out

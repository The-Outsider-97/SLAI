"""Persistent collection state: queue, cursors, per-source statistics, attribution ledger, run
lock. Everything is in one SQLite file (WAL); a campaign can be stopped and resumed at any time."""
from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional

from .connectors import Candidate

_SCHEMA = """
CREATE TABLE IF NOT EXISTS queue(
  id INTEGER PRIMARY KEY, source TEXT, ident TEXT, url TEXT, title TEXT, fmt TEXT, license TEXT,
  license_url TEXT, language TEXT, attribution TEXT, meta TEXT, alt_urls TEXT,
  state TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0, reason TEXT DEFAULT '',
  not_before REAL DEFAULT 0, created REAL, updated REAL, campaign TEXT DEFAULT '',
  UNIQUE(source, ident));
CREATE INDEX IF NOT EXISTS queue_state ON queue(state, source);
CREATE TABLE IF NOT EXISTS cursors(source TEXT PRIMARY KEY, cursor TEXT, exhausted INTEGER DEFAULT 0, updated REAL);
CREATE TABLE IF NOT EXISTS stats(source TEXT PRIMARY KEY, pulls INTEGER DEFAULT 0, accepted INTEGER DEFAULT 0,
  rejected INTEGER DEFAULT 0, duplicates INTEGER DEFAULT 0, errors INTEGER DEFAULT 0, words INTEGER DEFAULT 0,
  backoff_until REAL DEFAULT 0, consecutive_errors INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS ledger(ident TEXT PRIMARY KEY, source TEXT, title TEXT, license TEXT, license_url TEXT,
  attribution TEXT, files TEXT, words INTEGER, created REAL, campaign TEXT);
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, started REAL, ended REAL, status TEXT, note TEXT);
"""


class CollectionDB:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=60, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=60000")
        self.db.executescript(_SCHEMA)

    def close(self): self.db.close()

    # queue ------------------------------------------------------------------------------
    def enqueue(self, cands: Iterable[Candidate], campaign: str) -> int:
        n = 0
        now = time.time()
        for c in cands:
            cur = self.db.execute(
                "INSERT OR IGNORE INTO queue(source,ident,url,title,fmt,license,license_url,language,attribution,meta,alt_urls,"
                "created,updated,campaign) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (c.source, c.ident, c.url, c.title, c.fmt, c.license, c.license_url, c.language, c.attribution,
                 json.dumps(c.meta), json.dumps(list(c.alt_urls)), now, now, campaign))
            n += cur.rowcount
        return n

    def next_pending(self, source: str) -> Optional[tuple[int, Candidate, int]]:
        r = self.db.execute("SELECT id,source,ident,url,title,fmt,license,license_url,language,attribution,meta,alt_urls,attempts "
                            "FROM queue WHERE source=? AND state='pending' AND not_before<=? ORDER BY id LIMIT 1",
                            (source, time.time())).fetchone()
        if not r:
            return None
        cand = Candidate(r[1], r[2], r[4], r[3], r[5], r[6], r[7], r[8], r[9], json.loads(r[10] or "{}"), tuple(json.loads(r[11] or "[]")))
        return r[0], cand, r[12]

    def pending_count(self, source: Optional[str] = None) -> int:
        q, a = "SELECT COUNT(*) FROM queue WHERE state='pending'", ()
        if source:
            q, a = q + " AND source=?", (source,)
        return self.db.execute(q, a).fetchone()[0]

    def finish(self, qid: int, state: str, reason: str = "") -> None:
        self.db.execute("UPDATE queue SET state=?, reason=?, updated=?, attempts=attempts+1 WHERE id=?", (state, reason[:300], time.time(), qid))

    def retry_later(self, qid: int, delay: float, reason: str, max_attempts: int = 5) -> None:
        a = self.db.execute("SELECT attempts FROM queue WHERE id=?", (qid,)).fetchone()[0] + 1
        if a >= max_attempts:
            self.db.execute("UPDATE queue SET state='failed', reason=?, attempts=?, updated=? WHERE id=?", (reason[:300], a, time.time(), qid))
        else:
            self.db.execute("UPDATE queue SET state='pending', attempts=?, reason=?, not_before=?, updated=? WHERE id=?",
                            (a, reason[:300], time.time() + delay, time.time(), qid))

    def defer(self, qid: int, delay: float, reason: str) -> None:
        """Back to the queue for later without using up an attempt: the item is not at fault."""
        self.db.execute("UPDATE queue SET state='pending', reason=?, not_before=?, updated=? WHERE id=?",
                        (reason[:300], time.time() + delay, time.time(), qid))

    def requeue_interrupted(self) -> int:
        return self.db.execute("UPDATE queue SET state='pending' WHERE state='working'").rowcount

    def requeue_rejected(self, reason_like: str | None = None, source: str | None = None) -> int:
        """Put rejected items back in the queue (all, or those whose reason matches a LIKE pattern)."""
        q, a = "UPDATE queue SET state='pending', attempts=0, not_before=0, reason='' WHERE state='rejected'", ()
        if reason_like:
            q, a = q + " AND reason LIKE ?", (reason_like,)
        if source:
            q, a = q + " AND source=?", (*a, source)
        return self.db.execute(q, a).rowcount

    def mark_working(self, qid: int) -> None:
        self.db.execute("UPDATE queue SET state='working', updated=? WHERE id=?", (time.time(), qid))

    # cursors ----------------------------------------------------------------------------
    def cursor(self, source: str) -> tuple[str, bool]:
        r = self.db.execute("SELECT cursor,exhausted FROM cursors WHERE source=?", (source,)).fetchone()
        return (r[0] or "", bool(r[1])) if r else ("", False)

    def set_cursor(self, source: str, cursor: str, exhausted: bool) -> None:
        self.db.execute("INSERT OR REPLACE INTO cursors(source,cursor,exhausted,updated) VALUES(?,?,?,?)",
                        (source, cursor, int(exhausted), time.time()))

    # stats ------------------------------------------------------------------------------
    def bump(self, source: str, **inc: int) -> None:
        self.db.execute("INSERT OR IGNORE INTO stats(source) VALUES(?)", (source,))
        sets = ",".join(f"{k}={k}+?" for k in inc)
        self.db.execute(f"UPDATE stats SET {sets} WHERE source=?", (*inc.values(), source))

    def source_error(self, source: str, base: float = 30.0, cap: float = 3600.0) -> float:
        self.db.execute("INSERT OR IGNORE INTO stats(source) VALUES(?)", (source,))
        n = self.db.execute("SELECT consecutive_errors FROM stats WHERE source=?", (source,)).fetchone()[0] + 1
        delay = min(cap, base * 2 ** (n - 1))
        self.db.execute("UPDATE stats SET consecutive_errors=?, errors=errors+1, backoff_until=? WHERE source=?",
                        (n, time.time() + delay, source))
        return delay

    def source_ok(self, source: str) -> None:
        self.db.execute("UPDATE stats SET consecutive_errors=0, backoff_until=0 WHERE source=?", (source,))

    def stats(self) -> dict[str, dict]:
        cols = ["pulls", "accepted", "rejected", "duplicates", "errors", "words", "backoff_until", "consecutive_errors"]
        return {r[0]: dict(zip(cols, r[1:])) for r in self.db.execute("SELECT source," + ",".join(cols) + " FROM stats")}

    def queue_summary(self) -> dict:
        return {s: n for s, n in self.db.execute("SELECT state,COUNT(*) FROM queue GROUP BY state")}

    # ledger / runs ------------------------------------------------------------------------
    def ledger_add(self, c: Candidate, files: list[str], words: int, campaign: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO ledger VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (c.ident, c.source, c.title, c.license, c.license_url, c.attribution, json.dumps(files), words, time.time(), campaign))

    def run_start(self, run_id: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?)", (run_id, time.time(), None, "running", ""))

    def run_end(self, run_id: str, status: str, note: str = "") -> None:
        self.db.execute("UPDATE runs SET ended=?, status=?, note=? WHERE id=?", (time.time(), status, note, run_id))


class SingleWriterLock:
    """One campaign per library at a time (msvcrt on Windows, fcntl elsewhere); released on exit."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.handle = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            self.handle.close()
            self.handle = None
            return False

    def release(self) -> None:
        if self.handle:
            try:
                if os.name == "nt":
                    import msvcrt
                    self.handle.seek(0)
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            self.handle.close()
            self.handle = None


def ucb_pick(stats: dict[str, dict], candidates: list[str], *, c: float = 1.0) -> list[str]:
    """Order sources by an upper-confidence bound on *accepted words per pull*: unseen sources
    first (explore), then the best yield with an exploration bonus (exploit). Sources in backoff
    are excluded by the caller."""
    total = sum(max(1, stats.get(s, {}).get("pulls", 0)) for s in candidates) or 1
    def score(s: str) -> float:
        st = stats.get(s, {})
        n = st.get("pulls", 0)
        if n == 0:
            return float("inf")
        mean = st.get("words", 0) / n
        scale = max(1.0, max((stats.get(x, {}).get("words", 0) / max(1, stats.get(x, {}).get("pulls", 1))) for x in candidates))
        return mean / scale + c * math.sqrt(2 * math.log(total + 1) / n)
    return sorted(candidates, key=lambda s: (-score(s), s))

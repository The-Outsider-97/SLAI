"""Durable, append-only journal of forecasts, outcomes and calibration artifacts (SQLite).

A forecast is written once, before its outcome can be known, and the database refuses to change it: triggers reject any
update of a forecast or an outcome, and a correction is a new outcome revision.  Every row carries the digest of its
content, which is checked when it is read.  Deleting a forecast on request removes its content and leaves only the fact and
time of the deletion.  The file holds predicted values and outcomes, never the input series; it is not encrypted, so a host
with confidential targets binds a protected store instead and turns the journal off.
"""
from __future__ import annotations

__version__ = "2.6.0"

import json
import os
import sqlite3
import threading

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..utils.base_helpers import stable_fingerprint

_SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    tenant TEXT NOT NULL, forecast_id TEXT NOT NULL, target_id TEXT NOT NULL, model_id TEXT NOT NULL,
    written_at REAL NOT NULL, body TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY (tenant, forecast_id));
CREATE INDEX IF NOT EXISTS forecasts_by_age ON forecasts(written_at);
CREATE TABLE IF NOT EXISTS outcomes (
    tenant TEXT NOT NULL, forecast_id TEXT NOT NULL, step INTEGER NOT NULL, revision INTEGER NOT NULL,
    written_at REAL NOT NULL, body TEXT NOT NULL, digest TEXT NOT NULL,
    PRIMARY KEY (tenant, forecast_id, step, revision));
CREATE TABLE IF NOT EXISTS invalidations (
    tenant TEXT NOT NULL, forecast_id TEXT NOT NULL, written_at REAL NOT NULL, reason TEXT NOT NULL, PRIMARY KEY (tenant, forecast_id));
CREATE TABLE IF NOT EXISTS deletions (tenant TEXT NOT NULL, forecast_id TEXT NOT NULL, deleted_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS calibrations (
    tenant TEXT NOT NULL, artifact_id TEXT NOT NULL, body TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY (tenant, artifact_id));
CREATE TABLE IF NOT EXISTS approvals (
    tenant TEXT NOT NULL, artifact_id TEXT NOT NULL, approver TEXT NOT NULL, approved_at REAL NOT NULL, PRIMARY KEY (tenant, artifact_id));
"""
_FROZEN = ("forecasts", "outcomes", "invalidations", "calibrations", "approvals")


class JournalError(RuntimeError):
    """The journal could not be opened, read or written, or a row is damaged."""


def _digest(value: Any) -> str:
    return stable_fingerprint(value, length=64)


def _encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class ForecastJournal:
    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.damaged = 0
        self._lock = threading.RLock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db: sqlite3.Connection | None = sqlite3.connect(self.path, timeout=10.0, isolation_level=None, check_same_thread=False)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript(_SCHEMA)
            for table in _FROZEN:
                self._db.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_frozen BEFORE UPDATE ON {table} "
                                 "BEGIN SELECT RAISE(ABORT, 'journal rows cannot be changed'); END")
        except (OSError, sqlite3.Error) as exc:
            raise JournalError("The prediction journal could not be opened") from exc

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._db is None:
                raise JournalError("The prediction journal is closed")
            try:
                self._db.execute("BEGIN IMMEDIATE")
                yield self._db
                self._db.execute("COMMIT")
            except BaseException as exc:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                if isinstance(exc, sqlite3.Error):
                    raise JournalError("The prediction journal rejected a write") from exc
                raise

    def _read(self, sql: str, args: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            if self._db is None:
                raise JournalError("The prediction journal is closed")
            try:
                return self._db.execute(sql, args).fetchall()
            except sqlite3.Error as exc:
                raise JournalError("The prediction journal could not be read") from exc

    @staticmethod
    def _decode(body: str, expected: str) -> dict[str, Any]:
        value = json.loads(body)
        if _digest(value) != expected:
            raise JournalError("A journal row does not match its digest")
        return value

    # ------------------------------------------------------------------ forecasts and outcomes
    def save(self, record: Mapping[str, Any], now: float) -> None:
        """Write what is new in ``record``: the forecast once, then outcomes and an invalidation as they arrive."""
        tenant, forecast_id = record["tenant_id"], record["forecast_id"]
        with self._transaction() as db:
            if not db.execute("SELECT 1 FROM forecasts WHERE tenant=? AND forecast_id=?", (tenant, forecast_id)).fetchone():
                body = {k: v for k, v in record.items() if k not in ("outcomes", "state", "invalidated_reason")}
                encoded = _encode(body)
                db.execute("INSERT INTO forecasts VALUES (?,?,?,?,?,?,?)", (tenant, forecast_id, record["target"]["target_id"],
                                                                            record["model_id"], now, encoded, _digest(json.loads(encoded))))
            known = {(s, r) for s, r in db.execute("SELECT step, revision FROM outcomes WHERE tenant=? AND forecast_id=?", (tenant, forecast_id))}
            for step, outcome in record.get("outcomes", {}).items():
                if (int(step), int(outcome["revision"])) not in known:
                    encoded = _encode(outcome)
                    db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?,?)", (tenant, forecast_id, int(step), int(outcome["revision"]), now,
                                                                               encoded, _digest(json.loads(encoded))))
            if record.get("invalidated_reason"):
                db.execute("INSERT OR IGNORE INTO invalidations VALUES (?,?,?,?)", (tenant, forecast_id, now, record["invalidated_reason"]))

    def purge(self, before: float) -> int:
        """Remove forecasts written earlier than ``before`` together with what belongs to them."""
        with self._transaction() as db:
            old = db.execute("SELECT tenant, forecast_id FROM forecasts WHERE written_at < ?", (before,)).fetchall()
            for table in ("outcomes", "invalidations", "forecasts"):
                db.executemany(f"DELETE FROM {table} WHERE tenant=? AND forecast_id=?", old)
        return len(old)

    def _assemble(self, tenant: str, forecast_id: str, body: str, expected: str) -> dict[str, Any]:
        record = self._decode(body, expected)
        outcomes: dict[str, Any] = {}
        for step, encoded, row_digest in self._read("SELECT step, body, digest FROM outcomes WHERE tenant=? AND forecast_id=? ORDER BY step, revision",
                                                    (tenant, forecast_id)):
            outcomes[str(step)] = self._decode(encoded, row_digest)
        invalid = self._read("SELECT reason FROM invalidations WHERE tenant=? AND forecast_id=?", (tenant, forecast_id))
        state = "pending" if not outcomes else "reconciled" if len(outcomes) >= len(record["forecasts"]) else "partially_reconciled"
        record.update(outcomes=outcomes, state="invalidated" if invalid else state)
        if invalid:
            record["invalidated_reason"] = invalid[0][0]
        return record

    def load(self, tenant: str, forecast_id: str) -> dict[str, Any] | None:
        rows = self._read("SELECT body, digest FROM forecasts WHERE tenant=? AND forecast_id=?", (tenant, forecast_id))
        return self._assemble(tenant, forecast_id, *rows[0]) if rows else None

    def recent(self, limit: int) -> list[dict[str, Any]]:
        """The latest forecasts, oldest first, with their outcomes: enough to rebuild health after a restart."""
        rows = self._read("SELECT tenant, forecast_id, body, digest FROM forecasts ORDER BY written_at DESC, rowid DESC LIMIT ?", (limit,))
        out = []
        for row in reversed(rows):
            try:
                out.append(self._assemble(*row))
            except (JournalError, ValueError):
                self.damaged += 1  # one unreadable row must not hide the others, and is reported in stats
        return out

    def delete(self, tenant: str, forecast_id: str, now: float) -> None:
        with self._transaction() as db:
            for table in ("outcomes", "invalidations", "forecasts"):
                db.execute(f"DELETE FROM {table} WHERE tenant=? AND forecast_id=?", (tenant, forecast_id))
            db.execute("INSERT INTO deletions VALUES (?,?,?)", (tenant, forecast_id, now))

    # ------------------------------------------------------------------ calibration artifacts
    def save_calibration(self, record: Mapping[str, Any]) -> None:
        encoded = _encode(dict(record))
        with self._transaction() as db:
            db.execute("INSERT OR IGNORE INTO calibrations VALUES (?,?,?,?)", (record["tenant_id"], record["artifact_id"], encoded,
                                                                               _digest(json.loads(encoded))))

    def approve_calibration(self, tenant: str, artifact_id: str, approver: str, now: float) -> None:
        with self._transaction() as db:
            db.execute("INSERT OR IGNORE INTO approvals VALUES (?,?,?,?)", (tenant, artifact_id, approver, now))

    def calibrations(self) -> list[dict[str, Any]]:
        approvals = {(t, a): who for t, a, who in self._read("SELECT tenant, artifact_id, approver FROM approvals")}
        out = []
        for tenant, artifact, body, expected in self._read("SELECT tenant, artifact_id, body, digest FROM calibrations ORDER BY rowid"):
            record = self._decode(body, expected)
            if (tenant, artifact) in approvals:
                record.update(status="approved", approved_by=approvals[(tenant, artifact)])
            out.append(record)
        return out

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None


__all__ = ["ForecastJournal", "JournalError"]

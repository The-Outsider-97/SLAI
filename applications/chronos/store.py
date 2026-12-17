"""Saving Chronos: games (so one survives a restart and can be replayed), what the SLAI player has learned about each kind of opponent, and the scoreboard.

Everything goes through the shared :class:`~applications.tools.database.Database` (WAL, migrations, online backups). A game is saved as one document after every
change; the columns beside it are only what lists and the scoreboard need.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..tools.database import Database, Migration
from . import rules as R
from .match import Match
from .rules import MIGRATABLE_VERSIONS, RULES_VERSION

FORMATION_SCHEMA = "chronos.formation.v3"            # v3 states capacity and Cavalry; v2 (Scouts, nine pieces) and v1 (Classic only) are still read

MIGRATIONS = (
    Migration(1, "games and opponent models", (
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        "CREATE TABLE matches (id TEXT PRIMARY KEY, mode TEXT NOT NULL, seat0 TEXT NOT NULL, seat1 TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, "
        "phase TEXT NOT NULL, winner INTEGER, reason TEXT, turns INTEGER NOT NULL, size INTEGER NOT NULL, points0 INTEGER NOT NULL, points1 INTEGER NOT NULL, doc TEXT NOT NULL)",
        "CREATE INDEX matches_updated ON matches (updated DESC)",
        "CREATE TABLE opponents (key TEXT PRIMARY KEY, doc TEXT NOT NULL, updated REAL NOT NULL)",
    )),
    Migration(2, "quarantine for documents that failed validation", (
        "CREATE TABLE quarantine (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, key TEXT NOT NULL, reason TEXT NOT NULL, doc TEXT NOT NULL, at REAL NOT NULL)",
    )),
    Migration(3, "portable custom opening formations", (
        "CREATE TABLE formations (name TEXT PRIMARY KEY, doc TEXT NOT NULL, updated REAL NOT NULL)",
    )),
)


def seat_key(seat: dict[str, Any]) -> str:
    return f"npc:{seat.get('level', 'veteran')}" if seat["kind"] == "npc" else str(seat["kind"])


class Store:
    def __init__(self, data_dir: Path) -> None:
        self.db = Database(data_dir / "chronos.sqlite3", MIGRATIONS, backups_dir=data_dir / "backups")

    # ------------------------------------------------------------------------------------------------------------------ games
    def save_match(self, m: Match) -> None:
        o = m.outcome
        p = m.state.core_points()
        self.db.execute("INSERT OR REPLACE INTO matches (id, mode, seat0, seat1, created, updated, phase, winner, reason, turns, size, points0, points1, doc) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (m.id, m.mode, seat_key(m.seats[0]), seat_key(m.seats[1]), m.created, time.time(), m.phase, None if o is None else o.winner, None if o is None else o.reason,
                         len(m.history), m.rules.size, p[0], p[1], json.dumps(m.to_json(), separators=(",", ":"))))

    def load_match(self, match_id: str) -> Match | None:
        """The saved game, or ``None``. A document that is not valid JSON or fails ``Match.from_json``'s validation raises ``RuleError("corrupt_save")``; the row is
        left where it is until :meth:`quarantine_match` moves it aside (a read never changes data)."""
        row = self.db.row("SELECT doc FROM matches WHERE id = ?", (match_id,))
        if row is None:
            return None
        try:
            data = json.loads(row["doc"])
        except ValueError as exc:
            raise R.RuleError("corrupt_save", f"This saved game cannot be restored: it is not valid JSON ({exc}).") from exc
        return Match.from_json(data)

    def quarantine_match(self, match_id: str, reason: str) -> bool:
        """Move a saved game that cannot be restored out of the games table, keeping its document and the reason (nothing is deleted)."""
        with self.db.transaction():
            row = self.db.row("SELECT doc FROM matches WHERE id = ?", (match_id,))
            if row is None:
                return False
            self.db.execute("INSERT INTO quarantine (kind, key, reason, doc, at) VALUES ('match', ?, ?, ?, ?)", (match_id, reason[:500], row["doc"], time.time()))
            self.db.execute("DELETE FROM matches WHERE id = ?", (match_id,))
        return True

    def quarantined(self, kind: str | None = None) -> list[dict[str, Any]]:
        sql, args = ("SELECT id, kind, key, reason, at FROM quarantine ORDER BY id", ()) if kind is None else ("SELECT id, kind, key, reason, at FROM quarantine WHERE kind = ? ORDER BY id", (kind,))
        return self.db.rows(sql, args)

    def delete_match(self, match_id: str) -> bool:
        cur = self.db.execute("DELETE FROM matches WHERE id = ?", (match_id,))
        return cur.rowcount > 0

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.rows("SELECT id, mode, seat0, seat1, created, updated, phase, winner, reason, turns, size, points0, points1 FROM matches ORDER BY updated DESC LIMIT ?", (limit,))
        return [{"id": r["id"], "mode": r["mode"], "seats": [r["seat0"], r["seat1"]], "created": r["created"], "updated": r["updated"], "phase": r["phase"], "winner": r["winner"],
                 "reason": r["reason"], "turns": r["turns"], "size": r["size"], "points": [r["points0"], r["points1"]]} for r in rows]

    def latest_unfinished(self, skip: tuple[str, ...] = ()) -> str | None:
        marks = ",".join("?" for _ in skip)
        versions = ",".join("?" for _ in (RULES_VERSION, *MIGRATABLE_VERSIONS))
        row = self.db.row(f"SELECT id FROM matches WHERE phase != 'over' AND CASE WHEN json_valid(doc) THEN json_extract(doc, '$.rulesVersion') END IN ({versions})"
                          + (f" AND id NOT IN ({marks})" if skip else "") + " ORDER BY updated DESC LIMIT 1", (RULES_VERSION, *MIGRATABLE_VERSIONS, *skip))
        return None if row is None else str(row["id"])

    def scoreboard(self) -> dict[str, Any]:
        """Finished games grouped by who played whom: wins for each seat's kind, draws, and the average length."""
        rows = self.db.rows("SELECT mode, seat0, seat1, winner, reason, turns FROM matches WHERE phase = 'over'")
        groups: dict[str, dict[str, Any]] = {}
        for r in rows:
            a, b = sorted((r["seat0"], r["seat1"]))
            g = groups.setdefault(f"{a} v {b}", {"matchup": f"{a} v {b}", "a": a, "b": b, "games": 0, "winsA": 0, "winsB": 0, "draws": 0, "turns": 0, "reasons": {}})
            g["games"] += 1
            g["turns"] += r["turns"]
            if r["winner"] is None:
                g["draws"] += 1
            else:
                kind = r["seat0"] if r["winner"] == 0 else r["seat1"]
                g["winsA" if kind == a else "winsB"] += 1                  # two seats of the same kind: the win counts for "A"
            g["reasons"][r["reason"] or "?"] = g["reasons"].get(r["reason"] or "?", 0) + 1
        out = []
        for g in groups.values():
            g["avgTurns"] = round(g["turns"] / g["games"], 1)
            del g["turns"]
            out.append(g)
        out.sort(key=lambda g: -g["games"])
        return {"games": len(rows), "groups": out}

    # ------------------------------------------------------------------------------------------------------------------ opponent models
    def load_model(self, key: str) -> dict[str, Any] | None:
        """The saved model document. Unparseable JSON is returned as ``{"corrupt": reason}`` so the caller can quarantine it and start afresh (never raises)."""
        row = self.db.row("SELECT doc FROM opponents WHERE key = ?", (key,))
        if row is None:
            return None
        try:
            doc = json.loads(row["doc"])
        except ValueError as exc:
            return {"corrupt": f"not valid JSON ({exc})"}
        return doc if isinstance(doc, dict) else {"corrupt": "the document is not an object"}

    def save_model(self, key: str, doc: dict[str, Any]) -> None:
        self.db.execute("INSERT OR REPLACE INTO opponents (key, doc, updated) VALUES (?, ?, ?)", (key, json.dumps(doc, separators=(",", ":")), time.time()))

    def quarantine_model(self, key: str, reason: str) -> bool:
        """Move an opponent model that failed validation aside (document and reason kept); the next load starts a fresh model."""
        with self.db.transaction():
            row = self.db.row("SELECT doc FROM opponents WHERE key = ?", (key,))
            if row is None:
                return False
            self.db.execute("INSERT INTO quarantine (kind, key, reason, doc, at) VALUES ('opponent', ?, ?, ?, ?)", (key, reason[:500], row["doc"], time.time()))
            self.db.execute("DELETE FROM opponents WHERE key = ?", (key,))
        return True

    def models(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in self.db.rows("SELECT key, doc FROM opponents"):
            try:
                out[r["key"]] = json.loads(r["doc"])
            except ValueError:
                continue                                      # a torn document is reported by ``load_model`` when it is used; listing must not fail
        return out

    def reset_models(self) -> None:
        self.db.execute("DELETE FROM opponents")

    def save_formation(self, name: str, rules: R.Rules, side: int, tiles: list[int], *, army: Any = R.CLASSIC_ARMY, previous: str | None = None) -> None:
        """A saved formation is an army and where its pieces stand, in a form that does not depend on the side. It belongs to armies of that size (``capacity``)."""
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
            raise R.RuleError("formation_name", "Name the formation using 1 to 80 characters.")
        if previous is not None and (not isinstance(previous, str) or not previous.strip() or len(previous) > 80):
            raise R.RuleError("formation_name", "The previous formation name must be valid text.")
        clean = R.validate_formation(rules, side, tiles)
        scouts, cavalry = R.validate_army(rules, army)
        zone = R.deployment_zone(rules, side)
        # Normalize orientation and board offset: one portable representation for every board that fields armies of this size.
        slots = [zone.index(t) if side == 0 else len(zone) - 1 - zone.index(t) for t in clean]
        doc = {"schema": FORMATION_SCHEMA, "capacity": rules.capacity, "scouts": scouts, "cavalry": cavalry, "slots": slots}
        with self.db.transaction():
            if previous is not None and previous != name.strip():
                if self.db.row("SELECT name FROM formations WHERE name = ?", (name.strip(),)):
                    raise R.RuleError("formation_name", "A saved formation already has that name.")
                if not self.db.row("SELECT name FROM formations WHERE name = ?", (previous,)):
                    raise R.RuleError("formation_name", "The formation being renamed does not exist.")
                self.db.execute("DELETE FROM formations WHERE name = ?", (previous,))
            self.db.execute("INSERT OR REPLACE INTO formations (name, doc, updated) VALUES (?, ?, ?)", (name.strip(), json.dumps(doc), time.time()))

    def formations(self, rules: R.Rules, side: int) -> list[dict[str, Any]]:
        out = []
        zone = R.deployment_zone(rules, side)
        for row in self.db.rows("SELECT name, doc FROM formations ORDER BY name"):
            try:
                doc = json.loads(row["doc"])
                slots = doc["slots"]
                schema = doc.get("schema")
                if schema not in (FORMATION_SCHEMA, "chronos.formation.v2", "chronos.formation.v1"):
                    raise ValueError("unknown formation schema")
                # v1 predates armies (a Classic arrangement); v2 knows Scouts only; both are nine-piece formations. v3 states its capacity and Cavalry.
                capacity = doc.get("capacity") if schema == FORMATION_SCHEMA else R.CLASSIC_PIECES
                scouts = doc.get("scouts", R.CLASSIC_SCOUTS) if schema != "chronos.formation.v1" else R.CLASSIC_SCOUTS
                cavalry = doc.get("cavalry", 0) if schema == FORMATION_SCHEMA else 0
                if type(capacity) is not int or len(slots) != capacity or any(type(c) is not int for c in slots) or set(slots) != set(range(capacity)):
                    raise ValueError("invalid portable positions")
                army = R.validate_scouts(scouts), cavalry
                if capacity != rules.capacity or (cavalry and not rules.cavalry) or not isinstance(cavalry, int) or isinstance(cavalry, bool):
                    continue                                          # a formation for armies of another size (or with Cavalry this match does not allow) simply does not apply here
                R.validate_army(rules, army)
                tiles = [zone[c if side == 0 else capacity - 1 - c] for c in slots]
                out.append({"name": row["name"], "scouts": army[0], "cavalry": army[1], "pieces": R.formation_view(rules, side, tiles)})
            except (ValueError, KeyError, TypeError, R.RuleError) as exc:
                raise R.RuleError("formation_store", f"Saved formation {row['name']!r} is corrupt: {exc}") from exc
        return out

    def backup(self, label: str = "manual") -> Path:
        return self.db.backup(label)

    def close(self) -> None:
        self.db.close()

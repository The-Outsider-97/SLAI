"""Saving Aether: matches (so one survives a restart), the scoreboard history, what the SLAI player knows about each kind of opponent, and tuned weights.

Everything goes through the shared :class:`~applications.tools.database.Database` (WAL, migrations, online backups). A match is saved as one document after
every change; the columns beside it are only what lists and the scoreboard need.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..tools.database import Database, Migration
from . import rules as R
from . import scoring
from .match import MODE_LABELS, Match, MatchError, seat_label

MIGRATIONS = (
    Migration(1, "matches, opponent models, quarantine", (
        "CREATE TABLE matches (id TEXT PRIMARY KEY, mode TEXT NOT NULL, red TEXT NOT NULL, blue TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, "
        "finished REAL, rules INTEGER NOT NULL, winner INTEGER, reason TEXT, turns INTEGER NOT NULL, wells_red INTEGER NOT NULL, wells_blue INTEGER NOT NULL, "
        "score INTEGER NOT NULL, points INTEGER NOT NULL, ai_actions INTEGER NOT NULL, doc TEXT NOT NULL)",
        "CREATE INDEX matches_updated ON matches (updated DESC)",
        "CREATE INDEX matches_finished ON matches (finished DESC)",
        "CREATE TABLE opponents (key TEXT PRIMARY KEY, doc TEXT NOT NULL, updated REAL NOT NULL)",
        "CREATE TABLE quarantine (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, key TEXT NOT NULL, reason TEXT NOT NULL, doc TEXT NOT NULL, at REAL NOT NULL)",
    )),
)


class Store:
    def __init__(self, data_dir: Path) -> None:
        self.db = Database(data_dir / "aether.sqlite3", MIGRATIONS, backups_dir=data_dir / "backups")

    # ------------------------------------------------------------------------------------------------------------------ matches
    def save_match(self, match: Match) -> None:
        record = scoring.match_record(match.state, match.seats)
        ai_actions = sum(1 for e in match.log if e["side"] in R.PLAYERS and match.kind(e["side"]) != "player" and e["kind"] in R.ACTION_KINDS)
        now = time.time()
        with self.db.transaction():
            row = self.db.row("SELECT finished FROM matches WHERE id = ?", (match.id,))
            finished = row["finished"] if row and row["finished"] else now if match.over else None
            self.db.execute("INSERT OR REPLACE INTO matches (id, mode, red, blue, created, updated, finished, rules, winner, reason, turns, wells_red, wells_blue, "
                            "score, points, ai_actions, doc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (match.id, match.mode, seat_label(match.seats[R.RED]), seat_label(match.seats[R.BLUE]), match.created, now, finished, R.RULES_VERSION,
                             match.state.winner or None, match.state.reason or None, record["turns"], record["wells"]["red"], record["wells"]["blue"], record["score"],
                             record["points"], ai_actions, json.dumps(match.to_json(), separators=(",", ":"))))

    def load_match(self, match_id: str) -> Match | None:
        """The saved match, or ``None``. A damaged document raises ``MatchError('corrupt_save')``; a read never changes data."""
        row = self.db.row("SELECT doc FROM matches WHERE id = ?", (match_id,))
        if row is None:
            return None
        try:
            data = json.loads(row["doc"])
        except ValueError as exc:
            raise MatchError("corrupt_save", f"This saved match cannot be restored: it is not valid JSON ({exc}).") from exc
        return Match.from_json(data)

    def latest_unfinished(self, skip: tuple[str, ...] = ()) -> str | None:
        marks = ",".join("?" for _ in skip)
        row = self.db.row("SELECT id FROM matches WHERE finished IS NULL AND rules = ?" + (f" AND id NOT IN ({marks})" if skip else "") + " ORDER BY updated DESC LIMIT 1",
                          (R.RULES_VERSION, *skip))
        return None if row is None else str(row["id"])

    def delete_unplayed(self, match_id: str) -> None:
        """A match left before anything happened is not worth keeping."""
        self.db.execute("DELETE FROM matches WHERE id = ? AND finished IS NULL AND turns <= 1", (match_id,))

    def history(self, limit: int = 12) -> list[dict[str, Any]]:
        """Finished matches, newest first, numbered in the order they were finished."""
        total = self.db.row("SELECT COUNT(*) AS n FROM matches WHERE finished IS NOT NULL")["n"]
        rows = self.db.rows("SELECT id, mode, red, blue, finished, winner, reason, turns, wells_red, wells_blue, score, points, ai_actions FROM matches "
                            "WHERE finished IS NOT NULL ORDER BY finished DESC LIMIT ?", (limit,))
        return [{"number": total - i, "id": r["id"], "mode": MODE_LABELS.get(r["mode"], r["mode"]), "red": r["red"], "blue": r["blue"], "at": r["finished"],
                 "winner": "Draw" if r["winner"] == R.DRAW else R.NAMES.get(r["winner"], "?"), "reason": r["reason"], "turns": r["turns"], "rounds": (r["turns"] + 1) // 2,
                 "wells": {"red": r["wells_red"], "blue": r["wells_blue"]}, "score": r["score"], "points": r["points"], "aiActions": r["ai_actions"]}
                for i, r in enumerate(rows)]

    def tally(self) -> list[dict[str, Any]]:
        """Finished matches grouped by who played whom: wins per side's kind and draws."""
        groups: dict[str, dict[str, Any]] = {}
        for r in self.db.rows("SELECT mode, red, blue, winner FROM matches WHERE finished IS NOT NULL"):
            a, b = sorted((r["red"], r["blue"]))
            g = groups.setdefault(f"{a} v. {b}", {"matchup": f"{a} v. {b}", "a": a, "b": b, "games": 0, "winsA": 0, "winsB": 0, "draws": 0})
            g["games"] += 1
            if r["winner"] == R.DRAW:
                g["draws"] += 1
            else:
                g["winsA" if (r["red"] if r["winner"] == R.RED else r["blue"]) == a else "winsB"] += 1
        return sorted(groups.values(), key=lambda g: -g["games"])

    def quarantine_match(self, match_id: str, reason: str) -> bool:
        with self.db.transaction():
            row = self.db.row("SELECT doc FROM matches WHERE id = ?", (match_id,))
            if row is None:
                return False
            self.db.execute("INSERT INTO quarantine (kind, key, reason, doc, at) VALUES ('match', ?, ?, ?, ?)", (match_id, reason[:500], row["doc"], time.time()))
            self.db.execute("DELETE FROM matches WHERE id = ?", (match_id,))
        return True

    # ------------------------------------------------------------------------------------------------------------------ opponent models
    def load_model(self, key: str) -> dict[str, Any] | None:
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
                continue
        return out

    def reset_models(self) -> None:
        self.db.execute("DELETE FROM opponents")

    def backup(self, label: str = "manual") -> Path:
        return self.db.backup(label)

    def close(self) -> None:
        self.db.close()

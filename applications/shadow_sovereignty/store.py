"""Saving the world. The extracted atlas is rebuilt from the data files each time; what is saved is the state *on top of it*: the current ownership and
feature records as one snapshot, and the undo/redo log, so a session survives a restart together with its history.

Everything goes through the shared :class:`~applications.tools.database.Database` (WAL, migrations, online backups). A commit writes the snapshot and its log
entry in one transaction; the log is bounded by the history limit (older entries fall away, the snapshot is already complete).
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from ..tools.database import Database, Migration
from ..tools.errors import StartupError
from .world import World

MIGRATIONS = (
    Migration(1, "world snapshot and history", (
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        "CREATE TABLE snapshot (id INTEGER PRIMARY KEY CHECK (id = 1), dataset TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, "
        "next_id INTEGER NOT NULL, revision INTEGER NOT NULL, owners BLOB NOT NULL, features TEXT NOT NULL)",
        "CREATE TABLE history (seq INTEGER PRIMARY KEY, label TEXT NOT NULL, at TEXT NOT NULL, entry TEXT NOT NULL)",
    )),
)


class Store:
    def __init__(self, data_dir: Path, dataset: str) -> None:
        self.dataset = dataset
        self.db = Database(data_dir / "atlas.sqlite3", MIGRATIONS, backups_dir=data_dir / "backups")

    # ------------------------------------------------------------------------------------------------------------------ loading
    def load(self, world: World) -> str | None:
        """Restore the saved state into ``world``. Returns a sentence about what was restored, or ``None`` when nothing was saved for this map."""
        row = self.db.row("SELECT * FROM snapshot WHERE id = 1")
        if row is None:
            return None
        if row["dataset"] != world.dataset or (row["width"], row["height"]) != (world.w, world.h):
            raise StartupError("The saved world belongs to a different map than the one installed.",
                               hint=f"Move {self.db.path.name} out of {self.db.path.parent} to start a new world; the old file is not changed.")
        owners = np.frombuffer(zlib.decompress(row["owners"]), dtype=np.uint32)
        if owners.size != world.owners.size:
            raise StartupError("The saved ownership does not match the map.", hint=f"Move {self.db.path.name} out of {self.db.path.parent} to start a new world.")
        world.owners = owners.copy()
        world.features = {int(f["id"]): f for f in json.loads(row["features"])}
        world.next_id, world.revision = int(row["next_id"]), int(row["revision"])
        world.history = [json.loads(r["entry"]) for r in self.db.rows("SELECT entry FROM history ORDER BY seq")]
        cursor = self.db.scalar("SELECT value FROM meta WHERE key = 'cursor'")
        world.cursor = min(max(int(cursor), 0), len(world.history)) if cursor is not None else len(world.history)
        world.touched = set(world.features)
        world._vector_cells.clear()
        return f"Restored your saved world ({len(world.history)} steps of history)."

    # ------------------------------------------------------------------------------------------------------------------ saving
    def _snapshot(self, world: World) -> None:
        self.db.execute("INSERT OR REPLACE INTO snapshot (id, dataset, width, height, next_id, revision, owners, features) VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
                        (world.dataset, world.w, world.h, world.next_id, world.revision, zlib.compress(world.owners.tobytes(), 1),
                         json.dumps(list(world.features.values()), separators=(",", ":"))))
        self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('cursor', ?)", (str(world.cursor),))

    def save(self, world: World) -> None:
        """After a commit, undo or redo: the snapshot, the cursor and the log, in one transaction."""
        with self.db.transaction():
            self._snapshot(world)
            self.db.execute("DELETE FROM history")
            self.db.conn.executemany("INSERT INTO history (seq, label, at, entry) VALUES (?, ?, ?, ?)",
                                     [(i, e["label"], e["at"], json.dumps(e, separators=(",", ":"))) for i, e in enumerate(world.history)])

    def clear(self) -> None:
        with self.db.transaction():
            for table in ("snapshot", "history", "meta"):
                self.db.execute(f"DELETE FROM {table}")

    # ------------------------------------------------------------------------------------------------------------------ upkeep
    def backup(self, label: str = "manual") -> Path:
        return self.db.backup(label)

    def backups(self) -> list[dict[str, Any]]:
        folder = self.db.backups_dir
        if folder is None or not folder.is_dir():
            return []
        return [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(folder.glob("*.sqlite3"), reverse=True)]

    def integrity(self) -> str:
        return self.db.integrity()

    def close(self) -> None:
        self.db.close()

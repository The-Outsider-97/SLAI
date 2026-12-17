"""What was found, what a person decided, and what was changed. Decisions survive re-scans and re-runs."""
from __future__ import annotations

from pathlib import Path

from applications.tools.database import Database, Migration

SCHEMA = (
    "CREATE TABLE docs (id INTEGER PRIMARY KEY, ident TEXT UNIQUE NOT NULL, source TEXT NOT NULL, title TEXT NOT NULL,"
    " files TEXT NOT NULL, words INTEGER NOT NULL DEFAULT 0, unknown_before REAL NOT NULL DEFAULT 0, unknown_after REAL,"
    " state TEXT NOT NULL DEFAULT 'scanned', output TEXT NOT NULL DEFAULT '')",
    "CREATE TABLE items (id INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, kind TEXT NOT NULL, old TEXT NOT NULL,"
    " suggestion TEXT, safe INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL DEFAULT 0, docs INTEGER NOT NULL DEFAULT 0)",
    "CREATE INDEX items_by_total ON items(total DESC)",
    "CREATE TABLE examples (id INTEGER PRIMARY KEY, item INTEGER NOT NULL, doc INTEGER NOT NULL, ctx TEXT NOT NULL,"
    " old TEXT NOT NULL, before TEXT NOT NULL, after TEXT NOT NULL)",
    "CREATE INDEX examples_by_item ON examples(item)",
    # doc = 0 means everywhere; ctx = '' means every occurrence in that scope
    "CREATE TABLE decisions (item INTEGER NOT NULL, doc INTEGER NOT NULL DEFAULT 0, ctx TEXT NOT NULL DEFAULT '',"
    " action TEXT NOT NULL, replacement TEXT, PRIMARY KEY (item, doc, ctx))",
    "CREATE TABLE changes (id INTEGER PRIMARY KEY, item INTEGER NOT NULL, doc INTEGER NOT NULL, ctx TEXT NOT NULL,"
    " old TEXT NOT NULL, new TEXT NOT NULL, before TEXT NOT NULL, after TEXT NOT NULL)",
    "CREATE INDEX changes_by_doc ON changes(doc)",
)


def open_store(path) -> Database:
    return Database(Path(path), (Migration(1, "first version", SCHEMA),))

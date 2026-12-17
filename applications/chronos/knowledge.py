"""Chronos's tactics library, kept in and retrieved from SLAI's governed knowledge repository (``assurance.KnowledgeRepository``: immutable revisions,
project scoping, row-level access) and searched with its ``ScopedLexicalRetriever``.

The application boundary (this file, never request data) builds the one trusted ``AccessContext``: principal ``chronos-runtime``, member of project ``chronos``,
allowed to write and to review (the ``validated`` flag in ``data/tactics.json`` is that review). Seeding is idempotent: unchanged tactics are left alone, edited
ones get a new revision, tactics removed or no longer validated are archived, never deleted. When the repository cannot be opened the library is read from the
JSON file directly, and ``status()`` says so; the decision still has its tactics.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

PROJECT = "chronos"
PRINCIPAL = "chronos-runtime"
KIND = "tactic"
SOURCE_ID = "chronos-tactics-library"
RECORD_PREFIX = "chronos:tactic:"


class KnowledgeStoreError(RuntimeError):
    """The governed store could not be opened, seeded or searched (the message says why)."""


def load_library(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for t in data.get("tactics", []):
        if isinstance(t, dict) and t.get("validated") and isinstance(t.get("id"), str) and isinstance(t.get("when"), list) and isinstance(t.get("favors"), dict):
            out.append(t)
    return out


def tactic_text(t: dict[str, Any]) -> str:
    return " ".join(t["when"]) + " " + t["id"].replace("-", " ")


def tactic_payload(t: dict[str, Any]) -> dict[str, Any]:
    return {"statement": tactic_text(t), "title": t["id"].replace("-", " "), "tactic": dict(t)}


class TacticStore:
    def __init__(self, path: Path, tactics: list[dict[str, Any]]) -> None:
        self.path = path
        self.tactics = list(tactics)
        self.by_id = {t["id"]: t for t in tactics}
        self.repo: Any = None
        self.retriever: Any = None
        self.access: Any = None
        self._api: dict[str, Any] = {}
        self._lock = threading.RLock()
        self.opened = False
        self.seeded = self.unchanged = self.archived = self.searches = self.hits = self.errors = 0
        self.last_error: str | None = None
        self.last_search_ms: float | None = None

    @staticmethod
    def _import() -> dict[str, Any]:
        try:
            from src.agents.knowledge.assurance import KnowledgeRepository, ScopedLexicalRetriever            # type: ignore
            from src.agents.knowledge.assurance.contracts import AccessContext, Lifecycle, RecordDraft, Scope  # type: ignore
        except Exception as exc:                                    # noqa: BLE001 - whatever stops the import is the reason
            raise KnowledgeStoreError(f"SLAI knowledge assurance API unavailable ({type(exc).__name__}: {exc})") from exc
        return {"Repo": KnowledgeRepository, "Retriever": ScopedLexicalRetriever, "Access": AccessContext, "Lifecycle": Lifecycle, "Draft": RecordDraft, "Scope": Scope}

    def open(self) -> "TacticStore":
        with self._lock:
            if self.opened:
                return self
            api = self._api = self._import()
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.repo = api["Repo"](str(self.path))
                self.retriever = api["Retriever"](self.repo)
                self.access = api["Access"](principal_id=PRINCIPAL, project_ids=frozenset({PROJECT}), can_write=True, can_review=True)
                self.seed()
                self.opened = True
            except KnowledgeStoreError:
                raise
            except Exception as exc:                                # noqa: BLE001 - authorisation refusals, sqlite errors ...
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise KnowledgeStoreError(self.last_error) from exc
            return self

    def _draft(self, t: dict[str, Any], status: Any) -> Any:
        a = self._api
        return a["Draft"](kind=KIND, scope=a["Scope"].PROJECT, project_id=PROJECT, payload=tactic_payload(t), status=status, source_ids=(SOURCE_ID,))

    def seed(self) -> None:
        a = self._api
        active = a["Lifecycle"].ACTIVE
        wanted = {RECORD_PREFIX + t["id"]: t for t in self.tactics}
        for rid, t in wanted.items():
            current = self.repo.get(rid, self.access)
            draft = self._draft(t, active)
            if current is None:
                self.repo.create(draft, self.access, record_id=rid, reason="seed chronos tactics library")
                self.seeded += 1
            elif current.draft.payload != draft.payload or current.draft.status != active:
                self.repo.revise(rid, current.revision, draft, self.access, reason="tactics library changed")
                self.seeded += 1
            else:
                self.unchanged += 1
        for rev in self.repo.query(self.access, kind=KIND, project_id=PROJECT, limit=1000):
            if rev.record_id.startswith(RECORD_PREFIX) and rev.record_id not in wanted and rev.draft.status == active:
                self.repo.revise(rev.record_id, rev.revision, self._draft(rev.draft.payload["tactic"], a["Lifecycle"].ARCHIVED), self.access, reason="removed from library")
                self.archived += 1

    def search(self, tags: set[str], k: int | None = None) -> list[str]:
        """Tactic ids ranked by the governed repository for these situation tags. Raises ``KnowledgeStoreError`` when the repository fails."""
        with self._lock:
            if not self.opened:
                self.open()
            query = " ".join(sorted(tags)).strip()
            if not query:
                return []
            t0 = time.perf_counter()
            try:
                res = self.retriever.search(query, self.access, project_id=PROJECT, kind=KIND, k=min(100, k or len(self.tactics) + 2))
            except Exception as exc:                                # noqa: BLE001
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise KnowledgeStoreError(self.last_error) from exc
            finally:
                self.last_search_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self.searches += 1
            ids = [h.record_id[len(RECORD_PREFIX):] for h in res.hits if h.record_id.startswith(RECORD_PREFIX)]
            self.hits += len(ids)
            return ids

    def lookup(self, tags: set[str]) -> list[str]:
        """The library read directly (no repository): every tactic whose conditions all hold."""
        return [t["id"] for t in self.tactics if set(t["when"]) <= tags]

    def status(self) -> dict[str, Any]:
        return {"path": str(self.path), "opened": self.opened, "project": PROJECT, "principal": PRINCIPAL, "tactics": len(self.tactics), "recordsSeededThisRun": self.seeded,
                "recordsUnchanged": self.unchanged, "recordsArchived": self.archived, "searches": self.searches, "tacticsReturned": self.hits, "errors": self.errors,
                "lastError": self.last_error, "lastSearchMs": self.last_search_ms}

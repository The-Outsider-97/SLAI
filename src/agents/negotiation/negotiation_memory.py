"""Scoped memory adapter for session recovery and authorised domain experience.

This is *not* a datastore.  It stores two kinds of records in an injected, existing protected store
(``SecureMemory``: capability-gated, tenant-scoped, TTL-bound, audited):

* **session snapshots** -- needed to recover a negotiation after a restart.  They contain the
  principal's private preferences and therefore live only in this protected store, never in
  SharedMemory, logs or published summaries;
* **experience records** -- redacted, validated outcome records produced by ``negotiation_analysis``
  for Learning/Adaptive/Evaluation hand-off, bounded in number and age.

With no store bound the adapter is disabled: sessions then live only in the running engine and cannot
be recovered after a restart.  Nothing is pickled; every record is JSON-safe data, re-validated on
restore.  Tenant isolation is enforced by the store (the tenant is part of every access context) and
additionally checked here on every loaded record.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping
from typing import Any

from .negotiation_session import NegotiationSession
from .negotiation_types import NegotiationSettings
from .utils.negotiation_errors import NegotiationDependencyError, NegotiationPersistenceError
from .utils.negotiation_helpers import identifier, integer

_REQUIRED = ("add", "get", "update", "delete", "recall", "internal_context")
_COMPONENT = "negotiation_memory"
_SESSION_PREFIX = "negsess-"


class NegotiationMemory:
    def __init__(self, settings: NegotiationSettings, store: Any = None) -> None:
        self._cfg = settings.memory
        if store is not None:
            missing = [name for name in _REQUIRED if not callable(getattr(store, name, None))]
            if missing:
                raise NegotiationDependencyError("Memory store lacks the required interface", context={"missing": ",".join(missing)})
        self._store = store

    @property
    def store(self) -> Any:
        return self._store

    @property
    def enabled(self) -> bool:
        return self._store is not None

    # ------------------------------------------------------------------ helpers
    def _context(self, purpose: str, tenant_id: str) -> dict[str, Any]:
        return self._store.internal_context(purpose, principal=_COMPONENT, tenant_id=identifier(tenant_id, "tenant_id"))

    @staticmethod
    def _entry_id(session_id: str) -> str:
        return f"{_SESSION_PREFIX}{identifier(session_id, 'session_id')}"

    # ------------------------------------------------------------------ sessions
    def save_session(self, session: NegotiationSession) -> bool:
        """Persist the session snapshot; returns ``False`` when no store is bound. Failures raise."""
        if not self.enabled:
            return False
        entry_id = self._entry_id(session.session_id)
        snapshot = session.snapshot()
        tags = [self._cfg.session_tag]
        context = self._context(self._cfg.session_purpose, session.tenant_id)
        try:
            if self._store.update(entry_id, snapshot, context, tags=tags, ttl_seconds=self._cfg.session_ttl_seconds, sensitivity=1.0):
                return True
            self._store.add(
                snapshot, tags=tags, sensitivity=1.0, ttl_seconds=self._cfg.session_ttl_seconds, purpose=self._cfg.session_purpose,
                owner=self._cfg.owner, classification=self._cfg.classification, source=_COMPONENT, entry_id=entry_id,
                tenant_id=session.tenant_id,
            )
        except Exception as exc:
            raise NegotiationPersistenceError("Session could not be persisted", cause=exc) from exc
        return True

    def load_session(self, tenant_id: str, session_id: str) -> NegotiationSession | None:
        """Recover a session of this tenant, or ``None`` when absent, expired or not accessible."""
        if not self.enabled:
            return None
        try:
            entry = self._store.get(self._entry_id(session_id), self._context(self._cfg.session_purpose, tenant_id))
        except Exception as exc:
            raise NegotiationPersistenceError("Session could not be read", cause=exc) from exc
        if not entry:
            return None
        data = entry.get("data") if isinstance(entry, Mapping) else None
        if not isinstance(data, Mapping) or data.get("tenant_id") != tenant_id or data.get("session_id") != session_id:
            raise NegotiationPersistenceError("Stored session does not belong to the requesting tenant")
        return NegotiationSession.restore(data)

    def delete_session(self, tenant_id: str, session_id: str) -> bool:
        if not self.enabled:
            return False
        try:
            return bool(self._store.delete(self._entry_id(session_id), self._context(self._cfg.session_purpose, tenant_id), reason="negotiation_session_deleted"))
        except Exception as exc:
            raise NegotiationPersistenceError("Session could not be deleted", cause=exc) from exc

    # ------------------------------------------------------------------ experience
    def record_experience(self, tenant_id: str, record: Mapping[str, Any]) -> str | None:
        """Store one redacted outcome record; the oldest are removed beyond ``max_experience_records``."""
        if not self.enabled:
            return None
        context = self._context(self._cfg.experience_purpose, tenant_id)
        try:
            entry_id = self._store.add(
                dict(record), tags=[self._cfg.experience_tag], sensitivity=0.6, ttl_seconds=self._cfg.experience_ttl_seconds,
                purpose=self._cfg.experience_purpose, owner=self._cfg.owner, classification=self._cfg.classification,
                source=_COMPONENT, tenant_id=tenant_id,
            )
            held = self._store.recall(self._cfg.experience_tag, None, context)
            excess = len(held) - self._cfg.max_experience_records
            if excess > 0:
                held.sort(key=lambda e: e["meta"]["created_at"])
                for old in held[:excess]:
                    self._store.delete(old["meta"]["entry_id"], context, reason="negotiation_experience_bound")
        except Exception as exc:
            raise NegotiationPersistenceError("Experience record could not be stored", cause=exc) from exc
        return entry_id

    def experiences(self, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        bound = integer(limit, 1, self._cfg.max_experience_records, "limit")
        try:
            entries = self._store.recall(self._cfg.experience_tag, bound, self._context(self._cfg.experience_purpose, tenant_id))
        except Exception as exc:
            raise NegotiationPersistenceError("Experience records could not be read", cause=exc) from exc
        return [dict(e["data"]) for e in entries]


__all__ = ["NegotiationMemory"]

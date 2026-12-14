"""Subsystem-owned persistence of session metadata into an injected protected store (``SecureMemory``).

Snapshots are written on lifecycle changes and around dispatch, never per control tick, and hold the
plant definition, the controller profile and dispatch intent -- no telemetry.  Without a store, sessions
live only in the running engine; live operation refuses to start without one.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping
from typing import Any

from .control_types import ControlSettings
from .utils.control_errors import ControlDependencyError, ControlPersistenceError
from .utils.control_helpers import digest, identifier

_REQUIRED = ("add", "get", "update", "delete", "internal_context")
_COMPONENT = "control_memory"


class ControlMemory:
    def __init__(self, settings: ControlSettings, store: Any = None) -> None:
        self._cfg = settings.persistence
        if store is not None:
            missing = [name for name in _REQUIRED if not callable(getattr(store, name, None))]
            if missing:
                raise ControlDependencyError("Memory store lacks the required interface", context={"missing": ",".join(missing)})
        self._store = store

    @property
    def store(self) -> Any:
        return self._store

    @property
    def enabled(self) -> bool:
        return self._store is not None

    def _context(self, tenant_id: str) -> Any:
        return self._store.internal_context(self._cfg["session_purpose"], principal=_COMPONENT,
                                            tenant_id=identifier(tenant_id, "tenant_id"))

    @staticmethod
    def _entry_id(tenant_id: str, session_id: str) -> str:
        key = digest([identifier(tenant_id, "tenant_id"), identifier(session_id, "session_id")])
        return f"ctlsess-{key[:48]}"

    def save(self, snapshot: Mapping[str, Any]) -> bool:
        """``False`` when no store is bound; storage failures raise."""
        if not self.enabled:
            return False
        tenant = snapshot["tenant_id"]
        entry_id = self._entry_id(tenant, snapshot["session_id"])
        tags, ttl = [self._cfg["session_tag"]], self._cfg["session_ttl_seconds"]
        try:
            if self._store.update(entry_id, dict(snapshot), self._context(tenant), tags=tags, ttl_seconds=ttl, sensitivity=1.0):
                return True
            self._store.add(dict(snapshot), tags=tags, sensitivity=1.0, ttl_seconds=ttl, purpose=self._cfg["session_purpose"],
                            owner=self._cfg["owner"], classification=self._cfg["classification"], source=_COMPONENT,
                            entry_id=entry_id, tenant_id=tenant)
        except Exception as exc:
            raise ControlPersistenceError("Session could not be persisted", cause=exc) from exc
        return True

    def load(self, tenant_id: str, session_id: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        try:
            entry = self._store.get(self._entry_id(tenant_id, session_id), self._context(tenant_id))
        except Exception as exc:
            raise ControlPersistenceError("Session could not be read", cause=exc) from exc
        if not entry:
            return None
        data = entry.get("data") if isinstance(entry, Mapping) else None
        if not isinstance(data, Mapping) or data.get("tenant_id") != tenant_id or data.get("session_id") != session_id:
            raise ControlPersistenceError("Stored session does not belong to the requesting tenant")
        return dict(data)


__all__ = ["ControlMemory"]

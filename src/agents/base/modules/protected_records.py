"""Tenant-scoped JSON records in the existing protected store (``SecureMemory``).

An adapter, not a datastore: capability checks, tenant ownership, expiry, auditing and deletion stay with the injected
store. It exists so that subsystem memory façades share one implementation of "update, else add", ownership re-checks and
subject tagging. Records tagged for a data subject are found by Governance's own deletion and access providers.
Failures raise ``error``; without a store every read is empty and every write returns ``False``.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

_REQUIRED = ("add", "get", "update", "delete", "recall", "internal_context")


@dataclass(frozen=True)
class RecordPolicy:
    component: str          # principal used towards the store
    purpose: str
    owner: str
    classification: str
    ttl_seconds: int


class ProtectedRecords:
    def __init__(self, store: Any, policy: RecordPolicy, *, error: type[Exception], unavailable: type[Exception]) -> None:
        if store is not None:
            missing = [n for n in _REQUIRED if not callable(getattr(store, n, None))]
            if missing:
                raise unavailable("Memory store lacks the required interface", context={"missing": ",".join(missing)})  # type: ignore[call-arg]
        self._store, self._policy, self._error = store, policy, error

    @property
    def store(self) -> Any:
        return self._store

    @property
    def enabled(self) -> bool:
        return self._store is not None

    def _context(self, tenant_id: str) -> dict[str, Any]:
        return self._store.internal_context(self._policy.purpose, principal=self._policy.component, tenant_id=tenant_id)

    @staticmethod
    def _tags(kind: str, tenant_id: str, subject_id: Optional[str]) -> list[str]:
        if subject_id is None:
            return [kind]
        from src.agents.governance.deletion_adapters import subject_tag

        return [kind, subject_tag(tenant_id, subject_id)]

    def _fail(self, message: str, exc: Exception) -> Exception:
        return self._error(message, cause=exc)  # type: ignore[call-arg]

    def save(self, kind: str, tenant_id: str, record_id: str, data: Mapping[str, Any], *, subject_id: Optional[str] = None) -> bool:
        if not self.enabled:
            return False
        p, tags = self._policy, self._tags(kind, tenant_id, subject_id)
        body = {"tenant_id": tenant_id, "record_id": record_id, "kind": kind, "data": dict(data)}
        try:
            if not self._store.update(f"{kind}-{record_id}", body, self._context(tenant_id), tags=tags, ttl_seconds=p.ttl_seconds, sensitivity=1.0):
                self._store.add(body, tags=tags, sensitivity=1.0, ttl_seconds=p.ttl_seconds, purpose=p.purpose, owner=p.owner,
                                classification=p.classification, source=p.component, entry_id=f"{kind}-{record_id}", tenant_id=tenant_id)
        except Exception as exc:
            raise self._fail("Record could not be stored", exc) from exc
        return True

    def load(self, kind: str, tenant_id: str, record_id: str) -> Optional[dict[str, Any]]:
        if not self.enabled:
            return None
        try:
            entry = self._store.get(f"{kind}-{record_id}", self._context(tenant_id))
        except Exception as exc:
            raise self._fail("Record could not be read", exc) from exc
        if not entry:
            return None
        body = entry.get("data") if isinstance(entry, Mapping) else None
        if not isinstance(body, Mapping) or (body.get("tenant_id"), body.get("record_id"), body.get("kind")) != (tenant_id, record_id, kind):
            raise self._error("Stored record does not belong to the requesting tenant")  # type: ignore[call-arg]
        return dict(body["data"])

    def list(self, kind: str, tenant_id: str, limit: int) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        try:
            entries = self._store.recall(kind, limit, self._context(tenant_id))
        except Exception as exc:
            raise self._fail("Records could not be read", exc) from exc
        return [dict(e["data"]["data"]) for e in entries if e["data"].get("tenant_id") == tenant_id and e["data"].get("kind") == kind]

    def delete(self, kind: str, tenant_id: str, record_id: str, *, reason: str) -> bool:
        if not self.enabled:
            return False
        try:
            return bool(self._store.delete(f"{kind}-{record_id}", self._context(tenant_id), reason=reason))
        except Exception as exc:
            raise self._fail("Record could not be deleted", exc) from exc


__all__ = ["ProtectedRecords", "RecordPolicy"]

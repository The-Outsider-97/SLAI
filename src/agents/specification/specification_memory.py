"""Scoped repository of specification records, kept by the injected protected store (``SecureMemory``).

Without a store, specifications live only in the running engine; that is reported, never hidden.  A record is plain JSON data
and is validated again when it is read.
"""
from __future__ import annotations

__version__ = "2.5.0"

from typing import Any, Optional

from src.agents.base.modules.protected_records import ProtectedRecords, RecordPolicy

from .specification_types import SpecificationSettings
from .utils.specification_errors import SpecificationDependencyError, SpecificationPersistenceError

_KIND = "specification"


class SpecificationMemory:
    def __init__(self, settings: SpecificationSettings, store: Any = None) -> None:
        m = settings.memory
        self._records = ProtectedRecords(store, RecordPolicy("specification_memory", m.purpose, m.owner, m.classification, m.ttl_seconds),
                                         error=SpecificationPersistenceError, unavailable=SpecificationDependencyError)

    @property
    def store(self) -> Any:
        return self._records.store

    @property
    def enabled(self) -> bool:
        return self._records.enabled

    def save(self, record: dict[str, Any]) -> bool:
        return self._records.save(_KIND, record["tenant_id"], record["spec_id"], record)

    def load(self, tenant_id: str, spec_id: str) -> Optional[dict[str, Any]]:
        record = self._records.load(_KIND, tenant_id, spec_id)
        if record is not None and (record.get("tenant_id"), record.get("spec_id")) != (tenant_id, spec_id):
            raise SpecificationPersistenceError("Stored specification does not belong to the requesting tenant")
        return record

    def list(self, tenant_id: str, limit: int) -> list[dict[str, Any]]:
        return self._records.list(_KIND, tenant_id, limit)

    def delete(self, tenant_id: str, spec_id: str) -> bool:
        return self._records.delete(_KIND, tenant_id, spec_id, reason="specification_deleted")


__all__ = ["SpecificationMemory"]

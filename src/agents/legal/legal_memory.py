"""Stored assessments of a verified principal, in the injected protected store (``SecureMemory``).

An assessment is stored only on request.  It keeps the digests of its sources, norms and settings, so that reading it later
shows whether it still stands.  It is never legal authority and never training data.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any

from src.agents.base.modules.protected_records import ProtectedRecords, RecordPolicy
from src.agents.base.modules.trusted_scope import TrustedScope

from .legal_types import LegalSettings
from .utils.legal_errors import LegalDependencyError, LegalPersistenceError, LegalStateError

_KIND = "legal-assessment"


class LegalMemory:
    def __init__(self, settings: LegalSettings, store: Any = None) -> None:
        m = settings.memory
        self._records = ProtectedRecords(store, RecordPolicy("legal_memory", m.purpose, m.owner, m.classification, m.ttl_seconds), error=LegalPersistenceError, unavailable=LegalDependencyError)

    @property
    def enabled(self) -> bool:
        return self._records.enabled

    def save(self, scope: TrustedScope, assessment_id: str, data: Mapping[str, Any]) -> None:
        if not self._records.save(_KIND, scope.tenant_id, assessment_id, {**data, "owner": scope.principal_id}, subject_id=scope.principal_id):
            raise LegalDependencyError("No protected store is bound; the assessment was not stored")

    def load(self, scope: TrustedScope, assessment_id: str) -> dict[str, Any]:
        """The principal's own assessment; somebody else's looks the same as one that does not exist."""
        record = self._records.load(_KIND, scope.tenant_id, assessment_id)
        if record is None or record.get("owner") != scope.principal_id:
            raise LegalStateError("Unknown assessment")
        return record

    def delete(self, scope: TrustedScope, assessment_id: str) -> bool:
        self.load(scope, assessment_id)
        return self._records.delete(_KIND, scope.tenant_id, assessment_id, reason="legal_assessment_deleted")


__all__ = ["LegalMemory"]

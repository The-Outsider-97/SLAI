"""Learner records of a verified person, in the injected protected store (``SecureMemory``).

Sessions and competency states are stored only when the session asks for it and Governance or the host vouches for the
learner.  Records carry Governance's subject tag, so its access and erasure providers find them.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any, Optional

from src.agents.base.modules.protected_records import ProtectedRecords, RecordPolicy

from .pedagogy_types import PedagogySettings
from .utils.pedagogy_errors import PedagogyDependencyError, PedagogyLimitError, PedagogyPersistenceError
from .utils.pedagogy_helpers import digest

_SESSION, _LEARNER = "pedagogy-session", "pedagogy-learner"


class PedagogyMemory:
    def __init__(self, settings: PedagogySettings, store: Any = None) -> None:
        m = settings.memory
        self._limit = m.max_sessions_per_learner
        self._records = ProtectedRecords(store, RecordPolicy("pedagogy_memory", m.purpose, m.owner, m.classification, m.ttl_seconds), error=PedagogyPersistenceError, unavailable=PedagogyDependencyError)

    @property
    def enabled(self) -> bool:
        return self._records.enabled

    @staticmethod
    def _learner_id(tenant: str, principal: str) -> str:
        return digest([tenant, principal])[:40]

    def save(self, session: Mapping[str, Any]) -> None:
        """The session, and the learner's competency states for later sessions."""
        tenant, principal = session["tenant_id"], session["principal"]
        self._records.save(_SESSION, tenant, session["session_id"], session, subject_id=principal)
        states = {**self.states(tenant, principal), **session["states"]}
        self._records.save(_LEARNER, tenant, self._learner_id(tenant, principal), {"principal": principal, "states": states}, subject_id=principal)

    def make_room(self, tenant: str, principal: str, now: float) -> None:
        """Before a new session: remove the learner's oldest finished ones above the configured number. The evidence they gave stays."""
        mine = sorted((s for s in self._records.list(_SESSION, tenant, 1_000_000) if s["principal"] == principal), key=lambda s: s["created_at"])
        surplus = len(mine) - self._limit + 1
        finished = [s for s in mine if s["status"] == "closed" or s["expires_at"] <= now]
        if surplus > len(finished):
            raise PedagogyLimitError("Too many stored sessions; close one first", context={"limit": self._limit})
        for s in finished[: max(0, surplus)]:
            self._records.delete(_SESSION, tenant, s["session_id"], reason="session_limit")

    def session(self, tenant: str, session_id: str) -> Optional[dict[str, Any]]:
        return self._records.load(_SESSION, tenant, session_id)

    def states(self, tenant: str, principal: str) -> dict[str, Any]:
        record = self._records.load(_LEARNER, tenant, self._learner_id(tenant, principal))
        return {} if record is None or record["principal"] != principal else dict(record["states"])

    def erase(self, tenant: str, principal: str) -> int:
        """Every record of this learner; raises when something could not be removed."""
        removed = 0
        while True:
            mine = [s for s in self._records.list(_SESSION, tenant, 1_000_000) if s["principal"] == principal]
            if not mine:
                break
            gone = sum(self._records.delete(_SESSION, tenant, s["session_id"], reason="learner_erasure") for s in mine)
            if gone != len(mine):
                raise PedagogyPersistenceError("Not every learner record could be erased")
            removed += gone
        removed += int(self._records.delete(_LEARNER, tenant, self._learner_id(tenant, principal), reason="learner_erasure"))
        if self.states(tenant, principal):
            raise PedagogyPersistenceError("Not every learner record could be erased")
        return removed


__all__ = ["PedagogyMemory"]

"""Scoped persistence through the shared SecureMemory interface (never a private ledger).

Three record families, kept apart so that retention, sensitivity and access can differ:

* **session**      experiment metadata, protocol revisions, approvals, run summaries, ledger (tag ``experimentation.session``);
* **observations** per-run observation rows, private to the experiment (tag ``experimentation.observations``);
* **evidence**     redacted manifests, analysis reports and replication records (tag ``experimentation.evidence``).

All access is tenant-scoped through ``store.internal_context``.  Without a bound store the memory is *disabled*: every
read returns nothing and every write is a no-op returning ``False``/``None`` -- experiments then live only in process
memory and cannot be recovered after a restart; that limitation is reported, not hidden.  Persistence failures raise
``ExperimentationPersistenceError`` (fail closed) and never include record content.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any

from .experimentation_protocol import ProtocolManager
from .experimentation_session import Experiment
from .experimentation_types import ExperimentationSettings
from .utils.experimentation_errors import ExperimentationDependencyError, ExperimentationPersistenceError
from .utils.experimentation_helpers import identifier, integer, json_safe

_REQUIRED = ("add", "get", "update", "delete", "recall", "internal_context")
_COMPONENT = "experimentation_memory"


class ExperimentationMemory:
    def __init__(self, settings: ExperimentationSettings, store: Any = None) -> None:
        self._cfg = settings.memory
        self._settings = settings
        if store is not None:
            missing = [name for name in _REQUIRED if not callable(getattr(store, name, None))]
            if missing:
                raise ExperimentationDependencyError("Memory store lacks the required interface", context={"missing": ",".join(missing)})
        self._store = store

    @property
    def enabled(self) -> bool:
        return self._store is not None

    # ------------------------------------------------------------------ helpers
    def _context(self, purpose: str, tenant_id: str) -> dict[str, Any]:
        return self._store.internal_context(purpose, principal=_COMPONENT, tenant_id=identifier(tenant_id, "tenant_id"))

    @staticmethod
    def _session_id(experiment_id: str) -> str:
        return f"expsess-{identifier(experiment_id, 'experiment_id')}"

    @staticmethod
    def _obs_id(experiment_id: str, run_id: str) -> str:
        return f"expobs-{identifier(experiment_id, 'experiment_id')}-{identifier(run_id, 'run_id')}"

    def _upsert(self, entry_id: str, data: Mapping[str, Any], tenant_id: str, *, tag: str, purpose: str, ttl: int, sensitivity: float) -> None:
        context = self._context(purpose, tenant_id)
        if self._store.update(entry_id, dict(data), context, tags=[tag], ttl_seconds=ttl, sensitivity=sensitivity):
            return
        self._store.add(dict(data), tags=[tag], sensitivity=sensitivity, ttl_seconds=ttl, purpose=purpose, owner=self._cfg.owner,
                        classification=self._cfg.classification, source=_COMPONENT, entry_id=entry_id, tenant_id=tenant_id)

    # ------------------------------------------------------------------ sessions
    def save_session(self, exp: Experiment) -> bool:
        if not self.enabled:
            return False
        try:
            self._upsert(self._session_id(exp.experiment_id), exp.snapshot(), exp.tenant_id, tag=self._cfg.session_tag, purpose=self._cfg.session_purpose,
                         ttl=self._cfg.session_ttl_seconds, sensitivity=1.0)
        except Exception as exc:
            raise ExperimentationPersistenceError("Experiment session could not be persisted", cause=exc) from exc
        return True

    def load_session(self, tenant_id: str, experiment_id: str, manager: ProtocolManager, now: float) -> Experiment | None:
        if not self.enabled:
            return None
        try:
            entry = self._store.get(self._session_id(experiment_id), self._context(self._cfg.session_purpose, tenant_id))
        except Exception as exc:
            raise ExperimentationPersistenceError("Experiment session could not be read", cause=exc) from exc
        if not entry:
            return None
        data = entry.get("data") if isinstance(entry, Mapping) else None
        if not isinstance(data, Mapping) or data.get("tenant_id") != tenant_id or data.get("experiment_id") != experiment_id:
            raise ExperimentationPersistenceError("Stored session does not belong to the requesting tenant")
        exp = Experiment.restore(data, self._settings, manager, now)
        for run in exp.runs.values():
            rows = self.load_observations(tenant_id, experiment_id, run.run_id)
            if rows is not None:
                exp.restore_rows(run.run_id, rows)
        return exp

    def delete_session(self, tenant_id: str, experiment_id: str, run_ids: tuple[str, ...] = ()) -> bool:
        if not self.enabled:
            return False
        try:
            ok = bool(self._store.delete(self._session_id(experiment_id), self._context(self._cfg.session_purpose, tenant_id), reason="experimentation_session_deleted"))
            for run_id in run_ids:
                self._store.delete(self._obs_id(experiment_id, run_id), self._context(self._cfg.observation_purpose, tenant_id), reason="experimentation_observations_deleted")
        except Exception as exc:
            raise ExperimentationPersistenceError("Experiment session could not be deleted", cause=exc) from exc
        return ok

    # ------------------------------------------------------------------ observations
    def save_observations(self, exp: Experiment, run_id: str) -> bool:
        if not self.enabled:
            return False
        run = exp.get_run(run_id)
        payload = {"tenant_id": exp.tenant_id, "experiment_id": exp.experiment_id, "run_id": run.run_id, "data_digest": run.data_digest, "rows": json_safe(run.rows)}
        try:
            self._upsert(self._obs_id(exp.experiment_id, run.run_id), payload, exp.tenant_id, tag=self._cfg.observation_tag, purpose=self._cfg.observation_purpose,
                         ttl=self._cfg.observation_ttl_seconds, sensitivity=1.0)
        except Exception as exc:
            raise ExperimentationPersistenceError("Observations could not be persisted", cause=exc) from exc
        return True

    def load_observations(self, tenant_id: str, experiment_id: str, run_id: str) -> list[dict[str, Any]] | None:
        if not self.enabled:
            return None
        try:
            entry = self._store.get(self._obs_id(experiment_id, run_id), self._context(self._cfg.observation_purpose, tenant_id))
        except Exception as exc:
            raise ExperimentationPersistenceError("Observations could not be read", cause=exc) from exc
        if not entry:
            return None
        data = entry.get("data") if isinstance(entry, Mapping) else None
        if not isinstance(data, Mapping) or data.get("tenant_id") != tenant_id or data.get("experiment_id") != experiment_id or data.get("run_id") != run_id:
            raise ExperimentationPersistenceError("Stored observations do not belong to the requesting experiment")
        return list(data.get("rows", []))

    # ------------------------------------------------------------------ evidence
    def record_evidence(self, tenant_id: str, record: Mapping[str, Any]) -> str | None:
        """Store one redacted evidence record; the oldest are removed beyond ``max_evidence_records``."""
        if not self.enabled:
            return None
        context = self._context(self._cfg.evidence_purpose, tenant_id)
        try:
            entry_id = self._store.add(json_safe(dict(record)), tags=[self._cfg.evidence_tag], sensitivity=0.6, ttl_seconds=self._cfg.evidence_ttl_seconds,
                                       purpose=self._cfg.evidence_purpose, owner=self._cfg.owner, classification=self._cfg.classification, source=_COMPONENT, tenant_id=tenant_id)
            held = self._store.recall(self._cfg.evidence_tag, None, context)
            excess = len(held) - self._cfg.max_evidence_records
            if excess > 0:
                held.sort(key=lambda e: e["meta"]["created_at"])
                for old in held[:excess]:
                    self._store.delete(old["meta"]["entry_id"], context, reason="experimentation_evidence_bound")
        except Exception as exc:
            raise ExperimentationPersistenceError("Evidence record could not be stored", cause=exc) from exc
        return entry_id

    def evidence(self, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        bound = integer(limit, 1, self._cfg.max_evidence_records, "limit")
        try:
            entries = self._store.recall(self._cfg.evidence_tag, bound, self._context(self._cfg.evidence_purpose, tenant_id))
        except Exception as exc:
            raise ExperimentationPersistenceError("Evidence records could not be read", cause=exc) from exc
        return [dict(e["data"]) for e in entries]


__all__ = ["ExperimentationMemory"]

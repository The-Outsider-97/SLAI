"""Bounded, tenant-scoped index of issued forecasts, over an injected protected store (``SecureMemory``).

A record holds what reconciliation needs: identity, model and configuration revisions, the predicted
values and outcomes.  It never holds the input series.  Without a store, records live only in this
process.  Retention and encryption belong to the store; this module sets the time to live.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from threading import RLock
from typing import Any

from .prediction_types import PredictionSettings
from .utils.prediction_errors import (ForecastNotFoundError, PredictionDependencyError,
                                      PredictionPersistenceError)
from .utils.prediction_helpers import digest, identifier

_REQUIRED = ("add", "get", "update", "delete", "internal_context")
_COMPONENT = "prediction_memory"


class PredictionMemory:
    def __init__(self, settings: PredictionSettings, store: Any = None) -> None:
        self._cfg = settings.persistence
        self._capacity = settings.limits["max_forecasts_indexed"]
        if store is not None:
            missing = [name for name in _REQUIRED if not callable(getattr(store, name, None))]
            if missing:
                raise PredictionDependencyError("Memory store lacks the required interface", context={"missing": ",".join(missing)})
        self._store = store
        self._index: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._lock = RLock()

    @property
    def enabled(self) -> bool:
        return self._store is not None

    def _context(self, tenant_id: str) -> Any:
        return self._store.internal_context(self._cfg["session_purpose"], principal=_COMPONENT, tenant_id=tenant_id)

    @staticmethod
    def _entry_id(tenant_id: str, forecast_id: str) -> str:
        return f"prdfc-{digest([tenant_id, forecast_id])[:48]}"

    def save(self, record: Mapping[str, Any]) -> None:
        tenant = identifier(record["tenant_id"], "tenant_id")
        forecast_id = identifier(record["forecast_id"], "forecast_id")
        snapshot = deepcopy(dict(record))
        if self._store is not None:
            entry_id, tags, ttl = self._entry_id(tenant, forecast_id), [self._cfg["session_tag"]], self._cfg["ttl_seconds"]
            try:
                if not self._store.update(entry_id, snapshot, self._context(tenant), tags=tags, ttl_seconds=ttl, sensitivity=1.0):
                    self._store.add(snapshot, tags=tags, sensitivity=1.0, ttl_seconds=ttl, purpose=self._cfg["session_purpose"],
                                    owner=self._cfg["owner"], classification=self._cfg["classification"], source=_COMPONENT,
                                    entry_id=entry_id, tenant_id=tenant)
            except Exception as exc:
                raise PredictionPersistenceError("The forecast record could not be persisted", cause=exc) from exc
        with self._lock:
            self._index[(tenant, forecast_id)] = snapshot
            self._index.move_to_end((tenant, forecast_id))
            while len(self._index) > self._capacity:
                self._index.popitem(last=False)

    def load(self, tenant_id: str, forecast_id: str) -> dict[str, Any]:
        """The record of this tenant's forecast; another tenant's id is indistinguishable from an unknown one."""
        key = (identifier(tenant_id, "tenant_id"), identifier(forecast_id, "forecast_id"))
        with self._lock:
            record = self._index.get(key)
        if record is None and self._store is not None:
            try:
                entry = self._store.get(self._entry_id(*key), self._context(key[0]))
            except Exception as exc:
                raise PredictionPersistenceError("The forecast record could not be read", cause=exc) from exc
            data = entry.get("data") if isinstance(entry, Mapping) else None
            if isinstance(data, Mapping) and (data.get("tenant_id"), data.get("forecast_id")) == key:
                record = dict(data)
        if record is None:
            raise ForecastNotFoundError("Unknown forecast", context={"forecast_id": key[1][:40]})
        return deepcopy(record)

    def delete(self, tenant_id: str, forecast_id: str) -> None:
        self.load(tenant_id, forecast_id)  # ownership check
        key = (tenant_id, forecast_id)
        if self._store is not None:
            try:
                self._store.delete(self._entry_id(*key), self._context(tenant_id), reason="prediction_delete_requested")
            except Exception as exc:
                raise PredictionPersistenceError("The forecast record could not be deleted", cause=exc) from exc
        with self._lock:
            self._index.pop(key, None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._index)


__all__ = ["PredictionMemory"]

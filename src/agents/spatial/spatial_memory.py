"""Subsystem-local spatial state, cache, bounded history, and artifacts.

SpatialMemory is intentionally internal infrastructure. The future SpatialAgent
need not know it exists; subsystem services obtain the shared default instance
when one is not explicitly injected.
"""
from __future__ import annotations

__version__ = "2.3.0"

from collections import OrderedDict, deque
from copy import deepcopy
from threading import RLock
from time import monotonic
from typing import Any, Mapping

from .utils.config_loader import get_config_section, load_global_config
from .utils.spatial_errors import SpatialValidationError
from .utils.spatial_helpers import *
from .spatial_types import SpatialEntity, SpatialRelationship
from logs.logger import PrettyPrinter, configure_logging, get_logger  # pyright: ignore[reportMissingImports]

logger = get_logger("Spatial Memory")
printer = PrettyPrinter()


class SpatialMemory:
    def __init__(self) -> None:
        self.config = load_global_config()
        self.memory_config = get_config_section("spatial_memory", config=self.config, default={})
        self.max_history = max(1, int(self.memory_config.get("max_history", 1000)))
        self.max_query_cache = max(1, int(self.memory_config.get("max_query_cache", 256)))
        self.default_cache_ttl = max(0.0, float(self.memory_config.get("query_cache_ttl_seconds", 30.0)))

        self._lock = RLock()
        self._entities: dict[str, SpatialEntity] = {}
        self._relationships: dict[tuple[str, str, str], SpatialRelationship] = {}
        self._map_versions: dict[str, list[dict[str, Any]]] = {}
        self._transforms: dict[tuple[str, str], dict[str, Any]] = {}
        self._artifacts: dict[str, Any] = {}
        self._query_cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._history: deque[dict[str, Any]] = deque(maxlen=self.max_history)
        self._entity_revision = 0
        # Insertion rank per entity (the order ``list_entities`` yields) and a bounded log of which entity changed at which
        # revision, so an index can apply a delta instead of rebuilding. A log that no longer reaches back far enough
        # reports ``None`` and the caller rebuilds.
        self.max_change_log = max(1, int(self.memory_config.get("max_change_log", 8192)))
        self._order: dict[str, int] = {}
        self._next_order = 0
        self._change_log: deque[tuple[int, str]] = deque(maxlen=self.max_change_log)
        logger.info("Spatial Memory successfully initialized")

    @property
    def entity_revision(self) -> int:
        with self._lock:
            return self._entity_revision

    def upsert_entity(self, entity: SpatialEntity) -> SpatialEntity:
        if not isinstance(entity, SpatialEntity):
            raise SpatialValidationError("entity must be a SpatialEntity")
        with self._lock:
            if entity.entity_id not in self._entities:
                self._order[entity.entity_id] = self._next_order
                self._next_order += 1
            self._entities[entity.entity_id] = entity
            self._entity_revision += 1
            self._change_log.append((self._entity_revision, entity.entity_id))
            self._invalidate_query_cache_locked()
            self._record_locked("entity_upsert", {"entity_id": entity.entity_id, "revision": entity.revision})
            return entity

    def get_entity(self, entity_id: str) -> SpatialEntity | None:
        key = validate_identifier(entity_id, name="entity_id")
        with self._lock:
            return self._entities.get(key)

    def require_entity(self, entity_id: str) -> SpatialEntity:
        entity = self.get_entity(entity_id)
        if entity is None:
            raise SpatialValidationError("unknown spatial entity", context={"entity_id": entity_id})
        return entity

    def resolve_reference(self, entity_id: str, *, revision: int | None = None,
                          frame_id: str | None = None) -> dict[str, Any]:
        """Resolve a stable entity reference with optional revision/frame guards.

        A stale reference is never silently rebound to current geometry.
        """
        key = validate_identifier(entity_id, name="entity_id")
        if revision is not None and (isinstance(revision, bool) or not isinstance(revision, int) or revision < 0):
            raise SpatialValidationError("revision must be a non-negative integer")
        if frame_id is not None:
            validate_identifier(frame_id, name="frame_id")
        with self._lock:
            entity = self._entities.get(key)
            if entity is None:
                return {"entity_id": key, "status": "missing", "expected_revision": revision}
            if revision is not None and entity.revision != revision:
                return {"entity_id": key, "status": "stale", "expected_revision": revision,
                        "current_revision": entity.revision}
            if frame_id is not None and entity.frame_id != frame_id:
                return {"entity_id": key, "status": "frame_mismatch", "expected_frame": frame_id,
                        "current_frame": entity.frame_id, "current_revision": entity.revision}
            return {"entity_id": key, "status": "resolved", "revision": entity.revision,
                    "frame_id": entity.frame_id, "entity": entity.to_dict()}

    def remove_entity(self, entity_id: str) -> SpatialEntity | None:
        key = validate_identifier(entity_id, name="entity_id")
        with self._lock:
            entity = self._entities.pop(key, None)
            if entity is not None:
                self._entity_revision += 1
                self._order.pop(key, None)
                self._change_log.append((self._entity_revision, key))
                self._relationships = {
                    relation_key: relation
                    for relation_key, relation in self._relationships.items()
                    if relation.subject_id != key and relation.object_id != key
                }
                self._invalidate_query_cache_locked()
                self._record_locked("entity_remove", {"entity_id": key})
            return entity

    def entity_changes_since(self, revision: int) -> tuple[int, dict[str, tuple[SpatialEntity | None, int | None]]] | None:
        """Return ``(current_revision, {entity_id: (entity or None, insertion_rank or None)})`` for every entity upserted or
        removed after ``revision``, read atomically. ``None`` means the log no longer covers that revision (or it is not a
        revision of this memory), so the caller must read everything with ``list_entities``."""
        with self._lock:
            current = self._entity_revision
            if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0 or revision > current:
                return None
            if revision == current:
                return current, {}
            if not self._change_log or self._change_log[0][0] > revision + 1:
                return None
            ids = {entity_id for logged, entity_id in self._change_log if logged > revision}
            return current, {entity_id: (self._entities.get(entity_id), self._order.get(entity_id)) for entity_id in ids}

    def snapshot_entities(self, *, frame_id: str | None = None) -> tuple[int, tuple[tuple[SpatialEntity, int], ...]]:
        """Atomically return ``(revision, ((entity, insertion_rank), ...))`` in ``list_entities`` order."""
        with self._lock:
            items = tuple(
                (entity, self._order[entity_id])
                for entity_id, entity in self._entities.items()
                if frame_id is None or entity.frame_id == frame_id
            )
            return self._entity_revision, items

    def list_entities(self, *, frame_id: str | None = None) -> tuple[SpatialEntity, ...]:
        with self._lock:
            values = self._entities.values()
            if frame_id is not None:
                values = (entity for entity in values if entity.frame_id == frame_id)
            return tuple(values)

    def record_relationship(self, relationship: SpatialRelationship) -> SpatialRelationship:
        if not isinstance(relationship, SpatialRelationship):
            raise SpatialValidationError("relationship must be a SpatialRelationship")
        key = (relationship.subject_id, relationship.object_id, relationship.relation.value)
        with self._lock:
            self._relationships[key] = relationship
            self._record_locked("relationship", relationship.to_dict())
            return relationship

    def relationships_for(self, entity_id: str) -> tuple[SpatialRelationship, ...]:
        key = validate_identifier(entity_id, name="entity_id")
        with self._lock:
            return tuple(
                relation
                for relation in self._relationships.values()
                if relation.subject_id == key or relation.object_id == key
            )

    def record_map_version(self, map_id: str, descriptor: Mapping[str, Any]) -> int:
        key = validate_identifier(map_id, name="map_id")
        with self._lock:
            versions = self._map_versions.setdefault(key, [])
            payload = {"version": len(versions) + 1, "timestamp": utc_now_iso(), **to_json_safe(dict(descriptor))}
            versions.append(payload)
            self._record_locked("map_version", {"map_id": key, "version": payload["version"]})
            return int(payload["version"])

    def map_versions(self, map_id: str) -> tuple[dict[str, Any], ...]:
        key = validate_identifier(map_id, name="map_id")
        with self._lock:
            return tuple(deepcopy(self._map_versions.get(key, [])))

    def store_transform(self, source_frame: str, target_frame: str, transform: Any) -> None:
        source = validate_identifier(source_frame, name="source_frame")
        target = validate_identifier(target_frame, name="target_frame")
        with self._lock:
            self._transforms[(source, target)] = {
                "timestamp": utc_now_iso(),
                "value": transform,
            }
            self._record_locked("transform", {"source_frame": source, "target_frame": target})

    def get_transform(self, source_frame: str, target_frame: str) -> Any | None:
        with self._lock:
            payload = self._transforms.get((source_frame, target_frame))
            return None if payload is None else payload["value"]

    def store_artifact(self, artifact_id: str, artifact: Any) -> None:
        key = validate_identifier(artifact_id, name="artifact_id")
        with self._lock:
            self._artifacts[key] = artifact
            self._record_locked("artifact", {"artifact_id": key, "type": type(artifact).__name__})

    def get_artifact(self, artifact_id: str) -> Any | None:
        with self._lock:
            return self._artifacts.get(validate_identifier(artifact_id, name="artifact_id"))

    def cache_query(self, key: str, value: Any, *, ttl_seconds: float | None = None) -> None:
        cache_key = validate_identifier(key, name="cache_key")
        ttl = self.default_cache_ttl if ttl_seconds is None else max(0.0, float(ttl_seconds))
        expires_at = float("inf") if ttl == 0.0 else monotonic() + ttl
        with self._lock:
            self._query_cache.pop(cache_key, None)
            self._query_cache[cache_key] = (expires_at, value)
            while len(self._query_cache) > self.max_query_cache:
                self._query_cache.popitem(last=False)

    def get_cached_query(self, key: str) -> Any | None:
        cache_key = validate_identifier(key, name="cache_key")
        with self._lock:
            item = self._query_cache.get(cache_key)
            if item is None:
                return None
            expires_at, value = item
            if monotonic() > expires_at:
                self._query_cache.pop(cache_key, None)
                return None
            self._query_cache.move_to_end(cache_key)
            return value

    def clear_query_cache(self) -> None:
        with self._lock:
            self._invalidate_query_cache_locked()

    def recent_history(self, limit: int = 50) -> tuple[dict[str, Any], ...]:
        if limit < 1:
            raise SpatialValidationError("history limit must be >= 1")
        with self._lock:
            return tuple(deepcopy(list(self._history)[-limit:]))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entities": len(self._entities),
                "entity_revision": self._entity_revision,
                "relationships": len(self._relationships),
                "maps": len(self._map_versions),
                "transforms": len(self._transforms),
                "artifacts": len(self._artifacts),
                "cached_queries": len(self._query_cache),
                "history": len(self._history),
            }

    def export_state(self) -> dict[str, Any]:
        """Return checkpoint-compatible JSON-safe subsystem state."""
        with self._lock:
            return {
                "schema": "slai.spatial-memory.state.v1",
                "entity_revision": self._entity_revision,
                "entities": [entity.to_dict() for entity in self._entities.values()],
                "relationships": [relationship.to_dict() for relationship in self._relationships.values()],
                "map_versions": to_json_safe(self._map_versions),
                "transforms": [
                    {
                        "source_frame": source,
                        "target_frame": target,
                        "timestamp": payload["timestamp"],
                        "value": to_json_safe(payload["value"]),
                    }
                    for (source, target), payload in self._transforms.items()
                ],
                "history": to_json_safe(list(self._history)),
            }

    def _record_locked(self, event: str, payload: Mapping[str, Any]) -> None:
        self._history.append({"timestamp": utc_now_iso(), "event": event, "payload": to_json_safe(payload)})

    def _invalidate_query_cache_locked(self) -> None:
        self._query_cache.clear()


_DEFAULT_MEMORY: SpatialMemory | None = None
_DEFAULT_MEMORY_LOCK = RLock()


def get_default_spatial_memory() -> SpatialMemory:
    global _DEFAULT_MEMORY
    with _DEFAULT_MEMORY_LOCK:
        if _DEFAULT_MEMORY is None:
            _DEFAULT_MEMORY = SpatialMemory()
        return _DEFAULT_MEMORY


def reset_default_spatial_memory() -> SpatialMemory:
    """Replace the process-local subsystem memory; intended for tests/lifecycle reset."""
    global _DEFAULT_MEMORY
    with _DEFAULT_MEMORY_LOCK:
        _DEFAULT_MEMORY = SpatialMemory()
        return _DEFAULT_MEMORY


__all__ = ["SpatialMemory", "get_default_spatial_memory", "reset_default_spatial_memory"]


if __name__ == "__main__":
    configure_logging()
    memory = SpatialMemory()
    printer.status("TEST", f"stats={memory.stats()}", "info")

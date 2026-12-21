"""Memory-backed spatial acceleration structures.

The primary point index is an exact balanced k-d tree (Bentley, 1975). Bounds
queries use vectorized AABB broad-phase arrays. The authoritative entity state
remains in SpatialMemory, so independent SpatialIndex views stay coherent and
rebuild lazily only when the entity revision changes.
"""
from __future__ import annotations

__version__ = "2.3.0"

import numpy as np # type: ignore

from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Any

from .utils.config_loader import get_config_section, load_global_config
from .utils.spatial_errors import SpatialGeometryError, SpatialIndexError
from .utils.spatial_helpers import finite_vector, validate_non_negative
from .world.geometry import AABB, geometry_bounds
from .spatial_memory import SpatialMemory, get_default_spatial_memory
from .spatial_types import SpatialBounds, SpatialEntity
from logs.logger import PrettyPrinter, configure_logging, get_logger  # pyright: ignore[reportMissingImports]

logger = get_logger("Spatial Index")
printer = PrettyPrinter()


@dataclass(slots=True)
class _KDNode:
    """An interior node holds one point; a leaf (``bucket`` set) holds up to ``leaf_size`` points scanned together."""

    point_index: int
    axis: int
    left: "_KDNode | None" = None
    right: "_KDNode | None" = None
    bucket: "np.ndarray | None" = None


class KDTree:
    """Exact immutable k-d tree over a numeric point matrix.

    Small subtrees are kept as buckets and scanned with one vectorised distance computation, which removes most nodes (and the
    Python recursion that built them). Query results are unchanged: ordered by ``(distance, input position)``.
    """

    DEFAULT_LEAF_SIZE = 32

    def __init__(self, points: Any, ids: tuple[str, ...] | list[str], *, leaf_size: int | None = None) -> None:
        self.leaf_size = max(1, int(self.DEFAULT_LEAF_SIZE if leaf_size is None else leaf_size))
        array = np.asarray(points, dtype=float)
        if array.ndim != 2:
            raise SpatialIndexError("KDTree points must have shape (N, D)")
        if array.shape[0] != len(ids):
            raise SpatialIndexError("KDTree ids must align with points")
        if array.size and not np.all(np.isfinite(array)):
            raise SpatialIndexError("KDTree points must be finite")
        self.points = array.copy()
        self.ids = tuple(ids)
        self.dimension = int(array.shape[1]) if array.ndim == 2 and array.shape[0] else (int(array.shape[1]) if array.ndim == 2 else 0)
        indices = np.arange(len(self.points), dtype=int)
        self.root = self._build(indices, depth=0) if len(indices) else None

    def _build(self, indices: np.ndarray, depth: int) -> _KDNode | None:
        if len(indices) == 0:
            return None
        if len(indices) <= self.leaf_size:
            return _KDNode(point_index=-1, axis=-1, bucket=np.sort(indices))
        axis = depth % self.points.shape[1]
        middle = len(indices) // 2
        # Selecting the median is enough (everything left of it is <= and everything right is >=, which is all the queries
        # rely on); a full sort at every level was the dominant cost of a rebuild.
        ordered = indices[np.argpartition(self.points[indices, axis], middle)]
        return _KDNode(
            point_index=int(ordered[middle]),
            axis=axis,
            left=self._build(ordered[:middle], depth + 1),
            right=self._build(ordered[middle + 1 :], depth + 1),
        )

    def nearest(self, point: Any, *, k: int = 1) -> tuple[tuple[str, float], ...]:
        return tuple((entity_id, float(np.sqrt(squared))) for entity_id, squared in self.nearest_squared(point, k=k))

    def nearest_squared(self, point: Any, *, k: int = 1) -> tuple[tuple[str, float], ...]:
        """Like :meth:`nearest` but with squared distances (exact tie handling for callers that merge result sets)."""
        if k < 1:
            raise SpatialIndexError("k must be >= 1")
        if self.root is None:
            return ()
        query = finite_vector(point, name="point", dimension=self.points.shape[1])
        heap: list[tuple[float, int]] = []  # (-squared_distance, -index)

        def offer(squared: float, index: int) -> None:
            item = (-squared, -index)
            if len(heap) < k:
                heappush(heap, item)
            elif item > heap[0]:
                heappop(heap)
                heappush(heap, item)

        def visit(node: _KDNode | None) -> None:
            if node is None:
                return
            if node.bucket is not None:
                deltas = self.points[node.bucket] - query
                for squared, index in zip(np.einsum("ij,ij->i", deltas, deltas).tolist(), node.bucket.tolist()):
                    offer(squared, index)
                return
            delta_vector = self.points[node.point_index] - query
            offer(float(delta_vector @ delta_vector), node.point_index)

            axis_delta = float(query[node.axis] - self.points[node.point_index, node.axis])
            near = node.left if axis_delta < 0.0 else node.right
            far = node.right if axis_delta < 0.0 else node.left
            visit(near)
            worst_squared = float("inf") if len(heap) < k else -heap[0][0]
            if axis_delta * axis_delta <= worst_squared:
                visit(far)

        visit(self.root)
        ordered = sorted(((-distance_sq, -index) for distance_sq, index in heap), key=lambda item: (item[0], item[1]))
        return tuple((self.ids[index], distance_sq) for distance_sq, index in ordered)

    def within_radius(self, point: Any, radius: float) -> tuple[tuple[str, float], ...]:
        return tuple((entity_id, float(np.sqrt(squared))) for entity_id, squared in self.within_radius_squared(point, radius))

    def within_radius_squared(self, point: Any, radius: float) -> tuple[tuple[str, float], ...]:
        if self.root is None:
            return ()
        query = finite_vector(point, name="point", dimension=self.points.shape[1])
        r = validate_non_negative(radius, name="radius")
        r2 = r * r
        matches: list[tuple[float, int]] = []

        def visit(node: _KDNode | None) -> None:
            if node is None:
                return
            if node.bucket is not None:
                deltas = self.points[node.bucket] - query
                squared_all = np.einsum("ij,ij->i", deltas, deltas)
                keep = squared_all <= r2
                matches.extend(zip(squared_all[keep].tolist(), node.bucket[keep].tolist()))
                return
            delta = self.points[node.point_index] - query
            squared = float(delta @ delta)
            if squared <= r2:
                matches.append((squared, node.point_index))
            axis_delta = float(query[node.axis] - self.points[node.point_index, node.axis])
            if axis_delta <= 0.0:
                visit(node.left)
                if axis_delta * axis_delta <= r2:
                    visit(node.right)
            else:
                visit(node.right)
                if axis_delta * axis_delta <= r2:
                    visit(node.left)

        visit(self.root)
        matches.sort(key=lambda item: (item[0], item[1]))
        return tuple((self.ids[index], squared) for squared, index in matches)


class SpatialIndex:
    """Point and bounds index over a :class:`SpatialMemory`.

    A full build is a balanced k-d tree plus AABB arrays. When only a few entities changed since the last build, the index
    keeps that base and layers the changes on top (superseded base rows are masked, new and moved entities live in a small
    brute-forced delta); it rebuilds once the layer outgrows ``compaction_fraction`` of the base. Query results are the same
    as a full rebuild's, including tie order (insertion rank in the memory).
    """

    def __init__(self, memory: SpatialMemory | None = None) -> None:
        self.config = load_global_config()
        self.index_config = get_config_section("spatial_index", config=self.config, default={})
        self.memory = memory or get_default_spatial_memory()
        self.incremental = bool(self.index_config.get("incremental", True))
        self.incremental_min_entities = max(1, int(self.index_config.get("incremental_min_entities", 64)))
        self.compaction_floor = max(1, int(self.index_config.get("compaction_floor", 32)))
        fraction = float(self.index_config.get("compaction_fraction", 0.1))
        if not 0.0 < fraction <= 1.0:
            raise SpatialIndexError("spatial_index.compaction_fraction must be in (0, 1]", context={"value": fraction})
        self.compaction_fraction = fraction
        self.full_rebuilds = 0
        self.incremental_updates = 0
        self._dimension: int | None = None
        self._reset_state(-1, None)
        logger.info("Spatial index successfully initialized")

    def _reset_state(self, revision: int, frame_id: str | None) -> None:
        dimension = self._dimension or 3
        self._revision = revision
        self._active_frame = frame_id
        self._tree = KDTree(np.empty((0, dimension)), ())
        self._bounds_ids: tuple[str, ...] = ()
        self._bounds_min = np.empty((0, dimension), dtype=float)
        self._bounds_max = np.empty((0, dimension), dtype=float)
        self._rank: dict[str, int] = {}
        self._base_ids: frozenset[str] = frozenset()
        self._base_bounded: frozenset[str] = frozenset()
        self._dead_points: set[str] = set()
        self._dead_bounds: set[str] = set()
        self._delta: dict[str, tuple[np.ndarray, AABB | None]] = {}
        self._delta_arrays: tuple | None = None

    def insert(self, entity: SpatialEntity) -> SpatialEntity:
        return self.memory.upsert_entity(entity)

    upsert = insert

    def remove(self, entity_id: str) -> SpatialEntity | None:
        return self.memory.remove_entity(entity_id)

    def get(self, entity_id: str) -> SpatialEntity | None:
        return self.memory.get_entity(entity_id)

    def k_nearest(self, point: Any, k: int, *, frame_id: str | None = None) -> tuple[tuple[SpatialEntity, float], ...]:
        return self.nearest(point, k=k, frame_id=frame_id)

    # ------------------------------------------------------------------ maintenance
    def _compaction_limit(self) -> int:
        return max(self.compaction_floor, int(self.compaction_fraction * len(self._tree.ids)))

    def _entity_box(self, entity: SpatialEntity, dimension: int) -> AABB | None:
        box: AABB | None = None
        if entity.bounds is not None:
            box = self._coerce_bounds(entity.bounds)
        elif entity.geometry is not None:
            try:
                box = geometry_bounds(entity.geometry)
            except SpatialGeometryError:
                box = None
        return box if box is not None and box.dimension == dimension else None

    def _ensure_rebuilt(self, *, frame_id: str | None = None) -> None:
        # Frame-filtered views are rebuilt on demand because the authoritative memory revision alone cannot identify which
        # frame changed.
        if self._revision == self.memory.entity_revision and frame_id == self._active_frame:
            return
        if self._try_incremental(frame_id):
            return
        self._full_rebuild(frame_id)

    def _try_incremental(self, frame_id: str | None) -> bool:
        if (not self.incremental or self._revision < 0 or frame_id != self._active_frame
                or len(self._tree.ids) < self.incremental_min_entities or self._dimension is None):
            return False
        change = self.memory.entity_changes_since(self._revision)
        if change is None:
            return False
        current, changed = change
        if len(changed) > self._compaction_limit():
            return False
        dimension = self._dimension
        try:
            for entity_id, (entity, rank) in changed.items():
                live = entity is not None and (frame_id is None or entity.frame_id == frame_id)
                if entity_id in self._base_ids:
                    self._dead_points.add(entity_id)
                if entity_id in self._base_bounded:
                    self._dead_bounds.add(entity_id)
                self._delta.pop(entity_id, None)
                self._rank.pop(entity_id, None)
                if not live:
                    continue
                if entity.dimension != dimension:
                    return False  # a full rebuild raises the proper mixed-dimension error
                position = np.asarray(entity.position, dtype=float)
                if position.shape != (dimension,) or not np.all(np.isfinite(position)):
                    return False
                self._delta[entity_id] = (position, self._entity_box(entity, dimension))
                self._rank[entity_id] = int(rank)
        except Exception:
            self._revision = -1  # state is half-applied; force a clean rebuild next time
            raise
        if len(self._delta) + len(self._dead_points) > self._compaction_limit():
            return False
        self._delta_arrays = None
        self._revision = current
        self.incremental_updates += 1
        return True

    def _full_rebuild(self, frame_id: str | None) -> None:
        revision, ranked = self.memory.snapshot_entities(frame_id=frame_id)
        entities = [entity for entity, _ in ranked]
        self.full_rebuilds += 1
        if not entities:
            self._reset_state(revision, frame_id)
            return
        dimensions = {entity.dimension for entity in entities}
        if len(dimensions) != 1:
            raise SpatialIndexError("all indexed entities in a view must share dimensionality", context={"dimensions": sorted(dimensions)})
        dimension = dimensions.pop()
        points = np.asarray([entity.position for entity in entities], dtype=float)
        ids = tuple(entity.entity_id for entity in entities)
        tree = KDTree(points, ids)
        self._dimension = dimension
        bounded: list[tuple[str, AABB]] = []
        for entity in entities:
            box = self._entity_box(entity, dimension)
            if box is not None:
                bounded.append((entity.entity_id, box))
        self._reset_state(revision, frame_id)
        self._tree = tree
        self._base_ids = frozenset(ids)
        self._rank = {entity.entity_id: int(rank) for entity, rank in ranked}
        self._bounds_ids = tuple(item[0] for item in bounded)
        self._base_bounded = frozenset(self._bounds_ids)
        self._bounds_min = np.asarray([item[1].minimum for item in bounded], dtype=float) if bounded else np.empty((0, dimension))
        self._bounds_max = np.asarray([item[1].maximum for item in bounded], dtype=float) if bounded else np.empty((0, dimension))

    def _delta_view(self) -> tuple:
        """Arrays over the delta layer: (ids, points, ranks, bounded ids, mins, maxs, bounded ranks)."""
        if self._delta_arrays is None:
            dimension = self._dimension or 3
            ids = tuple(self._delta)
            points = np.asarray([self._delta[i][0] for i in ids], dtype=float).reshape(len(ids), dimension)
            ranks = np.asarray([self._rank[i] for i in ids], dtype=np.int64)
            bounded = [(i, self._delta[i][1]) for i in ids if self._delta[i][1] is not None]
            bounded_ids = tuple(item[0] for item in bounded)
            mins = np.asarray([item[1].minimum for item in bounded], dtype=float).reshape(len(bounded), dimension)
            maxs = np.asarray([item[1].maximum for item in bounded], dtype=float).reshape(len(bounded), dimension)
            bounded_ranks = np.asarray([self._rank[i] for i in bounded_ids], dtype=np.int64)
            self._delta_arrays = (ids, points, ranks, bounded_ids, mins, maxs, bounded_ranks)
        return self._delta_arrays

    def _live_count(self) -> int:
        return len(self._rank)

    # ------------------------------------------------------------------ queries
    def _nearest_squared(self, point: Any, k: int) -> list[tuple[float, int, str]]:
        if k < 1:
            raise SpatialIndexError("k must be >= 1")
        candidates: list[tuple[float, int, str]] = []
        dead = self._dead_points
        take = min(len(self._tree.ids), k + len(dead))
        if take > 0:
            for entity_id, squared in self._tree.nearest_squared(point, k=take):
                if entity_id not in dead:
                    candidates.append((squared, self._rank[entity_id], entity_id))
        if self._delta:
            ids, points, ranks, *_ = self._delta_view()
            query = finite_vector(point, name="point", dimension=points.shape[1])
            deltas = points - query
            squared_all = np.einsum("ij,ij->i", deltas, deltas)
            candidates.extend(zip(squared_all.tolist(), ranks.tolist(), ids))
        candidates.sort()
        return candidates[:k]

    def nearest(self, point: Any, *, k: int = 1, frame_id: str | None = None, exclude_ids: set[str] | None = None) -> tuple[tuple[SpatialEntity, float], ...]:
        self._ensure_rebuilt(frame_id=frame_id)
        exclusions = exclude_ids or set()
        if not exclusions:
            raw = self._nearest_squared(point, k)
        else:
            if k < 1:
                raise SpatialIndexError("k must be >= 1")
            if self._live_count() == 0:
                return ()
            raw = self._nearest_squared(point, min(self._live_count(), k + len(exclusions)))
            raw = [item for item in raw if item[2] not in exclusions][:k]
        return tuple((self.memory.require_entity(entity_id), float(np.sqrt(squared))) for squared, _, entity_id in raw)

    def within_radius(self, point: Any, radius: float, *, frame_id: str | None = None) -> tuple[tuple[SpatialEntity, float], ...]:
        self._ensure_rebuilt(frame_id=frame_id)
        dead = self._dead_points
        matches = [(squared, self._rank[entity_id], entity_id)
                   for entity_id, squared in self._tree.within_radius_squared(point, radius) if entity_id not in dead]
        if self._delta:
            ids, points, ranks, *_ = self._delta_view()
            query = finite_vector(point, name="point", dimension=points.shape[1])
            r = validate_non_negative(radius, name="radius")
            deltas = points - query
            squared_all = np.einsum("ij,ij->i", deltas, deltas)
            keep = squared_all <= r * r
            matches.extend(zip(squared_all[keep].tolist(), ranks[keep].tolist(), (i for i, flag in zip(ids, keep) if flag)))
        matches.sort()
        return tuple((self.memory.require_entity(entity_id), float(np.sqrt(squared))) for squared, _, entity_id in matches)

    def within_bounds(self, bounds: AABB | SpatialBounds, *, frame_id: str | None = None) -> tuple[SpatialEntity, ...]:
        box = self._coerce_bounds(bounds)
        self._ensure_rebuilt(frame_id=frame_id)
        if self._live_count() == 0:
            return ()
        hits: list[tuple[int, str]] = []
        if self._tree.root is not None:
            points = self._tree.points
            mask = np.all(points >= box.minimum, axis=1) & np.all(points <= box.maximum, axis=1)
            dead = self._dead_points
            for index in np.flatnonzero(mask).tolist():
                entity_id = self._tree.ids[index]
                if entity_id not in dead:
                    hits.append((self._rank[entity_id], entity_id))
        if self._delta:
            ids, points, ranks, *_ = self._delta_view()
            mask = np.all(points >= box.minimum, axis=1) & np.all(points <= box.maximum, axis=1)
            hits.extend((int(ranks[i]), ids[i]) for i in np.flatnonzero(mask).tolist())
        hits.sort()
        return tuple(self.memory.require_entity(entity_id) for _, entity_id in hits)

    def intersecting_bounds(self, bounds: AABB | SpatialBounds, *, frame_id: str | None = None) -> tuple[SpatialEntity, ...]:
        box = self._coerce_bounds(bounds)
        self._ensure_rebuilt(frame_id=frame_id)
        if self._bounded_count() == 0:
            return ()
        if box.dimension != self._dimension:
            raise SpatialIndexError("query bounds dimension does not match index dimension")
        hits: list[tuple[int, str]] = []
        if len(self._bounds_ids):
            mask = np.all(self._bounds_max >= box.minimum, axis=1) & np.all(self._bounds_min <= box.maximum, axis=1)
            dead = self._dead_bounds
            for index in np.flatnonzero(mask).tolist():
                entity_id = self._bounds_ids[index]
                if entity_id not in dead:
                    hits.append((self._rank[entity_id], entity_id))
        if self._delta:
            _, _, _, bounded_ids, mins, maxs, bounded_ranks = self._delta_view()
            if bounded_ids:
                mask = np.all(maxs >= box.minimum, axis=1) & np.all(mins <= box.maximum, axis=1)
                hits.extend((int(bounded_ranks[i]), bounded_ids[i]) for i in np.flatnonzero(mask).tolist())
        hits.sort()
        return tuple(self.memory.require_entity(entity_id) for _, entity_id in hits)

    def _bounded_count(self) -> int:
        return len(self._bounds_ids) - len(self._dead_bounds) + sum(1 for _, box in self._delta.values() if box is not None)

    def snapshot(self) -> dict[str, Any]:
        self._ensure_rebuilt()
        return {
            "entity_revision": self._revision,
            "dimension": self._dimension,
            "point_entries": self._live_count(),
            "bounded_entries": self._bounded_count(),
            "delta_entries": len(self._delta),
            "stale_entries": len(self._dead_points),
            "full_rebuilds": self.full_rebuilds,
            "incremental_updates": self.incremental_updates,
        }

    @staticmethod
    def _coerce_bounds(bounds: AABB | SpatialBounds) -> AABB:
        if isinstance(bounds, AABB):
            return bounds
        if isinstance(bounds, SpatialBounds):
            return AABB(np.asarray(bounds.lower, dtype=float), np.asarray(bounds.upper, dtype=float))
        raise SpatialIndexError("bounds must be AABB or SpatialBounds")


__all__ = ["KDTree", "SpatialIndex"]


if __name__ == "__main__":
    configure_logging()
    memory = SpatialMemory()
    index = SpatialIndex(memory)
    index.insert(SpatialEntity("a", (0.0, 0.0, 0.0)))
    index.insert(SpatialEntity("b", (2.0, 0.0, 0.0)))
    printer.status("TEST", f"nearest={index.nearest((0.5, 0, 0))[0][0].entity_id}", "info")

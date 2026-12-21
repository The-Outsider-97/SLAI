"""Geometric collision/interference computation.

This module reports collision state and separation geometry only. It never
selects an avoidance manoeuvre or path. Broad-phase tests use bounding
volumes; exact narrow-phase support is provided for the primitive pairs where
the subsystem can guarantee correctness.
"""
from __future__ import annotations

__version__ = "2.4.0"

import numpy as np # type: ignore
import threading

from collections import OrderedDict
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Any, Iterable

from .geometry import (
    AABB,
    OBB,
    Mesh,
    Sphere,
    Triangle,
    aabb_from_points,
    aabb_intersects,
    closest_point_on_aabb,
    geometry_bounds,
    sphere_intersects,
)
from ..utils.spatial_errors import SpatialGeometryError
from ..utils.spatial_helpers import DEFAULT_ABS_TOL
from logs.logger import PrettyPrinter, configure_logging, get_logger  # pyright: ignore[reportMissingImports]

logger = get_logger("Collision")
printer = PrettyPrinter()


@dataclass(frozen=True, slots=True)
class CollisionResult:
    collides: bool
    distance: float
    broad_phase_only: bool = False
    details: dict[str, Any] | None = None


def aabb_separation(a: AABB, b: AABB) -> float:
    if a.dimension != b.dimension:
        raise SpatialGeometryError("AABB dimensions must match")
    gap = np.maximum(np.maximum(a.minimum - b.maximum, b.minimum - a.maximum), 0.0)
    return float(np.linalg.norm(gap))


def sphere_separation(a: Sphere, b: Sphere) -> float:
    return max(float(np.linalg.norm(a.center - b.center)) - a.radius - b.radius, 0.0)


def sphere_aabb_collision(sphere: Sphere, box: AABB, *, tolerance: float = DEFAULT_ABS_TOL) -> CollisionResult:
    closest = closest_point_on_aabb(sphere.center, box)
    center_distance = float(np.linalg.norm(sphere.center - closest))
    separation = max(center_distance - sphere.radius, 0.0)
    return CollisionResult(center_distance <= sphere.radius + tolerance, separation)


def obb_intersects(a: OBB, b: OBB, *, tolerance: float = DEFAULT_ABS_TOL) -> bool:
    """15-axis separating-axis test from Gottschalk/Ericson."""
    r = a.rotation.T @ b.rotation
    translation_world = b.center - a.center
    t = a.rotation.T @ translation_world
    abs_r = np.abs(r) + tolerance

    # A's local axes.
    for i in range(3):
        ra = a.half_extents[i]
        rb = float(b.half_extents @ abs_r[i, :])
        if abs(t[i]) > ra + rb:
            return False

    # B's local axes.
    for j in range(3):
        ra = float(a.half_extents @ abs_r[:, j])
        rb = b.half_extents[j]
        if abs(float(t @ r[:, j])) > ra + rb:
            return False

    # Cross products Ai x Bj.
    for i in range(3):
        for j in range(3):
            ra = a.half_extents[(i + 1) % 3] * abs_r[(i + 2) % 3, j] + a.half_extents[(i + 2) % 3] * abs_r[(i + 1) % 3, j]
            rb = b.half_extents[(j + 1) % 3] * abs_r[i, (j + 2) % 3] + b.half_extents[(j + 2) % 3] * abs_r[i, (j + 1) % 3]
            separation = abs(t[(i + 2) % 3] * r[(i + 1) % 3, j] - t[(i + 1) % 3] * r[(i + 2) % 3, j])
            if separation > ra + rb:
                return False
    return True


@dataclass(slots=True)
class BVHNode:
    bounds: AABB
    left: "BVHNode | None" = None
    right: "BVHNode | None" = None
    triangle_indices: tuple[int, ...] = ()

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


def _triangle_array(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """``(face_rows, triangles)``: the rows of the non-degenerate faces and their vertices, shape (n, 3, 3).

    A face is degenerate under the same rule ``Triangle`` applies (twice its area at most ``DEFAULT_ABS_TOL``); such a face
    has no surface to touch and is left out, exactly as ``Mesh.triangles`` leaves it out.
    """
    if len(mesh.faces) == 0:
        return np.empty(0, dtype=int), np.empty((0, 3, 3), dtype=float)
    triangles = mesh.vertices[mesh.faces]
    area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    rows = np.flatnonzero(area2 > DEFAULT_ABS_TOL)
    return rows, triangles[rows]


class MeshBVH:
    """Median-split BVH over triangle bounds. ``triangle_indices`` are rows of ``mesh.faces``.

    Built from precomputed per-triangle bound arrays (no per-node Python geometry objects), which is what makes building one
    for a mesh of a few thousand triangles take milliseconds.
    """

    def __init__(self, mesh: Mesh, *, leaf_size: int = 8) -> None:
        if leaf_size < 1:
            raise SpatialGeometryError("leaf_size must be >= 1")
        self.mesh = mesh
        self.leaf_size = int(leaf_size)
        self.face_rows, self.triangles = _triangle_array(mesh)
        self.tri_min = self.triangles.min(axis=1) if len(self.triangles) else np.empty((0, 3))
        self.tri_max = self.triangles.max(axis=1) if len(self.triangles) else np.empty((0, 3))
        self._centers = (self.tri_min + self.tri_max) * 0.5
        self.root = self._build(np.arange(len(self.triangles), dtype=int)) if len(self.triangles) else None

    @property
    def _bounds(self) -> list[AABB]:
        return [AABB(self.tri_min[i], self.tri_max[i]) for i in range(len(self.tri_min))]

    def _build(self, indices: np.ndarray) -> BVHNode:
        bounds = AABB(self.tri_min[indices].min(axis=0), self.tri_max[indices].max(axis=0))
        if len(indices) <= self.leaf_size:
            return BVHNode(bounds, triangle_indices=tuple(int(self.face_rows[i]) for i in indices))
        centers = self._centers[indices]
        axis = int(np.argmax(np.ptp(centers, axis=0)))
        ordered = indices[np.argsort(centers[:, axis], kind="stable")]
        middle = len(ordered) // 2
        return BVHNode(bounds, left=self._build(ordered[:middle]), right=self._build(ordered[middle:]))

    def position_of(self, face_row: int) -> int:
        """Index into ``triangles`` of a face row."""
        found = int(np.searchsorted(self.face_rows, face_row))
        if found >= len(self.face_rows) or self.face_rows[found] != face_row:
            raise SpatialGeometryError("face is degenerate or not part of this mesh", context={"face": int(face_row)})
        return found

    def query_bounds(self, bounds: AABB) -> tuple[int, ...]:
        if self.root is None:
            return ()
        result: list[int] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if not aabb_intersects(node.bounds, bounds):
                continue
            if node.is_leaf:
                result.extend(node.triangle_indices)
            else:
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)
        return tuple(result)


_BVH_CACHE: "OrderedDict[int, MeshBVH]" = OrderedDict()
_BVH_CACHE_LOCK = threading.Lock()
_BVH_CACHE_SIZE = 8


def bvh_for(mesh: Mesh) -> MeshBVH:
    """The BVH of ``mesh``, built once per mesh object (meshes are immutable).

    The cache is a small LRU that keeps its meshes alive (a ``Mesh`` cannot be weakly referenced), so at most
    ``_BVH_CACHE_SIZE`` meshes and their trees are retained; the identity check makes a reused ``id`` harmless.
    """
    key = id(mesh)
    with _BVH_CACHE_LOCK:
        entry = _BVH_CACHE.get(key)
        if entry is not None and entry.mesh is mesh:
            _BVH_CACHE.move_to_end(key)
            return entry
    bvh = MeshBVH(mesh)
    with _BVH_CACHE_LOCK:
        _BVH_CACHE[key] = bvh
        while len(_BVH_CACHE) > _BVH_CACHE_SIZE:
            _BVH_CACHE.popitem(last=False)
    return bvh


def _node_gap_squared(a: BVHNode, b: BVHNode) -> float:
    gap = np.maximum(np.maximum(a.bounds.minimum - b.bounds.maximum, b.bounds.minimum - a.bounds.maximum), 0.0)
    return float(gap @ gap)


def _leaf_positions(bvh: MeshBVH, node: BVHNode) -> np.ndarray:
    return np.searchsorted(bvh.face_rows, np.asarray(node.triangle_indices, dtype=int))


def bvh_overlapping_pairs(first: MeshBVH, second: MeshBVH, *, tolerance: float = DEFAULT_ABS_TOL) -> tuple[np.ndarray, np.ndarray]:
    """Positions (into each BVH's ``triangles``) of every triangle pair whose bounding boxes overlap, found by a dual traversal."""
    if first.root is None or second.root is None:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    stack = [(first.root, second.root)]
    while stack:
        a, b = stack.pop()
        if not aabb_intersects(a.bounds, b.bounds, tolerance=tolerance):
            continue
        if a.is_leaf and b.is_leaf:
            ia, ib = _leaf_positions(first, a), _leaf_positions(second, b)
            grid_a, grid_b = np.repeat(ia, len(ib)), np.tile(ib, len(ia))
            keep = (np.all(first.tri_max[grid_a] + tolerance >= second.tri_min[grid_b], axis=1)
                    & np.all(second.tri_max[grid_b] + tolerance >= first.tri_min[grid_a], axis=1))
            left_parts.append(grid_a[keep])
            right_parts.append(grid_b[keep])
        elif b.is_leaf or (not a.is_leaf and np.prod(a.bounds.size + 1e-300) >= np.prod(b.bounds.size + 1e-300)):
            stack.extend(((a.right, b), (a.left, b)))
        else:
            stack.extend(((a, b.right), (a, b.left)))
    if not left_parts:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    return np.concatenate(left_parts), np.concatenate(right_parts)


def triangle_pairs_intersect(a: np.ndarray, b: np.ndarray, *, tolerance: float = DEFAULT_ABS_TOL) -> np.ndarray:
    """Exact test for ``k`` pairs of triangles, shapes (k, 3, 3) each: ``True`` where the triangles touch or cross.

    Separating-axis test over the 17 directions that decide two triangles in 3D: both face normals, the nine edge-edge cross
    products and the six in-plane edge normals (the latter are what decide coplanar triangles, where the cross products of
    parallel edges vanish). Any direction on which the projections are further apart than ``tolerance`` proves the triangles
    disjoint, so a rounded direction can only fail to separate, never separate wrongly: touching and overlapping pairs are
    never reported as apart.
    """
    if len(a) == 0:
        return np.zeros(0, dtype=bool)
    edges_a = np.stack((a[:, 1] - a[:, 0], a[:, 2] - a[:, 1], a[:, 0] - a[:, 2]), axis=1)
    edges_b = np.stack((b[:, 1] - b[:, 0], b[:, 2] - b[:, 1], b[:, 0] - b[:, 2]), axis=1)
    normal_a = np.cross(edges_a[:, 0], edges_a[:, 1])
    normal_b = np.cross(edges_b[:, 0], edges_b[:, 1])
    crossed = np.cross(edges_a[:, :, None, :], edges_b[:, None, :, :]).reshape(len(a), 9, 3)
    in_plane_a = np.cross(normal_a[:, None, :], edges_a)
    in_plane_b = np.cross(normal_b[:, None, :], edges_b)
    axes = np.concatenate((normal_a[:, None], normal_b[:, None], crossed, in_plane_a, in_plane_b), axis=1)
    lengths = np.linalg.norm(axes, axis=2)
    usable = lengths > 0.0
    axes = axes / np.where(usable, lengths, 1.0)[:, :, None]
    projected_a = np.einsum("kat,kvt->kav", axes, a)
    projected_b = np.einsum("kat,kvt->kav", axes, b)
    gap = np.maximum(projected_a.min(axis=2) - projected_b.max(axis=2), projected_b.min(axis=2) - projected_a.max(axis=2))
    return ~np.any(usable & (gap > tolerance), axis=1)


def _closest_point_on_triangle(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Closest point on each triangle (k, 3, 3) to each point (k, 3) (Ericson, Real-Time Collision Detection, 5.1.5)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ki,ki->k", ab, ap), np.einsum("ki,ki->k", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ki,ki->k", ab, bp), np.einsum("ki,ki->k", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ki,ki->k", ab, cp), np.einsum("ki,ki->k", ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = va + vb + vc
        v_face, w_face = vb / denominator, vc / denominator
        t_ab = d1 / (d1 - d3)
        t_ac = d2 / (d2 - d6)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    face = a + ab * v_face[:, None] + ac * w_face[:, None]
    edge_ab = a + ab * t_ab[:, None]
    edge_ac = a + ac * t_ac[:, None]
    edge_bc = b + (c - b) * t_bc[:, None]
    result = face
    result = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None], edge_ab, result)
    result = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None], edge_ac, result)
    result = np.where(((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0))[:, None], edge_bc, result)
    result = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, result)
    result = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, result)
    result = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, result)
    return result


def _segment_segment_distance_squared(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Squared distance between segments p1q1 and p2q2, per row (Ericson 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = np.einsum("ki,ki->k", d1, d1), np.einsum("ki,ki->k", d2, d2), np.einsum("ki,ki->k", d2, r)
    c, b = np.einsum("ki,ki->k", d1, r), np.einsum("ki,ki->k", d1, d2)
    denominator = a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(denominator > 0, np.clip((b * f - c * e) / denominator, 0.0, 1.0), 0.0)
        t = (b * s + f) / e
        s = np.where(t < 0, np.clip(-c / a, 0.0, 1.0), np.where(t > 1, np.clip((b - c) / a, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    s = np.where(a <= 0, 0.0, s)           # a degenerate segment is a point
    t = np.where(e <= 0, 0.0, t)
    s = np.where((e <= 0) & (a > 0), np.clip(-c / np.where(a > 0, a, 1.0), 0.0, 1.0), s)
    closest1, closest2 = p1 + d1 * s[:, None], p2 + d2 * t[:, None]
    return np.einsum("ki,ki->k", closest1 - closest2, closest1 - closest2)


def triangle_pairs_distance(a: np.ndarray, b: np.ndarray, *, tolerance: float = DEFAULT_ABS_TOL) -> np.ndarray:
    """Exact distance between ``k`` pairs of triangles (k, 3, 3); zero where they touch or cross.

    For triangles that do not meet, the nearest points lie on a vertex of one and the face of the other, or on an edge of each:
    the six vertex-face and nine edge-edge distances are computed and the smallest is taken.
    """
    if len(a) == 0:
        return np.zeros(0, dtype=float)
    best = np.full(len(a), np.inf)
    for source, target in ((a, b), (b, a)):
        for vertex in range(3):
            point = source[:, vertex]
            nearest = _closest_point_on_triangle(point, target)
            best = np.minimum(best, np.einsum("ki,ki->k", point - nearest, point - nearest))
    for i in range(3):
        for j in range(3):
            best = np.minimum(best, _segment_segment_distance_squared(a[:, i], a[:, (i + 1) % 3], b[:, j], b[:, (j + 1) % 3]))
    distance = np.sqrt(np.maximum(best, 0.0))
    return np.where(triangle_pairs_intersect(a, b, tolerance=tolerance), 0.0, distance)


def mesh_distance(first: MeshBVH, second: MeshBVH) -> float:
    """Exact minimum distance between two meshes' surfaces (0 when they touch), by best-first dual traversal of the two BVHs."""
    if first.root is None or second.root is None:
        return float("inf")
    best = float("inf")
    counter = 0
    heap: list[tuple[float, int, BVHNode, BVHNode]] = [(_node_gap_squared(first.root, second.root), 0, first.root, second.root)]
    while heap:
        gap2, _, a, b = heappop(heap)
        if gap2 >= best:
            break
        if a.is_leaf and b.is_leaf:
            ia, ib = _leaf_positions(first, a), _leaf_positions(second, b)
            grid_a, grid_b = np.repeat(ia, len(ib)), np.tile(ib, len(ia))
            distances = triangle_pairs_distance(first.triangles[grid_a], second.triangles[grid_b])
            best = min(best, float(distances.min()) ** 2)
            if best == 0.0:
                break
            continue
        if b.is_leaf or (not a.is_leaf and np.prod(a.bounds.size + 1e-300) >= np.prod(b.bounds.size + 1e-300)):
            children = ((a.left, b), (a.right, b))
        else:
            children = ((a, b.left), (a, b.right))
        for child_a, child_b in children:
            gap = _node_gap_squared(child_a, child_b)
            if gap < best:
                counter += 1
                heappush(heap, (gap, counter, child_a, child_b))
    return float(np.sqrt(best))


def mesh_broad_phase_pairs(a: Mesh, b: Mesh) -> tuple[tuple[int, int], ...]:
    """Pairs of face rows ``(row in a, row in b)`` whose triangle bounding boxes overlap; conservative, not a contact test."""
    first, second = bvh_for(a), bvh_for(b)
    left, right = bvh_overlapping_pairs(first, second)
    return tuple((int(first.face_rows[i]), int(second.face_rows[j])) for i, j in zip(left, right))


def mesh_intersecting_pairs(a: Mesh, b: Mesh, *, tolerance: float = DEFAULT_ABS_TOL, chunk: int = 50_000) -> tuple[tuple[int, int], ...]:
    """Pairs of face rows ``(row in a, row in b)`` whose triangles touch or cross (exact narrow phase)."""
    first, second = bvh_for(a), bvh_for(b)
    left, right = bvh_overlapping_pairs(first, second, tolerance=tolerance)
    found: list[tuple[int, int]] = []
    for start in range(0, len(left), chunk):
        li, ri = left[start:start + chunk], right[start:start + chunk]
        hit = triangle_pairs_intersect(first.triangles[li], second.triangles[ri], tolerance=tolerance)
        found.extend((int(first.face_rows[i]), int(second.face_rows[j])) for i, j in zip(li[hit], ri[hit]))
    return tuple(found)


def box_mesh(center: Any, half_extents: Any, rotation: Any = None) -> Mesh:
    """The twelve-triangle surface of a box, for the exact mesh contact and distance queries."""
    signs = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
    local = signs * np.asarray(half_extents, dtype=float)
    rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    vertices = local @ rotation.T + np.asarray(center, dtype=float)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return Mesh(vertices, np.asarray(faces, dtype=int))


def aabb_overlap_pairs(minimums: np.ndarray, maximums: np.ndarray, *, tolerance: float = DEFAULT_ABS_TOL,
                       chunk_pairs: int = 2_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs ``(i, j)``, ``i < j``, of the boxes ``[minimums[k], maximums[k]]`` that overlap (sweep and prune).

    Boxes are sorted along the axis of greatest centre spread; for each box only the boxes that start before it ends are
    examined, and the remaining axes are filtered with array comparisons. The candidate pairs are produced in chunks of at
    most ``chunk_pairs`` so memory stays bounded when many boxes overlap.
    """
    count = len(minimums)
    if count < 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    axis = int(np.argmax(np.ptp((minimums + maximums) * 0.5, axis=0)))
    order = np.argsort(minimums[:, axis], kind="stable")
    low, high = minimums[order], maximums[order]
    ends = np.searchsorted(low[:, axis], high[:, axis] + tolerance, side="right")
    spans = np.maximum(ends - np.arange(1, count + 1), 0)
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    start = 0
    while start < count:
        stop, total = start, 0
        while stop < count and (total + spans[stop] <= chunk_pairs or stop == start):
            total += int(spans[stop])
            stop += 1
        if total:
            first = np.repeat(np.arange(start, stop), spans[start:stop])
            within = np.arange(total) - np.repeat(np.cumsum(spans[start:stop]) - spans[start:stop], spans[start:stop])
            second = first + 1 + within
            keep = np.all((low[first] <= high[second] + tolerance) & (low[second] <= high[first] + tolerance), axis=1)
            left_parts.append(order[first[keep]])
            right_parts.append(order[second[keep]])
        start = stop
    if not left_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    left, right = np.concatenate(left_parts), np.concatenate(right_parts)
    return np.minimum(left, right), np.maximum(left, right)


class CollisionEngine:
    MAX_REPORTED_PAIRS = 10_000

    def pairs(self, geometries: Any, *, tolerance: float = DEFAULT_ABS_TOL, exact: bool = True,
              max_pairs: int = 100_000) -> dict[str, Any]:
        """All touching pairs among ``geometries`` (a mapping id -> shape), by sweep-and-prune then the pairwise narrow phase.

        The report separates what was decided from what was not: ``colliding`` pairs passed the narrow phase;
        ``undetermined`` pairs have overlapping bounding boxes but no narrow phase exists for that pair of shape types (their
        bounds overlap, nothing more is claimed). Pairs whose bounds overlap but whose shapes do not touch appear in neither.
        Counts are always complete; the pair lists stop at ``max_pairs`` and say so.
        """
        names = sorted(geometries)
        boxes = [geometry_bounds(geometries[name]) for name in names]
        if boxes and len({box.dimension for box in boxes}) != 1:
            raise SpatialGeometryError("all geometries must have the same dimension")
        if len(names) < 2:
            candidates = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        else:
            candidates = aabb_overlap_pairs(np.stack([box.minimum for box in boxes]), np.stack([box.maximum for box in boxes]), tolerance=tolerance)
        colliding: list[dict[str, Any]] = []
        undetermined: list[dict[str, Any]] = []
        counts = {"colliding": 0, "undetermined": 0}
        for i, j in zip(candidates[0].tolist(), candidates[1].tolist()):
            try:
                result = self.test(geometries[names[i]], geometries[names[j]], tolerance=tolerance, exact=exact)
            except SpatialGeometryError:
                counts["undetermined"] += 1
                if len(undetermined) < max_pairs:
                    undetermined.append({"a": names[i], "b": names[j], "reason": "no narrow phase for this pair of shape types"})
                continue
            if result.collides:
                counts["colliding"] += 1
                if len(colliding) < max_pairs:
                    colliding.append({"a": names[i], "b": names[j], "broad_phase_only": result.broad_phase_only})
        return {
            "objects": len(names), "candidate_pairs": int(len(candidates[0])),
            "colliding_count": counts["colliding"], "undetermined_count": counts["undetermined"],
            "colliding": colliding, "undetermined": undetermined,
            "truncated": counts["colliding"] > len(colliding) or counts["undetermined"] > len(undetermined),
        }

    def test(self, a: Any, b: Any, *, tolerance: float = DEFAULT_ABS_TOL, exact: bool = True) -> CollisionResult:
        """Contact state of two shapes.

        Meshes and boxes are tested by their *surfaces*: the result is exact (``broad_phase_only`` is ``False``) and ``distance``
        is the exact separation, but a closed mesh lying wholly inside another touches nothing and is reported as apart
        (``details['surface_contact_only']``). ``exact=False`` keeps the earlier conservative mesh result (bounding boxes of
        triangles), for callers that want only the cheap broad phase.
        """
        if isinstance(a, AABB) and isinstance(b, AABB):
            distance = aabb_separation(a, b)
            return CollisionResult(distance <= tolerance, distance)
        if isinstance(a, Sphere) and isinstance(b, Sphere):
            distance = sphere_separation(a, b)
            return CollisionResult(sphere_intersects(a, b, tolerance=tolerance), distance)
        if isinstance(a, Sphere) and isinstance(b, AABB):
            return sphere_aabb_collision(a, b, tolerance=tolerance)
        if isinstance(a, AABB) and isinstance(b, Sphere):
            return sphere_aabb_collision(b, a, tolerance=tolerance)
        if isinstance(a, (OBB, AABB)) and isinstance(b, (OBB, AABB)):
            first = a if isinstance(a, OBB) else OBB(a.center, a.extents, np.eye(3))
            second = b if isinstance(b, OBB) else OBB(b.center, b.extents, np.eye(3))
            if obb_intersects(first, second, tolerance=tolerance):
                return CollisionResult(True, 0.0)
            distance = mesh_distance(MeshBVH(box_mesh(first.center, first.half_extents, first.rotation)),
                                     MeshBVH(box_mesh(second.center, second.half_extents, second.rotation)))
            return CollisionResult(False, distance, details={"distance_kind": "exact"})
        if isinstance(a, Mesh) and isinstance(b, Mesh):
            if a.bounds is None or b.bounds is None:
                return CollisionResult(False, float("inf"), broad_phase_only=True)
            if not aabb_intersects(a.bounds, b.bounds, tolerance=tolerance):
                return CollisionResult(False, aabb_separation(a.bounds, b.bounds), broad_phase_only=not exact)
            if not exact:
                pairs = mesh_broad_phase_pairs(a, b)
                return CollisionResult(bool(pairs), 0.0 if pairs else aabb_separation(a.bounds, b.bounds), broad_phase_only=True,
                                       details={"candidate_triangle_pairs": pairs})
            first, second = bvh_for(a), bvh_for(b)
            left, right = bvh_overlapping_pairs(first, second, tolerance=tolerance)
            hits: list[tuple[int, int]] = []
            for start in range(0, len(left), 50_000):
                li, ri = left[start:start + 50_000], right[start:start + 50_000]
                mask = triangle_pairs_intersect(first.triangles[li], second.triangles[ri], tolerance=tolerance)
                hits.extend((int(first.face_rows[i]), int(second.face_rows[j])) for i, j in zip(li[mask], ri[mask]))
            limit = self.MAX_REPORTED_PAIRS
            details: dict[str, Any] = {
                "narrow_phase": "triangle separating-axis test (17 axes)",
                "surface_contact_only": True,
                "candidate_pair_count": int(len(left)),
                "intersecting_pair_count": len(hits),
                "intersecting_triangle_pairs": tuple(hits[:limit]),
                "intersecting_triangle_pairs_truncated": len(hits) > limit,
                "distance_kind": "exact",
            }
            if hits:
                return CollisionResult(True, 0.0, details=details)
            return CollisionResult(False, mesh_distance(first, second), details=details)
        raise SpatialGeometryError(
            "collision pair is unsupported",
            context={"a": type(a).__name__, "b": type(b).__name__},
        )


__all__ = [
    "CollisionResult",
    "BVHNode",
    "MeshBVH",
    "aabb_separation",
    "sphere_separation",
    "sphere_aabb_collision",
    "obb_intersects",
    "aabb_overlap_pairs",
    "bvh_for",
    "bvh_overlapping_pairs",
    "box_mesh",
    "mesh_distance",
    "mesh_intersecting_pairs",
    "triangle_pairs_distance",
    "triangle_pairs_intersect",
    "mesh_broad_phase_pairs",
    "CollisionEngine",
]


if __name__ == "__main__":
    configure_logging()
    engine = CollisionEngine()
    result = engine.test(AABB(np.zeros(3), np.ones(3)), AABB(np.ones(3), np.ones(3) * 2.0))
    printer.status("TEST", f"collision={result.collides}", "info")

"""Exact mesh contact and distance in the spatial collision engine.

The oracle for triangle-triangle distance is independent of the code under test: a convex quadratic programme over the two
barycentric simplices, solved with SciPy (``minimize`` / SLSQP). Intersection is "distance below 1e-7".
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

pytest.importorskip("scipy")
from scipy.optimize import minimize  # noqa: E402

from src.agents.spatial.world.collision import (  # noqa: E402
    CollisionEngine,
    MeshBVH,
    box_mesh,
    bvh_for,
    bvh_overlapping_pairs,
    mesh_broad_phase_pairs,
    mesh_distance,
    mesh_intersecting_pairs,
    triangle_pairs_distance,
    triangle_pairs_intersect,
)
from src.agents.spatial.world.geometry import OBB, Mesh, Triangle  # noqa: E402


def qp_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two triangles from a convex QP in the barycentric parameters (u1, u2, v1, v2).

    Solved on triangles scaled to unit size, because SLSQP's tolerances are absolute.
    """
    scale = max(1.0, float(np.abs(a).max()), float(np.abs(b).max()))
    return _qp_distance_unit(a / scale, b / scale) * scale


def _qp_distance_unit(a: np.ndarray, b: np.ndarray) -> float:
    def point(t, p0, p1, p2, x):
        return p0 + x[0] * (p1 - p0) + x[1] * (p2 - p0)

    def objective(x):
        d = point(a, *a, x[:2]) - point(b, *b, x[2:])
        return float(d @ d)

    constraints = [{"type": "ineq", "fun": lambda x: 1.0 - x[0] - x[1]}, {"type": "ineq", "fun": lambda x: 1.0 - x[2] - x[3]}]
    best = np.inf
    for start in ((0.2, 0.2, 0.2, 0.2), (0.0, 0.0, 0.0, 0.0), (0.8, 0.1, 0.1, 0.8)):
        result = minimize(objective, start, method="SLSQP", bounds=[(0, 1)] * 4, constraints=constraints,
                          options={"ftol": 1e-14, "maxiter": 300})
        best = min(best, result.fun)
    return float(np.sqrt(max(best, 0.0)))


def sphere_mesh(centre, rings=6, segments=10, radius=1.0) -> Mesh:
    vertices, faces = [], []
    for r in range(rings + 1):
        phi = np.pi * r / rings
        for s in range(segments):
            theta = 2 * np.pi * s / segments
            vertices.append([centre[0] + radius * np.sin(phi) * np.cos(theta), centre[1] + radius * np.sin(phi) * np.sin(theta),
                             centre[2] + radius * np.cos(phi)])
    for r in range(rings):
        for s in range(segments):
            a, b = r * segments + s, r * segments + (s + 1) % segments
            c, d = a + segments, b + segments
            faces += [(a, b, d), (a, d, c)]
    return Mesh(np.asarray(vertices), np.asarray(faces, dtype=int))


def real_triangles(mesh: Mesh) -> np.ndarray:
    """Vertices of the faces that have an area (a sphere's pole rows are zero-area slivers; the engine ignores them)."""
    triangles = mesh.vertices[mesh.faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    return triangles[area > 1e-9]


def brute_mesh_distance(first: Mesh, second: Mesh) -> float:
    a, b = real_triangles(first), real_triangles(second)
    ia, ib = np.repeat(np.arange(len(a)), len(b)), np.tile(np.arange(len(b)), len(a))
    return float(triangle_pairs_distance(a[ia], b[ib]).min())


# --- triangle kernels against the oracle -------------------------------------------------------------------------------

def test_triangle_pairs_intersect(subtests):
    with subtests.test("triangle kernels match the qp oracle on random pairs"):
        rng = np.random.default_rng(20261221)
        a = rng.normal(size=(150, 3, 3)) * rng.choice([0.1, 1.0, 50.0], size=(150, 1, 1))
        b = a[:, [0, 1, 2]] * 0 + rng.normal(size=(150, 3, 3)) * rng.choice([0.1, 1.0, 50.0], size=(150, 1, 1)) + rng.normal(size=(150, 1, 3))
        distance = triangle_pairs_distance(a, b)
        intersects = triangle_pairs_intersect(a, b)
        for k in range(len(a)):
            expected = qp_distance(a[k], b[k])
            scale = max(1.0, float(np.abs(a[k]).max()), float(np.abs(b[k]).max()))
            assert distance[k] == pytest.approx(expected, abs=1e-6 * scale), k
            assert bool(intersects[k]) == (expected <= 1e-6 * scale), k
        assert intersects.any() and not intersects.all(), "the sample must exercise both outcomes"
    with subtests.test("touching coplanar and contained triangles are reported as contact"):
        base = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], dtype=float)
        cases = {
            "shared vertex": np.array([[0, 0, 0], [-1, -1, 0], [-1, 0, 1]], dtype=float),
            "shared edge, coplanar": np.array([[0, 0, 0], [4, 0, 0], [2, -3, 0]], dtype=float),
            "vertex on face": np.array([[1, 1, 0], [1, 1, 3], [2, 1, 3]], dtype=float),
            "coplanar containment": np.array([[0.5, 0.5, 0], [1.5, 0.5, 0], [0.5, 1.5, 0]], dtype=float),
            "pierces the face": np.array([[1, 1, -1], [1, 1, 1], [3, 3, 0]], dtype=float),
        }
        for name, other in cases.items():
            assert triangle_pairs_intersect(base[None], other[None])[0], name
            assert triangle_pairs_distance(base[None], other[None])[0] == 0.0, name
    with subtests.test("separated triangles are not reported and distance is exact"):
        base = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], dtype=float)
        above = base + [0, 0, 0.25]
        beside = np.array([[5, 0, 0], [6, 0, 0], [5, 1, 0]], dtype=float)
        assert not triangle_pairs_intersect(base[None], above[None])[0]
        assert triangle_pairs_distance(base[None], above[None])[0] == pytest.approx(0.25)
        assert triangle_pairs_distance(base[None], beside[None])[0] == pytest.approx(1.0)
        assert triangle_pairs_distance(beside[None], base[None])[0] == pytest.approx(1.0)
    with subtests.test("mesh distance equals brute force over all face pairs"):
        rng = np.random.default_rng(7)
        for _ in range(6):
            offset = rng.uniform(2.2, 4.0, size=3) * rng.choice([-1, 1], size=3)
            a, b = sphere_mesh((0, 0, 0), 5, 8), sphere_mesh(offset, 5, 8, radius=float(rng.uniform(0.5, 1.2)))
            assert mesh_distance(MeshBVH(a), MeshBVH(b)) == pytest.approx(brute_mesh_distance(a, b), rel=1e-9, abs=1e-12)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.floats(-5, 5, allow_nan=False, allow_infinity=False), min_size=18, max_size=18))
def test_kernel_property_matches_oracle_and_is_symmetric(values):
    a, b = np.array(values[:9]).reshape(3, 3), np.array(values[9:]).reshape(3, 3)
    area = lambda t: np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0]))
    if area(a) < 1e-3 or area(b) < 1e-3:
        return
    forward = triangle_pairs_distance(a[None], b[None])[0]
    backward = triangle_pairs_distance(b[None], a[None])[0]
    assert forward == pytest.approx(backward, abs=1e-9)
    # compared squared: the oracle minimises the squared distance, so its error near contact is amplified by the square root
    assert forward ** 2 == pytest.approx(qp_distance(a, b) ** 2, abs=1e-9)
    assert bool(triangle_pairs_intersect(a[None], b[None])[0]) == (forward <= 1e-9) or forward < 1e-6


# --- meshes -----------------------------------------------------------------------------------------------------------

def test_collision_engine(subtests):
    with subtests.test("bounding boxes that overlap without contact are reported as apart"):
        engine = CollisionEngine()
        a, b = sphere_mesh((0, 0, 0)), sphere_mesh((1.5, 1.5, 0))
        exact = engine.test(a, b)
        assert exact.collides is False and exact.broad_phase_only is False
        assert exact.distance == pytest.approx(brute_mesh_distance(a, b), abs=1e-9)
        assert 0.0 < exact.distance < 0.5
        conservative = engine.test(a, b, exact=False)
        assert conservative.broad_phase_only is True and conservative.collides is True  # the old, conservative behaviour
    with subtests.test("a mesh inside another is reported as surface contact only"):
        outer, inner = sphere_mesh((0, 0, 0), 8, 12, radius=3.0), sphere_mesh((0, 0, 0), 5, 8, radius=0.5)
        result = CollisionEngine().test(outer, inner)
        assert result.collides is False
        assert result.details["surface_contact_only"] is True
        assert result.distance == pytest.approx(2.5, abs=0.2)
    with subtests.test("bvh is reused per mesh object and results are stable"):
        mesh = sphere_mesh((0, 0, 0))
        assert bvh_for(mesh) is bvh_for(mesh)
        engine = CollisionEngine()
        first = engine.test(mesh, sphere_mesh((1.2, 0, 0)))
        second = engine.test(mesh, sphere_mesh((1.2, 0, 0)))
        assert first.details["intersecting_triangle_pairs"] == second.details["intersecting_triangle_pairs"]
    with subtests.test("separated boxes report a finite exact distance and survive json"):
        engine = CollisionEngine()
        a = OBB(np.zeros(3), np.array([1.0, 1.0, 1.0]), np.eye(3))
        b = OBB(np.array([4.0, 0, 0]), np.array([1.0, 1.0, 1.0]), np.eye(3))
        result = engine.test(a, b)
        assert result.collides is False and result.distance == pytest.approx(2.0)
        json.dumps({"d": result.distance}, allow_nan=False)
        rotated = OBB(np.array([4.0, 0, 0]), np.array([1.0, 1.0, 1.0]), rotation_z(np.pi / 4))
        result = engine.test(a, rotated)
        assert result.distance == pytest.approx(4.0 - 1.0 - np.sqrt(2.0))
        assert engine.test(a, OBB(np.array([1.5, 0, 0]), np.array([1.0, 1.0, 1.0]), rotation_z(0.3))).distance == 0.0


def test_overlapping_meshes_collide_and_every_reported_pair_really_intersects():
    engine = CollisionEngine()
    a, b = sphere_mesh((0, 0, 0)), sphere_mesh((1.2, 0.1, 0.0))
    result = engine.test(a, b)
    assert result.collides is True and result.distance == 0.0 and result.broad_phase_only is False
    pairs = result.details["intersecting_triangle_pairs"]
    assert pairs and result.details["intersecting_pair_count"] == len(pairs)
    for i, j in pairs:
        ta, tb = a.vertices[a.faces[i]], b.vertices[b.faces[j]]
        assert qp_distance(ta, tb) < 1e-7
    # completeness: no intersecting pair is missed (checked against all face pairs)
    fa, fb = a.vertices[a.faces], b.vertices[b.faces]
    keep_a = np.linalg.norm(np.cross(fa[:, 1] - fa[:, 0], fa[:, 2] - fa[:, 0]), axis=1) > 1e-9
    keep_b = np.linalg.norm(np.cross(fb[:, 1] - fb[:, 0], fb[:, 2] - fb[:, 0]), axis=1) > 1e-9
    rows_a, rows_b = np.flatnonzero(keep_a), np.flatnonzero(keep_b)
    fa, fb = fa[rows_a], fb[rows_b]
    ia, ib = np.repeat(np.arange(len(fa)), len(fb)), np.tile(np.arange(len(fb)), len(fa))
    brute = {(int(rows_a[i]), int(rows_b[j])) for i, j, hit in zip(ia, ib, triangle_pairs_intersect(fa[ia], fb[ib])) if hit}
    assert set(pairs) == brute


def test_mesh(subtests):
    with subtests.test("face indices refer to the mesh faces even when a face is degenerate"):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0.0], [5, 5, 5], [6, 5, 5], [5, 6, 5]], dtype=float)
        faces = np.array([[3, 4, 5], [0, 1, 2], [6, 7, 8]])  # row 0 is degenerate: a real triangle sits at row 1
        mesh = Mesh(vertices, faces)
        probe = Mesh(np.array([[0.2, 0.2, -1], [0.2, 0.2, 1], [0.6, 0.2, 1.0]]), np.array([[0, 1, 2]]))
        assert mesh_intersecting_pairs(mesh, probe) == ((1, 0),)
        assert mesh_broad_phase_pairs(mesh, probe) == ((1, 0),)
        assert bvh_for(mesh).position_of(1) == 0
        with pytest.raises(Exception):
            bvh_for(mesh).position_of(0)
    with subtests.test("mesh with no triangles is never in contact"):
        empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
        other = sphere_mesh((0, 0, 0))
        assert bvh_overlapping_pairs(MeshBVH(empty), MeshBVH(other))[0].size == 0


# --- boxes ------------------------------------------------------------------------------------------------------------

def rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.floats(-4, 4, allow_nan=False), min_size=3, max_size=3), st.floats(0, 3.1), st.floats(0, 3.1))
def test_obb_contact_agrees_with_the_box_surface_meshes(centre, angle_a, angle_b):
    a = OBB(np.zeros(3), np.array([1.0, 0.7, 0.5]), rotation_z(angle_a))
    b = OBB(np.array(centre), np.array([0.6, 1.1, 0.4]), rotation_z(angle_b))
    result = CollisionEngine().test(a, b)
    surfaces = brute_mesh_distance(box_mesh(a.center, a.half_extents, a.rotation), box_mesh(b.center, b.half_extents, b.rotation))
    assert np.isfinite(result.distance)
    if result.collides:
        assert result.distance == 0.0
    else:
        assert result.distance == pytest.approx(surfaces, abs=1e-9)

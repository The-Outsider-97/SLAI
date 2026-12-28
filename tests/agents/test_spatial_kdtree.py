"""KDTree: bucketed leaves and median selection must answer exactly like brute force, ties included."""
from __future__ import annotations

import numpy as np
import pytest

from src.agents.spatial.spatial_index import KDTree


def brute_nearest(points, query, k):
    d2 = ((points - query) ** 2).sum(axis=1)
    order = sorted(range(len(points)), key=lambda i: (d2[i], i))[:k]
    return [(i, float(np.sqrt(d2[i]))) for i in order]


def brute_radius(points, query, radius):
    d2 = ((points - query) ** 2).sum(axis=1)
    return [(i, float(np.sqrt(d2[i]))) for i in sorted((i for i in range(len(points)) if d2[i] <= radius * radius), key=lambda i: (d2[i], i))]


def ids_of(n):
    return tuple(f"p{i}" for i in range(n))


@pytest.mark.parametrize("dimension", [2, 3, 4])
@pytest.mark.parametrize("count,leaf", [(1, 32), (31, 32), (33, 32), (500, 32), (500, 1), (500, 7), (2000, 32)])
def test_random_points_match_brute_force(dimension, count, leaf):
    rng = np.random.default_rng(count * 31 + dimension + leaf)
    points = rng.uniform(-50, 50, (count, dimension))
    tree = KDTree(points, ids_of(count), leaf_size=leaf)
    for _ in range(25):
        query = rng.uniform(-60, 60, dimension)
        for k in (1, 3, 17):
            got = [(int(name[1:]), d) for name, d in tree.nearest(query, k=k)]
            expected = brute_nearest(points, query, k)
            assert [i for i, _ in got] == [i for i, _ in expected]
            assert np.allclose([d for _, d in got], [d for _, d in expected], rtol=1e-12, atol=1e-12)
        radius = float(rng.uniform(0, 40))
        got = [(int(name[1:]), d) for name, d in tree.within_radius(query, radius)]
        expected = brute_radius(points, query, radius)
        assert [i for i, _ in got] == [i for i, _ in expected]


def test_kdtree(subtests):
    with subtests.test("ties resolve by input position on a lattice"):
        axes = np.arange(0, 6, dtype=float)
        points = np.array([(x, y, z) for x in axes for y in axes for z in axes])              # many equal distances
        rng = np.random.default_rng(5)
        order = rng.permutation(len(points))
        points = points[order]
        tree = KDTree(points, ids_of(len(points)), leaf_size=8)
        for query in ((2.5, 2.5, 2.5), (0.0, 0.0, 0.0), (2.0, 3.0, 1.0)):
            got = [int(name[1:]) for name, _ in tree.nearest(query, k=20)]
            assert got == [i for i, _ in brute_nearest(points, np.asarray(query), 20)]
            got_r = [int(name[1:]) for name, _ in tree.within_radius(query, 1.0)]
            assert got_r == [i for i, _ in brute_radius(points, np.asarray(query), 1.0)]
    with subtests.test("duplicate points and a single axis of variation"):
        points = np.array([(1.0, 1.0, 1.0)] * 70 + [(float(i), 0.0, 0.0) for i in range(70)])
        tree = KDTree(points, ids_of(len(points)), leaf_size=4)
        got = [int(n[1:]) for n, _ in tree.nearest((1.0, 1.0, 1.0), k=75)]
        assert got == [i for i, _ in brute_nearest(points, np.array([1.0, 1.0, 1.0]), 75)]
    with subtests.test("radius boundary is inclusive"):
        points = np.array([(3.0, 4.0, 0.0), (0.0, 0.0, 0.0), (5.0, 0.0, 0.0)])
        tree = KDTree(points, ids_of(3))
        assert [n for n, _ in tree.within_radius((0.0, 0.0, 0.0), 5.0)] == ["p1", "p0", "p2"]
        assert [n for n, _ in tree.within_radius((0.0, 0.0, 0.0), 4.999999)] == ["p1"]
    with subtests.test("empty and invalid inputs"):
        empty = KDTree(np.empty((0, 3)), ())
        assert empty.nearest((0, 0, 0), k=3) == () and empty.within_radius((0, 0, 0), 1.0) == ()
        with pytest.raises(Exception):
            KDTree(np.array([[0.0, np.nan, 0.0]]), ("a",))
        with pytest.raises(Exception):
            KDTree(np.zeros((2, 3)), ("a",))
        with pytest.raises(Exception):
            KDTree(np.zeros((2, 3)), ("a", "b")).nearest((0, 0, 0), k=0)

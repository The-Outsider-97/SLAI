"""Geometry on the cell grid: components (including the seam), rasterisation, run-length coding, patches, adjacency."""
from __future__ import annotations

import unittest

import numpy as np

from applications.shadow_sovereignty import geometry as G
from applications.tools.errors import BadRequest


def brute_components(mask: np.ndarray) -> int:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    count = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not seen[y, x]:
                count += 1
                stack = [(y, x)]
                seen[y, x] = True
                while stack:
                    cy, cx = stack.pop()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, (cx - 1) % w), (cy, (cx + 1) % w)):
                        if 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
    return count


class ComponentTests(unittest.TestCase):
    def test_matches_brute_force_on_random_masks(self) -> None:
        rng = np.random.default_rng(7)
        for density in (.2, .45, .6):
            for _ in range(8):
                mask = rng.random((17, 23)) < density
                labels, n = G.label_components(mask)
                self.assertEqual(n, brute_components(mask))
                self.assertEqual(set(np.unique(labels[mask])), set(range(1, n + 1)))
                self.assertTrue((labels[~mask] == 0).all())

    def test_joins_across_the_longitude_seam(self) -> None:
        mask = np.zeros((5, 10), dtype=bool)
        mask[2, 0:2] = True
        mask[2, 8:10] = True
        labels, n = G.label_components(mask)
        self.assertEqual(n, 1)
        self.assertEqual(labels[2, 0], labels[2, 9])

    def test_does_not_join_over_the_poles(self) -> None:
        mask = np.zeros((4, 6), dtype=bool)
        mask[0, 1] = mask[3, 1] = True
        self.assertEqual(G.label_components(mask)[1], 2)

    def test_empty_and_full(self) -> None:
        self.assertEqual(G.label_components(np.zeros((3, 4), dtype=bool))[1], 0)
        self.assertEqual(G.label_components(np.ones((3, 4), dtype=bool))[1], 1)


class RasterTests(unittest.TestCase):
    def test_polygon_takes_cells_whose_centres_are_inside(self) -> None:
        w, h = 360, 180                                   # one cell per degree
        cells = G.polygon_cells([[10, 10], [14, 10], [14, 14], [10, 14]], w, h)
        x, y = cells % w, cells // w
        self.assertEqual((x.min(), x.max(), y.min(), y.max()), (190, 193, 76, 79))
        self.assertEqual(len(cells), 16)

    def test_polygon_across_the_date_line_wraps(self) -> None:
        w, h = 360, 180
        cells = G.polygon_cells([[178, 0], [-178, 0], [-178, 4], [178, 4]], w, h)
        xs = set((cells % w).tolist())
        self.assertEqual(xs, {358, 359, 0, 1})

    def test_too_small_polygon_is_refused_with_advice(self) -> None:
        with self.assertRaises(BadRequest) as caught:
            G.polygon_cells([[0, 0], [.01, 0], [.01, .01]], 360, 180)
        self.assertIn("Zoom in", caught.exception.hint or "")

    def test_line_marks_every_cell_it_crosses(self) -> None:
        cells = G.line_cells([[0, 0], [10, 0]], 360, 180)
        self.assertTrue(set(range(180, 190)) <= {int(c % 360) for c in cells})

    def test_structural_path_checks(self) -> None:
        for bad in ([[0, 0]], [[0, 0], [0, 0], [1, 1]], [[0, 0], [200, 0], [1, 1]], [[0, 0], [1, float("nan")], [1, 1]], "abc"):
            with self.assertRaises(BadRequest, msg=repr(bad)):
                G.check_path(bad, closed=True, max_vertices=10)
        with self.assertRaises(BadRequest):
            G.check_path([[0, 0]] * 3, closed=False, max_vertices=2)
        self.assertEqual(G.unwrap([[170, 0], [-170, 0]]), [[170.0, 0.0], [190.0, 0.0]])


class CodingTests(unittest.TestCase):
    def test_rle_round_trip_and_validation(self) -> None:
        flat = np.array([5, 5, 5, 2, 2, 9, 5], dtype=np.uint32)
        pairs = G.rle_encode(flat)
        self.assertEqual(pairs.tolist(), [3, 5, 2, 2, 1, 9, 1, 5])
        self.assertTrue((G.rle_decode(pairs, 7) == flat).all())
        for bad in ([3, 5, 2, 2], [0, 5, 7, 1], [7, 99999999], [7], [-1, 5, 8, 1]):
            with self.assertRaises(BadRequest, msg=repr(bad)):
                G.rle_decode(bad, 7)

    def test_patches_and_apply_both_ways(self) -> None:
        a = np.array([1, 1, 2, 2, 3, 3, 3, 4], dtype=np.uint32)
        b = np.array([1, 9, 9, 2, 3, 7, 7, 4], dtype=np.uint32)
        runs = G.patches(a, b)
        self.assertEqual(runs, [[1, 1, 1, 9], [2, 1, 2, 9], [5, 2, 3, 7]])
        x = a.copy()
        G.apply_patches(x, runs, forward=True)
        self.assertTrue((x == b).all())
        G.apply_patches(x, runs, forward=False)
        self.assertTrue((x == a).all())
        self.assertEqual(G.patches(a, a), [])


class AdjacencyTests(unittest.TestCase):
    def test_edges_between_selected_ids_only(self) -> None:
        grid = np.array([[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 3, 3]], dtype=np.uint32)
        edges = G.adjacency(grid.ravel(), [1, 2, 3], 4, 3)
        self.assertEqual(edges, {1: {2, 3}, 2: {1, 3}, 3: {1, 2}})
        self.assertTrue(G.connected(edges))
        apart = G.adjacency(grid.ravel(), [1, 2], 4, 3)
        self.assertEqual(apart, {1: {2}, 2: {1}})

    def test_seam_adjacency(self) -> None:
        grid = np.array([[1, 3, 3, 2]], dtype=np.uint32)
        self.assertEqual(G.adjacency(grid.ravel(), [1, 2], 4, 1), {1: {2}, 2: {1}})

    def test_disconnected_selection(self) -> None:
        grid = np.array([[3, 1, 3, 2, 3]], dtype=np.uint32)          # separated by 3 on both sides, seam included
        edges = G.adjacency(grid.ravel(), [1, 2], 5, 1)
        self.assertEqual(edges, {1: set(), 2: set()})
        self.assertFalse(G.connected(edges))


if __name__ == "__main__":
    unittest.main()

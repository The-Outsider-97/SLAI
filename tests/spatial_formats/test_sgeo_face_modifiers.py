"""Shared SGEO solid modifiers: face lineage on box-like solids (upright and inclined) and the precision of mesh Booleans.

References are independent of the code under test: analytic volumes of the cut or added prisms, and closedness measured by SGEO's mesh analysis."""
from __future__ import annotations

import importlib.util
import math
import unittest

from src.utils.sgeo import SGEODocument
from src.utils.spatial_formats.sgeo.analysis import analyze_mesh
from src.utils.spatial_formats.sgeo.box_split import _faces

HAVE_CSG = all(importlib.util.find_spec(name) is not None for name in ("numpy", "trimesh", "manifold3d"))
TRIANGLES = [t for loop in _faces() for t in ([loop[0], loop[1], loop[2]], [loop[0], loop[2], loop[3]])]
CONTROLLED = {"mode": "tolerance_controlled", "absolute": 1e-6}


def inclined(doc, *, length=4.0, thickness=0.25, height=3.0, lean=0.2, at=(0.0, 0.0)):
    """A wall-like prism whose top is pushed sideways by ``lean`` per metre of height: an affine box that is not an analytic box."""
    return doc.add_mesh([[at[0] + length * (i & 1), at[1] + thickness * bool(i & 2) + lean * height * bool(i & 4), height * bool(i & 4)] for i in range(8)], TRIANGLES)


def upright(doc):
    return doc.add_box(size=(4.0, 0.25, 3.0), center=(1.0, -2.0, 1.5))


def result_of(doc, item):
    return [r for r in doc.evaluate_modifiers() if r["item_id"] == item][-1]["result"]


def face_at(doc, item, axis, sign):
    return next(k for k, f in doc.face_references(item).items() if (f["axis"], f["sign"]) == (axis, sign) and f["parent"] is None)


def subdivided(make, axis, sign, rows=2, columns=3):
    doc = SGEODocument.new("faces")
    item = make(doc)
    parent = face_at(doc, item, axis, sign)
    doc.add_modifier(item, kind="sgeo.face_subdivide", parameters={"rows": rows, "columns": columns}, target_subelement={"kind": "face", "id": parent})
    cells = sorted(k for k, f in doc.face_references(item).items() if f["parent"] == parent)
    return doc, item, cells


def chain(doc, item, cell, kind, parameters):
    limit = doc.face_references(item)[cell]["physical_thickness"]
    doc.add_modifier(item, kind=kind, parameters={**parameters, "thickness_limit": limit}, target_subelement={"kind": "face", "id": cell},
                     evaluation_policy=CONTROLLED, depends_on=[doc.modifiers()[-1]["id"]])


def closed_volume(testcase, geometry):
    analysis = analyze_mesh(geometry)
    testcase.assertTrue(analysis.is_closed_oriented_surface)
    return analysis.signed_volume


def cell_edges(doc, item, cell):
    from src.utils.spatial_formats.sgeo.face_modifiers import _face_world_frame, _lineage
    lineage = _lineage(result_of(doc, item))
    _, u, v, _, _ = _face_world_frame(lineage, lineage["faces"][cell])
    return math.hypot(*u), math.hypot(*v)


class FaceLineage(unittest.TestCase):
    SOLIDS = (("upright", upright), ("inclined", inclined))
    SIDES = [(axis, sign) for axis in range(3) for sign in (-1, 1)]

    def test_subdivision_keeps_the_solid_and_gives_ids_that_survive_saving(self):
        for name, make in self.SOLIDS:
            for axis, sign in self.SIDES:
                with self.subTest(solid=name, axis=axis, sign=sign):
                    doc, item, cells = subdivided(make, axis, sign)
                    self.assertEqual(len(cells), 6)
                    geometry = result_of(doc, item)["geometry"]
                    self.assertAlmostEqual(closed_volume(self, geometry), 3.0, delta=1e-9)
                    reopened = SGEODocument.from_bytes(doc.dumps())
                    self.assertEqual(set(reopened.face_references(item)), set(doc.face_references(item)))
                    self.assertEqual(result_of(reopened, item)["geometry"], geometry)

    @unittest.skipUnless(HAVE_CSG, "face extrusion and bevel need numpy, trimesh and manifold3d")
    def test_every_edge_of_a_cell_can_be_bevelled_on_upright_and_inclined_solids(self):
        for name, make in self.SOLIDS:
            for axis, sign in self.SIDES:
                for which in (0, 5):
                    for edge in ("u_min", "u_max", "v_min", "v_max"):
                        with self.subTest(solid=name, axis=axis, sign=sign, cell=which, edge=edge):
                            doc, item, cells = subdivided(make, axis, sign)
                            u, v = cell_edges(doc, item, cells[which])
                            width, depth = min(u, v) / 4, min(0.05, doc.face_references(item)[cells[which]]["physical_thickness"] / 2)
                            chain(doc, item, cells[which], "sgeo.face_bevel", {"depth": depth, "width": width, "edge": edge, "mode": "inline"})
                            removed = 3.0 - closed_volume(self, result_of(doc, item)["geometry"])
                            self.assertGreater(removed, 0)
                            if name == "upright":                                                    # a right-angled triangular prism along the edge
                                self.assertAlmostEqual(removed, width * depth / 2 * (v if edge.startswith("u") else u), delta=1e-6)

    @unittest.skipUnless(HAVE_CSG, "face extrusion and bevel need numpy, trimesh and manifold3d")
    def test_extruding_a_cell_adds_exactly_its_prism(self):
        for name, make in self.SOLIDS:
            for axis, sign in self.SIDES:
                with self.subTest(solid=name, axis=axis, sign=sign):
                    doc, item, cells = subdivided(make, axis, sign)
                    u, v = cell_edges(doc, item, cells[0])
                    face = doc.face_references(item)[cells[0]]
                    depth = min(0.05, face["physical_thickness"] / 2)
                    chain(doc, item, cells[0], "sgeo.face_extrude", {"depth": depth, "mode": "add", "direction": "normal"})
                    from src.utils.spatial_formats.sgeo.face_modifiers import _face_world_frame, _lineage
                    lineage = _lineage(result_of(doc, item))
                    _, a, b, _, _ = _face_world_frame(lineage, lineage["faces"][cells[0]])
                    area = math.hypot(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
                    self.assertAlmostEqual(closed_volume(self, result_of(doc, item)["geometry"]), 3.0 + area * depth, delta=1e-6)


@unittest.skipUnless(HAVE_CSG, "mesh Booleans need numpy, trimesh and manifold3d")
class BooleanPrecision(unittest.TestCase):
    def test_a_boolean_far_from_the_origin_does_not_move_its_corners(self):
        for offset in (0.0, 1000.0, 100000.0):
            for operation in ("subtract", "union", "intersect"):
                with self.subTest(offset=offset, operation=operation):
                    doc = SGEODocument.new("far")
                    starts = (offset + 0.1234567, offset + 0.6234567)
                    a = inclined(doc, length=1.0, thickness=1.0, height=1.0, at=(starts[0], 0.0))
                    b = inclined(doc, length=1.0, thickness=0.5, height=1.0, at=(starts[1], 0.25))
                    doc.add_modifier(a, kind="sgeo.boolean", operands=[b], parameters={"operation": operation}, evaluation_policy=CONTROLLED)
                    geometry = result_of(doc, a)["geometry"]
                    wanted = [start + dx for start in starts for dx in (0.0, 1.0)]
                    worst = max(min(abs(p[0] - w) for w in wanted) for p in geometry["vertices"])
                    self.assertLess(worst, 1e-9)
                    closed_volume(self, geometry)


if __name__ == "__main__":
    unittest.main()

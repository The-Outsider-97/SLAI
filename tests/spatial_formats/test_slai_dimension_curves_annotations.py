"""Splines, ellipses, text, dimensions, NURBS curves, NURBS surfaces and B-reps through the SDRW <-> SGEO adapter."""
from __future__ import annotations

import math

import pytest

from src.utils.spatial_formats.adapters.slai_dimension import drawing_to_scene, scene_to_drawing
from src.utils.spatial_formats.common.errors import UnsupportedFeatureError, ValidationError
from src.utils.spatial_formats.sdrw import curves as sdrw_curves
from src.utils.spatial_formats.sdrw.document import DrawingDocument as SDRWDocument
from src.utils.spatial_formats.sgeo import nurbs
from src.utils.spatial_formats.sgeo.document import SceneDocument as SGEODocument

SPLINE = [(0, 0), (1, 2), (3, 3), (5, 0), (6, 1)]


def _entities(document, kind=None):
    return [e for e in document.as_dict()["entities"] if kind is None or e["kind"] == kind]


def _objects(scene):
    return scene.as_dict()["objects"]


def _drawing():
    d = SDRWDocument.new("Mixed", unit="mm")
    d.add_spline(SPLINE, degree=3)
    d.add_ellipse((10, 5), 4, 2, rotation=0.6)
    d.add_text((1, 1), "hello\nworld", 2.5, rotation=0.3, halign="center", width=30.0, line_spacing=1.5, font="Mono")
    d.add_dimension_linear((0, 0), (10, 0), (5, -3), suffix=" mm", precision=3, text_height=1.2)
    d.add_dimension_aligned((0, 0), (3, 4), (1, 5), text="<> long")
    d.add_dimension_angular((0, 0), (5, 0), (0, 5), (3, 3))
    d.add_dimension_radial((10, 5), (14, 5))
    d.add_dimension_diameter((10, 5), (14, 5), arrow_size=0.4)
    return d


# ---- 2D -> 3D -----------------------------------------------------------------------------------------------------------------
def test_a_spline_is_lifted_as_the_same_nurbs_curve():
    d = SDRWDocument.new("S", unit="mm")
    d.add_spline(SPLINE, degree=3)
    source = _entities(d)[0]["geometry"]
    scene, report = drawing_to_scene(d, elevation=2.5)
    curve = next(o["geometry"] for o in _objects(scene) if o["geometry"])
    assert curve["kind"] == "nurbs_curve" and curve["degree"] == 3 and curve["knots"] == source["knots"]
    assert curve["control_points"] == [[x, y, 2.5] for x, y in source["control_points"]]
    assert report.accuracy_class == "exact" and not report.dropped and not report.approximations
    lo, hi = sdrw_curves.spline_domain(source)
    plain = {key: curve[key] for key in ("degree", "knots", "control_points")}
    for i in range(11):
        u = lo + (hi - lo) * i / 10
        x, y = sdrw_curves.spline_point(source, u)
        px, py, pz = nurbs.curve_point(plain, u)
        assert (px, py, pz) == pytest.approx((x, y, 2.5), abs=1e-12)


def test_new(subtests):
    with subtests.test("an ellipse is lifted as its exact rational nurbs"):
        d = SDRWDocument.new("E", unit="mm")
        d.add_ellipse((10, 5), 4, 2, rotation=0.6)
        scene, report = drawing_to_scene(d, elevation=1.0)
        curve = next(o["geometry"] for o in _objects(scene) if o["geometry"])
        assert curve["degree"] == 2 and len(curve["control_points"]) == 9 and "weights" in curve
        assert report.accuracy_class == "exact" and not report.dropped and not report.approximations
        c, s = math.cos(0.6), math.sin(0.6)
        plain = {key: curve[key] for key in ("degree", "knots", "control_points", "weights")}
        for i in range(41):
            x, y, z = nurbs.curve_point(plain, i / 40)
            u, v = (x - 10) * c + (y - 5) * s, -(x - 10) * s + (y - 5) * c
            assert (u / 4) ** 2 + (v / 2) ** 2 == pytest.approx(1.0, abs=1e-12) and z == 1.0
    with subtests.test("unit conversion scales annotation lengths and flags fixed text"):
        d = SDRWDocument.new("U", unit="mm")
        d.add_text((100, 200), "note", 5.0, width=50.0)
        d.add_dimension_aligned((0, 0), (300, 400), (0, 100), suffix=" mm", text_height=10.0)
        scene, report = drawing_to_scene(d, unit="m")
        records = [o["metadata"]["slai.annotation"] for o in _objects(scene)]
        text = next(r for r in records if r["kind"] == "text")["geometry"]
        dim = next(r for r in records if r["kind"] == "dimension")["geometry"]
        assert text["position"] == pytest.approx([0.1, 0.2]) and text["height"] == pytest.approx(0.005) and text["width"] == pytest.approx(0.05)
        assert dim["p2"] == pytest.approx([0.3, 0.4]) and dim["text_height"] == pytest.approx(0.01) and dim["suffix"] == " mm"
        assert any("suffix or text override" in item and "mm to m" in item for item in report.approximations)
    with subtests.test("extrusion keeps splines and ellipses as curves and says so"):
        d = SDRWDocument.new("X", unit="mm")
        d.add_spline(SPLINE)
        d.add_ellipse((0, 0), 2, 1)
        scene, report = drawing_to_scene(d, extrude=5.0)
        assert [o["geometry"]["kind"] for o in _objects(scene)] == ["nurbs_curve", "nurbs_curve"]
        assert any("2 spline/ellipse curve(s) kept as NURBS curves" in item for item in report.approximations)
    with subtests.test("hatches and inserts are still reported as dropped"):
        d = SDRWDocument.new("H", unit="mm")
        d.add_hatch([[(0, 0), (4, 0), (4, 3)]])
        _, report = drawing_to_scene(d)
        assert any("hatch" in item for item in report.dropped)
    with subtests.test("a unit round trip returns the same geometry within rounding"):
        d = SDRWDocument.new("R", unit="mm")
        d.add_text((100, 200), "note", 5.0)
        d.add_dimension_aligned((0, 0), (300, 400), (0, 100))
        d.add_spline([(0, 0), (100, 200), (300, 300), (500, 0)], degree=3)
        scene, _ = drawing_to_scene(d, unit="m")
        back, _ = scene_to_drawing(scene, unit="mm")
        for kind, keys in (("text", ("position", "height")), ("dimension", ("p1", "p2", "dimline_point"))):
            a, b = _entities(d, kind)[0]["geometry"], _entities(back, kind)[0]["geometry"]
            for key in keys:
                assert b[key] == pytest.approx(a[key], rel=1e-12)
        flat = lambda e: [c for p in e[0]["geometry"]["control_points"] for c in p]            # noqa: E731
        assert flat(_entities(back, "spline")) == pytest.approx(flat(_entities(d, "spline")), rel=1e-12)
    with subtests.test("moving an annotation node in 3d moves the restored entity"):
        d = SDRWDocument.new("M", unit="mm")
        d.add_text((10, 10), "tag", 2.0)
        d.add_dimension_aligned((0, 0), (10, 0), (5, 2))
        scene, _ = drawing_to_scene(d)
        for obj in _objects(scene):
            scene.move(obj["id"], 3.0, -4.0, 0.0)
        back, _ = scene_to_drawing(scene)
        assert _entities(back, "text")[0]["geometry"]["position"] == pytest.approx([13.0, 6.0])
        assert _entities(back, "dimension")[0]["geometry"]["p1"] == pytest.approx([3.0, -4.0])
    with subtests.test("annotations are dropped with a reason outside the plan view or when malformed"):
        d = SDRWDocument.new("V", unit="mm")
        d.add_text((1, 1), "x", 1.0)
        scene, _ = drawing_to_scene(d)
        _, front = scene_to_drawing(scene, view="front")
        assert any("annotation" in item and "plan view" in item for item in front.dropped)
        bad = SGEODocument.new("B", unit="mm")
        bad.add_group("broken", metadata={"slai.annotation": {"kind": "text", "geometry": {"position": [0, 0]}, "anchor": [0, 0], "unit": "mm"}})
        drawing, report = scene_to_drawing(bad)
        assert not _entities(drawing) and any("malformed record" in item for item in report.dropped)
        with pytest.raises(UnsupportedFeatureError):
            scene_to_drawing(bad, policy="strict")
    with subtests.test("a circle seen edge on becomes a line path never a zero width ellipse"):
        d = SDRWDocument.new("E", unit="mm")
        d.add_ellipse((0, 0), 4, 4)
        scene, _ = drawing_to_scene(d)
        front, _ = scene_to_drawing(scene, view="front")
        assert not _entities(front, "ellipse")
        path = _entities(front, "polyline")[0]["geometry"]["points"]
        assert all(abs(p[1]) < 1e-9 for p in path) and max(p[0] for p in path) == pytest.approx(4.0) and min(p[0] for p in path) == pytest.approx(-4.0)


def test_text_and_dimensions_become_annotation_nodes_holding_the_whole_entity():
    d = _drawing()
    scene, report = drawing_to_scene(d, elevation=3.0)
    assert not report.dropped
    nodes = [o for o in _objects(scene) if "slai.annotation" in o["metadata"]]
    assert len(nodes) == 6 and all(o["geometry"] is None for o in nodes)
    text = next(o for o in nodes if o["metadata"]["slai.annotation"]["kind"] == "text")
    record = text["metadata"]["slai.annotation"]
    source = _entities(d, "text")[0]["geometry"]
    assert record["geometry"] == source and record["unit"] == "mm" and record["plane_z"] == 3.0
    assert [text["transform"][3], text["transform"][7], text["transform"][11]] == [1.0, 1.0, 3.0]    # anchored where the text is
    assert any("annotation nodes" in item and "does not draw" in item for item in report.approximations)
    assert report.accuracy_class == "approximate"
    ids = {e["id"] for e in _entities(d)}
    assert set(report.object_mapping) == ids                                     # nothing unmapped: every entity has a node or curve
    with pytest.raises(UnsupportedFeatureError):
        drawing_to_scene(d, policy="strict")
    drawing_to_scene(d, policy="allow_approximation")                           # nothing is discarded, so this passes


# ---- round trip ---------------------------------------------------------------------------------------------------------------
def test_plan_round_trip_restores_every_entity_of_the_drawing():
    d = _drawing()
    original = {e["kind"]: [] for e in _entities(d)}
    for e in _entities(d):
        original[e["kind"]].append(e["geometry"])
    scene, _ = drawing_to_scene(d, elevation=7.0)
    back, report = scene_to_drawing(scene, view="plan")
    assert not [item for item in report.dropped if "depth" not in item]
    assert not report.approximations
    restored = {}
    for e in _entities(back):
        restored.setdefault(e["kind"], []).append(e["geometry"])
    assert sorted(restored) == sorted(original)
    assert restored["spline"][0] == original["spline"][0]
    ellipse = restored["ellipse"][0]
    assert ellipse["center"] == pytest.approx([10, 5], abs=1e-9) and ellipse["rx"] == pytest.approx(4, abs=1e-9)
    assert ellipse["ry"] == pytest.approx(2, abs=1e-9) and ellipse["rotation"] == pytest.approx(0.6, abs=1e-9)
    assert restored["text"][0] == original["text"][0]
    assert restored["dimension"] == original["dimension"]
    assert any("6 annotation node(s)" in a for a in report.assumptions)


# ---- 3D -> 2D -----------------------------------------------------------------------------------------------------------------
def _curve_scene(weights=None):
    s = SGEODocument.new("C", unit="m")
    pts = [(0, 0, 0), (1, 2, 1), (3, 3, 2), (5, 0, 4), (6, 1, 3)]
    s.add_nurbs_curve(pts, degree=3, weights=weights)
    return s, pts


def test_a_non_rational_nurbs_curve_projects_to_the_exact_spline_of_its_projected_control_points():
    s, pts = _curve_scene()
    for view, (i, j) in (("plan", (0, 1)), ("front", (0, 2)), ("side", (1, 2))):
        drawing, report = scene_to_drawing(s, view=view)
        spline = _entities(drawing)[0]
        assert spline["kind"] == "spline"
        assert spline["geometry"]["control_points"] == [[p[i], p[j]] for p in pts]
        assert spline["geometry"]["degree"] == 3
        assert not report.approximations and report.accuracy_class == "projection"
        curve = {"degree": 3, "knots": spline["geometry"]["knots"], "control_points": pts}
        lo, hi = sdrw_curves.spline_domain(spline["geometry"])
        for n in range(9):
            u = lo + (hi - lo) * n / 8
            full = nurbs.curve_point(curve, u)
            assert sdrw_curves.spline_point(spline["geometry"], u) == pytest.approx((full[i], full[j]), abs=1e-12)


def test_a_rational_curve_is_sampled_within_the_tolerance_it_reports():
    s, pts = _curve_scene(weights=[1, 3, 1, 0.5, 1])
    drawing, report = scene_to_drawing(s, view="plan", curve_tolerance=0.005)
    poly = _entities(drawing)[0]
    assert poly["kind"] == "polyline" and not poly["geometry"]["closed"]
    note = next(a for a in report.approximations if "rational NURBS" in a)
    reported = float(note.split("at most ")[1].split(" ")[0])
    assert reported <= 0.005 + 1e-12
    curve = {"degree": 3, "knots": nurbs.clamped_uniform_knots(5, 3), "control_points": pts, "weights": [1, 3, 1, 0.5, 1]}
    line = poly["geometry"]["points"]
    worst = 0.0
    for n in range(2001):                                          # an independent, much denser check than the one the adapter made
        x, y, _ = nurbs.curve_point(curve, n / 2000)
        worst = max(worst, min(_seg(x, y, a, b) for a, b in zip(line, line[1:])))
    assert worst <= 2 * 0.005
    with pytest.raises(UnsupportedFeatureError):
        scene_to_drawing(s, policy="strict")
    for bad in (0, -1, float("nan"), True):
        with pytest.raises(ValidationError):
            scene_to_drawing(s, curve_tolerance=bad)


def _seg(x, y, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy
    t = 0.0 if n == 0 else max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / n))
    return math.hypot(x - a[0] - t * dx, y - a[1] - t * dy)


def test_new_2(subtests):
    with subtests.test("a lifted ellipse comes back as the same ellipse"):
        d = SDRWDocument.new("E", unit="mm")
        d.add_ellipse((3, 4), 5, 1.5, rotation=1.2)
        scene, _ = drawing_to_scene(d)
        back, report = scene_to_drawing(scene, view="plan")
        e = _entities(back, "ellipse")[0]["geometry"]
        assert not report.approximations
        assert e["center"] == pytest.approx([3, 4]) and e["rx"] == pytest.approx(5) and e["ry"] == pytest.approx(1.5) and e["rotation"] == pytest.approx(1.2)
    with subtests.test("a circle tilted in 3d projects to the exact ellipse"):
        d = SDRWDocument.new("E", unit="m")
        d.add_ellipse((0, 0), 2, 2)                                    # a circle of radius 2 lifted as a NURBS
        scene, _ = drawing_to_scene(d)
        tilt = math.radians(40.0)
        c, s = math.cos(tilt), math.sin(tilt)
        object_id = _objects(scene)[0]["id"]
        scene.set_transform(object_id, [1, 0, 0, 0, 0, c, -s, 0, 0, s, c, 0, 0, 0, 0, 1])
        back, report = scene_to_drawing(scene, view="plan")
        e = _entities(back, "ellipse")[0]["geometry"]
        assert not report.approximations
        assert sorted((e["rx"], e["ry"])) == pytest.approx([2 * c, 2.0])
        assert e["center"] == pytest.approx([0, 0], abs=1e-12)
    with subtests.test("a curve seen edge on collapses without error"):
        s = SGEODocument.new("F", unit="m")
        s.add_nurbs_curve([(1, 1, 0), (1, 1, 2), (1, 1, 4), (1, 1, 6)], degree=3)
        drawing, report = scene_to_drawing(s, view="plan")
        assert _entities(drawing)[0]["kind"] == "point"
        assert any("project to a point" in a for a in report.approximations)
    with subtests.test("nothing geometric is dropped by the projection any more"):
        s = SGEODocument.new("A", unit="m")
        s.add_point((0, 0, 0))
        s.add_nurbs_curve([(0, 0, 0), (1, 1, 0), (2, 0, 0), (3, 1, 0)], degree=3)
        s.add_brep_cylinder(1.0, 2.0)
        _, report = scene_to_drawing(s)
        assert [item for item in report.dropped if "depth" not in item] == []


def test_brep_and_nurbs_surface_get_an_outline_and_say_how_it_was_made():
    s = SGEODocument.new("S", unit="m")
    s.add_brep_box(width=2.0, depth=3.0, height=4.0)
    s.add_nurbs_surface([[(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 1, 0), (1, 1, 0), (2, 1, 0)], [(0, 2, 0), (1, 2, 0), (2, 2, 0)]],
                        degree_u=2, degree_v=2)
    drawing, report = scene_to_drawing(s, view="plan")
    outlines = [e["geometry"]["points"] for e in _entities(drawing, "polyline")]
    assert len(outlines) == 2 and all(len(p) == 4 for p in outlines)
    areas = sorted(abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(p, p[1:] + p[:1]))) / 2 for p in outlines)
    assert areas == pytest.approx([4.0, 6.0], rel=1e-9)            # the 2 x 2 sheet and the 2 x 3 box footprint
    assert any("NURBS surface/B-rep" in a and "convex hull" in a for a in report.approximations)
    with pytest.raises(UnsupportedFeatureError):
        scene_to_drawing(s, policy="strict")
    front, _ = scene_to_drawing(s, view="front")
    box = max(_entities(front, "polyline"), key=lambda e: len(e["geometry"]["points"]))["geometry"]["points"]
    xs, ys = [p[0] for p in box], [p[1] for p in box]
    assert (max(xs) - min(xs), max(ys) - min(ys)) == pytest.approx((2.0, 4.0))

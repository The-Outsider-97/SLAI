"""SDRW <-> SGEO: what survives a 2D->3D lift and a 3D->2D projection, and what the report admits to losing."""
from __future__ import annotations

import math

import pytest

from src.utils.sdrw import SDRWDocument
from src.utils.sgeo import SGEODocument
from src.utils.spatial_formats.adapters.slai_dimension import VIEWS, drawing_to_scene, scene_to_drawing
from src.utils.spatial_formats.common.errors import UnsupportedFeatureError, ValidationError


def _drawing(unit="mm"):
    d = SDRWDocument.new("Plan", unit=unit)
    d.add_point((1, 2))
    d.add_line((0, 0), (5, 0))
    d.add_polyline([(0, 0), (4, 0), (4, 3)], closed=True)
    d.add_circle((1, 1), 2)
    d.add_arc((0, 0), 3, 0, 1.5)
    d.add_text((0, 0), "label", 2.5)
    d.add_hatch([[(0, 0), (4, 0), (4, 3)]])
    return d


def _kinds(document, key):
    return [item["kind"] if "kind" in item else item["geometry"]["kind"] for item in document.as_dict()[key]]


def test_drawing_to_scene(subtests):
    with subtests.test("lift keeps points and lines exactly and reports the rest"):
        scene, report = drawing_to_scene(_drawing(), elevation=2.0)
        objects = {o["geometry"]["kind"]: o["geometry"] for o in scene.as_dict()["objects"] if o["geometry"]}
        assert objects["point"]["position"] == [1.0, 2.0, 2.0]
        segments = [o["geometry"] for o in scene.as_dict()["objects"] if o["geometry"] and o["geometry"]["kind"] == "segment"]
        assert {"kind": "segment", "start": [0.0, 0.0, 2.0], "end": [5.0, 0.0, 2.0]} in segments
        assert report.accuracy_class == "approximate"
        assert any("hatch" in item for item in report.dropped) and not any("text" in item for item in report.dropped)
        assert any("circle" in item for item in report.approximations) and any("arc" in item for item in report.approximations)
        assert any("z = 2" in item for item in report.assumptions)
    with subtests.test("an exact drawing reports exact"):
        d = SDRWDocument.new("Exact", unit="mm")
        d.add_point((1, 1))
        d.add_line((0, 0), (1, 1))
        _, report = drawing_to_scene(d)
        assert report.accuracy_class == "exact" and not report.dropped and not report.approximations
    with subtests.test("every source entity is mapped and carries provenance"):
        d = _drawing()
        scene, report = drawing_to_scene(d)
        ids = {e["id"] for e in d.as_dict()["entities"]}
        hatch_id = next(e["id"] for e in d.as_dict()["entities"] if e["kind"] == "hatch")
        assert set(report.object_mapping) == ids - {hatch_id}              # only the dropped entity is unmapped (text is carried as a node)
        objects = {o["id"]: o for o in scene.as_dict()["objects"]}
        for entity_id, built in report.object_mapping.items():
            for object_id in built.split(","):
                meta = objects[object_id]["metadata"]
                assert meta["slai.source_entity"] == entity_id and meta["slai.source_document"] == d.document_id
                assert meta["slai.source_format"] == "slai.sdrw"
    with subtests.test("strict policy refuses before building anything"):
        with pytest.raises(UnsupportedFeatureError):
            drawing_to_scene(_drawing(), policy="strict")
        with pytest.raises(UnsupportedFeatureError):
            drawing_to_scene(_drawing(), policy="allow_approximation")      # the hatch would be discarded
        plain = SDRWDocument.new("P", unit="mm")
        plain.add_line((0, 0), (1, 0))
        drawing_to_scene(plain, policy="strict")                            # nothing lost, so strict is satisfied
    with subtests.test("unit conversion is applied and declared"):
        d = SDRWDocument.new("U", unit="mm")
        d.add_line((0, 0), (1000, 0))
        scene, _ = drawing_to_scene(d, unit="m")
        assert scene.unit == "m"
        segment = next(o["geometry"] for o in scene.as_dict()["objects"] if o["geometry"]["kind"] == "segment")
        assert segment["end"][0] == pytest.approx(1.0)
    with subtests.test("extrusion makes solids only where it can and says so"):
        scene, report = drawing_to_scene(_drawing(), extrude=10.0)
        kinds = [o["geometry"]["kind"] for o in scene.as_dict()["objects"] if o["geometry"]]
        assert "mesh" in kinds and "cylinder" in kinds
        cylinder = next(o["geometry"] for o in scene.as_dict()["objects"] if o["geometry"]["kind"] == "cylinder")
        assert cylinder["height"] == 10.0 and cylinder["center"][2] == pytest.approx(5.0)
        assert not any("circle(s) approximated" in a for a in report.approximations)         # circles became true cylinders
        assert any("extrusion height" in a for a in report.assumptions)

        concave = SDRWDocument.new("C", unit="mm")
        concave.add_polyline([(0, 0), (4, 0), (4, 4), (2, 1), (0, 4)], closed=True)
        scene2, report2 = drawing_to_scene(concave, extrude=3.0)
        assert all(o["geometry"]["kind"] == "segment" for o in scene2.as_dict()["objects"] if o["geometry"])
        assert any("not extruded" in a for a in report2.approximations)
    with subtests.test("bad arguments are rejected"):
        for kwargs in ({"extrude": 0}, {"extrude": -1}, {"elevation": float("nan")}, {"arc_segments": 2}, {"arc_segments": 10 ** 6}):
            with pytest.raises(ValidationError):
                drawing_to_scene(_drawing(), **kwargs)
        with pytest.raises(ValidationError):
            scene_to_drawing(SGEODocument.new("S"), view="top")
    with subtests.test("round trip plan projection recovers points and lines"):
        d = SDRWDocument.new("RT", unit="mm")
        d.add_point((1, 2))
        d.add_line((0, 0), (5, 3))
        scene, _ = drawing_to_scene(d, elevation=7.0)
        back, report = scene_to_drawing(scene, view="plan")
        entities = back.as_dict()["entities"]
        assert {e["kind"] for e in entities} == {"point", "line"}
        assert next(e for e in entities if e["kind"] == "point")["geometry"]["position"] == [1.0, 2.0]
        assert next(e for e in entities if e["kind"] == "line")["geometry"] == {"start": [0.0, 0.0], "end": [5.0, 3.0]}
        assert report.accuracy_class == "projection" and any("depth" in item for item in report.dropped)
        assert not report.approximations


def _solid_scene():
    s = SGEODocument.new("S", unit="m")
    s.add_box(width=2, depth=1, height=3, position=(5, 5, 1.5))
    s.add_sphere(1.0, center=(0, 0, 5))
    s.add_cylinder(0.5, 2.0, center=(3, 3, 1))
    s.add_mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)])
    return s


def test_scene_to_drawing(subtests):
    with subtests.test("views keep the right axes"):
        scene = _solid_scene()
        plan, _ = scene_to_drawing(scene, view="plan")
        front, _ = scene_to_drawing(scene, view="front")
        side, _ = scene_to_drawing(scene, view="side")
        box = lambda doc: next(e["geometry"]["points"] for e in doc.as_dict()["entities"] if e["kind"] == "polyline")
        xs = lambda pts, i: sorted({p[i] for p in pts})
        assert xs(box(plan), 0) == [4.0, 6.0] and xs(box(plan), 1) == [4.5, 5.5]       # x, y of a 2 x 1 footprint at (5, 5)
        assert xs(box(front), 0) == [4.0, 6.0] and xs(box(front), 1) == [0.0, 3.0]     # x, z
        assert xs(box(side), 0) == [4.5, 5.5] and xs(box(side), 1) == [0.0, 3.0]       # y, z
        assert set(VIEWS) == {"plan", "front", "side"}
    with subtests.test("spheres and axis aligned cylinders project to true circles"):
        plan, report = scene_to_drawing(_solid_scene(), view="plan")
        circles = [e["geometry"] for e in plan.as_dict()["entities"] if e["kind"] == "circle"]
        assert {"center": [0.0, 0.0], "radius": 1.0} in circles
        assert {"center": [3.0, 3.0], "radius": 0.5} in circles
        assert not any("cylinder" in a for a in report.approximations)
    with subtests.test("mesh outline and side on cylinder are declared approximations"):
        _, report = scene_to_drawing(_solid_scene(), view="front")
        assert any("convex hull" in a for a in report.approximations)
        assert any("cylinder" in a for a in report.approximations)
    with subtests.test("parent transforms are applied before projecting"):
        s = SGEODocument.new("S", unit="m")
        group = s.add_group("g", position=(10, 0, 0))
        s.add_point((1, 1, 1), parent=group)
        drawing, _ = scene_to_drawing(s, view="plan")
        assert drawing.as_dict()["entities"][0]["geometry"]["position"] == [11.0, 1.0]
    with subtests.test("unsupported objects and scene features are listed as dropped"):
        s = SGEODocument.new("S", unit="m")
        s.add_point((0, 0, 0))
        s.add_material("steel")
        drawing, report = scene_to_drawing(s)
        assert any("materials" in item for item in report.dropped)
        assert len(drawing.as_dict()["entities"]) == 1
        with pytest.raises(UnsupportedFeatureError):
            scene_to_drawing(s, policy="strict")
    with subtests.test("provenance ties projected entities to their source objects"):
        s = _solid_scene()
        drawing, report = scene_to_drawing(s, view="front")
        entities = {e["id"]: e for e in drawing.as_dict()["entities"]}
        for object_id, entity_id in report.object_mapping.items():
            meta = entities[entity_id]["metadata"]
            assert meta["slai.source_object"] == object_id and meta["slai.projection"] == "front"
            assert meta["slai.source_document"] == s.document_id


def test_new(subtests):
    with subtests.test("rotated box outline is the rotated footprint"):
        s = SGEODocument.new("S", unit="m")
        s.add_box(width=2, depth=2, height=1, transform=(math.cos(math.pi / 4), -math.sin(math.pi / 4), 0, 0,
                                                        math.sin(math.pi / 4), math.cos(math.pi / 4), 0, 0, 0, 0, 1, 0, 0, 0, 0, 1))
        drawing, _ = scene_to_drawing(s)
        pts = next(e["geometry"]["points"] for e in drawing.as_dict()["entities"] if e["kind"] == "polyline")
        assert max(abs(p[0]) for p in pts) == pytest.approx(math.sqrt(2), abs=1e-9)
        assert len(pts) == 4
    with subtests.test("block definitions and inserts are reported as dropped"):
        unused = SDRWDocument.new("B", unit="mm")
        unused.add_line((0, 0), (1, 0))
        unused.define_block("B1", [{"kind": "line", "geometry": {"start": [0, 0], "end": [1, 1]}}])
        _, report = drawing_to_scene(unused)
        assert any("block definition" in item for item in report.dropped)
        used = SDRWDocument.new("B2", unit="mm")
        used.define_block("B1", [{"kind": "line", "geometry": {"start": [0, 0], "end": [1, 1]}}])
        used.add_insert("B1", (5, 5))
        _, report = drawing_to_scene(used)
        assert any("insert" in item for item in report.dropped)


def test_results_validate_as_native_documents(tmp_path):
    scene, _ = drawing_to_scene(_drawing(), extrude=5.0)
    scene.validate()
    scene.save(tmp_path / "lift.sgeo")
    drawing, _ = scene_to_drawing(_solid_scene())
    drawing.validate()
    drawing.save(tmp_path / "proj.sdrw")

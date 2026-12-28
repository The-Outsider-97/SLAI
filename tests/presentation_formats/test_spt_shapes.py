"""Parametric shapes: the gallery's presets give native, valid, editable outlines that every renderer and export already understands."""
import io
import itertools
import uuid
import zipfile

import pytest

from src.utils.presentation_formats import spt_shapes as shapes
from src.utils.presentation_formats.utils.spt_errors import ConflictError, ValidationError
from src.utils.spt import SPTDocument

BOUNDS = {"x": 60, "y": 60, "width": 240, "height": 140}


def deck():
    doc = SPTDocument.new("Shapes")
    return doc, doc.query_slides()[0]["id"]


def put(doc, slide, kind, bounds=BOUNDS, **extra):
    eid = str(uuid.uuid4())
    doc.apply([{"op": "insert_shape", "slide_id": slide, "element_id": eid, "kind": kind, "bounds": dict(bounds), **extra}])
    return eid


def element(doc, slide, eid):
    return next(e for e in doc.slide_details(slide)["elements"] if e["id"] == eid)


def test_outline_shape(subtests):
    with subtests.test("every preset is valid at the edges of every parameter on frames of any shape"):
        count = 0
        for name, spec in shapes.CATALOG.items():
            if spec["build"] is None:
                continue
            axes = [[p["min"], p["default"], p["max"]] for p in spec["params"].values()]
            for values in itertools.product(*axes):
                params = dict(zip(spec["params"], values))
                for w, h in ((100, 100), (400, 60), (60, 400), (30, 30), (2000, 40)):
                    geometries = shapes.outline(name, params, w, h)          # checked_geometry runs on every outline
                    assert geometries and all(2 <= len(g["vertices"]) <= 64 for g in geometries), name
                    count += 1
        assert count > 500
    with subtests.test("a parametric geometry can be a keyframe between two looks of the same shape"):
        doc, slide = deck()
        eid = put(doc, slide, "star", params={"points": 5, "inner": 0.2})
        a = element(doc, slide, eid)["payload"]["geometry"]
        b = shapes.outline("star", {"points": 5, "inner": 0.8}, 240, 140)[0]
        track = {"id": str(uuid.uuid4()), "target_id": eid, "property": "geometry", "effect": "keyframe", "order": 0, "easing": "linear",
                 "duration": 2.0, "delay": 0.0, "trigger": "absolute", "keyframes": [{"offset": 0, "value": a}, {"offset": 1, "value": b}]}
        doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": [track]}])
        middle = next(c for c in doc.compile_slide(slide, time_seconds=1.0)["commands"] if c["id"] == eid)["geometry"]
        assert middle["vertices"][1]["x"] != a["vertices"][1]["x"] and len(middle["vertices"]) == 10


def test_the_gallery_is_searchable_by_category_keyword_and_has_thumbnails():
    gallery = shapes.listing()
    names = {s["id"] for s in gallery["shapes"]}
    for wanted in ("rectangle", "rounded-rectangle", "ellipse", "triangle", "diamond", "pentagon", "hexagon", "star", "arrow-right",
                   "cross", "chevron", "parallelogram", "trapezoid", "ring", "line", "arc", "speech-bubble", "cloud",
                   "resistor", "ground", "flowchart-decision", "check-mark"):
        assert wanted in names
    assert set(s["category"] for s in gallery["shapes"]) == set(gallery["categories"])
    assert all(s["thumb"] and s["label"] and s["description"] for s in gallery["shapes"])
    assert any("circuit" in s["keywords"] for s in gallery["shapes"])


def test_inserting_a_preset_gives_a_native_outline_a_name_and_an_accessible_description():
    doc, slide = deck()
    eid = put(doc, slide, "star")
    item = element(doc, slide, eid)
    assert item["payload"]["shape"] == "star" and item["payload"]["params"] == {"points": 5, "inner": 0.4}
    assert len(item["payload"]["geometry"]["vertices"]) == 10
    assert item["name"] == "Star" and item["accessibility"] == {"role": "image", "alt_text": "Star"}
    ring = element(doc, slide, put(doc, slide, "ring"))
    assert len(ring["payload"]["contours"]) == 1                        # the hole
    line = element(doc, slide, put(doc, slide, "line"))
    assert line["style"]["fill"] == "none" and line["payload"]["geometry"]["closed"] is False
    native = element(doc, slide, put(doc, slide, "rectangle"))
    assert "geometry" not in native["payload"] and native["payload"]["shape"] == "rectangle"


def test_parameters_are_checked_and_changing_one_is_one_undo_step():
    doc, slide = deck()
    eid = put(doc, slide, "star", params={"points": 6})
    assert element(doc, slide, eid)["payload"]["params"]["points"] == 6
    for bad in ({"points": 2}, {"points": 5.5}, {"inner": 2}, {"nope": 1}, {"inner": True}, {"inner": float("nan")}):
        with pytest.raises(ValidationError):
            doc.apply([{"op": "set_shape_params", "element_id": eid, "params": bad}])
    before = element(doc, slide, eid)["payload"]
    revision = doc.revision
    doc.apply([{"op": "set_shape_params", "element_id": eid, "params": {"inner": 0.7}}])
    assert doc.revision == revision + 1
    item = element(doc, slide, eid)
    assert item["payload"]["params"] == {"points": 6, "inner": 0.7} and item["payload"]["geometry"] != before["geometry"]
    doc.undo()
    assert element(doc, slide, eid)["payload"] == before


def test_apply(subtests):
    with subtests.test("changing the shape keeps the text and the parameters it shares"):
        doc, slide = deck()
        eid = put(doc, slide, "arrow-right", text="Next", params={"shaft": 0.3})
        doc.apply([{"op": "set_shape_params", "element_id": eid, "shape": "arrow-left"}])
        item = element(doc, slide, eid)
        assert item["payload"]["shape"] == "arrow-left" and item["payload"]["params"]["shaft"] == 0.3
        assert item["payload"]["paragraphs"][0]["runs"][0]["text"] == "Next"
        doc.apply([{"op": "set_shape_params", "element_id": eid, "shape": "star"}])
        assert element(doc, slide, eid)["payload"]["params"] == {"points": 5, "inner": 0.4}      # nothing in common: the star's own defaults
        doc.apply([{"op": "set_shape_params", "element_id": eid, "shape": "arrow-right"}])
        assert element(doc, slide, eid)["payload"]["params"] == {"shaft": 0.5, "head": 0.45}
    with subtests.test("resizing keeps corners round and editing a vertex makes the outline the persons own"):
        doc, slide = deck()
        eid = put(doc, slide, "rounded-rectangle", {"x": 0, "y": 0, "width": 100, "height": 100})
        square = element(doc, slide, eid)["payload"]["geometry"]
        doc.apply([{"op": "update_element", "element_id": eid, "updates": {"bounds": {"x": 0, "y": 0, "width": 400, "height": 100}}}])
        wide = element(doc, slide, eid)["payload"]
        assert wide["geometry"] != square and wide["params"]["radius"] == 0.2
        assert abs(wide["geometry"]["vertices"][0]["x"] * 400 - 20) < 0.5          # a 20-point corner on a 400-point frame
        edited = dict(wide["geometry"], vertices=[dict(v, x=min(1, v["x"] + 0.01)) if i == 1 else v for i, v in enumerate(wide["geometry"]["vertices"])])
        doc.apply([{"op": "update_element", "element_id": eid, "updates": {"payload": dict(wide, geometry=edited)}}])
        owned = element(doc, slide, eid)["payload"]
        assert "params" not in owned and owned["shape"] == "custom" and owned["geometry"] == edited
        with pytest.raises(ValidationError):
            doc.apply([{"op": "set_shape_params", "element_id": eid, "params": {"radius": 0.3}}])
    with subtests.test("convert to editable outline keeps the picture and drops the parameters"):
        doc, slide = deck()
        star = put(doc, slide, "star")
        before = element(doc, slide, star)["payload"]["geometry"]
        doc.apply([{"op": "convert_shape_to_outline", "element_id": star}])
        after = element(doc, slide, star)["payload"]
        assert after["geometry"] == before and "params" not in after and after["shape"] == "custom"
        for native in ("rectangle", "ellipse", "triangle"):                       # plain shapes get an outline of the same picture
            eid = put(doc, slide, native)
            doc.apply([{"op": "convert_shape_to_outline", "element_id": eid}])
            assert element(doc, slide, eid)["payload"]["geometry"]["closed"] is True
    with subtests.test("a shape can be kept and inserted again as a custom outline"):
        doc, slide = deck()
        star = put(doc, slide, "star")
        item = element(doc, slide, star)
        outline = {"geometry": item["payload"]["geometry"], "contours": []}
        eid = str(uuid.uuid4())
        doc.apply([{"op": "insert_shape", "slide_id": slide, "element_id": eid, "outline": outline, "name": "My star", "bounds": BOUNDS}])
        mine = element(doc, slide, eid)
        assert mine["payload"]["shape"] == "custom" and "params" not in mine["payload"] and mine["name"] == "My star"
        assert mine["payload"]["geometry"] == item["payload"]["geometry"]
    with subtests.test("locked shapes and other kinds are refused"):
        doc, slide = deck()
        eid = put(doc, slide, "star")
        doc.apply([{"op": "update_element", "element_id": eid, "updates": {"locked": True}}])
        with pytest.raises(ConflictError):
            doc.apply([{"op": "set_shape_params", "element_id": eid, "params": {"points": 7}}])
        box = doc.add_table(slide, [["a"]], BOUNDS, alt_text="t")
        with pytest.raises(ValidationError):
            doc.apply([{"op": "convert_shape_to_outline", "element_id": box}])
        with pytest.raises(ValidationError):
            doc.apply([{"op": "insert_shape", "slide_id": slide, "kind": "dodecahedron", "bounds": BOUNDS}])


def test_handles_report_where_to_grab_and_dragging_them_reproduces_the_parameter():
    doc, slide = deck()
    for kind in ("rounded-rectangle", "star", "arrow-right", "arrow-up", "chevron", "parallelogram", "trapezoid", "cross", "ring", "speech-bubble", "isosceles-triangle"):
        eid = put(doc, slide, kind)
        item = element(doc, slide, eid)
        found = shapes.handles(item)
        assert found, kind
        for handle in found:
            for m in handle["maps"]:
                coordinate = handle[m["axis"]]
                assert m["origin"] + m["scale"] * coordinate == pytest.approx(item["payload"]["params"][m["param"]], abs=1e-6), (kind, m)
                assert 0 <= handle["x"] <= 1 and 0 <= handle["y"] <= 1
    assert shapes.handles(element(doc, slide, put(doc, slide, "heart"))) == []         # numeric controls only


def test_presets_save_reopen_and_keep_their_parameters():
    doc, slide = deck()
    eid = put(doc, slide, "cloud", params={"bumps": 11})
    again = SPTDocument.from_bytes(doc.dumps())
    assert element(again, slide, eid)["payload"]["params"]["bumps"] == 11
    assert element(again, slide, eid)["payload"]["geometry"] == element(doc, slide, eid)["payload"]["geometry"]


def test_a_preset_morphs_into_another_and_both_stay_editable():
    doc, slide = deck()
    one, two = put(doc, slide, "star"), put(doc, slide, "hexagon", {"x": 400, "y": 80, "width": 200, "height": 200})
    doc.add_morph(slide, one, two, delay=1.0, duration=1.0)
    frame = doc.compile_slide(slide, time_seconds=1.5)
    assert any(c["id"] in {one, two} for c in frame["commands"])
    assert element(doc, slide, one)["payload"]["params"]["points"] == 5


def test_exports_draw_the_real_outline_including_holes_and_strokes():
    doc, slide = deck()
    ring = put(doc, slide, "ring")
    put(doc, slide, "ground")
    svg = doc.to_svg(slide)[0].decode()
    assert svg.count("<path") >= 2 and 'fill-rule="evenodd"' in svg
    raw, report = doc.to_pptx()
    xml = zipfile.ZipFile(io.BytesIO(raw)).read("ppt/slides/slide1.xml").decode()
    assert xml.count("<a:custGeom>") == 2
    ring_geometry = xml.split('name="Ring"')[1].split("</a:custGeom>")[0]
    assert ring_geometry.count("<a:path ") == 1 and ring_geometry.count("<a:close/>") == 2     # two closed contours in one path cut the hole
    assert "drawn as a rectangle" not in str(report) and "Only the main outline" not in str(report)

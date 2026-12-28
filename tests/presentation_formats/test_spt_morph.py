"""Exercise native object morphs through the public authoring, packaging and show APIs."""

import io
import json
from math import cos, pi, sin
from zipfile import ZipFile

import pytest

from src.utils.sdrw import SDRWDocument
from src.utils.spt import ConflictError, SPTDocument, SPTError
from src.utils.presentation_formats.spt_morph import handles
from src.utils.presentation_formats.spt_morph_geometry import (
    Outline,
    align,
    area,
    intermediate,
    outlines,
    plan,
)
from src.utils.presentation_formats.spt_morph_routes import correspond
from src.utils.presentation_formats.spt_morph_spec import validate_options

BOX = dict(x=90, y=100, width=220, height=200)
END = dict(x=530, y=180, width=180, height=160)


def pair():
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    a = doc.add_shape(slide, BOX, style={"fill": "#ee7400"})
    b = doc.add_shape(slide, END, shape="ellipse", style={"fill": "#0066ee"})
    return doc, slide, a, b


def update(doc, eid, **props):
    doc.apply([dict(op="update_element", element_id=eid, updates=props)])


def at(doc, slide, t, **kw):
    return doc.compile_slide(slide, time_seconds=t, **kw)["commands"]


def route(doc, slide, links=(), **kw):
    doc.apply(
        [
            dict(
                op="set_transition",
                slide_id=slide,
                transition={
                    "kind": "morph",
                    "duration": 2,
                    "morph": {"links": [{"from": a, "to": b} for a, b in links], **kw},
                },
            )
        ]
    )


def contour(coords, closed=True):
    return {"closed": closed, "vertices": [dict(id=str(i), x=x, y=y) for i, (x, y) in enumerate(coords)]}


def test_endpoint_identity_seek_repeat_clicks_and_concurrent_property():
    doc, s, a, b = pair()
    original = at(doc, s, 0)
    doc.add_morph(s, a, b, delay=0.5, duration=2, repeat=2, trigger="on-click", easing="linear")
    raw = doc.dumps()
    clicks = [{"kind": "click", "time": 1}]
    assert at(doc, s, 30) == [original[0]]
    assert at(doc, s, 1.5, event_history=clicks) == [original[0]]
    assert at(doc, s, 5.5, event_history=clicks) == [original[1]]
    mid = at(doc, s, 2.5, event_history=clicks)
    assert mid == at(doc, s, 4.5, event_history=clicks)
    assert len(mid) == 1 and mid[0]["morph"]["mode"] == "geometry"
    assert mid[0]["bounds"] == dict(x=310, y=140, width=200, height=180)
    assert mid[0]["style"]["fill"] not in ("#ee7400", "#0066ee")
    assert doc.dumps() == raw and at(doc, s, 2, authored=True) == original
    assert at(doc, s, 2, event_history=clicks, reduced_motion=True) == [original[1]]
    doc.apply(
        [
            dict(
                op="add_animation",
                slide_id=s,
                track=dict(
                    property="x",
                    target_id=a,
                    order=1,
                    duration=5,
                    keyframes=[dict(offset=0, value=90), dict(offset=1, value=190)],
                ),
            )
        ]
    )
    assert at(doc, s, 2.5, event_history=clicks)[0]["bounds"]["x"] == 335


def test_outlines(subtests):
    with subtests.test("geometric continuity area and exact input corners"):
        doc, s, *_ = pair()
        a, b = [outlines(c, 96) for c in at(doc, s, 0)]
        matched = plan(a, b, {})[0]
        assert set(a[0].points) <= {x for _, x, y in matched[0]}
        areas = [abs(area(intermediate(matched, i / 60, "linear"))) for i in range(61)]
        assert areas[0] == pytest.approx(1)
        assert areas[-1] == pytest.approx(pi / 4, abs=0.001)
        assert max(abs(p - q) for p, q in zip(areas, areas[1:])) < 0.01
        reversed_square = Outline([1 + 1j, 1, 0j, 1j])
        assert all(abs(p - q) < 1e-8 for _, p, q in align(a[0], reversed_square, [], False, []))
    with subtests.test("mixed kerning accents words and groups"):
        doc, s, a, b = pair()
        t = doc.add_text(
            s, "É O", BOX, style={"font_size": 76, "align": "center", "line_spacing": 1.3, "italic": True}
        )
        items = at(doc, s, 0)
        glyphs = outlines(items[-1], 48)
        assert {g.word for g in glyphs} == {0, 1}
        assert any(g.hole for g in glyphs)
        update(doc, t, payload={"paragraphs": [{"runs": [{"text": "E\u0301 O"}]}]})
        assert handles(at(doc, s, 0)[-1], 48) == handles(items[-1], 48)


@pytest.mark.parametrize("kind", ["linear", "smooth", "preserve"])
def test_triangle_to_star_and_manual_guidance(kind):
    doc, s, a, b = pair()
    update(doc, a, payload={"shape": "triangle"})
    star = contour(
        [
            (
                0.5 + sin(i * pi / 5) * (0.5 if i % 2 == 0 else 0.24),
                0.5 - cos(i * pi / 5) * (0.5 if i % 2 == 0 else 0.24),
            )
            for i in range(10)
        ]
    )
    update(doc, b, payload={"geometry": star})
    doc.add_morph(
        s,
        a,
        b,
        options={
            "geometry": kind,
            "mode": "manual",
            "anchors": [[0, 0, 0, 0]],
            "poses": [[0, 0, 0.5, 0, 0.035]],
            "path": [0, -80],
            "pivot": [0.5, 0.5],
        },
    )
    (c,) = at(doc, s, 0.5)
    assert c["morph"]["d"].startswith("M100.000,6.300")
    assert c["bounds"]["y"] == 100
    assert len(c["morph"]["d"].split()) >= 10


@pytest.mark.parametrize("closed,controls", [(False, 1), (False, 2), (True, 1), (True, 2)])
def test_bezier_open_or_closed(closed, controls):
    doc, s, a, b = pair()
    left = contour([(0, 0.1), (1, 0.1), (1, 0.9), (0, 0.9)] if closed else [(0, 0.1), (1, 0.1)], closed)
    right = contour([(0, 0.1), (1, 0.1), (0.85, 1), (0.2, 0.8)] if closed else [(0, 0.1), (1, 0.1)], closed)
    right["vertices"][1].update(cx=0.3, cy=-0.4)
    if controls == 2:
        right["vertices"][1].update(dx=0.7, dy=0.3)
    for eid, g in ((a, left), (b, right)):
        update(doc, eid, payload={"geometry": g})
    doc.add_morph(s, a, b)
    (cmd,) = at(doc, s, 0.5)
    assert len(cmd["morph"]["d"].split()) > 6
    assert cmd["morph"]["d"].endswith("Z") == closed


def test_add_morph(subtests):
    with subtests.test("compound path hole to solid and svg"):
        doc, s, a, b = pair()
        outside = contour([(0, 0), (1, 0), (1, 1), (0, 1)])
        hole = contour([(0.3, 0.3), (0.3, 0.7), (0.7, 0.7), (0.7, 0.3)])
        update(doc, a, payload={"geometry": outside, "contours": [hole]})
        doc.add_morph(s, a, b)
        (cmd,) = at(doc, s, 0.5)
        assert cmd["morph"]["d"].count("M") == 2
        svg, _ = doc.to_svg(s)
        assert 'fill-rule="evenodd"' in str(svg)
        assert at(doc, s, 1)[0]["id"] == b
    with subtests.test("missing font stale anchors and shape labels are reported"):
        doc, s, a, b = pair()
        text = doc.add_text(s, "Hello", BOX, style={"font_family": "Missing SPT Face 923"})
        doc.add_morph(s, text, b)
        assert {c["morph"]["mode"] for c in at(doc, s, 0.5) if "morph" in c} == {"crossfade"}
        doc.undo()
        doc.add_morph(s, a, b, options={"mode": "guided", "anchors": [[7, 0, 0, 0]]})
        assert "stale" in next(c for c in at(doc, s, 0.5) if "morph" in c)["morph"]["reason"]
        doc.undo()
        update(doc, a, payload={"shape": "rectangle", "paragraphs": [{"runs": [{"text": "Label"}]}]})
        doc.add_morph(s, a, b)
        assert next(c for c in at(doc, s, 0.5) if "morph" in c)["morph"]["mode"] == "hybrid"
    with subtests.test("sdrw original preserved"):
        doc, s, a, b = pair()
        drawing = SDRWDocument.new("Roof", unit="mm")
        drawing.add_polyline([(0, 0), (60, 110), (145, 0)], closed=True)
        raw = drawing.dumps()
        v = doc.add_native_embed(s, "sdrw", raw, BOX, alt_text="Roof")
        doc.add_morph(s, v, b)
        assert next(c for c in at(doc, s, 0.5) if c["id"] == v)["morph"]["mode"] == "geometry"
        with ZipFile(io.BytesIO(doc.dumps())) as archive:
            assert raw in [archive.read(i) for i in archive.namelist() if i.startswith("assets/")]
    with subtests.test("pointed letter and triangle have a valid phase"):
        doc, s, a, b = pair()
        update(doc, a, payload={"shape": "triangle"})
        t = doc.add_text(s, "A", END, style={"font_size": 130})
        doc.add_morph(s, a, t)
        for i in range(1, 60):
            assert [c["morph"]["mode"] for c in at(doc, s, i / 60) if "morph" in c] == ["geometry"]
    with subtests.test("open to closed and visibility controls"):
        doc, s, a, b = pair()
        update(doc, a, payload={"geometry": contour([(0, 0), (1, 0)], False)})
        doc.add_morph(s, a, b, options={"show_before": True, "keep_after": True})
        assert [c["id"] for c in at(doc, s, 0)] == [a, b]
        assert [c["id"] for c in at(doc, s, 1)] == [a, b]
        mid = at(doc, s, 0.5)
        assert len(mid) == 1 and mid[0]["morph"]["mode"] == "geometry"
    with subtests.test("multiple same slide pairs and sequential delay"):
        doc, s, a, b = pair()
        c = doc.add_shape(s, END, shape="triangle")
        d = doc.add_shape(s, BOX)
        doc.add_morph(s, a, b, trigger="absolute")
        doc.add_morph(s, c, d, trigger="with-previous")
        assert [cmd["id"] for cmd in at(doc, s, 0)] == [a, c]
        assert len([cmd for cmd in at(doc, s, 0.5) if "morph" in cmd]) == 2
        assert [cmd["id"] for cmd in at(doc, s, 1)] == [b, d]
        with pytest.raises(SPTError):
            doc.add_morph(s, a, d)


@pytest.mark.parametrize("mode", ["whole", "word", "character", "custom"])
def test_glyphs_round_trip_and_editability(mode):
    doc, s, a, b = pair()
    t = doc.add_text(s, "O", BOX, style={"font_size": 130, "bold": True})
    v = doc.add_text(s, "A", END, style={"font_size": 110})
    w = doc.add_text(s, "A B", BOX, style={"font_size": 100, "letter_spacing": 1})
    for x, y in ((t, b), (b, v), (v, w)):
        doc.add_morph(s, x, y, options={"text": mode})
    rec = SPTDocument.from_bytes(doc.dumps())
    initial = at(rec, s, 0, authored=True)
    assert len(handles(initial[2], 48)) == 2
    for time in (0.5, 1.5, 2.5):
        c = next(c for c in at(rec, s, time) if "morph" in c)
        assert c["morph"]["mode"] == "geometry"
        assert c["morph"]["d"].count("M") >= 2
    assert at(rec, s, 2)[-1] == initial[3]
    assert at(rec, s, 3)[-1] == initial[4]
    update(rec, w, payload={"paragraphs": [{"runs": [{"text": "É"}]}]})
    assert at(rec, s, 3)[-1]["payload"]["paragraphs"][0]["runs"][0]["text"] == "É"


def test_chains_duplicates_and_partial_clipboard():
    doc, s, a, b = pair()
    c = doc.add_shape(s, BOX, shape="triangle")
    doc.add_morph(s, a, b)
    doc.add_morph(s, b, c)
    assert [[v["id"] for v in at(doc, s, t)] for t in (0, 1, 2)] == [[a], [b], [c]]
    with pytest.raises(SPTError):
        doc.add_morph(s, c, a)
    doc.apply([{"op": "duplicate_slide", "slide_id": s}])
    target = doc.query_slides()[-1]["id"]
    clone = doc.slide_details(target)
    assert set(clone["object_ids"]).isdisjoint((a, b, c))
    assert clone["timeline"]["tracks"][0]["morph"]["to"] == clone["object_ids"][1]
    assert [v["lineage"] for v in clone["elements"]] == [a, b, c]
    other = doc.add_slide()
    doc.paste(doc.copy(s, [a]), slide_id=other)
    assert not doc.slide_details(other)["timeline"]["tracks"]
    doc.paste(doc.copy(s, [b, c]), slide_id=other)
    items = doc.slide_details(other)
    assert items["timeline"]["tracks"][0]["morph"]["to"] == items["object_ids"][-1]
    doc.apply([{"op": "remove_element", "element_id": b}])
    assert not doc.slide_details(s)["timeline"]["tracks"]
    doc.undo()
    assert len(doc.slide_details(s)["timeline"]["tracks"]) == 2
    doc.redo()
    assert not doc.slide_details(s)["timeline"]["tracks"]


def test_two_pairs_cross_slide_links_override_lineage_and_cleanup():
    doc, s, a, b = pair()
    doc.apply([{"op": "duplicate_slide", "slide_id": s}])
    target = doc.query_slides()[-1]["id"]
    c, d = doc.slide_details(target)["object_ids"]
    route(doc, target)
    auto = doc.compile_transition(s, target, 0.5)
    assert [p["by"] for p in auto["morph_route"]["pairs"]] == ["lineage"] * 2
    route(doc, target, [(a, d), (b, c)])
    result = doc.compile_transition(s, target, 0.5)
    assert len(result["commands"]) == 2 and all("morph" in c for c in result["commands"])
    assert [p["to"] for p in result["morph_route"]["pairs"]] == [d, c]
    with pytest.raises(SPTError):
        route(doc, target, [(a, c), (b, c)])
    with pytest.raises(SPTError):
        route(doc, target, [(c, d)])
    doc.apply([{"op": "remove_element", "element_id": d}])
    assert len(doc.slide_details(target)["transition"]["morph"]["links"]) == 1
    doc.apply([{"op": "remove_slide", "slide_id": s}])
    assert not doc.slide_details(target)["transition"]["morph"]["links"]


def test_hidden_branch_pause_back_repeat_and_stale_show():
    doc, s, a, b = pair()
    hidden = doc.add_slide()
    t = doc.add_shape(hidden, BOX, shape="triangle")
    doc.apply(
        [
            {"op": "update_slide", "slide_id": hidden, "updates": {"hidden": True}},
            {"op": "set_slide_link", "element_id": a, "target_slide_id": hidden},
        ]
    )
    route(doc, hidden, [(a, t)], automatic=False)
    final = doc.add_slide()
    clock = [0.0]
    show = doc.start_show(clock=lambda: clock[0])
    show.control("activate", target=a)
    clock[0] = 1.0
    mid = show.frame()["scene"]
    assert mid == doc.compile_transition(s, hidden, 0.5)
    show.control("pause")
    clock[0] = 20.0
    assert show.frame(presenter=True)["scene"] == mid
    show.control("pause")
    clock[0] = 21.0
    assert show.frame()["scene"] == doc.compile_slide(hidden)
    show.control("back")
    clock[0] = 22.0
    assert show.frame()["scene"] == mid
    clock[0] = 23.0
    assert show.frame()["scene"] == doc.compile_slide(s)
    show.control("next")
    assert show.slide_id == final
    show.control("jump", target=hidden)
    assert show.frame()["scene"] == doc.compile_slide(final)
    show.control("back")
    doc.add_slide()
    with pytest.raises(ConflictError):
        show.frame()


def test_add_shape(subtests):
    with subtests.test("ambiguous pairs are only suggestions"):
        doc, s, a, b = pair()
        target = doc.add_slide()
        for _ in range(2):
            doc.add_shape(target, BOX)
        matches = correspond(doc.compile_slide(s), doc.compile_slide(target), {})
        assert not matches["pairs"] and matches["uncertain"]
        assert not correspond(doc.compile_slide(s), doc.compile_slide(target), {"exclude": [a, b]})["uncertain"]
    with subtests.test("rewind from interruption is continuous"):
        doc, s, a, b = pair()
        dest = doc.add_slide()
        d = doc.add_shape(dest, END, shape="triangle")
        route(doc, dest, [(a, d)])
        now = [0.0]
        show = doc.start_show(clock=lambda: now[0])
        show.control("next")
        now[0] = 0.5
        frame = show.frame()["scene"]
        show.control("back")
        assert frame == show.frame()["scene"]
        now[0] = 1.0
        assert show.frame()["scene"] == doc.compile_slide(s)


def test_persistence_feature_gate_pptx_and_revision_conflict():
    doc, s, a, b = pair()
    revision = doc.revision
    doc.add_morph(s, a, b)
    with pytest.raises(ConflictError):
        doc.add_morph(s, b, a, expected_revision=revision)
    target = doc.add_slide()
    route(doc, target)
    with ZipFile(io.BytesIO(doc.dumps())) as archive:
        assert "object-morph-v1" in json.loads(archive.read("manifest.json"))["requires"]
        assert all(b'"paths":' not in archive.read(p) for p in archive.namelist() if p.endswith(".json"))
    pptx, report = doc.to_pptx()
    assert any(f.feature == "morph" and f.mapping == "omitted" for f in report.findings)
    with ZipFile(io.BytesIO(pptx)) as archive:
        assert b"<p:fade/>" in archive.read("ppt/slides/slide2.xml")


@pytest.mark.parametrize(
    "spec",
    [
        {"fidelity": 1024},
        {"mode": "guess"},
        {"text": "html"},
        {"path": [float("inf"), 2]},
        {"path": [True, 0]},
        {"pivot": [99, 0]},
        {"poses": [[0, 0.1, 1, 0, 0]]},
        {"anchors": [[0, 0, 0.1, 0.3], [0, 1, 0.4, 0.8]]},
        {"anchors": [[0, 0, 0, 0]] * 65},
        {"poses": [[0, 0.5, 0.5, 2, 0]] * 65},
        {"unused": None},
    ],
)
def test_malformed_options_rejected(spec):
    with pytest.raises(SPTError):
        validate_options(spec, pair=True)


def test_oversized_and_non_finite_geometry_rejected_before_sampling():
    doc, s, a, b = pair()
    for coords in [[(i, 0) for i in range(2000)], [(0, 0), (1, 1), (float("nan"), 1)]]:
        with pytest.raises(SPTError):
            update(doc, a, payload={"geometry": contour(coords)})


def test_exact_cubic_control_interpolation_and_stale_identity_guard():
    from src.utils.presentation_formats.spt_morph import signature

    doc, s, a, b = pair()
    for eid, cy in ((a, 0.1), (b, 0.9)):
        outline = contour([(0, 0.5), (1, 0.5)], closed=False)
        outline["vertices"][-1].update(cx=0.2, cy=cy, dx=0.8, dy=cy)
        update(doc, eid, payload={"geometry": outline})
    doc.add_morph(s, a, b)
    (cmd,) = at(doc, s, 0.5)
    assert "C40.0 90.0 160.0 90.0 200.0 90.0" in cmd["morph"]["d"]
    doc.undo()
    origins = [signature(c) for c in at(doc, s, 0)]
    doc.add_morph(s, a, b, options={"mode": "guided", "anchors": [[0, 0, 0, 0]], "signature": origins})
    update(doc, a, payload={"shape": "ellipse"})
    assert all("Stale" in c["morph"]["reason"] for c in at(doc, s, 0.5))

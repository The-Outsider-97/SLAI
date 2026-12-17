"""Stage 2 of SPT_02: native paint and effect styling, and the stacking and grouping operations behind Objects & Layers."""
from __future__ import annotations

import base64
import io
import re
import uuid
import zipfile
import xml.dom.minidom as minidom

import pytest

from src.utils.presentation_formats import spt_paint
from src.utils.presentation_formats.spt_rendering import compile_slide
from src.utils.presentation_formats.utils.spt_errors import ConflictError, ValidationError
from src.utils.spt import SPTDocument

LINEAR = {"type": "linear", "angle": 45, "stops": [{"offset": 0, "color": "#ff0000"}, {"offset": 1, "color": "#0000ff", "opacity": .5}]}
BOX = lambda x=40: {"x": x, "y": 60, "width": 200, "height": 120}


def deck(**style):
    doc = SPTDocument.new("Styled")
    slide = doc.query_slides(limit=1)[0]["id"]
    element = doc.add_shape(slide, BOX(), shape="rectangle", style=style)
    return doc, slide, element


def command(doc, slide, element, **kwargs):
    return next(c for c in doc.compile_slide(slide, **kwargs)["commands"] if c["id"] == element)


# ------------------------------------------------------------------ the style contract

def test_stops_get_stable_ids_and_the_file_is_deterministic():
    doc, slide, element = deck(fill_paint=LINEAR)
    stops = doc._data["elements"][element]["style"]["fill_paint"]["stops"]
    assert [s["id"] for s in stops] == ["s1", "s2"]
    assert doc.dumps() == SPTDocument.from_bytes(doc.dumps()).dumps()


@pytest.mark.parametrize("bad", [
    {"fill_paint": {"type": "linear", "stops": [{"offset": 0, "color": "#fff000"}]}},                       # one stop
    {"fill_paint": {"type": "linear", "stops": [{"offset": .6, "color": "#ff0000"}, {"offset": .2, "color": "#00ff00"}]}},
    {"fill_paint": {"type": "linear", "stops": [{"offset": 0, "color": "red"}, {"offset": 1, "color": "#00ff00"}]}},
    {"fill_paint": {"type": "conic", "stops": []}},
    {"fill_paint": {"type": "pattern", "pattern": "waves"}},
    {"stroke_dash": "squiggle"}, {"stroke_join": "spiky"}, {"stroke_cap": "pointy"}, {"blend": "difference"},
    {"fill_opacity": 1.5}, {"shadow": {"blur": 9999}}, {"glow": {"colour": "#000000"}}, {"mask": {"shape": "star"}},
    {"adjust": {"brightness": 4}}, {"reflection": {"size": 0}}, {"shadow": {"inset": "yes"}},
])
def test_invalid_paint_and_effects_are_refused(bad):
    with pytest.raises(ValidationError):
        deck(**bad)


def test_the_cascade_replaces_a_paint_with_a_later_fill_and_back():
    doc, slide, element = deck(fill_paint=LINEAR)
    doc.apply([{"op": "update_element", "element_id": element, "updates": {"style": {"fill": "#00aa00"}}}])
    plain = command(doc, slide, element)["style"]
    assert "fill_paint" not in plain and plain["fill"] == "#00aa00"
    doc.apply([{"op": "update_element", "element_id": element, "updates": {"style": {"fill_paint": LINEAR}}}])
    painted = command(doc, slide, element)["style"]
    assert painted["fill_paint"]["type"] == "linear" and painted["fill"] == "#ff0000"       # the plain colour is the first stop, derived at draw time
    assert "fill" not in doc._data["elements"][element]["style"]                            # and never stored


def test_a_radial_paint_over_an_inherited_linear_one_keeps_only_what_it_uses():
    doc, slide, element = deck(fill_paint={"type": "radial", "stops": LINEAR["stops"]})
    doc._data["theme"]["object"] = {"fill_paint": LINEAR}           # inherited below the object's own style
    paint = command(doc, slide, element)["style"]["fill_paint"]
    assert paint["type"] == "radial" and "angle" not in paint and paint["cx"] == .5


def test_theme_colours_work_inside_stops():
    doc, slide, element = deck(fill_paint={"type": "linear", "stops": [{"offset": 0, "color": "@accent1"}, {"offset": 1, "color": "@accent2"}]})
    stops = command(doc, slide, element)["style"]["fill_paint"]["stops"]
    assert [s["color"] for s in stops] == ["#2563eb", "#0f766e"]


def test_template_fitting_scales_lengths_but_not_shares():
    out = spt_paint.scale({"shadow": {"x": 2, "y": 4, "blur": 10, "opacity": .3}, "glow": {"radius": 6}, "stroke_dash": [4, 2],
                           "fill_paint": {"type": "pattern", "pattern": "dots", "fore": "#000000", "back": "#ffffff", "size": 10, "angle": 45}}, 2)
    assert out["shadow"] == {"x": 4, "y": 8, "blur": 20, "opacity": .3} and out["glow"]["radius"] == 12
    assert out["stroke_dash"] == [8, 4] and out["fill_paint"]["size"] == 20


# ------------------------------------------------------------------ animation

def add_track(doc, slide, element, prop, frames, **extra):
    track = {"id": str(uuid.uuid4()), "target_id": element, "property": prop, "easing": "linear", "duration": 1.0, "delay": 0.0, "trigger": "absolute",
             "order": 0, "fill": "both", "keyframes": [{"offset": o, "value": v} for o, v in frames], **extra}
    doc.apply([{"op": "add_animation", "slide_id": slide, "track": track}])


def test_gradient_angle_and_effect_numbers_animate_and_settle_at_the_end():
    doc, slide, element = deck(fill_paint=LINEAR, shadow={"blur": 4})
    add_track(doc, slide, element, "gradient_angle", [(0, 0), (1, 90)])
    add_track(doc, slide, element, "shadow_blur", [(0, 0), (1, 20)])
    mid = command(doc, slide, element, time_seconds=.5)["style"]
    assert mid["fill_paint"]["angle"] == pytest.approx(45) and mid["shadow"]["blur"] == pytest.approx(10)
    end = command(doc, slide, element, time_seconds=5, reduced_motion=True)["style"]
    assert end["fill_paint"]["angle"] == 90 and end["shadow"]["blur"] == 20
    assert doc._data["elements"][element]["style"]["fill_paint"]["angle"] == 45          # the document is never changed


def test_stops_blend_by_identity_and_a_mismatch_switches_halfway():
    other = {"type": "linear", "angle": 45, "stops": [{"id": "s1", "offset": 0, "color": "#00ff00"}, {"id": "s2", "offset": .5, "color": "#0000ff", "opacity": .5}]}
    doc, slide, element = deck(fill_paint=LINEAR)
    add_track(doc, slide, element, "paint", [(0, spt_paint.check_paint(LINEAR)), (1, spt_paint.check_paint(other))])
    mid = command(doc, slide, element, time_seconds=.5)["style"]["fill_paint"]
    assert [s["id"] for s in mid["stops"]] == ["s1", "s2"] and mid["stops"][1]["offset"] == pytest.approx(.75)
    assert mid["stops"][0]["color"] not in {"#ff0000", "#00ff00"}
    different = {"type": "radial", "stops": other["stops"]}
    assert spt_paint.mix(spt_paint.check_paint(LINEAR), spt_paint.check_paint(different), .4)["type"] == "linear"
    assert spt_paint.mix(spt_paint.check_paint(LINEAR), spt_paint.check_paint(different), .6)["type"] == "radial"
    renamed = {**other, "stops": [{**other["stops"][0], "id": "x"}, other["stops"][1]]}
    assert spt_paint.mix(spt_paint.check_paint(LINEAR), spt_paint.check_paint(renamed), .4)["stops"][0]["color"] == "#ff0000"


def test_an_animated_plain_colour_takes_over_from_a_gradient():
    doc, slide, element = deck(fill_paint=LINEAR)
    add_track(doc, slide, element, "fill_color", [(0, "#112233"), (1, "#112233")])
    style = command(doc, slide, element, time_seconds=.5)["style"]
    assert "fill_paint" not in style and style["fill"] == "#112233"


# ------------------------------------------------------------------ renderers

def svg_of(doc, slide):
    raw, report = doc.to_svg(slide)
    minidom.parseString(raw)
    return raw.decode(), report


def test_svg_export_carries_paint_effects_and_reports_nothing_lost():
    doc, slide, element = deck(fill_paint=LINEAR, shadow={"x": 3, "y": 5, "blur": 8}, glow={"radius": 6}, stroke="#000000", stroke_width=2,
                               stroke_dash="dash", stroke_join="round", stroke_cap="round", fill_opacity=.8, stroke_opacity=.5, reflection={}, blend="multiply")
    text, report = svg_of(doc, slide)
    assert "<linearGradient" in text and "<filter" in text and 'stroke-dasharray="8 6"' in text and 'stroke-linejoin="round"' in text
    assert 'fill-opacity="0.8"' in text and "mix-blend-mode:multiply" in text and "scale(1 -1)" in text      # the reflection
    assert not [f for f in report.findings if f.feature in {"blend", "paint", "shadow"}]
    assert svg_of(doc, slide)[0] == text                                                                      # deterministic


def test_svg_patterns_radial_gradients_and_inner_shadows():
    doc, slide, element = deck(fill_paint={"type": "pattern", "pattern": "checks", "fore": "#222222", "back": "#eeeeee", "size": 10, "angle": 0}, shadow={"inset": True})
    text, _ = svg_of(doc, slide)
    assert "<pattern" in text and "feComponentTransfer" in text
    doc2, slide2, _ = deck(fill_paint={"type": "radial", "cx": .3, "cy": .7, "r": .8, "stops": LINEAR["stops"]})
    assert 'cx="0.3"' in svg_of(doc2, slide2)[0]


def pptx_slide(doc):
    raw, report = doc.to_pptx()
    xml = zipfile.ZipFile(io.BytesIO(raw)).read("ppt/slides/slide1.xml").decode()
    minidom.parseString(xml)
    return xml, report


def test_pptx_export_writes_native_fills_lines_and_effects_in_schema_order():
    doc, slide, element = deck(fill_paint=LINEAR, shadow={"x": 3, "y": 4, "blur": 6}, glow={"radius": 5}, reflection={"opacity": .4}, blur={"radius": 1},
                               stroke="#101010", stroke_width=2, stroke_dash=[4, 2], stroke_join="bevel", stroke_cap="square", blend="screen")
    xml, report = pptx_slide(doc)
    assert '<a:gradFill rotWithShape="1">' in xml and '<a:lin ang="2700000" scaled="1"/>' in xml
    assert re.search(r'<a:ln w="\d+" cap="sq">.*<a:custDash><a:ds d="200000" sp="100000"/></a:custDash><a:bevel/></a:ln>', xml)
    effects = re.search(r"<a:effectLst>(.*?)</a:effectLst>", xml).group(1)
    assert [m for m in re.findall(r"<a:(blur|glow|innerShdw|outerShdw|reflection)\b", effects)] == ["blur", "glow", "outerShdw", "reflection"]
    assert [(f.feature, f.mapping) for f in report.findings if f.feature == "blend"] == [("blend", "omitted")]


def test_pptx_patterns_radial_gradients_and_fill_opacity():
    doc, slide, element = deck(fill_paint={"type": "pattern", "pattern": "stripes", "fore": "#112233", "back": "#ffffff", "size": 8, "angle": 45}, fill_opacity=.5)
    xml, _ = pptx_slide(doc)
    assert '<a:pattFill prst="wdUpDiag">' in xml and '<a:alpha val="50000"/>' in xml
    doc2, _, _ = deck(fill_paint={"type": "radial", "cx": .25, "cy": .75, "stops": LINEAR["stops"]})
    assert '<a:path path="circle"><a:fillToRect l="25000" t="75000" r="75000" b="25000"/>' in pptx_slide(doc2)[0]


PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jVmQAAAAASUVORK5CYII=")


def test_pictures_keep_their_file_and_carry_adjustments_and_a_mask():
    doc = SPTDocument.new("Pic")
    slide = doc.query_slides(limit=1)[0]["id"]
    doc.add_image(slide, PNG, BOX(), media_type="image/png", filename="pixel.png", alt_text="A pixel", style={"adjust": {"brightness": .2, "contrast": -.1, "saturation": .3, "grayscale": 1}, "mask": {"shape": "ellipse"}})
    before = dict(doc._assets)
    text = doc.to_svg(slide)[0].decode()
    assert "<clipPath" in text and "feColorMatrix" in text and 'type="saturate"' in text
    xml, _ = pptx_slide(doc)
    assert '<a:prstGeom prst="ellipse">' in xml and '<a:lum bright="20000" contrast="-10000"/>' in xml and "<a:grayscl/>" in xml
    assert doc._assets == before and len(before) == 1                  # adjustments never touch the stored picture


def test_the_support_matrix_lists_every_style_key():
    covered = " ".join(spt_paint.support())
    for key in ("fill_paint", "fill_opacity", "stroke_dash", "shadow", "glow", "reflection", "blur", "adjust", "mask", "blend"):
        assert key in covered


# ------------------------------------------------------------------ stacking and groups

def stack(doc, slide):
    items = doc.slide_details(slide)["elements"]
    return [e["id"] for e in sorted((e for e in items if e["kind"] != "group"), key=lambda e: (e["z_index"], items.index(e)))]


def four():
    doc = SPTDocument.new("Layers")
    slide = doc.query_slides(limit=1)[0]["id"]
    ids = [doc.add_shape(slide, BOX(10 * i), shape="rectangle") for i in range(4)]
    return doc, slide, ids


def test_place_moves_objects_above_or_below_a_target_and_keeps_identity():
    doc, slide, (a, b, c, d) = four()
    assert stack(doc, slide) == [a, b, c, d]
    doc.apply([{"op": "place_elements", "slide_id": slide, "element_ids": [d], "target_id": a, "position": "below"}])
    assert stack(doc, slide) == [d, a, b, c]
    doc.apply([{"op": "place_elements", "slide_id": slide, "element_ids": [a, b], "target_id": c, "position": "above"}])
    assert stack(doc, slide) == [d, c, a, b]
    before = {e["id"]: e["name"] for e in doc.slide_details(slide)["elements"]}
    doc.undo()
    assert stack(doc, slide) == [d, a, b, c] and before.keys() == {e["id"] for e in doc.slide_details(slide)["elements"]}


def test_a_group_moves_with_all_its_members_and_sits_at_its_front_member():
    doc, slide, (a, b, c, d) = four()
    doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": [b, c]}])
    group = next(e["id"] for e in doc.slide_details(slide)["elements"] if e["kind"] == "group")
    doc.apply([{"op": "place_elements", "slide_id": slide, "element_ids": [group], "target_id": d, "position": "above"}])
    assert stack(doc, slide) == [a, d, b, c]
    items = {e["id"]: e for e in doc.slide_details(slide)["elements"]}
    assert items[group]["z_index"] == max(items[b]["z_index"], items[c]["z_index"])
    with pytest.raises(ValidationError):                       # a place inside the thing being moved is no place
        doc.apply([{"op": "place_elements", "slide_id": slide, "element_ids": [group], "target_id": b, "position": "above"}])


def test_locked_objects_and_bad_targets_are_refused_without_changing_anything():
    doc, slide, (a, b, c, d) = four()
    doc.apply([{"op": "update_element", "element_id": a, "updates": {"locked": True}}])
    for bad in ({"element_ids": [a], "target_id": d, "position": "above"}, {"element_ids": [b], "target_id": "nope", "position": "above"},
                {"element_ids": [b], "target_id": d, "position": "beside"}, {"element_ids": [b, b], "target_id": d, "position": "above"}):
        with pytest.raises(Exception):
            doc.apply([{"op": "place_elements", "slide_id": slide, **bad}])
    assert stack(doc, slide) == [a, b, c, d]


def test_objects_move_into_and_out_of_a_group_and_a_group_of_one_dissolves():
    doc, slide, (a, b, c, d) = four()
    doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": [a, b]}])
    group = next(e["id"] for e in doc.slide_details(slide)["elements"] if e["kind"] == "group")
    doc.apply([{"op": "set_parent", "slide_id": slide, "element_ids": [c], "parent_id": group}])
    parents = {e["id"]: e["parent_id"] for e in doc.slide_details(slide)["elements"]}
    assert parents[c] == group and parents[d] is None
    doc.apply([{"op": "set_parent", "slide_id": slide, "element_ids": [a, b], "parent_id": None}])
    parents = {e["id"]: e["parent_id"] for e in doc.slide_details(slide)["elements"]}
    assert group not in parents and parents[c] is None          # one member left: no group
    doc.undo()
    assert {e["id"]: e["parent_id"] for e in doc.slide_details(slide)["elements"]}[a] == group


def test_a_group_cannot_go_inside_a_group_and_the_model_has_no_nesting():
    doc, slide, (a, b, c, d) = four()
    doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": [a, b]}])
    doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": [c, d]}])
    groups = [e["id"] for e in doc.slide_details(slide)["elements"] if e["kind"] == "group"]
    with pytest.raises(ValidationError):
        doc.apply([{"op": "set_parent", "slide_id": slide, "element_ids": [groups[0]], "parent_id": groups[1]}])
    with pytest.raises(ValidationError):
        doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": groups}])


def test_hidden_while_editing_hides_only_in_the_editor():
    doc, slide, (a, b, c, d) = four()
    doc.apply([{"op": "update_element", "element_id": b, "updates": {"edit_hidden": True}}])
    drawn = lambda **k: {c["id"] for c in doc.compile_slide(slide, **k)["commands"]}
    assert b not in drawn(authored=True, prompts=True)                 # the editor
    assert b in drawn() and b in drawn(authored=True)                  # a show, an export, a thumbnail
    assert b in {c["id"] for c in compile_slide(doc._data, slide)["commands"]}
    raw, _ = doc.to_svg(slide)
    assert raw.decode().count("<rect") >= 4 and SPTDocument.from_bytes(doc.dumps()).slide_details(slide)["elements"][1]["edit_hidden"] is True
    with pytest.raises(ValidationError):
        doc.apply([{"op": "update_element", "element_id": b, "updates": {"edit_hidden": "yes"}}])

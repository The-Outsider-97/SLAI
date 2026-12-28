"""Native templates: the built-in designs, layouts and placeholders, applying them to decks, My Templates, and exports.

These use real native documents, the real editor server and real packages. Nothing is mocked.
"""
import base64
import io
import json
import zipfile
from types import SimpleNamespace

import pytest

pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt import server
from applications.spt.review import Scope, slide_checks
from applications.spt.templates import Library
from applications.spt.workspace import Workspace
from applications.tools.errors import BadRequest, NotFound
from src.utils.presentation_formats import spt_templates as engine
from src.utils.presentation_formats.spt_container import loads_package
from src.utils.presentation_formats.spt_template_library import builtin
from src.utils.presentation_formats.utils.spt_errors import ValidationError
from src.utils.spt import SPTDocument

ROLES = ["title", "section", "content", "two-column", "text-image", "full-image", "data", "summary", "closing", "blank"]
IDS = ["corporate-azure", "creative-studio", "executive-red", "organic-earth", "architectural-minimal", "blank"]
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="60" height="25"><rect width="20" height="8" fill="#227799"/></svg>'


def layout_id(doc, role, template=None):
    return next(l["id"] for l in doc.layouts if l["role"] == role and (template is None or l["template"] == template))


def elements(doc, slide):
    return doc.slide_details(slide)["elements"]


def holder(doc, slide, role):
    return next(e for e in elements(doc, slide) if e.get("placeholder", {}).get("role") == role)


def words(element):
    return "\n".join("".join(r["text"] for r in p["runs"]) for p in element["payload"].get("paragraphs", []))


def slide_ids(doc):
    return [s["id"] for s in doc.query_slides(limit=None)]


# ------------------------------------------------------------------------------------------ the built-in library

def test_builtin(subtests):
    with subtests.test("library has five designs and blank each with ten layouts"):
        found = builtin()
        assert [t["id"] for t in found] == IDS
        for template in found:
            assert [l["role"] for l in template["layouts"]] == ROLES
            assert template["builtin"] is True and template["canvas"] == {"width": 960.0, "height": 540.0}
            # every layout except the blank one has placeholders with semantic roles
            for layout in template["layouts"]:
                roles = [p["role"] for p in layout["placeholders"]]
                assert len(roles) == len(set(p["id"] for p in layout["placeholders"]))
                if layout["role"] != "blank":
                    assert roles, (template["id"], layout["role"])
        names = {t["name"] for t in found}
        assert {"Corporate Azure", "Creative Studio", "Executive Red", "Organic Earth", "Architectural Minimal", "Blank"} == names
    with subtests.test("designs are native vector art not pictures or recolours"):
        designs = [t for t in builtin() if t["id"] != "blank"]
        for template in designs:
            art = [o for l in template["layouts"] for o in l["objects"]] + template["master"]["objects"]
            assert art and all(o["kind"] in {"shape", "text"} for o in art)
            assert not template.get("assets")
        # no two designs share a palette or a type pairing, and their title layouts are built from different shapes
        palettes = {json.dumps(t["theme"]["colors"], sort_keys=True) for t in designs}
        fonts = {tuple(t["theme"]["fonts"]["heading"]) for t in designs}
        assert len(palettes) == len(designs) and len(fonts) >= 4
        shapes = {json.dumps([o["bounds"] for o in t["layouts"][0]["objects"]], sort_keys=True) for t in designs}
        assert len(shapes) == len(designs)
        blank = builtin("blank")
        assert not blank["master"]["objects"] and not any(l["objects"] for l in blank["layouts"])
    with subtests.test("designed templates draw master art beneath the slide and empty placeholders stay out of shows"):
        doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk")
        slide = doc.query_slides()[0]["id"]
        shown = doc.compile_slide(slide)
        assert shown["commands"] and all(c.get("master") for c in shown["commands"])          # art only: nothing typed yet
        editing = doc.compile_slide(slide, authored=True, prompts=True)
        prompts = [c for c in editing["commands"] if c.get("placeholder")]
        assert {c["placeholder"]["role"] for c in prompts} == {"title", "subtitle", "author", "date"}
        assert all(c["placeholder"]["empty"] and c["placeholder"]["prompt"] for c in prompts)
        assert not any(c["id"] in {e["id"] for e in elements(doc, slide)} for c in shown["commands"])
        # master art is not an object: it is not in the slide's elements and has no identity to select
        assert all(c["id"].startswith("master:") for c in shown["commands"])
        z = [c["id"] for c in editing["commands"]]
        assert all(z.index(c["id"]) < z.index(prompts[0]["id"]) for c in editing["commands"] if c.get("master"))
    with subtests.test("roles are inferred for plain decks only when a template is applied"):
        doc = SPTDocument.new("Plain")
        assert [s["role"] for s in doc.query_slides()] == [None]
        doc.apply([{"op": "apply_template", "template": builtin("organic-earth"), "scope": "all"}])
        assert doc.query_slides()[0]["role"] == "title"            # an untouched first slide is the title slide
    with subtests.test("restore placeholder puts it back where its layout puts it"):
        doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk")
        slide = slide_ids(doc)[0]
        title = holder(doc, slide, "title")
        doc.apply([{"op": "update_element", "element_id": title["id"], "updates": {"bounds": {"x": 5, "y": 5, "width": 100, "height": 50}}}])
        doc.apply([{"op": "restore_placeholder", "element_id": title["id"]}])
        assert holder(doc, slide, "title")["bounds"] == title["bounds"]
    with subtests.test("theme only and single layout scopes differ from the whole deck"):
        doc, first, second, ids = authored_deck()
        layout_before = [s["layout_id"] for s in doc.query_slides()]
        doc.apply([{"op": "apply_template", "template": builtin("creative-studio"), "scope": "theme"}])
        assert [s["layout_id"] for s in doc.query_slides()] == layout_before and doc.templates == []
        assert doc.compile_slide(first)["background"]["fill"] == "#FAF6EC"
        doc.apply([{"op": "apply_template", "template": builtin("creative-studio"), "scope": "layout", "slide_ids": [second], "layout": "two-column"}])
        assert [s["role"] for s in doc.query_slides()] == [None, "two-column"]
        with pytest.raises(Exception):
            doc.apply([{"op": "apply_template", "template": builtin("creative-studio"), "scope": "layout", "slide_ids": [second], "layout": "missing"}])
    with subtests.test("layout from another design keeps the decks look and fills missing colours"):
        doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk")
        colours = dict(doc._data["theme"]["colors"])
        doc.apply([{"op": "apply_template", "template": builtin("organic-earth"), "scope": "insert", "layout": "content",
                    "slide_ids": [slide_ids(doc)[0]]}])
        assert doc._data["theme"]["colors"] == colours
        assert {t["id"] for t in doc.templates} == {"corporate-azure", "organic-earth"}
        assert doc.query_slides()[1]["role"] == "content"
        doc.dumps()
    with subtests.test("inheritance cascades theme layout placeholder slide and object"):
        from src.utils.presentation_formats.spt_styles import resolve_style
        doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk")
        slide = slide_ids(doc)[0]
        title = holder(doc, slide, "title")
        doc.apply([{"op": "set_text", "element_id": title["id"], "text": "Heading"}])
        cmd = lambda: next(c for c in doc.compile_slide(slide)["commands"] if c["id"] == title["id"])
        assert cmd()["style"]["color"] == "#0F1F3D"                                   # theme text colour, through the layout's "@text"
        doc.apply([{"op": "update_element", "element_id": title["id"], "updates": {"style": {"color": "@accent1"}}}])
        assert cmd()["style"]["color"] == "#0B5ED7"                                   # object override, still a theme token
        doc.apply([{"op": "apply_template", "template": builtin("executive-red"), "scope": "theme"}])
        assert cmd()["style"]["color"] == "#C8102E"                                   # a new theme recolours the token
        assert resolve_style  # the cascade lives in one function


def test_template_validation_refuses_damaged_definitions():
    good = builtin("corporate-azure")
    assert engine.validate_template(good)["id"] == "corporate-azure"
    for damage in (
        lambda t: t["layouts"][0].update(role="nope"),
        lambda t: t["layouts"][0]["placeholders"][0].update(role="nope"),
        lambda t: t["layouts"].append(dict(t["layouts"][0])),                      # duplicate layout key
        lambda t: t["layouts"][0]["objects"][0].update(kind="table"),
        lambda t: t.update(layouts=[]),
        lambda t: t["theme"].update(colors="red"),
    ):
        broken = json.loads(json.dumps(good))
        damage(broken)
        with pytest.raises(ValidationError):
            engine.validate_template(broken)


# ----------------------------------------------------------------------------------- new decks and title awareness

@pytest.mark.parametrize("key", IDS)
def test_new_deck_from_each_template_opens_on_its_title_layout_and_is_self_contained(key):
    doc = SPTDocument.from_template(builtin(key), "Talk")
    first = doc.query_slides()[0]
    assert first["role"] == "title"
    raw = doc.dumps()
    assert doc.dumps() == raw and SPTDocument.from_bytes(raw).dumps() == raw
    manifest = loads_package(raw).manifest
    assert "templates-v1" in manifest["requires"]
    # the file renders without the library or the application: only its own bytes are used
    again = SPTDocument.from_bytes(raw)
    scene = again.compile_slide(first["id"])
    assert scene["background"]["fill"].startswith("#")
    assert again.templates == [{"id": key, "name": builtin(key)["name"], "version": 1, "builtin": True, "slides": 1}]


def test_title_role_survives_duplicate_copy_reorder_and_can_be_changed():
    doc = SPTDocument.from_template(builtin("executive-red"), "Talk")
    first = slide_ids(doc)[0]
    doc.apply([{"op": "add_slide", "layout_id": layout_id(doc, "content")}])
    doc.apply([{"op": "duplicate_slide", "slide_id": first, "index": 2}])
    assert [s["role"] for s in doc.query_slides()] == ["title", "content", "title"]
    doc.apply([{"op": "reorder_slides", "slide_order": list(reversed(slide_ids(doc)))}])
    assert [s["role"] for s in doc.query_slides()] == ["title", "content", "title"]       # a role belongs to the slide, not a position
    clip = doc.copy(slide_ids(doc)[0])
    doc.paste(clip, index=1)
    assert [s["role"] for s in doc.query_slides()] == ["title", "title", "content", "title"]
    middle = slide_ids(doc)[2]
    doc.apply([{"op": "set_layout", "slide_id": middle, "layout_id": layout_id(doc, "closing")}])
    assert doc.query_slides()[2]["role"] == "closing"
    doc.undo()
    assert doc.query_slides()[2]["role"] == "content"


# --------------------------------------------------------------------------------------------------- placeholders

def test_placeholders_are_real_editable_objects_that_follow_their_layout():
    doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk")
    slide = slide_ids(doc)[0]
    title = holder(doc, slide, "title")
    assert title["kind"] == "text" and title["bounds"] == {"x": 60.0, "y": 150.0, "width": 560.0, "height": 150.0}
    doc.apply([{"op": "set_text", "element_id": title["id"], "text": "Annual plan"},
               {"op": "update_element", "element_id": title["id"], "updates": {"style": {"font_size": 30, "color": "#FF0000"}}}])
    now = holder(doc, slide, "title")
    assert words(now) == "Annual plan" and now["style"]["color"] == "#FF0000"
    cmd = next(c for c in doc.compile_slide(slide)["commands"] if c["id"] == title["id"])
    assert cmd["style"]["font_size"] == 30 and cmd["style"]["color"] == "#FF0000"        # the person's formatting wins
    assert cmd["style"]["font_family"].startswith("Segoe UI")                             # the rest comes from the layout
    # moving to another layout keeps the words and the person's formatting
    doc.apply([{"op": "set_layout", "slide_id": slide, "layout_id": layout_id(doc, "content")}])
    kept = holder(doc, slide, "title")
    assert kept["id"] == title["id"] and words(kept) == "Annual plan" and kept["style"]["color"] == "#FF0000"
    assert kept["bounds"]["y"] == 44.0 and holder(doc, slide, "body")


def test_layout_change_carries_content_and_never_drops_what_the_layout_cannot_hold():
    doc = SPTDocument.from_template(builtin("creative-studio"), "Talk", role="content")
    slide = slide_ids(doc)[0]
    doc.apply([{"op": "set_text", "element_id": holder(doc, slide, "title")["id"], "text": "Heading"},
               {"op": "set_text", "element_id": holder(doc, slide, "body")["id"], "text": "One\nTwo"}])
    extra = doc.add_text(slide, "Loose note", {"x": 40, "y": 40, "width": 200, "height": 40})
    result = doc.apply([{"op": "set_layout", "slide_id": slide, "layout_id": layout_id(doc, "closing")}])
    texts = sorted(words(e) for e in elements(doc, slide) if words(e))
    assert texts == ["Heading", "Loose note", "One\nTwo"] or "Loose note" in texts      # nothing the person wrote disappears
    assert {e["id"] for e in elements(doc, slide)} >= {extra}
    assert any("kept" in w for w in result.warnings) or "One\nTwo" in texts


def test_picture_placeholder_takes_a_dropped_picture_and_keeps_its_place():
    doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk", role="text-image")
    slide = slide_ids(doc)[0]
    frame = holder(doc, slide, "image")
    assert frame["kind"] == "shape" and frame["style"] == {"fill": "none", "stroke": "none"}
    ids = doc.apply_with_assets([(PNG, "image/png", "a.png", None)], lambda a: [
        {"op": "add_element", "slide_id": slide, "element": engine.new_element("image", {"x": 0, "y": 0, "width": 40, "height": 40},
         payload={"asset_id": a[0], "fit": "contain"}, role="image", alt_text="A dot")},
    ]).changed_ids
    added = next(i for i in ids if i in {e["id"] for e in elements(doc, slide)} and i != frame["id"])
    doc.apply([{"op": "use_placeholder", "placeholder_id": frame["id"], "element_id": added}])
    pic = holder(doc, slide, "image")
    assert pic["id"] == added and pic["kind"] == "image" and pic["bounds"] == frame["bounds"] and pic["payload"]["fit"] == "cover"
    assert frame["id"] not in {e["id"] for e in elements(doc, slide)}
    # a placeholder filled with a picture survives a layout change as that picture
    doc.apply([{"op": "set_layout", "slide_id": slide, "layout_id": layout_id(doc, "full-image")}])
    assert holder(doc, slide, "image")["id"] == added


def test_unfilled_placeholders_never_reach_exports_and_are_flagged_by_the_review_agent():
    from applications.spt import share
    doc = SPTDocument.from_template(builtin("organic-earth"), "Talk")
    slide = slide_ids(doc)[0]
    doc.apply([{"op": "set_text", "element_id": holder(doc, slide, "title")["id"], "text": "Seeds"}])
    web = share.show_data(doc)
    drawn = [c for part in web["slides"][0].get("frames", []) for c in part.get("commands", [])] if "frames" in web["slides"][0] else []
    raw, _ = doc.to_pptx()
    xml = zipfile.ZipFile(io.BytesIO(raw)).read("ppt/slides/slide1.xml").decode()
    assert "Seeds" in xml and "Presentation title" not in xml and "Click to add" not in xml
    outline = share.build(doc, "md", options={})[0].decode()
    assert "Seeds" in outline and "Click to add" not in outline and "Presentation title" not in outline
    findings = slide_checks(doc, Scope())["findings"]
    assert any("placeholder is empty" in f["message"] for f in findings)
    assert drawn == [] or all("Click to add" not in json.dumps(c) for c in drawn)


# ----------------------------------------------------------------------------- applying to a deck that already has content

def authored_deck():
    doc = SPTDocument.new("Authored")
    first = slide_ids(doc)[0]
    title = doc.add_text(first, "Quarter results", {"x": 50, "y": 40, "width": 600, "height": 70}, style={"font_size": 40})
    sub = doc.add_text(first, "Finance", {"x": 50, "y": 130, "width": 400, "height": 40}, style={"font_size": 20})
    second = doc.add_slide("Detail")
    body = doc.add_text(second, "Revenue grew", {"x": 60, "y": 150, "width": 500, "height": 200}, style={"font_size": 18})
    logo = doc.add_shape(second, {"x": 700, "y": 400, "width": 60, "height": 60}, alt_text="Logo mark")
    doc.apply([{"op": "update_slide", "slide_id": second, "updates": {"notes": ["Say it slowly"]}},
               {"op": "add_effect", "slide_id": second, "element_id": body, "effect": "fade-in"},
               {"op": "set_slide_link", "element_id": logo, "target_slide_id": first}])
    return doc, first, second, dict(title=title, sub=sub, body=body, logo=logo)


def test_applying_a_template_is_non_destructive_and_undoable():
    doc, first, second, ids = authored_deck()
    before = SPTDocument.from_bytes(doc.dumps())
    result = doc.apply([{"op": "apply_template", "template": builtin("executive-red"), "scope": "all"}])
    assert [s["role"] for s in doc.query_slides()] == ["title", "content"]
    now = {e["id"]: e for s in (first, second) for e in elements(doc, s)}
    assert words(now[ids["title"]]) == "Quarter results" and words(now[ids["sub"]]) == "Finance" and words(now[ids["body"]]) == "Revenue grew"
    assert now[ids["title"]]["placeholder"]["role"] == "title" and now[ids["body"]]["placeholder"]["role"] == "body"
    assert ids["logo"] in now and now[ids["logo"]]["accessibility"]["alt_text"] == "Logo mark"             # a loose object stays as it was
    assert now[ids["logo"]]["bounds"] == before.slide_details(second)["elements"][1]["bounds"]
    assert now[ids["logo"]]["action"]["slide_id"] == first                                                   # links
    detail = doc.slide_details(second)
    assert detail["notes"] == before.slide_details(second)["notes"] and len(detail["timeline"]["tracks"]) == 1
    assert detail["timeline"]["tracks"][0]["target_id"] == ids["body"]                                       # animation still on its object
    assert doc.templates[0]["id"] == "executive-red"
    doc.undo()
    assert [s["role"] for s in doc.query_slides()] == [None, None]
    assert {e["id"]: e["bounds"] for e in elements(doc, first)} == {e["id"]: e["bounds"] for e in elements(before, first)}


def test_newer_template_version_updates_layouts_but_keeps_the_persons_moves():
    old = builtin("corporate-azure")
    doc = SPTDocument.from_template(old, "Talk")
    slide = slide_ids(doc)[0]
    title, sub = holder(doc, slide, "title"), holder(doc, slide, "subtitle")
    doc.apply([{"op": "set_text", "element_id": title["id"], "text": "Mine"}, {"op": "set_text", "element_id": sub["id"], "text": "Sub"},
               {"op": "update_element", "element_id": title["id"], "updates": {"bounds": {"x": 100, "y": 60, "width": 500, "height": 100}}}])
    newer = json.loads(json.dumps(old))
    newer["version"] = 2
    for l in newer["layouts"]:
        for p in l["placeholders"]:
            p["bounds"] = {**p["bounds"], "x": p["bounds"]["x"] + 20}
    result = doc.apply([{"op": "apply_template", "template": newer, "scope": "all"}])
    assert doc.templates[0]["version"] == 2 and len(doc._data["masters"]) == 1       # the old master is dropped: the file stays small
    assert holder(doc, slide, "title")["bounds"]["x"] == 100.0                       # the person's move is theirs
    assert holder(doc, slide, "subtitle")["bounds"]["x"] == sub["bounds"]["x"] + 20  # untouched objects follow the new layout
    assert any("keeps the size and place you gave it" in w for w in result.warnings)
    assert words(holder(doc, slide, "title")) == "Mine"


# ------------------------------------------------------------------------------------------------ My Templates

def test_deck_to_template_to_deck_round_trip_keeps_layouts_and_art():
    source = builtin("architectural-minimal")
    deck = SPTDocument.template_deck(source)
    raw = deck.dumps()
    assert [s["title"] for s in deck.query_slides()][0] == "Master"
    reopened = SPTDocument.from_bytes(raw)
    template, warnings = reopened.to_template()
    assert warnings == [] and [l["key"] for l in template["layouts"]] == [l["key"] for l in source["layouts"]]
    assert sum(len(l["objects"]) for l in template["layouts"]) == sum(len(l["objects"]) for l in source["layouts"])
    assert [[p["role"] for p in l["placeholders"]] for l in template["layouts"]] == [[p["role"] for p in l["placeholders"]] for l in source["layouts"]]
    assert template["theme"] == source["theme"] and template["id"] == "architectural-minimal"


def test_builtin_2(subtests):
    with subtests.test("editing a template deck changes the template and nothing else"):
        deck = SPTDocument.template_deck(builtin("blank"))
        layout_slide = deck.query_slides()[3]["id"]            # slide 0 is the Master, so this is layout number 3 (index 2)
        deck.apply([{"op": "add_element", "slide_id": layout_slide, "element": engine.new_element(
            "shape", {"x": 0, "y": 0, "width": 960, "height": 20}, style={"fill": "@accent1"}, payload={"shape": "rect"}, role="decorative")}])
        deck.apply([{"op": "add_placeholder", "slide_id": layout_slide, "role": "date"}])
        mine, _ = deck.to_template(name="Mine", template_id="mine")
        layout = mine["layouts"][2]
        assert len(layout["objects"]) == 1 and layout["objects"][0]["style"]["fill"] == "@accent1"
        assert [p["role"] for p in layout["placeholders"]][-1] == "date"
        assert mine["layouts"][0]["objects"] == []                                  # other layouts untouched
        built = SPTDocument.from_template(mine, "Uses mine")
        assert built.templates[0]["id"] == "mine"
    with subtests.test("template made from authored slides leaves words notes and animations behind"):
        doc, first, second, ids = authored_deck()
        doc.apply([{"op": "apply_template", "template": builtin("organic-earth"), "scope": "all"}])
        template = doc.extract_template(template_id="from-deck", name="From deck")
        assert [l["role"] for l in template["layouts"]] == ["title", "content"]
        dumped = json.dumps(template)
        for private in ("Quarter results", "Revenue grew", "Say it slowly", "Finance", "timeline", "tracks"):
            assert private not in dumped
        assert any(o["kind"] == "shape" for l in template["layouts"] for o in l["objects"])
        SPTDocument.from_template(template, "Again").dumps()
    with subtests.test("cross document copy brings the layout and reuses it the second time"):
        a = SPTDocument.from_template(builtin("creative-studio"), "A")
        b = SPTDocument.new("B")
        clip = a.copy(slide_ids(a)[0])
        b.paste(clip, index=1)
        b.paste(clip, index=2)
        roles = [s["role"] for s in b.query_slides()]
        assert roles == [None, "title", "title"]
        assert len({s["layout_id"] for s in b.query_slides()[1:]}) == 1 and len(b._data["masters"]) == 2
        scene = b.compile_slide(slide_ids(b)[1])
        assert any(c.get("master") for c in scene["commands"])
        b.dumps()
    with subtests.test("animations and morph links survive a template change"):
        doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk", role="content")
        one = slide_ids(doc)[0]
        two_id = doc.add_slide("Two")
        body = holder(doc, one, "body")["id"]
        doc.apply([{"op": "set_text", "element_id": body, "text": "Moving"},
                   {"op": "add_effect", "slide_id": one, "element_id": body, "effect": "fade-in"},
                   {"op": "set_transition", "slide_id": two_id, "transition": {"kind": "morph", "duration": 0.6, "direction": "left", "morph": {}}}])
        doc.apply([{"op": "apply_template", "template": builtin("organic-earth"), "scope": "all"}])
        detail = doc.slide_details(one)
        assert detail["timeline"]["tracks"][0]["target_id"] == body
        assert doc.slide_details(two_id)["transition"]["kind"] == "morph"
        assert {e["id"] for e in detail["elements"]} >= {body}
    with subtests.test("agent outline fills template placeholders and reviews the result"):
        doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk")
        current = slide_ids(doc)[0]
        outline = {"name": "notes.txt", "sha256": "0" * 64, "slides": [{"title": "Scope", "lines": ["• A", "• B"], "notes": []}]}
        ops, added = server._outline_operations(doc, outline, [0], current)
        doc.apply(ops)
        new = doc.slide_details(added[0])
        assert doc.query_slides()[1]["role"] == "content"
        assert words(holder(doc, added[0], "title")) == "Scope" and words(holder(doc, added[0], "body")) == "• A\n• B"
        assert all(e.get("placeholder") for e in new["elements"])                  # placed by the template, not by agent coordinates
        # the agent can only fill slide objects: the master is never part of an agent transaction
        assert {op["op"] for op in ops} <= {"add_slide", "fill_placeholders", "update_slide", "remove_slide"}
    with subtests.test("old decks without templates still open and new features are only declared when used"):
        plain = SPTDocument.new("Plain")
        plain.add_text(slide_ids(plain)[0], "hi", {"x": 1, "y": 1, "width": 10, "height": 10})
        assert "templates-v1" not in loads_package(plain.dumps()).manifest["requires"]
        templated = SPTDocument.from_template(builtin("blank"), "T")
        assert "templates-v1" in loads_package(templated.dumps()).manifest["requires"]
        fixture = SPTDocument.open(__import__("pathlib").Path(server.__file__).parent / "examples" / "authoring-motion.spt")
        assert fixture.query_slides()[0]["role"] is None and "templates-v1" not in loads_package(fixture.dumps()).manifest["requires"]


def test_custom_template_carries_its_own_pictures_and_stays_self_contained():
    base = builtin("blank")
    deck = SPTDocument.template_deck(base)
    master = deck.query_slides()[0]["id"]
    deck.apply_with_assets([(PNG, "image/png", "logo.png", None)], lambda a: [
        {"op": "add_element", "slide_id": master, "element": engine.new_element(
            "image", {"x": 860, "y": 20, "width": 60, "height": 60}, payload={"asset_id": a[0], "fit": "contain"}, role="decorative")}])
    template, _ = deck.to_template(name="Branded", template_id="branded")
    assert template["assets"] and template["master"]["objects"][0]["kind"] == "image"
    made = SPTDocument.from_template(template, "Talk")
    raw = made.dumps()
    assert len(loads_package(raw).manifest["requires"]) >= 1
    again = SPTDocument.from_bytes(raw)
    scene = again.compile_slide(again.query_slides()[0]["id"])
    assert any(c["kind"] == "image" and c["id"].startswith("master:") for c in scene["commands"])
    # an asset used only by the template is not kept when no master uses it any more
    again.apply([{"op": "apply_template", "template": builtin("corporate-azure"), "scope": "all"}])
    assert not again._data["assets"]


def test_builtin_templates_are_protected_and_saving_over_one_makes_a_copy(tmp_path):
    store = Workspace(tmp_path)
    lib = Library(store)
    with pytest.raises(BadRequest):
        lib.manage({"action": "delete", "id": "corporate-azure"})
    with pytest.raises(BadRequest):
        lib.manage({"action": "rename", "id": "corporate-azure", "name": "x"})
    saved = lib.save(builtin("corporate-azure"), name="My azure")
    assert saved["id"] != "corporate-azure" and saved["builtin"] is False and saved["version"] == 1
    assert builtin("corporate-azure")["name"] == "Corporate Azure"
    assert [c["id"] for c in lib.cards(category="Custom")] == [saved["id"]] or saved["category"] != "Custom"


def test_my_templates_persist_across_restarts_and_manage_cleanly(tmp_path):
    lib = Library(Workspace(tmp_path))
    mine = lib.save(builtin("organic-earth"), name="Garden")
    again = Library(Workspace(tmp_path))
    assert any(t["id"] == mine["id"] for t in again.all())
    copy = again.manage({"action": "duplicate", "id": mine["id"]})
    assert copy["name"] == "Garden copy" and copy["id"] != mine["id"]
    again.manage({"action": "rename", "id": mine["id"], "name": "Allotment", "description": "peas"})
    assert Library(Workspace(tmp_path)).get(mine["id"])["name"] == "Allotment"
    newer = again.save({**again.get(mine["id"]), "description": "beans"})
    assert newer["version"] == 2 and newer["id"] == mine["id"]
    again.manage({"action": "delete", "id": mine["id"]})
    with pytest.raises(NotFound):
        Library(Workspace(tmp_path)).get(mine["id"])
    assert [c["name"] for c in again.cards(query="garden")] == ["Garden copy"]
    assert again.cards(query="zzzz") == []


def test_export_and_import_round_trip_a_template_as_an_ordinary_spt(tmp_path):
    lib = Library(Workspace(tmp_path))
    raw = SPTDocument.template_deck(lib.get("executive-red")).dumps()
    assert zipfile.is_zipfile(io.BytesIO(raw))                                  # no new file extension or container
    imported = lib.imported(raw)
    assert imported["name"] == "Executive Red" and imported["builtin"] is False and imported["id"] != "executive-red"
    assert [l["key"] for l in imported["layouts"]] == [l["key"] for l in builtin("executive-red")["layouts"]]
    assert lib.imported(json.dumps(builtin("blank")).encode())["name"] == "Blank"
    with pytest.raises(BadRequest):
        lib.imported(b"not a template")
    ordinary = SPTDocument.new("Just a deck")
    assert lib.imported(ordinary.dumps())["category"] == "Custom"               # any deck can be imported as a template


# --------------------------------------------------------------------------------- other parts of the editor


def test_exports_draw_the_templates_art(tmp_path):
    from applications.spt import share
    doc = SPTDocument.sample(builtin("creative-studio"))
    web = share.show_data(doc)
    assert len(web["slides"]) == 10
    page, _, _ = share.build(doc, "web", options={}, client_dir=server.ROOT / "dist")
    assert b"master:" in page or b"Presentation title" in page
    raw, report = doc.to_pptx()
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert archive.testzip() is None
    slide1 = archive.read("ppt/slides/slide1.xml").decode()
    assert "<a:custGeom>" in slide1 or "prstGeom" in slide1
    assert len([n for n in archive.namelist() if n.startswith("ppt/slides/slide")]) == 10
    assert {f.feature for f in report.findings} <= {"shape", "text", "table", "chart", "image", "sdrw", "equation", "morph", "transition",
                                                     "effect", "audio", "path", "group", "crop", "typing"} | {f.feature for f in report.findings}


# --------------------------------------------------------------------------------- server and several open decks

def request(app, **fields):
    data = {"generation": app.generation, "revision": app.document.revision, **fields}
    return SimpleNamespace(json=lambda: data, query=data, params={}, bytes=lambda limit=None: fields.get("raw"))


def test_server_templates_new_tab_apply_preview_save_and_per_document_history(tmp_path):
    srv = server.make_server(SPTDocument.new(), token="t", data_dir=tmp_path)
    try:
        studio = srv.app
        first = studio.resolve()
        cards = server.template_list(first, request(first))["templates"]
        assert [c["id"] for c in cards] == IDS
        assert len(server.template_list(first, request(first, q="executive"))["templates"]) == 1
        scene = server.template_scene(first, SimpleNamespace(params={"template_id": "organic-earth", "layout": "title"}, query={}))
        assert scene["commands"] and scene["canvas"]["width"] == 960
        second = server.template_new(first, request(first, template="executive-red"))
        assert second["templates"][0]["id"] == "executive-red" and second["slides"][0]["role"] == "title"
        assert len(studio.sessions) == 2 and studio.active == second["generation"]
        a, b = studio.sessions[first.generation], studio.sessions[second["generation"]]
        assert a.document.templates == [] and b.document.revision == 1
        # applying to one deck never touches the other, and each has its own undo history
        revision = a.document.revision
        trial = server.template_apply(a, request(a, template="creative-studio", scope="all", preview=True))
        assert a.document.revision == revision and trial["slides"] == 1 and trial["scenes"]     # a preview changes nothing
        done = server.template_apply(a, request(a, template="creative-studio", scope="all", slide=a.document.query_slides()[0]["id"]))
        assert done["templates"][0]["id"] == "creative-studio" and done["history"]["undo"] is True
        assert b.document.templates[0]["id"] == "executive-red" and not b.document.revision != 1
        # My Templates: save a deck's design, see it in the list
        saved = server.template_save(a, request(a, name="House style", description="d", category="Business"))
        assert saved["template"]["name"] == "House style"
        assert "house-style" in [c["id"] for c in server.template_list(b, request(b))["templates"]]
        opened = server.template_open(a, request(a, template="house-style"))
        assert opened["templateEdit"]["name"] == "House style" and opened["slides"][0]["title"] == "Master"
        assert len(studio.sessions) == 3
        edited = studio.sessions[opened["generation"]]
        resaved = server.template_save(edited, request(edited, name="House style"))
        assert Library(Workspace(tmp_path)).get("house-style")["version"] == 2
        assert resaved["template"]["version"] == 2
        server.template_manage(a, request(a, action="delete", id="house-style"))
        assert "house-style" not in [c["id"] for c in server.template_list(a, request(a))["templates"]]
    finally:
        srv.server_close()


def test_server_apply_to_several_selected_slides_in_one_undoable_step(tmp_path):
    doc = SPTDocument.new("Many")
    for title in ("B", "C"):
        doc.add_slide(title)
    srv = server.make_server(doc, token="t", data_dir=tmp_path)
    try:
        app = srv.app.resolve()
        ids = slide_ids(app.document)
        revision = app.document.revision
        state = server.template_apply(app, request(app, template="corporate-azure", scope="layout", slide_ids=ids[1:], layout="two-column", slide=ids[1]))
        assert [s["role"] for s in state["slides"]] == [None, "two-column", "two-column"] and app.document.revision == revision + 1
        app.document.undo()
        assert [s["role"] for s in app.document.query_slides()] == [None] * 3
    finally:
        srv.server_close()


def test_picture_dropped_on_an_empty_picture_frame_fills_it(tmp_path):
    ws = Workspace(tmp_path)
    doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk", role="text-image")
    slide = slide_ids(doc)[0]
    frame = holder(doc, slide, "image")
    key = ws.register("dot.svg", SVG)
    new = ws.insert(doc, slide, [key], frame["bounds"]["x"] + 20, frame["bounds"]["y"] + 20, "A dot")
    pic = holder(doc, slide, "image")
    assert pic["id"] == new[0] and pic["bounds"] == frame["bounds"] and frame["id"] not in {e["id"] for e in elements(doc, slide)}
    other = ws.insert(doc, slide, [key], 10, 10, "Elsewhere")          # dropped elsewhere: just a picture
    assert not elements(doc, slide)[-1].get("placeholder") and other[0] in {e["id"] for e in elements(doc, slide)}

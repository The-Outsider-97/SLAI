"""Text boxes that grow with their words, typing effects, and corrections folded into the edit before them."""

import pytest

from src.utils.presentation_formats.spt_effects import TYPING, catalog
from src.utils.presentation_formats.spt_container import loads_package
from src.utils.presentation_formats.utils.spt_errors import ConflictError, ValidationError
from src.utils.spt import SPTDocument

BOX = "33333333-3333-4333-8333-333333333333"
SHAPE = "44444444-4444-4444-8444-444444444444"


def deck(text="Hello brave new world\nSecond line here"):
    doc = SPTDocument.new("Text")
    slide = doc.query_slides()[0]["id"]
    doc.apply([
        {"op": "insert_object", "slide_id": slide, "element_id": BOX, "kind": "text", "text": text,
         "bounds": {"x": 40, "y": 40, "width": 400, "height": 30}, "style": {"text_fit": "grow"}},
        {"op": "insert_object", "slide_id": slide, "element_id": SHAPE, "kind": "shape",
         "bounds": {"x": 40, "y": 200, "width": 100, "height": 60}},
    ])
    return doc, slide


def typing(doc, slide, effect, **options):
    doc.apply([{"op": "add_effect", "slide_id": slide, "element_id": BOX, "effect": effect, **options}])
    return doc.slide_details(slide)["timeline"]["tracks"][-1]


def requires(doc):
    return loads_package(doc.dumps()).manifest["requires"]


def test_new(subtests):
    with subtests.test("a text box can grow with its text and the file says so"):
        doc, _ = deck()
        assert doc._data["elements"][BOX]["style"]["text_fit"] == "grow"
        assert "growing-text" in requires(doc)
        assert SPTDocument.from_bytes(doc.dumps()).dumps() == doc.dumps()
        plain = SPTDocument.new("Plain")
        assert "growing-text" not in requires(plain)
    with subtests.test("typing effects count letters words or lines"):
        doc, slide = deck()
        assert {e["name"] for e in catalog() if e.get("text")} == set(TYPING)
        for name, unit in TYPING.items():
            track = typing(doc, slide, name, duration=2)
            assert (track["property"], track["unit"]) == ("typing", unit)
            assert track["cursor"] is (unit != "line")
        assert "text-typing" in requires(doc)
        again = SPTDocument.from_bytes(doc.dumps())
        assert len(again.slide_details(slide)["timeline"]["tracks"]) == len(TYPING)
    with subtests.test("nothing to amend after an undo or in a new deck"):
        grow = {"op": "update_element", "element_id": BOX, "updates": {"bounds": {"x": 40, "y": 40, "width": 400, "height": 90}}}
        with pytest.raises(ConflictError):
            SPTDocument.new("Empty").apply([{"op": "rename_presentation", "title": "x"}], amend=True)
        doc, _ = deck()
        doc.apply([{"op": "set_text", "element_id": BOX, "text": "Changed"}])
        doc.undo()
        with pytest.raises(ConflictError):
            doc.apply([grow], expected_revision=doc.revision, amend=True)
        doc, _ = deck()
        with pytest.raises(ValidationError):  # only the measured height of a growing box may be folded in
            doc.apply([{"op": "rename_presentation", "title": "x"}], expected_revision=doc.revision, amend=True)


def test_compile_slide(subtests):
    with subtests.test("typing reaches the screen and erasing runs the other way"):
        doc, slide = deck()
        typing(doc, slide, "type-words", duration=4, trigger="absolute")
        shown = [next(c for c in doc.compile_slide(slide, time_seconds=t)["commands"] if c["id"] == BOX)["typing"]
                 for t in (0, 1, 2, 4, 9)]
        assert [round(s["progress"], 2) for s in shown] == [0, 0.25, 0.5, 1, 1]
        assert all(s["unit"] == "word" and s["cursor"] for s in shown)
        other, slide = deck()
        typing(other, slide, "erase-letters", duration=2, trigger="absolute")
        ends = [next(c for c in other.compile_slide(slide, time_seconds=t)["commands"] if c["id"] == BOX)["typing"]["progress"]
                for t in (0, 1, 2)]
        assert ends == [1, 0.5, 0]
    with subtests.test("a click effect hides the words until the click"):
        doc, slide = deck()
        typing(doc, slide, "type-letters", duration=1, trigger="on-click")
        box = lambda scene: next(c for c in scene["commands"] if c["id"] == BOX)
        assert box(doc.compile_slide(slide, time_seconds=5))["typing"]["progress"] == 0
        clicked = doc.compile_slide(slide, time_seconds=5, event_history=[{"kind": "click", "time": 1.0}])
        assert box(clicked)["typing"]["progress"] == 1


def test_apply(subtests):
    with subtests.test("typing needs words to type"):
        doc, slide = deck()
        with pytest.raises(ValidationError):
            doc.apply([{"op": "add_effect", "slide_id": slide, "element_id": SHAPE, "effect": "type-letters"}])
        with pytest.raises(ValidationError):
            doc.apply([{"op": "add_track", "slide_id": slide, "track": {
                "target_id": BOX, "property": "opacity", "unit": "word", "keyframes": [
                    {"offset": 0, "value": 0}, {"offset": 1, "value": 1}]}}])
    with subtests.test("an amended edit is one step to undo"):
        doc, slide = deck()
        before = doc.dumps()
        doc.apply([{"op": "set_text", "element_id": BOX, "text": "One\nTwo\nThree\nFour"}])
        doc.apply([{"op": "update_element", "element_id": BOX,
                    "updates": {"bounds": {"x": 40, "y": 40, "width": 400, "height": 110}}}],
                  expected_revision=doc.revision, amend=True)
        assert doc._data["elements"][BOX]["bounds"]["height"] == 110
        doc.undo()
        assert doc._data["elements"][BOX]["payload"]["paragraphs"][0]["runs"][0]["text"].startswith("Hello brave new world")
        assert doc._data["elements"][BOX]["bounds"]["height"] == 30
        doc.redo()
        assert doc._data["elements"][BOX]["bounds"]["height"] == 110
        assert before != doc.dumps()

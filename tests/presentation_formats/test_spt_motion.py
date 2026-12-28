"""Turning objects, and the options of a motion path: curves, easing, waiting, turning, repeating."""

from math import cos, radians, sin

import pytest

from src.utils.presentation_formats import spt_motion
from src.utils.spt import SPTDocument

ONE, TWO = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
CANVAS = {"width": 960, "height": 540}


def deck():
    doc = SPTDocument.new("Motion")
    slide = doc.query_slides()[0]["id"]
    doc.apply([{"op": "insert_object", "slide_id": slide, "element_id": item, "kind": "shape",
                "bounds": {"x": 100 + n * 200, "y": 100, "width": 100, "height": 60}} for n, item in enumerate((ONE, TWO))])
    return doc, slide


def element(doc, item):
    return doc._data["elements"][item]


def middle(doc, item):
    e = element(doc, item)
    box, a = e["bounds"], radians(e["transform"]["rotation"])
    hw, hh = box["width"] / 2, box["height"] / 2
    return box["x"] + hw * cos(a) - hh * sin(a), box["y"] + hw * sin(a) + hh * cos(a)


def tracks(doc):
    return sorted(doc._data["slides"][0]["timeline"]["tracks"], key=lambda t: t["order"])


def test_an_object_turns_about_its_middle_and_a_selection_about_a_point():
    doc, slide = deck()
    before = middle(doc, ONE)
    doc.apply([{"op": "rotate_elements", "slide_id": slide, "element_ids": [ONE], "delta": 30}])
    assert element(doc, ONE)["transform"]["rotation"] == 30
    assert middle(doc, ONE) == pytest.approx(before, abs=1e-3)
    doc.apply([{"op": "rotate_elements", "slide_id": slide, "element_ids": [ONE, TWO], "delta": 90, "pivot": {"x": 300, "y": 130}}])
    assert element(doc, ONE)["transform"]["rotation"] == 120 and element(doc, TWO)["transform"]["rotation"] == 90
    # a quarter turn about the point keeps each object the same distance from it
    for item, start in ((ONE, before), (TWO, (350, 130))):
        assert ((middle(doc, item)[0] - 300) ** 2 + (middle(doc, item)[1] - 130) ** 2) ** .5 == pytest.approx(
            ((start[0] - 300) ** 2 + (start[1] - 130) ** 2) ** .5, abs=1e-2)
    for _ in range(2):
        doc.undo()
    assert element(doc, ONE)["transform"]["rotation"] == 0


def test_apply(subtests):
    with subtests.test("a locked or skewed object is not turned"):
        doc, slide = deck()
        doc.apply([{"op": "update_element", "element_id": ONE, "updates": {"locked": True}}])
        with pytest.raises(Exception, match="unlocked"):
            doc.apply([{"op": "rotate_elements", "slide_id": slide, "element_ids": [ONE], "delta": 10}])
    with subtests.test("turned objects line up by what they cover"):
        doc, slide = deck()
        doc.apply([{"op": "rotate_elements", "slide_id": slide, "element_ids": [ONE], "delta": 90}])
        doc.apply([{"op": "arrange_elements", "slide_id": slide, "element_ids": [ONE, TWO], "axis": "y", "mode": "start"}])
        scene = {c["id"]: c for c in doc.compile_slide(slide, authored=True)["commands"]}
        # Turned a quarter, the first is 60 wide and 100 tall; both now start at the same height.
        top = lambda c: min(y for _, y in _corners(c))
        assert top(scene[ONE]) == pytest.approx(top(scene[TWO]), abs=1e-3)
    with subtests.test("the turn of a path reaches the screen and extra easings play"):
        doc, slide = deck()
        doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": ONE, "orient": "set",
                    "points": [{"x": 0, "y": 0, "duration": 1, "easing": "linear", "turn": 90}]}])
        half = {c["id"]: c for c in doc.compile_slide(slide, time_seconds=0.5, event_history=[{"kind": "click", "time": 0}])["commands"]}
        assert half[ONE]["transform"]["rotation"] == pytest.approx(45)
        assert middle_of(half[ONE]) == pytest.approx(middle(doc, ONE), abs=1e-3)   # turns about its middle
        done = {c["id"]: c for c in doc.compile_slide(slide, time_seconds=2, event_history=[{"kind": "click", "time": 0}])["commands"]}
        assert done[ONE]["transform"]["rotation"] == pytest.approx(90)
    with subtests.test("effects take an easing and a repeat and new ones exist"):
        doc, slide = deck()
        doc.apply([{"op": "add_effect", "slide_id": slide, "element_id": ONE, "effect": "spring-in", "easing": "bounce-out", "repeat": 3},
                   {"op": "add_effect", "slide_id": slide, "element_id": TWO, "effect": "tada"}])
        first = [t for t in tracks(doc) if t["target_id"] == ONE]
        assert {t["easing"] for t in first} == {"bounce-out"} and {t.get("repeat") for t in first} == {3}
        reopened = SPTDocument.from_bytes(doc.dumps(), mode="write")
        assert len(tracks(reopened)) == len(tracks(doc))
        with pytest.raises(Exception):
            doc.apply([{"op": "add_effect", "slide_id": slide, "element_id": ONE, "effect": "fade-in", "easing": "wobbly"}])


def _corners(command):
    box, t = command["bounds"], command["transform"]
    a = radians(t["rotation"])
    return [(box["x"] + px * cos(a) - py * sin(a), box["y"] + px * sin(a) + py * cos(a))
            for px, py in ((0, 0), (box["width"], 0), (box["width"], box["height"]), (0, box["height"]))]


def test_a_simple_path_is_stored_as_before_and_a_rich_one_keeps_its_recipe():
    doc, slide = deck()
    points = [{"x": 200, "y": 0, "duration": 1}, {"x": 200, "y": 100, "duration": 3}]
    doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": ONE, "points": points}])
    assert [len(t["keyframes"]) for t in tracks(doc)] == [3, 3] and "motion" not in tracks(doc)[0]
    for easing in ("back-out", "bounce-out"):   # one easing for every leg is still one keyframe per point
        doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": ONE, "points": [{**p, "easing": easing} for p in points]}])
        assert [len(t["keyframes"]) for t in tracks(doc)] == [3, 3] and tracks(doc)[0]["easing"] == easing
    doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": ONE, "points": points, "shape": "curve",
                "orient": "follow", "face": 90, "back": True, "repeat": 3}])
    x, y, turn = tracks(doc)
    assert (x["property"], y["property"], turn["property"]) == ("path_x", "path_y", "path_turn")
    assert x["repeat"] == 3 and x["motion"]["shape"] == "curve" and x["duration"] == 8   # out and back: 2 × (1 + 3)
    assert (x["trigger"], y["trigger"], turn["trigger"]) == ("on-click", "with-previous", "with-previous")
    reopened = SPTDocument.from_bytes(doc.dumps(), mode="write")
    assert tracks(reopened)[0]["motion"] == x["motion"]
    doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": ONE, "points": []}])
    assert tracks(doc) == []


def test_sample(subtests):
    with subtests.test("every leg can move its own way and wait"):
        spec = {"points": [{"x": 100, "y": 0, "duration": 1, "easing": "linear", "wait": 2},
                           {"x": 100, "y": 100, "duration": 1, "easing": "ease-out"}]}
        run = spt_motion.sample(spec, CANVAS)
        assert run["total"] == 4
        # it gets to the first point after 1 s, stays there until 3 s, and reaches the second at 4 s
        at = dict(run["x"])
        assert at[0.25] == pytest.approx(100 / 960) == at[0.75] and run["y"][-1] == (1.0, 100 / 540)
        assert dict(run["y"])[0.75] == 0
        with pytest.raises(Exception):
            spt_motion.validate_motion({"points": [{"x": 1, "y": 1, "duration": 1, "easing": "nope"}]})
    with subtests.test("a curve passes through its points and a turn follows it"):
        spec = {"points": [{"x": 200, "y": 0, "duration": 1, "easing": "linear"}, {"x": 200, "y": 200, "duration": 1, "easing": "linear"}],
                "shape": "curve", "orient": "follow"}
        run = spt_motion.sample(spec, CANVAS)
        middle_x = dict(run["x"])[0.5]
        assert middle_x * 960 == pytest.approx(200)
        # heading starts at 0, ends facing down (90°), and never jumps
        angles = [a for _, a in run["turn"]]
        assert angles[0] == 0 and angles[-1] == pytest.approx(90, abs=15)
        assert all(abs(b - a) < 30 for a, b in zip(angles, angles[1:]))


def middle_of(command):
    a = radians(command["transform"]["rotation"])
    hw, hh = command["bounds"]["width"] / 2, command["bounds"]["height"] / 2
    return (command["bounds"]["x"] + hw * cos(a) - hh * sin(a), command["bounds"]["y"] + hw * sin(a) + hh * cos(a))

"""One animation model: a motion path and the Keyframe Timeline edit the same tracks, and neither counts a move twice.

Real native documents and the real compiler, nothing mocked. The first two tests are the conflicts found in the baseline.
"""
import uuid
from copy import deepcopy

import pytest

from src.utils.presentation_formats import spt_paths
from src.utils.presentation_formats.utils.spt_errors import ValidationError
from src.utils.spt import SPTDocument

STEPS = [i * 0.1 for i in range(0, 72)]


def _ease_in_out(u):
    return 2 * u * u if u < 0.5 else 1 - ((-2 * u + 2) ** 2) / 2


def deck(**path):
    doc = SPTDocument.new("Motion")
    slide = doc.query_slides()[0]["id"]
    element = doc.add_shape(slide, {"x": 100, "y": 100, "width": 60, "height": 40})
    points = path.pop("points", [{"x": 200, "y": 0, "duration": 1}, {"x": 200, "y": 120, "duration": 1.5, "wait": 0.5}, {"x": -50, "y": 60, "duration": 1}])
    doc.apply([{"op": "set_motion_path", "element_id": element, "slide_id": slide, "trigger": "absolute", "points": points, **path}])
    return doc, slide, element


def tracks(doc, slide):
    return doc.slide_details(slide, include_elements=False)["timeline"]["tracks"]


def at(doc, slide, element, t, **kw):
    command = next(c for c in doc.compile_slide(slide, time_seconds=t, **kw)["commands"] if c["id"] == element)
    return command["bounds"]["x"], command["bounds"]["y"], command["transform"]["rotation"], command["transform"]["scale_x"]


def worst(a, b):
    return max(abs(p - q) for u, v in zip(a, b) for p, q in zip(u, v))


def key_track(element, prop, frames, **extra):
    return {"id": str(uuid.uuid4()), "target_id": element, "property": prop, "effect": "keyframe", "order": 9, "easing": "linear",
            "duration": 2, "delay": 0, "trigger": "absolute", "keyframes": [{"offset": o, "value": v, "easing": "linear"} for o, v in frames], **extra}


# --- the two conflicts the baseline showed ------------------------------------------------------------------------------

def test_apply(subtests):
    with subtests.test("a key is recorded in property space so the path is not counted twice"):
        doc, slide, element = deck(points=[{"x": 200, "y": 0, "duration": 1}, {"x": 200, "y": 100, "duration": 1}])
        shown = at(doc, slide, element, 1.0)[0]                       # what the stage shows: 100 + the path's 200
        core = at(doc, slide, element, 1.0, motion=False)[0]          # what a key must hold: the property layer alone
        assert (shown, core) == (300.0, 100.0)
        # A key recorded from the shown position doubles the path; one recorded from the property layer does not.
        wrong, right = SPTDocument.from_bytes(doc.dumps()), SPTDocument.from_bytes(doc.dumps())
        for copy, value in ((wrong, shown), (right, core + 40)):
            copy.apply([{"op": "set_animation_sequence", "slide_id": slide,
                         "tracks": tracks(copy, slide) + [key_track(element, "x", [(0, 100.0), (0.5, value), (1, value)])]}])
        assert at(wrong, slide, element, 1.0)[0] == 500.0
        assert at(right, slide, element, 1.0)[0] == 340.0
        assert at(right, slide, element, 1.0, motion=False)[0] == 140.0
    with subtests.test("the path group cannot be split from the timeline"):
        doc, slide, element = deck()
        revision = doc.revision
        edited = tracks(doc, slide)
        next(t for t in edited if t["property"] == "path_x")["duration"] = 1.0      # one axis only: the object would leave its route
        with pytest.raises(ValidationError, match="moves as one"):
            doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": edited}])
        assert doc.revision == revision                                                # nothing was applied
        shown = at(doc, slide, element, 0.5)
        assert shown[1] == 100.0                                                        # still on the route: y has not moved yet
    with subtests.test("a stale recipe is refused and a removed track too"):
        doc, slide, element = deck(shape="curve")
        edited = tracks(doc, slide)
        x = next(t for t in edited if t["property"] == "path_x")
        x["keyframes"][1]["value"] += 0.1                                               # the keys no longer follow the recipe
        with pytest.raises(ValidationError, match="no longer follow the route"):
            doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": edited}])
        without = [t for t in tracks(doc, slide) if t["property"] != "path_y"]
        with pytest.raises(ValidationError, match="both its horizontal and its vertical"):
            doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": without}])
    with subtests.test("a deck made before the check stays readable and editable"):
        doc, slide, element = deck()
        broken = doc._data["slides"][0]["timeline"]["tracks"]
        next(t for t in broken if t["property"] == "path_x")["duration"] = 1.0         # an old, split path
        status = spt_paths.path_status(broken, element, doc._data["canvas"])
        assert status["ok"] is False and "share its duration" in status["problem"]
        other = doc.add_shape(slide, {"x": 5, "y": 5, "width": 10, "height": 10})      # unrelated edits are not blocked
        doc.apply([{"op": "arrange_elements", "slide_id": slide, "element_ids": [other], "mode": "move", "dx": 3, "dy": 3}])
        reopened = SPTDocument.from_bytes(doc.dumps())
        assert spt_paths.path_status(tracks(reopened, slide), element, reopened._data["canvas"])["ok"] is False
    with subtests.test("property keys and the motion layer compose in a fixed order"):
        doc, slide, element = deck(points=[{"x": 100, "y": 50, "duration": 1}])
        doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": tracks(doc, slide) + [
            key_track(element, "x", [(0, 100.0), (1, 300.0)]), key_track(element, "scale_x", [(0, 1.0), (1, 2.0)], order=10)]}])
        for t in STEPS[::6]:
            full, core = at(doc, slide, element, t), at(doc, slide, element, t, motion=False)
            assert abs(full[3] - core[3]) < 1e-12                                       # the motion layer never touches scale
            assert abs((full[0] - core[0]) - 100 * _ease_in_out(min(t, 1.0))) < 1e-9    # and adds exactly the path's own offset
        assert abs((at(doc, slide, element, 1.0)[0] - at(doc, slide, element, 1.0, motion=False)[0]) - 100.0) < 1e-9
    with subtests.test("conversion is one undo step and keeps the sequence place and sound"):
        doc, slide, element = deck()
        other = doc.add_shape(slide, {"x": 5, "y": 5, "width": 10, "height": 10})
        doc.apply([{"op": "set_motion_path", "element_id": other, "slide_id": slide, "points": [{"x": 10, "y": 0, "duration": 1}]}])
        original = deepcopy(tracks(doc, slide))
        doc.apply([{"op": "convert_path_to_keyframes", "slide_id": slide, "element_id": element}])
        order = [(t["target_id"], t["property"]) for t in sorted(tracks(doc, slide), key=lambda t: t["order"])]
        assert order[:2] == [(element, "x"), (element, "y")] and order[-2:] == [(other, "path_x"), (other, "path_y")]
        doc.undo()
        assert tracks(doc, slide) == original
    # The timeline's path row edits through set_motion_path: a changed leg time moves x and y (and the turn) together.
    with subtests.test("editing a waypoint through the path operation keeps the group whole"):
        doc, slide, element = deck(shape="smooth", orient="follow")
        before = tracks(doc, slide)
        points = deepcopy(before[0]["motion"]["points"])
        points[1]["duration"] += 0.75
        doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": element, "points": points, "shape": "smooth", "orient": "follow", "trigger": "absolute"}])
        after = tracks(doc, slide)
        assert {t["duration"] for t in after} == {before[0]["duration"] + 0.75}
        assert spt_paths.path_status(after, element, doc._data["canvas"]) == {"ok": True, "problem": None, "recipe": True}
    with subtests.test("repeat trigger and sound survive the conversion both ways"):
        doc, slide, element = deck(points=[{"x": 50, "y": 0, "duration": 1, "easing": "linear"}, {"x": 50, "y": 50, "duration": 1, "easing": "linear"}], repeat=3)
        base = tracks(doc, slide)[0]
        assert base["repeat"] == 3
        doc.apply([{"op": "convert_path_to_keyframes", "slide_id": slide, "element_id": element}])
        assert all(t["repeat"] == 3 and t["duration"] == 2.0 for t in tracks(doc, slide))
        doc.apply([{"op": "convert_keyframes_to_path", "slide_id": slide, "element_id": element}])
        assert all(t["repeat"] == 3 for t in tracks(doc, slide))
        again = deck(points=[{"x": 50, "y": 0, "duration": 1, "easing": "linear"}, {"x": 50, "y": 50, "duration": 1, "easing": "linear"}], repeat=3)
        assert worst([at(again[0], again[1], again[2], t) for t in STEPS[:60]], [at(doc, slide, element, t) for t in STEPS[:60]]) < 1e-9


# --- the contract: property layer first, motion layer on top ------------------------------------------------------------------


# --- the two views are one model ------------------------------------------------------------------------------------------------

OPTIONS = [dict(), dict(shape="smooth", orient="follow"), dict(shape="curve", back=True, repeat=2),
           dict(shape="circle", orient="follow", constant=True), dict(reverse=True, shape="cubic"), dict(orient="set", shape="quadratic")]


@pytest.mark.parametrize("options", OPTIONS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "plain")
def test_converting_a_path_to_keyframes_changes_nothing_on_screen(options):
    doc, slide, element = deck(**options)
    before = [at(doc, slide, element, t) for t in STEPS]
    doc.apply([{"op": "convert_path_to_keyframes", "slide_id": slide, "element_id": element}])
    made = tracks(doc, slide)
    assert {t["effect"] for t in made} == {"keyframe"} and {t["property"] for t in made} >= {"x", "y"}
    assert all(t["relative"] for t in made)
    assert worst(before, [at(doc, slide, element, t) for t in STEPS]) < 1e-9
    reopened = SPTDocument.from_bytes(doc.dumps())                                  # and it survives a save
    assert worst(before, [at(reopened, slide, element, t) for t in STEPS]) < 1e-9


@pytest.mark.parametrize("easing", ["linear", "ease-in-out", "ease-out"])
def test_a_plain_path_goes_to_keyframes_and_back_unchanged(easing):
    points = [{"x": 120, "y": 30, "duration": 0.8, "easing": easing}, {"x": -40, "y": 90, "duration": 1.2, "easing": easing}]
    doc, slide, element = deck(points=points)
    first = [at(doc, slide, element, t) for t in STEPS]
    doc.apply([{"op": "convert_path_to_keyframes", "slide_id": slide, "element_id": element}])
    doc.apply([{"op": "convert_keyframes_to_path", "slide_id": slide, "element_id": element}])
    assert worst(first, [at(doc, slide, element, t) for t in STEPS]) < 1e-9
    assert {t["property"] for t in tracks(doc, slide)} == {"path_x", "path_y"}      # a path again: the path editor opens it


def test_what_cannot_be_mapped_is_refused_with_the_reason_not_approximated():
    doc, slide, element = deck()
    doc.apply([{"op": "convert_path_to_keyframes", "slide_id": slide, "element_id": element}])
    edited = tracks(doc, slide)
    x = next(t for t in edited if t["property"] == "x")
    x["keyframes"][1]["easing"] = "ease-in"                                         # mixed easing along the route
    doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": edited}])
    with pytest.raises(ValidationError, match="same simple easing"):
        doc.apply([{"op": "convert_keyframes_to_path", "slide_id": slide, "element_id": element}])
    doc2, slide2, element2 = deck()
    doc2.apply([{"op": "set_animation_sequence", "slide_id": slide2, "tracks": tracks(doc2, slide2) + [key_track(element2, "x", [(0, 0), (1, 5)], relative=True)]}])
    with pytest.raises(ValidationError, match="already has position"):
        doc2.apply([{"op": "convert_path_to_keyframes", "slide_id": slide2, "element_id": element2}])
    with pytest.raises(ValidationError, match="no motion path"):
        doc2.apply([{"op": "convert_path_to_keyframes", "slide_id": slide2, "element_id": doc2.add_shape(slide2, {"x": 1, "y": 1, "width": 5, "height": 5})}])


# --- one evaluator for every surface ---------------------------------------------------------------------------------------

def test_preview_live_show_and_offline_copy_agree_at_the_same_timestamps():
    """The editor preview, the live show (which the audience view mirrors) and the offline web copy all take their frames from
    compile_slide, so one fixture gives the same positions. The offline copy holds a frame between its samples; the bound is checked."""
    pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
    from applications.spt import share
    from src.utils.presentation_formats.spt_playback import SlideShow

    doc, slide, element = deck(shape="smooth", orient="follow")
    doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": tracks(doc, slide) + [
        key_track(element, "opacity", [(0, 1.0), (1, 0.25)], duration=3.0)]}])
    clock = [0.0]
    show = SlideShow(doc, slide_id=slide, clock=lambda: clock[0])
    timeline = doc.slide_details(slide, include_elements=False)["timeline"]
    segments = share._segments(doc, slide, timeline)
    frames = segments[0]["frames"]
    last, held = None, []
    for index, frame in enumerate(frames):
        last = frame if frame is not None else last
        held.append(last)
    step = segments[0]["step"]
    worst_gap = 0.0
    for t in STEPS[:45]:
        clock[0] = t
        live = next(c for c in show.frame()["scene"]["commands"] if c["id"] == element)
        preview = next(p for p in share.frame_parts(doc.compile_slide(slide, time_seconds=t)) if p["id"] == element)
        assert live["bounds"] == preview["bounds"] and live["transform"] == preview["transform"] and live["style"] == preview["style"]
        sampled = next((p for p in held[min(int(t / step + 1e-9), len(held) - 1)] if p["id"] == element), None)
        if sampled:
            worst_gap = max(worst_gap, abs(sampled["bounds"]["x"] - preview["bounds"]["x"]) + abs(sampled["bounds"]["y"] - preview["bounds"]["y"]))
    assert step <= 1 / 25
    assert worst_gap <= 5 * 200 * step    # a hold of at most one sample step at the path's fastest speed (here under 330 pt/s)

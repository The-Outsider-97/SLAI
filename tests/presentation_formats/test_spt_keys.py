"""Group editing of keyframes on real documents: identities, one undo per gesture, collisions, endpoints, reversal, easing,
copy and paste, the Animation Painter, presets, mute and synchronized groups."""
import uuid

import pytest

from src.utils.presentation_formats.utils.spt_errors import ConflictError, ValidationError
from src.utils.spt import SPTDocument


def deck(frames=((0, 0.0), (0.25, 40.0), (0.5, 100.0), (1, 160.0)), prop="x", duration=4.0, delay=1.0, **extra):
    doc = SPTDocument.new("Keys")
    slide = doc.query_slides()[0]["id"]
    one = doc.add_shape(slide, {"x": 100, "y": 100, "width": 60, "height": 40})
    two = doc.add_shape(slide, {"x": 300, "y": 200, "width": 60, "height": 40})
    track = {"id": str(uuid.uuid4()), "target_id": one, "property": prop, "effect": "keyframe", "order": 0, "easing": "linear",
             "duration": duration, "delay": delay, "trigger": "absolute",
             "keyframes": [{"offset": o, "value": v} for o, v in frames], **extra}
    doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": [track]}])
    return doc, slide, one, two, track["id"]


def tracks(doc, slide):
    return doc.slide_details(slide, include_elements=False)["timeline"]["tracks"]


def by_id(doc, slide, track_id):
    return next(t for t in tracks(doc, slide) if t["id"] == track_id)


def refs(doc, slide, track_id, *indexes):
    return [{"track_id": track_id, "key_id": f"#{i}"} for i in indexes]


def times(track):
    return [round(track["delay"] + k["offset"] * track["duration"], 6) for k in track["keyframes"]]


def test_apply(subtests):
    with subtests.test("keys get stable identities and move in slide time"):
        doc, slide, one, two, tid = deck()
        assert times(by_id(doc, slide, tid)) == [1.0, 2.0, 3.0, 5.0]
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 0.5, "keys": refs(doc, slide, tid, 1, 2)}])
        track = by_id(doc, slide, tid)
        assert times(track) == [1.0, 2.5, 3.5, 5.0]
        ids = [k["id"] for k in track["keyframes"]]
        assert len(set(ids)) == 4
        # the identities survive the next edit, a save and a reopen
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 0.25, "keys": [{"track_id": tid, "key_id": ids[1]}]}])
        again = SPTDocument.from_bytes(doc.dumps())
        assert [k["id"] for k in by_id(again, slide, tid)["keyframes"]] == ids
        assert times(by_id(again, slide, tid)) == [1.0, 2.75, 3.5, 5.0]
    with subtests.test("one gesture is one undo step"):
        doc, slide, one, two, tid = deck()
        before = by_id(doc, slide, tid)
        revision = doc.revision
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "scale", "factor": 2, "anchor": 1.0, "keys": refs(doc, slide, tid, 0, 1, 2, 3)}])
        assert doc.revision == revision + 1
        assert times(by_id(doc, slide, tid)) == [1.0, 3.0, 5.0, 9.0]
        doc.undo()                                                    # one undo takes the whole stretch back
        assert times(by_id(doc, slide, tid)) == [1.0, 2.0, 3.0, 5.0]
        assert [k["value"] for k in by_id(doc, slide, tid)["keyframes"]] == [k["value"] for k in before["keyframes"]]
        assert by_id(doc, slide, tid)["duration"] == before["duration"] and by_id(doc, slide, tid)["delay"] == before["delay"]
    with subtests.test("dragging past an end trims the track without moving other keys"):
        doc, slide, one, two, tid = deck()
        # the first key is dragged to the right of the second: the track now starts at the old second key
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 1.5, "keys": refs(doc, slide, tid, 0)}])
        track = by_id(doc, slide, tid)
        assert times(track) == [2.0, 2.5, 3.0, 5.0]
        assert track["keyframes"][0]["offset"] == 0.0 and track["keyframes"][-1]["offset"] == 1.0
        assert track["delay"] == pytest.approx(2.0)
        assert track["duration"] == pytest.approx(3.0)
    with subtests.test("negative time collisions and too close ends are refused and change nothing"):
        doc, slide, one, two, tid = deck()
        revision = doc.revision
        with pytest.raises(ValidationError, match="before the start"):
            doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": -1.5, "keys": refs(doc, slide, tid, 0)}])
        with pytest.raises(ConflictError, match="same time"):
            doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 1.0, "keys": refs(doc, slide, tid, 1)}])
        with pytest.raises(ValidationError, match="at least"):
            doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "scale", "factor": 0.01, "anchor": 1.0, "keys": refs(doc, slide, tid, 0, 1, 2, 3)}])
        assert doc.revision == revision
        # asked to replace, the key that is landed on goes
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 1.0, "on_collision": "replace", "keys": refs(doc, slide, tid, 1)}])
        track = by_id(doc, slide, tid)
        assert times(track) == [1.0, 3.0, 5.0] and [k["value"] for k in track["keyframes"]] == [0.0, 40.0, 160.0]
    with subtests.test("delete trims ends and removes a track left with one key"):
        doc, slide, one, two, tid = deck()
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "delete", "keys": refs(doc, slide, tid, 0)}])
        track = by_id(doc, slide, tid)
        assert times(track) == [2.0, 3.0, 5.0] and track["delay"] == pytest.approx(2.0)      # the others stayed where they were
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "delete", "keys": [{"track_id": tid, "key_id": k["id"]} for k in track["keyframes"][:2]]}])
        assert not any(t["id"] == tid for t in tracks(doc, slide))
    with subtests.test("duplicate makes new identities and reverse mirrors values and eases"):
        doc, slide, one, two, tid = deck(frames=((0, 0.0), (0.5, 100.0), (1, 160.0)))
        track = by_id(doc, slide, tid)
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "easing", "easing": "ease-in", "keys": refs(doc, slide, tid, 0)}])
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "reverse", "keys": refs(doc, slide, tid, 0, 1, 2)}])
        track = by_id(doc, slide, tid)
        assert [k["value"] for k in track["keyframes"]] == [160.0, 100.0, 0.0]
        assert track["keyframes"][-2].get("easing") == "ease-out"            # the ease-in segment now runs the other way
        before = len(track["keyframes"])
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "duplicate", "delta": 6.0, "keys": refs(doc, slide, tid, 0, 1)}])
        track = by_id(doc, slide, tid)
        assert len(track["keyframes"]) == before + 2 and len({k["id"] for k in track["keyframes"]}) == before + 2
    with subtests.test("easing per segment curves and discrete values"):
        doc, slide, one, two, tid = deck()
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "easing", "easing": "step", "keys": refs(doc, slide, tid, 1)}])
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "easing", "easing": "custom", "curve": [0.2, -0.5, 0.4, 1.4], "keys": refs(doc, slide, tid, 2)}])
        track = by_id(doc, slide, tid)
        assert track["keyframes"][1]["easing"] == "step" and track["keyframes"][2]["curve"] == [0.2, -0.5, 0.4, 1.4]
        with pytest.raises(ValidationError):                    # control points stay in bounds: time within 0..1, overshoot within -3..3
            doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "easing", "easing": "custom", "curve": [1.5, 0, 0.4, 1], "keys": refs(doc, slide, tid, 0)}])
        # a font switches at a key: only holding makes sense
        discrete, slide2, *_x, font = deck(frames=((0, "Arial"), (1, "Georgia")), prop="font_family", duration=1.0)
        with pytest.raises(ValidationError, match="can only hold"):
            discrete.apply([{"op": "edit_keys", "slide_id": slide2, "action": "easing", "easing": "linear", "keys": refs(discrete, slide2, font, 0)}])
        discrete.apply([{"op": "edit_keys", "slide_id": slide2, "action": "easing", "easing": "step", "keys": refs(discrete, slide2, font, 0)}])
    with subtests.test("a key moves to a compatible track and not to an incompatible one"):
        doc, slide, one, two, tid = deck()
        other = {"id": str(uuid.uuid4()), "target_id": one, "property": "y", "effect": "keyframe", "order": 1, "easing": "linear",
                 "duration": 2.0, "delay": 1.0, "trigger": "absolute", "keyframes": [{"offset": 0, "value": 0.0}, {"offset": 1, "value": 50.0}]}
        colour = {**other, "id": str(uuid.uuid4()), "property": "fill_color", "order": 2,
                  "keyframes": [{"offset": 0, "value": "#112233"}, {"offset": 1, "value": "#445566"}]}
        doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": tracks(doc, slide) + [other, colour]}])
        with pytest.raises(ValidationError, match="do not fit"):
            doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "retarget", "to_track": colour["id"], "keys": refs(doc, slide, tid, 1)}])
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "retarget", "to_track": other["id"], "keys": refs(doc, slide, tid, 1)}])
        assert 40.0 in [k["value"] for k in by_id(doc, slide, other["id"])["keyframes"]]
        assert 40.0 not in [k["value"] for k in by_id(doc, slide, tid)["keyframes"]]


def test_copy_and_paste_across_slides_with_relative_placement():
    doc, slide, one, two, tid = deck()
    items = [{"property": "x", "time": 0.0, "value": 100.0}, {"property": "x", "time": 1.0, "value": 150.0, "easing": "ease-out"},
             {"property": "opacity", "time": 0.0, "value": 0.0}, {"property": "opacity", "time": 1.0, "value": 1.0}]
    doc.apply([{"op": "paste_keys", "slide_id": slide, "element_id": two, "at": 2.0, "placement": "relative", "items": items}])
    mine = [t for t in tracks(doc, slide) if t["target_id"] == two]
    x = next(t for t in mine if t["property"] == "x")
    assert [k["value"] for k in x["keyframes"]] == [300.0, 350.0]            # started where the object is
    assert times(x) == [2.0, 3.0]
    assert x["keyframes"][1]["easing"] == "ease-out" and all(k["id"] for k in x["keyframes"])
    opacity = next(t for t in mine if t["property"] == "opacity")
    assert [k["value"] for k in opacity["keyframes"]] == [0.0, 1.0]
    # pasting into a track that exists adds keys instead of making a second track
    doc.apply([{"op": "paste_keys", "slide_id": slide, "element_id": two, "at": 3.5, "properties": ["x"], "items": items[:2]}])
    assert len([t for t in tracks(doc, slide) if t["target_id"] == two and t["property"] == "x"]) == 1
    # only compatible properties, chosen by the person
    with pytest.raises(ValidationError, match="none of the copied"):
        doc.apply([{"op": "paste_keys", "slide_id": slide, "element_id": two, "properties": ["rotation"], "items": items}])


def test_apply_2(subtests):
    with subtests.test("animation painter remaps every id and keeps timing"):
        doc, slide, one, two, tid = deck()
        doc.apply([{"op": "paint_animation", "slide_id": slide, "source_id": one, "target_ids": [two], "placement": "relative"}])
        copy = next(t for t in tracks(doc, slide) if t["target_id"] == two)
        source = by_id(doc, slide, tid)
        assert copy["id"] != tid and copy["duration"] == source["duration"] and copy["delay"] == source["delay"]
        assert len({k["id"] for k in copy["keyframes"]}) == 4 and not {k["id"] for k in copy["keyframes"]} & {k.get("id") for k in source["keyframes"]}
        assert [k["value"] for k in copy["keyframes"]] == [v + 200.0 for v in (0.0, 40.0, 100.0, 160.0)]        # from where the target sits
        with pytest.raises(ValidationError):
            doc.apply([{"op": "paint_animation", "slide_id": slide, "source_id": one, "target_ids": [one]}])
    with subtests.test("presets make editable keyframes with fresh ids"):
        doc, slide, one, two, tid = deck()
        doc.apply([{"op": "apply_motion_preset", "slide_id": slide, "element_ids": [one, two], "preset": "pop", "at": 0.5}])
        new = [t for t in tracks(doc, slide) if t["id"] != tid]
        assert len(new) == 4 and len({t["id"] for t in new}) == 4
        assert {t["target_id"] for t in new} == {one, two}
        assert all(t["effect"] == "keyframe" and t["delay"] == 0.5 for t in new)
        assert len({k["id"] for t in new for k in t["keyframes"]}) == sum(len(t["keyframes"]) for t in new)
        with pytest.raises(ValidationError):
            doc.apply([{"op": "apply_motion_preset", "slide_id": slide, "element_ids": [one], "preset": "nope"}])
    with subtests.test("effects and paths are not edited as keys and locked objects are refused"):
        doc, slide, one, two, tid = deck()
        doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": two, "trigger": "absolute", "points": [{"x": 80, "y": 0, "duration": 1}]}])
        path = next(t for t in tracks(doc, slide) if t["target_id"] == two and t["effect"] == "path")
        with pytest.raises(ValidationError, match="only keyframe tracks"):
            doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "delete", "keys": [{"track_id": path["id"], "key_id": "#0"}]}])
        doc.apply([{"op": "update_element", "element_id": one, "updates": {"locked": True}}])
        with pytest.raises(ConflictError, match="locked"):
            doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "delete", "keys": refs(doc, slide, tid, 1)}])
    with subtests.test("playback never changes the authored document"):
        doc, slide, one, two, tid = deck()
        doc.apply([{"op": "apply_motion_preset", "slide_id": slide, "element_ids": [two], "preset": "swing"}])
        before = doc.dumps()
        for t in (0.0, 0.7, 1.3, 2.9, 5.0, 12.0):
            doc.compile_slide(slide, time_seconds=t)
            doc.compile_slide(slide, time_seconds=t, reduced_motion=True)
        assert doc.dumps() == before
    with subtests.test("copy to another slide and a tab is just data"):
        doc, slide, one, two, tid = deck()
        other = doc.add_slide("Second")
        target = doc.add_shape(other["id"] if isinstance(other, dict) else other, {"x": 10, "y": 10, "width": 20, "height": 20})
        other_id = other["id"] if isinstance(other, dict) else other
        copied = [{"property": "x", "time": round(t - 1.0, 6), "value": v} for t, v in zip(times(by_id(doc, slide, tid)), (0.0, 40.0, 100.0, 160.0))]
        # the copy is plain data: it goes to a slide of the same deck, and (through the client) to another open presentation
        doc.apply([{"op": "paste_keys", "slide_id": other_id, "element_id": target, "at": 0.0, "items": copied}])
        track = next(t for t in tracks(doc, other_id) if t["target_id"] == target)
        assert [k["value"] for k in track["keyframes"]] == [0.0, 40.0, 100.0, 160.0] and times(track) == [0.0, 1.0, 2.0, 4.0]
        with pytest.raises(Exception):
            doc.apply([{"op": "paste_keys", "slide_id": slide, "element_id": target, "items": copied}])      # an object of another slide
    with subtests.test("trigger repeat reduced motion groups and save reopen after group edits"):
        doc, slide, one, two, tid = deck(repeat=3, trigger="after-previous")
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 0.25, "keys": refs(doc, slide, tid, 1)}])
        track = by_id(doc, slide, tid)
        assert track["repeat"] == 3 and track["trigger"] == "after-previous"                    # timing options survive a key edit
        doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": [one, two]}])
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "scale", "factor": 0.5, "anchor": 1.0, "keys": refs(doc, slide, tid, 0, 1, 2, 3)}])
        shown = lambda reduced: next(c for c in doc.compile_slide(slide, time_seconds=99.0, reduced_motion=reduced)["commands"] if c["id"] == one)["bounds"]["x"]
        assert shown(False) == shown(True) == 160.0                                              # reduced motion lands on the same final state
        again = SPTDocument.from_bytes(doc.dumps())
        assert by_id(again, slide, tid) == by_id(doc, slide, tid)
    with subtests.test("a morph track is left alone by key edits and cannot be edited as keys"):
        doc, slide, one, two, tid = deck()
        doc.add_morph(slide, one, two, delay=6.0, duration=1.0)
        morph = next(t for t in tracks(doc, slide) if t["property"] == "morph")
        doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 0.1, "keys": refs(doc, slide, tid, 1)}])
        kept = next(t for t in tracks(doc, slide) if t["id"] == morph["id"])
        assert kept["delay"] == 6.0 and kept["morph"]["to"] == two                              # the morph is exactly as it was
        with pytest.raises(ValidationError, match="only keyframe tracks"):
            doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "delete", "keys": [{"track_id": morph["id"], "key_id": "#0"}]}])


def test_mute_leaves_playback_and_synchronized_keys_follow_each_other():
    doc, slide, one, two, tid = deck()
    at = lambda t: next(c for c in doc.compile_slide(slide, time_seconds=t)["commands"] if c["id"] == one)["bounds"]["x"]
    assert at(5.0) == 160.0                                         # the last key's value
    shown = at(5.0)
    doc.apply([{"op": "update_tracks", "slide_id": slide, "track_ids": [tid], "updates": {"muted": True}}])
    assert at(5.0) == 100.0 and by_id(doc, slide, tid)["muted"] is True        # the object is where it was authored
    doc.apply([{"op": "update_tracks", "slide_id": slide, "track_ids": [tid], "updates": {"muted": False}}])
    assert at(5.0) == shown and "muted" not in by_id(doc, slide, tid)
    y = {"id": str(uuid.uuid4()), "target_id": one, "property": "y", "effect": "keyframe", "order": 1, "easing": "linear", "duration": 4.0,
         "delay": 1.0, "trigger": "absolute", "keyframes": [{"offset": o, "value": v} for o, v in ((0, 0.0), (0.25, 5.0), (1, 9.0))]}
    doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": tracks(doc, slide) + [y]}])
    doc.apply([{"op": "update_tracks", "slide_id": slide, "track_ids": [tid, y["id"]], "updates": {"sync": "pair"}}])
    doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 0.4, "keys": refs(doc, slide, tid, 1)}])
    assert times(by_id(doc, slide, tid))[1] == pytest.approx(2.4) and times(by_id(doc, slide, y["id"]))[1] == pytest.approx(2.4)
    doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 0.2, "linked": False, "keys": refs(doc, slide, tid, 1)}])
    assert times(by_id(doc, slide, y["id"]))[1] == pytest.approx(2.4)        # unlinked: the partner stays


def test_edited_keys_give_the_same_frames_in_preview_live_show_and_offline_copy():
    """§3.3: after multi-key edits (move, stretch, reverse, a hold segment) every surface takes the same timestamps from one
    compiler. The offline copy holds a frame between its samples, so its bound is one sample step at the fastest speed."""
    pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
    from applications.spt import share
    from src.utils.presentation_formats.spt_playback import SlideShow

    doc, slide, one, two, tid = deck(duration=3.0, delay=0.0)
    doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": 0.4, "keys": refs(doc, slide, tid, 1, 2)}])
    keys = [{"track_id": tid, "key_id": k["id"]} for k in by_id(doc, slide, tid)["keyframes"]]
    doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "scale", "factor": 1.25, "anchor": 0.0, "keys": keys}])
    doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "easing", "easing": "step", "keys": keys[:1]}])
    doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "reverse", "keys": keys}])
    clock = [0.0]
    show = SlideShow(doc, slide_id=slide, clock=lambda: clock[0])
    timeline = doc.slide_details(slide, include_elements=False)["timeline"]
    segments = share._segments(doc, slide, timeline)
    step, frames = segments[0]["step"], segments[0]["frames"]
    held, last = [], None
    for frame in frames:
        last = frame if frame is not None else last
        held.append(last)
    before = doc.dumps()
    worst = 0.0
    for t in [i * 0.1 for i in range(0, 50)]:
        clock[0] = t
        live = next(c for c in show.frame()["scene"]["commands"] if c["id"] == one)
        preview = next(p for p in share.frame_parts(doc.compile_slide(slide, time_seconds=t)) if p["id"] == one)
        assert live["bounds"] == preview["bounds"] and live["transform"] == preview["transform"]
        sampled = next((p for p in held[min(int(t / step + 1e-9), len(held) - 1)] if p["id"] == one), None)
        if sampled:
            worst = max(worst, abs(sampled["bounds"]["x"] - preview["bounds"]["x"]))
    assert step <= 1 / 25
    assert worst <= 200 * step * 3          # documented tolerance: three sample steps at 200 pt/s, hold segments can jump
    assert doc.dumps() == before            # playing, scrubbing and compiling never touch the authored base state

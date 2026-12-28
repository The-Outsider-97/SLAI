import io
import json
import zipfile
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt import design_review
from src.utils.presentation_formats.spt_timeline import evaluate_timeline
from src.utils.spt import ConflictError, SPTDocument, SPTError, ValidationError


def box(x=0, y=0, width=20, height=10):
    return {"x": x, "y": y, "width": width, "height": height}


def cue(eid, trigger="on-click", **options):
    return {
        "id": str(uuid4()),
        "target_id": eid,
        "property": "opacity",
        "trigger": trigger,
        "keyframes": [{"offset": 0, "value": 0}, {"offset": 1, "value": 1}],
        **options,
    }


def requirements(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return json.loads(archive.read("manifest.json"))["requires"]


def test_frame(subtests):
    # Byte identity of the compressed streams depends on the zlib build and is checked in test_spt_package_contract.py.
    with subtests.test("original release fixture round trips with its content"):
        raw = Path(__file__).with_name("fixtures").joinpath("legacy-1.0.spt").read_bytes()
        doc = SPTDocument.from_bytes(raw)
        assert (
            doc.start_show().frame()["scene"]["commands"][0]["payload"]["paragraphs"][0]["runs"][0][
                "text"
            ]
            == "Native legacy deck"
        )
    with subtests.test("all hidden still allows explicit start and reduced motion links"):
        doc = design_review()
        for slide in doc.query_slides():
            doc.apply([{"op": "update_slide", "slide_id": slide["id"], "updates": {"hidden": True}}])
        with pytest.raises(ValidationError, match="All slides are hidden"):
            doc.start_show()
        show = doc.start_show(slide_id=doc.query_slides()[0]["id"], reduced_motion=True)
        show.control("next")
        link = next(c for c in show.frame()["scene"]["commands"] if "action" in c)
        assert link["style"]["opacity"] == 1
        show.control("activate", target=link["id"])
        assert "transition" not in show.frame()


def test_query_slides(subtests):
    with subtests.test("static svg reports loss of links and timing"):
        doc = design_review()
        overview = doc.query_slides()[0]["id"]
        _, report = doc.to_svg(overview)
        assert {f.feature for f in report.findings} == {"slide-link", "animation"}
        with pytest.raises(SPTError):
            doc.to_svg(overview, strict=True)
    with subtests.test("stacking keeps reading order and preserves relative order within selection"):
        doc = SPTDocument.new()
        slide = doc.query_slides()[0]["id"]
        a, b, c = [doc.add_shape(slide, box()) for _ in range(3)]
        doc.apply(
            [{"op": "arrange_elements", "slide_id": slide, "element_ids": [c, a], "mode": "back"}]
        )
        assert [cmd["id"] for cmd in doc.compile_slide(slide)["commands"]] == [a, c, b]
        assert doc.slide_details(slide)["reading_order"] == [a, b, c]


@pytest.mark.parametrize("kind", ["cut", "fade", "push", "wipe", "cover", "reveal"])
def test_transition_uses_frozen_exit_and_expires(kind):
    doc = design_review()
    overview, detail, _ = [s["id"] for s in doc.query_slides()]
    now = [0.0]
    doc.apply(
        [
            {
                "op": "set_transition",
                "slide_id": detail,
                "transition": {
                    "kind": kind,
                    "duration": 0 if kind == "cut" else 1,
                    "direction": "right",
                },
            }
        ]
    )
    show = doc.start_show(clock=lambda: now[0])
    show.control("jump", target=detail)
    now[0] = 0.5
    frame = show.frame()
    if kind == "cut":
        assert "outgoing" not in frame
    else:
        assert frame["outgoing"]["slide_id"] == overview
        assert frame["transition"]["kind"] == kind and frame["transition"]["progress"] == 0.5
    now[0] = 1.0
    assert "outgoing" not in show.frame()


def test_plain_text_edit_keeps_rich_runs_and_trailing_paragraphs():
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    obj = doc.add_text(slide, "", box())
    paragraphs = [
        {
            "style": {},
            "runs": [
                {"text": "North ", "style": {"bold": True}},
                {"text": "entry", "style": {"italic": True}},
            ],
        },
        {"style": {"align": "right"}, "runs": [{"text": "Level 1", "style": {}}]},
    ]
    doc.apply(
        [
            {
                "op": "update_element",
                "element_id": obj,
                "updates": {"payload": {"paragraphs": paragraphs}},
            },
            {"op": "set_text", "element_id": obj, "text": "North garden entry\nDiagram\nLevel 1"},
        ]
    )
    result = doc.slide_details(slide)["elements"][0]["payload"]["paragraphs"]
    assert result[0]["runs"] == [
        {"text": "North garden ", "style": {"bold": True}},
        {"text": "entry", "style": {"italic": True}},
    ]
    assert result[-1] == paragraphs[-1]


def test_equal_order_clicks_follow_authored_order_and_seek_ignores_future_events():
    timeline = {
        "tracks": [cue("first"), cue("second"), cue("third", "after-previous")],
        "events": [],
    }
    clicks = [{"kind": "click", "time": t} for t in (1, 3)]

    def values(t, motion=False):
        state = evaluate_timeline(timeline, t, event_history=clicks, reduced_motion=motion)
        return [v["opacity"] for v in state.values()]

    assert values(0) == [0, 0, 0]
    assert values(1.5) == [0.5, 0, 0]
    assert values(3.5) == [1, 0.5, 0]
    assert values(4.5) == [1, 1, 0.5]
    assert values(1.5, True) == [1, 0, 0]
    assert values(3, True) == [1, 1, 1]
    with pytest.raises(ValidationError):
        evaluate_timeline(timeline, 5, event_history=list(reversed(clicks)))


def test_with_previous_respects_delayed_start_and_discrete_keyframes():
    frames = [
        {"offset": 0, "value": False},
        {"offset": 0.5, "value": True},
        {"offset": 1, "value": False},
    ]
    timeline = {
        "tracks": [
            cue("a", delay=2),
            cue("b", "with-previous", property="visible", easing="step", keyframes=frames),
        ]
    }
    events = [{"kind": "click", "time": 1}]
    assert evaluate_timeline(timeline, 3.49, event_history=events)["b"]["visible"] is False
    assert evaluate_timeline(timeline, 3.5, event_history=events)["b"]["visible"] is True
    assert evaluate_timeline(timeline, 4, event_history=events)["b"]["visible"] is False


def test_slide_links_feature_negotiation_reference_integrity_and_duplicate():
    doc = SPTDocument.new()
    home = doc.query_slides()[0]["id"]
    detail = doc.add_slide("Detail")
    link = doc.add_text(home, "Detail", box())
    assert requirements(doc.dumps()) == []

    def target(dest):
        return {"op": "set_slide_link", "element_id": link, "target_slide_id": dest}

    doc.apply([target(detail)])
    saved = doc.dumps()
    assert requirements(saved) == ["slide-links"]
    assert SPTDocument.from_bytes(saved).dumps() == saved
    with pytest.raises(SPTError, match="links to a missing slide"):
        doc.apply([{"op": "remove_slide", "slide_id": detail}])
    assert doc.dumps() == saved
    doc.apply([target(home), {"op": "duplicate_slide", "slide_id": home}])
    clone = doc.query_slides()[1]["id"]
    assert doc.slide_details(clone)["elements"][0]["action"] == {"slide_id": clone}
    doc.apply(
        [
            {"op": "remove_slide", "slide_id": clone},
            target(None),
            {"op": "remove_slide", "slide_id": detail},
        ]
    )
    assert requirements(doc.dumps()) == []


def test_show_navigation_restores_branch_point_and_never_mutates_file():
    doc = design_review()
    raw = doc.dumps()
    overview, detail, decision = (s["id"] for s in doc.query_slides())
    now = [0.0]
    show = doc.start_show(clock=lambda: now[0])
    link = next(c["id"] for c in show.frame()["scene"]["commands"] if "action" in c)
    assert "notes" not in show.frame()
    assert show.frame(presenter=True)["notes"]
    with pytest.raises(ValidationError):
        show.control("activate", target=link)
    show.control("next")
    now[0] = 1.0
    show.control("activate", target=link)
    assert show.frame()["slide_id"] == detail
    assert show.frame()["transition"]["kind"] == "fade"
    show.control("back")
    assert (show.slide_id, show.frame(presenter=True)["cue"]) == (overview, 1)
    show.control("next")
    assert show.slide_id == decision
    show.control("next")
    assert show.frame()["ended"]
    show.control("back")
    assert show.slide_id == decision and not show.frame()["ended"]
    show.control("blank")
    assert show.frame()["scene"] is None
    show.control("blank")
    assert show.frame()["scene"]["commands"]
    assert doc.dumps() == raw
    doc.add_slide()
    with pytest.raises(ConflictError):
        show.frame()


def test_pausing_freezes_time_and_back_unconsumes_only_the_last_cue():
    doc = design_review()
    now = [0.0]
    show = doc.start_show(clock=lambda: now[0])
    show.control("next")
    now[0] = 0.2

    def opacity():
        return next(c for c in show.frame()["scene"]["commands"] if "action" in c)["style"][
            "opacity"
        ]

    assert opacity() == pytest.approx(0.5)
    show.control("pause")
    now[0] = 100
    assert opacity() == pytest.approx(0.5)
    show.control("pause")
    now[0] += 0.2
    assert opacity() == pytest.approx(1)
    show.control("back")
    assert opacity() == 0
    with pytest.raises(ConflictError):
        show.control("next", expected_sequence=0)


def test_align_distribute_selection_and_resize_round_trip_and_lock_atomicity():
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    ids = [
        doc.add_shape(slide, box(x=x, y=y, width=w))
        for x, y, w in [(5, 10, 10), (15, 20, 20), (75, 30, 30)]
    ]

    def positions():
        return [(c["bounds"]["x"], c["bounds"]["y"]) for c in doc.compile_slide(slide)["commands"]]

    def arrange(mode, axis):
        return {
            "op": "arrange_elements",
            "slide_id": slide,
            "element_ids": ids,
            "mode": mode,
            "axis": axis,
        }

    doc.apply([arrange("distribute", "x"), arrange("start", "y")])
    assert positions() == [(5, 10), (35, 10), (75, 10)]
    doc.undo()
    assert positions() == [(5, 10), (15, 20), (75, 30)]
    doc.redo()
    before = positions()
    doc.apply([{"op": "resize_canvas", "width": 540, "height": 720}])
    assert doc.compile_slide(slide)["canvas"]["height"] == 720 and positions() == before
    doc.apply([{"op": "update_element", "element_id": ids[1], "updates": {"locked": True}}])
    raw = doc.dumps()
    with pytest.raises(ConflictError):
        doc.apply([{"op": "rename_presentation", "title": "changed"}, arrange("end", "x")])
    assert doc.dumps() == raw
    assert SPTDocument.from_bytes(raw).dumps() == raw


def test_reorder_effects_and_object_list_are_independent_copies():
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    a, b = [doc.add_shape(slide, box()) for _ in range(2)]
    original = [cue(a), cue(b)]
    doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": original[::-1]}])
    show = doc.start_show(reduced_motion=True)
    show.control("next")
    assert {c["id"]: c["style"]["opacity"] for c in show.frame()["scene"]["commands"]} == {
        a: 0,
        b: 1,
    }
    details = doc.slide_details(slide)
    details["elements"].clear()
    assert len(doc.slide_details(slide)["elements"]) == 2
    assert doc.compile_slide(slide, authored=True)["commands"][0]["style"]["opacity"] == 1


def test_same_object_can_enter_then_exit_on_separate_clicks():
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    obj = doc.add_shape(slide, box())
    exit_cue = cue(obj, delay=0.2, keyframes=[{"offset": 0, "value": 1}, {"offset": 1, "value": 0}])
    doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": [cue(obj), exit_cue]}])
    assert requirements(doc.dumps()) == ["ordered-builds"]
    doc = SPTDocument.from_bytes(doc.dumps())
    events = [{"kind": "click", "time": 0}, {"kind": "click", "time": 2}]

    def value(t):
        return doc.compile_slide(slide, time_seconds=t, event_history=events)["commands"][0][
            "style"
        ]["opacity"]

    assert [value(t) for t in (0, 0.5, 1.5, 2.1, 2.7, 4)] == pytest.approx([0, 0.5, 1, 1, 0.5, 0])
    with pytest.raises(ValidationError, match="another effect"):
        doc.apply(
            [
                {
                    "op": "set_animation_sequence",
                    "slide_id": slide,
                    "tracks": [cue(obj), cue(obj, "with-previous")],
                }
            ]
        )

"""Shared event vectors and native lifecycle regression tests."""
import io
import json
import zipfile
from pathlib import Path
from uuid import uuid4

import pytest

from src.utils.presentation_formats import spt_container, spt_interactions as runtime
from src.utils.spt import ConflictError, SPTDocument, SPTError, ValidationError

VECTORS = json.loads((Path(__file__).parent / "fixtures" / "spt_automatic_vectors.json").read_text(encoding="utf-8"))
BOX = dict(x=20, y=20, width=160, height=60)


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda case: case["name"])
def test_shared_event_vectors(case):
    records = VECTORS["variables"]
    types = runtime.validate_variables(records)
    values = case.get("values", VECTORS["initial"]).copy()
    old = values.copy()
    if "error" not in case:
        for action in case["actions"]:
            runtime.validate_sequence(action, types, records)
    def run():
        return runtime.dispatch(case["actions"], records, values, VECTORS["feedback"], [],
                                case["event"], before=case.get("before"))
    if "error" in case:
        with pytest.raises(ValidationError, match=case["error"]):
            run()
    else:
        new, feedback = run()
        assert {"values": new, "feedback": feedback} == case["expected"]
    assert values == old


def make_deck():
    doc = SPTDocument.new("Automatic lifecycle")
    first = doc.query_slides()[0]["id"]
    second = doc.add_slide("Second")
    ids = {name: str(uuid4()) for name in ("Entry", "Leave", "Cue", "Watched")}
    records = [dict(id=key, name=name, type="number", default=0, min=0, max=20)
               for name, key in ids.items()]
    ops = [dict(op="set_session_variables", variables=records)]
    for trigger, name in (("slide_enter", "Entry"), ("slide_leave", "Leave"),
                          ("cue_complete", "Cue"), ("variable_change", "Watched")):
        owner = doc.add_shape(first, BOX, text=name)
        action = dict(kind="sequence", trigger=trigger, steps=[
            dict(op="set", variable=ids[name], value={"op": "add", "args": [{"var": ids[name]}, {"literal": 1}]})])
        if trigger == "variable_change":
            action["watch"] = ids["Entry"]
        ops.append(dict(op="set_object_action", element_id=owner, action=action))
        if trigger == "slide_enter":
            entry_owner = owner
    cue = doc.add_text(first, "Click cue", dict(BOX, y=100))
    muted = doc.add_text(first, "Muted", dict(BOX, y=180))
    for target, mute in ((cue, False), (muted, True)):
        ops.append(dict(op="add_animation", slide_id=first, track={
            "target_id": target, "property": "opacity", "trigger": "on-click",
            "duration": 0.4, "muted": mute, "keyframes": [{"offset": 0, "value": 0}, {"offset": 1, "value": 1}],
        }))
    doc.apply(ops)
    return doc, first, second, ids, entry_owner


def test_native_lifecycle_and_clock():
    doc, first, second, ids, owner = make_deck()
    raw, now = doc.dumps(), [0.0]
    show = doc.start_show(clock=lambda: now[0], reduced_motion=False)
    read = lambda: {name: show.frame(presenter=True)["session_values"][key] for name, key in ids.items()}
    assert read() == {"Entry": 1, "Leave": 0, "Cue": 0, "Watched": 1}
    assert show.frame(presenter=True)["cue_count"] == 1
    assert "session_values" not in show.frame()
    assert "automatic_trace" not in show.frame()
    with pytest.raises(ValidationError, match="automatically"):
        show.control("activate", target=owner)
    show.control("next")
    assert read()["Cue"] == 0
    now[0] = 0.2
    show.control("pause")
    now[0] = 3.0
    assert read()["Cue"] == 0
    show.control("pause")
    now[0] = 3.3
    assert read()["Cue"] == 1
    assert read()["Cue"] == 1  # audience/presenter polling does not replay
    assert [t["event"] for t in show.frame(presenter=True)["automatic_trace"]] == ["slide_enter", "cue_complete"]
    show.control("next")
    assert show.slide_id == second and read()["Leave"] == 1
    show.control("back")
    assert show.slide_id == first
    assert read() == {"Entry": 2, "Leave": 1, "Cue": 1, "Watched": 2}
    assert doc.dumps() == raw
    assert doc.start_show(reduced_motion=True).frame(presenter=True)["session_values"][ids["Entry"]] == 1


def test_required_feature_and_atomic_validation(monkeypatch):
    doc, first, second, ids, owner = make_deck()
    raw = doc.dumps()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert "automatic-interactions-v1" in json.loads(archive.read("manifest.json"))["requires"]
    assert SPTDocument.from_bytes(raw).dumps() == raw
    with monkeypatch.context() as patch:
        patch.setattr(spt_container, "FEATURES", spt_container.FEATURES - {"automatic-interactions-v1"})
        with pytest.raises(SPTError, match="unknown required SPT features"):
            SPTDocument.from_bytes(raw)
    for action in (
        dict(kind="sequence", trigger="slide_enter", steps=[dict(op="navigate", slide_id=second)]),
        dict(kind="sequence", trigger="variable_change", watch=str(uuid4()), steps=[dict(op="dismiss_feedback")]),
        dict(kind="sequence", trigger="slide_leave", watch=ids["Entry"], steps=[dict(op="dismiss_feedback")]),
    ):
        with pytest.raises(SPTError):
            doc.apply([dict(op="set_object_action", element_id=owner, action=action)])
        assert doc.dumps() == raw


def test_frame(subtests):
    with subtests.test("failed entry is atomic and presenter only"):
        doc, first, _, ids, owner = make_deck()
        doc.apply([dict(op="set_object_action", element_id=owner, action=dict(kind="sequence", trigger="slide_enter",
            steps=[dict(op="set", variable=ids["Entry"], value={"literal": 1}),
                   dict(op="set", variable=ids["Cue"], value={"literal": 21})]))])
        show = doc.start_show(clock=lambda: 0.0)
        frame = show.frame(presenter=True)
        assert all(value == 0 for value in frame["session_values"].values())
        assert "outside its bounds" in frame["interaction_error"]
        assert "interaction_error" not in show.frame()
        show.control("jump", target=doc.query_slides()[1]["id"])
    with subtests.test("pending cue invalidates stale control"):
        doc, first, _, ids, _ = make_deck()
        now = [0.0]
        show = doc.start_show(clock=lambda: now[0], reduced_motion=False)
        show.control("next")
        old = show.sequence
        now[0] = 1.0
        with pytest.raises(ConflictError):
            show.control("next", expected_sequence=old)
        assert show.slide_id == first
        assert show.frame(presenter=True)["session_values"][ids["Cue"]] == 1

def test_automatic_export_losses():
    doc, first, _, _, _ = make_deck()
    _, svg = doc.to_svg(first)
    _, pptx = doc.to_pptx()
    assert any(f.feature == "automatic-interaction" for f in svg.findings)
    assert sum(f.feature == "automatic-interaction" for f in pptx.findings) == 4

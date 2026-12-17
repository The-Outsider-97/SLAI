"""Native history-return contract: no alternate player or executable content."""
import io
import json
import zipfile

import pytest

from src.utils.presentation_formats import spt_container
from src.utils.spt import ConflictError, SPTDocument, SPTError, ValidationError

BOX = dict(x=20, y=20, width=160, height=60)


def make_deck():
    doc = SPTDocument.new("Shared detail")
    a = doc.query_slides()[0]["id"]
    b = doc.add_slide("Second origin")
    detail = doc.add_slide("Shared detail")
    decision = doc.add_slide("Decision")
    link_a = doc.add_shape(a, BOX, text="Open detail")
    link_b = doc.add_shape(b, BOX, text="Open detail")
    back = doc.add_shape(detail, BOX, text="Return")
    cue_a = doc.add_text(a, "Origin cue", dict(BOX, y=100))
    cue_detail = doc.add_text(detail, "Detail cue", dict(BOX, y=100))
    ops = [dict(op="update_slide", slide_id=detail, updates={"hidden": True}),
           dict(op="set_slide_link", element_id=link_a, target_slide_id=detail),
           dict(op="set_slide_link", element_id=link_b, target_slide_id=detail),
           dict(op="set_object_action", element_id=back, action={"kind": "return"})]
    for sid, eid in [(a, cue_a), (detail, cue_detail)]:
        ops.append(dict(op="add_animation", slide_id=sid, track={
            "target_id": eid, "property": "opacity", "trigger": "on-click",
            "duration": 0.4, "keyframes": [{"offset": 0, "value": 0}, {"offset": 1, "value": 1}],
        }))
    doc.apply(ops)
    return doc, (a, b, detail, decision), (link_a, link_b, back)


def test_return_restores_actual_origin_and_cue_even_after_detail_cue():
    doc, (a, b, detail, decision), (link_a, link_b, back) = make_deck()
    raw, now = doc.dumps(), [0.0]
    show = doc.start_show(clock=lambda: now[0], reduced_motion=True)
    show.control("next")
    now[0] = 1.0
    show.control("activate", target=link_a, expected_sequence=show.sequence)
    show.control("next")
    assert show.frame(presenter=True)["cue"] == 1
    old_sequence = show.sequence
    show.control("activate", target=back, expected_sequence=old_sequence)
    assert (show.slide_id, show.frame(presenter=True)["cue"]) == (a, 1)
    with pytest.raises(ConflictError):
        show.control("activate", target=back, expected_sequence=old_sequence)
    show.control("jump", target=b)
    show.control("activate", target=link_b)
    show.control("activate", target=back)
    assert (show.slide_id, show.frame(presenter=True)["cue"]) == (b, 0)
    show.control("next")
    assert show.slide_id == decision
    assert doc.dumps() == raw


def test_return_with_empty_history_is_rejected_without_state_change():
    doc, (_, _, detail, _), (_, _, back) = make_deck()
    show = doc.start_show(slide_id=detail, clock=lambda: 0.0)
    before = show.frame(presenter=True)
    with pytest.raises(ValidationError, match="no previous slide visit"):
        show.control("activate", target=back)
    assert show.frame(presenter=True) == before


def test_return_feature_negotiation_round_trip_copy_and_undo(monkeypatch):
    doc, (_, _, detail, _), (_, _, back) = make_deck()
    saved = doc.dumps()
    with zipfile.ZipFile(io.BytesIO(saved)) as archive:
        assert "history-return-v1" in json.loads(archive.read("manifest.json"))["requires"]
    reopened = SPTDocument.from_bytes(saved)
    assert reopened.dumps() == saved
    assert next(e for e in reopened.slide_details(detail)["elements"] if e["id"] == back)["action"] == {"kind": "return"}
    with monkeypatch.context() as patch:
        patch.setattr(spt_container, "FEATURES", spt_container.FEATURES - {"history-return-v1"})
        with pytest.raises(SPTError, match="unknown required SPT features"):
            SPTDocument.from_bytes(saved)
    other = SPTDocument.new()
    dest = other.query_slides()[0]["id"]
    other.paste(doc.copy(detail, [back]), slide_id=dest)
    assert other.slide_details(dest)["elements"][0]["action"] == {"kind": "return"}
    other.undo()
    assert not other.slide_details(dest)["elements"]
    other.redo()
    assert other.slide_details(dest)["elements"][0]["action"] == {"kind": "return"}


@pytest.mark.parametrize("bad", [
    {"kind": "shell", "command": "echo x"},
    {"kind": "return", "slide_id": "extra"},
    {"kind": "return", "script": "alert(1)"},
    {"kind": "return", "condition": {}},
    {"slide_id": []},
    "return",
])
def test_bad_action_batch_is_atomic(bad):
    doc, (_, _, detail, _), (_, _, back) = make_deck()
    saved = doc.dumps()
    with pytest.raises(SPTError):
        doc.apply([dict(op="set_object_action", element_id=back, action=None),
                   dict(op="set_object_action", element_id=back, action=bad)])
    assert doc.dumps() == saved


def test_static_exports_explicitly_report_return_loss():
    doc, (_, _, detail, _), (_, _, back) = make_deck()
    _, svg = doc.to_svg(detail)
    assert any(f.feature == "history-return" for f in svg.findings)
    _, pptx = doc.to_pptx()
    assert any(f.feature == "history-return" for f in pptx.findings)

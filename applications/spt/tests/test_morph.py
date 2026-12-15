"""Trial edits, recovery and offline route sampling use the native scene contract."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from applications.tools.errors import BadRequest, Conflict
from applications.spt import server, share
from src.utils.spt import SPTDocument

APP = Path(__file__).parents[1]


def fixture():
    doc = SPTDocument.new()
    s = doc.query_slides()[0]["id"]
    bounds = {"x": 100, "y": 110, "width": 200, "height": 160}
    a = doc.add_shape(s, bounds)
    b = doc.add_shape(s, {**bounds, "x": 410}, shape="ellipse")
    return doc, s, a, b


def request(app, **fields):
    body = {"generation": app.generation, "revision": app.document.revision, "duration": 1, **fields}
    return SimpleNamespace(json=lambda: body)


def test_preview_is_versioned_non_mutating_and_matches_playback(tmp_path):
    doc, s, a, b = fixture()
    app = server.Studio(doc, data_dir=tmp_path)
    raw = doc.dumps()
    opts = {"path": [0, -90], "mode": "guided", "anchors": [[0, 0, 0, 0.875]]}
    args = {"source": s, "destination": s, "from": a, "to": b, "options": opts}
    trial = request(app, **args)
    result = server.preview_morph(app, trial)
    assert len(result["handles"][0][0]) == 5
    assert len(result["handles"][1][0]) == 49
    assert not result["messages"] and len(result["frames"]) == 61
    assert doc.dumps() == raw
    doc.add_morph(s, a, b, easing="linear", options=opts)
    for i in [0, 1, 16, 30, 44, 59, 60]:
        assert result["frames"][i]["commands"] == share.frame_parts(doc.compile_slide(s, time_seconds=i / 60))
    with pytest.raises(Conflict):
        server.preview_morph(app, trial)
    with pytest.raises(BadRequest):
        server.preview_morph(app, request(app, **{**args, "options": {"fidelity": 100000}}))


def test_native_morph_autosave_and_recovery(tmp_path):
    doc, s, a, b = fixture()
    app = server.Studio(doc, data_dir=tmp_path)
    doc.add_morph(s, a, b)
    doc.apply([{"op": "duplicate_slide", "slide_id": s}])
    target = doc.query_slides()[-1]["id"]
    doc.apply(
        [
            dict(
                op="set_transition",
                slide_id=target,
                transition=dict(kind="morph", duration=2, morph={"automatic": True}),
            )
        ]
    )
    app.autosave.flush(app.generation)
    restored = app.autosave.store.recover(app.generation)
    assert restored.dumps() == doc.dumps()
    assert restored.compile_slide(s, time_seconds=0.5) == doc.compile_slide(s, time_seconds=0.5)
    assert restored.compile_transition(s, target, 0.5) == doc.compile_transition(s, target, 0.5)


def test_offline_hidden_link_and_visible_successor_use_separate_routes():
    doc, s, a, b = fixture()
    hidden = doc.add_slide()
    end = doc.add_slide()
    doc.apply(
        [
            {
                "op": "update_slide",
                "slide_id": hidden,
                "updates": {"hidden": True, "notes": ["Private note"]},
            },
            {"op": "set_slide_link", "element_id": a, "target_slide_id": hidden},
        ]
    )
    for slide, source in ((hidden, a), (end, b)):
        dest = doc.add_shape(slide, dict(x=10, y=30, width=240, height=260), shape="triangle")
        doc.apply(
            [
                dict(
                    op="set_transition",
                    slide_id=slide,
                    transition={
                        "kind": "morph",
                        "duration": 1,
                        "morph": {"automatic": False, "links": [{"from": source, "to": dest}]},
                    },
                )
            ]
        )
    data = share.show_data(doc)
    routes = data["slides"][0]["segments"][0]["routes"]
    assert set(routes) == {hidden, end}
    assert "Private note" not in repr(data)
    for slide in routes:
        assert routes[slide][30]["commands"] == share.frame_parts(doc.compile_transition(s, slide, 0.5))
    with pytest.raises(BadRequest):
        share.route_samples(doc, s, end, {}, 1, budget=[5, 256])


def test_example_contains_genuine_intermediate_paths_and_edits():
    doc = SPTDocument.open(APP / "examples" / "morph-studio.spt")
    assert doc.validate().ok
    pages = share.show_data(doc)["slides"]
    assert len(pages) == 4
    for page in pages[:2]:
        assert len(page["segments"]) == 3
        for segment in page["segments"][1:]:
            middle = segment["frames"][len(segment["frames"]) // 2]
            assert [c["morph"]["mode"] for c in middle if "morph" in c] == ["geometry"]
    for i, count in ((1, 1), (2, 3)):
        frames = pages[i]["segments"][-1]["routes"][pages[i + 1]["id"]]
        commands = frames[len(frames) // 2]["commands"]
        assert sum(c.get("morph", {}).get("mode") == "geometry" for c in commands) == count
    loaded = SPTDocument.from_bytes(doc.dumps())
    assert loaded.dumps() == doc.dumps() and not loaded.read_only

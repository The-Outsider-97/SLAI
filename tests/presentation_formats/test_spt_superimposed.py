"""Native persistent layer references, transaction history and real slideshow dispatch."""
import json
from io import BytesIO
from zipfile import ZipFile

import pytest

from src.utils.spt import SPTDocument
from src.utils.presentation_formats.utils.spt_errors import SPTError


def deck():
    d = SPTDocument.new("Persistent information")
    a = d.query_slides()[0]["id"]
    b = d.add_slide("Second")
    c = d.add_slide("Third")
    e = d.add_text(a, "Persistent", dict(x=20, y=20, width=200, height=80))
    return d, a, b, c, e


def policy(d, e, mode="direct", slides=None, **extra):
    return d.apply([dict(op="set_superimposed_layer", element_id=e, mode=mode, slide_ids=slides, **extra)])


def overlays(scene):
    return [c for c in scene["commands"] if c.get("superimposed")]


def test_scope_and_roundtrip_and_history():
    d, a, b, c, e = deck()
    policy(d, e, slides=[a, c])
    assert [x["id"] for x in overlays(d.compile_slide(a))] == [e]
    assert not overlays(d.compile_slide(b))
    assert [x["id"] for x in overlays(d.compile_slide(c))] == [e]
    assert e not in d.slide_details(c)["object_ids"]
    assert d.compile_slide(c)["reading_order"][-1] == e
    raw = d.dumps()
    with ZipFile(BytesIO(raw)) as z:
        assert "superimposed-layers-v1" in json.loads(z.read("manifest.json"))["requires"]
    reopened = SPTDocument.from_bytes(raw)
    assert reopened.superimposed_layers == d.superimposed_layers
    assert overlays(reopened.compile_slide(c))[0]["id"] == e
    d.undo()
    assert not d.superimposed_layers
    d.redo()
    assert d.superimposed_layers[0]["element_id"] == e


def test_apply(subtests):
    with subtests.test("live actions and navigation do not change document"):
        d, a, b, c, e = deck()
        d.apply([dict(op="set_object_action", element_id=e, action={"slide_id": c})])
        policy(d, e)
        rev = d.revision
        show = d.start_show(reduced_motion=True)
        show.control("next")
        assert show.frame()["slide_id"] == b
        assert overlays(show.frame()["scene"])[0]["id"] == e
        show.control("activate", target=e)
        assert show.frame()["slide_id"] == c
        show.control("back")
        assert show.frame()["slide_id"] == b
        assert d.revision == rev
    with subtests.test("order visibility delete and undo"):
        d, a, b, c, e = deck()
        f = d.add_shape(b, dict(x=20, y=20, width=200, height=80))
        policy(d, e)
        policy(d, f)
        policy(d, e, position="front")
        assert [x["id"] for x in overlays(d.compile_slide(c))] == [f, e]
        d.apply([dict(op="update_element", element_id=e, updates={"visible": False})])
        assert [x["id"] for x in overlays(d.compile_slide(c))] == [f]
        d.apply([dict(op="remove_element", element_id=f)])
        assert [x["element_id"] for x in d.superimposed_layers] == [e]
        d.undo()
        assert len(d.superimposed_layers) == 2


def test_invalid_scope_and_animation_are_atomic():
    d, a, b, c, e = deck()
    before = d.revision
    with pytest.raises(SPTError):
        policy(d, e, slides=[b])
    assert d.revision == before
    policy(d, e)
    before = d.revision
    with pytest.raises(SPTError):
        d.apply([dict(op="add_animation", slide_id=a, track={"target_id": e, "property": "opacity",
            "trigger": "absolute", "duration": 1, "keyframes": [{"offset": 0, "value": 0}, {"offset": 1, "value": 1}]})])
    assert d.revision == before
    with pytest.raises(SPTError):
        d.copy(a)
    with pytest.raises(SPTError):
        d.apply([dict(op="duplicate_slide", slide_id=a)])


def test_static_exports_disclose_layer_approximation():
    d, a, b, c, e = deck()
    policy(d, e)
    _, report = d.to_pptx()
    assert any(f.feature == "superimposed-layer" for f in report.findings)
    svg, report = d.to_svg(b)
    assert any(f.feature == "superimposed-layer" for f in report.findings)
    assert "Persistent" in str(svg)

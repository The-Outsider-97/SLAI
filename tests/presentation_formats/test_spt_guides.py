"""Native layout aids, inter-deck copying and measured text revisions."""
import io
import json
import zipfile

import pytest

from src.utils.spt import SPTDocument, SPTError


BOX = {"x": 20, "y": 40, "width": 100, "height": 60}


def guide(**changes):
    return {**dict(id="spine", axis="x", position=125.5, scope="deck", name="Spine",
                   color="#135A5A", visible=True, locked=False, snap=True), **changes}


def put(doc, *guides):
    doc.apply([dict(op="set_guides", guides=list(guides))], expected_revision=doc.revision)


def requires(doc):
    with zipfile.ZipFile(io.BytesIO(doc.dumps())) as archive:
        return json.loads(archive.read("manifest.json"))["requires"]


def test_native_guides_lifecycle_and_nonvisual_behavior():
    doc = SPTDocument.new()
    first = doc.query_slides()[0]["id"]
    doc.add_shape(first, BOX)
    scene = doc.compile_slide(first, authored=True)
    assert not doc.guides and "custom-guides-v1" not in requires(doc)
    g = guide()
    local = guide(id="caption", scope=first, axis="y", snap=False, visible=False)
    put(doc, g, local)
    assert "custom-guides-v1" in requires(doc)
    assert doc.compile_slide(first, authored=True) == {**scene, "revision": doc.revision}
    assert "spine" not in str(doc.start_show().frame())
    doc = SPTDocument.from_bytes(doc.dumps())
    assert doc.guides == [g, local]
    doc.guides.clear()
    doc.apply([dict(op="duplicate_slide", slide_id=first)])
    second = doc.query_slides()[1]["id"]
    assert doc.guides[:2] == [g, local]
    cloned = doc.guides[2]
    assert cloned["id"] != local["id"] and cloned == {**local, "id": cloned["id"], "scope": second}
    doc.apply([dict(op="remove_slide", slide_id=first)])
    assert doc.guides == [g, cloned]
    doc.undo()
    assert len(doc.guides) == 3
    doc.redo()
    doc.apply([dict(op="resize_canvas", width=120, height=50)])
    assert [g["position"] for g in doc.guides] == [120, 50]
    put(doc)
    assert not doc.guides and "custom-guides-v1" not in requires(doc)


@pytest.mark.parametrize("bad", [
    {"color": "url(unsafe)"}, {"id": "../"}, {"scope": "missing"}, {"name": "a"*81},
    {"snap": 1}, {"visible": None}, {"locked": "true"}, {"axis": "top"},
    {"position": float("nan")}, {"position": -1}, {"position": 9999}, {"path": "local"},
])
def test_bad_guides_are_atomic(bad):
    doc = SPTDocument.new()
    with pytest.raises(SPTError):
        put(doc, guide(**bad))
    assert not doc.guides and doc.revision == 1


def test_locked_guides_margins_and_duplicate_ids():
    doc = SPTDocument.new()
    margins = dict(top=12, left=10, right=13, bottom=22, visible=True)
    doc.apply([dict(op="set_margins", margins=margins)])
    put(doc, guide(locked=True))
    for values in ([], [guide(position=126)], [guide(), guide()]):
        with pytest.raises(SPTError):
            put(doc, *values)
    put(doc, guide())
    put(doc, guide(position=175))
    assert doc.guides[0]["position"] == 175 and doc.margins == margins
    doc.undo()
    assert doc.guides[0]["position"] == 125.5
    with pytest.raises(SPTError):
        put(doc, *[guide(id=str(i)) for i in range(2049)])


def test_paste_multiple_slides_remaps_routes_actions_and_local_guides_once():
    src, dest = SPTDocument.new(), SPTDocument.new()
    a = src.query_slides()[0]["id"]
    b, outside = src.add_slide("Second"), src.add_slide("External")
    first = src.add_shape(a, BOX)
    next_shape = src.add_shape(b, BOX)
    third = src.add_shape(b, {**BOX, "x": 230})
    src.add_morph(b, next_shape, third)
    src.apply([dict(op="set_slide_link", element_id=first, target_slide_id=b),
               dict(op="set_slide_link", element_id=third, target_slide_id=outside),
               dict(op="set_transition", slide_id=b, transition={
                   "kind": "morph", "duration": 1, "morph": {"links": [{"from": first, "to": next_shape}]}})])
    put(src, guide(), guide(id="local", scope=b))
    dest.paste(src.copy([b, a]))
    assert len(dest.query_slides()) == 3 and dest.revision == 2
    new_a, new_b = (dest.slide_details(s["id"]) for s in dest.query_slides()[1:])
    x, y, z = [*new_a["object_ids"], *new_b["object_ids"]]
    assert not {x, y, z}.intersection({first, next_shape, third})
    assert new_a["elements"][0]["action"]["slide_id"] == new_b["id"]
    assert "action" not in new_b["elements"][1]
    assert new_b["transition"]["morph"]["links"] == [{"from": x, "to": y}]
    assert new_b["timeline"]["tracks"][0]["morph"]["to"] == z
    assert len(dest.guides) == 1 and dest.guides[0]["scope"] == new_b["id"]
    SPTDocument.from_bytes(dest.dumps()).validate().raise_for_errors()
    dest.undo()
    assert not dest.guides and len(dest.query_slides()) == 1
    dest.paste(src.copy(b))
    assert dest.slide_details(dest.query_slides()[-1]["id"])["transition"]["morph"]["links"] == []


def test_text_growth_amends_only_height_and_keeps_history_independent():
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    item = doc.add_text(slide, "Title", BOX, style={"text_fit": "grow"})
    doc.apply([dict(op="set_text", element_id=item, text="Two\nlines")])
    change = dict(op="update_element", element_id=item, updates={"bounds": {**BOX, "height": 150}})
    with pytest.raises(SPTError):
        doc.apply([dict(op="remove_element", element_id=item)], expected_revision=doc.revision, amend=True)
    doc.apply([change], expected_revision=doc.revision, amend=True)
    copy = doc.duplicate()
    doc.undo()
    assert doc.slide_details(slide)["elements"][0]["bounds"] == BOX
    assert copy.document_id != doc.document_id and copy.slide_details(slide)["elements"][0]["bounds"]["height"] == 150
    assert not copy.history_state()["undo"] and not copy.path


def test_custom_guide_requirement_is_mandatory_and_unknown_to_legacy_readers(monkeypatch):
    from src.utils.presentation_formats import spt_container

    doc = SPTDocument.new()
    put(doc, guide())
    raw = doc.dumps()
    stripped = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive, zipfile.ZipFile(stripped, "w") as bad:
        for info in archive.infolist():
            part = archive.read(info)
            if info.filename == "manifest.json":
                manifest = json.loads(part)
                manifest["requires"].remove("custom-guides-v1")
                part = json.dumps(manifest).encode()
            bad.writestr(info, part)
    with pytest.raises(SPTError, match="manifest does not match"):
        SPTDocument.from_bytes(stripped.getvalue())
    monkeypatch.setattr(spt_container, "FEATURES", spt_container.FEATURES - {"custom-guides-v1"})
    with pytest.raises(SPTError, match="unknown required"):
        SPTDocument.from_bytes(raw)
    assert SPTDocument.from_bytes(SPTDocument.new().dumps()).guides == []

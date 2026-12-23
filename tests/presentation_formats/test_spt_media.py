"""Cropping, motion paths, sound and the share formats."""

import base64
import io
import json
import zipfile

import pytest

pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt import share, sounds
from src.utils.spt import SPTDocument

from test_spt_studio import local_app, open_editor, browser  # noqa: F401  (fixture)

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAD0lEQVR4nGP4z8DwHwyBNAAr4AX+k0kdXQAAAABJRU5ErkJggg=="
)


BOX = "11111111-1111-4111-8111-111111111111"


def deck():
    doc = SPTDocument.new("Media")
    slide = doc.query_slides()[0]["id"]
    doc.apply([{"op": "insert_object", "slide_id": slide, "element_id": BOX, "kind": "shape",
                "bounds": {"x": 96, "y": 54, "width": 192, "height": 108}}])
    return doc, slide


def slide_of(doc):
    return doc._data["slides"][0]


def add_sound(doc, name, operations):
    filename, raw = sounds.builtin(name)
    doc.apply_with_asset(raw, operations, media_type="audio/wav", filename=filename)


def test_motion_path_is_saved_reopened_replaced_and_removed():
    doc, slide = deck()
    points = [{"x": 200, "y": 0, "duration": 1}, {"x": 200, "y": 100, "duration": 3}]
    doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": BOX, "points": points}])
    reopened = SPTDocument.from_bytes(doc.dumps(), mode="write")
    x, y = slide_of(reopened)["timeline"]["tracks"]
    assert (x["property"], y["property"], x["trigger"], y["trigger"]) == ("path_x", "path_y", "on-click", "with-previous")
    assert x["duration"] == 4
    assert [k["offset"] for k in x["keyframes"]] == [0, 0.25, 1]
    assert [round(k["value"] * 960, 3) for k in x["keyframes"]] == [0, 200, 200]
    assert [round(k["value"] * 540, 3) for k in y["keyframes"]] == [0, 0, 100]
    reopened.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": BOX, "points": points[:1]}])
    assert slide_of(reopened)["timeline"]["tracks"][0]["duration"] == 1
    reopened.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": BOX, "points": []}])
    assert slide_of(reopened)["timeline"]["tracks"] == []
    with pytest.raises(Exception):
        reopened.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": BOX,
                         "points": [{"x": 1, "y": 1, "duration": 0}]}])


def test_crop_is_kept_and_rejected_when_it_leaves_nothing():
    doc, slide = deck()
    pic = doc.add_image(slide, PNG, {"x": 0, "y": 0, "width": 200, "height": 100}, alt_text="A", media_type="image/png")
    element = doc._data["elements"][pic]
    crop = {"left": 0.25, "top": 0, "right": 0.25, "bottom": 0.1, "aspect": 2}
    doc.apply([{"op": "update_element", "element_id": pic, "updates": {"payload": {**element["payload"], "crop": crop}}}])
    reopened = SPTDocument.from_bytes(doc.dumps())
    assert reopened._data["elements"][pic]["payload"]["crop"] == crop
    with pytest.raises(Exception):
        doc.apply([{"op": "update_element", "element_id": pic,
                    "updates": {"payload": {**element["payload"], "crop": {**crop, "left": 0.6, "right": 0.6}}}}])


def test_sounds_are_validated_played_and_dropped_when_unused():
    doc, slide = deck()
    add_sound(doc, "chime", lambda asset: [{"op": "set_music", "music": {"asset_id": asset, "volume": 0.5, "loop": True}}])
    add_sound(doc, "pop", lambda asset: [{"op": "set_transition", "slide_id": slide, "transition": {
        "kind": "fade", "duration": 0.5, "direction": "left", "sound": {"asset_id": asset, "volume": 1}}}])
    doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_id": BOX, "points": [{"x": 10, "y": 0, "duration": 1}]}])
    track = slide_of(doc)["timeline"]["tracks"][0]["id"]
    add_sound(doc, "click", lambda asset: [{"op": "set_effect_sound", "slide_id": slide, "track_id": track,
                                            "sound": {"asset_id": asset, "volume": 1}}])
    reopened = SPTDocument.from_bytes(doc.dumps(), mode="write")
    assert len(reopened.sounds()) == 3

    show = reopened.start_show()
    first = show.frame()
    assert first["music"]["volume"] == 0.5
    assert len(first["sounds"]) == 1  # the arrival sound; the effect waits for its click
    show.control("next", expected_sequence=show.sequence)
    assert len(show.frame()["sounds"]) == 2

    reopened.apply([{"op": "set_music", "music": None},
                    {"op": "set_effect_sound", "slide_id": slide, "track_id": track, "sound": None}])
    assert list(reopened.sounds().values()) == ["Pop.wav"]
    with pytest.raises(Exception):
        doc.apply([{"op": "set_music", "music": {"asset_id": "sha256-" + "0" * 64, "volume": 1, "loop": True}}])


def test_share_formats_and_powerpoint_opens(tmp_path):
    doc, slide = deck()
    add_sound(doc, "ding", lambda asset: [{"op": "set_music", "music": {"asset_id": asset, "volume": 1, "loop": False}}])
    doc.apply([{"op": "update_slide", "slide_id": slide, "updates": {"title": "Plan", "notes": ["Say hello"]}}])
    raw, _, name = share.build(doc, "spt", options={"name": 'Q3: review?'}, pictures=[], client_dir=tmp_path)
    assert name == "Q3 review.spt" and SPTDocument.from_bytes(raw).title == "Media"
    outline = share.build(doc, "md", options={"notes": True}, pictures=[], client_dir=tmp_path)[0].decode()
    assert "## 1. Plan" in outline and "Say hello" in outline
    raw, media, name = share.build(doc, "png", options={}, pictures=[PNG, PNG], client_dir=tmp_path)
    assert media == "application/zip" and name.endswith(".zip")
    assert zipfile.ZipFile(io.BytesIO(raw)).namelist() == ["Media 01.png", "Media 02.png"]
    with pytest.raises(Exception):
        share.build(doc, "pdf", options={}, pictures=[], client_dir=tmp_path)
    pptx = pytest.importorskip("pptx")
    raw = share.build(doc, "pptx", options={"notes": True}, pictures=[], client_dir=tmp_path)[0]
    opened = pptx.Presentation(io.BytesIO(raw))
    assert len(opened.slides) == 1
    assert opened.slides[0].notes_slide.notes_text_frame.text == "Say hello"


def test_http_sound_media_and_share_routes():
    import requests

    doc, slide = deck()
    with local_app(doc) as url, requests.Session() as client:
        client.get(url + "/?token=spt-editor-test").raise_for_status()
        client.headers.update({"X-SLAI-Spt": "1"})
        state = client.get(url + "/api/document").json()["data"]
        guard = {k: state[k] for k in ("generation", "revision")}
        state = client.post(url + "/api/sound", params={**guard, "slide": slide, "target": "music", "builtin": "whoosh"},
                            data=b"", headers={"Content-Type": "application/octet-stream"}).json()["data"]
        asset = state["music"]["asset_id"]
        assert state["sounds"][asset] == "Whoosh.wav"
        whole = client.get(url + "/api/media/" + asset)
        part = client.get(url + "/api/media/" + asset, headers={"Range": "bytes=0-9"})
        assert whole.headers["Content-Type"].startswith("audio/") and part.status_code == 206 and part.content == whole.content[:10]
        guard = {k: state[k] for k in ("generation", "revision")}
        bad = client.post(url + "/api/sound", params={**guard, "slide": slide, "target": "music", "name": "x.mp3"},
                          data=b"not a sound", headers={"Content-Type": "audio/mpeg"})
        assert bad.status_code == 400
        head = json.dumps({"options": {"name": "Deck"}, "sizes": [len(PNG)]}).encode() + b"\n" + PNG
        reply = client.post(url + "/api/share", params={**guard, "format": "png"}, data=head,
                            headers={"Content-Type": "application/octet-stream"})
        assert reply.content == PNG and "Deck.png" in reply.headers["Content-Disposition"]

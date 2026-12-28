"""Groups, objects that move at the same time, and margin lines."""

import io

import pytest

pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt import share
from src.utils.spt import SPTDocument
from test_spt_studio import local_app

ONE, TWO, THREE = (f"{n}{n}{n}{n}{n}{n}{n}{n}-{n}{n}{n}{n}-4{n}{n}{n}-8{n}{n}{n}-{n * 12}" for n in "123")
GROUP = "99999999-9999-4999-8999-999999999999"


def deck():
    doc = SPTDocument.new("Groups")
    slide = doc.query_slides()[0]["id"]
    doc.apply([{"op": "insert_object", "slide_id": slide, "element_id": item, "kind": "shape",
                "bounds": {"x": 50 + n * 150, "y": 60, "width": 100, "height": 80}}
               for n, item in enumerate((ONE, TWO, THREE))])
    return doc, slide


def grouped():
    doc, slide = deck()
    doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": [ONE, TWO], "group_id": GROUP}])
    return doc, slide


def element(doc, item):
    return doc._data["elements"][item]


def left(doc, item):
    return element(doc, item)["bounds"]["x"]


def test_apply(subtests):
    with subtests.test("grouping changes nothing on screen and survives a save"):
        doc, slide = deck()
        before = doc.compile_slide(slide, authored=True)["commands"]
        doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": [ONE, TWO], "group_id": GROUP}])
        assert doc.compile_slide(slide, authored=True)["commands"] == before
        reopened = SPTDocument.from_bytes(doc.dumps(), mode="write")
        assert element(reopened, ONE)["parent_id"] == element(reopened, TWO)["parent_id"] == GROUP
        reopened.apply([{"op": "ungroup_elements", "slide_id": slide, "element_ids": [TWO]}])
        assert GROUP not in reopened._data["elements"] and element(reopened, ONE)["parent_id"] is None
        assert reopened.compile_slide(slide, authored=True)["commands"] == before
    with subtests.test("a group lines up as one thing"):
        doc, slide = grouped()
        doc.apply([{"op": "arrange_elements", "slide_id": slide, "element_ids": [ONE, TWO], "axis": "x", "mode": "center"}])
        assert (left(doc, ONE), left(doc, TWO)) == (355, 505)
    with subtests.test("removing down to one member ends the group"):
        doc, slide = grouped()
        doc.apply([{"op": "remove_element", "element_id": ONE}])
        assert GROUP not in doc._data["elements"] and element(doc, TWO)["parent_id"] is None
    with subtests.test("a locked member cannot be grouped"):
        doc, slide = deck()
        doc.apply([{"op": "update_element", "element_id": ONE, "updates": {"locked": True}}])
        with pytest.raises(Exception, match="unlock"):
            doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": [ONE, TWO]}])
    with subtests.test("margins are saved undone and kept inside a smaller slide"):
        doc, _ = deck()
        assert doc.margins is None
        margins = {"top": 36, "right": 40, "bottom": 36, "left": 40, "visible": True}
        doc.apply([{"op": "set_margins", "margins": margins}])
        assert SPTDocument.from_bytes(doc.dumps(), mode="write").margins == margins
        doc.apply([{"op": "resize_canvas", "width": 60, "height": 540}])
        assert doc.margins["left"] + doc.margins["right"] < 60 and doc.margins["top"] == 36
        doc.undo()
        doc.undo()
        assert doc.margins is None
        with pytest.raises(Exception, match="no room"):
            doc.apply([{"op": "set_margins", "margins": {**margins, "left": 900, "right": 90}}])


def test_a_copied_group_is_still_a_group_and_is_nudged_by_its_members():
    doc, slide = grouped()
    doc.paste(doc.copy(slide, [ONE, TWO]), slide_id=slide, index=1, expected_revision=doc.revision)
    groups = [e for e in doc._data["elements"].values() if e["kind"] == "group"]
    assert len(groups) == 2 and all(e["bounds"]["x"] == 0 and e["bounds"]["y"] == 0 for e in groups)
    copy = next(e for e in groups if e["id"] != GROUP)
    members = [e for e in doc._data["elements"].values() if e["parent_id"] == copy["id"]]
    assert sorted(e["bounds"]["x"] for e in members) == [66, 216]
    one = doc.copy(slide, [ONE])
    assert [e["kind"] for e in one["elements"]] == ["shape"]


def test_several_objects_travel_one_route_at_the_same_time():
    doc, slide = grouped()
    points = [{"x": 100, "y": 40, "duration": 2}]
    doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_ids": [ONE, TWO], "points": points}])
    tracks = sorted(doc._data["slides"][0]["timeline"]["tracks"], key=lambda t: t["order"])
    assert [t["trigger"] for t in tracks] == ["on-click", "with-previous", "with-previous", "with-previous"]
    half = {c["id"]: c["bounds"]["x"] for c in doc.compile_slide(
        slide, time_seconds=1, event_history=[{"kind": "click", "time": 0}])["commands"]}
    assert half[ONE] - 50 == pytest.approx(half[TWO] - 200) and half[ONE] > 50 and half[THREE] == 350
    # Editing the route again keeps one block in the same place; clearing it removes every track.
    doc.apply([{"op": "add_effect", "slide_id": slide, "element_id": THREE, "effect": "fade-in", "duration": 1}])
    doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_ids": [TWO, ONE], "points": points * 2}])
    tracks = sorted(doc._data["slides"][0]["timeline"]["tracks"], key=lambda t: t["order"])
    assert [t["target_id"] for t in tracks] == [ONE, ONE, TWO, TWO, THREE]
    doc.apply([{"op": "set_motion_path", "slide_id": slide, "element_ids": [ONE, TWO], "points": []}])
    assert [t["target_id"] for t in doc._data["slides"][0]["timeline"]["tracks"]] == [THREE]


def test_http_cut_paste_and_duplicate_keep_a_group():
    import requests

    doc, slide = grouped()
    with local_app(doc) as url, requests.Session() as client:
        client.get(url + "/?token=spt-editor-test").raise_for_status()
        client.headers.update({"X-SLAI-Spt": "1"})
        state = client.get(url + "/api/document").json()["data"]

        def send(path, **data):
            nonlocal state
            guard = {k: state[k] for k in ("generation", "revision")}
            reply = client.post(url + "/api/" + path, json={**guard, "slide": slide, **data})
            reply.raise_for_status()
            state = reply.json()["data"]

        send("paste", duplicate=[ONE, TWO])
        assert len(state["selected_objects"]) == 3  # the new group and its two members
        send("copy", element_ids=[ONE, TWO], cut=True)
        assert state["clipboard"]["label"] == "2 objects" and GROUP not in doc._data["elements"]
        send("paste")
        assert sum(e["kind"] == "group" for e in doc._data["elements"].values()) == 2


def test_a_grouped_slide_still_exports_to_powerpoint(tmp_path):
    pptx = pytest.importorskip("pptx")
    doc, _ = grouped()
    raw = share.build(doc, "pptx", options={}, pictures=[], client_dir=tmp_path)[0]
    assert len(pptx.Presentation(io.BytesIO(raw)).slides[0].shapes) == 3

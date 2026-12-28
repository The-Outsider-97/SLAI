"""Effects, transitions, copy and paste, and the editor routes behind the slide menu."""

import threading
from contextlib import contextmanager

import pytest

pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt import design_review
from applications.spt.server import make_server
from src.utils.presentation_formats.spt_effects import EFFECTS, TYPING, catalog
from src.utils.presentation_formats.spt_transitions import TRANSITIONS
from src.utils.spt import SPTDocument

BOX = {"x": 100, "y": 100, "width": 200, "height": 80}


def reopened(doc):
    return SPTDocument.from_bytes(doc.dumps())


@pytest.mark.parametrize("name", sorted(EFFECTS))
def test_every_effect_saves_reopens_and_plays(name):
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    element = doc.add_shape(slide, BOX, text="Words to type" if name in TYPING else None)   # typing needs words
    doc.apply(
        [{"op": "add_effect", "slide_id": slide, "element_id": element, "effect": name, "color": "#aa3311"}]
    )
    again = reopened(doc)
    assert again.slide_details(slide)["timeline"]["tracks"]
    for moment in (0, 0.25, 2):
        again.compile_slide(slide, time_seconds=moment, event_history=[{"kind": "click", "time": 0}])


def test_effect_list_offers_entrances_emphasis_and_exits():
    assert {row["category"] for row in catalog()} == {"entrance", "emphasis", "exit"}


@pytest.mark.parametrize("kind", sorted(TRANSITIONS - {"cut"}))
def test_every_transition_saves_and_reopens(kind):
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    doc.apply([{"op": "set_transition", "slide_id": slide, "transition": {"kind": kind, "duration": 0.5, "direction": "left"}}])
    assert reopened(doc).slide_details(slide)["transition"]["kind"] == kind


def test_new(subtests):
    with subtests.test("a slide copied into another deck brings its picture and effects"):
        source = design_review()
        slide = source.query_slides()[0]["id"]
        clip = source.copy(slide)
        target = SPTDocument.new()
        target.paste(clip, slide_id=target.query_slides()[0]["id"], index=1)
        pasted = reopened(target).query_slides()[1]
        original = source.slide_details(slide)
        copy = reopened(target).slide_details(pasted["id"])
        assert len(copy["elements"]) == len(original["elements"])
        assert len(copy["timeline"]["tracks"]) == len(original["timeline"]["tracks"])
        assert not set(copy["object_ids"]) & set(original["object_ids"])
    with subtests.test("objects pasted on their own slide are offset new objects"):
        doc = SPTDocument.new()
        slide = doc.query_slides()[0]["id"]
        element = doc.add_shape(slide, BOX)
        doc.paste(doc.copy(slide, [element]), slide_id=slide)
        first, second = doc.slide_details(slide)["elements"]
        assert second["id"] != first["id"] and second["bounds"]["x"] > first["bounds"]["x"]
        doc.undo()
        assert len(doc.slide_details(slide)["elements"]) == 1
    with subtests.test("the motion preview shows a flying object moving"):
        doc = SPTDocument.new()
        slide = doc.query_slides()[0]["id"]
        element = doc.add_shape(slide, BOX)
        doc.apply([{"op": "add_effect", "slide_id": slide, "element_id": element, "effect": "fly-in-left"}])
        with client_for(doc) as (client, api):
            state = client.get(api + "document").json()["data"]
            guard = {k: state[k] for k in ("generation", "revision")}
            frames = client.get(f"{api}previews/{slide}/motion", params=guard).json()["data"]["frames"]
            across = [f[0]["bounds"]["x"] for f in frames]
            assert len(frames) > 5 and across[-1] == 100 and min(across) < 0


@contextmanager
def client_for(doc):
    import requests

    server = make_server(doc, token="t")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with requests.Session() as client:
            client.get(server.base_url + "/?token=t").raise_for_status()
            client.headers.update({"X-SLAI-Spt": "1"})
            yield client, server.base_url + "/api/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_cut_paste_hide_and_delete_through_the_editor_routes():
    doc = SPTDocument.new()
    first = doc.query_slides()[0]["id"]
    second = doc.add_slide("Second")
    element = doc.add_shape(second, BOX)
    doc.apply([{"op": "set_slide_link", "element_id": element, "target_slide_id": first}])
    with client_for(doc) as (client, api):
        def post(path, **body):
            current = client.get(api + "document").json()["data"]
            answer = client.post(api + path, json={**{k: current[k] for k in ("generation", "revision")}, **body})
            assert answer.ok, answer.text
            return answer.json()["data"]

        state = post("copy", slide=first, cut=True, view=second)  # the link to it goes with it
        assert [s["title"] for s in state["slides"]] == ["Second"] and state["clipboard"]["kind"] == "slide"
        state = post("paste", slide=second)
        assert [s["title"] for s in state["slides"]] == ["Second", "Title slide"]
        state = post("copy", slide=second, element_ids="all")
        assert state["clipboard"] == {"kind": "elements", "label": "1 object"}
        state = post("paste", slide=state["slides"][1]["id"])
        assert len(state["selected_objects"]) == 1
        state = post("edit", slide=second, operations=[{"op": "update_slide", "slide_id": second, "updates": {"hidden": True}}])
        assert state["slides"][0]["hidden"]
        state = post("edit", slide=second, operations=[{"op": "remove_slide", "slide_id": second, "unlink": True}])
        assert len(state["slides"]) == 1

"""Real native SGEO model assets, view validation and shared session state."""
import pytest

from src.utils.sgeo import SGEODocument
from src.utils.spt import SPTDocument
from src.utils.presentation_formats.spt_models import DEFAULT_VIEW
from src.utils.presentation_formats.utils.spt_errors import SPTError


def model_deck():
    geometry = SGEODocument.new("Assembly")
    first = geometry.add_box(width=2, depth=1, height=3)
    second = geometry.add_box(width=1, depth=1, height=1)
    geometry.move(second, 2, 0, 0)
    d = SPTDocument.new("Dynamic model")
    a = d.query_slides()[0]["id"]
    b = d.add_slide("Second")
    e = d.add_native_embed(a, "sgeo", geometry.dumps(), dict(x=40,y=40,width=300,height=240),
                           alt_text="Two boxes", view={"dynamic3d":DEFAULT_VIEW})
    return d,a,b,e,first,second


def test_slide_details(subtests):
    with subtests.test("mesh identity native roundtrip and bounds"):
        d,a,b,e,first,second = model_deck()
        item = d.slide_details(a)["elements"][0]
        asset = item["payload"]["asset_id"]
        mesh = d.model_render_data(asset)
        assert {p["id"] for p in mesh["parts"]} == {first,second}
        assert mesh["triangles"] == 24
        assert all(abs(n) <= 1.000001 for p in mesh["parts"] for n in p["positions"])
        reopened = SPTDocument.from_bytes(d.dumps())
        assert reopened.model_render_data(asset) == mesh
    with subtests.test("invalid view and camera are rejected"):
        d,a,b,e,*_ = model_deck()
        payload=d.slide_details(a)["elements"][0]["payload"]
        payload["view"]["dynamic3d"]["axis"]=[0,0,0]
        rev=d.revision
        with pytest.raises(SPTError):
            d.apply([dict(op="update_element",element_id=e,updates={"payload":payload})])
        assert d.revision == rev
        show=d.start_show()
        with pytest.raises(SPTError):
            show.control("model_view",target={"id":e,"zoom":float("inf")})
        show.control("next")
        with pytest.raises(SPTError):
            show.control("model_view",target={"id":e,"yaw":1})


def test_model_view_runtime_isolation_and_persistent_clock():
    d,a,b,e,*_ = model_deck()
    d.apply([dict(op="set_superimposed_layer",element_id=e,mode="direct")])
    now = [0.]
    show = d.start_show(clock=lambda: now[0],reduced_motion=False)
    rev = d.revision
    now[0]=3.
    show.control("model_view",target={"id":e,"yaw":20,"pitch":10,"zoom":1.5})
    frame=show.frame()
    assert frame["model_views"][e] == {"yaw":65,"pitch":40,"zoom":1.5}
    assert frame["dynamic_time"] == 3
    show.control("next")
    now[0]=5.
    frame=show.frame()
    assert frame["slide_id"] == b and frame["dynamic_time"] == 5
    assert frame["model_views"][e]["yaw"] == 65
    show.control("pause")
    now[0]=8.
    assert show.frame()["dynamic_time"] == 5
    show.control("pause")
    now[0]=10.
    assert show.frame()["dynamic_time"] == 7
    assert d.revision == rev
    assert d.start_show(clock=lambda:now[0]).frame()["model_views"] == {}

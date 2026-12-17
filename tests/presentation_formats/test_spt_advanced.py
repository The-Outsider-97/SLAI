"""Regression coverage for native editing, motion, playback and untrusted visual assets."""
import io
import zipfile
from uuid import uuid4

import pytest

from src.utils.presentation_formats.spt_animations import evaluate_track, validate_track
from src.utils.presentation_formats.spt_interpolation import mix_color
from src.utils.presentation_formats.spt_motion import LEG_EASINGS, SHAPES, ease
from src.utils.presentation_formats.spt_visual import inspect_visual
from src.utils.sdrw import SDRWDocument
from src.utils.spt import SPTDocument, SPTError

BOX = dict(x=0, y=0, width=120, height=60)


def track(target, prop, *values, **options):
    return {"id": str(uuid4()), "effect": "keyframe", "target_id": target, "property": prop,
            "duration": 3, "trigger": "absolute", "easing": "linear", **options,
            "keyframes": [{"offset": i/(len(values)-1), "value": v} for i,v in enumerate(values)]}


def outline(x):
    return {"closed": True, "vertices": [
        {"id": "a", "x": 0, "y": 0}, {"id": "b", "x": x, "y": 0, "cx": .5, "cy": -.2},
        {"id": "c", "x": 1, "y": 1}, {"id": "d", "x": 0, "y": 1}]}


def sequence(doc, s, tracks):
    doc.apply([{"op": "set_animation_sequence", "slide_id": s, "tracks": tracks}])


def deck():
    doc = SPTDocument.new()
    s = doc.query_slides()[0]["id"]
    item = doc.add_shape(s, BOX, text="Aruba\n\u03b1\u03b2", style={"text_fit":"scale", "font_size":16})
    return doc, s, item


def test_shape_text_resizes_duplicates_and_round_trips():
    doc, s, item = deck()
    doc.apply([{"op":"set_text", "element_id":item, "text":"Bonaire\n\u6771\u4eac"},
               {"op":"update_element", "element_id":item,
                "updates":{"bounds":dict(BOX,width=240,height=120)}}])
    doc.paste(doc.copy(s,[item]), slide_id=s)
    raw = doc.dumps()
    restored = SPTDocument.from_bytes(raw)
    assert restored.dumps() == raw
    commands = restored.compile_slide(s)["commands"]
    assert len(commands) == 2 and commands[0]["id"] != commands[1]["id"]
    for cmd in commands:
        assert cmd["style"]["font_size"] == 32
        assert cmd["payload"]["paragraphs"][1]["runs"][0]["text"] == "\u6771\u4eac"
    pptx, _ = restored.to_pptx()
    with zipfile.ZipFile(io.BytesIO(pptx)) as archive:
        assert b"Bonaire" in archive.read("ppt/slides/slide1.xml")
    doc.undo()
    doc.undo()
    assert doc.compile_slide(s)["commands"][0]["style"]["font_size"] == 16


def test_shared_evaluator_restores_base_keys_motion_styles_and_geometry():
    doc, s, item = deck()
    payload = doc.compile_slide(s)["commands"][0]["payload"]
    doc.apply([{"op":"update_element","element_id":item,"updates":{"payload":dict(payload,geometry=outline(1))}}])
    frames = [track(item,"rotation",0,45,180,360,pivot=[.5,.5]),track(item,"x",0,100,200,300),
              track(item,"scale_x",1,1.2,.8,1),track(item,"scale_y",1,1.2,.8,1),
              track(item,"fill_color","#0000ff","#800080","#ff0000","#00ff00",space="oklab"),
              track(item,"font_family","Arial","Georgia",crossfade=True),track(item,"font_size",16,40),
              track(item,"geometry",outline(1),outline(.7))]
    sequence(doc,s,frames)
    doc = SPTDocument.from_bytes(doc.dumps())
    from xml.etree import ElementTree as ET
    pptx,_ = doc.to_pptx()
    with zipfile.ZipFile(io.BytesIO(pptx)) as archive:
        root = ET.fromstring(archive.read("ppt/slides/slide1.xml"))
        ns = {"a":"http://schemas.openxmlformats.org/drawingml/2006/main"}
        assert root.find(".//a:custGeom/a:pathLst/a:path/a:quadBezTo",ns) is not None
        assert root.find(".//a:custGeom/a:pathLst/a:path/a:close",ns) is not None
    clock = [0.]
    show = doc.start_show(clock=lambda:clock[0])
    for t in (0,1,1.5,2,3):
        clock[0] = t
        scene = doc.compile_slide(s,time_seconds=t)
        assert scene == show.frame(presenter=True)["scene"] == show.frame(presenter=False)["scene"]
        cmd = scene["commands"][0]
        if t==1.5:
            assert cmd["style"]["font_transition"]["mix"] == .5
            assert cmd["geometry"]["vertices"][1]["x"] == pytest.approx(.85)
            assert cmd["style"]["font_size"] == 28
        else:
            assert cmd["transform"]["rotation"] == (0,45,180,360)[t]
            assert cmd["style"]["fill"] == ("#0000ff","#800080","#ff0000","#00ff00")[t]
    assert doc.compile_slide(s,authored=True)["commands"][0]["bounds"] == BOX
    assert doc.compile_slide(s,time_seconds=0,reduced_motion=True)["commands"][0]["style"]["fill"] == "#00ff00"


def test_invalid_morph_is_atomic():
    doc,s,item = deck()
    before = doc.dumps()
    other = outline(.5)
    other["vertices"][1]["id"] = "changed"
    for end in (other, {"vertices":[], "closed":True}, outline(-1)):
        with pytest.raises(SPTError):
            sequence(doc,s,[track(item,"geometry",outline(1),end)])
        assert doc.dumps() == before


@pytest.mark.parametrize("prop,value", [("opacity",1.01),("font_size",0),("font_family","url(example)"),
                                        ("stroke_color","red"),("width",-1),("italic",1)])
def test_bad_keys_are_rejected(prop,value):
    item = str(uuid4())
    with pytest.raises(SPTError):
        validate_track(track(item,prop,value,value),object_ids={item})


def test_color_alpha_angles_and_segment_easing():
    assert mix_color("#ff000000","#0000ffff",.5,"rgb") == "#0000ff80"
    assert mix_color("#ff0000","#0000ff",.5,"oklab") != "#800080"
    item = str(uuid4())
    for direction,result in (("cw",180),("ccw",0),("shortest",0)):
        t = validate_track(track(item,"rotation",10,350,direction=direction),object_ids={item})
        assert evaluate_track(t,1.5) == pytest.approx(result)
    t = track(item,"rotation",0,720)
    t["keyframes"][0].update(easing="custom",curve=[0,0,1,1])
    assert evaluate_track(validate_track(t,object_ids={item}),1.5) == pytest.approx(360,abs=.01)


@pytest.mark.parametrize("name",LEG_EASINGS)
def test_easing_endpoints(name):
    for t in (0,1):
        assert ease(name,t,[.2,.1,.8,.9]) == pytest.approx(t,abs=1e-5)


@pytest.mark.parametrize("shape",SHAPES)
def test_path_is_persistent_with_constant_speed_wait_return_and_reverse(shape):
    doc,s,item = deck()
    points = [dict(x=100,y=75,duration=.5,easing="linear",wait=.2),
              dict(x=200,y=0,duration=.75,easing="custom",curve=[.25,.25,.75,.75])]
    if shape in ("quadratic","cubic"):
        points[0]["handles"] = [20,10,70,25]
    doc.apply([dict(op="set_motion_path",element_id=item,slide_id=s,trigger="absolute",shape=shape,
                    points=points,orient="follow",constant=True,reverse=True,back=True,repeat=2)])
    copy = SPTDocument.from_bytes(doc.dumps())
    assert copy.compile_slide(s,time_seconds=.35)==doc.compile_slide(s,time_seconds=.35)
    assert copy.slide_details(s)["timeline"]["tracks"][0]["motion"]["shape"] == shape


@pytest.mark.parametrize("format",["PNG","JPEG","GIF","BMP","WEBP"])
def test_thumbnail_matches_content_and_preserves_source(format):
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB",(300,100),"#116688").save(out,format)
    raw = out.getvalue()
    meta,thumbnail = inspect_visual("a."+format.lower(),raw)
    assert meta["width"] == 300 and meta["height"] == 100
    with Image.open(io.BytesIO(thumbnail)) as preview:
        assert preview.width<=280 and preview.height<=200
    with pytest.raises(SPTError):
        inspect_visual("a.gif" if format!="GIF" else "a.png",raw)


@pytest.mark.parametrize("raw",[b"<svg><script/></svg>", b'<svg onload="a()"/>',
                                 b'<svg><image href="https://invalid.example"/></svg>',
                                 b'<!DOCTYPE svg><svg/>', b'<svg><path fill="url(external)"/></svg>',
                                 b'<svg><foreignObject/></svg>', b'<svg><g style="display:none"/></svg>'])
def test_untrusted_svg(raw):
    with pytest.raises(SPTError):
        inspect_visual("a.svg",raw)


def test_native_drawing_outline_and_invalid_input():
    d = SDRWDocument.new("Facade",unit="mm")
    d.add_polyline([(0,0),(50,100),(200,0)],closed=True)
    metadata,preview = inspect_visual("drawing.sdrw",d.dumps())
    assert metadata["unit"]=="mm" and metadata["outline"]["closed"]
    assert b"polyline" in preview and b"scale(1,-1)" in preview
    with pytest.raises(SPTError):
        inspect_visual("drawing.sdrw",d.dumps()[:40])


def test_shape_text_survives_group_rotation_and_target_cleanup():
    doc,s,item = deck()
    anchor = doc.add_shape(s,dict(BOX,x=150))
    group_id = str(uuid4())
    doc.apply([dict(op="group_elements",slide_id=s,element_ids=[item,anchor],group_id=group_id),
               dict(op="rotate_elements",slide_id=s,element_ids=[item,anchor],delta=90)])
    sequence(doc,s,[track(item,"text_color","#123456","#abcdef")])
    before = doc.dumps()
    command = next(c for c in doc.compile_slide(s,time_seconds=3)["commands"] if c["id"]==item)
    assert command["transform"]["rotation"] == 90
    assert command["style"]["color"]=="#abcdef"
    assert command["payload"]["paragraphs"][0]["runs"][0]["text"]=="Aruba"
    assert before==doc.dumps()
    doc.apply([dict(op="remove_element",element_id=item)])
    assert doc.slide_details(s)["timeline"]["tracks"]==[]
    doc.undo()
    assert doc.slide_details(s)["timeline"]["tracks"][0]["target_id"]==item


def test_native_sdrw_proxy_works_by_api_and_keeps_source_after_morph():
    drawing = SDRWDocument.new("Section",unit="mm")
    drawing.add_polyline([(0,0),(50,100),(200,0)],closed=True)
    source = drawing.dumps()
    doc = SPTDocument.new()
    s = doc.query_slides()[0]["id"]
    item = doc.add_native_embed(s,"sdrw",source,BOX,alt_text="Gable")
    payload = doc.compile_slide(s)["commands"][0]["payload"]
    first = payload["view"]["outline"]
    last = {**first,"vertices":[dict(v,x=.5) if i==1 else v for i,v in enumerate(first["vertices"])]}
    sequence(doc,s,[track(item,"geometry",first,last),track(item,"stroke_color","#111111","#887766")])
    copy = SPTDocument.from_bytes(doc.dumps())
    command = copy.compile_slide(s,time_seconds=3)["commands"][0]
    assert command["geometry"] == last
    assert command["style"]["stroke"] == "#887766"
    assert command["payload"]["view"]["outline"] == first
    with zipfile.ZipFile(io.BytesIO(copy.dumps())) as archive:
        assert archive.read("assets/"+payload["asset_id"])==source


def test_path_distance_constant_speed_and_coincident_waypoints():
    from math import dist, isfinite
    from src.utils.presentation_formats.spt_motion import sample
    canvas = {"width":1,"height":1}
    def run(points, **options):
        return sample(dict(shape="cubic",points=points,constant=True,**options),canvas)
    legs = [dict(x=100,y=0,duration=1,easing="linear",handles=[0,80,100,80])]
    route = run(legs)
    points = [(p[1],q[1]) for p,q in zip(route["x"],route["y"])]
    lengths = [dist(a,b) for a,b in zip(points,points[1:])]
    assert max(lengths)/min(lengths)<1.02
    reverse = run(legs,reverse=True)
    assert reverse["x"][0][1]==100 and reverse["x"][-1][1]==0
    runout = run(legs+[dict(x=100,y=0,duration=.5)],orient="follow")
    assert all(isfinite(v) for _,v in runout["turn"])


def test_relative_rotation_pivot_and_previous_triggers():
    doc,s,item=deck()
    sequence(doc,s,[track(item,"rotation",0,90,relative=True,pivot=[1,0],trigger="on-click"),
                    track(item,"italic",False,True,trigger="with-previous"),
                    track(item,"opacity",1,0,trigger="after-previous")])
    clicks = [{"kind":"click","time":1}]
    state = doc.compile_slide(s,event_history=clicks,time_seconds=4)["commands"][0]
    assert state["bounds"]["x"] == pytest.approx(120)
    assert state["bounds"]["y"] == pytest.approx(-120)
    assert state["style"]["italic"] and state["style"]["opacity"]==1
    assert doc.compile_slide(s,time_seconds=20)["commands"][0]["transform"]["rotation"]==0
    assert doc.compile_slide(s,time_seconds=7,event_history=clicks)["commands"][0]["style"]["opacity"]==0

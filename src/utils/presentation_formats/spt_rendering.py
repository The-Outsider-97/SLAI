"""Renderer-neutral display-list compiler used by editing, playback and export."""
from __future__ import annotations

from copy import deepcopy
from math import cos, radians, sin

from . import spt_paint
from .spt_styles import resolve_background, resolve_style
from .spt_timeline import evaluate_timeline
from .utils.spt_errors import ReferenceError


def _apply_motion(element, state, canvas):
    """Fold relative motion into the origin, rotation and scale, so every renderer shows it without knowing about it."""
    zoom, spin = max(0.0, state.get("zoom", 1.0)), state.get("spin", 0.0) + state.get("path_turn", 0.0)
    dx = (state.get("shift_x", 0.0) + state.get("path_x", 0.0)) * canvas["width"]
    dy = (state.get("shift_y", 0.0) + state.get("path_y", 0.0)) * canvas["height"]
    box, transform = element["bounds"], element["transform"]
    if zoom != 1 or spin:
        half_w = transform["scale_x"] * box["width"] / 2
        half_h = transform["scale_y"] * box["height"] / 2
        before, after = radians(transform["rotation"]), radians(transform["rotation"] + spin)
        box["x"] += cos(before) * half_w - sin(before) * half_h - zoom * (cos(after) * half_w - sin(after) * half_h)
        box["y"] += sin(before) * half_w + cos(before) * half_h - zoom * (sin(after) * half_w + cos(after) * half_h)
        transform["rotation"] += spin
        transform["scale_x"] *= zoom
        transform["scale_y"] *= zoom
    box["x"] += dx
    box["y"] += dy


def _routed(element, world, elements, slide):
    """A connector follows the objects it joins: its box comes from where they are now (after any motion), not from where it was drawn."""
    from . import spt_connectors
    boxes = {}
    for target in spt_connectors.references(element["payload"]):
        if target not in elements or target not in slide["object_ids"]:
            continue
        shown = world(elements[target])
        b = shown["bounds"]
        sx, sy = shown["transform"]["scale_x"], shown["transform"]["scale_y"]
        boxes[target] = {"x": b["x"], "y": b["y"], "width": b["width"] * sx, "height": b["height"] * sy, "rotation": shown["transform"]["rotation"]}
    element = dict(element)
    element["payload"] = dict(element["payload"])
    element["_boxes"] = boxes
    return element


def _draw_data(command, element, style, theme=None):
    """Attach the laid-out drawing of a chart, diagram or connector: every renderer paints these same items."""
    from . import spt_charts, spt_connectors, spt_diagrams, spt_draw as draw, spt_tables
    b, kind = command["bounds"], command["kind"]
    if kind == "table":
        command["table"] = spt_tables.resolve(element["payload"], b["width"], b["height"])
        return
    if kind == "chart":
        with draw.using(theme):
            out = spt_charts.layout(element["payload"], b["width"], b["height"])
    elif kind == "diagram":
        with draw.using(theme):
            out = spt_diagrams.layout(element["payload"], b["width"], b["height"])
    else:
        box, items = spt_connectors.drawing(element["payload"], element.get("_boxes", {}), style)
        command["bounds"] = {**b, **box}
        command["transform"] = {**command["transform"], "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0}
        out = {"items": items}
    command["drawing"] = out["items"]
    if kind == "chart":
        command["data_table"] = spt_charts.table(element["payload"])


def compile_slide(document, slide_id, *, time_seconds=0.0, event_history=(), reduced_motion=False, authored=False, only_track=None, prompts=False, motion=True, _only_objects=None):
    """`motion=False` leaves out the motion layer (shift, zoom, spin and motion paths): the position the property keys set."""
    slides = {s["id"]: s for s in document["slides"]}
    slide = slides.get(slide_id)
    if slide is None: raise ReferenceError("slide does not exist")
    elements = document["elements"]
    timeline = slide["timeline"]
    if only_track:
        wanted = only_track.split(",")        # one track, or the tracks of one motion path
        tracks = [t for t in timeline["tracks"] if t["id"] in wanted]
        if not tracks: raise ReferenceError("The animation no longer exists.")
        timeline = {"tracks":[{**t,"trigger":"absolute","delay":0} for t in tracks],"events":[]}
    animated = {} if authored else evaluate_timeline(timeline, time_seconds,
                                                      event_history=event_history, reduced_motion=reduced_motion)
    def with_state(base):
        item = deepcopy(base)
        state = animated.get(item["id"], {})
        if not state: return item
        box, transform = item["bounds"], item["transform"]
        for key in ("x","y"):
            if key in state: box[key] = state[key] + (box[key] if state.get(key+"_relative") else 0)
        # Work in object space. Size/scale anchors precede the rotation pivot and the relative path.
        for key in ("width","height","scale_x","scale_y","rotation"):
            if key not in state: continue
            target = box if key in ("width","height") else transform
            value = state[key] + (target[key] if state.get(key+"_relative") else 0)
            if key!="rotation": value=max(.0001,value)
            pivot = state.get(key+"_pivot")
            if not pivot:
                target[key]=value
                continue
            px,py = state.get("pivot_x",pivot[0]),state.get("pivot_y",pivot[1])
            def anchor():
                x,y = box["width"]*transform["scale_x"]*px, box["height"]*transform["scale_y"]*py
                angle = radians(transform["rotation"])
                return x*cos(angle)-y*sin(angle), x*sin(angle)+y*cos(angle)
            x,y = anchor()
            target[key]=value
            u,v = anchor()
            box["x"]+=x-u
            box["y"]+=y-v
        if "visible" in state: item["visible"] = state["visible"]
        if item["kind"]=="group" and motion: _apply_motion(item,state,document["canvas"])
        return item
    def world(element):
        item = with_state(element); seen = {item["id"]}; parent_id = item["parent_id"]
        while parent_id is not None:
            if parent_id in seen or parent_id not in elements: raise ReferenceError("invalid element parent chain")
            seen.add(parent_id); parent = with_state(elements[parent_id])
            item["visible"] = item["visible"] and parent["visible"]
            angle = radians(parent["transform"]["rotation"])
            x = item["bounds"]["x"] * parent["transform"]["scale_x"]
            y = item["bounds"]["y"] * parent["transform"]["scale_y"]
            item["bounds"]["x"] = parent["bounds"]["x"] + x*cos(angle)-y*sin(angle)
            item["bounds"]["y"] = parent["bounds"]["y"] + x*sin(angle)+y*cos(angle)
            item["transform"]["rotation"] += parent["transform"]["rotation"]
            item["transform"]["scale_x"] *= parent["transform"]["scale_x"]
            item["transform"]["scale_y"] *= parent["transform"]["scale_y"]
            parent_id = parent["parent_id"]
        return item
    from .spt_templates import is_empty_placeholder, master_commands
    from .spt_layers import superimposed
    overlays = superimposed(document) if _only_objects is None else []
    promoted = {r["element_id"] for r in overlays}
    commands = [] if _only_objects is not None else master_commands(document, slide, 1 + document["slide_order"].index(slide_id), len(document["slides"]))
    for object_id in slide["object_ids"]:
        if object_id in promoted or (_only_objects is not None and object_id not in _only_objects): continue
        if is_empty_placeholder(elements[object_id]) and not prompts: continue   # an unfilled placeholder never shows in a show or export
        element = world(elements[object_id])
        state = animated.get(object_id, {})
        if not element["visible"] or element["kind"] == "group": continue
        if prompts and elements[object_id].get("edit_hidden"): continue      # hidden while editing only: shows and exports still draw it
        style = resolve_style(document, slide, element)
        for key in ("opacity","fill_color","stroke_color","stroke_width","font_size","font_weight","font_family",
                    "line_spacing","letter_spacing","paragraph_spacing","italic","underline","strike","text_color","corner_radius"):
            if key in state:
                if key=="font_family" and isinstance(state[key],dict):
                    style["font_transition"]=state[key]
                    style[key]=state[key]["from"] if state[key]["mix"]<.5 else state[key]["to"]
                else:
                    style[{"fill_color":"fill","stroke_color":"stroke","text_color":"color"}.get(key,key)] = state[key]
        if "fill_color" in state:
            style.pop("fill_paint", None)          # an animated plain colour takes over from any gradient
        spt_paint.animate(style, state)
        spt_paint.finish(style)
        if element["kind"] == "sdrw":
            view = element["payload"].get("view", {})
            if element["payload"].get("visual") and "outline" in view and ("geometry" in state or "geometry" in element["payload"] or
                                      {"fill_color", "stroke_color", "stroke_width"} & state.keys()):
                for key, value in view["paint"].items():
                    style.setdefault(key, value * element["bounds"]["width"] if key == "stroke_width" else value)
                if "geometry" not in state:
                    state = {**state, "geometry": element["payload"].get("geometry", view["outline"])}
        if motion: _apply_motion(element, state, document["canvas"])
        if element["kind"] == "connector":
            element = _routed(element, world, elements, slide)
            if element is None: continue
        commands.append({"op": "draw", "id": object_id, "kind": element["kind"], "name": element["name"],
                         "bounds": element["bounds"], "transform": element["transform"],
                         "style": style, "payload": element["payload"],
                         "accessibility": element["accessibility"], "z_index": element["z_index"]})
        if element["kind"] in ("chart", "diagram", "connector", "table"):
            _draw_data(commands[-1], element, style, document.get("theme"))
        if "lineage" in element:
            commands[-1]["lineage"] = element["lineage"]
        if "placeholder" in element:
            commands[-1]["placeholder"] = {"role": element["placeholder"]["role"], "empty": is_empty_placeholder(elements[object_id])}
            if commands[-1]["placeholder"]["empty"]:
                layout = next((l for l in document["layouts"] if l["id"] == slide["layout_id"]), {})
                slot = next((p for p in layout.get("placeholders", []) if p["id"] == element["placeholder"]["id"]), {})
                commands[-1]["placeholder"]["prompt"] = slot.get("prompt") or "Click to add content"
        if "geometry" in state:
            commands[-1]["geometry"]=deepcopy(state["geometry"])
        if "action" in element:
            commands[-1]["action"] = element["action"]
        if "session_binding" in element:
            commands[-1]["session_binding"] = element["session_binding"]
        if "reveal_x" in state or "reveal_y" in state:
            commands[-1]["reveal"] = [state.get("reveal_x", 1.0), state.get("reveal_y", 1.0)]
        if "typing" in state:
            commands[-1]["typing"] = {"unit": state.get("typing_unit", "letter"), "progress": state["typing"],
                                      "cursor": state.get("typing_cursor", True)}
    if _only_objects is None and not authored and any(t.get("property") == "morph" for t in timeline["tracks"]):
        from .spt_morph import apply_morphs
        commands = apply_morphs(commands, timeline, animated)
    commands.sort(key=lambda c: c["z_index"])
    order = [eid for eid in slide["reading_order"] if eid not in promoted]
    if overlays:
        active = [r for r in overlays if r["slide_ids"] is None or slide_id in r["slide_ids"]]
        wanted = {r["element_id"] for r in active}
        indexed = {}
        for source in document["slides"]:
            ids = wanted.intersection(source["object_ids"])
            if not ids:
                continue
            compiled = compile_slide(document, source["id"], authored=True,
                                     prompts=prompts and source["id"] == slide_id, _only_objects=ids)
            for c in compiled["commands"]:
                indexed[c["id"]] = (c, source["id"])
        for r in active:
            eid = r["element_id"]
            if eid not in indexed:
                continue
            c, owner = indexed[eid]
            c["superimposed"] = {"mode": r["mode"], "source_slide_id": owner}
            commands.append(c)
            order.append(eid)
    return {"slide_id": slide_id, "revision": document["revision"], "canvas": deepcopy(document["canvas"]),
            "background": resolve_background(document, slide), "commands": commands,
            "reading_order": order}

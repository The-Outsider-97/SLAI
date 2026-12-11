"""Renderer-neutral display-list compiler used by editing, playback and export."""
from __future__ import annotations

from copy import deepcopy

from .spt_styles import resolve_background, resolve_style
from .spt_timeline import evaluate_timeline
from .utils.spt_errors import ReferenceError


def compile_slide(document, slide_id, *, time_seconds=0.0, event_history=(), reduced_motion=False, authored=False):
    slides = {s["id"]: s for s in document["slides"]}
    slide = slides.get(slide_id)
    if slide is None: raise ReferenceError("slide does not exist")
    elements = document["elements"]
    animated = {} if authored else evaluate_timeline(slide["timeline"], time_seconds,
                                                      event_history=event_history, reduced_motion=reduced_motion)
    commands = []
    def with_state(base):
        item = deepcopy(base); state = animated.get(item["id"], {})
        for key in ("x", "y", "width", "height"):
            if key in state: item["bounds"][key] = state[key]
        for key in ("rotation", "scale_x", "scale_y"):
            if key in state: item["transform"][key] = state[key]
        if "visible" in state: item["visible"] = state["visible"]
        return item
    def world(element):
        item = with_state(element); seen = {item["id"]}; parent_id = item["parent_id"]
        while parent_id is not None:
            if parent_id in seen or parent_id not in elements: raise ReferenceError("invalid element parent chain")
            seen.add(parent_id); parent = with_state(elements[parent_id])
            item["visible"] = item["visible"] and parent["visible"]
            item["bounds"]["x"] = parent["bounds"]["x"] + item["bounds"]["x"] * parent["transform"]["scale_x"]
            item["bounds"]["y"] = parent["bounds"]["y"] + item["bounds"]["y"] * parent["transform"]["scale_y"]
            item["transform"]["rotation"] += parent["transform"]["rotation"]
            item["transform"]["scale_x"] *= parent["transform"]["scale_x"]
            item["transform"]["scale_y"] *= parent["transform"]["scale_y"]
            parent_id = parent["parent_id"]
        return item
    for object_id in slide["object_ids"]:
        element = world(elements[object_id])
        state = animated.get(object_id, {})
        if not element["visible"] or element["kind"] == "group": continue
        style = resolve_style(document, slide, element)
        if "opacity" in state: style["opacity"] = state["opacity"]
        if "fill_color" in state: style["fill"] = state["fill_color"]
        commands.append({"op": "draw", "id": object_id, "kind": element["kind"], "name": element["name"],
                         "bounds": element["bounds"], "transform": element["transform"],
                         "style": style, "payload": element["payload"],
                         "accessibility": element["accessibility"], "z_index": element["z_index"]})
        if "action" in element:
            commands[-1]["action"] = element["action"]
    commands.sort(key=lambda c: c["z_index"])
    return {"slide_id": slide_id, "revision": document["revision"], "canvas": deepcopy(document["canvas"]),
            "background": resolve_background(document, slide), "commands": commands,
            "reading_order": list(slide["reading_order"])}

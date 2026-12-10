"""Atomic presentation commands shared by human, agent and import workflows."""
from __future__ import annotations

from copy import deepcopy

from .spt_animations import validate_track
from .spt_elements import validate_element
from .spt_slides import new_slide
from .spt_transitions import validate_transition
from .spt_types import ApplyResult
from .utils.spt_errors import ConflictError, ReferenceError, ValidationError
from .utils.spt_helpers import json_safe, new_id


def _slide(document, slide_id):
    for slide in document["slides"]:
        if slide["id"] == slide_id: return slide
    raise ReferenceError("slide does not exist")


def apply_operations(document, operations, *, expected_revision=None, operation_id=None):
    if expected_revision is not None and document["revision"] != expected_revision:
        raise ConflictError("stale presentation revision", context={"expected": expected_revision,
                                                                    "actual": document["revision"]})
    if not isinstance(operations, list) or not operations: raise ValidationError("operations must be a non-empty list")
    work = deepcopy(document); changed = set()
    for operation in operations:
        if not isinstance(operation, dict) or not isinstance(operation.get("op"), str):
            raise ValidationError("invalid presentation operation")
        op = operation["op"]
        if op == "add_slide":
            layout_id = operation.get("layout_id") or work["layouts"][0]["id"]
            slide = new_slide(layout_id, slide_id=operation.get("slide_id"), title=operation.get("title"))
            index = operation.get("index", len(work["slides"]))
            if type(index) is not int or not 0 <= index <= len(work["slides"]): raise ValidationError("invalid slide index")
            work["slides"].insert(index, slide); work["slide_order"].insert(index, slide["id"]); changed.add(slide["id"])
        elif op == "duplicate_slide":
            source = _slide(work, operation["slide_id"]); clone = deepcopy(source); clone["id"] = new_id()
            clone["title"] = operation.get("title", source["title"] + " copy")
            mapping = {}
            for eid in source["object_ids"]:
                copied = deepcopy(work["elements"][eid]); copied["id"] = new_id(); mapping[eid] = copied["id"]
                work["elements"][copied["id"]] = copied; changed.add(copied["id"])
            for copied_id in mapping.values():
                parent = work["elements"][copied_id]["parent_id"]
                if parent in mapping: work["elements"][copied_id]["parent_id"] = mapping[parent]
            clone["object_ids"] = [mapping[i] for i in source["object_ids"]]
            clone["reading_order"] = [mapping[i] for i in source["reading_order"]]
            for track in clone["timeline"]["tracks"]:
                track["id"] = new_id(); track["target_id"] = mapping[track["target_id"]]
            index = operation.get("index", work["slide_order"].index(source["id"]) + 1)
            work["slides"].insert(index, clone); work["slide_order"].insert(index, clone["id"]); changed.add(clone["id"])
        elif op == "remove_slide":
            slide = _slide(work, operation["slide_id"])
            if len(work["slides"]) == 1: raise ValidationError("a presentation must contain at least one slide")
            for eid in slide["object_ids"]: work["elements"].pop(eid, None); changed.add(eid)
            work["slides"].remove(slide); work["slide_order"].remove(slide["id"]); changed.add(slide["id"])
        elif op == "reorder_slides":
            order = operation["slide_order"]
            if len(order) != len(set(order)) or set(order) != set(work["slide_order"]): raise ValidationError("invalid slide order")
            indexed = {s["id"]: s for s in work["slides"]}; work["slide_order"] = list(order); work["slides"] = [indexed[i] for i in order]; changed.update(order)
        elif op == "add_element":
            slide = _slide(work, operation["slide_id"]); element = validate_element(deepcopy(operation["element"]), asset_ids=set(work["assets"]))
            if element["id"] in work["elements"]: raise ConflictError("element id already exists")
            work["elements"][element["id"]] = element; slide["object_ids"].append(element["id"]); slide["reading_order"].append(element["id"]); changed.add(element["id"])
        elif op == "update_element":
            eid = operation["element_id"]
            if eid not in work["elements"]: raise ReferenceError("element does not exist")
            if work["elements"][eid]["locked"] and not operation.get("unlock"): raise ConflictError("element is locked")
            updates = json_safe(operation["updates"])
            if "id" in updates or "kind" in updates: raise ValidationError("element identity/kind cannot be updated")
            work["elements"][eid].update(updates); validate_element(work["elements"][eid], asset_ids=set(work["assets"])); changed.add(eid)
        elif op == "remove_element":
            eid = operation["element_id"]
            if eid not in work["elements"]: raise ReferenceError("element does not exist")
            dependents = [i for i, e in work["elements"].items() if e["parent_id"] == eid]
            if dependents and not operation.get("cascade"): raise ConflictError("element has dependent children", context={"dependents": dependents})
            removing = {eid, *dependents}
            for slide in work["slides"]:
                slide["object_ids"] = [i for i in slide["object_ids"] if i not in removing]
                slide["reading_order"] = [i for i in slide["reading_order"] if i not in removing]
                slide["timeline"]["tracks"] = [t for t in slide["timeline"]["tracks"] if t["target_id"] not in removing]
            for item in removing: work["elements"].pop(item, None); changed.add(item)
        elif op == "update_slide":
            slide = _slide(work, operation["slide_id"]); updates = json_safe(operation["updates"])
            if set(updates) - {"title", "background", "notes", "comments", "hidden", "reading_order", "source_refs"}: raise ValidationError("unsupported slide update")
            slide.update(updates); changed.add(slide["id"])
        elif op == "set_layout":
            slide = _slide(work, operation["slide_id"])
            if operation["layout_id"] not in {x["id"] for x in work["layouts"]}: raise ReferenceError("layout does not exist")
            slide["layout_id"] = operation["layout_id"]; changed.add(slide["id"])
        elif op == "add_section":
            section = {"id": operation.get("section_id", new_id()), "name": str(operation["name"]),
                       "slide_ids": list(operation.get("slide_ids", []))}
            if any(i not in work["slide_order"] for i in section["slide_ids"]): raise ReferenceError("section refers to missing slide")
            if any(s["id"] == section["id"] for s in work["sections"]): raise ConflictError("section id already exists")
            work["sections"].append(section); changed.add(section["id"])
        elif op == "remove_section":
            before = len(work["sections"]); work["sections"] = [s for s in work["sections"] if s["id"] != operation["section_id"]]
            if len(work["sections"]) == before: raise ReferenceError("section does not exist")
            changed.add(operation["section_id"])
        elif op == "set_transition":
            slide = _slide(work, operation["slide_id"]); slide["transition"] = validate_transition(operation["transition"]); changed.add(slide["id"])
        elif op == "add_animation":
            slide = _slide(work, operation["slide_id"]); track = deepcopy(operation["track"])
            track.setdefault("id", new_id())
            track = validate_track(track, object_ids=set(slide["object_ids"]))
            if any(t["id"] == track["id"] for t in slide["timeline"]["tracks"]): raise ConflictError("animation id already exists")
            slide["timeline"]["tracks"].append(track); changed.update({slide["id"], track["id"]})
        elif op == "set_theme":
            work["theme"] = json_safe(operation["theme"]); changed.add(work["document_id"])
        else: raise ValidationError(f"unsupported presentation operation: {op}")
    work["revision"] += 1
    return work, ApplyResult(work["revision"], tuple(sorted(changed)), operation_id)

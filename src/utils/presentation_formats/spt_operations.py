"""Atomic presentation commands shared by human, agent and import workflows."""
from __future__ import annotations

from copy import deepcopy

from .spt_animations import validate_track
from .spt_elements import edit_text, new_element, text_payload, validate_element
from .spt_slides import new_slide
from .spt_transitions import validate_transition
from .spt_types import ApplyResult
from .utils.spt_errors import ConflictError, ReferenceError, ValidationError
from .utils.spt_helpers import finite, json_safe, new_id


def _slide(document, slide_id):
    for slide in document["slides"]:
        if slide["id"] == slide_id: return slide
    raise ReferenceError("slide does not exist")


def _arrange(work, operation):
    """Arrange selected top-level objects in slide coordinates, as one undo step."""
    slide = _slide(work, operation["slide_id"])
    ids = operation["element_ids"]
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or set(ids) - set(slide["object_ids"]):
        raise ValidationError("select objects on this slide")
    items = [work["elements"][i] for i in ids]
    if any(item["locked"] or item["parent_id"] is not None for item in items):
        raise ConflictError("arrangement requires unlocked top-level objects")
    mode = operation["mode"]
    if mode in {"front", "back"}:
        selected = set(ids)
        stack = sorted(slide["object_ids"], key=lambda eid: work["elements"][eid]["z_index"])
        keep = [eid for eid in stack if eid not in selected]
        if not keep:
            return ids
        moving = [eid for eid in stack if eid in selected]
        base = (work["elements"][keep[-1]]["z_index"] + 1 if mode == "front"
                else work["elements"][keep[0]]["z_index"] - len(moving))
        for offset, eid in enumerate(moving):
            work["elements"][eid]["z_index"] = base + offset
        return ids
    if mode == "move":
        dx = finite(operation["dx"], "horizontal movement")
        dy = finite(operation["dy"], "vertical movement")
        for item in items:
            item["bounds"]["x"] += dx
            item["bounds"]["y"] += dy
        return ids
    axis = operation["axis"]
    if axis not in ("x", "y") or mode not in ("start", "center", "end", "distribute"):
        raise ValidationError("unknown alignment or distribution")
    for item in items:
        transform = item["transform"]
        if any(transform[k] for k in ("rotation", "skew_x", "skew_y")) or any(transform[k] != 1 for k in ("scale_x", "scale_y")):
            raise ValidationError("alignment requires axis-aligned, unscaled objects")
    size = "width" if axis == "x" else "height"
    boxes = sorted((item["bounds"] for item in items), key=lambda box: box[axis])
    low = min(box[axis] for box in boxes)
    high = max(box[axis] + box[size] for box in boxes)
    if mode == "distribute":
        if len(boxes) < 3: raise ValidationError("distribution requires three or more objects")
        # Keep the first and last objects anchored, including when their extents overlap.
        gap = (boxes[-1][axis] - low - sum(box[size] for box in boxes[:-1])) / (len(boxes) - 1)
        cursor = low
        for box in boxes:
            box[axis] = cursor
            cursor += box[size] + gap
    else:
        if len(boxes) == 1:
            low, high = 0, work["canvas"][size]
        factor = {"start": 0, "center": 0.5, "end": 1}[mode]
        for box in boxes:
            box[axis] = low + factor * (high - low - box[size])
    return ids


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
                copied = work["elements"][copied_id]
                if copied.get("action", {}).get("slide_id") == source["id"]:
                    copied["action"]["slide_id"] = clone["id"]
            clone["object_ids"] = [mapping[i] for i in source["object_ids"]]
            clone["reading_order"] = [mapping[i] for i in source["reading_order"]]
            for track in clone["timeline"]["tracks"]:
                track["id"] = new_id(); track["target_id"] = mapping[track["target_id"]]
            index = operation.get("index", work["slide_order"].index(source["id"]) + 1)
            if type(index) is not int or not 0 <= index <= len(work["slides"]):
                raise ValidationError("invalid slide index")
            work["slides"].insert(index, clone); work["slide_order"].insert(index, clone["id"]); changed.add(clone["id"])
        elif op == "remove_slide":
            slide = _slide(work, operation["slide_id"])
            if len(work["slides"]) == 1: raise ValidationError("a presentation must contain at least one slide")
            for section in work["sections"]:
                if slide["id"] in section["slide_ids"]:
                    section["slide_ids"].remove(slide["id"])
                    changed.add(section["id"])
            # Links from surviving slides are checked on the final transaction.
            # A caller can explicitly unlink or retarget them in this same batch.
            for eid in slide["object_ids"]: work["elements"].pop(eid, None); changed.add(eid)
            work["slides"].remove(slide); work["slide_order"].remove(slide["id"]); changed.add(slide["id"])
        elif op == "reorder_slides":
            order = operation["slide_order"]
            if len(order) != len(set(order)) or set(order) != set(work["slide_order"]): raise ValidationError("invalid slide order")
            indexed = {s["id"]: s for s in work["slides"]}; work["slide_order"] = list(order); work["slides"] = [indexed[i] for i in order]; changed.update(order)
        elif op in {"add_element", "insert_object"}:
            slide = _slide(work, operation["slide_id"])
            if op == "add_element":
                element = validate_element(operation["element"], asset_ids=set(work["assets"]))
            else:
                kind = operation["kind"]
                if kind not in {"text", "shape"}: raise ValidationError("insert_object supports text and shape")
                element = new_element(kind, operation["bounds"], element_id=operation.get("element_id"),
                                  name=operation.get("name"), role="paragraph" if kind == "text" else "decorative",
                                  payload=text_payload(operation.get("text", "")) if kind == "text" else {"shape": operation.get("shape", "rectangle")},
                                  style=operation.get("style"))
            if element["id"] in work["elements"]: raise ConflictError("element id already exists")
            work["elements"][element["id"]] = element
            slide["object_ids"].append(element["id"])
            slide["reading_order"].append(element["id"])
            changed.add(element["id"])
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
            if work["elements"][eid]["locked"]: raise ConflictError("element is locked")
            dependents = [i for i, e in work["elements"].items() if e["parent_id"] == eid]
            if dependents and not operation.get("cascade"): raise ConflictError("element has dependent children", context={"dependents": dependents})
            removing = {eid}
            children = {}
            for item in work["elements"].values():
                children.setdefault(item["parent_id"], []).append(item["id"])
            pending = [eid]
            while pending:
                for child in children.get(pending.pop(), ()):
                    if child not in removing:
                        if work["elements"][child]["locked"]: raise ConflictError("a descendant is locked")
                        removing.add(child)
                        pending.append(child)
            for slide in work["slides"]:
                slide["object_ids"] = [i for i in slide["object_ids"] if i not in removing]
                slide["reading_order"] = [i for i in slide["reading_order"] if i not in removing]
                slide["timeline"]["tracks"] = [t for t in slide["timeline"]["tracks"] if t["target_id"] not in removing]
            for item in removing: work["elements"].pop(item, None); changed.add(item)
        elif op == "arrange_elements":
            changed.update(_arrange(work, operation))
        elif op == "set_text":
            element = work["elements"].get(operation["element_id"])
            if element is None or element["kind"] != "text": raise ValidationError("select a text object")
            if element["locked"]: raise ConflictError("element is locked")
            element["payload"] = edit_text(element["payload"], operation["text"])
            changed.add(element["id"])
        elif op == "set_slide_link":
            element = work["elements"].get(operation["element_id"])
            if element is None: raise ReferenceError("element does not exist")
            if element["locked"]: raise ConflictError("element is locked")
            target = operation["target_slide_id"]
            if target is None:
                element.pop("action", None)
            else:
                element["action"] = {"slide_id": _slide(work, target)["id"]}
            changed.add(element["id"])
        elif op == "resize_canvas":
            for key in ("width", "height"):
                work["canvas"][key] = finite(operation[key], key, minimum=0.01)
            changed.add(work["document_id"])
        elif op == "rename_presentation":
            title = operation["title"]
            if not isinstance(title, str) or not title.strip() or len(title) > 512:
                raise ValidationError("presentation title must be 1 to 512 characters")
            work["title"] = title.strip()
            changed.add(work["document_id"])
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
        elif op == "set_animation_sequence":
            slide = _slide(work, operation["slide_id"])
            # Full timeline validation after the batch checks ids, composition and budgets.
            slide["timeline"]["tracks"] = json_safe(operation["tracks"])
            changed.add(slide["id"])
        elif op == "set_theme":
            work["theme"] = json_safe(operation["theme"]); changed.add(work["document_id"])
        else: raise ValidationError(f"unsupported presentation operation: {op}")
    work["revision"] += 1
    return work, ApplyResult(work["revision"], tuple(sorted(changed)), operation_id)

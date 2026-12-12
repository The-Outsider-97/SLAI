"""Groups of objects.

A group made here is an ordinary `group` element whose coordinate system is the slide itself (origin 0,0, no turn or
scale), so its members keep plain slide coordinates and every renderer and tool shows them without knowing about it.
A group brought in from elsewhere may be offset or scaled; ungrouping folds that into its members first.
"""
from __future__ import annotations

from .spt_elements import new_element
from .utils.spt_errors import ConflictError, ReferenceError, ValidationError


def is_plain(element):
    """A group whose members are already in slide coordinates."""
    if not element or element["kind"] != "group" or element["parent_id"] is not None or not element["visible"]:
        return False
    box, transform = element["bounds"], element["transform"]
    return (not box["x"] and not box["y"] and transform["scale_x"] == 1 and transform["scale_y"] == 1
            and not any(transform[k] for k in ("rotation", "skew_x", "skew_y")))


def members(work, slide, group_id):
    return [i for i in slide["object_ids"] if work["elements"][i]["parent_id"] == group_id]


def _forget(work, slide, ids):
    slide["object_ids"] = [i for i in slide["object_ids"] if i not in ids]
    slide["reading_order"] = [i for i in slide["reading_order"] if i not in ids]
    slide["timeline"]["tracks"] = [t for t in slide["timeline"]["tracks"] if t["target_id"] not in ids]
    for item in ids:
        del work["elements"][item]


def dissolve(work, slide, group_id):
    """Remove the group and leave its members where they are on screen."""
    group = work["elements"][group_id]
    inside = members(work, slide, group_id)
    for eid in inside:
        item = work["elements"][eid]
        box, transform, outer = item["bounds"], item["transform"], group["transform"]
        box["x"] = group["bounds"]["x"] + box["x"] * outer["scale_x"]
        box["y"] = group["bounds"]["y"] + box["y"] * outer["scale_y"]
        transform["rotation"] += outer["rotation"]
        transform["scale_x"] *= outer["scale_x"]
        transform["scale_y"] *= outer["scale_y"]
        item["visible"] = item["visible"] and group["visible"]
        item["parent_id"] = group["parent_id"]
    _forget(work, slide, [group_id])
    return [group_id, *inside]


def dissolve_leftover(work, slide, group_id):
    """A group of fewer than two objects is no group."""
    group = work["elements"].get(group_id)
    if not is_plain(group) or len(members(work, slide, group_id)) > 1:
        return []
    return dissolve(work, slide, group_id)


def group(work, slide, ids, *, group_id=None, name=None):
    if not isinstance(ids, list) or len(ids) < 2 or len(set(ids)) != len(ids) or set(ids) - set(slide["object_ids"]):
        raise ValidationError("select two or more objects on this slide to group them")
    items = [work["elements"][i] for i in ids]
    if any(item["kind"] == "group" for item in items):
        raise ValidationError("name the objects to group, not a group")
    if any(item["locked"] for item in items):
        raise ConflictError("unlock the objects before grouping them")
    before = {item["parent_id"] for item in items} - {None}
    if any(not is_plain(work["elements"][parent]) for parent in before):
        raise ConflictError("ungroup the imported group first")
    if group_id in work["elements"]:
        raise ConflictError("element id already exists")
    taken = {work["elements"][i]["name"] for i in slide["object_ids"]}
    number = 1
    while f"Group {number}" in taken:
        number += 1
    canvas = work["canvas"]
    element = new_element("group", {"x": 0, "y": 0, "width": canvas["width"], "height": canvas["height"]},
                          element_id=group_id, name=name or f"Group {number}",
                          z_index=max(item["z_index"] for item in items))
    work["elements"][element["id"]] = element
    slide["object_ids"].append(element["id"])
    slide["reading_order"].append(element["id"])
    for item in items:
        item["parent_id"] = element["id"]
    changed = [element["id"], *ids]
    for old in before:
        changed += dissolve_leftover(work, slide, old)
    return changed


def ungroup(work, slide, ids):
    """Dissolve every group that is named, or that a named object belongs to."""
    if not isinstance(ids, list) or not ids or set(ids) - set(slide["object_ids"]):
        raise ReferenceError("select a group on this slide")
    groups = []
    for eid in ids:
        item = work["elements"][eid]
        found = eid if item["kind"] == "group" else item["parent_id"]
        if found is not None and found not in groups:
            groups.append(found)
    if not groups:
        raise ValidationError("these objects are not grouped")
    changed = []
    for group_id in groups:
        if work["elements"][group_id]["locked"] or any(work["elements"][i]["locked"] for i in members(work, slide, group_id)):
            raise ConflictError("unlock the group before ungrouping it")
        changed += dissolve(work, slide, group_id)
    return changed

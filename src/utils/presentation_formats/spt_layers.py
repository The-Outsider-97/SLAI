"""Stacking order and group membership for the Objects & Layers panel.

Groups here are one level deep by design: a group's members keep slide coordinates (see spt_groups.py), and clipboard,
turning, connector routing and template extraction all rely on that. So the panel can move an object into or out of a group
and reorder anything, but it never puts a group inside a group; that would need those features to compose transforms first.
Reordering only changes `z_index`; identity, names, animation and connectors are untouched.
"""
from __future__ import annotations

from .spt_groups import dissolve_leftover, is_plain, members
from .utils.spt_errors import ConflictError, ReferenceError, ValidationError


def _leaves(work, slide):
    """Drawn objects of the slide from back to front. Groups are not drawn, so they are not part of the order."""
    items = [work["elements"][i] for i in slide["object_ids"]]
    return [e["id"] for e in sorted((e for e in items if e["kind"] != "group"), key=lambda e: (e["z_index"], slide["object_ids"].index(e["id"])))]


def _block(work, slide, element_id):
    element = work["elements"][element_id]
    return members(work, slide, element_id) if element["kind"] == "group" else [element_id]


def _on_slide(slide, ids, label):
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or set(ids) - set(slide["object_ids"]):
        raise ReferenceError(f"{label} must be objects on this slide")


def _settle_groups(work, slide):
    """A group sits at the level of its front-most member, as when it was made."""
    for eid in slide["object_ids"]:
        element = work["elements"][eid]
        if element["kind"] == "group":
            inside = members(work, slide, eid)
            if inside:
                element["z_index"] = max(work["elements"][i]["z_index"] for i in inside)


def place(work, slide, ids, target_id, position):
    """Put `ids` (objects, or groups with all their members) directly above or below `target_id`, keeping their own order."""
    _on_slide(slide, ids, "the objects to move")
    if target_id not in slide["object_ids"]:
        raise ReferenceError("the place to move to is not on this slide")
    if position not in {"above", "below"}:
        raise ValidationError("position is above or below")
    if any(work["elements"][i]["locked"] for i in ids):
        raise ConflictError("unlock the objects before moving them")
    moving = {leaf for i in ids for leaf in _block(work, slide, i)}
    target = _block(work, slide, target_id)
    if not moving or not target or set(target) & moving:
        raise ValidationError("choose a different place to move to")
    order = _leaves(work, slide)
    rest = [i for i in order if i not in moving]
    spots = [rest.index(t) for t in target]
    at = max(spots) + 1 if position == "above" else min(spots)
    new = rest[:at] + [i for i in order if i in moving] + rest[at:]
    changed = []
    for number, eid in enumerate(new):
        if work["elements"][eid]["z_index"] != number:
            work["elements"][eid]["z_index"] = number
            changed.append(eid)
    _settle_groups(work, slide)
    return changed or list(ids)


def reparent(work, slide, ids, parent_id):
    """Move objects into the group `parent_id`, or out of their group when it is None. Nothing moves on the slide."""
    _on_slide(slide, ids, "the objects to move")
    if parent_id is not None:
        if parent_id not in slide["object_ids"] or work["elements"][parent_id]["kind"] != "group":
            raise ReferenceError("choose a group on this slide")
        if not is_plain(work["elements"][parent_id]):
            raise ConflictError("an imported group cannot take more objects; ungroup it first")
        if work["elements"][parent_id]["locked"]:
            raise ConflictError("unlock the group first")
    changed, olds = [], []
    for eid in ids:
        item = work["elements"][eid]
        if item["kind"] == "group":
            raise ValidationError("a group cannot go inside a group; move its objects instead")
        if item["locked"]:
            raise ConflictError("unlock the objects before moving them")
        old = item["parent_id"]
        if old is not None and not is_plain(work["elements"][old]):
            raise ConflictError("ungroup the imported group first")
        if old == parent_id:
            continue
        item["parent_id"] = parent_id
        changed.append(eid)
        if old is not None:
            olds.append(old)
    for old in dict.fromkeys(olds):
        changed += dissolve_leftover(work, slide, old)
    _settle_groups(work, slide)
    return changed or list(ids)


# Presentation-wide overlays retain their original slide ownership. The record
# is a reference policy, never a second element or copy of its assets.
SUPERIMPOSED_KINDS = frozenset({"text", "shape", "image", "sdrw", "table", "chart", "diagram", "sgeo"})
SUPERIMPOSED_LIMIT = 64


def superimposed(document):
    return document["extensions"].get("superimposed_layers", [])


def validate_superimposed(document):
    from .utils.spt_helpers import require_id
    records = superimposed(document)
    if not isinstance(records, list) or len(records) > SUPERIMPOSED_LIMIT:
        raise ValidationError("At most 64 superimposed layers are supported.")
    if not records:
        return
    owners = {eid: s["id"] for s in document["slides"] for eid in s["object_ids"]}
    slides = set(document["slide_order"])
    elements = document["elements"]
    animated = {eid for s in document["slides"] for t in s["timeline"]["tracks"]
                for eid in (t["target_id"], t.get("morph", {}).get("to"))}
    from .spt_connectors import references
    connected = {eid for e in elements.values() if e["kind"] == "connector"
                 for eid in references(e["payload"])}
    seen = set()
    for r in records:
        if not isinstance(r, dict) or set(r) != {"element_id", "mode", "slide_ids"}:
            raise ValidationError("Invalid superimposed layer record.")
        eid = require_id(r["element_id"], "layer element")
        if eid in seen or eid not in owners or eid not in elements:
            raise ReferenceError("Layer must reference one distinct owned object.")
        seen.add(eid)
        item = elements[eid]
        if (item["kind"] not in SUPERIMPOSED_KINDS or item["parent_id"] is not None
                or "placeholder" in item or eid in animated or eid in connected):
            raise ValidationError("A superimposed layer must be a standalone supported object without slide-local tracks, template placeholders or connector references.")
        if item["kind"] == "sgeo":
            from .spt_models import model_view
            if model_view(item) is None or r["mode"] != "direct":
                raise ValidationError("A 3D layer requires a dynamic native model in direct mode.")
        if r["mode"] not in ("direct", "click_through"):
            raise ValidationError("Layer mode must be direct or click_through.")
        action = item.get("action") or {}
        if action and (r["mode"] == "click_through" or
                       (action.get("kind") == "sequence" and action.get("trigger") != "activate")):
            raise ValidationError("Layers support manual actions in direct mode only.")
        scope = r["slide_ids"]
        if scope is not None:
            if not isinstance(scope, list) or not scope or len(scope) > len(slides):
                raise ValidationError("Choose a nonempty layer slide scope, or the whole presentation.")
            for sid in scope:
                require_id(sid, "layer slide")
            if len(set(scope)) != len(scope) or set(scope) - slides or owners[eid] not in scope:
                raise ReferenceError("Layer scope must contain distinct existing slides including its source slide.")


def set_superimposed(document, operation):
    from .utils.spt_helpers import require_id
    if set(operation) - {"op", "element_id", "mode", "slide_ids", "position"} or "mode" not in operation:
        raise ValidationError("Invalid superimposed layer operation.")
    eid = require_id(operation.get("element_id"), "layer element")
    item = document["elements"].get(eid)
    if item is None:
        raise ReferenceError("Layer object does not exist.")
    if item["locked"]:
        raise ConflictError("Unlock the object before changing its layer policy.")
    records = list(superimposed(document))
    old = next((i for i, r in enumerate(records) if r["element_id"] == eid), len(records))
    records = [r for r in records if r["element_id"] != eid]
    mode = operation["mode"]
    position = operation.get("position")
    if position not in (None, "front", "back"):
        raise ValidationError("Layer position must be front or back.")
    if mode is not None:
        record = {"element_id": eid, "mode": mode, "slide_ids": operation.get("slide_ids")}
        records.insert(0 if position == "back" else len(records) if position == "front" else old, record)
    if records:
        document["extensions"]["superimposed_layers"] = records
    else:
        document["extensions"].pop("superimposed_layers", None)
    validate_superimposed(document)


def prune_superimposed(document, before):
    """Only prune references removed by this transaction; do not repair malformed input."""
    removed_elements = set(before["elements"]) - set(document["elements"])
    removed_slides = set(before["slide_order"]) - set(document["slide_order"])
    if not removed_elements and not removed_slides:
        return
    records = []
    for r in superimposed(document):
        if r["element_id"] in removed_elements:
            continue
        scope = r["slide_ids"]
        records.append({**r, "slide_ids": [s for s in scope if s not in removed_slides]} if scope is not None else r)
    if records:
        document["extensions"]["superimposed_layers"] = records
    else:
        document["extensions"].pop("superimposed_layers", None)

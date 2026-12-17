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

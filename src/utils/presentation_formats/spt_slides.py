"""Slides, sections, masters and layouts."""
from __future__ import annotations

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import json_safe, new_id, require_id


def new_master(name="Default master", *, master_id=None, style=None):
    return {"id": require_id(master_id) if master_id else new_id(), "name": str(name),
            "style": json_safe(style or {}), "objects": []}


def new_layout(master_id, name="Blank", *, layout_id=None, style=None, placeholders=None):
    return {"id": require_id(layout_id) if layout_id else new_id(), "master_id": require_id(master_id),
            "name": str(name), "style": json_safe(style or {}),
            "placeholders": json_safe(placeholders or [])}


def new_slide(layout_id, *, slide_id=None, title=None, background=None):
    return {"id": require_id(slide_id) if slide_id else new_id(), "title": title or "Untitled slide",
            "layout_id": require_id(layout_id), "background": json_safe(background or {}),
            "object_ids": [], "reading_order": [], "notes": [], "comments": [], "hidden": False,
            "transition": {"kind": "cut", "duration": 0.0}, "timeline": {"tracks": [], "events": []},
            "source_refs": []}


def validate_slide(slide, *, layout_ids, element_ids):
    required = {"id", "title", "layout_id", "background", "object_ids", "reading_order", "notes",
                "comments", "hidden", "transition", "timeline", "source_refs"}
    if not isinstance(slide, dict) or set(slide) != required:
        raise ValidationError("invalid slide fields")
    require_id(slide["id"])
    if slide["layout_id"] not in layout_ids:
        raise ValidationError("slide refers to a missing layout")
    if any(i not in element_ids for i in slide["object_ids"]):
        raise ValidationError("slide refers to a missing element")
    if len(set(slide["object_ids"])) != len(slide["object_ids"]):
        raise ValidationError("slide object order contains duplicates")
    if set(slide["reading_order"]) - set(slide["object_ids"]) or len(set(slide["reading_order"])) != len(slide["reading_order"]):
        raise ValidationError("invalid slide reading order")
    json_safe(slide)
    return slide

"""Margin lines: deck-wide editing aids, in points from each edge of the slide. They are never shown in a show or export."""
from __future__ import annotations

import re

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite, new_id

SIDES = ("top", "right", "bottom", "left")
ACROSS = (("left", "right", "width"), ("top", "bottom", "height"))


def validate_margins(value, canvas):
    if not isinstance(value, dict) or set(value) != {*SIDES, "visible"} or type(value["visible"]) is not bool:
        raise ValidationError("margins have top, right, bottom, left and visible")
    clean = {side: finite(value[side], f"{side} margin", minimum=0) for side in SIDES}
    for start, end, size in ACROSS:
        if clean[start] + clean[end] >= canvas[size]:
            raise ValidationError(f"the {start} and {end} margins leave no room on the slide")
    return {**clean, "visible": value["visible"]}


def fit_margins(value, canvas):
    """After the slide is made smaller, margins that no longer fit shrink in proportion."""
    fitted = dict(value)
    for start, end, size in ACROSS:
        total = fitted[start] + fitted[end]
        if total >= canvas[size]:
            share = canvas[size] * 0.8 / total
            fitted[start] = round(fitted[start] * share, 3)
            fitted[end] = round(fitted[end] * share, 3)
    return fitted


def validate_guides(values, canvas, slide_ids):
    """The scope is either 'deck' or an actual slide ID. Position is absolute, in points."""
    if not isinstance(values, list) or len(values) > 2048:
        raise ValidationError("Expected at most 2,048 guides.")
    seen = set()
    clean = []
    for g in values:
        if not isinstance(g, dict) or set(g) != {
            "id", "axis", "position", "scope", "name", "color", "visible", "locked", "snap"
        }:
            raise ValidationError("Incomplete or unexpected guide fields.")
        key = g["id"]
        if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", key) or key in seen:
            raise ValidationError("Guides need unique identifiers.")
        seen.add(key)
        if g["axis"] not in ("x", "y") or not isinstance(g["scope"], str) or (
                g["scope"] != "deck" and g["scope"] not in slide_ids):
            raise ValidationError("Invalid guide orientation or slide.")
        if not isinstance(g["color"], str) or not re.fullmatch("#[0-9a-fA-F]{6}", g["color"]):
            raise ValidationError("Choose a six-digit guide color.")
        if not isinstance(g["name"], str) or len(g["name"]) > 80 or not g["name"].isprintable():
            raise ValidationError("Use a printable guide name of at most 80 characters.")
        if any(type(g[k]) is not bool for k in ("visible", "locked", "snap")):
            raise ValidationError("Guide switches must be boolean.")
        extent = canvas["width" if g["axis"] == "x" else "height"]
        clean.append({**g, "position": finite(g["position"], "guide coordinate", minimum=0, maximum=extent)})
    return clean


def set_guides(work, values, *, enforce_locks=False):
    ext = work["extensions"]
    guides = validate_guides(values, work["canvas"], set(work["slide_order"]))
    if enforce_locks:
        current = {g["id"]: g for g in guides}
        for old in ext.get("guides", []):
            if old["locked"]:
                next_guide = current.get(old["id"])
                if not next_guide or any(next_guide[k] != old[k] for k in ("position", "axis", "scope")):
                    raise ValidationError("Unlock the guide before moving or deleting it.")
    if guides:
        ext["guides"] = guides
    else:
        ext.pop("guides", None)


def fit_guides(work, guides=None, target=None):
    """Resizing clamps only out-of-range guides. Slide copies get independent IDs."""
    existing = work["extensions"].get("guides", [])
    values = existing if target is None else [
        *existing, *({**g, "id": new_id(), "scope": target} for g in guides)
    ]
    set_guides(work, [{**g, "position": min(g["position"], work["canvas"]["width" if g["axis"] == "x" else "height"])}
                      for g in values])

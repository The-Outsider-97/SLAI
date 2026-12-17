"""Turning objects: where an object really sits once turned, and turning some of them about a point.

An object's frame is placed by `translate(x, y) rotate(angle) skewX skewY scale`, so it turns about its own top-left
corner. People turn things about their middle, so turning here moves the corner to keep the middle where it should be.
"""
from __future__ import annotations

from math import atan, cos, radians, sin

from .spt_groups import is_plain
from .utils.spt_errors import ConflictError, ValidationError
from .utils.spt_helpers import finite


def _corners(item):
    box, t = item["bounds"], item["transform"]
    a, kx, ky = radians(t["rotation"]), radians(t["skew_x"]), radians(t["skew_y"])
    out = []
    for px, py in ((0, 0), (box["width"], 0), (box["width"], box["height"]), (0, box["height"])):
        x, y = px * t["scale_x"], py * t["scale_y"]
        y += _tan(ky) * x
        x += _tan(kx) * y
        out.append((box["x"] + x * cos(a) - y * sin(a), box["y"] + x * sin(a) + y * cos(a)))
    return out


def _tan(angle):
    return sin(angle) / cos(angle) if cos(angle) else 0.0


def extent(item, axis):
    """`(low, high)` along `axis` of the object as it appears on the slide."""
    at = 0 if axis == "x" else 1
    values = [c[at] for c in _corners(item)]
    return min(values), max(values)


def _middle(item):
    box, t = item["bounds"], item["transform"]
    a = radians(t["rotation"])
    half_w, half_h = t["scale_x"] * box["width"] / 2, t["scale_y"] * box["height"] / 2
    return (box["x"] + half_w * cos(a) - half_h * sin(a), box["y"] + half_w * sin(a) + half_h * cos(a)), (half_w, half_h)


def turn(work, slide, ids, delta, pivot=None):
    """Turn the objects by `delta` degrees: each about its own middle, or all about `pivot` (`{x, y}`) as one."""
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or set(ids) - set(slide["object_ids"]):
        raise ValidationError("select objects on this slide")
    delta = finite(delta, "turn", minimum=-36000, maximum=36000)
    if pivot is not None:
        pivot = (finite(pivot["x"], "turn centre x"), finite(pivot["y"], "turn centre y"))
    items = [work["elements"][i] for i in ids]
    for item in items:
        parent = work["elements"].get(item["parent_id"]) if item["parent_id"] else None
        if item["locked"] or item["kind"] == "group" or (parent is not None and not is_plain(parent)):
            raise ConflictError("turning needs unlocked objects that are not inside an imported group")
        if item["transform"]["skew_x"] or item["transform"]["skew_y"]:
            raise ValidationError("a skewed object cannot be turned here")
    c, s = cos(radians(delta)), sin(radians(delta))
    for item in items:
        (mx, my), (half_w, half_h) = _middle(item)
        if pivot is not None:
            mx, my = pivot[0] + (mx - pivot[0]) * c - (my - pivot[1]) * s, pivot[1] + (mx - pivot[0]) * s + (my - pivot[1]) * c
        angle = (item["transform"]["rotation"] + delta) % 360
        a = radians(angle)
        item["transform"]["rotation"] = round(angle, 4)
        item["bounds"]["x"] = round(mx - (half_w * cos(a) - half_h * sin(a)), 4)
        item["bounds"]["y"] = round(my - (half_w * sin(a) + half_h * cos(a)), 4)
    return set(ids)

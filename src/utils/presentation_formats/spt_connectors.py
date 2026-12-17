"""Connectors: lines between objects that stay attached to them.

A connector stores its two ends as stable references (an object's id and a named anchor on it) or as free points. Its route is worked
out each time the slide is drawn from where the objects are *now*, so moving or animating an object carries the connector with it.
"""
from __future__ import annotations

import math

from . import spt_draw as d
from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

ANCHORS = {"top": (.5, 0, 0, -1), "bottom": (.5, 1, 0, 1), "left": (0, .5, -1, 0), "right": (1, .5, 1, 0), "center": (.5, .5, 0, 0),
           "top-left": (0, 0, -1, -1), "top-right": (1, 0, 1, -1), "bottom-left": (0, 1, -1, 1), "bottom-right": (1, 1, 1, 1)}
ROUTES = ("straight", "orthogonal", "curved")
OPTIONS = {"start", "end", "route", "arrow_start", "arrow_end", "label"}
STUB = 18.0


def validate(payload):
    if not isinstance(payload, dict) or set(payload) - OPTIONS or "start" not in payload or "end" not in payload:
        raise ValidationError("A connector has a start and an end, and may have route, arrow_start, arrow_end and label.")
    for key in ("start", "end"):
        end = payload[key]
        if not isinstance(end, dict):
            raise ValidationError(f"The {key} of a connector is an object and anchor or a point.")
        if "element_id" in end:
            if set(end) - {"element_id", "anchor"} or not isinstance(end["element_id"], str) or end.get("anchor", "center") not in ANCHORS:
                raise ValidationError("An attached end is an element_id and an anchor: " + ", ".join(ANCHORS) + ".")
        else:
            if set(end) != {"x", "y"}:
                raise ValidationError("A free end is a point with x and y.")
            finite(end["x"], "connector x", minimum=-1e5, maximum=1e5)
            finite(end["y"], "connector y", minimum=-1e5, maximum=1e5)
    if payload.get("route", "straight") not in ROUTES:
        raise ValidationError("The route is straight, orthogonal or curved.")
    for key in ("arrow_start", "arrow_end"):
        if key in payload and not isinstance(payload[key], bool):
            raise ValidationError(f"{key} is true or false.")
    if "label" in payload and (not isinstance(payload["label"], str) or len(payload["label"]) > 120):
        raise ValidationError("The label is text of at most 120 characters.")


def references(payload):
    return [payload[k]["element_id"] for k in ("start", "end") if "element_id" in payload[k]]


def anchor_point(box, name):
    fx, fy, dx, dy = ANCHORS[name]
    x, y = box["x"] + box["width"] * fx, box["y"] + box["height"] * fy
    angle = math.radians(box.get("rotation", 0))
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    if angle:
        x, y = cx + (x - cx) * math.cos(angle) - (y - cy) * math.sin(angle), cy + (x - cx) * math.sin(angle) + (y - cy) * math.cos(angle)
        dx, dy = dx * math.cos(angle) - dy * math.sin(angle), dx * math.sin(angle) + dy * math.cos(angle)
    return (x, y), (dx, dy)


def resolve(end, boxes):
    """A point and the direction the line leaves in, for an attached or a free end. An end whose object is gone is left where it was."""
    if "element_id" in end and end["element_id"] in boxes:
        return anchor_point(boxes[end["element_id"]], end.get("anchor", "center"))
    if "element_id" in end:
        return (end.get("x", 0.0), end.get("y", 0.0)), (0, 0)
    return (end["x"], end["y"]), (0, 0)


def _facing(direction, here, there):
    """The axis a line leaves along: the anchor's own side (snapped to the nearest axis after any rotation), or toward the other end."""
    dx, dy = direction
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        dx, dy = there[0] - here[0], there[1] - here[1]
    elif abs(dx) > 1e-9 and abs(dy) > 1e-9 and abs(abs(dx) - abs(dy)) < 1e-6:     # a corner anchor: go the longer way to the other end
        if abs(there[0] - here[0]) >= abs(there[1] - here[1]):
            dy = 0
        else:
            dx = 0
    return (1 if dx >= 0 else -1, 0) if abs(dx) >= abs(dy) else (0, 1 if dy >= 0 else -1)


def route_points(p, dp, q, dq, kind):
    """The corners (or, for a curve, the control points) of a route from p to q."""
    dp, dq = _facing(dp, p, q), _facing(dq, q, p)
    if kind == "straight":
        return [p, q], None
    if kind == "curved":
        k = max(30.0, math.hypot(q[0] - p[0], q[1] - p[1]) / 2)
        return [p, q], ((p[0] + dp[0] * k, p[1] + dp[1] * k), (q[0] + dq[0] * k, q[1] + dq[1] * k))
    a = (p[0] + dp[0] * STUB, p[1] + dp[1] * STUB)
    b = (q[0] + dq[0] * STUB, q[1] + dq[1] * STUB)
    pts = [p, a]
    if dp[0] and dq[0]:                                   # both leave sideways: meet halfway across
        mid = (a[0] + b[0]) / 2
        pts += [(mid, a[1]), (mid, b[1])]
    elif dp[1] and dq[1]:                                 # both leave up or down
        mid = (a[1] + b[1]) / 2
        pts += [(a[0], mid), (b[0], mid)]
    elif dp[0]:
        pts += [(b[0], a[1])]
    else:
        pts += [(a[0], b[1])]
    pts += [b, q]
    clean = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - clean[-1][0], pt[1] - clean[-1][1]) > 1e-6:
            clean.append(pt)
    return clean, None


def drawing(payload, boxes, style):
    """(bounds on the slide, items in the bounds' own coordinates) for a connector, from where its objects are now."""
    p, dp = resolve(payload["start"], boxes)
    q, dq = resolve(payload["end"], boxes)
    points, controls = route_points(p, dp, q, dq, payload.get("route", "straight"))
    stroke = style.get("stroke") if isinstance(style.get("stroke"), str) and style.get("stroke", "").startswith("#") else d.INK
    width = style.get("stroke_width", 2) if isinstance(style.get("stroke_width"), (int, float)) and style.get("stroke_width") else 2
    pad = 12.0
    sample = list(points)
    if controls:
        for k in range(1, 12):
            t = k / 12
            c = [p, controls[0], controls[1], q]
            sample.append(tuple((1 - t) ** 3 * c[0][i] + 3 * (1 - t) ** 2 * t * c[1][i] + 3 * (1 - t) * t * t * c[2][i] + t ** 3 * c[3][i] for i in (0, 1)))
    xs, ys = [s[0] for s in sample], [s[1] for s in sample]
    x0, y0 = min(xs) - pad, min(ys) - pad
    box = {"x": x0, "y": y0, "width": max(xs) - min(xs) + 2 * pad, "height": max(ys) - min(ys) + 2 * pad}
    loc = lambda pt: (pt[0] - x0, pt[1] - y0)
    pts = [loc(x) for x in points]
    if controls:
        c1, c2 = loc(controls[0]), loc(controls[1])
        dpath = f"M{pts[0][0]:.2f} {pts[0][1]:.2f} C{c1[0]:.2f} {c1[1]:.2f} {c2[0]:.2f} {c2[1]:.2f} {pts[1][0]:.2f} {pts[1][1]:.2f}"
        tail_from, head_from = c1, c2
    else:
        dpath = "M" + " L".join(f"{x:.2f} {y:.2f}" for x, y in pts)
        tail_from, head_from = pts[1], pts[-2]
    items = [d.path(dpath, stroke=stroke, sw=width)]
    size = 6 + width * 1.5
    if payload.get("arrow_end", True):
        items.append(d.arrow_head(pts[-1][0], pts[-1][1], math.atan2(pts[-1][1] - head_from[1], pts[-1][0] - head_from[0]), size, stroke))
    if payload.get("arrow_start", False):
        items.append(d.arrow_head(pts[0][0], pts[0][1], math.atan2(pts[0][1] - tail_from[1], pts[0][0] - tail_from[0]), size, stroke))
    if payload.get("label"):
        mid = pts[len(pts) // 2] if len(pts) > 2 and not controls else ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2)
        if len(pts) > 2 and not controls and len(pts) % 2 == 0:
            a, b = pts[len(pts) // 2 - 1], pts[len(pts) // 2]
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        items.append(d.rect(mid[0] - d.width_of(payload["label"], 11) / 2 - 3, mid[1] - 9, d.width_of(payload["label"], 11) + 6, 15, "#ffffff", r=3))
        items.append(d.text(mid[0], mid[1] + 3, payload["label"], 11, "middle", d.INK))
    return box, items


# ------------------------------------------------------------------ keeping the stored document in step
def static_box(elements, eid):
    """Where an element sits on its slide when nothing is moving (parents' position, scale and rotation applied)."""
    item = elements[eid]
    b, t = dict(item["bounds"]), dict(item["transform"])
    parent = item.get("parent_id")
    seen = {eid}
    while parent is not None and parent in elements and parent not in seen:
        seen.add(parent)
        q = elements[parent]
        angle = math.radians(q["transform"]["rotation"])
        x, y = b["x"] * q["transform"]["scale_x"], b["y"] * q["transform"]["scale_y"]
        b["x"] = q["bounds"]["x"] + x * math.cos(angle) - y * math.sin(angle)
        b["y"] = q["bounds"]["y"] + x * math.sin(angle) + y * math.cos(angle)
        t["rotation"] += q["transform"]["rotation"]
        t["scale_x"] *= q["transform"]["scale_x"]
        t["scale_y"] *= q["transform"]["scale_y"]
        parent = q.get("parent_id")
    return {"x": b["x"], "y": b["y"], "width": b["width"] * t["scale_x"], "height": b["height"] * t["scale_y"], "rotation": t["rotation"]}


def refresh(document):
    """Give every connector the stored bounds of the line as it now runs, so tools that read bounds (selection, export) see it."""
    elements = document["elements"]
    for item in elements.values():
        if item["kind"] != "connector":
            continue
        boxes = {t: static_box(elements, t) for t in references(item["payload"]) if t in elements}
        box, _ = drawing(item["payload"], boxes, {})
        item["bounds"] = {**item["bounds"], **{k: round(v, 3) for k, v in box.items()}}
        item["transform"] = {**item["transform"], "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0}


def detach(document, removing):
    """Objects are leaving: connectors that joined them keep their line, now ending at the free point where it met the object."""
    elements = document["elements"]
    for item in elements.values():
        if item["kind"] != "connector" or item["id"] in removing:
            continue
        for key in ("start", "end"):
            end = item["payload"][key]
            if end.get("element_id") in removing:
                point, _ = anchor_point(static_box(elements, end["element_id"]), end.get("anchor", "center"))
                item["payload"][key] = {"x": round(point[0], 3), "y": round(point[1], 3)}


def rebind(payload, mapping, fallback_box):
    """A copy of a connector: ends on copied objects follow the copies; ends on objects that were not copied stay where they were drawn."""
    payload = {**payload}
    for key, corner in (("start", (0, 0)), ("end", (1, 1))):
        end = payload[key]
        if "element_id" in end:
            if end["element_id"] in mapping:
                payload[key] = {**end, "element_id": mapping[end["element_id"]]}
            else:
                payload[key] = {"x": round(fallback_box["x"] + fallback_box["width"] * corner[0], 3), "y": round(fallback_box["y"] + fallback_box["height"] * corner[1], 3)}
    return payload

"""Diagrams from meaning: nodes and links, laid out by a chosen arrangement.

A diagram stores what it *says*: nodes (with stable ids and text, and a parent for a hierarchy) and links between them. The drawing is
worked out from that and the frame, so changing the arrangement, adding a node or resizing the object never loses the content. Seven
arrangements: hierarchy, process, timeline, cycle, pyramid, matrix and relationship. The text a person edits is an indented outline
(one node per line, deeper lines belong to the line above) with optional link lines `A -> B : label`.
"""
from __future__ import annotations

import math
import re

from . import spt_draw as d
from .utils.spt_errors import ValidationError
from .utils.spt_helpers import new_id

LAYOUTS = ("hierarchy", "process", "timeline", "cycle", "pyramid", "matrix", "relationship")
OPTIONS = {"layout", "nodes", "edges", "title"}
MAX_NODES, MAX_EDGES = 60, 120


def validate(payload):
    if not isinstance(payload, dict) or set(payload) - OPTIONS:
        raise ValidationError("A diagram has a layout, nodes and edges.")
    if payload.get("layout", "hierarchy") not in LAYOUTS:
        raise ValidationError("Choose an arrangement: " + ", ".join(LAYOUTS) + ".")
    nodes, edges = payload.get("nodes"), payload.get("edges", [])
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= MAX_NODES:
        raise ValidationError(f"A diagram takes 1 to {MAX_NODES} nodes.")
    ids = set()
    for n in nodes:
        if not isinstance(n, dict) or set(n) - {"id", "text", "parent", "color"} or not isinstance(n.get("id"), str) or not 1 <= len(n["id"]) <= 64:
            raise ValidationError("A node has an id and text (and a parent in a hierarchy).")
        if n["id"] in ids:
            raise ValidationError("Node ids must be unique.")
        ids.add(n["id"])
        if not isinstance(n.get("text", ""), str) or len(n.get("text", "")) > 200:
            raise ValidationError("Node text is up to 200 characters.")
        if "color" in n and (not isinstance(n["color"], str) or len(n["color"]) != 7 or not n["color"].startswith("#")):
            raise ValidationError("A node colour is #RRGGBB.")
    for n in nodes:
        if n.get("parent") is not None and n["parent"] not in ids:
            raise ValidationError("A node's parent must be another node in the diagram.")
    for n in nodes:                                                   # no parent loops
        seen, cur = set(), n
        while cur.get("parent") is not None:
            if cur["id"] in seen:
                raise ValidationError("Nodes cannot be their own ancestors.")
            seen.add(cur["id"])
            cur = next(x for x in nodes if x["id"] == cur["parent"])
    if not isinstance(edges, list) or len(edges) > MAX_EDGES:
        raise ValidationError(f"A diagram takes up to {MAX_EDGES} links.")
    edge_ids = set()
    for e in edges:
        if (not isinstance(e, dict) or set(e) - {"id", "from", "to", "label"} or e.get("from") not in ids or e.get("to") not in ids
                or not isinstance(e.get("id"), str) or e["id"] in edge_ids or len(e.get("label", "")) > 120):
            raise ValidationError("A link joins two nodes of the diagram by id.")
        edge_ids.add(e["id"])


def summary(payload):
    nodes, layout = payload["nodes"], payload.get("layout", "hierarchy")
    names = [n.get("text", "") for n in nodes]
    return f"{layout.capitalize()} diagram with {len(nodes)} nodes: " + "; ".join(n for n in names[:8] if n) + ("…" if len(names) > 8 else "") + "."


# ------------------------------------------------------------------ outline text <-> nodes
def to_outline(payload):
    """The nodes as an indented outline, and the links as lines `A -> B : label`."""
    nodes = payload["nodes"]
    children = {}
    for n in nodes:
        children.setdefault(n.get("parent"), []).append(n)
    lines = []

    def walk(parent, depth):
        for n in children.get(parent, []):
            lines.append("  " * depth + n.get("text", ""))
            walk(n["id"], depth + 1)
    if payload.get("layout", "hierarchy") == "hierarchy":
        walk(None, 0)
    else:
        lines = [n.get("text", "") for n in nodes]
    by = {n["id"]: n.get("text", "") for n in nodes}
    links = [f"{by[e['from']]} -> {by[e['to']]}" + (f" : {e['label']}" if e.get("label") else "") for e in payload.get("edges", [])]
    return "\n".join(lines), "\n".join(links)


def from_outline(outline, links="", layout="hierarchy", previous=None):
    """Nodes and links from the text. Lines that match a node already in the diagram (same text under the same parent text) keep its id."""
    prev_nodes = (previous or {}).get("nodes", [])
    text_of = {n["id"]: n.get("text", "") for n in prev_nodes}
    pool = {}
    for n in prev_nodes:
        pool.setdefault((text_of.get(n.get("parent"), ""), n.get("text", "")), []).append(n)
    nodes, stack = [], []
    for raw in str(outline).replace("\r\n", "\n").replace("\t", "  ").split("\n"):
        if not raw.strip():
            continue
        indent = (len(raw) - len(raw.lstrip(" "))) // 2
        label = raw.strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1] if stack and layout == "hierarchy" else None
        key = ((next((x["text"] for x in nodes if x["id"] == parent), "") if parent else ""), label)
        old = None
        for candidate in (key, *[k for k in pool if k[1] == label]):          # the same text under the same parent, else the same text anywhere
            if pool.get(candidate):
                old = pool[candidate].pop(0)
                break
        node = {**({"color": old["color"]} if old and "color" in old else {}), "id": old["id"] if old else new_id(), "text": label[:200]}
        if parent:
            node["parent"] = parent
        nodes.append(node)
        stack.append((indent, node["id"]))
    if not nodes:
        raise ValidationError("Write at least one line of text for the diagram.")
    if len(nodes) > MAX_NODES:
        raise ValidationError(f"A diagram takes up to {MAX_NODES} nodes.")
    by_text = {}
    for n in nodes:
        by_text.setdefault(n["text"], n["id"])
    old_edges = {(text_of.get(e["from"]), text_of.get(e["to"])): e["id"] for e in (previous or {}).get("edges", [])}
    edges = []
    for raw in str(links).replace("\r\n", "\n").split("\n"):
        if not raw.strip():
            continue
        m = re.fullmatch(r"\s*(.+?)\s*->\s*(.+?)\s*(?::\s*(.*?))?\s*", raw)
        if not m:
            raise ValidationError(f"“{raw.strip()[:40]}” is not a link. Write it as: First -> Second : label")
        a, b, label = m.group(1), m.group(2), m.group(3) or ""
        for name in (a, b):
            if name not in by_text:
                raise ValidationError(f"“{name[:40]}” in a link is not one of the lines of the outline.")
        edges.append({"id": old_edges.get((a, b)) or new_id(), "from": by_text[a], "to": by_text[b], **({"label": label[:120]} if label else {})})
    return nodes, edges


# ------------------------------------------------------------------ layout
def layout(payload, width, height):
    validate(payload)
    w, h = max(60.0, float(width)), max(40.0, float(height))
    painter = {"hierarchy": _hierarchy, "process": _process, "timeline": _timeline, "cycle": _cycle, "pyramid": _pyramid,
               "matrix": _matrix, "relationship": _relationship}[payload.get("layout", "hierarchy")]
    items = painter(payload, w, h)
    return {"items": items, "summary": summary(payload), "rows": [[n.get("text", "")] for n in payload["nodes"]]}


def _fill(node, index):
    return node.get("color") or d.colour(index)


def _box(node, index, x, y, bw, bh, items, round_=8):
    fill = _fill(node, index)
    items.append(d.rect(x, y, bw, bh, fill, "#ffffff", 1.5, round_, ident=node["id"]))
    _label(node.get("text", ""), x, y, bw, bh, d.on(fill), items)


def _label(s, x, y, bw, bh, color, items, size=None):
    size = size or max(9.0, min(22.0, bh * .34))
    words = str(s).split() or [""]
    while max(d.width_of(word, size) for word in words) > bw - 12 and size > 8:     # a long word shrinks the type rather than being cut
        size -= .5
    lines = d.wrap(s, size, bw - 12, 4)
    # smaller type before a word is cut: a label that has to be shortened is the last resort
    while len(lines) * size * 1.2 > bh - 4 and size > 8:
        size -= .5
        lines = d.wrap(s, size, bw - 12, 4)
    top = y + (bh - len(lines) * size * 1.2) / 2 + size * .95
    for i, line in enumerate(lines):
        items.append(d.text(x + bw / 2, top + i * size * 1.2, line, size, "middle", color, 600))


def _link(items, a, b, label=None, curve=False, color=d.MUTED):
    """An arrow between two points, stopping short of both."""
    (x1, y1), (x2, y2) = a, b
    angle = math.atan2(y2 - y1, x2 - x1)
    items.append(d.line(x1, y1, x2 - 8 * math.cos(angle), y2 - 8 * math.sin(angle), color, 2))
    items.append(d.arrow_head(x2, y2, angle, 9, color))
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        items.append(d.rect(mx - d.width_of(label, 11) / 2 - 3, my - 9, d.width_of(label, 11) + 6, 15, "#ffffff", r=3))
        items.append(d.text(mx, my + 3, label, 11, "middle", d.INK))


def _edge_point(centre, bw, bh, toward):
    """Where the line from a box's centre toward another point leaves the box."""
    dx, dy = toward[0] - centre[0], toward[1] - centre[1]
    if not dx and not dy:
        return centre
    t = min((bw / 2) / abs(dx) if dx else 1e9, (bh / 2) / abs(dy) if dy else 1e9)
    return (centre[0] + dx * t, centre[1] + dy * t)


def _edge_label(payload, a, b):
    return next((e.get("label") for e in payload.get("edges", []) if {e["from"], e["to"]} == {a, b}), None)


def _hierarchy(payload, w, h):
    nodes = payload["nodes"]
    kids = {}
    for n in nodes:
        kids.setdefault(n.get("parent"), []).append(n)
    place, order = {}, [0]

    def depth_of(n):
        return 1 + max([depth_of(k) for k in kids.get(n["id"], [])] or [0])

    def put(n, level):
        children = kids.get(n["id"], [])
        if not children:
            x = order[0]
            order[0] += 1
        else:
            xs = [put(k, level + 1) for k in children]
            x = (xs[0] + xs[-1]) / 2
        place[n["id"]] = (x, level)
        return x
    roots = kids.get(None, [])
    for r in roots:
        put(r, 0)
    levels = max(depth_of(r) for r in roots)
    slots = max(order[0], 1)
    slot_w, slot_h = (w - 12) / slots, (h - 12) / levels
    bw, bh = min(slot_w - 8, 160.0), min(slot_h * .6, 56.0)
    items = []
    pos = {i: (6 + slot_w * (x + .5), 6 + slot_h * (lv + .5)) for i, (x, lv) in place.items()}
    for n in nodes:
        if n.get("parent") in pos:
            (px, py), (cx, cy) = pos[n["parent"]], pos[n["id"]]
            my = (py + bh / 2 + cy - bh / 2) / 2
            items.append(d.polyline([(px, py + bh / 2), (px, my), (cx, my), (cx, cy - bh / 2)], stroke=d.MUTED, sw=1.8))
    for i, n in enumerate(nodes):
        x, y = pos[n["id"]]
        _box(n, place[n["id"]][1] if not n.get("color") else i, x - bw / 2, y - bh / 2, bw, bh, items)
    return items


def _grid_slots(n, w, h, per_row):
    rows = math.ceil(n / per_row)
    return rows, (w - 12) / min(per_row, n), (h - 12) / rows


def _process(payload, w, h):
    nodes = payload["nodes"]
    n = len(nodes)
    per = n if n <= 5 else math.ceil(n / 2)
    rows, cw, ch = _grid_slots(n, w, h, per)
    bw, bh = min(cw * .72, 220.0), min(ch * .62, 120.0)
    items, centres = [], []
    for i, node in enumerate(nodes):
        r, c = divmod(i, per)
        if r % 2:
            c = per - 1 - c
        cx, cy = 6 + cw * (c + .5), 6 + ch * (r + .5)
        centres.append((cx, cy))
    for i in range(n - 1):
        (x1, y1), (x2, y2) = centres[i], centres[i + 1]
        horizontal = abs(y1 - y2) < 1
        a = (x1 + (bw / 2 if x2 > x1 else -bw / 2), y1) if horizontal else (x1, y1 + bh / 2)
        b = (x2 - (bw / 2 if x2 > x1 else -bw / 2), y2) if horizontal else (x2, y2 - bh / 2)
        _link(items, a, b, _edge_label(payload, node_id(nodes, i), node_id(nodes, i + 1)))
    for i, node in enumerate(nodes):
        _box(node, i, centres[i][0] - bw / 2, centres[i][1] - bh / 2, bw, bh, items)
    return items


def node_id(nodes, i):
    return nodes[i]["id"]


def _timeline(payload, w, h):
    nodes = payload["nodes"]
    n = len(nodes)
    y = h / 2
    items = [d.line(14, y, w - 14, y, "#8a949c", 3)]
    step = (w - 28) / n
    size = max(12.0, min(20.0, w / 48))                      # roomy timelines get roomier type
    for i, node in enumerate(nodes):
        x = 14 + step * (i + .5)
        room = max(30.0, min(step * 1.7, 2 * (x - 4), 2 * (w - x - 4)))     # a label stays inside the drawing, also at its two ends
        color = _fill(node, i)
        above = i % 2 == 0
        items.append(d.line(x, y, x, y + (-26 if above else 26), color, 2))
        items.append(d.circle(x, y, 8, color, "#ffffff", 2.5))
        lines = d.wrap(node.get("text", ""), size, room, 4)
        for k, line in enumerate(lines):
            ty = (y - 32 - (len(lines) - 1 - k) * size * 1.25) if above else (y + 32 + size + k * size * 1.25)
            items.append(d.text(x, ty, line, size, "middle", d.INK, 600))
        items.append(d.text(x, y + 4, str(i + 1), 10, "middle", d.on(color), 700))
    return items


def _cycle(payload, w, h):
    nodes = payload["nodes"]
    n = len(nodes)
    cx, cy = w / 2, h / 2
    bw, bh = min(w * .3, 150.0), min(h * .2, 54.0)
    rx, ry = max(10.0, w / 2 - bw / 2 - 10), max(10.0, h / 2 - bh / 2 - 10)
    pts = [(cx + rx * math.sin(2 * math.pi * i / n), cy - ry * math.cos(2 * math.pi * i / n)) for i in range(n)]
    items = []
    if n > 1:
        for i in range(n):
            if n == 2 and i == 1:
                continue
            a, b = pts[i], pts[(i + 1) % n]
            _link(items, _edge_point(a, bw + 8, bh + 8, b), _edge_point(b, bw + 8, bh + 8, a), _edge_label(payload, nodes[i]["id"], nodes[(i + 1) % n]["id"]))
    for i, node in enumerate(nodes):
        _box(node, i, pts[i][0] - bw / 2, pts[i][1] - bh / 2, bw, bh, items, 10)
    return items


def _pyramid(payload, w, h):
    nodes = payload["nodes"]
    n = len(nodes)
    rowh = (h - 8) / n
    items = []
    for i, node in enumerate(nodes):
        top, bottom = 4 + rowh * i, 4 + rowh * (i + 1)
        half_t, half_b = (w / 2 - 4) * i / n, (w / 2 - 4) * (i + 1) / n
        cx = w / 2
        if i == 0:
            pts = [(cx, top), (cx + half_b, bottom - 2), (cx - half_b, bottom - 2)]
        else:
            pts = [(cx - half_t, top + 2), (cx + half_t, top + 2), (cx + half_b, bottom - 2), (cx - half_b, bottom - 2)]
        fill = _fill(node, i)
        items.append(d.polyline(pts, close=True, fill=fill, stroke="#ffffff", sw=1.5, ident=node["id"]))
        inner = (half_t + half_b) - 20 if i else half_b
        _label(node.get("text", ""), cx - inner / 2, top + (rowh * .3 if i == 0 else 0), inner, rowh * (.7 if i == 0 else 1), d.on(fill), items)
    return items


def _matrix(payload, w, h):
    nodes = payload["nodes"]
    n = len(nodes)
    cols = 2 if n <= 4 else math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    cw, ch = (w - 12 - (cols - 1) * 8) / cols, (h - 12 - (rows - 1) * 8) / rows
    items = []
    for i, node in enumerate(nodes):
        r, c = divmod(i, cols)
        _box(node, i, 6 + c * (cw + 8), 6 + r * (ch + 8), cw, ch, items, 10)
    return items


def _relationship(payload, w, h):
    nodes = payload["nodes"]
    n = len(nodes)
    cx, cy = w / 2, h / 2
    bw, bh = min(w * .28, 150.0), min(h * .18, 50.0)
    hub = n > 2
    rx, ry = w / 2 - bw / 2 - 8, h / 2 - bh / 2 - 8
    pts = {}
    ring = nodes[1:] if hub else nodes
    if hub:
        pts[nodes[0]["id"]] = (cx, cy)
    for i, node in enumerate(ring):
        a = 2 * math.pi * i / len(ring) - math.pi / 2
        pts[node["id"]] = (cx + rx * math.cos(a), cy + ry * math.sin(a))
    edges = payload.get("edges") or ([{"from": nodes[0]["id"], "to": x["id"]} for x in nodes[1:]] if hub else
                                     ([{"from": nodes[0]["id"], "to": nodes[1]["id"]}] if n == 2 else []))
    items, labels = [], []
    for e in edges:
        a, b = pts[e["from"]], pts[e["to"]]
        _link(items, _edge_point(a, bw + 4, bh + 4, b), _edge_point(b, bw + 10, bh + 10, a), None)
        if e.get("label"):
            labels.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, e["label"]))
    for i, node in enumerate(nodes):
        x, y = pts[node["id"]]
        _box(node, i, x - bw / 2, y - bh / 2, bw, bh, items, 10)
    for mx, my, label in labels:                    # link labels sit above the boxes so a short link still reads
        items.append(d.rect(mx - d.width_of(label, 11) / 2 - 3, my - 9, d.width_of(label, 11) + 6, 15, "#ffffff", r=3))
        items.append(d.text(mx, my + 3, label, 11, "middle", d.INK))
    return items

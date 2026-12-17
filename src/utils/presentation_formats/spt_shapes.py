"""Parametric shapes: a catalog of presets whose outlines are native, editable geometry.

A preset shape stores its name (`payload.shape`), its parameters (`payload.params`) and the outline those parameters produce
(`payload.geometry`, plus `payload.contours` for holes and separate strokes). Every renderer already draws geometry, so the
editor, the show, the offline copy, the SVG and PowerPoint exports and morphing take the outline from one place. Changing a
parameter, or resizing the frame, regenerates the outline here. Editing a vertex or choosing *Convert to editable outline*
drops the parameters, because the outline is then the person's own.

Outlines are written in fractions of the frame. Where a parameter is a round-off or a thickness it is a fraction of the shorter
side, so a rounded corner stays round on a wide frame. Curves use the existing quadratic and cubic vertices. A closed outline
ends a hair short of where it began (about a thousandth of the frame) because a closing segment is always straight.
"""
from __future__ import annotations

import math
from copy import deepcopy

from .spt_interpolation import checked_geometry
from .utils.spt_errors import ValidationError

SEAM = 0.0005
NATIVE = ("rectangle", "ellipse", "triangle")        # drawn without stored geometry, as before


def _r(v):
    return round(float(v), 6)


class Path:
    """Segments in fractions of the frame, turned into the vertex format the document stores."""

    def __init__(self, closed=True):
        self.closed, self.segs = closed, []

    def move(self, x, y): self.segs.append(("M", x, y)); return self
    def line(self, x, y): self.segs.append(("L", x, y)); return self
    def quad(self, cx, cy, x, y): self.segs.append(("Q", cx, cy, x, y)); return self
    def cubic(self, c1x, c1y, c2x, c2y, x, y): self.segs.append(("C", c1x, c1y, c2x, c2y, x, y)); return self

    def points(self):
        out = []
        for seg in self.segs:
            out.extend((seg[i], seg[i + 1]) for i in range(1, len(seg), 2))
        return out

    def samples(self):
        """Points along the outline, with the curves sampled, for measuring and for normalising."""
        out, last = [], None
        for seg in self.segs:
            kind, rest = seg[0], list(seg[1:])
            ctrl = [(rest[i], rest[i + 1]) for i in range(0, len(rest), 2)]
            if kind in "QC" and last is not None:
                chain = [last, *ctrl]
                for k in range(1, 13):
                    t, row = k / 12, chain
                    while len(row) > 1:
                        row = [(x + (u - x) * t, y + (v - y) * t) for (x, y), (u, v) in zip(row, row[1:])]
                    out.append(row[0])
            else:
                out.append(ctrl[-1])
            last = ctrl[-1]
        return out

    def mapped(self, fx, fy):
        path = Path(self.closed)
        for seg in self.segs:
            path.segs.append((seg[0], *[(fx(seg[i]) if i % 2 else fy(seg[i])) for i in range(1, len(seg))]))
        return path

    def geometry(self, ident="v"):
        vertices = []
        for n, seg in enumerate(self.segs):
            vertex = {"id": f"{ident}{n}"}
            kind, rest = seg[0], seg[1:]
            vertex["x"], vertex["y"] = _r(rest[-2]), _r(rest[-1])
            if kind == "Q": vertex["cx"], vertex["cy"] = _r(rest[0]), _r(rest[1])
            if kind == "C":
                vertex["cx"], vertex["cy"], vertex["dx"], vertex["dy"] = (_r(v) for v in rest[:4])
            vertices.append(vertex)
        return {"closed": self.closed, "vertices": vertices}


def fit(paths, margin=0.0):
    """Stretch the outlines together so the whole drawing fills the frame."""
    xs, ys = zip(*[p for path in paths for p in path.samples()])
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    sx, sy = (x1 - x0) or 1, (y1 - y0) or 1
    return [path.mapped(lambda v: margin + (v - x0) / sx * (1 - 2 * margin), lambda v: margin + (v - y0) / sy * (1 - 2 * margin))
            for path in paths]


def polygon(points):
    path = Path()
    for n, (x, y) in enumerate(points):
        path.move(x, y) if not n else path.line(x, y)
    return path


def open_line(points):
    path = polygon(points)
    path.closed = False
    return path


def round_loop(cx, cy, rx, ry, start=-math.pi / 2, parts=8):
    """An ellipse out of cubic arcs, ending just short of its start."""
    sweep = 2 * math.pi - 0.002
    path = Path().move(cx + rx * math.cos(start), cy + ry * math.sin(start))
    for k in range(parts):
        a, b = start + sweep * k / parts, start + sweep * (k + 1) / parts
        h = 4 / 3 * math.tan((b - a) / 4)
        path.cubic(cx + rx * (math.cos(a) - h * math.sin(a)), cy + ry * (math.sin(a) + h * math.cos(a)),
                   cx + rx * (math.cos(b) + h * math.sin(b)), cy + ry * (math.sin(b) - h * math.cos(b)),
                   cx + rx * math.cos(b), cy + ry * math.sin(b))
    return path


def arc_path(cx, cy, rx, ry, start, sweep):
    """An open arc: angles in degrees clockwise from three o'clock, in pieces of at most a quarter turn."""
    parts = max(1, math.ceil(abs(sweep) / 90))
    path = Path(False).move(cx + rx * math.cos(math.radians(start)), cy + ry * math.sin(math.radians(start)))
    for k in range(parts):
        a, b = math.radians(start + sweep * k / parts), math.radians(start + sweep * (k + 1) / parts)
        h = 4 / 3 * math.tan((b - a) / 4)
        path.cubic(cx + rx * (math.cos(a) - h * math.sin(a)), cy + ry * (math.sin(a) + h * math.cos(a)),
                   cx + rx * (math.cos(b) + h * math.sin(b)), cy + ry * (math.sin(b) - h * math.cos(b)),
                   cx + rx * math.cos(b), cy + ry * math.sin(b))
    return path


def rounded(x0, y0, x1, y1, rx, ry, tail=None):
    """A rectangle with round corners, optionally with a tail on the bottom edge: (tip x, base half width, tail depth)."""
    path = Path().move(x0 + rx + SEAM, y0).line(x1 - rx, y0).quad(x1, y0, x1, y0 + ry).line(x1, y1 - ry).quad(x1, y1, x1 - rx, y1)
    if tail:
        tip, half, depth = tail
        path.line(tip + half, y1).line(tip, y1 + depth).line(tip - half, y1)
    return path.line(x0 + rx, y1).quad(x0, y1, x0, y1 - ry).line(x0, y0 + ry).quad(x0, y0, x0 + rx, y0)


def regular(sides, rotation=-90.0):
    return [(math.cos(math.radians(rotation + 360 * k / sides)), math.sin(math.radians(rotation + 360 * k / sides))) for k in range(sides)]


# ------------------------------------------------------------------ the catalog
def number(label, default, low, high, step=0.01, integer=False):
    return {"label": label, "default": default, "min": low, "max": high, "step": 1 if integer else step, "integer": integer}


def _corner(p, w, h):
    return p["radius"] * min(w, h)


def _rounded(p, w, h):
    r = _corner(p, w, h)
    return [rounded(0, 0, 1, 1, r / w, r / h)]


def _stadium(p, w, h):
    return _rounded({"radius": 0.49}, w, h)


def _diamond(p, w, h): return [polygon([(.5, 0), (1, .5), (.5, 1), (0, .5)])]
def _right_triangle(p, w, h): return [polygon([(0, 0), (0, 1), (1, 1)])]
def _isosceles(p, w, h): return [polygon([(p["apex"], 0), (1, 1), (0, 1)])]
def _ngon(n):
    return lambda p, w, h: fit([polygon(regular(n))])
def _regular(p, w, h): return fit([polygon(regular(int(p["sides"])))])
def _parallelogram(p, w, h): return [polygon([(p["skew"], 0), (1, 0), (1 - p["skew"], 1), (0, 1)])]
def _trapezoid(p, w, h): return [polygon([(p["inset"], 0), (1 - p["inset"], 0), (1, 1), (0, 1)])]


def _star(p, w, h):
    n, inner = int(p["points"]), p["inner"]
    pts = [((1 if k % 2 == 0 else inner) * math.cos(math.radians(-90 + 180 * k / n)),
            (1 if k % 2 == 0 else inner) * math.sin(math.radians(-90 + 180 * k / n))) for k in range(2 * n)]
    return [polygon([(.5 + .5 * x, .5 + .5 * y) for x, y in pts])]      # the outer points sit on a circle in the frame, so the handle's map is exact


def _cross(p, w, h):
    a, b = (1 - p["arm"]) / 2, (1 + p["arm"]) / 2
    return [polygon([(a, 0), (b, 0), (b, a), (1, a), (1, b), (b, b), (b, 1), (a, 1), (a, b), (0, b), (0, a), (a, a)])]


def _multiply(p, w, h):
    a, b = (1 - p["arm"]) / 2, (1 + p["arm"]) / 2
    pts = [(a, 0), (b, 0), (b, a), (1, a), (1, b), (b, b), (b, 1), (a, 1), (a, b), (0, b), (0, a), (a, a)]
    turned = [((x - .5) * math.cos(math.pi / 4) - (y - .5) * math.sin(math.pi / 4), (x - .5) * math.sin(math.pi / 4) + (y - .5) * math.cos(math.pi / 4)) for x, y in pts]
    return fit([polygon(turned)])


def _minus(p, w, h): return [polygon([(0, .5 - p["thickness"] / 2), (1, .5 - p["thickness"] / 2), (1, .5 + p["thickness"] / 2), (0, .5 + p["thickness"] / 2)])]
def _chevron(p, w, h): d = p["depth"]; return [polygon([(0, 0), (1 - d, 0), (1, .5), (1 - d, 1), (0, 1), (d, .5)])]


def _arrow(direction):
    def build(p, w, h):
        s, hl = p["shaft"], p["head"]
        a, b = (1 - s) / 2, (1 + s) / 2
        right = [(0, a), (1 - hl, a), (1 - hl, 0), (1, .5), (1 - hl, 1), (1 - hl, b), (0, b)]
        pts = {"right": right, "left": [(1 - x, y) for x, y in right], "down": [(y, x) for x, y in right],
               "up": [(y, 1 - x) for x, y in right]}[direction]
        return [polygon(pts)]
    return build


def _double_arrow(p, w, h):
    s, hl = p["shaft"], p["head"]
    a, b = (1 - s) / 2, (1 + s) / 2
    return [polygon([(0, .5), (hl, 0), (hl, a), (1 - hl, a), (1 - hl, 0), (1, .5), (1 - hl, 1), (1 - hl, b), (hl, b), (hl, 1)])]


def _ring(p, w, h):
    t = p["thickness"] * min(w, h)
    return [round_loop(.5, .5, .5, .5, parts=8), round_loop(.5, .5, .5 - t / w, .5 - t / h, parts=8)]


def _arc(p, w, h):
    return fit([arc_path(.5, .5, .5, .5, p["start"], p["sweep"])])


def _line(p, w, h): return [open_line([(0, 0), (1, 1)])]


def _bubble(p, w, h):
    depth, half = p["tail"], .08
    r = min(p["radius"] * min(w, h), .49 * h * (1 - depth), .39 * w)       # leaves room for the tail and for both corners
    tip = p["tail_x"]
    base = min(max(tip, r / w + half + .02), 1 - r / w - half - .02)
    return [_bubble_body(w, h, r, depth, base, half, tip)]


def _bubble_body(w, h, r, depth, base, half, tip):
    y1 = 1 - depth
    rx, ry = r / w, r / h
    path = Path().move(rx + SEAM, 0).line(1 - rx, 0).quad(1, 0, 1, ry).line(1, y1 - ry).quad(1, y1, 1 - rx, y1)
    path.line(base + half, y1).line(tip, 1).line(base - half, y1)
    return path.line(rx, y1).quad(0, y1, 0, y1 - ry).line(0, ry).quad(0, 0, rx, 0)


def _cloud(p, w, h):
    n, bulge = int(p["bumps"]), p["bulge"]
    sweep = 2 * math.pi - 0.002
    point = lambda a, r: (.5 + r * math.cos(a), .5 + r * math.sin(a))
    path = Path().move(*point(0, .5 - bulge * .5))
    for k in range(1, n + 1):
        a, mid = sweep * k / n, sweep * (k - .5) / n
        path.quad(*point(mid, (.5 - bulge * .5) * (1 + 2 * bulge * 1.4)), *point(a, .5 - bulge * .5))
    return fit([path])


def _check(p, w, h): return [polygon([(0, .55), (.15, .4), (.38, .62), (.85, .1), (1, .25), (.38, .95)])]
def _bolt(p, w, h): return [polygon([(.6, 0), (.15, .55), (.45, .55), (.3, 1), (.85, .4), (.55, .4)])]


def _heart(p, w, h):
    path = Path().move(.5, .28)
    path.cubic(.7, 0, 1, .1, 1, .3).cubic(1, .55, .8, .8, .5 + SEAM, 1)
    path.cubic(.2, .8, 0, .55, 0, .3).cubic(0, .1, .3, 0, .5 - SEAM, .28)
    return fit([path])


def _resistor(p, w, h):
    n = int(p["zigs"])
    pts = [(0, .5), (.2, .5)] + [(.2 + .6 * (k + .5) / n, 0 if k % 2 == 0 else 1) for k in range(n)] + [(.8, .5), (1, .5)]
    return [open_line(pts)]


def _ground(p, w, h):
    return [open_line([(.5, 0), (.5, .4)]), open_line([(0, .4), (1, .4)]), open_line([(.2, .65), (.8, .65)]), open_line([(.4, .9), (.6, .9)])]


def _capacitor(p, w, h):
    return [open_line([(0, .5), (.4, .5)]), open_line([(.4, .1), (.4, .9)]), open_line([(.6, .1), (.6, .9)]), open_line([(.6, .5), (1, .5)])]


def _wave(p, w, h):
    cycles = int(p["cycles"])
    half = 1 / (2 * cycles)
    path = Path(False).move(0, .5)
    for k in range(2 * cycles):
        x0, sign = k * half, -1 if k % 2 == 0 else 1
        path.cubic(x0 + half * .3642, .5 + sign * p["amplitude"] * .6667, x0 + half * (1 - .3642), .5 + sign * p["amplitude"] * .6667, x0 + half, .5)
    return [path]


def entry(label, category, description, build, params=None, keywords=(), handles=None, open_outline=False, flat=False):
    return {"label": label, "category": category, "description": description, "build": build, "params": params or {},
            "keywords": list(keywords), "handles": handles, "open": open_outline, "flat": flat}


RADIUS = number("Corner radius", .2, .02, .49)
CATALOG = {
    "rectangle": entry("Rectangle", "Basic", "Rectangle", None, keywords=["box", "square"]),
    "rounded-rectangle": entry("Rounded rectangle", "Basic", "Rectangle with rounded corners", _rounded, {"radius": RADIUS}, ["card", "button"], "radius"),
    "ellipse": entry("Ellipse", "Basic", "Ellipse", None, keywords=["circle", "oval"]),
    "triangle": entry("Triangle", "Basic", "Triangle", None),
    "isosceles-triangle": entry("Adjustable triangle", "Basic", "Triangle with a movable apex", _isosceles, {"apex": number("Apex position", .5, 0, 1)}, ["triangle"], "apex"),
    "right-triangle": entry("Right triangle", "Basic", "Right-angled triangle", _right_triangle),
    "diamond": entry("Diamond", "Basic", "Diamond", _diamond, keywords=["rhombus", "decision"]),
    "pentagon": entry("Pentagon", "Basic", "Regular pentagon", _ngon(5)),
    "hexagon": entry("Hexagon", "Basic", "Regular hexagon", _ngon(6)),
    "octagon": entry("Octagon", "Basic", "Regular octagon", _ngon(8), keywords=["stop"]),
    "regular-polygon": entry("Regular polygon", "Basic", "Polygon with equal sides", _regular, {"sides": number("Sides", 7, 3, 16, integer=True)}, ["polygon"]),
    "parallelogram": entry("Parallelogram", "Basic", "Parallelogram", _parallelogram, {"skew": number("Slant", .25, 0, .6)}, ["slanted"], "skew"),
    "trapezoid": entry("Trapezoid", "Basic", "Trapezoid", _trapezoid, {"inset": number("Top inset", .2, 0, .45)}, [], "inset"),
    "ring": entry("Ring", "Basic", "Ring with a hole", _ring, {"thickness": number("Thickness", .2, .03, .47)}, ["donut", "annulus"], "ring"),
    "star": entry("Star", "Stars", "Star", _star, {"points": number("Points", 5, 3, 24, integer=True), "inner": number("Inner radius", .4, .1, .9)}, ["points", "rating"], "star"),
    "cross": entry("Cross", "Basic", "Plus-shaped cross", _cross, {"arm": number("Arm thickness", .33, .1, .9)}, ["plus", "add"], "arm"),
    "chevron": entry("Chevron", "Arrows", "Chevron", _chevron, {"depth": number("Point depth", .35, .05, .9)}, ["process", "step"], "depth"),
    "arrow-right": entry("Arrow right", "Arrows", "Block arrow pointing right", _arrow("right"), {"shaft": number("Shaft thickness", .5, .1, .9), "head": number("Head length", .45, .1, .9)}, ["next"], "arrow-right"),
    "arrow-left": entry("Arrow left", "Arrows", "Block arrow pointing left", _arrow("left"), {"shaft": number("Shaft thickness", .5, .1, .9), "head": number("Head length", .45, .1, .9)}, ["back"], "arrow-left"),
    "arrow-up": entry("Arrow up", "Arrows", "Block arrow pointing up", _arrow("up"), {"shaft": number("Shaft thickness", .5, .1, .9), "head": number("Head length", .45, .1, .9)}, ["rise"], "arrow-up"),
    "arrow-down": entry("Arrow down", "Arrows", "Block arrow pointing down", _arrow("down"), {"shaft": number("Shaft thickness", .5, .1, .9), "head": number("Head length", .45, .1, .9)}, ["fall"], "arrow-down"),
    "arrow-double": entry("Double arrow", "Arrows", "Block arrow with two heads", _double_arrow, {"shaft": number("Shaft thickness", .4, .1, .9), "head": number("Head length", .3, .1, .45)}, ["both"], "arrow-double"),
    "line": entry("Line", "Lines", "Straight line", _line, keywords=["stroke", "divider"], open_outline=True),
    "arc": entry("Arc", "Lines", "Arc of an ellipse", _arc, {"start": number("Start angle", 200, 0, 359, 1), "sweep": number("Sweep", 140, 10, 359, 1)}, ["curve"], open_outline=True),
    "wave": entry("Wave", "Lines", "Sine wave", _wave, {"cycles": number("Cycles", 3, 1, 8, integer=True), "amplitude": number("Height", .45, .05, .5)}, ["sine", "signal"], open_outline=True),
    "speech-bubble": entry("Speech bubble", "Callouts", "Rounded callout with a tail", _bubble,
                           {"radius": number("Corner radius", .15, .02, .49), "tail": number("Tail length", .25, .08, .4), "tail_x": number("Tail position", .25, .1, .9)}, ["callout", "comment", "say"], "bubble"),
    "cloud": entry("Cloud", "Callouts", "Cloud", _cloud, {"bumps": number("Bumps", 8, 5, 14, integer=True), "bulge": number("Puffiness", .22, .08, .4)}, ["thought", "weather"]),
    "check-mark": entry("Check mark", "Symbols", "Check mark", _check, keywords=["tick", "done", "yes"]),
    "multiply": entry("Multiply sign", "Symbols", "Cross sign", _multiply, {"arm": number("Arm thickness", .25, .1, .6)}, ["close", "x", "no"]),
    "minus": entry("Minus sign", "Symbols", "Minus sign", _minus, {"thickness": number("Thickness", .25, .05, .9)}, ["subtract"]),
    "heart": entry("Heart", "Symbols", "Heart", _heart, keywords=["love", "like"]),
    "lightning": entry("Lightning bolt", "Symbols", "Lightning bolt", _bolt, keywords=["power", "energy"]),
    "flowchart-terminator": entry("Terminator", "Flowchart", "Start or end of a flowchart", _stadium, keywords=["start", "end", "stadium"]),
    "flowchart-data": entry("Data", "Flowchart", "Input or output in a flowchart", _parallelogram, {"skew": number("Slant", .2, 0, .6)}, ["input", "output"], "skew"),
    "flowchart-decision": entry("Decision", "Flowchart", "Decision in a flowchart", _diamond, keywords=["branch", "if"]),
    "resistor": entry("Resistor", "Technical", "Resistor symbol", _resistor, {"zigs": number("Zigzags", 6, 3, 10, integer=True)}, ["circuit", "electrical"], open_outline=True),
    "ground": entry("Ground", "Technical", "Electrical ground symbol", _ground, keywords=["circuit", "earth"], open_outline=True),
    "capacitor": entry("Capacitor", "Technical", "Capacitor symbol", _capacitor, keywords=["circuit", "electrical"], open_outline=True),
}
CATEGORIES = ["Basic", "Stars", "Arrows", "Lines", "Callouts", "Symbols", "Flowchart", "Technical"]


def defaults(kind):
    return {k: spec["default"] for k, spec in CATALOG[kind]["params"].items()}


def checked_params(kind, params, *, fill=True):
    """The parameters the preset takes, each inside its range; unknown names are refused."""
    if kind not in CATALOG:
        raise ValidationError(f"Unknown shape “{kind}”.")
    specs = CATALOG[kind]["params"]
    params = {} if params is None else params
    if not isinstance(params, dict) or set(params) - set(specs):
        raise ValidationError(f"“{CATALOG[kind]['label']}” takes " + (", ".join(sorted(specs)) or "no parameters") + ".")
    out = defaults(kind) if fill else {}
    for key, value in params.items():
        spec = specs[key]
        if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value) or not spec["min"] <= value <= spec["max"]:
            raise ValidationError(f"{spec['label']} must be between {spec['min']} and {spec['max']}.")
        out[key] = int(value) if spec["integer"] else float(value)
        if spec["integer"] and value != int(value):
            raise ValidationError(f"{spec['label']} must be a whole number.")
    return out


def outline(kind, params, width, height):
    """The main outline and any further contours for a preset at a frame size in points."""
    entry_ = CATALOG[kind]
    if entry_["build"] is None:
        return None
    w, h = max(float(width), 1e-6), max(float(height), 1e-6)
    paths = entry_["build"](checked_params(kind, params), w, h)
    geometries = []
    for n, path in enumerate(paths):
        geometries.append(checked_geometry(path.geometry(ident="v" if not n else f"c{n}_")))
    return geometries


# Where a preset's words go: the part of its box that is really inside the outline (fractions of the box: x, y, width, height).
# A speech bubble keeps its words out of the tail, a star or a heart out of its points. Presets that fill their box have no entry.
_INSIDE = (.146, .146, .708, .708)
TEXT_FRAMES = {
    "ellipse": _INSIDE, "ring": _INSIDE, "diamond": (.25, .25, .5, .5), "flowchart-decision": (.25, .25, .5, .5),
    "triangle": (.25, .45, .5, .5), "isosceles-triangle": (.25, .45, .5, .5), "right-triangle": (.05, .45, .5, .5),
    "hexagon": (.14, .08, .72, .84), "octagon": (.15, .15, .7, .7), "pentagon": (.18, .2, .64, .66),
    "star": (.29, .32, .42, .4), "heart": (.2, .2, .6, .5), "cloud": (.14, .22, .72, .58),
}


def text_frame(kind, params):
    """The fractions of the box that hold text for a preset, or None when the whole box does."""
    if kind == "speech-bubble":
        tail = float((params or {}).get("tail", .25))
        return (.04, .03, .92, max(.2, 1 - tail - .06))
    return TEXT_FRAMES.get(kind)


def shape_payload(kind, params, width, height, previous=None):
    """The stored payload of a preset: name, parameters and the outline they give. Text and other payload fields carry over."""
    payload = {k: v for k, v in (previous or {}).items() if k not in {"shape", "params", "geometry", "contours", "text_frame"}}
    payload["shape"] = kind
    geometries = outline(kind, params, width, height)
    if geometries is None:
        return payload
    payload["params"] = checked_params(kind, params)
    frame = text_frame(kind, payload["params"])
    if frame:
        payload["text_frame"] = dict(zip(("x", "y", "width", "height"), (round(v, 4) for v in frame)))
    payload["geometry"] = geometries[0]
    if len(geometries) > 1:
        payload["contours"] = geometries[1:]
    return payload


def style_for(kind, style=None):
    """Lines and symbols made of strokes start unfilled with a visible stroke."""
    out = dict(style or {})
    if CATALOG[kind]["open"]:
        out.setdefault("fill", "none")
        out.setdefault("stroke", "@text")
        out.setdefault("stroke_width", 3)
    return out


def reconcile(old, new):
    """After an element is updated: resize regenerates a preset's outline; a hand-edited outline drops the preset."""
    payload = new["payload"]
    kind = payload.get("shape")
    if new["kind"] != "shape" or "params" not in payload or kind not in CATALOG or CATALOG[kind]["build"] is None:
        return
    before = old["payload"]
    if payload.get("geometry") != before.get("geometry") or payload.get("contours") != before.get("contours"):
        payload.pop("params", None)
        payload.pop("text_frame", None)
        payload["shape"] = "custom"
        return
    if old["bounds"]["width"] != new["bounds"]["width"] or old["bounds"]["height"] != new["bounds"]["height"]:
        new["payload"] = shape_payload(kind, payload["params"], new["bounds"]["width"], new["bounds"]["height"], payload)


def convert_to_outline(element):
    """Keep the drawn outline, drop the parameters: from here on the vertices are the person's own."""
    payload = element["payload"]
    if "geometry" not in payload:
        kind = payload.get("shape", "rectangle")
        if kind == "ellipse": path = round_loop(.5, .5, .5, .5)
        elif kind == "triangle": path = polygon([(.5, 0), (1, 1), (0, 1)])
        else: path = polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        payload["geometry"] = checked_geometry(path.geometry())
    payload.pop("params", None)
    payload.pop("text_frame", None)
    payload["shape"] = "custom"


def handles(element):
    """Where the on-canvas handles go for a preset and how a pointer position turns into a parameter value (frame fractions)."""
    payload = element["payload"]
    kind = payload.get("shape")
    if "params" not in payload or kind not in CATALOG or not CATALOG[kind]["handles"]:
        return []
    p, w, h = payload["params"], element["bounds"]["width"] or 1, element["bounds"]["height"] or 1
    specs = CATALOG[kind]["params"]

    def link(name, axis, origin, scale):
        return {"param": name, "axis": axis, "origin": origin, "scale": scale, "min": specs[name]["min"], "max": specs[name]["max"]}

    style = CATALOG[kind]["handles"]
    m = min(w, h)
    if style == "radius": return [{"id": "radius", "x": p["radius"] * m / w, "y": 0, "maps": [link("radius", "x", 0, w / m)]}]
    if style == "apex": return [{"id": "apex", "x": p["apex"], "y": 0, "maps": [link("apex", "x", 0, 1)]}]
    if style == "skew": return [{"id": "skew", "x": p["skew"], "y": 0, "maps": [link("skew", "x", 0, 1)]}]
    if style == "inset": return [{"id": "inset", "x": p["inset"], "y": 0, "maps": [link("inset", "x", 0, 1)]}]
    if style == "depth": return [{"id": "depth", "x": 1 - p["depth"], "y": 0, "maps": [link("depth", "x", 1, -1)]}]
    if style == "arm": return [{"id": "arm", "x": (1 - p["arm"]) / 2, "y": 0, "maps": [link("arm", "x", 1, -2)]}]
    if style == "ring": return [{"id": "thickness", "x": p["thickness"] * m / w, "y": .5, "maps": [link("thickness", "x", 0, w / m)]}]
    if style == "star":
        return [{"id": "inner", "x": .5, "y": .5 - p["inner"] * .5, "maps": [link("inner", "y", 1, -2)]}]
    if style.startswith("arrow"):
        a = (1 - p["shaft"]) / 2
        head = p["head"]
        if style == "arrow-right": return [{"id": "arrow", "x": 1 - head, "y": a, "maps": [link("head", "x", 1, -1), link("shaft", "y", 1, -2)]}]
        if style == "arrow-left": return [{"id": "arrow", "x": head, "y": a, "maps": [link("head", "x", 0, 1), link("shaft", "y", 1, -2)]}]
        if style == "arrow-down": return [{"id": "arrow", "x": a, "y": 1 - head, "maps": [link("shaft", "x", 1, -2), link("head", "y", 1, -1)]}]
        if style == "arrow-up": return [{"id": "arrow", "x": a, "y": head, "maps": [link("shaft", "x", 1, -2), link("head", "y", 0, 1)]}]
        return [{"id": "arrow", "x": head, "y": a, "maps": [link("head", "x", 0, 1), link("shaft", "y", 1, -2)]}]
    if style == "bubble":
        return [{"id": "tail_x", "x": p["tail_x"], "y": 1, "maps": [link("tail_x", "x", 0, 1)]},
                {"id": "tail", "x": p["tail_x"], "y": 1 - p["tail"], "maps": [link("tail", "y", 1, -1)]},
                {"id": "radius", "x": p["radius"] * m / w, "y": 0, "maps": [link("radius", "x", 0, w / m)]}]
    return []


def listing():
    """The gallery: every preset with its category, keywords, parameters and a small outline to draw as its thumbnail."""
    out = []
    for name, spec in CATALOG.items():
        if spec["build"] is None:
            thumb = [checked_geometry(
                {"rectangle": polygon([(0, 0), (1, 0), (1, 1), (0, 1)]), "triangle": polygon([(.5, 0), (1, 1), (0, 1)])}.get(name) and
                {"rectangle": polygon([(0, 0), (1, 0), (1, 1), (0, 1)]), "triangle": polygon([(.5, 0), (1, 1), (0, 1)])}[name].geometry()
                or round_loop(.5, .5, .5, .5).geometry())]
        else:
            thumb = outline(name, defaults(name), 100, 100)
        out.append({"id": name, "label": spec["label"], "category": spec["category"], "description": spec["description"],
                    "keywords": spec["keywords"], "open": spec["open"],
                    "params": {k: {kk: vv for kk, vv in s.items()} for k, s in spec["params"].items()}, "thumb": thumb})
    return {"categories": CATEGORIES, "shapes": out}

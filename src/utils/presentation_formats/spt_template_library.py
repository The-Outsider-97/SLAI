"""The built-in templates, drawn at 960 x 540 points. Each one has its own theme, master art and ten layouts.

Decoration is vector geometry (polygons, curves, rules) kept once on the master or the layout, never a picture, so a
template stays small, recolours with its theme and scales to any slide size.
"""
from __future__ import annotations

from math import cos, pi, sin

from .spt_templates import NAMES, validate_template

W, H = 960.0, 540.0


# ------------------------------------------------------------------ a small drawing kit

def _box(x, y, w, h):
    return {"x": float(x), "y": float(y), "width": float(w), "height": float(h)}


def _geometry(points, curves=None, closed=True):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    if curves:
        xs += [c[0] for c in curves if c]
        ys += [c[1] for c in curves if c]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    out = []
    for i, (x, y) in enumerate(points):
        v = {"id": f"v{i}", "x": round((x - x0) / w, 5), "y": round((y - y0) / h, 5)}
        if curves and curves[i]:
            v.update(cx=round((curves[i][0] - x0) / w, 5), cy=round((curves[i][1] - y0) / h, 5))
        out.append(v)
    return _box(x0, y0, w, h), {"closed": closed, "vertices": out}


def shape(oid, box, fill=None, stroke=None, width=0, opacity=None, kind="rect", geometry=None, radius=None):
    style = {"fill": fill or "none", "stroke": stroke or "none"}
    if width:
        style["stroke_width"] = width
    if opacity is not None:
        style["opacity"] = opacity
    if radius:
        style["corner_radius"] = radius
    payload = {"geometry": geometry} if geometry else {"shape": kind}
    return {"id": oid, "kind": "shape", "name": oid.replace("-", " ").title(), "bounds": box, "style": style, "payload": payload}


def rect(oid, x, y, w, h, fill, **k):
    return shape(oid, _box(x, y, w, h), fill, **k)


def oval(oid, x, y, w, h, fill, **k):
    return shape(oid, _box(x, y, w, h), fill, kind="ellipse", **k)


def poly(oid, pts, fill, **k):
    box, geometry = _geometry(pts)
    return shape(oid, box, fill, geometry=geometry, **k)


def blob(oid, cx, cy, rx, ry, fill, seed=0, **k):
    """An organic outline: eight anchors on a wobbling ellipse, joined by curves through their midpoints."""
    anchors = [(cx + rx * (1 + .22 * sin(seed * 1.7 + i * 2.3)) * cos(i * pi / 4), cy + ry * (1 + .2 * cos(seed * 2.1 + i * 1.9)) * sin(i * pi / 4)) for i in range(8)]
    mids = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(anchors, anchors[1:] + anchors[:1])]
    points = mids
    curves = [None] + [anchors[i] for i in range(1, 8)]
    box, geometry = _geometry(points, curves)
    return shape(oid, box, fill, geometry=geometry, **k)


def rule(oid, x1, y1, x2, y2, color, width=1.5, opacity=None):
    """A straight line, drawn as a hairline outline with a little depth so it has a shape of its own."""
    box, geometry = _geometry([(x1, y1), (x2, y2)], closed=False)
    return shape(oid, box, "none", stroke=color, width=width, opacity=opacity, geometry=geometry)


def _style(size, color, weight, align, valign, font, spacing, extra):
    style = {"font_size": size, "color": color, "font_weight": weight, "align": align, "vertical_align": valign, "overflow_mode": "visible"}
    if font:
        style["font_family"] = font
    if spacing:
        style["line_spacing"] = spacing
    return {**style, **extra}


def words(oid, x, y, w, h, text, size, color, weight=400, align="left", valign="top", font=None, spacing=None, **extra):
    return {"id": oid, "kind": "text", "name": oid.replace("-", " ").title(), "bounds": _box(x, y, w, h),
            "style": _style(size, color, weight, align, valign, font, spacing, extra),
            "payload": {"paragraphs": [{"runs": [{"text": text, "style": {}}], "style": {}}], "overflow": "clip", "fit": "none"}}


def slot(role, x, y, w, h, size, color="@text", weight=400, align="left", valign="top", font=None, spacing=None, name=None, prompt=None, kind=None, **extra):
    out = {"id": role, "role": role, "name": name or role.title(), "bounds": _box(x, y, w, h)}
    if kind:
        out["kind"] = kind
    out["style"] = _style(size, color, weight, align, valign, font, spacing, extra) if role != "image" else dict(extra)
    if prompt:
        out["prompt"] = prompt
    return out


def number(oid, color, x=870, y=496, w=60, size=12, align="right", font=None):
    return words(oid, x, y, w, 24, "{slide_number}", size, color, 400, align, "middle", font)


def _layout(role, objects=(), placeholders=(), background=None, name=None, style=None):
    return {"key": role, "role": role, "name": name or NAMES[role], "objects": list(objects), "placeholders": list(placeholders),
            "background": background or {}, "style": style or {}}


def _blank_layout():
    return _layout("blank")


# Series colours for charts and diagrams, per template: apart from each other for colour-blind readers and in the template's own spirit.
CHART_COLOURS = {
    "Executive Red": ["#C8102E", "#2F3A4A", "#D9A400", "#6B8EAD", "#8E0B21", "#9AA0A6", "#4F7F5F", "#E85D75"],
    "Creative Studio": ["#E0A000", "#1E1E1E", "#FF6A3D", "#4A8FA8", "#8A6BBE", "#6E6A5E", "#5B9A5B", "#C94F7C"],
    "Organic Earth": ["#B5651D", "#7A8450", "#4A3022", "#D9B382", "#6C8EA4", "#A04B4B", "#8A7260", "#C9A227"],
    "Architectural Minimal": ["#1A1A1A", "#7E8F9E", "#C8793B", "#5B8F7B", "#8C8C86", "#9A6B9E", "#B5A642", "#4F6D8F"],
}


def _theme(name, colors, heading, body, size=20):
    theme = {"name": name, "colors": colors, "fonts": {"heading": [heading, "Arial", "sans-serif"], "body": [body, "Arial", "sans-serif"]},
            "object": {"opacity": 1.0}, "text": {"font_size": size, "color": "@text", "font_family": body}}
    if name in CHART_COLOURS:
        theme["chart"] = CHART_COLOURS[name]
    return theme


def _finish(spec):
    spec = {"builtin": True, "version": 1, "canvas": {"width": W, "height": H}, **spec}
    return validate_template(spec)


# ------------------------------------------------------------------ Corporate Azure

def corporate_azure():
    h, b = "Segoe UI Semibold", "Segoe UI"
    t = lambda *a, **k: slot(*a, font=h, **k)
    colors = {"background": "#FFFFFF", "text": "#0F1F3D", "accent1": "#0B5ED7", "accent2": "#0A2F6B", "accent3": "#5AA9FF",
              "muted": "#5B6B86", "surface": "#EAF2FF", "dark": "#071A3A"}
    chevrons = lambda: [poly("chev-a", [(812, 0), (960, 0), (960, 70)], "@accent3", opacity=.85),
                        poly("chev-b", [(884, 0), (960, 0), (960, 36)], "@accent1")]
    head = lambda: [rect("head-bar", 0, 44, 12, 76, "@accent1"), rect("head-rule", 60, 126, 840, 2, "@accent3", opacity=.55), *chevrons(), number("num", "@muted", font=b)]
    layouts = [
        _layout("title", [poly("layer-1", [(560, 0), (960, 0), (960, 540), (300, 540)], "@accent3", opacity=.3),
                          poly("layer-2", [(660, 0), (960, 0), (960, 540), (470, 540)], "@accent1", opacity=.92),
                          poly("layer-3", [(810, 0), (960, 0), (960, 540), (700, 540)], "@accent2"), rect("mark", 60, 306, 92, 5, "@accent1")],
                [t("title", 60, 150, 560, 150, 46, weight=700, valign="bottom", spacing=1.05, prompt="Presentation title"),
                 slot("subtitle", 60, 326, 520, 56, 20, "@muted", font=b), slot("author", 60, 436, 300, 28, 14, "@accent2", 600, font=b),
                 slot("date", 60, 468, 300, 26, 13, "@muted", font=b)]),
        _layout("section", [poly("layer-1", [(600, 0), (960, 0), (960, 540), (420, 540)], "@accent1", opacity=.55),
                            poly("layer-2", [(780, 0), (960, 0), (960, 540), (660, 540)], "@accent3", opacity=.4), rect("mark", 80, 176, 74, 5, "#FFFFFF")],
                [t("title", 80, 196, 540, 130, 44, "#FFFFFF", 700, valign="middle", prompt="Section title"),
                 slot("subtitle", 80, 336, 500, 60, 20, "#CFE2FF", font=b)], {"fill": "@accent2"}),
        _layout("content", head(), [t("title", 60, 44, 780, 76, 34, weight=700, valign="middle"), slot("body", 60, 150, 840, 330, 22, font=b)]),
        _layout("two-column", head() + [rect("panel-a", 60, 150, 410, 330, "@surface"), rect("panel-b", 490, 150, 410, 330, "@surface"),
                                         rect("cap-a", 60, 150, 410, 5, "@accent1"), rect("cap-b", 490, 150, 410, 5, "@accent3")],
                [t("title", 60, 44, 780, 76, 34, weight=700, valign="middle"), slot("body", 82, 176, 366, 284, 20, font=b),
                 slot("body2", 512, 176, 366, 284, 20, font=b)]),
        _layout("text-image", [poly("edge", [(470, 0), (548, 0), (548, 528), (506, 528)], "@accent3"), rect("head-bar", 0, 52, 12, 100, "@accent1"), number("num", "@muted", 400, font=b)],
                [t("title", 60, 52, 400, 130, 32, weight=700, valign="middle"), slot("body", 60, 196, 390, 282, 20, font=b),
                 slot("image", 548, 0, 412, 528, 0, name="Picture", prompt="Click to add a picture")]),
        _layout("full-image", [], [slot("image", 0, 0, 960, 528, 0, name="Picture"),
                                   {**t("title", 0, 420, 960, 108, 34, "#FFFFFF", 700, valign="middle", padding=60, fill="@dark", kind="shape", prompt="Caption"), "name": "Caption"}]),
        _layout("data", head() + [rect("panel", 636, 150, 264, 330, "@surface"), rect("cap", 636, 150, 264, 5, "@accent1")],
                [t("title", 60, 44, 780, 76, 34, weight=700, valign="middle"), slot("image", 60, 150, 560, 330, 0, name="Chart or diagram", prompt="Click to add a chart or diagram"),
                 slot("body", 656, 176, 224, 284, 18, font=b, name="Key figures")]),
        _layout("summary", [rect("panel", 0, 0, 340, 540, "@accent2"), poly("shard", [(340, 0), (420, 0), (340, 540)], "@accent1"), rect("mark", 40, 168, 70, 5, "@accent3"), number("num", "@muted", font=b)],
                [t("title", 40, 190, 270, 170, 36, "#FFFFFF", 700, valign="top", prompt="Summary"), slot("body", 400, 80, 500, 400, 22, font=b, spacing=1.2)]),
        _layout("closing", [poly("layer-1", [(0, 0), (400, 0), (180, 540), (0, 540)], "@accent1", opacity=.9), poly("layer-2", [(0, 0), (230, 0), (60, 540), (0, 540)], "@accent3", opacity=.7),
                            rect("mark", 520, 214, 90, 5, "@accent3")],
                [t("title", 480, 90, 420, 116, 46, "#FFFFFF", 700, valign="bottom", prompt="Thank you"), slot("subtitle", 480, 238, 420, 56, 20, "#BBD3FF", font=b),
                 slot("author", 480, 330, 420, 28, 15, "#FFFFFF", 600, font=b, prompt="Click to add contact details")], {"fill": "@dark"}),
        _blank_layout(),
    ]
    return _finish({"id": "corporate-azure", "name": "Corporate Azure", "category": "Business",
                    "description": "White pages with layered blue geometry. Clear and professional for company and client presentations.",
                    "theme": _theme("Corporate Azure", colors, h, b),
                    "master": {"style": {}, "objects": [rect("foot", 0, 532, 960, 8, "@accent1")]}, "layouts": layouts})


# ------------------------------------------------------------------ Creative Studio

def creative_studio():
    h, b = "Arial Black", "Arial"
    t = lambda *a, **k: slot(*a, font=h, **k)
    colors = {"background": "#FAF6EC", "text": "#1E1E1E", "accent1": "#FFC51E", "accent2": "#1E1E1E", "accent3": "#FF6A3D",
              "muted": "#6E6A5E", "surface": "#FFE9A6", "dark": "#1E1E1E"}
    tab = lambda: [rect("tab", 0, 0, 220, 64, "@accent1"), number("num", "@text", 20, 18, 180, 22, "left", h), rect("under", 60, 134, 130, 8, "@accent1")]
    layouts = [
        _layout("title", [rect("left", 0, 0, 640, 540, "@accent1"), rect("right", 640, 0, 320, 540, "@dark"), oval("moon", 700, 70, 200, 200, "@accent1"),
                          oval("moon-edge", 760, 150, 200, 200, "@accent3", opacity=.9), rect("stripe", 640, 440, 320, 14, "@accent1"), rect("rule", 56, 392, 160, 8, "@dark")],
                [t("title", 56, 96, 560, 280, 64, weight=900, valign="bottom", spacing=.98, prompt="PRESENTATION TITLE"),
                 slot("subtitle", 56, 412, 540, 46, 20, "@text", 700, font=b), slot("author", 56, 464, 330, 28, 15, "@text", 700, font=b),
                 slot("date", 660, 470, 270, 26, 14, "#FFFFFF", font=b, align="right")]),
        _layout("section", [poly("slash", [(560, 0), (700, 0), (440, 540), (300, 540)], "@accent1"), poly("slash-2", [(740, 0), (780, 0), (520, 540), (480, 540)], "@accent3")],
                [t("title", 70, 140, 460, 250, 54, "#FFFFFF", 900, valign="middle", spacing=1, prompt="SECTION"), slot("subtitle", 70, 410, 400, 56, 18, "@surface", font=b)], {"fill": "@dark"}),
        _layout("content", tab() + [oval("dot", 880, 28, 28, 28, "@accent3")],
                [t("title", 60, 74, 780, 70, 34, weight=900, valign="bottom"), slot("body", 60, 170, 840, 310, 22, font=b)]),
        _layout("two-column", tab() + [rect("rule-a", 60, 170, 410, 4, "@dark"), rect("rule-b", 490, 170, 410, 4, "@dark"), oval("dot-a", 60, 160, 24, 24, "@accent3"), oval("dot-b", 490, 160, 24, 24, "@accent1")],
                [t("title", 60, 74, 780, 70, 34, weight=900, valign="bottom"), slot("body", 60, 196, 410, 284, 20, font=b), slot("body2", 490, 196, 410, 284, 20, font=b)]),
        _layout("text-image", [rect("slab", 0, 0, 440, 540, "@accent1"), rect("tab", 440, 0, 24, 540, "@dark"), number("num", "@text", 20, 498, 200, 22, "left", h)],
                [t("title", 40, 60, 370, 200, 34, weight=900, valign="top"), slot("body", 40, 280, 370, 200, 18, font=b),
                 slot("image", 464, 0, 496, 540, 0, name="Picture")]),
        _layout("full-image", [], [slot("image", 0, 0, 960, 540, 0, name="Picture"),
                                   {**t("title", 40, 410, 600, 90, 34, "@text", 900, valign="middle", padding=24, fill="@accent1", kind="shape", prompt="CAPTION"), "name": "Caption"}]),
        _layout("data", tab() + [rect("frame", 56, 160, 580, 330, "@surface"), rect("side", 660, 160, 244, 330, "@dark")],
                [t("title", 60, 74, 780, 70, 34, weight=900, valign="bottom"), slot("image", 56, 160, 580, 330, 0, name="Chart or diagram"),
                 slot("body", 680, 180, 204, 290, 17, "#FFFFFF", font=b, name="Key figures")]),
        _layout("summary", [rect("band", 0, 0, 960, 150, "@accent1"), oval("dot", 800, 40, 70, 70, "@dark"), oval("dot-2", 840, 70, 70, 70, "@accent3", opacity=.9), number("num", "@text", 20, 498, 200, 22, "left", h)],
                [t("title", 56, 30, 700, 100, 46, weight=900, valign="middle", prompt="THE POINTS"), slot("body", 56, 190, 840, 290, 24, font=b, spacing=1.2)]),
        _layout("closing", [rect("top", 0, 0, 960, 540, "@accent1"), poly("wedge", [(520, 540), (960, 100), (960, 540)], "@dark"), oval("dot", 90, 380, 120, 120, "@accent3")],
                [t("title", 56, 90, 800, 190, 74, weight=900, valign="bottom", prompt="THANK YOU"), slot("subtitle", 56, 296, 600, 50, 22, "@text", 700, font=b),
                 slot("author", 560, 440, 360, 50, 16, "#FFFFFF", 700, font=b, prompt="Click to add contact details")], {"fill": "@accent1"}),
        _blank_layout(),
    ]
    return _finish({"id": "creative-studio", "name": "Creative Studio", "category": "Creative",
                    "description": "Yellow and charcoal with heavy type and bold blocks. Made for portfolios, pitches and product launches.",
                    "theme": _theme("Creative Studio", colors, h, b),
                    "master": {"style": {}, "objects": []}, "layouts": layouts})


# ------------------------------------------------------------------ Executive Red

def executive_red():
    h, b = "Trebuchet MS", "Trebuchet MS"
    t = lambda *a, **k: slot(*a, font=h, **k)
    colors = {"background": "#FFFFFF", "text": "#1B1B1F", "accent1": "#C8102E", "accent2": "#8E0B21", "accent3": "#E85D75",
              "muted": "#666A73", "surface": "#F3F3F5", "dark": "#1B1B1F"}
    head = lambda: [rect("band", 0, 0, 960, 108, "@dark"), poly("wedge", [(700, 0), (960, 0), (960, 108), (640, 108)], "@accent1"), rect("rule", 0, 108, 960, 4, "@accent1"), number("num", "@muted", font=b)]
    layouts = [
        _layout("title", [poly("red", [(0, 0), (520, 0), (230, 540), (0, 540)], "@accent1"), poly("deep", [(0, 0), (310, 0), (70, 540), (0, 540)], "@accent2"),
                          rect("line", 520, 292, 380, 3, "@accent1")],
                [t("title", 460, 120, 440, 160, 44, "#FFFFFF", 700, valign="bottom", spacing=1.05, prompt="Presentation title"), slot("subtitle", 460, 308, 430, 60, 20, "#D9D9DE", font=b),
                 slot("author", 460, 420, 340, 26, 15, "#FFFFFF", 700, font=b), slot("date", 460, 452, 340, 24, 13, "#9A9CA6", font=b)], {"fill": "@dark"}),
        _layout("section", [poly("big", [(0, 0), (600, 0), (380, 540), (0, 540)], "@accent2"), poly("small", [(0, 0), (350, 0), (130, 540), (0, 540)], "@accent1"), rect("rule", 70, 376, 110, 5, "#FFFFFF")],
                [t("title", 70, 150, 520, 210, 46, "#FFFFFF", 700, valign="bottom", prompt="Section title"), slot("subtitle", 70, 396, 440, 60, 18, "#F4C6CD", font=b)], {"fill": "@accent1"}),
        _layout("content", head(), [t("title", 56, 14, 600, 82, 32, "#FFFFFF", 700, valign="middle"), slot("body", 60, 144, 840, 340, 22, font=b)]),
        _layout("two-column", head() + [rect("rule-a", 60, 148, 410, 4, "@accent1"), rect("rule-b", 490, 148, 410, 4, "@dark")],
                [t("title", 56, 14, 600, 82, 32, "#FFFFFF", 700, valign="middle"), slot("body", 60, 168, 410, 316, 20, font=b), slot("body2", 490, 168, 410, 316, 20, font=b)]),
        _layout("text-image", [rect("panel", 0, 0, 480, 540, "@surface"), poly("tri", [(480, 0), (520, 0), (480, 540)], "@accent1"), rect("rule", 56, 224, 80, 5, "@accent1"), number("num", "@muted", 400, 498, 60, font=b)],
                [t("title", 56, 60, 390, 150, 32, weight=700, valign="bottom"), slot("body", 56, 250, 380, 230, 19, font=b), slot("image", 520, 0, 440, 540, 0, name="Picture")]),
        _layout("full-image", [], [slot("image", 0, 0, 960, 540, 0, name="Picture"),
                                   {**t("title", 0, 400, 740, 100, 32, "#FFFFFF", 700, valign="middle", padding=40, fill="@accent1", kind="shape", prompt="Caption"), "name": "Caption"}]),
        _layout("data", head() + [rect("frame", 56, 140, 590, 350, "@surface"), rect("side", 668, 140, 236, 350, "@dark"), rect("cap", 668, 140, 236, 6, "@accent1")],
                [t("title", 56, 14, 600, 82, 32, "#FFFFFF", 700, valign="middle"), slot("image", 56, 140, 590, 350, 0, name="Chart or diagram"), slot("body", 686, 164, 200, 306, 17, "#FFFFFF", font=b, name="Key figures")]),
        _layout("summary", [rect("panel", 0, 0, 960, 150, "@dark"), poly("wedge", [(620, 0), (960, 0), (960, 150), (520, 150)], "@accent1"), rect("rule", 0, 150, 960, 4, "@accent1"), number("num", "@muted", font=b)],
                [t("title", 56, 30, 560, 90, 38, "#FFFFFF", 700, valign="middle", prompt="Key messages"), slot("body", 60, 190, 840, 290, 22, font=b, spacing=1.2)]),
        _layout("closing", [poly("red", [(960, 0), (440, 0), (730, 540), (960, 540)], "@accent1"), poly("deep", [(960, 0), (650, 0), (890, 540), (960, 540)], "@accent2"), rect("line", 60, 300, 340, 3, "@accent1")],
                [t("title", 60, 130, 520, 150, 52, "#FFFFFF", 700, valign="bottom", prompt="Thank you"), slot("subtitle", 60, 322, 440, 50, 20, "#D9D9DE", font=b), slot("author", 60, 420, 440, 50, 15, "#FFFFFF", 700, font=b, prompt="Click to add contact details")], {"fill": "@dark"}),
        _blank_layout(),
    ]
    return _finish({"id": "executive-red", "name": "Executive Red", "category": "Business",
                    "description": "Red, white and charcoal with sharp diagonals. For business profiles, strategy and board presentations.",
                    "theme": _theme("Executive Red", colors, h, b),
                    "master": {"style": {}, "objects": [rect("foot", 0, 534, 960, 6, "@accent1")]}, "layouts": layouts})


# ------------------------------------------------------------------ Organic Earth

def organic_earth():
    h, b = "Georgia", "Georgia"
    t = lambda *a, **k: slot(*a, font=h, **k)
    colors = {"background": "#F5EDDC", "text": "#4A3022", "accent1": "#B5651D", "accent2": "#7A8450", "accent3": "#D9B382",
              "muted": "#8A7260", "surface": "#EADBBE", "dark": "#4A3022"}
    soft = lambda: [blob("leaf-a", 900, 40, 120, 90, "@accent3", 1, opacity=.55), blob("leaf-b", 860, 20, 70, 50, "@accent2", 4, opacity=.8), number("num", "@muted", font=b)]
    layouts = [
        _layout("title", [blob("hill-a", 190, 565, 420, 190, "@accent2", 2, opacity=.85), blob("hill-b", 740, 585, 380, 170, "@accent1", 5, opacity=.9), blob("sun", 800, 120, 110, 100, "@accent3", 3),
                          blob("pebble", 120, 90, 56, 44, "@accent3", 7, opacity=.8)],
                [t("title", 120, 130, 720, 140, 48, "@dark", 700, "center", "bottom", spacing=1.05, prompt="Presentation title"), slot("subtitle", 180, 288, 600, 50, 20, "@muted", 400, "center", font=b),
                 slot("author", 180, 350, 600, 26, 15, "@accent1", 700, "center", font=b), slot("date", 180, 378, 600, 24, 13, "@muted", 400, "center", font=b)]),
        _layout("section", [blob("big", 780, 280, 360, 300, "@accent2", 6, opacity=.9), blob("mid", 860, 330, 230, 200, "@accent1", 3, opacity=.8), blob("small", 760, 190, 90, 80, "@accent3", 9)],
                [t("title", 80, 160, 520, 200, 46, "@dark", 700, valign="middle", prompt="Section title"), slot("subtitle", 80, 372, 480, 60, 18, "@muted", font=b)], {"fill": "@surface"}),
        _layout("content", soft(), [t("title", 60, 40, 760, 80, 34, "@dark", 700, valign="middle"), slot("body", 60, 140, 840, 340, 22, font=b)]),
        _layout("two-column", soft() + [blob("cup-a", 265, 305, 210, 170, "@surface", 2, opacity=.9), blob("cup-b", 695, 305, 210, 170, "@surface", 8, opacity=.9)],
                [t("title", 60, 40, 760, 80, 34, "@dark", 700, valign="middle"), slot("body", 90, 160, 340, 310, 20, font=b), slot("body2", 520, 160, 340, 310, 20, font=b)]),
        _layout("text-image", [blob("shape", 240, 270, 320, 300, "@surface", 4, opacity=.9), blob("leaf", 520, 500, 90, 60, "@accent2", 8, opacity=.9), number("num", "@muted", 400, 498, 60, font=b)],
                [t("title", 60, 70, 400, 150, 32, "@dark", 700, valign="bottom"), slot("body", 60, 240, 400, 230, 20, font=b), slot("image", 540, 50, 380, 440, 0, name="Picture")]),
        _layout("full-image", [], [slot("image", 0, 0, 960, 540, 0, name="Picture"),
                                   {**t("title", 160, 410, 640, 90, 30, "@dark", 700, "center", "middle", padding=20, fill="@background", kind="shape", opacity=.92, prompt="Caption"), "name": "Caption"}]),
        _layout("data", soft() + [blob("card", 340, 320, 300, 170, "@surface", 3, opacity=.85)],
                [t("title", 60, 40, 760, 80, 34, "@dark", 700, valign="middle"), slot("image", 56, 140, 560, 340, 0, name="Chart or diagram"), slot("body", 650, 160, 250, 310, 18, font=b, name="Key figures")]),
        _layout("summary", [blob("left", 130, 270, 240, 340, "@accent2", 5, opacity=.88), blob("left-2", 70, 480, 150, 110, "@accent1", 2, opacity=.9), number("num", "@muted", font=b)],
                [t("title", 60, 150, 250, 190, 34, "#FFFFFF", 700, valign="middle", prompt="In short"), slot("body", 400, 90, 500, 390, 22, font=b, spacing=1.2)]),
        _layout("closing", [blob("hill-a", 780, 480, 420, 170, "@accent2", 1, opacity=.85), blob("hill-b", 170, 520, 380, 160, "@accent1", 6, opacity=.9), blob("sun", 150, 110, 90, 80, "@accent3", 4)],
                [t("title", 120, 130, 720, 140, 52, "@dark", 700, "center", "bottom", prompt="Thank you"), slot("subtitle", 180, 290, 600, 50, 20, "@muted", 400, "center", font=b),
                 slot("author", 180, 350, 600, 40, 15, "@accent1", 700, "center", font=b, prompt="Click to add contact details")]),
        _blank_layout(),
    ]
    return _finish({"id": "organic-earth", "name": "Organic Earth", "category": "Lifestyle",
                    "description": "Warm beige, brown and olive with soft organic shapes. For hospitality, lifestyle, wellbeing and teaching.",
                    "theme": _theme("Organic Earth", colors, h, b),
                    "master": {"style": {}, "objects": []}, "layouts": layouts})


# ------------------------------------------------------------------ Architectural Minimal

def architectural_minimal():
    h, b, m = "Arial", "Arial", "Consolas"
    t = lambda *a, **k: slot(*a, font=h, **k)
    colors = {"background": "#F2F2EF", "text": "#1A1A1A", "accent1": "#1A1A1A", "accent2": "#8C8C86", "accent3": "#D4D4CE",
              "muted": "#6F6F69", "surface": "#E4E4DF", "dark": "#1A1A1A"}
    ticks = lambda: [rule(f"tick-{i}", x, 0, x, 14, "@accent2", 1) for i, x in enumerate(range(80, 940, 80))] + [rule("frame-l", 40, 40, 40, 500, "@accent3", 1)]
    frame = lambda label: [rule("top", 40, 56, 920, 56, "@dark", 1.5), rule("bottom", 40, 504, 920, 504, "@accent2", .75), words("sheet", 40, 510, 300, 20, label, 10, "@muted", 400, "left", "middle", m),
                           words("num", 800, 510, 120, 20, "{slide_number} / {slides}", 10, "@muted", 400, "right", "middle", m)]
    layouts = [
        _layout("title", [rule("h-1", 40, 90, 920, 90, "@dark", 1.5), rule("v-1", 620, 90, 620, 450, "@accent2", .75), rule("h-2", 40, 450, 920, 450, "@dark", 1.5), rect("block", 620, 90, 340, 360, "@accent3", opacity=.55),
                          rule("cross-a", 770, 240, 810, 240, "@dark", 1), rule("cross-b", 790, 220, 790, 260, "@dark", 1), oval("target", 760, 210, 60, 60, None, stroke="@dark", width=1),
                          words("code", 40, 56, 320, 22, "SPT / 01 / ISSUE", 10, "@muted", 400, "left", "middle", m)],
                [t("title", 40, 130, 560, 200, 46, "@dark", 700, valign="bottom", spacing=1.02, prompt="Presentation title"), slot("subtitle", 40, 344, 540, 56, 18, "@muted", font=h),
                 slot("author", 40, 462, 340, 24, 13, "@dark", 700, font=m), slot("date", 640, 462, 280, 24, 12, "@muted", font=m, align="right")]),
        _layout("section", [rule("h-1", 0, 270, 960, 270, "@accent2", .75), rect("block", 0, 0, 340, 540, "@dark"), words("tag", 40, 40, 260, 22, "SECTION", 11, "@accent3", 400, "left", "middle", m),
                            rule("v", 340, 0, 340, 540, "@accent2", .75)],
                [t("title", 380, 150, 520, 120, 42, "@dark", 700, valign="bottom", prompt="Section title"), slot("subtitle", 380, 290, 500, 80, 17, "@muted", font=h)], {"fill": "@background"}),
        _layout("content", ticks() + frame("A-02 CONTENT"), [t("title", 56, 70, 840, 70, 32, "@dark", 700, valign="bottom"), slot("body", 56, 160, 840, 320, 20, font=h, spacing=1.3)]),
        _layout("two-column", ticks() + frame("A-03 COMPARISON") + [rule("mid", 480, 160, 480, 490, "@accent2", .75)],
                [t("title", 56, 70, 840, 70, 32, "@dark", 700, valign="bottom"), slot("body", 56, 160, 400, 320, 18, font=h, spacing=1.3), slot("body2", 504, 160, 400, 320, 18, font=h, spacing=1.3)]),
        _layout("text-image", frame("A-04 DETAIL") + [rule("v", 470, 56, 470, 504, "@accent2", .75)],
                [t("title", 56, 74, 390, 130, 28, "@dark", 700, valign="top"), slot("body", 56, 220, 390, 260, 17, font=h, spacing=1.3), slot("image", 470, 56, 490, 448, 0, name="Picture")]),
        _layout("full-image", [], [slot("image", 0, 0, 960, 540, 0, name="Picture"),
                                   {**slot("title", 40, 470, 520, 44, 13, "@dark", 400, valign="middle", font=m, padding=14, fill="@background", kind="shape", prompt="FIG. 01  CAPTION"), "name": "Caption"}]),
        _layout("data", ticks() + frame("A-05 DRAWING") + [rule("axis-x", 56, 480, 640, 480, "@dark", 1), rule("axis-y", 56, 160, 56, 480, "@dark", 1), rule("side", 664, 160, 664, 490, "@accent2", .75)],
                [t("title", 56, 70, 840, 70, 32, "@dark", 700, valign="bottom"), slot("image", 70, 168, 570, 304, 0, name="Chart or diagram", prompt="Click to add a drawing, chart or diagram"),
                 slot("body", 684, 168, 220, 310, 14, font=m, spacing=1.4, name="Notes")]),
        _layout("summary", ticks() + frame("A-06 SUMMARY") + [rect("mark", 56, 158, 70, 4, "@dark")],
                [t("title", 56, 70, 840, 70, 32, "@dark", 700, valign="bottom", prompt="Summary"), slot("body", 56, 176, 840, 300, 20, font=h, spacing=1.35)]),
        _layout("closing", [rule("h-1", 40, 90, 920, 90, "@dark", 1.5), rule("h-2", 40, 450, 920, 450, "@dark", 1.5), rect("block", 40, 90, 340, 360, "@accent3", opacity=.55), rule("cross-a", 180, 270, 240, 270, "@dark", 1),
                            rule("cross-b", 210, 240, 210, 300, "@dark", 1)],
                [t("title", 420, 130, 500, 200, 46, "@dark", 700, valign="bottom", prompt="Thank you"), slot("subtitle", 420, 344, 480, 50, 18, "@muted", font=h),
                 slot("author", 420, 462, 480, 24, 13, "@dark", 700, font=m, prompt="Click to add contact details")]),
        _blank_layout(),
    ]
    return _finish({"id": "architectural-minimal", "name": "Architectural Minimal", "category": "Technical",
                    "description": "Neutral greys, hairline rules and sheet-style numbering. For architecture, engineering and research.",
                    "theme": _theme("Architectural Minimal", colors, h, b),
                    "master": {"style": {}, "objects": []}, "layouts": layouts})


# ------------------------------------------------------------------ Blank

def blank():
    colors = {"background": "#FFFFFF", "text": "#111827", "accent1": "#2563EB", "accent2": "#0F766E", "accent3": "#F59E0B",
              "muted": "#6B7280", "surface": "#F3F4F6", "dark": "#111827"}
    t, b = "Inter", "Inter"
    layouts = [_layout("title", [], [slot("title", 80, 170, 800, 120, 44, weight=700, valign="bottom", align="center", prompt="Presentation title"), slot("subtitle", 80, 300, 800, 60, 20, "@muted", align="center")]),
               _layout("section", [], [slot("title", 80, 200, 800, 120, 40, weight=700, valign="middle")]),
               _layout("content", [], [slot("title", 60, 40, 840, 80, 32, weight=700, valign="middle"), slot("body", 60, 140, 840, 340, 22)]),
               _layout("two-column", [], [slot("title", 60, 40, 840, 80, 32, weight=700, valign="middle"), slot("body", 60, 140, 410, 340, 20), slot("body2", 490, 140, 410, 340, 20)]),
               _layout("text-image", [], [slot("title", 60, 40, 420, 120, 30, weight=700), slot("body", 60, 180, 420, 300, 20), slot("image", 520, 40, 380, 440, 0, name="Picture")]),
               _layout("full-image", [], [slot("image", 0, 0, 960, 540, 0, name="Picture")]),
               _layout("data", [], [slot("title", 60, 40, 840, 80, 32, weight=700, valign="middle"), slot("image", 60, 140, 600, 340, 0, name="Chart or diagram"), slot("body", 680, 140, 220, 340, 18)]),
               _layout("summary", [], [slot("title", 60, 40, 840, 80, 32, weight=700, valign="middle"), slot("body", 60, 140, 840, 340, 22)]),
               _layout("closing", [], [slot("title", 80, 190, 800, 120, 44, weight=700, valign="middle", align="center", prompt="Thank you")]),
               _blank_layout()]
    return _finish({"id": "blank", "name": "Blank", "category": "Basic",
                    "description": "No decoration. Plain placeholders you can use or ignore.",
                    "theme": _theme("Blank", colors, t, b), "master": {"style": {}, "objects": []}, "layouts": layouts})


BUILDERS = (corporate_azure, creative_studio, executive_red, organic_earth, architectural_minimal, blank)
_cache = {}


def builtin(template_id=None):
    """One built-in template, or all of them in display order. They are built once and returned as copies."""
    from copy import deepcopy
    if not _cache:
        for build in BUILDERS:
            item = build()
            _cache[item["id"]] = item
    if template_id is None:
        return [deepcopy(v) for v in _cache.values()]
    return deepcopy(_cache[template_id]) if template_id in _cache else None

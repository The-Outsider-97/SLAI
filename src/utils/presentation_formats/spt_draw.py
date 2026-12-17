"""Drawing items: the small, closed vocabulary charts, diagrams and connectors are drawn with.

A layout function turns an object's data and frame into a list of items in the object's own coordinates (points). The editor, the
live show, the offline page, static SVG and PowerPoint all draw the same list, so a chart looks the same everywhere and there is one
place to correct it. Items: rect, circle, path (an SVG path string) and text.
"""
from __future__ import annotations

import html
import math

INK = "#1f2933"
MUTED = "#5b6770"
GRID = "#d5dbe0"
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#8c8c00", "#6b7280"]    # Okabe-Ito, readable by most colour-blind viewers

# A theme can bring its own series colours (`theme["chart"]`, 3 to 12 hex colours that stay apart from each other), so a chart or a diagram
# looks like it belongs to its deck. Without one, the Okabe-Ito set above is used. The layout code asks `colour(i)`; whoever lays out a drawing
# for a document says which palette with `using(theme)`.
import re as _re
from contextlib import contextmanager as _contextmanager
from contextvars import ContextVar as _ContextVar

_HEX = _re.compile(r"^#[0-9a-fA-F]{6}$")
_current = _ContextVar("spt_draw_palette", default=PALETTE)


def theme_palette(theme):
    """The theme's series colours, or the default set when it has none or they are not usable."""
    found = (theme or {}).get("chart") if isinstance(theme, dict) else None
    if isinstance(found, list) and 3 <= len(found) <= 12 and all(isinstance(c, str) and _HEX.match(c) for c in found):
        return list(found)
    return PALETTE


@_contextmanager
def using(theme):
    token = _current.set(theme_palette(theme))
    try:
        yield
    finally:
        _current.reset(token)


def colour(index):
    palette = _current.get()
    return palette[index % len(palette)]


def rect(x, y, w, h, fill="none", stroke="none", sw=1, r=0, ident=None, op=1):
    return {"t": "rect", "x": _n(x), "y": _n(y), "w": _n(w), "h": _n(h), "fill": fill, "stroke": stroke, "sw": sw, "r": _n(r),
            **({"op": op} if op != 1 else {}), **({"id": ident} if ident else {})}


def circle(cx, cy, r, fill="none", stroke="none", sw=1):
    return {"t": "circle", "cx": _n(cx), "cy": _n(cy), "r": _n(r), "fill": fill, "stroke": stroke, "sw": sw}


def path(d, fill="none", stroke="none", sw=1, dash=None, ident=None, op=1):
    return {"t": "path", "d": d, "fill": fill, "stroke": stroke, "sw": sw, **({"dash": dash} if dash else {}), **({"op": op} if op != 1 else {}),
            **({"id": ident} if ident else {})}


def text(x, y, s, size=12, anchor="start", fill=INK, weight=400, rotate=0):
    return {"t": "text", "x": _n(x), "y": _n(y), "s": str(s), "size": _n(size), "anchor": anchor, "fill": fill, "weight": weight, **({"rotate": rotate} if rotate else {})}


def line(x1, y1, x2, y2, stroke=GRID, sw=1, dash=None):
    return path(f"M{_n(x1)} {_n(y1)} L{_n(x2)} {_n(y2)}", stroke=stroke, sw=sw, dash=dash)


def polyline(points, close=False, **kw):
    d = "M" + " L".join(f"{_n(x)} {_n(y)}" for x, y in points) + (" Z" if close else "")
    return path(d, **kw)


def _n(v):
    return round(float(v), 2)


def width_of(s, size):
    """A close, font-independent guess of how wide a label is, for fitting and shortening."""
    return sum(size * (.62 if ch.isupper() or ch in "mwMW@" else .3 if ch in " ilIj.,:;'|!" else .55) for ch in str(s))


def clip(s, size, room):
    """Shorten a label with an ellipsis to fit a width."""
    s = str(s)
    if width_of(s, size) <= room:
        return s
    while len(s) > 1 and width_of(s + "…", size) > room:
        s = s[:-1]
    return s.rstrip() + "…"


def wrap(s, size, room, limit=4):
    """Break a label into at most `limit` lines of the given width; the last line is shortened if it still does not fit."""
    words, lines, current = str(s).split(), [], ""
    for word in words:
        trial = (current + " " + word).strip()
        if width_of(trial, size) <= room or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    if len(lines) > limit:
        lines = lines[:limit]
        lines[-1] = clip(lines[-1] + "…", size, room)
    return [clip(l, size, room) for l in lines] or [""]


def arrow_head(x, y, angle, size=9, fill=INK):
    """A filled triangle with its tip at (x, y), pointing along `angle` (radians)."""
    a = math.pi * 0.85
    pts = [(x, y), (x + size * math.cos(angle + a), y + size * math.sin(angle + a)), (x + size * math.cos(angle - a), y + size * math.sin(angle - a))]
    return polyline(pts, close=True, fill=fill, stroke=fill, sw=1)


def luminance(color):
    c = color.lstrip("#")
    if len(c) != 6:
        return .5
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return .2126 * r + .7152 * g + .0722 * b


def on(color):
    """Black or white text, whichever reads better on this fill."""
    return INK if luminance(color) > .55 else "#ffffff"


def to_svg(items):
    out = []
    for item in items:
        t = item["t"]
        opacity = f' fill-opacity="{item["op"]}"' if item.get("op", 1) != 1 else ""
        paint = f'fill="{item.get("fill", "none")}" stroke="{item.get("stroke", "none")}" stroke-width="{item.get("sw", 1)}"{opacity}'
        if t == "rect":
            out.append(f'<rect x="{item["x"]}" y="{item["y"]}" width="{item["w"]}" height="{item["h"]}" rx="{item.get("r", 0)}" {paint}/>')
        elif t == "circle":
            out.append(f'<circle cx="{item["cx"]}" cy="{item["cy"]}" r="{item["r"]}" {paint}/>')
        elif t == "path":
            dash = f' stroke-dasharray="{item["dash"]}"' if item.get("dash") else ""
            out.append(f'<path d="{item["d"]}" {paint}{dash} stroke-linejoin="round" stroke-linecap="round"/>')
        elif t == "text":
            turn = f' transform="rotate({item["rotate"]} {item["x"]} {item["y"]})"' if item.get("rotate") else ""
            out.append(f'<text x="{item["x"]}" y="{item["y"]}" font-size="{item["size"]}" text-anchor="{item["anchor"]}" fill="{item["fill"]}" '
                       f'font-weight="{item.get("weight", 400)}" font-family="Arial, sans-serif"{turn}>{html.escape(item["s"])}</text>')
    return "".join(out)

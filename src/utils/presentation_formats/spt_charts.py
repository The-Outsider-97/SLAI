"""Native charts: the data stays in the presentation and the drawing is made from it, never stored as a picture.

A chart's payload is its data and options. `layout()` draws it as items (see spt_draw) in the object's own frame, and `table()` gives
the same numbers as rows, so the data is available to a screen reader, to SVG and to PowerPoint's text fallback. The layout is a pure
function of the payload and the size: the editor, a show and every export draw the same chart.
"""
from __future__ import annotations

import math

from . import spt_draw as d
from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

TYPES = ("column", "bar", "line", "area", "pie", "donut", "scatter", "radar", "heatmap")
GROUPINGS = ("grouped", "stacked", "percent")
LEGENDS = ("auto", "bottom", "top", "right", "none")
OPTIONS = {"chart_type", "categories", "series", "grouping", "title", "legend", "labels", "number_format", "axes", "smooth", "hole",
           "data_source", "alt_summary"}
SERIES_KEYS = {"name", "values", "unit", "source_id", "uncertainty", "color", "points"}
MAX_SERIES, MAX_CATEGORIES, MAX_POINTS = 24, 500, 5000
COLOR = None


def validate(payload):
    """Check a chart payload; every limit and enumerated value is refused with its reason."""
    if not isinstance(payload, dict) or set(payload) - OPTIONS:
        raise ValidationError("A chart has chart_type, categories, series and the options " + ", ".join(sorted(OPTIONS - {"chart_type", "categories", "series"})) + ".")
    kind = payload.get("chart_type", "column")
    if kind not in TYPES:
        raise ValidationError("Choose a chart type: " + ", ".join(TYPES) + ".")
    series, categories = payload.get("series"), payload.get("categories", [])
    if not isinstance(series, list) or not 1 <= len(series) <= MAX_SERIES:
        raise ValidationError(f"A chart takes 1 to {MAX_SERIES} series.")
    if not isinstance(categories, list) or len(categories) > MAX_CATEGORIES or any(not isinstance(c, str) or len(c) > 200 for c in categories):
        raise ValidationError(f"Categories are up to {MAX_CATEGORIES} labels of at most 200 characters.")
    for item in series:
        if not isinstance(item, dict) or set(item) - SERIES_KEYS:
            raise ValidationError("A series has a name and values (scatter charts: points).")
        if "name" in item and (not isinstance(item["name"], str) or len(item["name"]) > 200):
            raise ValidationError("A series name is text of at most 200 characters.")
        values = item.get("values", [])
        if not isinstance(values, list) or len(values) > MAX_CATEGORIES:
            raise ValidationError("Series values are a list of numbers.")
        for v in values:
            finite(v, "chart value")
        if "points" in item:
            pts = item["points"]
            if not isinstance(pts, list) or len(pts) > MAX_POINTS or any(not isinstance(p, list) or len(p) != 2 for p in pts):
                raise ValidationError(f"Scatter points are up to {MAX_POINTS} pairs of numbers.")
            for x, y in pts:
                finite(x, "scatter x"), finite(y, "scatter y")
        if "color" in item and (not isinstance(item["color"], str) or len(item["color"]) != 7 or not item["color"].startswith("#")
                                or any(c not in "0123456789abcdefABCDEF" for c in item["color"][1:])):
            raise ValidationError("A series colour is #RRGGBB.")
    if kind == "scatter":
        if not all(item.get("points") or item.get("values") for item in series):
            raise ValidationError("A scatter series needs points.")
    else:
        if not any(item.get("values") for item in series):
            raise ValidationError("Add values to at least one series.")
        if len(categories) < max(len(item.get("values", [])) for item in series):
            # more values than labels is common while typing; the labels are numbered then, so it is not an error
            pass
    if kind in ("pie", "donut"):
        values = series[0].get("values", [])
        if any(v < 0 for v in values) or not sum(values) > 0:
            raise ValidationError("A pie or donut chart needs values of zero or more that add up to more than zero.")
    if kind == "radar" and len(_cats(payload)) < 3:
        raise ValidationError("A radar chart needs at least three categories.")
    if payload.get("grouping", "grouped") not in GROUPINGS:
        raise ValidationError("Grouping is grouped, stacked or percent.")
    if payload.get("legend", "auto") not in LEGENDS:
        raise ValidationError("Legend is auto, bottom, top, right or none.")
    for key in ("labels", "smooth"):
        if key in payload and not isinstance(payload[key], bool):
            raise ValidationError(f"{key} is true or false.")
    if "title" in payload and (not isinstance(payload["title"], str) or len(payload["title"]) > 200):
        raise ValidationError("The title is text of at most 200 characters.")
    if "hole" in payload:
        finite(payload["hole"], "donut hole", minimum=.1, maximum=.9)
    nf = payload.get("number_format", {})
    if not isinstance(nf, dict) or set(nf) - {"decimals", "prefix", "suffix", "percent"}:
        raise ValidationError("number_format has decimals, prefix, suffix and percent.")
    if "decimals" in nf and (type(nf["decimals"]) is not int or not 0 <= nf["decimals"] <= 6):
        raise ValidationError("Decimals is a whole number from 0 to 6.")
    for key in ("prefix", "suffix"):
        if key in nf and (not isinstance(nf[key], str) or len(nf[key]) > 12):
            raise ValidationError(f"{key} is up to 12 characters.")
    if "percent" in nf and not isinstance(nf["percent"], bool):
        raise ValidationError("percent is true or false.")
    axes = payload.get("axes", {})
    if not isinstance(axes, dict) or set(axes) - {"x_title", "y_title", "y_min", "y_max", "grid"}:
        raise ValidationError("axes has x_title, y_title, y_min, y_max and grid.")
    for key in ("x_title", "y_title"):
        if key in axes and (not isinstance(axes[key], str) or len(axes[key]) > 120):
            raise ValidationError(f"{key} is text of at most 120 characters.")
    for key in ("y_min", "y_max"):
        if key in axes:
            finite(axes[key], key)
    if "y_min" in axes and "y_max" in axes and axes["y_min"] >= axes["y_max"]:
        raise ValidationError("The axis maximum must be above its minimum.")
    if "grid" in axes and not isinstance(axes["grid"], bool):
        raise ValidationError("grid is true or false.")
    if "data_source" in payload:
        src = payload["data_source"]
        if not isinstance(src, dict) or set(src) - {"name", "format", "imported_at", "digest", "rows"} or not isinstance(src.get("name", ""), str):
            raise ValidationError("data_source records where the numbers came from: name, format, imported_at, digest, rows.")
    if "alt_summary" in payload and (not isinstance(payload["alt_summary"], str) or len(payload["alt_summary"]) > 1000):
        raise ValidationError("The summary is text of at most 1000 characters.")


def _cats(payload):
    series = payload["series"]
    count = max([len(s.get("values", [])) for s in series] + [len(payload.get("categories", []))])
    given = list(payload.get("categories", []))
    return given + [str(i + 1) for i in range(len(given), count)]


def _name(item, i):
    return item.get("name") or f"Series {i + 1}"


def _color(item, i):
    return item.get("color") or d.colour(i)


def fmt(value, nf=None, base=None):
    nf = nf or {}
    v = value * 100 if nf.get("percent") else value
    decimals = nf.get("decimals")
    if decimals is None:
        decimals = 0 if float(v).is_integer() or abs(v) >= 1000 else (1 if abs(v) >= 10 else 2)
        if base is not None:
            decimals = base
    out = f"{v:,.{decimals}f}"
    return nf.get("prefix", "") + out + ("%" if nf.get("percent") else "") + nf.get("suffix", "")


def nice(low, high, want=5):
    """Round axis limits and a step that gives about `want` ticks."""
    if high == low:
        high = low + 1
    span = high - low
    raw = span / max(1, want)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start, end = math.floor(low / step + 1e-9) * step, math.ceil(high / step - 1e-9) * step
    ticks, v = [], start
    while v <= end + step * 1e-6 and len(ticks) < 40:
        ticks.append(round(v, 10))
        v += step
    return ticks


def table(payload):
    """The chart's numbers as rows: header, then one row per series (scatter: one row per point)."""
    kind = payload.get("chart_type", "column")
    nf = payload.get("number_format")
    if kind == "scatter":
        rows = [["Series", "X", "Y"]]
        for i, s in enumerate(payload["series"]):
            pts = s.get("points") or [[k, v] for k, v in enumerate(s.get("values", []))]
            rows += [[_name(s, i), fmt(x, nf), fmt(y, nf)] for x, y in pts]
        return rows
    cats = _cats(payload)
    rows = [["", *cats]]
    for i, s in enumerate(payload["series"]):
        values = s.get("values", [])
        rows.append([_name(s, i), *[fmt(values[k], nf) if k < len(values) else "" for k in range(len(cats))]])
    return rows


def summary(payload):
    if payload.get("alt_summary"):
        return payload["alt_summary"]
    kind = payload.get("chart_type", "column")
    names = ", ".join(_name(s, i) for i, s in enumerate(payload["series"]))
    cats = _cats(payload) if kind != "scatter" else []
    title = payload.get("title")
    return ((title + ". ") if title else "") + f"{kind.capitalize()} chart of {names}" + (f" across {len(cats)} categories ({', '.join(cats[:6])}{'…' if len(cats) > 6 else ''})" if cats else "") + "."


# ------------------------------------------------------------------ layout
def layout(payload, width, height):
    validate(payload)
    w, h = max(40.0, float(width)), max(30.0, float(height))
    kind = payload.get("chart_type", "column")
    items = []
    top, bottom, left, right = 6.0, 6.0, 6.0, 6.0
    if payload.get("title"):
        items.append(d.text(w / 2, 20, d.clip(payload["title"], 15, w - 20), 15, "middle", weight=700))
        top = 32
    entries = _legend_entries(payload)
    where = payload.get("legend", "auto")
    if where == "auto":
        where = "none" if (len(entries) < 2 and kind not in ("pie", "donut")) else ("right" if w > 560 and kind in ("pie", "donut") else "bottom")
    if kind == "heatmap" and where != "none":
        where = "bottom"
    if where != "none" and entries:
        if where == "right":
            room = min(w * .3, max(d.width_of(n, 12) for n, _ in entries) + 30)
            items += _legend_column(entries, w - room - 4, top + 4, room)
            right = room + 14
        else:
            rows_used, legend = _legend_row(entries, w, 12)
            ly = (h - 4 - rows_used * 18) if where == "bottom" else top
            items += [_shift(i, 0, ly) for i in legend]
            if where == "bottom":
                bottom += rows_used * 18 + 4
            else:
                top += rows_used * 18 + 4
    frame = (left, top, w - right, h - bottom)
    painter = {"column": _cartesian, "bar": _cartesian, "line": _cartesian, "area": _cartesian, "pie": _pie, "donut": _pie,
               "scatter": _scatter, "radar": _radar, "heatmap": _heatmap}[kind]
    items += painter(payload, frame)
    return {"items": items, "rows": table(payload), "summary": summary(payload)}


def _shift(item, dx, dy):
    out = dict(item)
    if out["t"] in ("rect", "text"):
        out["x"] = round(out["x"] + dx, 2)
        out["y"] = round(out["y"] + dy, 2)
    elif out["t"] == "circle":
        out["cx"] = round(out["cx"] + dx, 2)
        out["cy"] = round(out["cy"] + dy, 2)
    return out


def _legend_entries(payload):
    kind = payload.get("chart_type", "column")
    if kind in ("pie", "donut"):
        return [(c, d.colour(i)) for i, c in enumerate(_cats(payload))]
    if kind == "heatmap":
        return []
    return [(_name(s, i), _color(s, i)) for i, s in enumerate(payload["series"])]


def _legend_row(entries, width, size):
    """Swatches and names in rows that wrap at the chart's width, centred."""
    rows, current, used = [], [], 0
    for name, color in entries:
        label = d.clip(name, size, width * .45)
        span = d.width_of(label, size) + 26
        if current and used + span > width - 12:
            rows.append(current)
            current, used = [], 0
        current.append((label, color, span))
        used += span
    rows.append(current)
    items = []
    for r, row in enumerate(rows):
        x = (width - sum(s for _, _, s in row)) / 2
        for label, color, span in row:
            items.append(d.rect(x, r * 18 + 3, 11, 11, color, r=2))
            items.append(d.text(x + 16, r * 18 + 13, label, size, fill=d.MUTED))
            x += span
    return len(rows), items


def _legend_column(entries, x, y, room):
    items = []
    for i, (name, color) in enumerate(entries[:24]):
        items.append(d.rect(x, y + i * 18 + 3, 11, 11, color, r=2))
        items.append(d.text(x + 16, y + i * 18 + 13, d.clip(name, 12, room - 18), 12, fill=d.MUTED))
    return items


def _axis_titles(payload, items, plot, vertical_title, horizontal_title):
    x0, y0, x1, y1 = plot
    if horizontal_title:
        items.append(d.text((x0 + x1) / 2, y1 + 34, d.clip(horizontal_title, 12, x1 - x0), 12, "middle", d.MUTED))
    if vertical_title:
        items.append(d.text(x0 - 46, (y0 + y1) / 2, d.clip(vertical_title, 12, y1 - y0), 12, "middle", d.MUTED, rotate=-90))


def _cartesian(payload, frame):
    kind = payload.get("chart_type", "column")
    nf, axes = payload.get("number_format"), payload.get("axes", {})
    horizontal = kind == "bar"
    cats, series = _cats(payload), payload["series"]
    n, m = len(cats), len(series)
    grouping = payload.get("grouping", "grouped")
    if kind in ("line", "area") and grouping == "grouped":
        stacked = False
    else:
        stacked = grouping in ("stacked", "percent")
    values = [[(s.get("values", [])[k] if k < len(s.get("values", [])) else 0.0) for k in range(n)] for s in series]
    if grouping == "percent":
        for k in range(n):
            total = sum(abs(values[i][k]) for i in range(m)) or 1
            for i in range(m):
                values[i][k] = values[i][k] / total * 100
    if stacked and (kind in ("column", "bar", "area")):
        low = min([0.0] + [sum(min(0, values[i][k]) for i in range(m)) for k in range(n)])
        high = max([0.0] + [sum(max(0, values[i][k]) for i in range(m)) for k in range(n)])
    else:
        flat = [v for row in values for v in row] or [0.0]
        low, high = min(flat), max(flat)
        if kind in ("column", "bar", "area"):
            low, high = min(0.0, low), max(0.0, high)
    low = axes.get("y_min", low)
    high = axes.get("y_max", high)
    ticks = nice(low, high)
    if "y_min" not in axes:
        low = ticks[0]
    if "y_max" not in axes:
        high = ticks[-1]
    if high <= low:
        high = low + 1
    shown = [t for t in ticks if low - 1e-9 <= t <= high + 1e-9]
    pf = {"percent": False, **{k: v for k, v in (nf or {}).items() if k != "percent"}}
    pct = grouping == "percent"
    label = lambda v: (fmt(v, {**(nf or {}), "percent": False, "suffix": (nf or {}).get("suffix", "") + ("%" if pct else "")}))
    size = 11
    widest = max([d.width_of(label(t), size) for t in shown] + [10])
    x0, y0, x1, y1 = frame
    gap_left = widest + 10 + (16 if axes.get("y_title") else 0)
    gap_bottom = 22 + (16 if axes.get("y_title" if horizontal else "x_title") else 0)
    if horizontal:
        gap_left = max(d.width_of(c, size) for c in cats) if cats else 20
        gap_left = min(gap_left, (x1 - x0) * .3) + 10 + (16 if axes.get("y_title") else 0)
    wrapped = None
    if not horizontal and cats:                                   # long category names: break them over lines before turning or cutting them
        room_each = (x1 - 10 - (x0 + gap_left)) / max(n, 1) - 6
        tries = [d.wrap(c, size, room_each, 3) for c in cats]
        clean = all(" ".join(lines) == " ".join(str(c).split()) and all(d.width_of(l, size) <= room_each for l in lines) for c, lines in zip(cats, tries))
        if clean and room_each > 20 and any(len(lines) > 1 for lines in tries):
            wrapped = tries
            gap_bottom += (max(len(lines) for lines in tries) - 1) * (size + 2)
    plot = (x0 + gap_left, y0 + 8, x1 - 10, y1 - gap_bottom)
    px0, py0, px1, py1 = plot
    pw, ph = max(10.0, px1 - px0), max(10.0, py1 - py0)
    items = []
    show_grid = axes.get("grid", True)

    def along(v):                # value → position on the value axis
        t = (v - low) / (high - low)
        return (px0 + t * pw) if horizontal else (py1 - t * ph)

    for t in shown:
        pos = along(t)
        if show_grid:
            items.append(d.line(pos, py0, pos, py1) if horizontal else d.line(px0, pos, px1, pos))
        items.append(d.text(pos, py1 + 15, label(t), size, "middle", d.MUTED) if horizontal else d.text(px0 - 6, pos + 4, label(t), size, "end", d.MUTED))
    zero = along(0) if low <= 0 <= high else along(low)
    items.append(d.line(zero, py0, zero, py1, "#8a949c", 1.2) if horizontal else d.line(px0, zero, px1, zero, "#8a949c", 1.2))
    band = (ph if horizontal else pw) / max(n, 1)
    for k, c in enumerate(cats):                                  # category labels
        centre = (py0 + band * (k + .5)) if horizontal else (px0 + band * (k + .5))
        if horizontal:
            items.append(d.text(px0 - 6, centre + 4, d.clip(c, size, gap_left - 14), size, "end", d.MUTED))
        else:
            room = band - 4
            if wrapped:
                for line_no, line in enumerate(wrapped[k]):
                    items.append(d.text(centre, py1 + 15 + line_no * (size + 2), line, size, "middle", d.MUTED))
            elif d.width_of(c, size) <= room:
                items.append(d.text(centre, py1 + 15, c, size, "middle", d.MUTED))
            elif room > 14 and n <= 24:
                items.append(d.text(centre, py1 + 12, d.clip(c, size, 60), size, "end", d.MUTED, rotate=-35))
            elif k % max(1, math.ceil(d.width_of(c, size) / max(room, 1))) == 0:
                items.append(d.text(centre, py1 + 15, d.clip(c, size, 80), size, "middle", d.MUTED))
    if horizontal:
        if axes.get("y_title"):
            items.append(d.text((px0 + px1) / 2, py1 + 34, axes["y_title"], 12, "middle", d.MUTED))
        if axes.get("x_title"):
            items.append(d.text(px0 - gap_left + 8, (py0 + py1) / 2, d.clip(axes["x_title"], 12, ph), 12, "middle", d.MUTED, rotate=-90))
    else:
        _axis_titles(payload, items, plot, axes.get("y_title"), axes.get("x_title"))
    labels = payload.get("labels", False)

    def put(value, a, b, color, at_end):
        if not labels:
            return
        s = label(value)
        if horizontal:
            items.append(d.text(max(a, b) + 4 if value >= 0 else min(a, b) - 4, at_end + 4, s, 10, "start" if value >= 0 else "end", d.INK))
        else:
            items.append(d.text(at_end, (min(a, b) - 4) if value >= 0 else (max(a, b) + 12), s, 10, "middle", d.INK))

    if kind in ("column", "bar"):
        for k in range(n):
            if stacked:
                pos_sum = neg_sum = 0.0
                width = band * .62
                for i in range(m):
                    v = values[i][k]
                    base = pos_sum if v >= 0 else neg_sum
                    a, b = along(base), along(base + v)
                    if v >= 0: pos_sum += v
                    else: neg_sum += v
                    if horizontal:
                        items.append(d.rect(min(a, b), py0 + band * k + (band - width) / 2, abs(b - a), width, _color(series[i], i), ident=f"{i}:{k}"))
                    else:
                        items.append(d.rect(px0 + band * k + (band - width) / 2, min(a, b), width, abs(b - a), _color(series[i], i), ident=f"{i}:{k}"))
                    if labels and abs(b - a) > 14 and v:
                        mid = (a + b) / 2
                        items.append(d.text(mid, py0 + band * (k + .5) + 4, label(v), 10, "middle", d.on(_color(series[i], i))) if horizontal else
                                     d.text(px0 + band * (k + .5), mid + 4, label(v), 10, "middle", d.on(_color(series[i], i))))
            else:
                group = band * .78
                width = group / m
                for i in range(m):
                    v = values[i][k]
                    a, b = along(0 if low <= 0 <= high else low), along(v)
                    offset = (band - group) / 2 + width * i
                    if horizontal:
                        items.append(d.rect(min(a, b), py0 + band * k + offset, abs(b - a), width * .9, _color(series[i], i), ident=f"{i}:{k}"))
                        put(v, a, b, None, py0 + band * k + offset + width * .45)
                    else:
                        items.append(d.rect(px0 + band * k + offset, min(a, b), width * .9, abs(b - a), _color(series[i], i), ident=f"{i}:{k}"))
                        put(v, a, b, None, px0 + band * k + offset + width * .45)
        return items
    # line and area
    xs = [px0 + band * (k + .5) for k in range(n)]
    baseline = zero
    cumulative = [0.0] * n
    for i in range(m):
        ys, lows = [], []
        for k in range(n):
            v = values[i][k]
            if stacked and kind == "area":
                lows.append(along(cumulative[k]))
                cumulative[k] += v
                ys.append(along(cumulative[k]))
            else:
                ys.append(along(v))
        pts = list(zip(xs, ys))
        if not pts:
            continue
        color = _color(series[i], i)
        curve = _smooth(pts, py0, py1) if payload.get("smooth") and len(pts) > 2 else "M" + " L".join(f"{x:.2f} {y:.2f}" for x, y in pts)
        if kind == "area":
            back = list(zip(xs, lows if stacked else [baseline] * n))
            closed = curve + " L" + " L".join(f"{x:.2f} {y:.2f}" for x, y in reversed(back)) + " Z"
            items.append(d.path(closed, fill=color, op=.35, ident=f"area:{i}"))
        items.append(d.path(curve, stroke=color, sw=2.5, ident=f"line:{i}"))
        for k, (x, y) in enumerate(pts):
            items.append(d.circle(x, y, 3.5, "#ffffff", color, 2))
            if labels:
                items.append(d.text(x, y - 8, label(values[i][k]), 10, "middle", d.INK))
    return items


def _smooth(pts, top, bottom):
    """A smooth curve through the points (Catmull-Rom turned into cubic segments)."""
    d_ = f"M{pts[0][0]:.2f} {pts[0][1]:.2f}"
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = pts[max(0, i - 1)], pts[i], pts[i + 1], pts[min(len(pts) - 1, i + 2)]
        keep = lambda y: min(bottom, max(top, y))                    # the curve never swings past the plot
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, keep(p1[1] + (p2[1] - p0[1]) / 6))
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, keep(p2[1] - (p3[1] - p1[1]) / 6))
        d_ += f" C{c1[0]:.2f} {c1[1]:.2f} {c2[0]:.2f} {c2[1]:.2f} {p2[0]:.2f} {p2[1]:.2f}"
    return d_


def _pie(payload, frame):
    x0, y0, x1, y1 = frame
    values = payload["series"][0].get("values", [])
    cats = _cats(payload)
    total = sum(values)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = max(10.0, min(x1 - x0, y1 - y0) / 2 - 8)
    hole = payload.get("hole", .55) if payload.get("chart_type") == "donut" else 0
    nf = payload.get("number_format")
    items, angle = [], -math.pi / 2
    labels = payload.get("labels", True)
    for k, v in enumerate(values):
        if v <= 0:
            continue
        sweep = v / total * 2 * math.pi
        a0, a1 = angle, angle + sweep
        color = d.colour(k)
        big = 1 if sweep > math.pi else 0
        if sweep >= 2 * math.pi - 1e-6:
            outer = f"M{cx - r:.2f} {cy:.2f} A{r:.2f} {r:.2f} 0 1 1 {cx + r:.2f} {cy:.2f} A{r:.2f} {r:.2f} 0 1 1 {cx - r:.2f} {cy:.2f} Z"
            inner = f" M{cx - r * hole:.2f} {cy:.2f} A{r * hole:.2f} {r * hole:.2f} 0 1 0 {cx + r * hole:.2f} {cy:.2f} A{r * hole:.2f} {r * hole:.2f} 0 1 0 {cx - r * hole:.2f} {cy:.2f} Z" if hole else ""
            dpath = outer + inner
        else:
            p = lambda rad, a: (cx + rad * math.cos(a), cy + rad * math.sin(a))
            ax, ay = p(r, a0)
            bx, by = p(r, a1)
            if hole:
                cxx, cyy = p(r * hole, a1)
                dxx, dyy = p(r * hole, a0)
                dpath = (f"M{ax:.2f} {ay:.2f} A{r:.2f} {r:.2f} 0 {big} 1 {bx:.2f} {by:.2f} L{cxx:.2f} {cyy:.2f} "
                         f"A{r * hole:.2f} {r * hole:.2f} 0 {big} 0 {dxx:.2f} {dyy:.2f} Z")
            else:
                dpath = f"M{cx:.2f} {cy:.2f} L{ax:.2f} {ay:.2f} A{r:.2f} {r:.2f} 0 {big} 1 {bx:.2f} {by:.2f} Z"
        items.append(d.path(dpath, fill=color, stroke="#ffffff", sw=2, ident=f"slice:{k}"))
        if labels and sweep > .22:
            mid = (a0 + a1) / 2
            rad = r * (1 + hole) / 2 if hole else r * .62
            text_ = f"{v / total * 100:.0f}%" if not nf else fmt(v, nf)
            items.append(d.text(cx + rad * math.cos(mid), cy + rad * math.sin(mid) + 4, text_, 12, "middle", d.on(color), 700))
        angle = a1
    return items


def _scatter(payload, frame):
    nf, axes = payload.get("number_format"), payload.get("axes", {})
    series = payload["series"]
    sets = [s.get("points") or [[k, v] for k, v in enumerate(s.get("values", []))] for s in series]
    xs = [p[0] for pts in sets for p in pts]
    ys = [p[1] for pts in sets for p in pts]
    xt, yt = nice(min(xs), max(xs)), nice(axes.get("y_min", min(ys)), axes.get("y_max", max(ys)))
    xlo, xhi, ylo, yhi = xt[0], xt[-1], yt[0], yt[-1]
    x0, y0, x1, y1 = frame
    wide = max(d.width_of(fmt(t, nf), 11) for t in yt) + 10
    px0, py0, px1, py1 = x0 + wide + (16 if axes.get("y_title") else 0), y0 + 8, x1 - 12, y1 - 22 - (16 if axes.get("x_title") else 0)
    items = []
    ax = lambda v: px0 + (v - xlo) / (xhi - xlo) * (px1 - px0)
    ay = lambda v: py1 - (v - ylo) / (yhi - ylo) * (py1 - py0)
    for t in yt:
        items += [d.line(px0, ay(t), px1, ay(t)), d.text(px0 - 6, ay(t) + 4, fmt(t, nf), 11, "end", d.MUTED)]
    for t in xt:
        items += [d.line(ax(t), py0, ax(t), py1), d.text(ax(t), py1 + 15, fmt(t, nf), 11, "middle", d.MUTED)]
    items += [d.line(px0, py1, px1, py1, "#8a949c", 1.2), d.line(px0, py0, px0, py1, "#8a949c", 1.2)]
    _axis_titles(payload, items, (px0, py0, px1, py1), axes.get("y_title"), axes.get("x_title"))
    for i, pts in enumerate(sets):
        color = _color(series[i], i)
        for k, (x, y) in enumerate(pts):
            items.append(d.circle(ax(x), ay(y), 4.5, color, "#ffffff", 1.2))
    return items


def _radar(payload, frame):
    x0, y0, x1, y1 = frame
    cats, series = _cats(payload), payload["series"]
    n = len(cats)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = max(10.0, min(x1 - x0, y1 - y0) / 2 - 26)
    top = max([v for s in series for v in s.get("values", [])] + [1e-9])
    ticks = nice(0, top, 4)
    top = ticks[-1]
    nf = payload.get("number_format")
    items = []
    point = lambda k, frac: (cx + r * frac * math.sin(2 * math.pi * k / n), cy - r * frac * math.cos(2 * math.pi * k / n))
    for t in ticks[1:]:
        items.append(d.polyline([point(k, t / top) for k in range(n)], close=True, stroke=d.GRID, sw=1))
        items.append(d.text(cx + 3, cy - r * t / top - 2, fmt(t, nf), 9, "start", d.MUTED))
    for k in range(n):
        x, y = point(k, 1)
        items.append(d.line(cx, cy, x, y))
        lx, ly = point(k, 1.12)
        anchor = "middle" if abs(lx - cx) < 6 else ("start" if lx > cx else "end")
        items.append(d.text(lx, ly + 4, d.clip(cats[k], 11, 90), 11, anchor, d.MUTED))
    for i, s in enumerate(series):
        vals = [(s.get("values", [])[k] if k < len(s.get("values", [])) else 0) for k in range(n)]
        pts = [point(k, max(0, v) / top) for k, v in enumerate(vals)]
        color = _color(s, i)
        items.append(d.polyline(pts, close=True, fill=color, stroke=color, sw=2.2, op=.22, ident=f"radar:{i}"))
        items += [d.circle(x, y, 3, color, "#ffffff", 1) for x, y in pts]
    return items


def _mix(a, b, t):
    pa = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    pb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb))


def _heatmap(payload, frame):
    x0, y0, x1, y1 = frame
    cats, series = _cats(payload), payload["series"]
    flat = [v for s in series for v in s.get("values", [])] or [0]
    low, high = min(flat), max(flat)
    nf = payload.get("number_format")
    rows = len(series)
    label_w = min((x1 - x0) * .3, max(d.width_of(_name(s, i), 11) for i, s in enumerate(series)) + 8)
    head = 20
    cw, ch = (x1 - x0 - label_w) / max(len(cats), 1), (y1 - y0 - head - 22) / max(rows, 1)
    items = []
    for k, c in enumerate(cats):
        items.append(d.text(x0 + label_w + cw * (k + .5), y0 + 13, d.clip(c, 11, cw - 2), 11, "middle", d.MUTED))
    for i, s in enumerate(series):
        items.append(d.text(x0 + label_w - 6, y0 + head + ch * (i + .5) + 4, d.clip(_name(s, i), 11, label_w - 8), 11, "end", d.MUTED))
        for k in range(len(cats)):
            v = s.get("values", [])[k] if k < len(s.get("values", [])) else None
            if v is None:
                continue
            t = 0 if high == low else (v - low) / (high - low)
            base = d.colour(0)
            fill = _mix(_mix(base, "#ffffff", .88), _mix(base, "#000000", .55), t)
            items.append(d.rect(x0 + label_w + cw * k + 1, y0 + head + ch * i + 1, cw - 2, ch - 2, fill, r=2, ident=f"{i}:{k}"))
            if payload.get("labels", True) and cw > 26 and ch > 16:
                items.append(d.text(x0 + label_w + cw * (k + .5), y0 + head + ch * (i + .5) + 4, fmt(v, nf), 11, "middle", d.on(fill)))
    # a scale from the lowest to the highest value
    bx, by = x0 + label_w, y1 - 14
    steps = 5
    for j in range(steps):
        items.append(d.rect(bx + j * 22, by, 22, 10, _mix(_mix(d.colour(0), "#ffffff", .88), _mix(d.colour(0), "#000000", .55), j / (steps - 1))))
    items.append(d.text(bx - 4, by + 9, fmt(low, nf), 10, "end", d.MUTED))
    items.append(d.text(bx + steps * 22 + 4, by + 9, fmt(high, nf), 10, "start", d.MUTED))
    return items

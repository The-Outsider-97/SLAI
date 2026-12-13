"""One source/destination evaluation contract for timelines, shows, scrubbing and export."""

import json
import re
from functools import lru_cache
from hashlib import sha256
from math import cos, radians, sin, tan

from .spt_interpolation import interpolate, mix_color, morph, outline_path, simple, topology
from .spt_morph_geometry import Incompatible, intermediate, outlines, plan
from .utils.spt_errors import ValidationError

_CLEAR = "#00000000"


def _number(value, default):
    return value if type(value) in (float, int) and abs(value) <= 1e9 else default


def _color(value, default):
    if not isinstance(value, str) or not re.fullmatch(
        r"#(?:[\da-fA-F]{3,4}|[\da-fA-F]{6}|[\da-fA-F]{8})", value
    ):
        return default
    return value if len(value) > 5 else "#" + "".join(x * 2 for x in value[1:])


def _paint(c):
    s, p = c["style"], c["payload"]
    if c["kind"] == "text":
        return _color(s.get("color"), "#172c25"), _CLEAR, 0
    g = c.get("geometry") or p.get("geometry", {})
    line = g.get("closed") is False or c["kind"] == "sdrw"
    style = {}
    if c["kind"] == "sdrw":
        style.update(p.get("view", {}).get("paint", {}))
        style["stroke_width"] = _number(style.get("stroke_width"), 0) * c["bounds"]["width"]
    style.update(s)
    return (
        _color(style.get("fill"), _CLEAR if line else "#427865"),
        _color(style.get("stroke"), "#26394a" if line else _CLEAR),
        max(0, _number(style.get("stroke_width"), 1)),
    )


def _key(c):
    p, s = c["payload"], c["style"]
    text = c["kind"] == "text"
    if c.get("morph", {}).get("d"):
        raise Incompatible("Interrupted outline uses an explicit fade.")
    payload = (
        {"paragraphs": p.get("paragraphs")}
        if text
        else {k: p[k] for k in ("geometry", "contours", "view", "shape") if k in p}
    )
    record = {
        "payload": payload,
        "geometry": c.get("geometry"),
        "kind": c["kind"],
        "style": s if text else {"corner_radius": s.get("corner_radius", 0)},
        "bounds": {k: c["bounds"][k] for k in ("width", "height")} if text or s.get("corner_radius") else {},
    }
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if len(raw) > 65536:
        raise Incompatible("Object exceeds the outline input budget.")
    return raw


@lru_cache(maxsize=128)
def _normalized(raw, n):
    return outlines(json.loads(raw), n)


@lru_cache(maxsize=96)
def _plan(a, b, raw):
    opts = json.loads(raw)
    n = opts.get("fidelity", 48)
    try:
        return plan(_normalized(a, n), _normalized(b, n), opts)
    except Incompatible as exc:
        return str(exc)


def signature(c):
    """Invalidate manual associations after a change of glyphs, contour ownership or vertex identity."""
    p = c["payload"]
    if c["kind"] == "text":
        data = [
            p.get("paragraphs"),
            {k: c["style"].get(k) for k in ("font_family", "bold", "font_weight", "italic")},
        ]
    elif c["kind"] in ("shape", "sdrw"):
        g = c.get("geometry") or p.get("geometry")
        if not g and c["kind"] == "sdrw":
            g = p.get("view", {}).get("outline")
        contours = [g, *(p.get("contours", []) if c["kind"] == "shape" else [])] if g else []
        data = [
            p.get("shape"),
            [
                (o.get("component"), o["closed"], [(v["id"], sorted(v)) for v in o["vertices"]])
                for o in contours
            ],
        ]
    else:
        data = c["kind"]
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:32]


def handles(c, n):
    """Expose the actual contour breakpoints, including arc fractions, to the correspondence editor."""
    try:
        return [
            [[round(p.real, 6), round(p.imag, 6), round(s, 8)] for p, s in zip(o.points, o.stops)]
            for o in _normalized(_key(c), n)
        ]
    except (Incompatible, ValidationError, TypeError, ValueError, ArithmeticError):
        return []


def _offset(box, transform, pivot):
    x = box["width"] * pivot[0] * transform["scale_x"]
    y = box["height"] * pivot[1] * transform["scale_y"]
    y += tan(radians(transform.get("skew_y", 0))) * x
    x += tan(radians(transform.get("skew_x", 0))) * y
    angle = radians(transform["rotation"])
    return (x * cos(angle) - y * sin(angle), x * sin(angle) + y * cos(angle))


def _position(a, b, u, options):
    box, transform = [
        {k: x + (b[key][k] - x) * u for k, x in a[key].items()} for key in ("bounds", "transform")
    ]
    transform["rotation"] = interpolate(
        {"property": "rotation", "direction": options.get("direction", "shortest")},
        {"value": a["transform"]["rotation"]},
        {"value": b["transform"]["rotation"]},
        u,
    )
    pivot = options.get("pivot", (0.5, 0.5))
    v = 1 - u
    start, end = [_offset(c["bounds"], c["transform"], pivot) for c in (a, b)]
    inside = _offset(box, transform, pivot)
    path = options.get("path", ())
    for i, key in enumerate(("x", "y")):
        box[key] += start[i] * v + end[i] * u - inside[i]
        if path:
            box[key] += 2 * v * u * path[i] if len(path) == 2 else 3 * v * u * (v * path[i] + u * path[i + 2])
    return box, transform


def faded(c, fraction, reason=None):
    item = {**c, "style": {**c["style"], "opacity": fraction * _number(c["style"].get("opacity"), 1)}}
    if reason:
        item["morph"] = {**c.get("morph", {}), "mode": "crossfade", "reason": reason}
    return item


def _compatible_curve(a, b, u, options):
    if (
        options.get("mode", "auto") != "auto"
        or options.get("geometry") == "preserve"
        or options.get("anchors")
    ):
        return None
    if any(c["kind"] not in ("shape", "sdrw") or c["payload"].get("contours") for c in (a, b)):
        return None
    left, right = [c.get("geometry") or c["payload"].get("geometry") for c in (a, b)]
    if (
        not left
        or not right
        or topology(left) != topology(right)
        or not any("cx" in v for v in left["vertices"])
    ):
        return None
    g = morph(left, right, u * u * (3 - 2 * u) if options.get("geometry") == "smooth" else u)
    return g if simple(g) else None


def evaluate_pair(a, b, u, options):
    if u <= 0:
        return [a]
    if u >= 1:
        return [b]
    v = 1 - u
    box, transform = _position(a, b, u, options)
    try:
        if (
            options.get("signature")
            and (options.get("anchors") or options.get("poses"))
            and options["signature"] != [signature(a), signature(b)]
        ):
            raise Incompatible("Stale anchors. Reset the guides after changing text or vertex identities.")
        raw = json.dumps(
            {
                k: options[k]
                for k in ("mode", "text", "geometry", "fidelity", "anchors", "poses")
                if k in options
            },
            sort_keys=True,
        )
        pairs = _plan(_key(a), _key(b), raw)
        if isinstance(pairs, str):
            raise Incompatible(pairs)
        paths = []
        w, h = box["width"], box["height"]
        exact = _compatible_curve(a, b, u, options)
        if exact:
            paths.append(outline_path(exact, w, h))
        for pair in [] if exact else pairs:
            points = intermediate(pair, u, options.get("geometry", "linear"))
            if points:
                paths.append(
                    "M"
                    + " ".join(f"{p.real*w:.3f},{p.imag*h:.3f}" for p in points)
                    + ("Z" if pair[1] else "")
                )
        if not paths:
            raise Incompatible("No visible contour at this progress.")
    except (
        Incompatible,
        ValidationError,
        TypeError,
        ValueError,
        ArithmeticError,
        IndexError,
        KeyError,
    ) as exc:
        reason = str(exc) if isinstance(exc, Incompatible) else "Outline or font layout is unsupported."
        return [faded(a, v, reason), faded(b, u, reason)]
    style = dict(a["style"])
    left, right = _paint(a), _paint(b)
    for i, key in enumerate(("fill", "stroke")):
        style[key] = mix_color(left[i], right[i], u, options.get("space", "oklab"))
    style["stroke_width"] = left[2] * v + right[2] * u
    for key, default in (
        ("opacity", 1),
        ("font_size", 24),
        ("font_weight", 400),
        ("letter_spacing", 0),
        ("line_spacing", 1.15),
        ("paragraph_spacing", 0),
        ("corner_radius", 0),
    ):
        if key in a["style"] or key in b["style"]:
            style[key] = _number(a["style"].get(key), default) * v + _number(b["style"].get(key), default) * u
    labels = [
        {"paragraphs": c["payload"]["paragraphs"], "style": c["style"], "opacity": amount}
        for c, amount in ((a, v), (b, u))
        if c["kind"] == "shape" and c["payload"].get("paragraphs")
    ]
    morph = {"mode": "geometry", "d": " ".join(paths)}
    if labels:
        morph.update(mode="hybrid", reason="Geometric outline with fading editable labels.", labels=labels)
    result = {
        **a,
        "bounds": box,
        "transform": transform,
        "style": style,
        "z_index": a["z_index"] * v + b["z_index"] * u,
        "morph": morph,
    }
    if "reveal" in a or "reveal" in b:
        result["reveal"] = [p * v + q * u for p, q in zip(a.get("reveal", [1, 1]), b.get("reveal", [1, 1]))]
    return [result]


def apply_morphs(commands, timeline, animated):
    """Consume only endpoints that have become live. A later cue cannot bypass an unfinished predecessor."""
    tracks = sorted(
        (t for t in timeline["tracks"] if t["property"] == "morph"), key=lambda t: t.get("order", 0)
    )
    originals = {c["id"]: c for c in commands}
    live = dict(originals)
    generated, waiting = [], set()
    for track in tracks:
        opts = track["morph"]
        a, b = track["target_id"], opts["to"]
        u = 0 if a in waiting else animated.get(a, {}).get("morph", 0)
        if u < 1:
            waiting.add(b)
        if u == 0:
            if not opts.get("show_before"):
                live.pop(b, None)
        elif u == 1:
            if not opts.get("keep_after"):
                live.pop(a, None)
        else:
            live.pop(a, None)
            live.pop(b, None)
            if a in originals and b in originals:
                generated.extend(evaluate_pair(originals[a], originals[b], u, opts))
            else:
                for eid, alpha in ((a, 1 - u), (b, u)):
                    if eid in originals:
                        generated.append(faded(originals[eid], alpha, "The other object is hidden."))
    return [*live.values(), *generated]

"""Native paint and effect styling: one validated definition read by every renderer.

Style keys (all optional, all part of the ordinary theme -> master -> layout -> slide -> object cascade):

fill_paint        a gradient or pattern. It replaces `fill` for the object that sets it; `fill` stays the plain colour.
                  {"type":"linear","angle":deg,"stops":[...]}   angle 0 = left to right, 90 = top to bottom
                  {"type":"radial","cx","cy","r","stops":[...]} centre and radius as shares of the box
                  {"type":"pattern","pattern":"stripes|dots|grid|checks","fore","back","size","angle"}
                  A stop is {"id","offset":0..1,"color","opacity"}; its id is what animation matches stops by.
fill_opacity, stroke_opacity   0..1, on top of any alpha in the colour itself
stroke_dash       solid | dash | dot | dashdot | longdash, or a list of up to 8 lengths
stroke_join       miter | round | bevel          stroke_cap   butt | round | square
shadow            {"x","y","blur","color","opacity","inset"}   glow  {"radius","color","opacity"}
reflection        {"opacity","gap","size"}                     blur  {"radius"}
adjust            {"brightness","contrast","saturation","grayscale"}   pictures only
mask              {"shape": ellipse | rounded | diamond | triangle | hexagon}   pictures only
blend             normal | multiply | screen | overlay | darken | lighten

Compositing order, the same in every renderer: the fill and stroke are painted with their own opacity (colour alpha x
fill_opacity / stroke_opacity); shadow, glow, blur and the inner shadow work on that painted shape; the reflection copies
the result; the object's `opacity` then fades the whole; `blend` mixes it with what is behind.

Lengths are slide units. The module has no state: renderers ask it for what to draw.
"""
from __future__ import annotations

import re
from copy import deepcopy
from math import cos, radians, sin

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

HEX = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})\Z")
TOKEN = re.compile(r"@[A-Za-z0-9_-]{1,40}\Z")
PATTERNS = ("stripes", "dots", "grid", "checks")
DASHES = {"solid": [], "dash": [4, 3], "dot": [1, 2], "dashdot": [4, 2, 1, 2], "longdash": [8, 3]}
JOINS, CAPS = ("miter", "round", "bevel"), ("butt", "round", "square")
MASKS = ("ellipse", "rounded", "diamond", "triangle", "hexagon")
BLENDS = ("normal", "multiply", "screen", "overlay", "darken", "lighten")
SHADOW = {"x": 0.0, "y": 4.0, "blur": 8.0, "color": "#000000", "opacity": 0.35, "inset": False}
GLOW = {"radius": 8.0, "color": "#ffd24a", "opacity": 0.6}
REFLECTION = {"opacity": 0.35, "gap": 2.0, "size": 0.5}
ADJUST = {"brightness": 0.0, "contrast": 0.0, "saturation": 0.0, "grayscale": 0.0}
# Animatable single values: property -> (style key, field). Their ranges live in spt_interpolation.RANGES.
EFFECT_PROPERTIES = {
    "shadow_x": ("shadow", "x"), "shadow_y": ("shadow", "y"), "shadow_blur": ("shadow", "blur"), "shadow_opacity": ("shadow", "opacity"),
    "glow_radius": ("glow", "radius"), "glow_opacity": ("glow", "opacity"),
    "reflection_opacity": ("reflection", "opacity"), "blur_radius": ("blur", "radius"),
    "adjust_brightness": ("adjust", "brightness"), "adjust_contrast": ("adjust", "contrast"),
    "adjust_saturation": ("adjust", "saturation"), "adjust_grayscale": ("adjust", "grayscale"),
}
PAINT_PROPERTIES = {"gradient_angle": "angle", "gradient_cx": "cx", "gradient_cy": "cy", "gradient_r": "r"}
RANGES = {"fill_opacity": (0, 1), "stroke_opacity": (0, 1), "gradient_angle": (-3600, 3600), "gradient_cx": (-1, 2),
          "gradient_cy": (-1, 2), "gradient_r": (0, 4), "shadow_x": (-500, 500), "shadow_y": (-500, 500), "shadow_blur": (0, 200),
          "shadow_opacity": (0, 1), "glow_radius": (0, 100), "glow_opacity": (0, 1), "reflection_opacity": (0, 1),
          "blur_radius": (0, 100), "adjust_brightness": (-1, 1), "adjust_contrast": (-1, 1), "adjust_saturation": (-1, 1),
          "adjust_grayscale": (0, 1)}
KEYS = ("fill_paint", "fill_opacity", "stroke_opacity", "stroke_dash", "stroke_join", "stroke_cap", "shadow", "glow",
        "reflection", "blur", "adjust", "mask", "blend")
MAX_STOPS = 16


def _color(value, label):
    if not isinstance(value, str) or not (HEX.match(value) or TOKEN.match(value)):
        raise ValidationError(f"{label} must be #RRGGBB, #RRGGBBAA or a theme colour such as @accent1")
    return value.lower() if value.startswith("#") else value


def _unit(value, label, low=0, high=1):
    return finite(value, label, minimum=low, maximum=high)


def _only(value, allowed, label):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValidationError(f"{label} has only: " + ", ".join(sorted(allowed)))


def check_paint(paint, *, label="gradient"):
    """A checked, normalised copy. Stops without an id get a stable one (s1, s2, …) so animation can match them."""
    if not isinstance(paint, dict) or paint.get("type") not in ("linear", "radial", "pattern"):
        raise ValidationError("a fill paint is a linear or radial gradient, or a pattern")
    kind = paint["type"]
    if kind == "pattern":
        _only(paint, {"type", "pattern", "fore", "back", "size", "angle"}, "a pattern")
        if paint.get("pattern") not in PATTERNS:
            raise ValidationError("pattern is one of " + ", ".join(PATTERNS))
        return {"type": "pattern", "pattern": paint["pattern"], "fore": _color(paint.get("fore", "#1f2937"), "pattern colour"),
                "back": _color(paint.get("back", "#ffffff"), "pattern background"),
                "size": _unit(paint.get("size", 12), "pattern size", 2, 200), "angle": _unit(paint.get("angle", 45), "pattern angle", -360, 360)}
    _only(paint, {"type", "angle", "cx", "cy", "r", "stops"}, label)
    stops = paint.get("stops")
    if not isinstance(stops, list) or not 2 <= len(stops) <= MAX_STOPS:
        raise ValidationError(f"a {label} has 2 to {MAX_STOPS} colour stops")
    out, seen, last = [], set(), 0.0
    for number, stop in enumerate(stops, 1):
        _only(stop, {"id", "offset", "color", "opacity"}, "a colour stop")
        ident = stop.get("id") or f"s{number}"
        if not isinstance(ident, str) or not re.fullmatch(r"[\w.-]{1,40}", ident) or ident in seen:
            raise ValidationError("colour stops need unique short ids")
        seen.add(ident)
        offset = _unit(stop.get("offset"), "stop position")
        if offset < last - 1e-9:
            raise ValidationError("colour stops must run from the start to the end")
        last = offset
        item = {"id": ident, "offset": offset, "color": _color(stop.get("color"), "stop colour")}
        if "opacity" in stop:
            item["opacity"] = _unit(stop["opacity"], "stop opacity")
        out.append(item)
    if kind == "linear":
        return {"type": "linear", "angle": _unit(paint.get("angle", 90), "gradient angle", -3600, 3600), "stops": out}
    return {"type": "radial", "cx": _unit(paint.get("cx", .5), "gradient centre", -1, 2), "cy": _unit(paint.get("cy", .5), "gradient centre", -1, 2),
            "r": _unit(paint.get("r", .5), "gradient radius", 0, 4), "stops": out}


def check_style(style):
    """Validate the paint and effect keys of one style object; return it with stop ids filled in. Other keys are untouched."""
    if not isinstance(style, dict):
        return style
    out = dict(style)
    inherit = {k for k, v in out.items() if v == {"$inherit": True}}      # "drop what a higher level set": nothing to check
    if "fill_paint" in out and "fill_paint" not in inherit:
        out["fill_paint"] = check_paint(out["fill_paint"])
    for key in ("fill_opacity", "stroke_opacity"):
        if key in out:
            _unit(out[key], key.replace("_", " "))
    if "stroke_dash" in out:
        dash = out["stroke_dash"]
        if isinstance(dash, list):
            if not 1 <= len(dash) <= 8:
                raise ValidationError("a dash pattern has 1 to 8 lengths")
            [finite(v, "dash length", minimum=0, maximum=1000) for v in dash]
        elif dash not in DASHES:
            raise ValidationError("stroke dash is one of " + ", ".join(DASHES) + " or a list of lengths")
    for key, choices in (("stroke_join", JOINS), ("stroke_cap", CAPS), ("blend", BLENDS)):
        if key in out and out[key] not in choices:
            raise ValidationError(f"{key.replace('_', ' ')} is one of " + ", ".join(choices))
    for key, fields, low_high in (("shadow", SHADOW, {"x": (-500, 500), "y": (-500, 500), "blur": (0, 200), "opacity": (0, 1)}),
                                  ("glow", GLOW, {"radius": (0, 100), "opacity": (0, 1)}),
                                  ("reflection", REFLECTION, {"opacity": (0, 1), "gap": (0, 200), "size": (0.05, 1)}),
                                  ("blur", {"radius": 4.0}, {"radius": (0, 100)}),
                                  ("adjust", ADJUST, {"brightness": (-1, 1), "contrast": (-1, 1), "saturation": (-1, 1), "grayscale": (0, 1)})):
        if key not in out or key in inherit:
            continue
        _only(out[key], fields, key)
        value = dict(out[key])
        for field, (low, high) in low_high.items():
            if field in value:
                value[field] = _unit(value[field], f"{key} {field}", low, high)
        if "color" in value:
            value["color"] = _color(value["color"], f"{key} colour")
        if "inset" in value and type(value["inset"]) is not bool:
            raise ValidationError("shadow inset is true or false")
        out[key] = value
    if "mask" in out and "mask" not in inherit:
        _only(out["mask"], {"shape", "radius"}, "mask")
        if out["mask"].get("shape") not in MASKS:
            raise ValidationError("mask shape is one of " + ", ".join(MASKS))
        if "radius" in out["mask"]:
            _unit(out["mask"]["radius"], "mask radius", 0, .5)
    return out


# ------------------------------------------------------------------ cascade and compile-time helpers

def layer(base, over):
    """The cascade's paint rule: a level that sets `fill` or `fill_paint` replaces the inherited one, whichever kind it was."""
    if ("fill" in over or "fill_paint" in over) and "fill_paint" not in over:
        base.pop("fill_paint", None)
    if "fill_paint" in over and "fill" not in over:
        base.pop("fill", None)


def representative(paint):
    """The one colour a renderer without gradient support uses: the first stop, or the pattern's ink."""
    if not isinstance(paint, dict):
        return None
    if paint.get("type") == "pattern":
        return paint.get("fore")
    stops = paint.get("stops") or []
    return stops[0]["color"] if stops else None


def settle(paint):
    """A resolved paint with every field present. Levels of the cascade merge field by field, so a radial gradient set over
    an inherited linear one still carries the old angle; this keeps only what the type uses. None if nothing can be drawn."""
    try:
        if not isinstance(paint, dict):
            return None
        if paint.get("type") == "pattern":
            return check_paint({k: v for k, v in paint.items() if k in {"type", "pattern", "fore", "back", "size", "angle"}})
        keep = {"linear": {"type", "angle", "stops"}, "radial": {"type", "cx", "cy", "r", "stops"}}.get(paint.get("type"))
        return check_paint({k: v for k, v in paint.items() if k in keep}) if keep else None
    except ValidationError:
        return None


def finish(style):
    """Derived values for one drawn object. Never stored: `fill` is the plain colour any renderer can paint."""
    if "fill_paint" in style:
        paint = settle(style["fill_paint"])
        if paint is None:
            del style["fill_paint"]
        else:
            style["fill_paint"] = paint
            style["fill"] = representative(paint)
    return style


def animate(style, state):
    """Fold the animated paint and effect values into a resolved style (a copy: the document is never changed)."""
    for key in ("fill_opacity", "stroke_opacity"):
        if key in state:
            style[key] = state[key]
    if "paint" in state and isinstance(state["paint"], dict):
        style["fill_paint"] = deepcopy(state["paint"])
    if any(k in state for k in PAINT_PROPERTIES) and isinstance(style.get("fill_paint"), dict):
        style["fill_paint"] = paint = deepcopy(style["fill_paint"])
        for prop, field in PAINT_PROPERTIES.items():
            if prop in state and (field in paint or (field == "angle" and paint.get("type") == "linear")):
                paint[field] = state[prop]
    for prop, (key, field) in EFFECT_PROPERTIES.items():
        if prop in state:
            default = {"shadow": SHADOW, "glow": GLOW, "reflection": REFLECTION, "blur": {"radius": 0.0}, "adjust": ADJUST}[key]
            style[key] = {**default, **(style.get(key) or {}), field: state[prop]}
    return style


def mix(a, b, u):
    """Between two paints. Matching gradients (same type, same stop ids) blend stop by stop; anything else switches halfway,
    which is the documented discrete fallback. Both ends must already be valid."""
    from .spt_interpolation import mix_color
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return a if u < .5 else b
    if a.get("type") == b.get("type") == "pattern" and (a["pattern"], a["size"]) == (b["pattern"], b["size"]):
        return {**a, "fore": mix_color(a["fore"], b["fore"], u, "oklab"), "back": mix_color(a["back"], b["back"], u, "oklab"),
                "angle": a["angle"] + (b["angle"] - a["angle"]) * u}
    if a.get("type") in ("linear", "radial") and a.get("type") == b.get("type") and [s["id"] for s in a["stops"]] == [s["id"] for s in b["stops"]]:
        out = {"type": a["type"], "stops": []}
        for key in ("angle", "cx", "cy", "r"):
            if key in a:
                out[key] = a[key] + (b[key] - a[key]) * u
        for p, q in zip(a["stops"], b["stops"]):
            stop = {"id": p["id"], "offset": p["offset"] + (q["offset"] - p["offset"]) * u, "color": mix_color(p["color"], q["color"], u, "oklab")}
            if "opacity" in p or "opacity" in q:
                stop["opacity"] = p.get("opacity", 1) + (q.get("opacity", 1) - p.get("opacity", 1)) * u
            out["stops"].append(stop)
        return out
    return a if u < .5 else b


def scale(style, k):
    """Template fitting to another canvas size: lengths grow with it, shares and angles do not."""
    out = dict(style)
    for key, fields in (("shadow", ("x", "y", "blur")), ("glow", ("radius",)), ("blur", ("radius",)), ("reflection", ("gap",))):
        if isinstance(out.get(key), dict):
            out[key] = {f: (round(v * k, 3) if f in fields and isinstance(v, (int, float)) else v) for f, v in out[key].items()}
    if isinstance(out.get("stroke_dash"), list):
        out["stroke_dash"] = [round(v * k, 3) for v in out["stroke_dash"]]
    if isinstance(out.get("fill_paint"), dict) and out["fill_paint"].get("type") == "pattern":
        out["fill_paint"] = {**out["fill_paint"], "size": round(out["fill_paint"]["size"] * k, 3)}
    return out


# ------------------------------------------------------------------ what renderers need to draw

def uses_effects(style):
    return any(k in style for k in ("shadow", "glow", "reflection", "blur"))


def dash_array(style, width=1):
    """Dash lengths in slide units for the stroke, or []. Named dashes scale with the line so thin and thick lines both read."""
    dash = style.get("stroke_dash", "solid")
    if isinstance(dash, list):
        return [float(v) for v in dash]
    unit = max(1.0, float(width or 1))
    return [round(v * unit, 3) for v in DASHES.get(dash, [])]


def stroke_attrs(style, width=1):
    """SVG attributes for per-part opacity, dash, join and cap, as one string (empty when none is set)."""
    out = []
    for key, name in (("fill_opacity", "fill-opacity"), ("stroke_opacity", "stroke-opacity")):
        if isinstance(style.get(key), (int, float)) and style[key] < 1:
            out.append(f'{name}="{style[key]:g}"')
    dash = dash_array(style, width)
    if dash and any(dash):
        out.append('stroke-dasharray="' + " ".join(f"{v:g}" for v in dash) + '"')
    for key, name, choices in (("stroke_join", "stroke-linejoin", JOINS), ("stroke_cap", "stroke-linecap", CAPS)):
        if style.get(key) in choices:
            out.append(f'{name}="{style[key]}"')
    return " ".join(out)


def css_color(value, opacity=1.0):
    """`rgba(...)` for #RRGGBB / #RRGGBBAA, so alpha works in every SVG reader."""
    if not isinstance(value, str) or not HEX.match(value):
        return "#808080" if opacity >= 1 else f"rgba(128,128,128,{opacity:g})"
    r, g, b = (int(value[i:i + 2], 16) for i in (1, 3, 5))
    alpha = (int(value[7:9], 16) / 255 if len(value) == 9 else 1.0) * opacity
    return f"#{value[1:7]}" if alpha >= 0.9995 else f"rgba({r},{g},{b},{round(alpha, 4):g})"


def line_ends(angle):
    """Start and end of a linear gradient in box shares, so offsets 0 and 1 land on opposite corners at any angle."""
    c, s = cos(radians(angle)), sin(radians(angle))
    half = (abs(c) + abs(s)) / 2
    return tuple(round(v, 6) + 0.0 for v in (0.5 - c * half, 0.5 - s * half, 0.5 + c * half, 0.5 + s * half))


def paint_server(uid, paint):
    """SVG for the gradient or pattern, referenced as url(#uid)."""
    if paint["type"] == "pattern":
        n, ink = paint["size"], css_color(paint["fore"])
        shape = {"stripes": f'<rect width="{n}" height="{n / 2}" fill="{ink}"/>',
                 "dots": f'<circle cx="{n / 2}" cy="{n / 2}" r="{n / 4}" fill="{ink}"/>',
                 "grid": f'<path d="M0 0H{n}M0 0V{n}" stroke="{ink}" stroke-width="{max(1.0, n / 10):g}" fill="none"/>',
                 "checks": f'<rect width="{n / 2}" height="{n / 2}" fill="{ink}"/><rect x="{n / 2}" y="{n / 2}" width="{n / 2}" height="{n / 2}" fill="{ink}"/>'}[paint["pattern"]]
        turn = f' patternTransform="rotate({paint["angle"]:g})"' if paint["angle"] else ""
        return (f'<pattern id="{uid}" patternUnits="userSpaceOnUse" width="{n}" height="{n}"{turn}>'
                f'<rect width="{n}" height="{n}" fill="{css_color(paint["back"])}"/>{shape}</pattern>')
    stops = "".join(f'<stop offset="{s["offset"]:g}" stop-color="{css_color(s["color"], s.get("opacity", 1))}"/>' for s in paint["stops"])
    if paint["type"] == "linear":
        x1, y1, x2, y2 = line_ends(paint["angle"])
        return f'<linearGradient id="{uid}" x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}">{stops}</linearGradient>'
    return (f'<radialGradient id="{uid}" cx="{paint["cx"]:g}" cy="{paint["cy"]:g}" fx="{paint["cx"]:g}" fy="{paint["cy"]:g}" r="{paint["r"]:g}">{stops}</radialGradient>')


def filter_xml(uid, style, w, h):
    """SVG `<filter>` for blur, shadow, glow and inner shadow; the order is blur, shadow, glow, picture, inner shadow."""
    blur = (style.get("blur") or {}).get("radius", 0)
    shadow, glow = style.get("shadow"), style.get("glow")
    parts = [f'<feGaussianBlur in="SourceGraphic" stdDeviation="{blur / 2:g}" result="g"/>' if blur else '<feOffset in="SourceGraphic" result="g"/>',
             '<feColorMatrix in="g" type="matrix" values="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0" result="a"/>']
    layers = []
    if shadow and not shadow.get("inset"):
        s = {**SHADOW, **shadow}
        parts += [f'<feGaussianBlur in="a" stdDeviation="{s["blur"] / 2:g}" result="sb"/>',
                  f'<feOffset in="sb" dx="{s["x"]:g}" dy="{s["y"]:g}" result="so"/>',
                  f'<feFlood flood-color="{css_color(s["color"])}" flood-opacity="{s["opacity"]:g}" result="sc"/>',
                  '<feComposite in="sc" in2="so" operator="in" result="sh"/>']
        layers.append("sh")
    if glow:
        s = {**GLOW, **glow}
        parts += [f'<feGaussianBlur in="a" stdDeviation="{s["radius"] / 2:g}" result="gb"/>',
                  f'<feFlood flood-color="{css_color(s["color"])}" flood-opacity="{s["opacity"]:g}" result="gc"/>',
                  '<feComposite in="gc" in2="gb" operator="in" result="gl"/>']
        layers += ["gl", "gl"]
    layers.append("g")
    if shadow and shadow.get("inset"):
        s = {**SHADOW, **shadow}
        parts += ['<feComponentTransfer in="a" result="inv"><feFuncA type="table" tableValues="1 0"/></feComponentTransfer>',
                  f'<feGaussianBlur in="inv" stdDeviation="{s["blur"] / 2:g}" result="ib"/>',
                  f'<feOffset in="ib" dx="{s["x"]:g}" dy="{s["y"]:g}" result="io"/>',
                  f'<feFlood flood-color="{css_color(s["color"])}" flood-opacity="{s["opacity"]:g}" result="ic"/>',
                  '<feComposite in="ic" in2="io" operator="in" result="id"/>',
                  '<feComposite in="id" in2="a" operator="in" result="in"/>']
        layers.append("in")
    merge = "".join(f'<feMergeNode in="{n}"/>' for n in layers)
    pad = max(blur, (shadow or {}).get("blur", 0) + abs((shadow or {}).get("x", 0)) + abs((shadow or {}).get("y", 0)), (glow or {}).get("radius", 0)) * 2 + 8
    return (f'<filter id="{uid}" filterUnits="userSpaceOnUse" x="-{pad:g}" y="-{pad:g}" width="{w + 2 * pad:g}" height="{h + 2 * pad:g}" '
            f'color-interpolation-filters="sRGB">{"".join(parts)}<feMerge>{merge}</feMerge></filter>')


def adjust_filter_xml(uid, adjust):
    """Brightness and contrast as one linear ramp, then saturation, then grayscale (a pull towards zero saturation)."""
    a = {**ADJUST, **adjust}
    slope = 1 + a["contrast"]
    intercept = a["brightness"] + 0.5 - 0.5 * slope
    sat = max(0.0, (1 + a["saturation"]) * (1 - a["grayscale"]))
    ramp = "".join(f'<feFunc{c} type="linear" slope="{slope:g}" intercept="{intercept:g}"/>' for c in "RGB")
    return (f'<filter id="{uid}" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB">'
            f'<feColorMatrix type="saturate" values="{sat:g}" result="s"/>'
            f'<feComponentTransfer in="s">{ramp}</feComponentTransfer></filter>')


def mask_path(mask, w, h):
    """The clipping outline of a picture mask in the picture's own box."""
    shape = mask.get("shape")
    if shape == "ellipse":
        return f"M0 {h / 2:g}A{w / 2:g} {h / 2:g} 0 1 0 {w:g} {h / 2:g}A{w / 2:g} {h / 2:g} 0 1 0 0 {h / 2:g}Z"
    if shape == "rounded":
        r = min(w, h) * mask.get("radius", .12)
        return (f"M{r:g} 0H{w - r:g}A{r:g} {r:g} 0 0 1 {w:g} {r:g}V{h - r:g}A{r:g} {r:g} 0 0 1 {w - r:g} {h:g}"
                f"H{r:g}A{r:g} {r:g} 0 0 1 0 {h - r:g}V{r:g}A{r:g} {r:g} 0 0 1 {r:g} 0Z")
    points = {"diamond": [(.5, 0), (1, .5), (.5, 1), (0, .5)], "triangle": [(.5, 0), (1, 1), (0, 1)],
              "hexagon": [(.25, 0), (.75, 0), (1, .5), (.75, 1), (.25, 1), (0, .5)]}.get(shape)
    if not points:
        return f"M0 0H{w:g}V{h:g}H0Z"
    return "M" + "L".join(f"{x * w:g} {y * h:g}" for x, y in points) + "Z"


def support():
    """What each renderer does with each key: the export compatibility matrix, as data the docs and tests share."""
    return {
        "fill_paint linear/radial": {"screen": "native", "svg": "native", "pptx": "native"},
        "fill_paint pattern": {"screen": "native", "svg": "native", "pptx": "preset pattern (stripes, dots, grid, checks)"},
        "fill_opacity, stroke_opacity": {"screen": "native", "svg": "native", "pptx": "native"},
        "stroke_dash, stroke_join, stroke_cap": {"screen": "native", "svg": "native", "pptx": "native"},
        "shadow (outer)": {"screen": "native", "svg": "native", "pptx": "native"},
        "shadow (inner)": {"screen": "native", "svg": "native", "pptx": "native"},
        "glow": {"screen": "native", "svg": "native", "pptx": "native"},
        "reflection": {"screen": "native", "svg": "native", "pptx": "native"},
        "blur": {"screen": "native", "svg": "native", "pptx": "native"},
        "adjust": {"screen": "native", "svg": "native", "pptx": "brightness, contrast and grayscale; saturation approximate"},
        "mask": {"screen": "native", "svg": "native", "pptx": "native (picture takes the preset outline)"},
        "blend": {"screen": "native", "svg": "native", "pptx": "not supported: drawn normal and reported"},
    }

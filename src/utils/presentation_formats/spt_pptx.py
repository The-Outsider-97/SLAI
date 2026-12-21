"""PowerPoint (.pptx) export, written directly as Office Open XML so it needs nothing beyond the standard library.

Text, shapes, pictures (with their crop), backgrounds, speaker notes, slide links, hidden slides and most slide
transitions stay editable in PowerPoint. What cannot be carried over is listed in the returned report.
"""
from __future__ import annotations

import io
import struct
import zipfile
from math import cos, radians, sin
from xml.sax.saxutils import escape

from . import spt_paint
from .spt_rendering import compile_slide
from .spt_visual import preview_bytes, SVG, SDRW
from .spt_types import ConversionFinding, ConversionReport

EMU = 12700  # per point
_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
_NS = f'xmlns:a="{_A}" xmlns:r="{_R}" xmlns:p="{_P}"'
_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_KIND = "application/vnd.openxmlformats-officedocument."
_GROUP = ('<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>')
_CLRMAP = ('bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
           'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"')
_ALIGN = {"left": "l", "center": "ctr", "right": "r", "justify": "just"}
_SIDE = {"left": "l", "right": "r", "up": "u", "down": "d"}
_PICTURE = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif"}


def _clean(text):
    """XML text without the control characters XML cannot hold."""
    return escape("".join(c for c in str(text) if c in "\t\n" or " " <= c <= "퟿" or "" <= c <= "�"
                          or c >= "\U00010000"), {'"': "&quot;"})


def _emu(value):
    return int(round(value * EMU))


# ------------------------------------------------------------------ native paint and effects (see spt_paint.py)
_PATTERN = {"stripes": "wdUpDiag", "dots": "dotGrid", "grid": "smGrid", "checks": "smCheck"}
_DASH = {"dash": "dash", "dot": "sysDot", "dashdot": "dashDot", "longdash": "lgDash"}


def _rgb(value, alpha=1.0):
    """`<a:srgbClr>` for a #RRGGBB(AA) colour with an extra alpha, or None."""
    text = value if isinstance(value, str) else ""
    digits = text[1:] if text.startswith("#") else ""
    if len(digits) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in digits):
        return None
    alpha *= int(digits[6:], 16) / 255 if len(digits) == 8 else 1.0
    inner = f'<a:alpha val="{int(max(0, min(1, alpha)) * 100000)}"/>' if alpha < 1 else ""
    return f'<a:srgbClr val="{digits[:6].upper()}">{inner}</a:srgbClr>'


def _fill_xml(style, fallback, opacity=1.0):
    """The shape's fill: a gradient or pattern when the object has one, else its plain colour; fill opacity applies to both."""
    opacity *= style.get("fill_opacity", 1) if isinstance(style.get("fill_opacity"), (int, float)) else 1
    paint = style.get("fill_paint")
    if isinstance(paint, dict):
        if paint["type"] == "pattern":
            fore, back = _rgb(paint["fore"], opacity), _rgb(paint["back"], opacity)
            if fore and back:
                return f'<a:pattFill prst="{_PATTERN[paint["pattern"]]}"><a:fgClr>{fore}</a:fgClr><a:bgClr>{back}</a:bgClr></a:pattFill>'
        else:
            stops = "".join(f'<a:gs pos="{int(s["offset"] * 100000)}">{_rgb(s["color"], s.get("opacity", 1) * opacity)}</a:gs>'
                            for s in paint["stops"] if _rgb(s["color"]))
            if stops.count("<a:gs ") >= 2:
                if paint["type"] == "linear":
                    return f'<a:gradFill rotWithShape="1"><a:gsLst>{stops}</a:gsLst><a:lin ang="{int(paint["angle"] % 360 * 60000)}" scaled="1"/></a:gradFill>'
                l, t = int(paint["cx"] * 100000), int(paint["cy"] * 100000)
                return (f'<a:gradFill rotWithShape="1"><a:gsLst>{stops}</a:gsLst><a:path path="circle">'
                        f'<a:fillToRect l="{l}" t="{t}" r="{100000 - l}" b="{100000 - t}"/></a:path></a:gradFill>')
    return _color(style.get("fill"), fallback, opacity)


def _line_xml(style, opacity=1.0, default_width=1):
    """The outline: colour with its own opacity, width, dash, join and cap."""
    so = style.get("stroke_opacity", 1) if isinstance(style.get("stroke_opacity"), (int, float)) else 1
    colour = _color(style.get("stroke"), None, opacity * so)
    if not colour:
        return "<a:ln><a:noFill/></a:ln>"
    width = style.get("stroke_width", default_width)
    width = width if isinstance(width, (int, float)) else default_width
    cap = {"butt": "flat", "round": "rnd", "square": "sq"}.get(style.get("stroke_cap"))
    dash = style.get("stroke_dash")
    if isinstance(dash, list) and dash and width > 0:
        steps = "".join(f'<a:ds d="{int(v / width * 100000)}" sp="{int(dash[i + 1] / width * 100000) if i + 1 < len(dash) else int(v / width * 100000)}"/>'
                        for i, v in enumerate(dash) if i % 2 == 0)
        dash_xml = f"<a:custDash>{steps}</a:custDash>"
    else:
        dash_xml = f'<a:prstDash val="{_DASH[dash]}"/>' if dash in _DASH else ""
    join = {"round": "<a:round/>", "bevel": "<a:bevel/>", "miter": '<a:miter lim="800000"/>'}.get(style.get("stroke_join"), "")
    return f'<a:ln w="{_emu(width)}"{f" cap={chr(34)}{cap}{chr(34)}" if cap else ""}>{colour}{dash_xml}{join}</a:ln>'


def _effects_xml(style, note=None, item=None):
    """`<a:effectLst>`: blur, glow, inner shadow, outer shadow and reflection, in the order the schema wants."""
    from math import atan2, degrees, hypot
    out = []          # (position in the schema's sequence, xml)
    blur = style.get("blur")
    if isinstance(blur, dict) and blur.get("radius"):
        out.append((0, f'<a:blur rad="{_emu(blur["radius"])}" grow="1"/>'))
    glow = style.get("glow")
    if isinstance(glow, dict):
        g = {**spt_paint.GLOW, **glow}
        colour = _rgb(g["color"], g["opacity"])
        if colour:
            out.append((1, f'<a:glow rad="{_emu(g["radius"])}">{colour}</a:glow>'))
    shadow = style.get("shadow")
    if isinstance(shadow, dict):
        s = {**spt_paint.SHADOW, **shadow}
        colour = _rgb(s["color"], s["opacity"])
        if colour:
            dist, angle = hypot(s["x"], s["y"]), degrees(atan2(s["y"], s["x"])) % 360
            tag = "innerShdw" if s["inset"] else "outerShdw"
            extra = "" if s["inset"] else ' algn="ctr" rotWithShape="0"'
            out.append((2 if s["inset"] else 3, f'<a:{tag} blurRad="{_emu(s["blur"])}" dist="{_emu(dist)}" dir="{int(angle * 60000)}"{extra}>{colour}</a:{tag}>'))
    reflection = style.get("reflection")
    if isinstance(reflection, dict):
        r = {**spt_paint.REFLECTION, **reflection}
        out.append((4, f'<a:reflection blurRad="0" stA="{int(r["opacity"] * 100000)}" endA="0" endPos="{int(r["size"] * 100000)}" dist="{_emu(r["gap"])}" '
                       'dir="5400000" fadeDir="5400000" sy="-100000" algn="bl" rotWithShape="0"/>'))
    if style.get("blend") in spt_paint.BLENDS[1:] and note:
        note(item, "blend", "omitted", "PowerPoint has no blend modes for a shape; it is drawn normally.")
    return f'<a:effectLst>{"".join(x for _, x in sorted(out))}</a:effectLst>' if out else ""


def _picture_look(style):
    """Brightness, contrast and grayscale on the picture itself; the mask as the picture's outline geometry."""
    a = style.get("adjust") if isinstance(style.get("adjust"), dict) else {}
    parts = []
    bright, contrast = a.get("brightness", 0), a.get("contrast", 0)
    if bright or contrast:
        parts.append(f'<a:lum bright="{int(bright * 100000)}" contrast="{int(contrast * 100000)}"/>')
    if a.get("grayscale", 0) >= 0.5:
        parts.append("<a:grayscl/>")
    shape = (style.get("mask") or {}).get("shape")
    geometry = {"ellipse": "ellipse", "rounded": "roundRect", "diamond": "diamond", "triangle": "triangle", "hexagon": "hexagon"}.get(shape, "rect")
    return "".join(parts), geometry


def _color(value, fallback=None, opacity=1.0):
    """`<a:solidFill>` for a CSS hex color, or nothing."""
    text = value if isinstance(value, str) else ""
    digits = text[1:] if text.startswith("#") else ""
    if len(digits) in (3, 4):
        digits = "".join(c * 2 for c in digits)
    if len(digits) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in digits):
        if fallback is None:
            return ""
        return _color(fallback, None, opacity)
    alpha = (int(digits[6:], 16) / 255 if len(digits) == 8 else 1.0) * opacity
    inner = f'<a:alpha val="{int(alpha * 100000)}"/>' if alpha < 1 else ""
    return f'<a:solidFill><a:srgbClr val="{digits[:6].upper()}">{inner}</a:srgbClr></a:solidFill>'


def _picture_size(raw):
    """The pixel size from a PNG, GIF or JPEG header, or None."""
    try:
        if raw.startswith(b"\x89PNG"):
            return struct.unpack(">II", raw[16:24])
        if raw.startswith(b"GIF8"):
            return struct.unpack("<HH", raw[6:10])
        at = 2
        while at + 9 < len(raw):
            if raw[at] != 0xFF:
                return None
            marker = raw[at + 1]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                height, width = struct.unpack(">HH", raw[at + 5:at + 9])
                return width, height
            at += 2 + struct.unpack(">H", raw[at + 2:at + 4])[0]
    except struct.error:
        return None
    return None


def _frame(command, box=None):
    """`<a:xfrm>`. SPT turns an object around its top-left corner, PowerPoint around its middle."""
    bounds, turn = command["bounds"], command["transform"]
    left, top, width, height = box or (0.0, 0.0, bounds["width"], bounds["height"])
    sx, sy, angle = turn["scale_x"], turn["scale_y"], radians(turn["rotation"])
    mid_x, mid_y = (left + width / 2) * sx, (top + height / 2) * sy
    cx = bounds["x"] + mid_x * cos(angle) - mid_y * sin(angle)
    cy = bounds["y"] + mid_x * sin(angle) + mid_y * cos(angle)
    width, height = abs(width * sx), abs(height * sy)
    attrs = f' rot="{int(round(turn["rotation"] % 360 * 60000))}"' if turn["rotation"] % 360 else ""
    attrs += ' flipH="1"' if sx < 0 else ""
    attrs += ' flipV="1"' if sy < 0 else ""
    return (f'<a:xfrm{attrs}><a:off x="{_emu(cx - width / 2)}" y="{_emu(cy - height / 2)}"/>'
            f'<a:ext cx="{max(0, _emu(width))}" cy="{max(0, _emu(height))}"/></a:xfrm>')


_NUMBER = {"decimal": "arabicPeriod", "lower-alpha": "alphaLcPeriod", "upper-alpha": "alphaUcPeriod",
           "lower-roman": "romanLcPeriod", "upper-roman": "romanUcPeriod"}


def _paragraph_props(own, style):
    """`<a:pPr>`: alignment, direction, indents, spacing and a bullet or number, from the paragraph's own style."""
    align = _ALIGN.get(own.get("align", style.get("align")))
    listing = own.get("list") if isinstance(own.get("list"), dict) else None
    level = listing.get("level", 0) if listing else 0
    left = own.get("indent", (level + 1) * 28 if listing else 0)
    first = own.get("first_line", -18 if listing else 0)
    attr = (f' algn="{align}"' if align else "") + (' rtl="1"' if own.get("direction") == "rtl" else "")
    if left or first or listing:
        attr += f' marL="{_emu(left)}" indent="{_emu(first)}"'
    if listing:
        attr += f' lvl="{level}"'
    line = int(100000 * own.get("line_spacing", style.get("line_spacing", 1.15)))
    before = int(100 * own.get("space_before", 0))
    after = int(100 * own.get("space_after", style.get("paragraph_spacing", 0)))
    bullet = ""
    if listing and listing["kind"] == "bullet":
        bullet = f'<a:buFont typeface="Arial"/><a:buChar char="{_clean(listing.get("marker", "•"))}"/>'
    elif listing:
        bullet = f'<a:buFont typeface="+mj-lt"/><a:buAutoNum type="{_NUMBER[listing.get("format", "decimal")]}" startAt="{listing.get("start", 1)}"/>'
    tabs = "".join(f'<a:tab pos="{_emu(stop)}" algn="l"/>' for stop in own.get("tab_stops", []))
    return (f'<a:pPr{attr}><a:lnSpc><a:spcPct val="{line}"/></a:lnSpc><a:spcBef><a:spcPts val="{before}"/></a:spcBef>'
            f'<a:spcAft><a:spcPts val="{after}"/></a:spcAft>{bullet}{f"<a:tabLst>{tabs}</a:tabLst>" if tabs else ""}</a:pPr>')


def _body(paragraphs, style, note=None):
    """The paragraphs as DrawingML. `note(feature, why)` is told about formatting PowerPoint cannot take."""
    out = []
    for paragraph in paragraphs:
        own = paragraph.get("style") or {}
        out.append(f'<a:p>{_paragraph_props(own, style)}')
        last = ""
        for run in paragraph.get("runs", []):
            merged = {**style, **own, **(run.get("style") or {})}
            size = merged.get("font_size")
            size = size if type(size) in (int, float) and size > 0 else 24
            font = _clean(merged.get("font_family") or "Arial")
            bold = bool(merged.get("bold")) or merged.get("font_weight",400)>=600
            underline = "sng" if merged.get("underline") else "none"
            strike = "sngStrike" if merged.get("strike") else "noStrike"
            spacing = int(100*merged.get("letter_spacing",0))
            baseline = {"super": 30000, "sub": -25000}.get(merged.get("script"), 0)
            baseline_attribute = f' baseline="{baseline}"' if baseline else ""   # a backslash inside an f-string expression is a SyntaxError before Python 3.12
            props = (f' u="{underline}" strike="{strike}" spc="{spacing}"'
                     f' lang="en-US" sz="{int(min(4000, max(1, size)) * 100)}"'
                     f' b="{int(bold)}" i="{int(merged.get("italic") is True)}"'
                     f'{baseline_attribute} dirty="0"')
            inner = _color(merged.get("color"), "#172c25", merged.get("opacity", 1))
            if (run.get("style") or {}).get("highlight"):
                inner += f'<a:highlight>{_color(run["style"]["highlight"], "#ffff00").replace("<a:solidFill>", "").replace("</a:solidFill>", "")}</a:highlight>'
            inner += f'<a:latin typeface="{font}"/>'
            last = f"<a:endParaRPr{props}>{inner}</a:endParaRPr>"
            if run.get("text") and note and (run.get("style") or {}).get("link"):
                note("hyperlink", "The text is kept; its web link is not carried into PowerPoint")
            for number, piece in enumerate(str(run.get("text") or "").split("\n")):       # a line break inside a run is a real break in PowerPoint
                if number:
                    out.append(f"<a:br><a:rPr{props}>{inner}</a:rPr></a:br>")
                if piece:
                    out.append(f"<a:r><a:rPr{props}>{inner}</a:rPr><a:t>{_clean(piece)}</a:t></a:r>")
        out.append(last + "</a:p>")
    return "".join(out) or "<a:p/>"


def _contour_segments(geometry, size):
    segments = []
    for index, v in enumerate(geometry["vertices"]):
        kind = "moveTo" if not index else "cubicBezTo" if "dx" in v else "quadBezTo" if "cx" in v else "lnTo"
        pairs = (("cx", "cy"), ("dx", "dy"), ("x", "y"))
        points = "".join(f'<a:pt x="{round(v[x]*size)}" y="{round(v[y]*size)}"/>' for x,y in pairs if x in v)
        segments.append(f"<a:{kind}>{points}</a:{kind}>")
    if geometry["closed"]:
        segments.append("<a:close/>")
    return "".join(segments)


def _drawing_geometry(geometry):
    """Map a normalized outline into a resizable DrawingML path with its own coordinate system. A list holds an outline and
    its further contours: closed ones share one path so the inner ones cut holes; open ones (strokes) are paths of their own."""
    if isinstance(geometry, str):
        return f'<a:prstGeom prst="{geometry}"><a:avLst/></a:prstGeom>'
    size = 100000
    contours = geometry if isinstance(geometry, list) else [geometry]
    closed = "".join(_contour_segments(c, size) for c in contours if c["closed"])
    paths = ([f'<a:path w="{size}" h="{size}" fill="norm">{closed}</a:path>'] if closed else []) + \
            [f'<a:path w="{size}" h="{size}" fill="none">{_contour_segments(c, size)}</a:path>' for c in contours if not c["closed"]]
    return ('<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="l" t="t" r="r" b="b"/>'
            f'<a:pathLst>{"".join(paths)}</a:pathLst></a:custGeom>')


def _text_shape(number, name, xfrm, geometry, fill, line, paragraphs, style, link="", alt="", note=None, item=None, inside=None, effects=""):
    pad = _emu(style.get("padding",0))
    # `inside`: the part of the box that holds a preset's words, as insets in points (left, top, right, bottom) on top of the padding.
    left, top, right, bottom = (pad + _emu(v) for v in (inside or (0, 0, 0, 0)))
    anchor = {"top":"t","middle":"ctr","bottom":"b"}.get(style.get("vertical_align"),"t")
    fit = "normAutofit" if style.get("text_fit")=="auto" else "noAutofit"
    wrap = "none" if style.get("wrap") is False else "square"
    columns = int(style.get("columns", 1))
    cols = f' numCol="{columns}" spcCol="{_emu(style.get("column_gap", 18))}"' if columns > 1 else ""
    body_note = note and (lambda feature, why: note(item or name, feature, "approximate", why))   # quotes nested in an f-string need Python 3.12
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{number}" name="{_clean(name)}" descr="{_clean(alt)}">{link}</p:cNvPr>'
            f'<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm}{_drawing_geometry(geometry)}'
            f'{fill or "<a:noFill/>"}{line}{effects}</p:spPr><p:txBody><a:bodyPr wrap="{wrap}"{cols} lIns="{left}" tIns="{top}" rIns="{right}" '
            f'bIns="{bottom}" anchor="{anchor}"><a:{fit}/></a:bodyPr><a:lstStyle/>{_body(paragraphs, style, body_note)}</p:txBody></p:sp>')


def _picture(number, command, raw, rel, link, alt, note=None):
    """The picture cut and fitted as the editor shows it."""
    payload, bounds = command["payload"], command["bounds"]
    crop = payload.get("crop") or {"left": 0, "top": 0, "right": 0, "bottom": 0}
    cut = [crop["left"], crop["top"], crop["right"], crop["bottom"]]
    shown_w, shown_h = 1 - cut[0] - cut[2], 1 - cut[1] - cut[3]
    size = _picture_size(raw)
    aspect = crop.get("aspect") or (size[0] / size[1] if size and size[1] else None)
    width, height = bounds["width"], bounds["height"]
    box, fit = (0.0, 0.0, width, height), payload.get("fit", "contain")
    if aspect and width > 0 and height > 0 and fit in ("contain", "cover", "none"):
        wanted, have = aspect * shown_w / shown_h, width / height
        if fit == "cover":  # trim the overflow as well
            if wanted > have:
                spare = (1 - have / wanted) * shown_w / 2
                cut[0] += spare
                cut[2] += spare
            else:
                spare = (1 - wanted / have) * shown_h / 2
                cut[1] += spare
                cut[3] += spare
        elif abs(wanted - have) > 1e-3:
            inner_w, inner_h = (height * wanted, height) if have > wanted else (width, width / wanted)
            box = ((width - inner_w) / 2, (height - inner_h) / 2, inner_w, inner_h)
    source = "".join(f' {k}="{int(round(v * 100000))}"' for k, v in zip("ltrb", cut) if v > 0)
    opacity = command["style"].get("opacity", 1)
    alpha = f'<a:alphaModFix amt="{int(max(0, opacity) * 100000)}"/>' if type(opacity) in (int, float) and opacity < 1 else ""
    look, geometry = _picture_look(command["style"])
    alpha += look
    effects = _effects_xml(command["style"], note, command["id"])
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="{number}" name="{_clean(command["name"])}" descr="{_clean(alt)}">{link}'
            f'</p:cNvPr><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="{rel}">{alpha}</a:blip>'
            f'<a:srcRect{source}/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>{_frame(command, box)}'
            f'<a:prstGeom prst="{geometry}"><a:avLst/></a:prstGeom>{effects}</p:spPr></p:pic>')



# ------------------------------------------------------------------ data objects: a native table, and the shared drawing as grouped shapes
def _arc_to_beziers(x0, y0, rx, ry, rot, large, sweep, x1, y1):
    """An SVG elliptical arc as cubic curves (the standard endpoint-to-centre conversion), as ((c1x,c1y),(c2x,c2y),(x,y)) triples."""
    from math import atan2, ceil, cos, fabs, pi, sin, sqrt, tan
    if not rx or not ry or (x0 == x1 and y0 == y1):
        return [((x0, y0), (x1, y1), (x1, y1))]
    rx, ry, phi = fabs(rx), fabs(ry), radians(rot)
    dx, dy = (x0 - x1) / 2, (y0 - y1) / 2
    cx_, cy_ = cos(phi) * dx + sin(phi) * dy, -sin(phi) * dx + cos(phi) * dy
    lam = cx_ ** 2 / rx ** 2 + cy_ ** 2 / ry ** 2
    if lam > 1:
        rx, ry = rx * sqrt(lam), ry * sqrt(lam)
    num = rx ** 2 * ry ** 2 - rx ** 2 * cy_ ** 2 - ry ** 2 * cx_ ** 2
    den = rx ** 2 * cy_ ** 2 + ry ** 2 * cx_ ** 2
    k = (-1 if large == sweep else 1) * sqrt(max(0.0, num / den)) if den else 0.0
    ccx, ccy = k * rx * cy_ / ry, -k * ry * cx_ / rx
    centre = (cos(phi) * ccx - sin(phi) * ccy + (x0 + x1) / 2, sin(phi) * ccx + cos(phi) * ccy + (y0 + y1) / 2)
    start = atan2((cy_ - ccy) / ry, (cx_ - ccx) / rx)
    sweep_angle = atan2((-cy_ - ccy) / ry, (-cx_ - ccx) / rx) - start
    if sweep and sweep_angle < 0:
        sweep_angle += 2 * pi
    elif not sweep and sweep_angle > 0:
        sweep_angle -= 2 * pi
    pieces = max(1, int(ceil(fabs(sweep_angle) / (pi / 2) - 1e-9)))
    step = sweep_angle / pieces
    out = []
    for i in range(pieces):
        a, b = start + i * step, start + (i + 1) * step
        t = 4 / 3 * tan((b - a) / 4)
        def point(angle, dxy=(0, 0)):
            ex, ey = rx * cos(angle), ry * sin(angle)
            return (cos(phi) * ex - sin(phi) * ey + centre[0], sin(phi) * ex + cos(phi) * ey + centre[1])
        def tangent(angle):
            ex, ey = -rx * sin(angle), ry * cos(angle)
            return (cos(phi) * ex - sin(phi) * ey, sin(phi) * ex + cos(phi) * ey)
        p0, p1 = point(a), point(b)
        t0, t1 = tangent(a), tangent(b)
        out.append(((p0[0] + t * t0[0], p0[1] + t * t0[1]), (p1[0] - t * t1[0], p1[1] - t * t1[1]), p1))
    return out


def _svg_path(d):
    """Path data (M L C Z A, absolute) as DrawingML segments with the points in points (not yet in EMU), and the extent they cover."""
    import re
    tokens = re.findall(r"[MLCZA]|-?\d+(?:\.\d+)?(?:e-?\d+)?", d)
    segments, i, cur, start = [], 0, (0.0, 0.0), (0.0, 0.0)
    pts = []

    def num(n):
        nonlocal i
        values = [float(t) for t in tokens[i:i + n]]
        i += n
        return values
    while i < len(tokens):
        cmd = tokens[i]; i += 1
        if cmd == "M":
            x, y = num(2); cur = start = (x, y); segments.append(("moveTo", [cur])); pts.append(cur)
        elif cmd == "L":
            x, y = num(2); cur = (x, y); segments.append(("lnTo", [cur])); pts.append(cur)
        elif cmd == "C":
            a, b, c, e, x, y = num(6); segments.append(("cubicBezTo", [(a, b), (c, e), (x, y)])); pts += [(a, b), (c, e), (x, y)]; cur = (x, y)
        elif cmd == "A":
            rx, ry, rot, large, sweep, x, y = num(7)
            for c1, c2, end in _arc_to_beziers(cur[0], cur[1], rx, ry, rot, int(large), int(sweep), x, y):
                segments.append(("cubicBezTo", [c1, c2, end])); pts += [c1, c2, end]
            cur = (x, y)
        elif cmd == "Z":
            segments.append(("close", [])); cur = start
    return segments, pts


def _item_shape(number, item, opacity_note=None):
    """One drawing item as a PowerPoint shape in the group's own coordinates (points)."""
    t = item["t"]
    fill = _color(item.get("fill"), None, item.get("op", 1)) if item.get("fill", "none") != "none" else ""
    stroke = item.get("stroke", "none")
    width = item.get("sw", 1)
    dash = '<a:prstDash val="dash"/>' if item.get("dash") else ""
    line = (f'<a:ln w="{_emu(width)}" cap="rnd">{_color(stroke, None, item.get("op", 1) if not fill else 1)}{dash}<a:round/></a:ln>'
            if stroke not in ("none", None) else "<a:ln><a:noFill/></a:ln>")
    name = f"{t} {number}"
    if t == "text":
        size = max(1.0, float(item["size"]))
        lines = str(item["s"])
        w = max(size * 0.6 * len(lines) + 8, 10)
        x = {"middle": item["x"] - w / 2, "end": item["x"] - w}.get(item["anchor"], item["x"])
        top = item["y"] - size * .82
        xfrm = f'<a:xfrm><a:off x="{_emu(x)}" y="{_emu(top)}"/><a:ext cx="{_emu(w)}" cy="{_emu(size * 1.3)}"/></a:xfrm>'
        if item.get("rotate"):
            xfrm = xfrm.replace("<a:xfrm>", f'<a:xfrm rot="{int(round(item["rotate"] % 360 * 60000))}">', 1)
        return (f'<p:sp><p:nvSpPr><p:cNvPr id="{number}" name="{name}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm}'
                '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr><p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t">'
                f'<a:noAutofit/></a:bodyPr><a:lstStyle/>{_body([{"runs": [{"text": lines}], "style": {"align": {"middle": "center", "end": "right"}.get(item["anchor"], "left"), "line_spacing": 1.0}}], {"font_size": size, "color": item.get("fill", "#1d2733"), "bold": item.get("weight", 400) >= 600})}'
                '</p:txBody></p:sp>')
    if t == "rect":
        x, y, w, h = item["x"], item["y"], item["w"], item["h"]
        radius = item.get("r", 0)
        geometry = (f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {int(min(50000, radius / max(min(w, h), 1) * 100000))}"/></a:avLst></a:prstGeom>'
                    if radius else '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>')
    elif t == "circle":
        x, y, w, h = item["cx"] - item["r"], item["cy"] - item["r"], item["r"] * 2, item["r"] * 2
        geometry = '<a:prstGeom prst="ellipse"><a:avLst/></a:prstGeom>'
    else:
        segments, pts = _svg_path(item["d"])
        if not pts:
            return ""
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x, y = min(xs), min(ys)
        w, h = max(max(xs) - x, 0.01), max(max(ys) - y, 0.01)
        def _points(points):   # no backslash inside an f-string expression: it is a SyntaxError before Python 3.12
            return "".join('<a:pt x="%s" y="%s"/>' % (_emu(px - x), _emu(py - y)) for px, py in points)

        body = "".join(f"<a:{k}>{_points(points)}</a:{k}>" if points else f"<a:{k}/>" for k, points in segments)
        closed = any(k == "close" for k, _ in segments)
        path_fill = "" if closed else ' fill="none"'
        geometry = ('<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="l" t="t" r="r" b="b"/><a:pathLst>'
                    f'<a:path w="{_emu(w)}" h="{_emu(h)}"{path_fill}>{body}</a:path></a:pathLst></a:custGeom>')
        if not closed:
            fill = ""
    xfrm = f'<a:xfrm><a:off x="{_emu(x)}" y="{_emu(y)}"/><a:ext cx="{_emu(w)}" cy="{_emu(h)}"/></a:xfrm>'
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{number}" name="{name}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm}{geometry}'
            f'{fill or "<a:noFill/>"}{line}</p:spPr></p:sp>')


def _drawing_group(number, command, scale, alt):
    """A chart, diagram or connector as one named group of native shapes. Returns (xml, last id used)."""
    group_id = number
    parts, last = [], number
    for item in command["drawing"]:
        last += 1
        xml = _item_shape(last, item)
        if xml:
            parts.append(xml)
    frame = _frame(command)
    b = command["bounds"]
    inner = f'<a:chOff x="0" y="0"/><a:chExt cx="{_emu(b["width"] / scale)}" cy="{_emu(b["height"] / scale)}"/>'
    frame = frame.replace("</a:xfrm>", inner + "</a:xfrm>")
    xml = (f'<p:grpSp><p:nvGrpSpPr><p:cNvPr id="{group_id}" name="{_clean(command["name"])}" descr="{_clean(alt)}"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
           f'<p:grpSpPr>{frame}</p:grpSpPr>{"".join(parts)}</p:grpSp>')
    return xml, last


def _table_frame(number, command, scale, alt, link=""):
    """A real PowerPoint table: merged cells, header rows, fills, borders and text formatting."""
    laid, b = command["table"], command["bounds"]
    cols, rows = [c * scale for c in laid["cols"]], [r * scale for r in laid["rows"]]
    by = {(c["r"], c["c"]): c for c in laid["cells"]}
    payload = command["payload"]
    head_rows, head_cols = payload.get("header_rows", 0), payload.get("header_cols", 0)
    body = []
    for r in range(len(rows)):
        tcs = []
        for c in range(len(cols)):
            item = by.get((r, c))
            if item is None:                                   # covered by a merge: say which way
                above = any(o["r"] < r < o["r"] + o["rowspan"] and o["c"] <= c < o["c"] + o["colspan"] for o in laid["cells"])
                left = any(o["r"] <= r < o["r"] + o["rowspan"] and o["c"] < c < o["c"] + o["colspan"] for o in laid["cells"])
                flag = (' vMerge="1"' if above and not left else "") + (' hMerge="1"' if left else "")
                tcs.append(f'<a:tc{flag}><a:txBody><a:bodyPr/><a:lstStyle/><a:p/></a:txBody><a:tcPr/></a:tc>')
                continue
            paragraphs = [{"runs": [{"text": line}]} for line in item["text"].split("\n")] or [{"runs": [{"text": ""}]}]
            style = {"font_size": item["size"] * scale, "color": item["color"], "bold": item["bold"], "italic": item["italic"],
                     "underline": item["underline"], "align": item["align"], "line_spacing": 1.0}
            edge = item["border"]["all"]
            def side(tag, colour, width=9525):
                return (f'<a:{tag} w="{width}">{_color(colour)}</a:{tag}>' if colour else f'<a:{tag} w="0"><a:noFill/></a:{tag}>')
            rule = item["border"]["bottom"]
            rowrule = "#dde3e8" if item["border"]["row_rules"] else None
            borders = (side("lnL", edge) + side("lnR", edge) + side("lnT", edge) + side("lnB", edge or rule or rowrule, 12700 if rule and not edge else 9525))
            anchor = {"top": "t", "bottom": "b"}.get(item["valign"], "ctr")
            span = (f' gridSpan="{item["colspan"]}"' if item["colspan"] > 1 else "") + (f' rowSpan="{item["rowspan"]}"' if item["rowspan"] > 1 else "")
            tcs.append(f'<a:tc{span}><a:txBody><a:bodyPr/><a:lstStyle/>{_body(paragraphs, style)}</a:txBody>'
                       f'<a:tcPr marL="{_emu(6)}" marR="{_emu(6)}" marT="{_emu(3)}" marB="{_emu(3)}" anchor="{anchor}">{borders}{_color(item["fill"]) if item["fill"] else "<a:noFill/>"}</a:tcPr></a:tc>')
        body.append(f'<a:tr h="{_emu(rows[r])}">{"".join(tcs)}</a:tr>')
    flags = (' firstRow="1"' if head_rows else "") + (' firstCol="1"' if head_cols else "") + (' bandRow="1"' if payload.get("style") == "banded" else "")
    grid = "".join(f'<a:gridCol w="{_emu(w)}"/>' for w in cols)
    return (f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{number}" name="{_clean(command["name"])}" descr="{_clean(alt)}">{link}</p:cNvPr>'
            '<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{_emu(b["x"])}" y="{_emu(b["y"])}"/><a:ext cx="{_emu(sum(cols))}" cy="{_emu(sum(rows))}"/></p:xfrm>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr{flags}/><a:tblGrid>{grid}</a:tblGrid>{"".join(body)}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>')


def _transition(spec):
    kind, direction = spec.get("kind", "cut"), spec.get("direction", "left")
    across = direction in ("left", "right")
    element = {
        "fade": "<p:fade/>", "fade-black": '<p:fade thruBlk="1"/>', "dissolve": "<p:dissolve/>",
        "push": f'<p:push dir="{_SIDE[direction]}"/>', "cover": f'<p:cover dir="{_SIDE[direction]}"/>',
        "reveal": f'<p:pull dir="{_SIDE[direction]}"/>', "wipe": f'<p:wipe dir="{_SIDE[direction]}"/>',
        "split": f'<p:split orient="{"vert" if across else "horz"}" dir="out"/>',
        "blinds": f'<p:blinds dir="{"vert" if across else "horz"}"/>', "circle": "<p:circle/>",
        "diamond": "<p:diamond/>", "clock": '<p:wheel spokes="1"/>', "zoom": '<p:zoom dir="in"/>',
    }.get(kind)
    if not element:
        return ""
    duration = spec.get("duration", 0)
    speed = "fast" if duration <= 0.5 else "med" if duration <= 0.9 else "slow"
    return f'<p:transition spd="{speed}">{element}</p:transition>'


def _rels(entries):
    return (_HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="{i}" Type="{_R}/{kind}" Target="{target}"/>' for i, kind, target in entries)
            + "</Relationships>")


def _theme():
    colors = {"dk1": "000000", "lt1": "FFFFFF", "dk2": "172C25", "lt2": "EEEEEE", "accent1": "427865",
              "accent2": "C2543A", "accent3": "B79A00", "accent4": "0C71D0", "accent5": "7B4EA3",
              "accent6": "555555", "hlink": "0C71D0", "folHlink": "7B4EA3"}
    scheme = "".join(f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>' for k, v in colors.items())
    font = '<a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/>'
    fill = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    line = f'<a:ln w="9525">{fill}</a:ln>'
    effect = "<a:effectStyle><a:effectLst/></a:effectStyle>"
    return (_HEAD + f'<a:theme xmlns:a="{_A}" name="SPT"><a:themeElements><a:clrScheme name="SPT">{scheme}</a:clrScheme>'
            f'<a:fontScheme name="SPT"><a:majorFont>{font}</a:majorFont><a:minorFont>{font}</a:minorFont></a:fontScheme>'
            f'<a:fmtScheme name="SPT"><a:fillStyleLst>{fill * 3}</a:fillStyleLst><a:lnStyleLst>{line * 3}</a:lnStyleLst>'
            f'<a:effectStyleLst>{effect * 3}</a:effectStyleLst><a:bgFillStyleLst>{fill * 3}</a:bgFillStyleLst>'
            f'</a:fmtScheme></a:themeElements></a:theme>')


def to_pptx(data, assets):
    """`(bytes, ConversionReport)` for presentation `data` and its asset bytes."""
    canvas = data["canvas"]
    # PowerPoint accepts slides between 1 and 56 inches; a larger or smaller deck is scaled as a whole.
    scale = min(1.0, 4000 / max(canvas["width"], canvas["height"]))
    scale = max(scale, 72 / min(canvas["width"], canvas["height"]))
    width, height = _emu(canvas["width"] * scale), _emu(canvas["height"] * scale)
    findings, files, media, overrides = [], {}, {}, []
    slides = data["slides"]
    numbers = {slide["id"]: i + 1 for i, slide in enumerate(slides)}

    def note(item, feature, result, why):
        findings.append(ConversionFinding(item, feature, result, why))

    if data["playback"].get("music"):
        note(data["document_id"], "music", "omitted", "background music is not carried into PowerPoint")
    for index, slide in enumerate(slides, 1):
        for eid in slide["object_ids"]:
            action = data["elements"][eid].get("action") or {}
            if action.get("kind") == "sequence" and action.get("trigger") != "activate":
                note(eid, "automatic-interaction", "omitted", "Automatic events are not transferred, including hidden rule owners.")
        scene = compile_slide(data, slide["id"], authored=True)
        rels = [("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml")]
        shapes, number = [], 1

        def relate(kind, target):
            rels.append((f"rId{len(rels) + 1}", kind, target))
            return rels[-1][0]

        for command in scene["commands"]:
            if command.get("superimposed"):
                note(command["id"], "superimposed-layer", "static", "Layer rendered as a slide-local object; persistent identity and input policy are not transferred.")
            number += 1
            if scale != 1:
                for key in ("x", "y", "width", "height"):
                    command["bounds"][key] *= scale
                for run_style in [command["style"]]:
                    if type(run_style.get("font_size")) in (int, float):
                        run_style["font_size"] *= scale
            link = ""
            action = command.get("action") or {}
            target = action.get("slide_id")
            if action.get("kind") == "sequence" and action.get("trigger") == "activate":
                note(command["id"], "declarative-interaction", "omitted", "Conditional and ordered session actions are not transferred.")
            if "session_binding" in command:
                note(command["id"], "session-binding", "static", "Authored fallback shown; session values are not transferred.")
            if action.get("kind") == "return":
                note(command["id"], "history-return", "omitted", "SPT visit history and cue restoration are not transferred.")
            if target in numbers:
                link = (f'<a:hlinkClick r:id="{relate("slide", f"slide{numbers[target]}.xml")}" '
                        'action="ppaction://hlinksldjump"/>')
            kind, style, payload = command["kind"], command["style"], command["payload"]
            alt = command["accessibility"].get("alt_text") or ""
            asset_id = payload.get("asset_id")
            record = data["assets"].get(asset_id) if asset_id else None
            if kind == "sdrw" and payload.get("geometry"):
                kind = "shape"
                note(command["id"], "sdrw", "static", "DrawingML outline of the edited component. Source stays in SPT.")
            if kind in {"image","sdrw"} and record and record["media_type"] in {SDRW,SVG,"image/bmp","image/webp"}:
                mime, raw = preview_bytes(assets[asset_id],record["media_type"])
                if mime==SVG:
                    extension="svg"
                    note(command["id"], kind, "static", "Vector preview for SVG-capable readers. Source drawing stays in SPT.")
                else:
                    from PIL import Image
                    from .spt_visual import inspect_visual
                    inspect_visual("picture."+mime.split("/")[1],raw)
                    with Image.open(io.BytesIO(raw)) as image:
                        stream=io.BytesIO()
                        image.convert("RGBA").save(stream,"PNG")
                        raw=stream.getvalue()
                    extension="png"
                    note(command["id"], kind, "static", "First frame converted to PNG.")
                name=f"{asset_id}.{extension}"
                media[name]=raw
                shapes.append(_picture(number, command, raw, relate("image", f"../media/{name}"), link, alt, note))
                continue
            if kind == "image" and record and record["media_type"] in _PICTURE:
                name = f"{asset_id}.{_PICTURE[record['media_type']]}"
                media[name] = assets[asset_id]
                shapes.append(_picture(number, command, assets[asset_id], relate("image", f"../media/{name}"), link, alt, note))
                continue
            opacity = style.get("opacity", 1)
            opacity = opacity if type(opacity) in (int, float) else 1
            if kind == "text":
                shapes.append(_text_shape(number, command["name"], _frame(command), "rect", _fill_xml(style, None, opacity), "",
                                          payload.get("paragraphs", []), style, link, alt, note, command["id"], None, _effects_xml(style, note, command["id"])))
                continue
            if kind == "shape":
                shape = payload.get("shape", "rectangle")
                geometry = {"rectangle": "rect", "ellipse": "ellipse", "triangle": "triangle"}.get(shape)
                if geometry is None:
                    geometry = "rect"
                    if not payload.get("geometry"):
                        note(command["id"], "shape", "approximate", "drawn as a rectangle")
                if payload.get("geometry"):
                    geometry = [payload["geometry"], *payload.get("contours", [])]
                if "paragraphs" in payload:
                    style={"vertical_align":"middle","align":"center","padding":6,**style}
                line = _line_xml(style, opacity)
                frame = payload.get("text_frame")
                w, h = command["bounds"]["width"], command["bounds"]["height"]
                inside = (frame["x"] * w, frame["y"] * h, (1 - frame["x"] - frame["width"]) * w, (1 - frame["y"] - frame["height"]) * h) if frame else None
                shapes.append(_text_shape(number, command["name"], _frame(command), geometry,
                                          _fill_xml(style, "#427865", opacity), line, payload.get("paragraphs",[]), style, link, alt, note, command["id"], inside,
                                          _effects_xml(style, note, command["id"])))
                continue
            if kind == "table" and command.get("table"):
                shapes.append(_table_frame(number, command, scale, alt, link))
                if command["transform"]["rotation"] % 360:
                    note(command["id"], "table", "approximate", "PowerPoint tables cannot be turned; the table is kept upright.")
                continue
            if kind in ("chart", "diagram", "connector") and command.get("drawing"):
                xml, number = _drawing_group(number, command, scale, alt)
                shapes.append(xml)
                note(command["id"], kind, "approximate", {
                    "chart": "Drawn as grouped shapes: the picture is exact but PowerPoint has no chart data to edit. The data stays in the SPT file.",
                    "diagram": "Drawn as grouped shapes: the picture is exact but PowerPoint does not keep the diagram's structure. It stays in the SPT file.",
                    "connector": "Drawn as a line: PowerPoint will not keep it attached to the objects it joins."}[kind])
                continue
            lines = [alt or kind]
            note(command["id"], kind, "approximate", "written as text")
            shapes.append(_text_shape(number, command["name"], _frame(command), "rect", "", "",
                                      [{"runs": [{"text": text}]} for text in lines],
                                      {"font_size": 14 * scale}, link, alt))
        if slide["timeline"]["tracks"]:
            if any(t["property"] == "morph" for t in slide["timeline"]["tracks"]):
                note(slide["id"], "morph", "omitted", "Morph objects retained in the authored state without interpolation")
            paths = any(t["property"] in ("path_x", "path_y") for t in slide["timeline"]["tracks"])
            note(slide["id"], "animation", "omitted",
                 "object effects" + (" and motion paths" if paths else "") + " are not carried into PowerPoint")
        spec = slide["transition"]
        if spec.get("kind") == "morph":
            note(slide["id"], "transition", "approximate", "SPT morph links and geometry exported as a Fade transition")
            spec = {**spec, "kind": "fade"}
        transition = _transition(spec)
        if spec.get("kind", "cut") != "cut" and not transition:
            note(slide["id"], "transition", "omitted", f"PowerPoint has no {spec['kind']} transition")
        if spec.get("sound") or any(t.get("sound") for t in slide["timeline"]["tracks"]):
            note(slide["id"], "sound", "omitted", "sounds are not carried into PowerPoint")
        background = _color(scene["background"].get("fill"), "#ffffff")
        hidden = ' show="0"' if slide["hidden"] else ""
        notes = [n if isinstance(n, str) else str(n.get("text", "")) for n in slide["notes"]]
        if any(notes):
            relate("notesSlide", f"../notesSlides/notesSlide{index}.xml")
            body = _body([{"runs": [{"text": line}]} for line in "\n".join(notes).split("\n")], {"font_size": 12,
                                                                                                 "color": "#000000"})
            files[f"ppt/notesSlides/notesSlide{index}.xml"] = (
                _HEAD + f'<p:notes {_NS}><p:cSld><p:spTree>{_GROUP}<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/>'
                '<p:cNvSpPr/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/>'
                f'<a:lstStyle/>{body}</p:txBody></p:sp></p:spTree></p:cSld></p:notes>')
            files[f"ppt/notesSlides/_rels/notesSlide{index}.xml.rels"] = _rels([
                ("rId1", "notesMaster", "../notesMasters/notesMaster1.xml"),
                ("rId2", "slide", f"../slides/slide{index}.xml")])
            overrides.append((f"/ppt/notesSlides/notesSlide{index}.xml", "presentationml.notesSlide+xml"))
        files[f"ppt/slides/slide{index}.xml"] = (
            _HEAD + f'<p:sld {_NS}{hidden}><p:cSld name="{_clean(slide["title"])}"><p:bg><p:bgPr>{background}<a:effectLst/>'
            f'</p:bgPr></p:bg><p:spTree>{_GROUP}{"".join(shapes)}</p:spTree></p:cSld>'
            f'<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>{transition}</p:sld>')
        files[f"ppt/slides/_rels/slide{index}.xml.rels"] = _rels(rels)
        overrides.append((f"/ppt/slides/slide{index}.xml", "presentationml.slide+xml"))

    tree = f"<p:cSld><p:spTree>{_GROUP}</p:spTree></p:cSld>"
    count = len(slides)
    files["ppt/theme/theme1.xml"] = _theme()
    files["ppt/theme/theme2.xml"] = _theme()
    files["ppt/slideMasters/slideMaster1.xml"] = (
        _HEAD + f'<p:sldMaster {_NS}>{tree}<p:clrMap {_CLRMAP}/><p:sldLayoutIdLst>'
        '<p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>')
    files["ppt/slideMasters/_rels/slideMaster1.xml.rels"] = _rels([
        ("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", "theme", "../theme/theme1.xml")])
    files["ppt/slideLayouts/slideLayout1.xml"] = (
        _HEAD + f'<p:sldLayout {_NS} type="blank">{tree}<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
    files["ppt/slideLayouts/_rels/slideLayout1.xml.rels"] = _rels([
        ("rId1", "slideMaster", "../slideMasters/slideMaster1.xml")])
    files["ppt/notesMasters/notesMaster1.xml"] = _HEAD + f"<p:notesMaster {_NS}>{tree}<p:clrMap {_CLRMAP}/></p:notesMaster>"
    files["ppt/notesMasters/_rels/notesMaster1.xml.rels"] = _rels([("rId1", "theme", "../theme/theme2.xml")])
    ids = "".join(f'<p:sldId id="{256 + i}" r:id="rId{i + 3}"/>' for i in range(count))
    files["ppt/presentation.xml"] = (
        _HEAD + f'<p:presentation {_NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        '<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst>'
        f'<p:sldIdLst>{ids}</p:sldIdLst><p:sldSz cx="{width}" cy="{height}"/><p:notesSz cx="6858000" cy="9144000"/>'
        "</p:presentation>")
    files["ppt/_rels/presentation.xml.rels"] = _rels(
        [("rId1", "slideMaster", "slideMasters/slideMaster1.xml"),
         ("rId2", "notesMaster", "notesMasters/notesMaster1.xml")]
        + [(f"rId{i + 3}", "slide", f"slides/slide{i + 1}.xml") for i in range(count)]
        + [(f"rId{count + 3}", "theme", "theme/theme1.xml")])
    files["docProps/core.xml"] = (
        _HEAD + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        f'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{_clean(data["title"])}</dc:title></cp:coreProperties>')
    files["_rels/.rels"] = (
        _HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rId1" Type="{_R}/officeDocument" Target="ppt/presentation.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
        'Target="docProps/core.xml"/></Relationships>')
    overrides = [
        ("/ppt/presentation.xml", "presentationml.presentation.main+xml"),
        ("/ppt/slideMasters/slideMaster1.xml", "presentationml.slideMaster+xml"),
        ("/ppt/slideLayouts/slideLayout1.xml", "presentationml.slideLayout+xml"),
        ("/ppt/notesMasters/notesMaster1.xml", "presentationml.notesMaster+xml"),
        ("/ppt/theme/theme1.xml", "theme+xml"), ("/ppt/theme/theme2.xml", "theme+xml"), *overrides]
    types = "".join(f'<Override PartName="{part}" ContentType="{_KIND}{kind}"/>' for part, kind in overrides)
    files["[Content_Types].xml"] = (
        _HEAD + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
        '<Default Extension="svg" ContentType="image/svg+xml"/>'
        '<Default Extension="jpg" ContentType="image/jpeg"/><Default Extension="gif" ContentType="image/gif"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        f"{types}</Types>")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files, key=lambda n: (n != "[Content_Types].xml", n)):
            archive.writestr(name, files[name])
        for name, raw in sorted(media.items()):
            archive.writestr(f"ppt/media/{name}", raw)
    return output.getvalue(), ConversionReport("spt", "pptx", tuple(findings))

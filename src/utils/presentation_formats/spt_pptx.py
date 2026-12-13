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


def _body(paragraphs, style):
    out = []
    for paragraph in paragraphs:
        own = paragraph.get("style") or {}
        align = _ALIGN.get(own.get("align", style.get("align")))
        attr = f' algn="{align}"' if align else ""
        line = int(100000*style.get("line_spacing",1.15))
        gap = int(100*style.get("paragraph_spacing",0))
        out.append(f'<a:p><a:pPr{attr}><a:lnSpc><a:spcPct val="{line}"/></a:lnSpc>'
                   f'<a:spcAft><a:spcPts val="{gap}"/></a:spcAft></a:pPr>')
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
            props = (f' u="{underline}" strike="{strike}" spc="{spacing}"'
                     f' lang="en-US" sz="{int(min(4000, max(1, size)) * 100)}"'
                     f' b="{int(bold)}" i="{int(merged.get("italic") is True)}" dirty="0"')
            inner = _color(merged.get("color"), "#172c25", merged.get("opacity", 1)) + f'<a:latin typeface="{font}"/>'
            last = f"<a:endParaRPr{props}>{inner}</a:endParaRPr>"
            if run.get("text"):
                out.append(f"<a:r><a:rPr{props}>{inner}</a:rPr><a:t>{_clean(run['text'])}</a:t></a:r>")
        out.append(last + "</a:p>")
    return "".join(out) or "<a:p/>"


def _drawing_geometry(geometry):
    """Map a normalized outline into a resizable DrawingML path with its own coordinate system."""
    if isinstance(geometry, str):
        return f'<a:prstGeom prst="{geometry}"><a:avLst/></a:prstGeom>'
    size = 100000
    segments = []
    for index, v in enumerate(geometry["vertices"]):
        kind = "moveTo" if not index else "cubicBezTo" if "dx" in v else "quadBezTo" if "cx" in v else "lnTo"
        pairs = (("cx", "cy"), ("dx", "dy"), ("x", "y"))
        points = "".join(f'<a:pt x="{round(v[x]*size)}" y="{round(v[y]*size)}"/>' for x,y in pairs if x in v)
        segments.append(f"<a:{kind}>{points}</a:{kind}>")
    if geometry["closed"]:
        segments.append("<a:close/>")
    fill = "norm" if geometry["closed"] else "none"
    return ('<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="l" t="t" r="r" b="b"/>'
            f'<a:pathLst><a:path w="{size}" h="{size}" fill="{fill}">{"".join(segments)}</a:path></a:pathLst></a:custGeom>')


def _text_shape(number, name, xfrm, geometry, fill, line, paragraphs, style, link="", alt=""):
    pad = _emu(style.get("padding",0))
    anchor = {"top":"t","middle":"ctr","bottom":"b"}.get(style.get("vertical_align"),"t")
    fit = "normAutofit" if style.get("text_fit")=="auto" else "noAutofit"
    wrap = "none" if style.get("wrap") is False else "square"
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{number}" name="{_clean(name)}" descr="{_clean(alt)}">{link}</p:cNvPr>'
            f'<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm}{_drawing_geometry(geometry)}'
            f'{fill or "<a:noFill/>"}{line}</p:spPr><p:txBody><a:bodyPr wrap="{wrap}" lIns="{pad}" tIns="{pad}" rIns="{pad}" '
            f'bIns="{pad}" anchor="{anchor}"><a:{fit}/></a:bodyPr><a:lstStyle/>{_body(paragraphs, style)}</p:txBody></p:sp>')


def _picture(number, command, raw, rel, link, alt):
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
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="{number}" name="{_clean(command["name"])}" descr="{_clean(alt)}">{link}'
            f'</p:cNvPr><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="{rel}">{alpha}</a:blip>'
            f'<a:srcRect{source}/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>{_frame(command, box)}'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')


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
        scene = compile_slide(data, slide["id"], authored=True)
        rels = [("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml")]
        shapes, number = [], 1

        def relate(kind, target):
            rels.append((f"rId{len(rels) + 1}", kind, target))
            return rels[-1][0]

        for command in scene["commands"]:
            number += 1
            if scale != 1:
                for key in ("x", "y", "width", "height"):
                    command["bounds"][key] *= scale
                for run_style in [command["style"]]:
                    if type(run_style.get("font_size")) in (int, float):
                        run_style["font_size"] *= scale
            link = ""
            target = (command.get("action") or {}).get("slide_id")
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
                shapes.append(_picture(number, command, raw, relate("image", f"../media/{name}"), link, alt))
                continue
            if kind == "image" and record and record["media_type"] in _PICTURE:
                name = f"{asset_id}.{_PICTURE[record['media_type']]}"
                media[name] = assets[asset_id]
                shapes.append(_picture(number, command, assets[asset_id], relate("image", f"../media/{name}"), link, alt))
                continue
            opacity = style.get("opacity", 1)
            opacity = opacity if type(opacity) in (int, float) else 1
            if kind == "text":
                shapes.append(_text_shape(number, command["name"], _frame(command), "rect", _color(style.get("fill")), "",
                                          payload.get("paragraphs", []), style, link, alt))
                continue
            if kind == "shape":
                shape = payload.get("shape", "rectangle")
                geometry = {"rectangle": "rect", "ellipse": "ellipse", "triangle": "triangle"}.get(shape)
                if geometry is None:
                    geometry = "rect"
                    note(command["id"], "shape", "approximate", "drawn as a rectangle")
                if payload.get("geometry"):
                    geometry = payload["geometry"]
                    if payload.get("contours"):
                        note(command["id"], "geometry", "approximate", "Only the main outline is included in PowerPoint")
                if "paragraphs" in payload:
                    style={"vertical_align":"middle","align":"center","padding":6,**style}
                stroke = _color(style.get("stroke"), None, opacity)
                line = f'<a:ln w="{_emu(style.get("stroke_width",1))}">{stroke}</a:ln>' if stroke else "<a:ln><a:noFill/></a:ln>"
                shapes.append(_text_shape(number, command["name"], _frame(command), geometry,
                                          _color(style.get("fill"), "#427865", opacity), line, payload.get("paragraphs",[]), style, link, alt))
                continue
            if kind == "table":
                lines = ["\t".join(str(v.get("text", "") if isinstance(v, dict) else v) for v in row)
                         for row in payload.get("rows", [])]
            else:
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

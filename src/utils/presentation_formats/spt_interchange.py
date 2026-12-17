"""Static interchange with explicit feature-level conversion findings."""
from __future__ import annotations

import html
import itertools
import base64
import re
from . import spt_paint
from .spt_visual import preview_bytes

from .spt_rendering import compile_slide
from .spt_types import ConversionFinding, ConversionReport
from .utils.spt_errors import ConversionLossError


def slide_to_svg(document, slide_id, *, strict=False, reduced_motion=True, assets=None):
    scene = compile_slide(document, slide_id, authored=reduced_motion)
    width, height = scene["canvas"]["width"], scene["canvas"]["height"]
    findings = []; body = []; counter = itertools.count(1)
    slide = next(s for s in document["slides"] if s["id"] == slide_id)
    for track in slide["timeline"]["tracks"]:
        findings.append(ConversionFinding(track["target_id"], "animation", "static", "SVG stores one visual state"))
    if slide["transition"]["kind"] != "cut":
        findings.append(ConversionFinding(slide_id, "transition", "omitted", "single-slide SVG has no slide transition"))
    for eid in slide["object_ids"]:
        if "action" in document["elements"][eid]:
            kind = document["elements"][eid]["action"].get("kind")
            action = document["elements"][eid]["action"]
            feature = {"return": "history-return", "sequence": "declarative-interaction"}.get(kind, "slide-link")
            if kind == "sequence" and action.get("trigger") != "activate":
                feature = "automatic-interaction"
            findings.append(ConversionFinding(eid, feature, "omitted", "a standalone SVG cannot execute presentation interactions"))
    for eid in slide["object_ids"]:
        if "session_binding" in document["elements"][eid]:
            findings.append(ConversionFinding(eid, "session-binding", "static", "Authored fallback shown; session values are not transferred."))
    bg = scene["background"].get("fill", document["theme"]["colors"].get("background", "#ffffff"))
    if not isinstance(bg,str) or not re.fullmatch(r"#[a-fA-F0-9]{3,8}",bg):
        bg="#ffffff"
    body.append(f'<rect width="100%" height="100%" fill="{html.escape(str(bg))}"/>')
    for command in scene["commands"]:
        if command.get("superimposed"):
            findings.append(ConversionFinding(command["id"], "superimposed-layer", "static", "Authored visible layer; runtime persistence and input policy are not transferred."))
        b, style, payload = command["bounds"], command["style"], command["payload"]
        opacity = style.get("opacity", 1)
        opacity = min(1, max(0, opacity)) if type(opacity) in (float, int) else 1
        def paint(k, default):
            v=style.get(k)
            return v if isinstance(v,str) and re.fullmatch(r"#[a-fA-F0-9]{3,8}",v) else default
        t=command["transform"]
        w,h=b["width"],b["height"]
        blend = f' style="mix-blend-mode:{style["blend"]}"' if style.get("blend") in spt_paint.BLENDS[1:] else ""
        body.append(f'<g transform="translate({b["x"]} {b["y"]}) rotate({t["rotation"]}) '
                    f'scale({t["scale_x"]} {t["scale_y"]})" opacity="{opacity}"{blend}>')
        defs, ids = [], iter(f"spt{next(counter)}" for _ in range(8))
        effects = spt_paint.uses_effects(style)
        if effects:
            ident = next(ids)
            defs.append(spt_paint.filter_xml(ident, style, w, h))
            body.append(f'<g filter="url(#{ident})">')
        shown_from = len(body)
        kind = command["kind"]
        if kind == "sdrw" and payload.get("geometry"):
            kind = "shape"
            findings.append(ConversionFinding(command["id"],"sdrw","static","The slide outline is exported without source layers."))
        if kind=="shape":
            stroke_width = style.get("stroke_width", 1)
            stroke_width = stroke_width if type(stroke_width) in (float, int) else 1
            fill_ref = paint("fill","#427865")
            if isinstance(style.get("fill_paint"), dict):
                ident = next(ids)
                defs.append(spt_paint.paint_server(ident, style["fill_paint"]))
                fill_ref = f"url(#{ident})"
            attrs = (f'fill="{fill_ref}" stroke="{paint("stroke","none")}" '
                     f'stroke-width="{stroke_width}" {spt_paint.stroke_attrs(style, stroke_width)}')
            shape = payload.get("shape","rectangle")
            g = payload.get("geometry")
            if g:
                from .spt_interpolation import outline_path
                route = [outline_path(contour, w, h) for contour in [g, *payload.get("contours", [])]]
                body.append(f'<path d="{" ".join(route)}" fill-rule="evenodd" {attrs}/>')
            elif shape=="ellipse":
                body.append(f'<ellipse cx="{w/2}" cy="{h/2}" rx="{w/2}" ry="{h/2}" {attrs}/>')
            elif shape=="triangle":
                body.append(f'<polygon points="{w/2},0 {w},{h} 0,{h}" {attrs}/>')
            else:
                body.append(f'<rect width="{w}" height="{h}" {attrs}/>')
                if shape!="rectangle": findings.append(ConversionFinding(command["id"],"shape","approximate","rectangle"))
        if kind in ("shape","text") and "paragraphs" in payload:
            size = style.get("font_size",24)
            size = size if type(size) in (int,float) and size>0 else 24
            from .spt_richtext import list_labels
            paragraphs = payload["paragraphs"]
            labels = list_labels(paragraphs)
            # One row per drawn line: a paragraph, or a part of one when a run holds a line break.
            rows = []
            for index, paragraph in enumerate(paragraphs):
                row = {"paragraph": index, "pieces": []}
                rows.append(row)
                for run in paragraph["runs"]:
                    parts = run["text"].split("\n")
                    for number, part in enumerate(parts):
                        if number:
                            row = {"paragraph": index, "pieces": [], "continued": True}
                            rows.append(row)
                        row["pieces"].append((run, part))
            lines = rows
            pad=style.get("padding",6 if kind=="shape" else 0)
            pitch=size*style.get("line_spacing",1.15)+style.get("paragraph_spacing",0)
            align=style.get("align","center" if kind=="shape" else "left")
            inside=payload.get("text_frame") if kind=="shape" else None       # the part of a preset's box inside its outline
            ox,oy,tw,th=(inside["x"]*w,inside["y"]*h,inside["width"]*w,inside["height"]*h) if inside else (0,0,w,h)
            x,anchor={"center":(ox+tw/2,"middle"),"right":(ox+tw-pad,"end")}.get(align,(ox+pad,"start"))
            vertical=style.get("vertical_align","middle" if kind=="shape" else "top")
            y=oy+{"middle":(th-pitch*len(lines))/2,"bottom":th-pad-pitch*len(lines)}.get(vertical,pad)
            font=html.escape(str(style.get("font_family","Arial")))
            for i,row in enumerate(rows):
                own = paragraphs[row["paragraph"]].get("style") or {}
                px = x + (own.get("indent", 0) if anchor == "start" else 0)
                spans = []
                if labels[row["paragraph"]] and not row.get("continued"):
                    spans.append(html.escape(labels[row["paragraph"]] + " "))
                for run, part in row["pieces"]:
                    rs = run.get("style") or {}
                    attrs = []
                    if rs.get("bold") or rs.get("font_weight", 400) >= 600: attrs.append('font-weight="bold"')
                    if rs.get("italic") is True: attrs.append('font-style="italic"')
                    deco = " ".join(n for k, n in (("underline", "underline"), ("strike", "line-through")) if rs.get(k))
                    if deco: attrs.append(f'text-decoration="{deco}"')
                    if rs.get("font_size"): attrs.append(f'font-size="{float(rs["font_size"])}"')
                    if rs.get("font_family"): attrs.append(f'font-family="{html.escape(str(rs["font_family"]))}"')
                    if rs.get("color"): attrs.append(f'fill="{html.escape(str(rs["color"]))}"')
                    if rs.get("script") in ("super", "sub"):
                        attrs.append(f'baseline-shift="{rs["script"]}" font-size="{float(rs.get("font_size", size))*.7}"')
                    spans.append(f'<tspan {" ".join(attrs)}>{html.escape(part)}</tspan>' if attrs else html.escape(part))
                direction = ' direction="rtl" unicode-bidi="plaintext"' if own.get("direction") == "rtl" else ""
                body.append(f'<text x="{px}" y="{y+size+pitch*i}" text-anchor="{anchor}" font-family="{font}"{direction} '
                            f'font-size="{size}" fill="{paint("color","#111827")}" xml:space="preserve">{"".join(spans)}</text>')
            lost = sorted({k for p in paragraphs for r in p["runs"] for k in (r.get("style") or {}) if k in ("highlight", "link")} |
                          ({"columns"} if style.get("columns", 1) > 1 else set()))
            if lost:
                findings.append(ConversionFinding(command["id"],"text formatting","approximate","Static SVG leaves out " + ", ".join(lost) + "."))
            if kind=="shape" or style.get("text_fit"):
                findings.append(ConversionFinding(command["id"],"text layout","approximate","Static SVG uses explicit lines without automatic fitting."))
        elif kind in ("image","sdrw") and assets and payload.get("asset_id") in assets:
            key=payload["asset_id"]
            mime,raw=preview_bytes(assets[key],document["assets"][key]["media_type"])
            extra = ""
            if style.get("adjust"):
                ident = next(ids)
                defs.append(spt_paint.adjust_filter_xml(ident, style["adjust"]))
                extra += f' filter="url(#{ident})"'
            picture = f'<image width="{w}" height="{h}" href="data:{mime};base64,{base64.b64encode(raw).decode()}"{extra}/>'
            if style.get("mask"):
                ident = next(ids)
                defs.append(f'<clipPath id="{ident}"><path d="{spt_paint.mask_path(style["mask"], w, h)}"/></clipPath>')
                picture = f'<g clip-path="url(#{ident})">{picture}</g>'
            body.append(picture)
            if kind=="sdrw" or "crop" in payload:
                findings.append(ConversionFinding(command["id"],kind,"static","Full source preview without editable geometry or crop."))
        elif kind in ("chart","diagram","connector") and command.get("drawing"):
            from .spt_draw import to_svg
            body.append(f'<title>{html.escape(command["accessibility"].get("alt_text") or kind)}</title>' + to_svg(command["drawing"]))
        elif kind == "table" and command.get("table"):
            from .spt_tables import drawing as table_drawing
            from .spt_draw import to_svg
            body.append(to_svg(table_drawing(payload, w, h)))
        elif kind not in ("shape","text"):
            findings.append(ConversionFinding(command["id"],kind,"static","rendered as an accessible placeholder"))
            alt = command["accessibility"].get("alt_text") or kind
            body.append(f'<rect width="{w}" height="{h}" fill="#e5e7eb"/><text x="6" y="20">{html.escape(alt)}</text>')
        shown = body[shown_from:]
        if effects:
            body.append("</g>")
        reflection = style.get("reflection")
        if isinstance(reflection, dict):
            r = {**spt_paint.REFLECTION, **reflection}
            grade, mask = next(ids), next(ids)
            top = h * (1 - r["size"])
            defs.append(f'<linearGradient id="{grade}" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#fff" stop-opacity="{r["opacity"]:g}"/>'
                        f'<stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>'
                        f'<mask id="{mask}" maskUnits="userSpaceOnUse" x="-4" y="{top:g}" width="{w + 8:g}" height="{h * r["size"]:g}">'
                        f'<rect x="-4" y="{top:g}" width="{w + 8:g}" height="{h * r["size"]:g}" fill="url(#{grade})"/></mask>')
            body.append(f'<g transform="translate(0 {2 * h + r["gap"]:g}) scale(1 -1)"><g mask="url(#{mask})">{"".join(shown)}</g></g>')
        body.append("</g>")
        if defs:
            body.append("<defs>" + "".join(defs) + "</defs>")
    report = ConversionReport("spt", "svg", tuple(findings))
    if strict and not report.exact: raise ConversionLossError("strict SVG conversion would be lossy", context=report.as_dict())
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}pt" height="{height}pt" '
           f'viewBox="0 0 {width} {height}">' + "".join(body) + "</svg>")
    return svg.encode("utf-8"), report


def capabilities():
    return {"native": {"read": True, "write": True, "editable": True},
            "editor": {"entry_point": "python -m applications.spt", "arrange": True, "undo_redo": True},
            "playback": {"manual": True, "slide_links": True, "history_return": True, "declarative_interactions": True, "presenter_notes": True,
                         "hidden_slides": True, "reduced_motion": True},
            "svg": {"write": True, "static": True},
            "pptx": {"read": False, "write": True, "static": True, "editable": True},
            "odp": {"read": False, "write": False, "reason": "adapter not implemented"},
            "pdf": {"write": False, "reason": "renderer backend not implemented"}}

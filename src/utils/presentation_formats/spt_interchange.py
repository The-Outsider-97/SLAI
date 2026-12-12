"""Static interchange with explicit feature-level conversion findings."""
from __future__ import annotations

import html
import base64
import re
from .spt_visual import preview_bytes

from .spt_rendering import compile_slide
from .spt_types import ConversionFinding, ConversionReport
from .utils.spt_errors import ConversionLossError


def slide_to_svg(document, slide_id, *, strict=False, reduced_motion=True, assets=None):
    scene = compile_slide(document, slide_id, authored=reduced_motion)
    width, height = scene["canvas"]["width"], scene["canvas"]["height"]
    findings = []; body = []
    slide = next(s for s in document["slides"] if s["id"] == slide_id)
    for track in slide["timeline"]["tracks"]:
        findings.append(ConversionFinding(track["target_id"], "animation", "static", "SVG stores one visual state"))
    if slide["transition"]["kind"] != "cut":
        findings.append(ConversionFinding(slide_id, "transition", "omitted", "single-slide SVG has no slide transition"))
    for eid in slide["object_ids"]:
        if "action" in document["elements"][eid]:
            findings.append(ConversionFinding(eid, "slide-link", "omitted", "a standalone SVG has no deck navigation"))
    bg = scene["background"].get("fill", document["theme"]["colors"].get("background", "#ffffff"))
    if not isinstance(bg,str) or not re.fullmatch(r"#[a-fA-F0-9]{3,8}",bg):
        bg="#ffffff"
    body.append(f'<rect width="100%" height="100%" fill="{html.escape(str(bg))}"/>')
    for command in scene["commands"]:
        b, style, payload = command["bounds"], command["style"], command["payload"]
        opacity = style.get("opacity", 1)
        opacity = min(1, max(0, opacity)) if type(opacity) in (float, int) else 1
        def paint(k, default):
            v=style.get(k)
            return v if isinstance(v,str) and re.fullmatch(r"#[a-fA-F0-9]{3,8}",v) else default
        t=command["transform"]
        w,h=b["width"],b["height"]
        body.append(f'<g transform="translate({b["x"]} {b["y"]}) rotate({t["rotation"]}) '
                    f'scale({t["scale_x"]} {t["scale_y"]})" opacity="{opacity}">')
        kind = command["kind"]
        if kind == "sdrw" and payload.get("geometry"):
            kind = "shape"
            findings.append(ConversionFinding(command["id"],"sdrw","static","The slide outline is exported without source layers."))
        if kind=="shape":
            stroke_width = style.get("stroke_width", 1)
            stroke_width = stroke_width if type(stroke_width) in (float, int) else 1
            attrs = (f'fill="{paint("fill","#427865")}" stroke="{paint("stroke","none")}" '
                     f'stroke-width="{stroke_width}"')
            shape = payload.get("shape","rectangle")
            g = payload.get("geometry")
            if g:
                route=[]
                for i,v in enumerate(g["vertices"]):
                    route.append(("M" if not i else "C" if "dx" in v else "Q" if "cx" in v else "L")+
                                 " ".join(str(v[key]*scale) for key,scale in
                                          (("cx",w),("cy",h),("dx",w),("dy",h),("x",w),("y",h)) if key in v))
                if g["closed"]: route.append("Z")
                body.append(f'<path d="{" ".join(route)}" {attrs}/>')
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
            lines = ["".join(r["text"] for r in p["runs"]) for p in payload["paragraphs"]]
            pad=style.get("padding",6 if kind=="shape" else 0)
            pitch=size*style.get("line_spacing",1.15)+style.get("paragraph_spacing",0)
            align=style.get("align","center" if kind=="shape" else "left")
            x,anchor={"center":(w/2,"middle"),"right":(w-pad,"end")}.get(align,(pad,"start"))
            vertical=style.get("vertical_align","middle" if kind=="shape" else "top")
            y={"middle":(h-pitch*len(lines))/2,"bottom":h-pad-pitch*len(lines)}.get(vertical,pad)
            font=html.escape(str(style.get("font_family","Arial")))
            for i,line in enumerate(lines):
                body.append(f'<text x="{x}" y="{y+size+pitch*i}" text-anchor="{anchor}" font-family="{font}" '
                            f'font-size="{size}" fill="{paint("color","#111827")}">{html.escape(line)}</text>')
            if kind=="shape" or style.get("text_fit"):
                findings.append(ConversionFinding(command["id"],"text layout","approximate","Static SVG uses explicit lines without automatic fitting."))
        elif kind in ("image","sdrw") and assets and payload.get("asset_id") in assets:
            key=payload["asset_id"]
            mime,raw=preview_bytes(assets[key],document["assets"][key]["media_type"])
            body.append(f'<image width="{w}" height="{h}" href="data:{mime};base64,{base64.b64encode(raw).decode()}"/>')
            if kind=="sdrw" or "crop" in payload:
                findings.append(ConversionFinding(command["id"],kind,"static","Full source preview without editable geometry or crop."))
        elif kind not in ("shape","text"):
            findings.append(ConversionFinding(command["id"],kind,"static","rendered as an accessible placeholder"))
            alt = command["accessibility"].get("alt_text") or kind
            body.append(f'<rect width="{w}" height="{h}" fill="#e5e7eb"/><text x="6" y="20">{html.escape(alt)}</text>')
        body.append("</g>")
    report = ConversionReport("spt", "svg", tuple(findings))
    if strict and not report.exact: raise ConversionLossError("strict SVG conversion would be lossy", context=report.as_dict())
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}pt" height="{height}pt" '
           f'viewBox="0 0 {width} {height}">' + "".join(body) + "</svg>")
    return svg.encode("utf-8"), report


def capabilities():
    return {"native": {"read": True, "write": True, "editable": True},
            "editor": {"entry_point": "python -m applications.spt", "arrange": True, "undo_redo": True},
            "playback": {"manual": True, "slide_links": True, "presenter_notes": True,
                         "hidden_slides": True, "reduced_motion": True},
            "svg": {"write": True, "static": True},
            "pptx": {"read": False, "write": True, "static": True, "editable": True},
            "odp": {"read": False, "write": False, "reason": "adapter not implemented"},
            "pdf": {"write": False, "reason": "renderer backend not implemented"}}

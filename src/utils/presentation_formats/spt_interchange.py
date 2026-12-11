"""Static interchange with explicit feature-level conversion findings."""
from __future__ import annotations

import html

from .spt_rendering import compile_slide
from .spt_types import ConversionFinding, ConversionReport
from .utils.spt_errors import ConversionLossError


def slide_to_svg(document, slide_id, *, strict=False, reduced_motion=True):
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
    body.append(f'<rect width="100%" height="100%" fill="{html.escape(str(bg))}"/>')
    for command in scene["commands"]:
        b, style, payload = command["bounds"], command["style"], command["payload"]
        opacity = style.get("opacity", 1)
        opacity = min(1, max(0, opacity)) if type(opacity) in (float, int) else 1
        fill = style.get("fill", "none")
        if command["kind"] == "text":
            size = style.get("font_size", 24)
            size = size if type(size) in (int, float) and size > 0 else 24
            text = "\n".join("".join(str(r.get("text", "")) for r in p.get("runs", []))
                               for p in payload.get("paragraphs", []))
            body.append(f'<text x="{b["x"]}" y="{b["y"] + size}" '
                        f'font-size="{size}" fill="{html.escape(str(style.get("color", "#111827")))}" '
                        f'opacity="{opacity}">{html.escape(text)}</text>')
        elif command["kind"] == "shape":
            paint = f'fill="{html.escape(str(fill))}" opacity="{opacity}"'
            x, y, w, h = (b[k] for k in ("x", "y", "width", "height"))
            shape = payload.get("shape", "rectangle")
            if shape == "ellipse":
                body.append(f'<ellipse cx="{x+w/2}" cy="{y+h/2}" rx="{w/2}" ry="{h/2}" {paint}/>')
            elif shape == "triangle":
                body.append(f'<polygon points="{x+w/2},{y} {x+w},{y+h} {x},{y+h}" {paint}/>')
            else:
                body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {paint}/>')
                if shape != "rectangle":
                    findings.append(ConversionFinding(command["id"], "shape", "approximate", "rendered as a rectangle"))
        else:
            findings.append(ConversionFinding(command["id"], command["kind"], "static",
                                               "rendered as an accessible placeholder"))
            alt = command["accessibility"].get("alt_text") or command["kind"]
            body.append(f'<rect x="{b["x"]}" y="{b["y"]}" width="{b["width"]}" height="{b["height"]}" fill="#e5e7eb"/>'
                        f'<text x="{b["x"]+6}" y="{b["y"]+20}" font-size="14">{html.escape(alt)}</text>')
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
            "pptx": {"read": False, "write": False, "reason": "adapter not implemented"},
            "odp": {"read": False, "write": False, "reason": "adapter not implemented"},
            "pdf": {"write": False, "reason": "renderer backend not implemented"}}

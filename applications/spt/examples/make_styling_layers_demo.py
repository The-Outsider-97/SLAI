"""Rebuild examples/styling-and-layers.spt. Run from the repository root:

    python -m applications.spt.examples.make_styling_layers_demo

Three slides: gradients and patterns, strokes and effects (with a theme-token gradient), and a stack of overlapping objects with a group,
a hidden-while-editing guide and a locked backdrop, to try the Objects & Layers panel. Made with the same operations the editor sends.
"""
import base64
import uuid
from pathlib import Path

from src.utils.spt import SPTDocument

HERE = Path(__file__).parent
PIXEL = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def eid():
    return str(uuid.uuid4())


def stops(*colours):
    return [{"offset": i / (len(colours) - 1), "color": c} for i, c in enumerate(colours)]


def heading(doc, slide, text):
    doc.add_text(slide, text, {"x": 40, "y": 18, "width": 880, "height": 44}, style={"font_size": 30, "font_weight": 700})


def box(doc, slide, x, y, style, label, shape="rectangle", w=190, h=120):
    ident = doc.add_shape(slide, {"x": x, "y": y, "width": w, "height": h}, shape=shape, style=style)
    doc.add_text(slide, label, {"x": x, "y": y + h + 6, "width": w, "height": 26}, style={"font_size": 14, "align": "center"})
    return ident


def build():
    doc = SPTDocument.new("Styling and layers")
    first = doc.query_slides()[0]["id"]
    doc.apply([{"op": "update_slide", "slide_id": first, "updates": {"title": "Gradients and patterns"}}])
    heading(doc, first, "Gradients and patterns")
    box(doc, first, 40, 90, {"fill_paint": {"type": "linear", "angle": 90, "stops": stops("#1d3557", "#a8dadc")}, "stroke": "none"}, "Linear, 90°")
    box(doc, first, 250, 90, {"fill_paint": {"type": "linear", "angle": 45, "stops": stops("#e63946", "#f1c40f", "#2a9d8f")}, "stroke": "none"}, "Three stops, 45°")
    box(doc, first, 460, 90, {"fill_paint": {"type": "radial", "cx": 0.35, "cy": 0.35, "r": 0.8, "stops": stops("#ffffff", "#264653")}, "stroke": "none"}, "Radial", shape="ellipse")
    box(doc, first, 670, 90, {"fill_paint": {"type": "linear", "angle": 0, "stops": [{"offset": 0, "color": "#264653"}, {"offset": 1, "color": "#264653", "opacity": 0}]}, "stroke": "#264653"}, "Fades to clear")
    for i, kind in enumerate(("stripes", "dots", "grid", "checks")):
        box(doc, first, 40 + i * 210, 290, {"fill_paint": {"type": "pattern", "pattern": kind, "fore": "#1d3557", "back": "#f1faee", "size": 12}, "stroke": "#1d3557"}, f"Pattern: {kind}")

    second = doc.add_slide("Strokes and effects")
    heading(doc, second, "Strokes and effects")
    box(doc, second, 40, 90, {"fill": "#f1faee", "stroke": "#1d3557", "stroke_width": 4, "stroke_dash": "dash", "stroke_cap": "round"}, "Dashed, round ends")
    box(doc, second, 250, 90, {"fill": "#457b9d", "stroke": "none", "shadow": {"x": 8, "y": 10, "blur": 14, "color": "#000000", "opacity": 0.45}}, "Drop shadow")
    box(doc, second, 460, 90, {"fill": "#457b9d", "stroke": "none", "shadow": {"x": 4, "y": 4, "blur": 10, "color": "#000000", "opacity": 0.6, "inset": True}}, "Inner shadow")
    box(doc, second, 670, 90, {"fill": "#f4a261", "stroke": "none", "glow": {"radius": 14, "color": "#f4a261", "opacity": 0.8}}, "Glow", shape="ellipse")
    box(doc, second, 40, 290, {"fill_paint": {"type": "linear", "angle": 90, "stops": stops("#e76f51", "#264653")}, "stroke": "none", "reflection": {"opacity": 0.35, "gap": 4, "size": 0.5}}, "Reflection", h=90)
    box(doc, second, 250, 290, {"fill": "#e76f51", "stroke": "none", "blur": {"radius": 4}}, "Blur")
    box(doc, second, 460, 290, {"fill": "#2a9d8f", "stroke": "none", "fill_opacity": 0.5}, "Half-clear fill")
    box(doc, second, 670, 290, {"fill_paint": {"type": "linear", "angle": 90, "stops": stops("@accent1", "@accent2")}, "stroke": "none"}, "Theme colours", h=120)
    doc.add_image(second, PIXEL, {"x": 250, "y": 440, "width": 120, "height": 70}, media_type="image/png", filename="pixel.png", alt_text="A single pixel stretched",
                  fit="stretch", style={"adjust": {"brightness": 0.2, "contrast": 0.1}, "mask": {"shape": "ellipse"}})

    third = doc.add_slide("Objects and layers")
    heading(doc, third, "Try the Objects & Layers panel")
    backdrop = doc.add_shape(third, {"x": 40, "y": 80, "width": 880, "height": 420}, style={"fill": "#e9ecef", "stroke": "none"})
    doc.apply([{"op": "update_element", "slide_id": third, "element_id": backdrop, "updates": {"name": "Locked backdrop", "locked": True}}])
    members = []
    for i, colour in enumerate(("#e63946", "#f4a261", "#2a9d8f")):
        ident = doc.add_shape(third, {"x": 120 + i * 60, "y": 140 + i * 30, "width": 200, "height": 140}, style={"fill": colour, "stroke": "#ffffff", "stroke_width": 3,
                              "shadow": {"x": 4, "y": 6, "blur": 8, "color": "#000000", "opacity": 0.3}})
        doc.apply([{"op": "update_element", "slide_id": third, "element_id": ident, "updates": {"name": f"Card {i + 1}"}}])
        members.append(ident)
    doc.apply([{"op": "group_elements", "slide_id": third, "element_ids": members, "group_id": eid()}])
    top = doc.add_shape(third, {"x": 520, "y": 160, "width": 260, "height": 220}, shape="ellipse", style={"fill_paint": {"type": "radial", "cx": 0.5, "cy": 0.5, "r": 0.6, "stops": stops("#ffffff", "#1d3557")}, "stroke": "none"})
    doc.apply([{"op": "update_element", "slide_id": third, "element_id": top, "updates": {"name": "Orb"}}])
    guide = doc.add_shape(third, {"x": 100, "y": 120, "width": 700, "height": 300}, style={"fill": "none", "stroke": "#d00000", "stroke_width": 2, "stroke_dash": "dash"})
    doc.apply([{"op": "update_element", "slide_id": third, "element_id": guide, "updates": {"name": "Guide (hidden while editing)", "edit_hidden": True}}])
    doc.add_text(third, "Drag rows to reorder or into the group. The red guide is hidden while editing but still shows in the show.", {"x": 40, "y": 510, "width": 880, "height": 24}, style={"font_size": 14})
    return doc


if __name__ == "__main__":
    (HERE / "styling-and-layers.spt").write_bytes(build().dumps())
    print("wrote styling-and-layers.spt")

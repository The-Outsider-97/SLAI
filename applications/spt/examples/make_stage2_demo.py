"""Rebuild examples/stage2-demo.spt and the sample data files in examples/data/. Run from the repository root:

    python -m applications.spt.examples.make_stage2_demo

The deck shows each Stage 2 feature on its own slide: formatted text, parametric shapes, every chart family, tables, every diagram
arrangement, and connectors that follow an object moving along a path. Everything is made through the same operations the editor sends.
"""
import io
import json
import uuid
import zipfile
from pathlib import Path

from src.utils.spt import SPTDocument

HERE = Path(__file__).parent
SALES = [["Region", "2023", "2024", "2025"], ["North", 12, 15, 19], ["South", 9, 11, 12], ["East", 14, 13, 16], ["West", 7, 12, 18]]


def eid():
    return str(uuid.uuid4())


def heading(doc, slide, text):
    doc.add_text(slide, text, {"x": 40, "y": 18, "width": 880, "height": 44}, style={"font_size": 30, "font_weight": 700})


def chart(doc, slide, bounds, kind, grid=None, **options):
    doc.apply([{"op": "insert_chart", "slide_id": slide, "element_id": eid(), "bounds": bounds, "chart_type": kind, "grid": grid or [list(map(str, r)) for r in SALES], **options}])


def build_data_files():
    d = HERE / "data"
    d.mkdir(exist_ok=True)
    (d / "sales.csv").write_text("\n".join(",".join(map(str, r)) for r in SALES) + "\n", encoding="utf-8")
    (d / "sales.tsv").write_text("\n".join("\t".join(map(str, r)) for r in SALES) + "\n", encoding="utf-8")
    (d / "sales.json").write_text(json.dumps([dict(zip(SALES[0], r)) for r in SALES[1:]], indent=2) + "\n", encoding="utf-8")
    (d / "sales.yaml").write_text("".join(f"- Region: {r[0]}\n  '2023': {r[1]}\n  '2024': {r[2]}\n  '2025': {r[3]}\n" for r in SALES[1:]), encoding="utf-8")
    strings = [c for r in SALES for c in r if isinstance(c, str)]
    index = {s: i for i, s in enumerate(strings)}
    rows = ""
    for n, r in enumerate(SALES, 1):
        cells = "".join(f'<c r="{chr(65 + j)}{n}" t="s"><v>{index[v]}</v></c>' if isinstance(v, str) else f'<c r="{chr(65 + j)}{n}"><v>{v}</v></c>' for j, v in enumerate(r))
        rows += f'<row r="{n}">{cells}</row>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'/>")
        z.writestr("xl/workbook.xml", "<workbook xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main' xmlns:r='http://schemas.openxmlformats.org/officeDocument/2006/relationships'><sheets><sheet name='Sales' sheetId='1' r:id='rId1'/></sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels", "<Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rId1' Target='worksheets/sheet1.xml' Type='worksheet'/></Relationships>")
        z.writestr("xl/sharedStrings.xml", "<sst xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'>" + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'><sheetData>{rows}</sheetData></worksheet>")
    (d / "sales.xlsx").write_bytes(buf.getvalue())


def build():
    doc = SPTDocument.new("Stage 2 tour")
    first = doc.query_slides()[0]["id"]
    doc.apply([{"op": "update_slide", "slide_id": first, "updates": {"title": "Formatted text"}}])
    heading(doc, first, "Formatted text")
    box = doc.add_text(first, "x", {"x": 60, "y": 90, "width": 840, "height": 380}, style={"font_size": 24})
    doc.apply([{"op": "set_rich_text", "element_id": box, "paragraphs": [
        {"runs": [{"text": "Bold, ", "style": {"bold": True}}, {"text": "italic, ", "style": {"italic": True}}, {"text": "underlined", "style": {"underline": True}},
                  {"text": " and coloured", "style": {"color": "#b3261e"}}, {"text": " text, with E=mc"}, {"text": "2", "style": {"script": "super"}}, {"text": " and H"}, {"text": "2", "style": {"script": "sub"}}, {"text": "O."}]},
        {"runs": [{"text": "A numbered list:"}]},
        {"runs": [{"text": "First step"}], "style": {"list": {"kind": "number", "level": 0}}},
        {"runs": [{"text": "A sub-step"}], "style": {"list": {"kind": "number", "level": 1, "format": "lower-alpha"}}},
        {"runs": [{"text": "Second step"}], "style": {"list": {"kind": "number", "level": 0}}},
        {"runs": [{"text": "A bulleted item"}], "style": {"list": {"kind": "bullet", "marker": "•"}}},
        {"runs": [{"text": "Centred, with extra space above"}], "style": {"align": "center", "space_before": 18}}]}])

    shapes = doc.add_slide("Shapes with settings")
    heading(doc, shapes, "Shapes with settings")
    kinds = ["star", "speech-bubble", "chevron", "ring", "heart", "cloud", "flowchart-decision", "arrow-double"]
    for i, kind in enumerate(kinds):
        doc.apply([{"op": "insert_shape", "slide_id": shapes, "element_id": eid(), "kind": kind,
                    "bounds": {"x": 50 + (i % 4) * 220, "y": 100 + (i // 4) * 190, "width": 180, "height": 150}}])

    a = doc.add_slide("Charts: columns, lines and areas")
    heading(doc, a, "Columns, bars, lines and areas")
    chart(doc, a, {"x": 30, "y": 80, "width": 440, "height": 210}, "column", title="Sales by region")
    chart(doc, a, {"x": 490, "y": 80, "width": 440, "height": 210}, "column", grouping="stacked", title="Stacked", labels=True)
    chart(doc, a, {"x": 30, "y": 305, "width": 440, "height": 210}, "line", smooth=True, title="Trend", axes={"y_title": "Units"})
    chart(doc, a, {"x": 490, "y": 305, "width": 440, "height": 210}, "area", title="Area", number_format={"decimals": 0, "suffix": " k"})

    b = doc.add_slide("Charts: shares, points, radar and heat")
    heading(doc, b, "Pie, donut, scatter, radar and heatmap")
    shares = [["", "Share"], ["North", "45"], ["South", "30"], ["East", "25"]]
    chart(doc, b, {"x": 30, "y": 80, "width": 290, "height": 200}, "pie", shares, title="Pie", labels=True)
    chart(doc, b, {"x": 335, "y": 80, "width": 290, "height": 200}, "donut", shares, title="Donut", hole=0.55)
    chart(doc, b, {"x": 640, "y": 80, "width": 290, "height": 200}, "scatter", [["X", "Trial"], ["1", "2"], ["2", "4.5"], ["3", "3.2"], ["4", "6"], ["5", "7.1"]], title="Scatter")
    chart(doc, b, {"x": 30, "y": 305, "width": 440, "height": 210}, "radar", [["", "Plan A", "Plan B"], ["Speed", "4", "3"], ["Reach", "5", "2"], ["Cost", "2", "5"], ["Care", "4", "5"]], title="Radar")
    chart(doc, b, {"x": 490, "y": 305, "width": 440, "height": 210}, "heatmap", [["", "Morning", "Noon", "Evening"], ["Mon", "2", "7", "1"], ["Tue", "5", "6", "3"], ["Wed", "3", "9", "2"], ["Thu", "8", "4", "6"]], title="Heatmap")

    t = doc.add_slide("A table")
    heading(doc, t, "A table with merged cells")
    table = eid()
    doc.apply([{"op": "insert_table", "slide_id": t, "element_id": table, "bounds": {"x": 60, "y": 100, "width": 840, "height": 300}, "rows": 6, "columns": 4, "table_style": "banded"},
               {"op": "edit_table", "element_id": table, "action": "from_text", "text": "Region\tResults\t\t\n\t2023\t2024\t2025\nNorth\t12\t15\t19\nSouth\t9\t11\t12\nEast\t14\t13\t16\nWest\t7\t12\t18"},
               {"op": "edit_table", "element_id": table, "action": "merge", "range": [0, 1, 0, 3]},
               {"op": "edit_table", "element_id": table, "action": "merge", "range": [0, 0, 1, 0]},
               {"op": "edit_table", "element_id": table, "action": "set_style", "header_rows": 2, "header_cols": 1, "font_size": 20},
               {"op": "edit_table", "element_id": table, "action": "format", "range": [0, 1, 0, 3], "style": {"align": "center"}},
               {"op": "edit_table", "element_id": table, "action": "format", "range": [4, 3, 4, 3], "style": {"bold": True, "fill": "#ffe9a8"}}])

    d1 = doc.add_slide("Diagrams: hierarchy, process, timeline")
    heading(doc, d1, "Hierarchy, process and timeline")
    d2 = doc.add_slide("Diagrams: cycle, pyramid, matrix, relationship")
    heading(doc, d2, "Cycle, pyramid, matrix and relationship")
    plans = [(d1, "hierarchy", "Studio\n  Design\n    Brand\n    Product\n  Build\n  Sales", {"x": 30, "y": 80, "width": 440, "height": 220}),
             (d1, "process", "Draft\nReview\nRevise\nPublish", {"x": 490, "y": 80, "width": 440, "height": 220}),
             (d1, "timeline", "Kick-off\nPrototype\nPilot\nLaunch\nReview", {"x": 30, "y": 310, "width": 900, "height": 200}),
             (d2, "cycle", "Plan\nDo\nCheck\nAct", {"x": 30, "y": 80, "width": 440, "height": 210}),
             (d2, "pyramid", "Vision\nStrategy\nTactics\nTasks", {"x": 490, "y": 80, "width": 440, "height": 210}),
             (d2, "matrix", "Strengths\nWeaknesses\nOpportunities\nThreats", {"x": 30, "y": 305, "width": 440, "height": 210}),
             (d2, "relationship", "Customer\nSupport\nSales\nProduct", {"x": 490, "y": 305, "width": 440, "height": 210})]
    for slide, layout, outline, bounds in plans:
        links = "Support -> Customer : helps\nCustomer -> Product : uses" if layout == "relationship" else ""
        doc.apply([{"op": "insert_diagram", "slide_id": slide, "element_id": eid(), "layout": layout, "outline": outline, "links": links, "bounds": bounds}])

    c = doc.add_slide("Connectors that follow")
    heading(doc, c, "Connectors follow objects, even on a path")
    one, two, three, four = eid(), eid(), eid(), eid()
    for ident, kind, box in ((one, "rounded-rectangle", {"x": 60, "y": 120, "width": 170, "height": 80}), (two, "ellipse", {"x": 400, "y": 120, "width": 170, "height": 80}),
                             (three, "hexagon", {"x": 740, "y": 120, "width": 170, "height": 80}), (four, "rounded-rectangle", {"x": 400, "y": 380, "width": 170, "height": 80})):
        doc.apply([{"op": "insert_shape", "slide_id": c, "element_id": ident, "kind": kind, "bounds": box}])
    for start, end, a1, a2, route, label in ((one, two, "right", "left", "straight", "straight"), (two, three, "right", "left", "curved", "curved"),
                                              (one, four, "bottom", "left", "orthogonal", "right-angled"), (four, three, "right", "bottom", "orthogonal", "")):
        doc.apply([{"op": "insert_connector", "slide_id": c, "element_id": eid(), "start": {"element_id": start, "anchor": a1}, "end": {"element_id": end, "anchor": a2},
                    "route": route, **({"label": label} if label else {})}])
    doc.apply([{"op": "set_motion_path", "slide_id": c, "element_id": two, "points": [{"x": 0, "y": 110, "duration": 1.2}, {"x": -150, "y": 110, "duration": 1.2}, {"x": 0, "y": 0, "duration": 1.2}]}])
    return doc


if __name__ == "__main__":
    build_data_files()
    deck = build()
    (HERE / "stage2-demo.spt").write_bytes(deck.dumps())
    print("wrote stage2-demo.spt and", ", ".join(p.name for p in sorted((HERE / "data").iterdir())))

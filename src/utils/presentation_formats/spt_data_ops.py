"""Operations for the Data ribbon: charts, tables, diagrams and connectors.

Each runs inside `apply_operations` on the working copy; any error discards the whole batch, so a refused edit never leaves a half-changed object.
"""
from __future__ import annotations

from copy import deepcopy

from . import spt_charts, spt_connectors, spt_diagrams, spt_import, spt_tables
from .utils.spt_errors import ConflictError, ReferenceError, ValidationError
from .spt_elements import new_element, validate_element

OPS = frozenset({"insert_chart", "set_chart", "insert_table", "edit_table", "insert_diagram", "set_diagram", "insert_connector", "set_connector"})
CHART_OPTIONS = ("chart_type", "grouping", "title", "legend", "labels", "number_format", "axes", "smooth", "hole", "alt_summary", "data_source")
STARTS = {"column": "Q1", "bar": "Q1", "line": "Q1", "area": "Q1", "pie": "Q1", "donut": "Q1"}


def _slide(work, slide_id):
    for slide in work["slides"]:
        if slide["id"] == slide_id:
            return slide
    raise ReferenceError("slide does not exist")


def _element(work, eid, kind):
    item = work["elements"].get(eid)
    if item is None:
        raise ReferenceError("element does not exist")
    if item["locked"]:
        raise ConflictError("element is locked")
    if item["kind"] != kind:
        raise ValidationError(f"That object is not a {kind}.")
    return item


def _add(work, slide, element, changed):
    element = validate_element(element, asset_ids=set(work["assets"]))
    if element["id"] in work["elements"]:
        raise ConflictError("element id already exists")
    work["elements"][element["id"]] = element
    slide["object_ids"].append(element["id"])
    slide["reading_order"].append(element["id"])
    changed.add(element["id"])
    return element


def _grid(operation):
    grid = operation.get("grid")
    if grid is None and operation.get("text") is not None:
        grid = spt_tables.parse_text(operation["text"], operation.get("format"))
    if grid is None:
        return None
    if not isinstance(grid, list) or any(not isinstance(r, list) for r in grid):
        raise ValidationError("Chart data is a grid of rows.")
    return [["" if v is None else v for v in r] for r in grid]


def _chart_data(grid, kind):
    body = spt_import.grid_to_chart(grid, kind)
    return body


def apply(work, operation, changed):
    op = operation["op"]
    if op == "insert_chart":
        slide = _slide(work, operation["slide_id"])
        kind = operation.get("chart_type", "column")
        grid = _grid(operation)
        payload = {"chart_type": kind, **(_chart_data(grid, kind) if grid else _sample(kind))}
        for key in CHART_OPTIONS[1:]:
            if key in operation:
                payload[key] = deepcopy(operation[key])
        spt_charts.validate(payload)
        element = new_element("chart", operation["bounds"], element_id=operation.get("element_id"), name=operation.get("name") or "Chart",
                              payload=payload, style=operation.get("style"), role="chart", alt_text=spt_charts.summary(payload))
        _add(work, slide, element, changed)
        changed.add(slide["id"])
    elif op == "set_chart":
        item = _element(work, operation["element_id"], "chart")
        old = spt_charts.summary(item["payload"])
        payload = deepcopy(item["payload"])
        grid = _grid(operation)
        if "chart_type" in operation and operation["chart_type"] != payload.get("chart_type", "column") and not grid:
            kind = operation["chart_type"]
            if kind == "scatter" and not all(s.get("points") for s in payload["series"]):     # a scatter needs x and y: the categories become x when they are numbers
                grid = spt_import.chart_to_grid({**payload, "chart_type": "column"})
            payload["chart_type"] = kind
        if grid:
            data = _chart_data(grid, operation.get("chart_type", payload.get("chart_type", "column")))
            payload.update(data)
            payload["chart_type"] = operation.get("chart_type", payload.get("chart_type", "column"))
            if payload["chart_type"] != "scatter":
                for s in payload["series"]:
                    s.pop("points", None)
        for key in CHART_OPTIONS:
            if key in operation and not (key == "chart_type" and grid):
                if operation[key] is None:
                    payload.pop(key, None)
                else:
                    payload[key] = deepcopy(operation[key])
        if "series_colors" in operation:
            for i, color in operation["series_colors"].items():
                payload["series"][int(i)]["color"] = color
        spt_charts.validate(payload)
        item["payload"] = payload
        if not item["accessibility"]["alt_text"] or item["accessibility"]["alt_text"] == old:
            item["accessibility"]["alt_text"] = spt_charts.summary(payload)
        changed.add(item["id"])
    elif op == "insert_table":
        slide = _slide(work, operation["slide_id"])
        grid = _grid(operation)
        if grid is None:
            rows, cols = operation.get("rows", 3), operation.get("columns", 3)
            if not (type(rows) is int and type(cols) is int and 1 <= rows <= spt_tables.MAX_ROWS and 1 <= cols <= spt_tables.MAX_COLS):
                raise ValidationError(f"A table has 1 to {spt_tables.MAX_ROWS} rows and 1 to {spt_tables.MAX_COLS} columns.")
            grid = [[""] * cols for _ in range(rows)]
        payload = {"rows": grid, "header_rows": 1 if len(grid) > 1 else 0, "style": operation.get("table_style", "grid"), "font_size": operation.get("font_size", 16)}
        spt_tables.validate(payload)
        element = new_element("table", operation["bounds"], element_id=operation.get("element_id"), name=operation.get("name") or "Table",
                              payload=payload, style=operation.get("style"), role="table", alt_text=None)
        _add(work, slide, element, changed)
        changed.add(slide["id"])
    elif op == "edit_table":
        ids = operation.get("element_ids") or [operation["element_id"]]
        if not ids or len(set(ids)) != len(ids) or len(ids) > 50:
            raise ValidationError("Choose the tables to change.")
        for eid in ids:
            item = _element(work, eid, "table")
            spt_tables.edit_table(item, operation, work["canvas"])
            changed.add(eid)
    elif op == "insert_diagram":
        slide = _slide(work, operation["slide_id"])
        layout = operation.get("layout", "process")
        nodes, edges = spt_diagrams.from_outline(operation.get("outline", ""), operation.get("links", ""), layout)
        payload = {"layout": layout, "nodes": nodes, "edges": edges}
        spt_diagrams.validate(payload)
        element = new_element("diagram", operation["bounds"], element_id=operation.get("element_id"), name=operation.get("name") or "Diagram",
                              payload=payload, style=operation.get("style"), role="diagram", alt_text=spt_diagrams.summary(payload))
        _add(work, slide, element, changed)
        changed.add(slide["id"])
    elif op == "set_diagram":
        item = _element(work, operation["element_id"], "diagram")
        old = spt_diagrams.summary(item["payload"])
        payload = deepcopy(item["payload"])
        layout = operation.get("layout", payload.get("layout", "hierarchy"))
        if "outline" in operation or "links" in operation:
            current_outline, current_links = spt_diagrams.to_outline(payload)
            nodes, edges = spt_diagrams.from_outline(operation.get("outline", current_outline), operation.get("links", current_links), layout, payload)
            payload["nodes"], payload["edges"] = nodes, edges
        payload["layout"] = layout
        if layout != "hierarchy":
            for n in payload["nodes"]:
                n.pop("parent", None)                      # only a hierarchy has parents; the text and ids stay
        if "colors" in operation:
            for nid, color in operation["colors"].items():
                node = next((n for n in payload["nodes"] if n["id"] == nid), None)
                if node is None:
                    raise ReferenceError("node does not exist")
                if color:
                    node["color"] = color
                else:
                    node.pop("color", None)
        spt_diagrams.validate(payload)
        item["payload"] = payload
        if not item["accessibility"]["alt_text"] or item["accessibility"]["alt_text"] == old:
            item["accessibility"]["alt_text"] = spt_diagrams.summary(payload)
        changed.add(item["id"])
    elif op in {"insert_connector", "set_connector"}:
        if op == "insert_connector":
            slide = _slide(work, operation["slide_id"])
            payload = {"start": deepcopy(operation["start"]), "end": deepcopy(operation["end"])}
            item = None
        else:
            item = _element(work, operation["element_id"], "connector")
            payload = deepcopy(item["payload"])
        for key in ("start", "end", "route", "arrow_start", "arrow_end", "label"):
            if key in operation and op == "set_connector":
                if operation[key] is None:
                    payload.pop(key, None)
                else:
                    payload[key] = deepcopy(operation[key])
        for key in ("route", "arrow_start", "arrow_end", "label"):
            if key in operation and op == "insert_connector":
                payload[key] = operation[key]
        spt_connectors.validate(payload)
        if op == "insert_connector":
            style = {"stroke": "#212121", "stroke_width": 2, **(operation.get("style") or {})}
            element = new_element("connector", {"x": 0, "y": 0, "width": 1, "height": 1}, element_id=operation.get("element_id"),
                                  name=operation.get("name") or "Connector", payload=payload, style=style, role="decorative")
            _add(work, slide, element, changed)
            changed.add(slide["id"])
        else:
            item["payload"] = payload
            changed.add(item["id"])
        slide_of = next(s for s in work["slides"] if (item or element)["id"] in s["object_ids"])
        for target in spt_connectors.references(payload):
            if target not in slide_of["object_ids"] or target == (item or element)["id"]:
                raise ValidationError("A connector joins objects on its own slide.")
    return True


def _sample(kind):
    if kind == "scatter":
        return {"categories": [], "series": [{"name": "Series 1", "points": [[1, 2], [2, 4], [3, 3], [4, 6]]}]}
    if kind == "heatmap":
        return {"categories": ["A", "B", "C"], "series": [{"name": "Row 1", "values": [1, 4, 2]}, {"name": "Row 2", "values": [3, 1, 5]}, {"name": "Row 3", "values": [2, 5, 4]}]}
    if kind in ("pie", "donut"):
        return {"categories": ["A", "B", "C"], "series": [{"name": "Share", "values": [45, 30, 25]}]}
    return {"categories": ["Q1", "Q2", "Q3", "Q4"], "series": [{"name": "Series 1", "values": [4, 6, 5, 8]}, {"name": "Series 2", "values": [3, 4, 6, 7]}]}

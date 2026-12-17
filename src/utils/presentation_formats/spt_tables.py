"""Advanced tables: merged cells, headers, sizes, styles and the edits that keep them consistent.

A table is `rows`, a rectangular matrix of cells. A cell is a plain string or an object with `text` and optional formatting and spans.
A merged cell is its top-left *anchor* (`rowspan`, `colspan`) plus `{"covered": true}` placeholders over the rest of its area, so the
matrix stays rectangular and every position has an identity. All edits go through `edit_table`; whatever it does, the result is
checked again by `validate`, so a table is never left half-merged.
"""
from __future__ import annotations

import csv
import io
from copy import deepcopy

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

MAX_ROWS, MAX_COLS, MAX_CELLS, MAX_TEXT = 200, 50, 10000, 5000
STYLES = ("grid", "banded", "minimal", "plain")
CELL_KEYS = {"text", "rowspan", "colspan", "covered", "bold", "italic", "underline", "align", "valign", "fill", "color", "size"}
LEGACY_KEYS = {"style"}                       # older files marked a cell {"text", "style": "bold"}
FORMAT_KEYS = CELL_KEYS - {"text", "rowspan", "colspan", "covered"}
OPTIONS = {"rows", "col_widths", "row_heights", "header_rows", "header_cols", "style", "font_size"}


def cell(value):
    """A cell as an object, whatever it is stored as."""
    if isinstance(value, dict):
        return deepcopy(value)
    return {"text": "" if value is None else str(value)}


def text_of(value):
    return value.get("text", "") if isinstance(value, dict) else ("" if value is None else str(value))


def compact(value):
    """Store a cell as a plain string when it carries nothing else."""
    value = {k: v for k, v in value.items() if v not in (None, "", False) or k == "text"}
    if value.get("rowspan") == 1:
        value.pop("rowspan")
    if value.get("colspan") == 1:
        value.pop("colspan")
    return value["text"] if set(value) == {"text"} else value


def validate(payload):
    if not isinstance(payload, dict) or set(payload) - OPTIONS:
        raise ValidationError("A table has rows and the options " + ", ".join(sorted(OPTIONS - {"rows"})) + ".")
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows or any(not isinstance(r, list) for r in rows):
        raise ValidationError("table payload requires a non-empty row matrix")
    width = len(rows[0])
    if not 1 <= width <= MAX_COLS or len(rows) > MAX_ROWS or width * len(rows) > MAX_CELLS:
        raise ValidationError(f"A table takes up to {MAX_ROWS} rows, {MAX_COLS} columns and {MAX_CELLS} cells.")
    if any(len(r) != width for r in rows):
        raise ValidationError("table rows must be rectangular")
    covered = {}
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            if isinstance(value, str):
                if len(value) > MAX_TEXT:
                    raise ValidationError(f"A cell holds up to {MAX_TEXT} characters.")
                continue
            if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) != float("inf")):
                continue                                          # older files stored plain numbers; they read as their text
            if not isinstance(value, dict) or set(value) - CELL_KEYS - LEGACY_KEYS or not isinstance(value.get("style", ""), str):
                raise ValidationError("A cell is text or an object with " + ", ".join(sorted(CELL_KEYS)) + ".")
            if value.get("covered") is True:
                if set(value) - {"covered", "text"} or value.get("text", ""):
                    raise ValidationError("A cell under a merged cell carries nothing of its own.")
                continue
            if "text" in value and (not isinstance(value["text"], str) or len(value["text"]) > MAX_TEXT):
                raise ValidationError(f"A cell holds up to {MAX_TEXT} characters.")
            for key in ("rowspan", "colspan"):
                if key in value and (type(value[key]) is not int or not 1 <= value[key] <= (MAX_ROWS if key == "rowspan" else MAX_COLS)):
                    raise ValidationError(f"{key} is a whole number of 1 or more.")
            for key in ("bold", "italic", "underline"):
                if key in value and not isinstance(value[key], bool):
                    raise ValidationError(f"{key} is true or false.")
            if "align" in value and value["align"] not in ("left", "center", "right"):
                raise ValidationError("align is left, center or right.")
            if "valign" in value and value["valign"] not in ("top", "middle", "bottom"):
                raise ValidationError("valign is top, middle or bottom.")
            for key in ("fill", "color"):
                if key in value and (not isinstance(value[key], str) or len(value[key]) != 7 or not value[key].startswith("#")
                                     or any(ch not in "0123456789abcdefABCDEF" for ch in value[key][1:])):
                    raise ValidationError(f"{key} is #RRGGBB.")
            if "size" in value:
                finite(value["size"], "cell font size", minimum=4, maximum=200)
            rs, cs = value.get("rowspan", 1), value.get("colspan", 1)
            if r + rs > len(rows) or c + cs > width:
                raise ValidationError("A merged cell reaches past the edge of the table.")
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    if (rr, cc) != (r, c):
                        if (rr, cc) in covered:
                            raise ValidationError("Two merged cells overlap.")
                        covered[(rr, cc)] = (r, c)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            is_cover = isinstance(value, dict) and value.get("covered") is True
            if is_cover != ((r, c) in covered):
                raise ValidationError("Merged cells and the cells they cover do not agree.")
    for key, count in (("col_widths", width), ("row_heights", len(rows))):
        if key in payload:
            sizes = payload[key]
            if not isinstance(sizes, list) or len(sizes) != count:
                raise ValidationError(f"{key} has one number per {'column' if key == 'col_widths' else 'row'}.")
            for v in sizes:
                finite(v, key, minimum=.005, maximum=1)
            if abs(sum(sizes) - 1) > .01:
                raise ValidationError(f"{key} are shares that add up to 1.")
    for key, limit in (("header_rows", len(rows)), ("header_cols", width)):
        if key in payload and (type(payload[key]) is not int or not 0 <= payload[key] <= limit):
            raise ValidationError(f"{key} is a whole number from 0 to {limit}.")
    if payload.get("style", "grid") not in STYLES:
        raise ValidationError("style is grid, banded, minimal or plain.")
    if "font_size" in payload:
        finite(payload["font_size"], "table font size", minimum=4, maximum=200)


def shape(payload):
    return len(payload["rows"]), len(payload["rows"][0])


def widths(payload):
    cols = shape(payload)[1]
    return list(payload.get("col_widths") or [1 / cols] * cols)


def heights(payload):
    rows = shape(payload)[0]
    return list(payload.get("row_heights") or [1 / rows] * rows)


def summary(payload):
    rows, cols = shape(payload)
    head = payload.get("header_rows", 0)
    names = [text_of(v) for v in payload["rows"][0]] if head else []
    return f"Table with {rows} rows and {cols} columns" + (f"; header row: {', '.join(n for n in names if n)}" if names else "") + "."


def plain_rows(payload):
    return [[text_of(v) for v in row] for row in payload["rows"]]


def to_text(payload, fmt="tsv", box=None):
    """The table (or a range r0,c0,r1,c1) as CSV or tab-separated text, ready for a spreadsheet."""
    rows = plain_rows(payload)
    if box:
        r0, c0, r1, c1 = box
        rows = [row[c0:c1 + 1] for row in rows[r0:r1 + 1]]
    out = io.StringIO()
    csv.writer(out, delimiter="\t" if fmt == "tsv" else ",", lineterminator="\n").writerows(rows)
    return out.getvalue()


def parse_text(text, fmt=None):
    """Rows of strings from CSV or tab-separated text (guessed from the first line when not given)."""
    if not isinstance(text, str) or len(text) > 2_000_000:
        raise ValidationError("Paste or open text of up to two million characters.")
    first = text.split("\n", 1)[0]
    delimiter = "\t" if (fmt == "tsv" or (fmt is None and "\t" in first)) else ","
    rows = [row for row in csv.reader(io.StringIO(text.replace("\r\n", "\n").replace("\r", "\n")), delimiter=delimiter)]
    while rows and not any(v.strip() for v in rows[-1]):
        rows.pop()
    if not rows:
        raise ValidationError("There is no data in that text.")
    width = max(len(r) for r in rows)
    return [r + [""] * (width - len(r)) for r in rows]


# ------------------------------------------------------------------ editing
def _grid(payload):
    return [[cell(v) for v in row] for row in payload["rows"]]


def _owners(grid):
    rows, cols = len(grid), len(grid[0])
    owner = {}
    for r in range(rows):
        for c in range(cols):
            if not grid[r][c].get("covered"):
                for rr in range(r, r + grid[r][c].get("rowspan", 1)):
                    for cc in range(c, c + grid[r][c].get("colspan", 1)):
                        owner[(rr, cc)] = (r, c)
    return owner


def _store(payload, grid):
    payload["rows"] = [[{"covered": True} if v.get("covered") else compact(v) for v in row] for row in grid]


def _box(op, rows, cols, key="range"):
    box = op.get(key)
    if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
        raise ValidationError(f"{key} is [first row, first column, last row, last column].")
    r0, c0, r1, c1 = box
    if not (0 <= r0 <= r1 < rows and 0 <= c0 <= c1 < cols):
        raise ValidationError("That range is outside the table.")
    return r0, c0, r1, c1


def _unmerge_touching(grid, lo, hi, axis):
    """Split every merged cell that touches rows (axis 0) or columns (axis 1) lo..hi, before those lines are removed."""
    owner = _owners(grid)
    for (r, c) in {o for (rr, cc), o in owner.items() if lo <= (rr, cc)[axis] <= hi}:
        _split(grid, r, c)


def _split(grid, r, c):
    anchor = grid[r][c]
    rs, cs = anchor.pop("rowspan", 1), anchor.pop("colspan", 1)
    for rr in range(r, r + rs):
        for cc in range(c, c + cs):
            if (rr, cc) != (r, c):
                grid[rr][cc] = {"text": ""}


def _insert_lines(grid, at, count, axis):
    """Insert `count` empty rows (axis 0) or columns (axis 1) before index `at`, extending merged cells that run across the gap."""
    rows, cols = len(grid), len(grid[0])
    owner = _owners(grid)
    extend = set()
    new = []
    size = cols if axis == 0 else rows
    for k in range(size):
        pos = (at, k) if axis == 0 else (k, at)
        before = (at - 1, k) if axis == 0 else (k, at - 1)
        inside = 0 < at < (rows if axis == 0 else cols) and pos in owner and before in owner and owner[pos] == owner[before]
        new.append(owner[pos] if inside else None)
        if inside:
            extend.add(owner[pos])
    for (r, c) in extend:
        key = "rowspan" if axis == 0 else "colspan"
        grid[r][c][key] = grid[r][c].get(key, 1) + count
    if axis == 0:
        for _ in range(count):
            grid.insert(at, [{"covered": True} if new[k] else {"text": ""} for k in range(cols)])
    else:
        for r in range(rows):
            for _ in range(count):
                grid[r].insert(at, {"covered": True} if new[r] else {"text": ""})


def _delete_lines(grid, lo, hi, axis):
    _unmerge_touching(grid, lo, hi, axis)
    if axis == 0:
        del grid[lo:hi + 1]
    else:
        for row in grid:
            del row[lo:hi + 1]


def edit_table(element, operation, canvas=None):
    """Apply one table action to an element in place; raise a plain-language error when it cannot be done."""
    payload = element["payload"]
    action = operation.get("action")
    grid = _grid(payload)
    rows, cols = len(grid), len(grid[0])
    if action == "set_cells":
        at = operation.get("at")
        values = operation.get("values")
        if not isinstance(at, list) or len(at) != 2 or not isinstance(values, list) or not values or any(not isinstance(v, list) for v in values):
            raise ValidationError("set_cells needs the first cell [row, column] and a grid of values.")
        grow = bool(operation.get("grow"))
        need_r, need_c = at[0] + len(values), at[1] + max(len(v) for v in values)
        if need_r > rows or need_c > cols:
            if not grow:
                raise ValidationError("The pasted cells reach past the table. Make the table larger or paste fewer cells.")
            if need_c > cols:
                _insert_lines(grid, cols, need_c - cols, 1)
            if need_r > rows:
                _insert_lines(grid, rows, need_r - rows, 0)
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                r, c = at[0] + i, at[1] + j
                if grid[r][c].get("covered"):
                    continue                                          # a merged cell takes its top-left value only
                new = cell(value)
                keep = {k: v for k, v in grid[r][c].items() if k != "text"}
                grid[r][c] = {**keep, **new} if not isinstance(value, str) else {**keep, "text": value}
        if len(grid[0]) != cols:
            payload.pop("col_widths", None)
        if len(grid) != rows:
            payload.pop("row_heights", None)
    elif action in ("insert_rows", "insert_cols"):
        axis = 0 if action == "insert_rows" else 1
        count = operation.get("count", 1)
        at = operation.get("at", 0)
        if type(count) is not int or not 1 <= count <= 50 or type(at) is not int or not 0 <= at <= (rows if axis == 0 else cols):
            raise ValidationError("Choose where to insert and how many (1 to 50).")
        _insert_lines(grid, at, count, axis)
        payload.pop("col_widths" if axis else "row_heights", None)
        if axis == 0 and at < payload.get("header_rows", 0):
            payload["header_rows"] += count
    elif action in ("delete_rows", "delete_cols"):
        axis = 0 if action == "delete_rows" else 1
        first, last = operation.get("first"), operation.get("last", operation.get("first"))
        limit = rows if axis == 0 else cols
        if type(first) is not int or type(last) is not int or not 0 <= first <= last < limit:
            raise ValidationError("Choose the rows or columns to delete.")
        if last - first + 1 >= limit:
            raise ValidationError("A table keeps at least one " + ("row." if axis == 0 else "column."))
        _delete_lines(grid, first, last, axis)
        payload.pop("col_widths" if axis else "row_heights", None)
        if axis == 0:
            payload["header_rows"] = max(0, min(payload.get("header_rows", 0), len(grid)) - max(0, min(last + 1, payload.get("header_rows", 0)) - first))
        else:
            payload["header_cols"] = max(0, min(payload.get("header_cols", 0), len(grid[0])) - max(0, min(last + 1, payload.get("header_cols", 0)) - first))
    elif action == "merge":
        r0, c0, r1, c1 = _box(operation, rows, cols)
        if (r0, c0) == (r1, c1):
            raise ValidationError("Choose at least two cells to merge.")
        owner = _owners(grid)
        for (r, c), (ar, ac) in owner.items():
            inside = r0 <= r <= r1 and c0 <= c <= c1
            anchor_inside = r0 <= ar <= r1 and c0 <= ac <= c1
            if inside != anchor_inside:
                raise ValidationError("The range cuts through a merged cell. Include it whole, or split it first.")
        for r, c in {owner[(r, c)] for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)}:
            if (r, c) != (r0, c0) and not (r0 <= r <= r1 and c0 <= c <= c1):
                raise ValidationError("The range cuts through a merged cell. Include it whole, or split it first.")
        parts = [grid[r][c].get("text", "") for r in range(r0, r1 + 1) for c in range(c0, c1 + 1) if not grid[r][c].get("covered") and grid[r][c].get("text")]
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if (r, c) != (r0, c0):
                    grid[r][c] = {"covered": True}
        grid[r0][c0].pop("covered", None)
        grid[r0][c0].update(text=" ".join(parts), rowspan=r1 - r0 + 1, colspan=c1 - c0 + 1)
    elif action == "split":
        at = operation.get("at")
        if not isinstance(at, list) or len(at) != 2 or not (0 <= at[0] < rows and 0 <= at[1] < cols):
            raise ValidationError("Choose the merged cell to split.")
        r, c = _owners(grid)[(at[0], at[1])]
        if grid[r][c].get("rowspan", 1) == 1 and grid[r][c].get("colspan", 1) == 1:
            raise ValidationError("That cell is not merged.")
        _split(grid, r, c)
    elif action == "format":
        r0, c0, r1, c1 = _box(operation, rows, cols)
        style = operation.get("style")
        if not isinstance(style, dict) or set(style) - FORMAT_KEYS:
            raise ValidationError("Cell formatting is " + ", ".join(sorted(FORMAT_KEYS)) + ".")
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if not grid[r][c].get("covered"):
                    for k, v in style.items():
                        if v is None:
                            grid[r][c].pop(k, None)
                        else:
                            grid[r][c][k] = v
    elif action == "resize":
        for key, count in (("col_widths", cols), ("row_heights", rows)):
            if key in operation:
                sizes = operation[key]
                if sizes is None:
                    payload.pop(key, None)
                    continue
                if not isinstance(sizes, list) or len(sizes) != count or any(type(v) not in (int, float) or v <= 0 for v in sizes):
                    raise ValidationError(f"{key} has one positive number per {'column' if key == 'col_widths' else 'row'}.")
                total = sum(sizes)
                payload[key] = [round(v / total, 5) for v in sizes]
                payload[key][-1] = round(1 - sum(payload[key][:-1]), 5)
    elif action == "set_style":
        if "style" in operation:
            payload["style"] = operation["style"]
        for key in ("header_rows", "header_cols", "font_size"):
            if key in operation:
                payload[key] = operation[key]
    elif action == "from_text":
        parsed = parse_text(operation.get("text"), operation.get("format"))
        payload["rows"] = parsed
        for key in ("col_widths", "row_heights"):
            payload.pop(key, None)
        grid = None
    elif action == "fit_to_slide":
        if not canvas:
            raise ValidationError("fit_to_slide needs the slide size.")
        margin = round(canvas["width"] * .06, 2)
        size = payload.get("font_size", 14)
        height = min(canvas["height"] - 2 * margin - 40, rows * size * 2.3)
        element["bounds"] = {"x": margin, "y": round(max(margin, (canvas["height"] - height) / 2), 2),
                             "width": round(canvas["width"] - 2 * margin, 2), "height": round(height, 2)}
        grid = None
    else:
        raise ValidationError("Choose a table action: set_cells, insert_rows, insert_cols, delete_rows, delete_cols, merge, split, format, resize, set_style, from_text or fit_to_slide.")
    if grid is not None:
        _store(payload, grid)
    validate(payload)


# ------------------------------------------------------------------ one resolved description of how a table looks
HEAD_FILL, BAND_FILL, RULE = "#e6edf4", "#f5f7f9", "#b9c2cb"


def resolve(payload, width, height):
    """Column and row sizes in points and every visible cell with its final look: the one description the screen, the SVG and the PowerPoint export share."""
    rows, cols = shape(payload)
    ws, hs = widths(payload), heights(payload)
    sw, sh = sum(ws) or 1, sum(hs) or 1
    col_w, row_h = [width * v / sw for v in ws], [height * v / sh for v in hs]
    head_r, head_c = payload.get("header_rows", 0), payload.get("header_cols", 0)
    style = payload.get("style", "grid")
    size = payload.get("font_size", 16)
    cells = []
    for r, row in enumerate(payload["rows"]):
        for c, raw in enumerate(row):
            item = cell(raw)
            if item.get("covered"):
                continue
            header = "col" if r < head_r else ("row" if c < head_c else None)
            fill = item.get("fill") or (HEAD_FILL if header else (BAND_FILL if style == "banded" and (r - head_r) % 2 == 1 else None))
            rs, cs = item.get("rowspan", 1), item.get("colspan", 1)
            edge = {"grid": RULE, "minimal": None, "banded": None, "plain": None}[style]
            rule = RULE if (style in ("minimal", "banded") and r + rs == head_r) else edge
            cells.append({"r": r, "c": c, "rowspan": rs, "colspan": cs, "text": item.get("text", ""), "header": header,
                          "x": sum(col_w[:c]), "y": sum(row_h[:r]), "w": sum(col_w[c:c + cs]), "h": sum(row_h[r:r + rs]),
                          "fill": fill, "color": item.get("color") or "#1d2733", "bold": bool(item.get("bold") or header or item.get("style") == "bold"),
                          "italic": bool(item.get("italic")), "underline": bool(item.get("underline")),
                          "align": item.get("align") or ("left"), "valign": item.get("valign") or "middle", "size": item.get("size") or size,
                          "border": {"all": edge, "bottom": rule if rule else edge,
                                     "row_rules": style == "minimal" and r + rs > head_r}})
    return {"cols": col_w, "rows": row_h, "cells": cells}


def drawing(payload, width, height):
    """Draw items for a static copy of the table (SVG, previews)."""
    from . import spt_draw as d
    laid = resolve(payload, width, height)
    items = []
    for cell_ in laid["cells"]:
        x, y, w, h = cell_["x"], cell_["y"], cell_["w"], cell_["h"]
        if cell_["fill"]:
            items.append(d.rect(x, y, w, h, cell_["fill"]))
        if cell_["border"]["all"]:
            items.append(d.rect(x, y, w, h, "none", cell_["border"]["all"], 1))
        else:
            if cell_["border"]["bottom"]:
                items.append(d.line(x, y + h, x + w, y + h, cell_["border"]["bottom"], 1.2))
            if cell_["border"]["row_rules"]:
                items.append(d.line(x, y + h, x + w, y + h, "#dde3e8", .8))
        size = float(cell_["size"])
        lines = d.wrap(cell_["text"], size, max(10, w - 12), max(1, int(h // (size * 1.25)) or 1)) if cell_["text"] else []
        block = len(lines) * size * 1.25
        top = y + {"top": 4, "bottom": h - block - 4}.get(cell_["valign"], (h - block) / 2) + size
        anchor, tx = {"center": ("middle", x + w / 2), "right": ("end", x + w - 6)}.get(cell_["align"], ("start", x + 6))
        for i, line in enumerate(lines):
            items.append(d.text(tx, top + i * size * 1.25 - size * .2, line, size, anchor, cell_["color"], 700 if cell_["bold"] else 400))
    return items

"""Reading data a person brings (CSV, TSV, JSON, YAML, a spreadsheet) into a grid, and turning a grid into chart data and back.

Nothing is linked: the numbers are copied into the presentation as a snapshot and the file's name, format, a digest and the time are
recorded so *Refresh* can compare a newer file with what the chart holds before anything changes.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile

from .spt_tables import parse_text
from .utils.spt_errors import ValidationError

MAX_BYTES = 8 << 20
FORMATS = ("csv", "tsv", "json", "yaml", "xlsx")


def sniff(name, raw):
    lower = (name or "").lower()
    if raw[:2] == b"PK" or lower.endswith((".xlsx", ".xlsm")):
        return "xlsx"
    for suffix, fmt in ((".json", "json"), (".yaml", "yaml"), (".yml", "yaml"), (".tsv", "tsv"), (".tab", "tsv"), (".csv", "csv")):
        if lower.endswith(suffix):
            return fmt
    text = raw[:2000].decode("utf-8", "ignore").lstrip()
    if text[:1] in "[{":
        return "json"
    return "tsv" if "\t" in text.split("\n", 1)[0] else "csv"


def read(name, raw):
    """A grid of strings from file contents, with what was read recorded for the chart's data source."""
    if not isinstance(raw, (bytes, bytearray)) or not raw or len(raw) > MAX_BYTES:
        raise ValidationError("Choose a file of up to 8 MB.")
    fmt = sniff(name, bytes(raw))
    if fmt == "xlsx":
        rows = _xlsx(bytes(raw))
    else:
        try:
            text = bytes(raw).decode("utf-8-sig")
        except UnicodeDecodeError:
            text = bytes(raw).decode("cp1252", "replace")
        if fmt in ("csv", "tsv"):
            rows = parse_text(text, fmt)
        elif fmt == "json":
            try:
                rows = _from_data(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValidationError(f"That JSON could not be read: {exc.msg} (line {exc.lineno}).") from exc
        else:
            try:
                import yaml
            except ImportError as exc:                                     # pragma: no cover - PyYAML is part of the project
                raise ValidationError("YAML import needs PyYAML. Save the data as CSV instead.") from exc
            try:
                rows = _from_data(yaml.safe_load(text))
            except yaml.YAMLError as exc:
                raise ValidationError("That YAML could not be read.") from exc
    if not rows or not rows[0] or len(rows) > 5000 or len(rows[0]) > 200:
        raise ValidationError("The data must have at least one row and column, up to 5000 rows and 200 columns.")
    return {"rows": rows, "source": {"name": str(name or "data")[:200], "format": fmt, "digest": hashlib.sha256(bytes(raw)).hexdigest()[:16], "rows": len(rows)}}


def _scalar(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (dict, list)):
        raise ValidationError("The data holds nested values. Use a flat table: a list of rows or a list of records.")
    return str(v)


def _from_data(data):
    if isinstance(data, dict) and len(data) == 1 and isinstance(next(iter(data.values())), list):
        data = next(iter(data.values()))
    if isinstance(data, dict) and data and all(isinstance(v, list) for v in data.values()):          # columns by name
        keys = list(data)
        depth = max(len(v) for v in data.values())
        return [keys] + [[_scalar(data[k][i]) if i < len(data[k]) else "" for k in keys] for i in range(depth)]
    if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):                    # records
        keys = list(dict.fromkeys(k for r in data for k in r))
        return [keys] + [[_scalar(r.get(k)) for k in keys] for r in data]
    if isinstance(data, list) and data and all(isinstance(r, list) for r in data):
        width = max(len(r) for r in data)
        return [[_scalar(v) for v in r] + [""] * (width - len(r)) for r in data]
    raise ValidationError("Use a list of rows, a list of records or columns by name.")


def _xlsx(raw):
    """The first sheet of a workbook, read without a spreadsheet library: values only, never formulas run."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise ValidationError("That file is not a spreadsheet.") from exc
    if sum(i.file_size for i in zf.infolist()) > 64 << 20:
        raise ValidationError("That spreadsheet is too large to read.")
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    shared = []
    if "xl/sharedStrings.xml" in zf.namelist():
        for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall("m:si", ns):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
    sheets = sorted(n for n in zf.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
    if not sheets:
        raise ValidationError("That spreadsheet has no sheets.")
    cells, width = {}, 0
    for c in ET.fromstring(zf.read(sheets[0])).iter("{%s}c" % ns["m"]):
        ref = re.fullmatch(r"([A-Z]+)(\d+)", c.get("r", ""))
        if not ref:
            continue
        col = 0
        for ch in ref.group(1):
            col = col * 26 + ord(ch) - 64
        row = int(ref.group(2))
        if row > 5000 or col > 200:
            continue
        v = c.find("m:v", ns)
        kind = c.get("t")
        if kind == "s" and v is not None:
            value = shared[int(v.text)] if int(v.text) < len(shared) else ""
        elif kind == "inlineStr":
            value = "".join(t.text or "" for t in c.iter("{%s}t" % ns["m"]))
        elif v is not None and v.text is not None:
            value = _scalar(float(v.text)) if kind in (None, "n") else v.text
        else:
            continue
        cells[(row, col)] = value
        width = max(width, col)
    if not cells:
        raise ValidationError("That sheet is empty.")
    last = max(r for r, _ in cells)
    return [[cells.get((r, c), "") for c in range(1, width + 1)] for r in range(1, last + 1)]


# ------------------------------------------------------------------ grid <-> chart
_NUMBER = re.compile(r"^[^\d\-+.]*([-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|[-+]?\.\d+)\s*(%?)[^\d]*$")


def number(text, where):
    s = str(text).strip().replace("−", "-")
    if not s:
        return 0.0
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    m = _NUMBER.match(s)
    if not m:
        raise ValidationError(f"{where} is not a number: “{s[:30]}”.")
    return float(m.group(1).replace(",", "")) / (100 if m.group(2) else 1)


def _letter(c):
    out = ""
    c += 1
    while c:
        c, r = divmod(c - 1, 26)
        out = chr(65 + r) + out
    return out


def grid_to_chart(grid, kind="column"):
    """Chart data from a grid: the top row names the series, the first column names the categories (scatter: the first column is x)."""
    if not grid or len(grid) < 2 or len(grid[0]) < 2:
        raise ValidationError("Give a header row, a first column and at least one number.")
    head = [str(v) for v in grid[0]]
    body = grid[1:]
    if kind == "scatter":
        series = []
        for j in range(1, len(head)):
            pts = [[number(row[0], f"Row {i + 2}, column A"), number(row[j], f"Row {i + 2}, column {_letter(j)}")] for i, row in enumerate(body) if str(row[j]).strip() != ""]
            series.append({"name": head[j] or f"Series {j}", "points": pts})
        return {"categories": [], "series": series}
    categories = [str(row[0]) for row in body]
    series = [{"name": head[j] or f"Series {j}", "values": [number(row[j], f"Row {i + 2}, column {_letter(j)}") for i, row in enumerate(body)]}
              for j in range(1, len(head))]
    return {"categories": categories, "series": series}


def chart_to_grid(payload):
    from .spt_charts import _cats, _name
    series = payload["series"]
    if payload.get("chart_type") == "scatter":
        longest = max(len(s.get("points", [])) for s in series)
        xs = [(series[0].get("points") or [])[i][0] if i < len(series[0].get("points", [])) else "" for i in range(longest)]
        return [["X"] + [_name(s, i) for i, s in enumerate(series)]] + [
            [_g(xs[i])] + [_g(s["points"][i][1]) if i < len(s.get("points", [])) else "" for s in series] for i in range(longest)]
    cats = _cats(payload)
    return [[""] + [_name(s, i) for i, s in enumerate(series)]] + [
        [cats[k]] + [_g(s["values"][k]) if k < len(s.get("values", [])) else "" for s in series] for k in range(len(cats))]


def _g(v):
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def _same(a, b):
    """Cells are the same when their text matches or both read as the same number ("1,200" and "1200")."""
    a, b = str(a).strip(), str(b).strip()
    if a == b:
        return True
    try:
        return abs(number(a, "") - number(b, "")) < 1e-9
    except ValidationError:
        return False


def compare(old_grid, new_grid):
    """What a newer file would change: counts of cells changed, rows added and removed, for the Refresh confirmation.
    The top-left corner is a label for the categories, not data, so it is left out."""
    changed = sum(1 for i in range(min(len(old_grid), len(new_grid))) for j in range(min(len(old_grid[i]), len(new_grid[i])))
                  if (i, j) != (0, 0) and not _same(old_grid[i][j], new_grid[i][j]))
    return {"changed": changed, "rows_added": max(0, len(new_grid) - len(old_grid)), "rows_removed": max(0, len(old_grid) - len(new_grid)),
            "columns_added": max(0, len(new_grid[0]) - len(old_grid[0])), "columns_removed": max(0, len(old_grid[0]) - len(new_grid[0]))}

"""Shared, typed datasets and the charts, tables and text that show them.

Datasets live in ``document["extensions"]["datasets"]``. A bound object keeps its ordinary materialised payload (chart
series, table rows, text), so a reader that knows nothing about datasets still opens, draws, presents and exports the
deck: to it the object is a snapshot. Writers that do know them rebuild every bound object inside the same operation
batch that changes the data, so a refresh is one revision and one undo step.

Rules that are deliberate:

* Values are never coerced. ``"12"`` in a number column is an error; a cell such as ``"=1+1"`` is text and is never evaluated.
* A missing value is ``None``. A chart binding says what that means for it: ``error`` (default), ``skip`` the row, or ``zero``.
* Sums and means use :func:`math.fsum`. Display rounding is half-to-even on the decimal representation, and only for display.
* Calculated columns are a closed set of operators over named columns and numbers. There is no expression language.
* A locked object is never rebuilt. A change that would have to rebuild one is refused unless the caller says ``skip_locked``.
"""
from __future__ import annotations

import math
import re
from copy import deepcopy
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from hashlib import sha256

from . import spt_charts, spt_tables
from .spt_elements import edit_text, validate_element
from .utils.spt_errors import ConflictError, ReferenceError, ResourceLimitError, ValidationError
from .utils.spt_helpers import canonical_json, new_id, require_id

VERSION = 1
MAX_DATASETS, MAX_COLUMNS, MAX_ROWS, MAX_TEXT, MAX_BYTES = 64, 64, 20_000, 5_000, 4 << 20
TYPES = ("text", "number", "integer", "boolean", "date")
AGGREGATES = ("none", "sum", "mean", "count", "min", "max")
MISSING = ("error", "skip", "zero")
FORMULAS = {"add": 2, "subtract": 2, "multiply": 2, "divide": 2}
OPERATIONS = frozenset({"put_dataset", "duplicate_dataset", "remove_dataset", "bind_dataset", "unbind_dataset"})
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")


def state(document):
    """The dataset store of a document, or an empty one. Read only."""
    return document["extensions"].get("datasets") or {"version": VERSION, "items": {}, "bindings": {}}


def _text(value, label, limit=200, *, empty=False):
    if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
        raise ValidationError(f"{label} is text of at most {limit} characters.")
    return value


def _check_cell(value, column, row):
    kind = column["type"]
    if value is None:
        return
    ok = (kind == "text" and isinstance(value, str) and len(value) <= MAX_TEXT
          or kind == "number" and type(value) in (int, float) and math.isfinite(value)
          or kind == "integer" and type(value) is int and abs(value) < 2 ** 53
          or kind == "boolean" and type(value) is bool)
    if kind == "date" and isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            date.fromisoformat(value)
            ok = True
        except ValueError:
            ok = False
    if not ok:
        raise ValidationError(f"Row {row + 1}, column “{column['name']}”: {str(value)[:60]!r} is not a valid {kind}.")


def validate_dataset(value):
    """A clean copy of one dataset's schema and rows, or a ValidationError naming the first problem."""
    if not isinstance(value, dict) or set(value) - {"id", "name", "version", "columns", "rows", "calculated", "source", "digest"}:
        raise ValidationError("A dataset has id, name, columns, rows and optionally calculated and source.")
    name = _text(value.get("name"), "A dataset name")
    columns, rows = value.get("columns"), value.get("rows")
    if not isinstance(columns, list) or not 1 <= len(columns) <= MAX_COLUMNS:
        raise ResourceLimitError(f"A dataset has 1 to {MAX_COLUMNS} columns.")
    if not isinstance(rows, list) or len(rows) > MAX_ROWS:
        raise ResourceLimitError(f"A dataset has at most {MAX_ROWS} rows.")
    keys, names, clean = set(), set(), []
    for column in columns:
        if not isinstance(column, dict) or set(column) - {"key", "name", "type", "unit"}:
            raise ValidationError("A column has key, name, type and optionally unit.")
        key = column.get("key")
        if not isinstance(key, str) or not _KEY.fullmatch(key) or key in keys:
            raise ValidationError("Column keys are unique and use letters, digits and underscores.")
        title = _text(column.get("name"), "A column name")
        if title.strip().casefold() in names:
            raise ValidationError(f"Two columns are called “{title}”. Give each column its own heading.")
        if column.get("type") not in TYPES:
            raise ValidationError(f"Column “{title}” needs a type: {', '.join(TYPES)}.")
        keys.add(key)
        names.add(title.strip().casefold())
        item = {"key": key, "name": title, "type": column["type"]}
        if column.get("unit"):
            item["unit"] = _text(column["unit"], "A unit", 40)
        clean.append(item)
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != len(clean):
            raise ValidationError(f"Row {index + 1} has {len(row) if isinstance(row, list) else 0} values; the dataset has {len(clean)} columns.")
        for cell, column in zip(row, clean):
            _check_cell(cell, column, index)
    by_key = {c["key"]: c for c in clean}
    calculated = []
    for field in value.get("calculated", []):
        if not isinstance(field, dict) or set(field) - {"key", "name", "unit", "op", "args"}:
            raise ValidationError("A calculated column has key, name, op, args and optionally unit.")
        key = field.get("key")
        if not isinstance(key, str) or not _KEY.fullmatch(key) or key in keys:
            raise ValidationError("Column keys are unique and use letters, digits and underscores.")
        title = _text(field.get("name"), "A column name")
        if title.strip().casefold() in names:
            raise ValidationError(f"Two columns are called “{title}”. Give each column its own heading.")
        op, args = field.get("op"), field.get("args")
        if op not in FORMULAS or not isinstance(args, list) or len(args) != FORMULAS[op]:
            raise ValidationError(f"A calculated column uses {', '.join(FORMULAS)} with two arguments.")
        units = []
        for arg in args:
            if isinstance(arg, str):
                column = by_key.get(arg)
                if column is None or column["type"] not in ("number", "integer"):
                    raise ValidationError(f"“{title}” refers to {arg!r}, which is not an earlier number column.")
                units.append(column.get("unit"))
            elif type(arg) not in (int, float) or not math.isfinite(arg):
                raise ValidationError(f"“{title}” takes number columns or finite numbers.")
        if op in ("add", "subtract") and len(units) == 2 and units[0] != units[1]:
            raise ValidationError(f"“{title}” would combine {units[0] or 'a unitless column'} with {units[1] or 'a unitless column'}. Convert the units first.")
        item = {"key": key, "name": title, "op": op, "args": list(args)}
        if field.get("unit"):
            item["unit"] = _text(field["unit"], "A unit", 40)
        calculated.append(item)
        keys.add(key)
        names.add(title.strip().casefold())
        by_key[key] = {"key": key, "name": title, "type": "number", **({"unit": item["unit"]} if "unit" in item else {})}
    out = {"name": name, "columns": clean, "rows": deepcopy(rows)}
    if calculated:
        out["calculated"] = calculated
    source = value.get("source")
    if source is not None:
        if not isinstance(source, dict) or set(source) - {"kind", "name", "sha256"} or any(not isinstance(v, str) or len(v) > 512 for v in source.values()):
            raise ValidationError("A dataset source records kind, name and sha256.")
        out["source"] = dict(source)
    if len(canonical_json(out)) > MAX_BYTES:
        raise ResourceLimitError(f"A dataset can hold at most {MAX_BYTES >> 20} MB.")
    return out


def digest(dataset):
    body = {k: dataset[k] for k in ("columns", "rows", "calculated") if k in dataset}
    return sha256(canonical_json(body)).hexdigest()


def resolved(dataset):
    """``(columns, rows)`` with calculated columns evaluated. Division by zero and missing inputs give ``None``."""
    columns = [dict(c) for c in dataset["columns"]]
    rows = [list(r) for r in dataset["rows"]]
    index = {c["key"]: i for i, c in enumerate(columns)}
    for field in dataset.get("calculated", ()):
        for row in rows:
            a, b = (row[index[x]] if isinstance(x, str) else x for x in field["args"])
            value = None
            if a is not None and b is not None and not (field["op"] == "divide" and b == 0):
                value = {"add": lambda: a + b, "subtract": lambda: a - b,
                         "multiply": lambda: a * b, "divide": lambda: a / b}[field["op"]]()
                if not math.isfinite(value):
                    value = None
            row.append(value)
        index[field["key"]] = len(columns)
        columns.append({"key": field["key"], "name": field["name"], "type": "number", **({"unit": field["unit"]} if "unit" in field else {})})
    return columns, rows


def aggregate(values, how):
    present = [v for v in values if v is not None]
    if how == "count":
        return len(present)
    if not present:
        return None
    if how == "sum":
        return sum(present) if all(type(v) is int for v in present) else math.fsum(present)
    if how == "mean":
        return math.fsum(present) / len(present)
    return min(present) if how == "min" else max(present)


def display(value, decimals=None):
    if value is None:
        return ""
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) in (int, float):
        number = Decimal(repr(value)) if type(value) is float else Decimal(value)
        if decimals is not None:
            number = number.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN)
            if number == 0:
                number = abs(number)
            return f"{number:f}"
        text = f"{number:f}"
        return text[:-2] if text.endswith(".0") else text
    return str(value)


def _column(columns, key, *, numeric=False):
    for i, column in enumerate(columns):
        if column["key"] == key:
            if numeric and column["type"] not in ("number", "integer"):
                raise ValidationError(f"Column “{column['name']}” holds {column['type']}, not numbers.")
            return i, column
    raise ReferenceError(f"The dataset has no column {key!r}.")


def validate_binding(binding, element):
    kind = element["kind"]
    if not isinstance(binding, dict):
        raise ValidationError("A binding names a dataset and the columns to show.")
    if kind == "chart":
        allowed = {"dataset", "category", "series", "aggregate", "missing"}
        series = binding.get("series")
        if not isinstance(series, list) or not 1 <= len(series) <= spt_charts.MAX_SERIES or not all(isinstance(s, str) for s in series):
            raise ValidationError("Choose the number columns to chart.")
        if not isinstance(binding.get("category"), str):
            raise ValidationError("Choose the column that labels the chart.")
        if binding.get("aggregate", "none") not in AGGREGATES:
            raise ValidationError("Aggregate is " + ", ".join(AGGREGATES) + ".")
        if binding.get("missing", "error") not in MISSING:
            raise ValidationError("Missing values are handled as " + ", ".join(MISSING) + ".")
    elif kind == "table":
        allowed = {"dataset", "columns", "decimals"}
        chosen = binding.get("columns")
        if not isinstance(chosen, list) or not 1 <= len(chosen) <= spt_tables.MAX_COLS or not all(isinstance(c, str) for c in chosen):
            raise ValidationError("Choose the columns to show in the table.")
    elif kind == "text":
        allowed = {"dataset", "column", "aggregate", "decimals", "prefix", "suffix"}
        if not isinstance(binding.get("column"), str) or binding.get("aggregate") not in AGGREGATES[1:]:
            raise ValidationError("Linked text shows one column's sum, mean, count, min or max.")
        for key in ("prefix", "suffix"):
            _text(binding.get(key, ""), key, 200, empty=True)
    else:
        raise ValidationError("Data can be shown by a chart, a table or a text box.")
    if set(binding) - allowed or not isinstance(binding.get("dataset"), str):
        raise ValidationError("That binding has fields this kind of object does not use.")
    decimals = binding.get("decimals")
    if decimals is not None and (type(decimals) is not int or not 0 <= decimals <= 12):
        raise ValidationError("Decimals is a whole number from 0 to 12.")


def materialise(element, binding, dataset):
    """The payload ``element`` has when it shows ``dataset`` through ``binding``."""
    columns, rows = resolved(dataset)
    payload = deepcopy(element["payload"])
    kind = element["kind"]
    if kind == "chart":
        ci, _ = _column(columns, binding["category"])
        picked = [_column(columns, key, numeric=True) for key in binding["series"]]
        how, missing = binding.get("aggregate", "none"), binding.get("missing", "error")
        groups = {}
        for number, row in enumerate(rows):
            label = display(row[ci])
            key = label if how != "none" else number
            groups.setdefault(key, (label, []))[1].append(row)
        categories, values = [], [[] for _ in picked]
        for label, members in groups.values():
            cells = [members[0][i] if how == "none" else aggregate([m[i] for m in members], how) for i, _ in picked]
            if any(v is None for v in cells):
                if missing == "error":
                    name = picked[[v is None for v in cells].index(True)][1]["name"]
                    raise ValidationError(f"“{name}” has no value for “{label}”. Choose whether to skip such rows or chart them as zero.")
                if missing == "skip":
                    continue
                cells = [0 if v is None else v for v in cells]
            categories.append(label[:200])
            for out, value in zip(values, cells):
                out.append(value)
        if not categories:
            raise ValidationError("The chosen columns have no rows to chart.")
        if len(categories) > spt_charts.MAX_CATEGORIES:
            raise ResourceLimitError(f"A chart shows at most {spt_charts.MAX_CATEGORIES} categories. Aggregate the rows first.")
        old = payload.get("series", [])
        series = []
        for n, ((_, column), data) in enumerate(zip(picked, values)):
            item = {"name": column["name"], "values": data}
            if column.get("unit"):
                item["unit"] = column["unit"]
            if n < len(old) and "color" in old[n]:
                item["color"] = old[n]["color"]                 # a person's colour choice survives a refresh
            series.append(item)
        payload["categories"], payload["series"] = categories, series
        payload.pop("alt_summary", None)
        spt_charts.validate(payload)
    elif kind == "table":
        picked = [_column(columns, key) for key in binding["columns"]]
        if len(rows) + 1 > spt_tables.MAX_ROWS:
            raise ResourceLimitError(f"A table shows at most {spt_tables.MAX_ROWS - 1} data rows.")
        head = [c["name"] + (f" ({c['unit']})" if c.get("unit") else "") for _, c in picked]
        body = [[display(row[i], binding.get("decimals") if c["type"] == "number" else None) for i, c in picked] for row in rows]
        payload["rows"] = [head, *body]
        for key, size in (("col_widths", len(picked)), ("row_heights", len(body) + 1)):
            if key in payload and len(payload[key]) != size:
                del payload[key]
        payload["header_rows"] = 1
        spt_tables.validate(payload)
    else:
        i, column = _column(columns, binding["column"], numeric=binding["aggregate"] != "count")
        value = aggregate([row[i] for row in rows], binding["aggregate"])
        if value is None:
            raise ValidationError(f"“{column['name']}” has no values to show.")
        payload = edit_text(payload, binding.get("prefix", "") + display(value, binding.get("decimals")) + binding.get("suffix", ""))
    return payload


def _store(work):
    return work["extensions"].setdefault("datasets", {"version": VERSION, "items": {}, "bindings": {}})


def _rebuild(work, element_id, binding, dataset):
    element = work["elements"][element_id]
    element["payload"] = materialise(element, binding, dataset)
    work["elements"][element_id] = validate_element(element, asset_ids=set(work["assets"]))


def apply(work, operation, changed, warnings):
    """Perform one dataset operation on ``work`` (already a private copy)."""
    op = operation["op"]
    store = _store(work)
    items, bindings = store["items"], store["bindings"]
    if op == "put_dataset":
        clean = validate_dataset(operation["dataset"])
        key = operation["dataset"].get("id") or new_id()
        require_id(key, "dataset id")
        current = items.get(key)
        expected = operation.get("expected_version")
        if expected is not None and (current is None or current["version"] != expected):
            raise ConflictError("This dataset changed since you opened it. Review the newer version first.")
        if current is None and len(items) >= MAX_DATASETS:
            raise ResourceLimitError(f"A presentation holds at most {MAX_DATASETS} datasets.")
        clean.update(id=key, version=(current["version"] + 1) if current else 1, digest=digest(clean))
        dependants = [(eid, b) for eid, b in bindings.items() if b["dataset"] == key and eid in work["elements"]]
        locked = [eid for eid, _ in dependants if work["elements"][eid]["locked"]]
        if locked and not operation.get("skip_locked"):
            raise ConflictError("A locked object shows this data. Unlock it, or update the data and leave that object as it is.",
                                context={"element_ids": locked})
        items[key] = clean
        for eid, binding in dependants:
            if eid in locked:
                warnings.append(f"{work['elements'][eid].get('name') or eid} is locked and still shows the previous data.")
                continue
            _rebuild(work, eid, binding, clean)
            changed.add(eid)
        changed.add(key)
    elif op == "duplicate_dataset":
        source = items.get(operation["dataset_id"])
        if source is None:
            raise ReferenceError("dataset does not exist")
        if len(items) >= MAX_DATASETS:
            raise ResourceLimitError(f"A presentation holds at most {MAX_DATASETS} datasets.")
        copy = deepcopy(source)
        copy.update(id=operation.get("new_id") or new_id(), version=1,
                    name=_text(operation.get("name") or source["name"][:193] + " copy", "A dataset name"))
        require_id(copy["id"], "dataset id")
        if copy["id"] in items:
            raise ConflictError("dataset id already exists")
        items[copy["id"]] = copy
        changed.add(copy["id"])
    elif op == "remove_dataset":
        key = operation["dataset_id"]
        if key not in items:
            raise ReferenceError("dataset does not exist")
        users = [eid for eid, b in bindings.items() if b["dataset"] == key]
        if users and not operation.get("detach"):
            raise ConflictError("Objects still show this dataset. Detach them first, or remove it and keep them as they are.",
                                context={"element_ids": users})
        for eid in users:
            del bindings[eid]
        del items[key]
        changed.add(key)
    elif op == "bind_dataset":
        eid = operation["element_id"]
        element = work["elements"].get(eid)
        if element is None:
            raise ReferenceError("element does not exist")
        if element["locked"]:
            raise ConflictError("element is locked")
        binding = deepcopy(operation["binding"])
        validate_binding(binding, element)
        dataset = items.get(binding["dataset"])
        if dataset is None:
            raise ReferenceError("dataset does not exist")
        _rebuild(work, eid, binding, dataset)
        bindings[eid] = binding
        changed.add(eid)
    elif op == "unbind_dataset":
        eid = operation["element_id"]
        if bindings.pop(eid, None) is None:
            raise ReferenceError("That object is not linked to a dataset.")
        changed.add(eid)
    else:
        raise ValidationError(f"unsupported presentation operation: {op}")


def prune(work):
    """Drop bindings of objects that no longer exist, and the whole store once it is empty. Called after every batch."""
    store = work["extensions"].get("datasets")
    if store is None:
        return
    store["bindings"] = {eid: b for eid, b in store["bindings"].items() if eid in work["elements"]}
    if not store["items"] and not store["bindings"]:
        del work["extensions"]["datasets"]


def validate_store(value):
    """Document validation. A binding whose object is gone is tolerated (an older writer may have deleted it)."""
    if (not isinstance(value, dict) or set(value) != {"version", "items", "bindings"} or value["version"] != VERSION
            or not isinstance(value["items"], dict) or not isinstance(value["bindings"], dict)):
        raise ValidationError("invalid dataset store")
    if len(value["items"]) > MAX_DATASETS:
        raise ResourceLimitError("too many datasets")
    for key, item in value["items"].items():
        require_id(key, "dataset id")
        if not isinstance(item, dict) or item.get("id") != key or type(item.get("version")) is not int or item["version"] < 1:
            raise ValidationError("dataset key, id and version must agree")
        if item.get("digest") != digest(validate_dataset(item)):
            raise ValidationError(f"dataset “{item.get('name')}” does not match its recorded digest")
    for binding in value["bindings"].values():
        if not isinstance(binding, dict) or binding.get("dataset") not in value["items"]:
            raise ReferenceError("a data link refers to a missing dataset")


def usage(document):
    """For a dataset manager: each dataset with the objects and slides that show it."""
    store = state(document)
    owner = {eid: (n, s) for n, s in enumerate(document["slides"], 1) for eid in s["object_ids"]}
    out = []
    for key, item in sorted(store["items"].items(), key=lambda kv: (kv[1]["name"].casefold(), kv[0])):
        users = []
        for eid, binding in store["bindings"].items():
            if binding["dataset"] != key or eid not in owner:
                continue
            element = document["elements"][eid]
            try:
                current = materialise(element, binding, item) == element["payload"]
            except Exception:
                current = False
            number, slide = owner[eid]
            users.append({"element_id": eid, "kind": element["kind"], "name": element.get("name") or element["kind"],
                          "slide_id": slide["id"], "slide_number": number, "locked": element["locked"],
                          "current": current, "binding": deepcopy(binding)})
        users.sort(key=lambda u: (u["slide_number"], u["element_id"]))
        columns, _ = resolved(item)
        out.append({"id": key, "name": item["name"], "version": item["version"], "digest": item["digest"],
                    "rows": len(item["rows"]), "columns": columns, "source": deepcopy(item.get("source")), "users": users})
    return out

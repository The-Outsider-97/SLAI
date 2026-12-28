"""Shared datasets: typed contract, bindings, one-transaction refresh, locks, portability."""
import math
from fractions import Fraction
from uuid import uuid4

import pytest

from src.utils.presentation_formats import spt_datasets as D
from src.utils.presentation_formats.utils.spt_errors import ConflictError, ReferenceError, SPTError, ValidationError
from src.utils.spt import SPTDocument

COLS = [{"key": "region", "name": "Region", "type": "text"},
        {"key": "revenue", "name": "Revenue", "type": "number", "unit": "EUR"},
        {"key": "cost", "name": "Cost", "type": "number", "unit": "EUR"}]
ROWS = [["North", 120.5, 80.25], ["South", 99.25, 60.0], ["North", 10.0, 5.5]]
BOX = {"x": 40, "y": 40, "width": 400, "height": 240}


def dataset(rows=ROWS, **extra):
    return {"id": extra.pop("id", str(uuid4())), "name": "Sales", "columns": COLS, "rows": rows, **extra}


@pytest.fixture
def deck():
    doc = SPTDocument.new("Data")
    slide = doc.query_slides()[0]["id"]
    chart = doc.add_chart(slide, [{"name": "x", "values": [1], "color": "#aa0000"}], BOX, categories=["a"], alt_text="c")
    table = doc.add_table(slide, [["old"]], BOX)
    text = doc.add_text(slide, "placeholder", BOX)
    data = dataset()
    key = data["id"]
    doc.apply([{"op": "put_dataset", "dataset": data},
               {"op": "bind_dataset", "element_id": chart, "binding": {"dataset": key, "category": "region", "series": ["revenue"], "aggregate": "sum"}},
               {"op": "bind_dataset", "element_id": table, "binding": {"dataset": key, "columns": ["region", "revenue"], "decimals": 1}},
               {"op": "bind_dataset", "element_id": text, "binding": {"dataset": key, "column": "revenue", "aggregate": "sum", "decimals": 2, "suffix": " EUR"}}])
    return doc, slide, key, chart, table, text


def payloads(doc, slide):
    return {e["id"]: e["payload"] for e in doc.slide_details(slide)["elements"]}


def words(payload):
    return "".join(r["text"] for p in payload["paragraphs"] for r in p["runs"])


def test_bound_objects_match_independently_computed_values(deck):
    doc, slide, key, chart, table, text = deck
    shown = payloads(doc, slide)
    expected = {}
    for region, revenue, _ in ROWS:
        expected[region] = expected.get(region, Fraction(0)) + Fraction(str(revenue))
    assert shown[chart]["categories"] == list(expected)
    assert shown[chart]["series"][0]["values"] == [float(v) for v in expected.values()]
    assert shown[chart]["series"][0]["unit"] == "EUR"
    assert shown[chart]["series"][0]["color"] == "#aa0000"            # an authored colour survives
    assert shown[table]["rows"] == [["Region", "Revenue (EUR)"], ["North", "120.5"], ["South", "99.2"], ["North", "10.0"]]
    assert words(shown[text]) == "229.75 EUR"


def test_refresh_updates_every_view_in_one_revision_and_one_undo(deck):
    doc, slide, key, chart, table, text = deck
    before, revision = payloads(doc, slide), doc.revision
    doc.apply([{"op": "put_dataset", "expected_version": 1, "dataset": dataset([["East", 7.0, 1.0], ["West", 8.0, 2.0]], id=key)}])
    after = payloads(doc, slide)
    assert doc.revision == revision + 1
    assert after[chart]["categories"] == ["East", "West"]
    assert after[table]["rows"][1] == ["East", "7.0"]
    assert words(after[text]) == "15.00 EUR"
    doc.undo()
    assert payloads(doc, slide) == before
    assert doc.dataset(key)["version"] == 1
    doc.redo()
    assert payloads(doc, slide) == after


def test_stale_version_is_refused(deck):
    doc, _, key, *_ = deck
    with pytest.raises(ConflictError):
        doc.apply([{"op": "put_dataset", "expected_version": 9, "dataset": dataset(id=key)}])


def test_a_deleted_column_refuses_the_whole_refresh(deck):
    doc, slide, key, *_ = deck
    before, revision = payloads(doc, slide), doc.revision
    broken = {"id": key, "name": "Sales", "columns": COLS[:1], "rows": [["North"]]}
    with pytest.raises(ReferenceError, match="no column"):
        doc.apply([{"op": "put_dataset", "dataset": broken}])
    assert payloads(doc, slide) == before and doc.revision == revision


def test_locked_views_block_a_refresh_unless_explicitly_skipped(deck):
    doc, slide, key, chart, table, text = deck
    doc.apply([{"op": "update_element", "element_id": chart, "updates": {"locked": True}}])
    frozen = payloads(doc, slide)[chart]
    change = {"op": "put_dataset", "dataset": dataset([["East", 7.0, 1.0]], id=key)}
    with pytest.raises(ConflictError, match="locked"):
        doc.apply([change])
    result = doc.apply([{**change, "skip_locked": True}])
    assert payloads(doc, slide)[chart] == frozen
    assert any("locked" in w for w in result.warnings)
    stale = {u["element_id"]: u["current"] for u in doc.datasets[0]["users"]}
    assert stale[chart] is False and stale[table] is True


@pytest.mark.parametrize("cell", ["12", True, math.nan, math.inf, [1]])
def test_numbers_are_never_coerced(cell):
    doc = SPTDocument.new()
    with pytest.raises(SPTError):
        doc.apply([{"op": "put_dataset", "dataset": dataset([["North", cell, 1.0]])}])


@pytest.mark.parametrize("value", ["2026-02-30", "17/12/2026", "yesterday", 20261217])
def test_dates_are_iso_calendar_dates(value):
    with pytest.raises(ValidationError):
        D.validate_dataset({"name": "d", "columns": [{"key": "d", "name": "Day", "type": "date"}], "rows": [[value]]})


@pytest.mark.parametrize("cell", ["=1+1", "=HYPERLINK(\"http://x\")", "@SUM(A1)", "__import__('os').system('id')"])
def test_formula_like_text_stays_text(cell):
    doc = SPTDocument.new()
    key = str(uuid4())
    doc.apply([{"op": "put_dataset", "dataset": {"id": key, "name": "raw", "columns": [{"key": "c", "name": "Cell", "type": "text"}], "rows": [[cell]]}}])
    assert doc.dataset(key)["rows"] == [[cell]]


def test_validate_dataset(subtests):
    with subtests.test("duplicate headers and ragged rows are named"):
        dup = [{"key": "a", "name": "Total", "type": "number"}, {"key": "b", "name": "total ", "type": "number"}]
        with pytest.raises(ValidationError, match="Two columns"):
            D.validate_dataset({"name": "d", "columns": dup, "rows": []})
        with pytest.raises(ValidationError, match="Row 2"):
            D.validate_dataset({"name": "d", "columns": COLS, "rows": [ROWS[0], ["x"]]})
    with subtests.test("calculated columns and unit safety"):
        calc = [{"key": "margin", "name": "Margin", "unit": "EUR", "op": "subtract", "args": ["revenue", "cost"]},
                {"key": "ratio", "name": "Ratio", "op": "divide", "args": ["margin", "revenue"]}]
        columns, rows = D.resolved(D.validate_dataset(dataset([["N", 100.0, 75.0], ["S", 0.0, 0.0], ["E", None, 1.0]], calculated=calc)))
        assert [r[3:] for r in rows] == [[25.0, 0.25], [0.0, None], [None, None]]
        mixed = [COLS[1], {"key": "kg", "name": "Mass", "type": "number", "unit": "kg"}]
        with pytest.raises(ValidationError, match="Convert the units"):
            D.validate_dataset({"name": "m", "columns": mixed, "rows": [], "calculated": [{"key": "bad", "name": "Bad", "op": "add", "args": ["revenue", "kg"]}]})


@pytest.mark.parametrize("missing,expected", [("skip", (["B"], [2.0])), ("zero", (["A", "B"], [0, 2.0]))])
def test_missing_values_follow_the_binding(missing, expected):
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    chart = doc.add_chart(slide, [{"values": [1]}], BOX, categories=["a"], alt_text="c")
    key = str(uuid4())
    data = {"id": key, "name": "g", "columns": COLS[:2], "rows": [["A", None], ["B", 2.0]]}
    binding = {"dataset": key, "category": "region", "series": ["revenue"]}
    with pytest.raises(ValidationError, match="no value"):
        doc.apply([{"op": "put_dataset", "dataset": data}, {"op": "bind_dataset", "element_id": chart, "binding": binding}])
    doc.apply([{"op": "put_dataset", "dataset": data}, {"op": "bind_dataset", "element_id": chart, "binding": {**binding, "missing": missing}}])
    payload = payloads(doc, slide)[chart]
    assert (payload["categories"], payload["series"][0]["values"]) == expected


@pytest.mark.parametrize("values,how,expected", [
    ([0.1] * 10, "sum", math.fsum([0.1] * 10)), ([1e16, 1.0, -1e16], "sum", 1.0), ([2, 3, None], "mean", 2.5),
    ([2, 3, None], "count", 2), ([None], "max", None), ([10 ** 15, 1], "sum", 10 ** 15 + 1)])
def test_aggregates(values, how, expected):
    assert D.aggregate(values, how) == expected


@pytest.mark.parametrize("value,decimals,expected", [
    (2.675, 2, "2.68"), (99.25, 1, "99.2"), (99.35, 1, "99.4"), (-0.04, 1, "0.0"), (12.0, None, "12"), (None, 2, "")])
def test_display_rounding_is_half_even_on_the_decimal_value(value, decimals, expected):
    assert D.display(value, decimals) == expected


def test_removal_checks_references(deck):
    doc, slide, key, chart, *_ = deck
    with pytest.raises(ConflictError, match="still show"):
        doc.apply([{"op": "remove_dataset", "dataset_id": key}])
    before = payloads(doc, slide)
    doc.apply([{"op": "remove_dataset", "dataset_id": key, "detach": True}])
    assert payloads(doc, slide) == before and doc.datasets == []


def test_deleting_a_bound_object_drops_its_binding(deck):
    doc, _, key, chart, *_ = deck
    doc.apply([{"op": "remove_element", "element_id": chart}])
    assert chart not in {u["element_id"] for u in doc.datasets[0]["users"]}
    doc.validate().raise_for_errors()


def test_save_reopen_and_duplicate(deck, tmp_path):
    doc, slide, key, *_ = deck
    path = tmp_path / "data.spt"
    doc.save(path)
    again = SPTDocument.open(path)
    assert again.datasets == doc.datasets
    assert doc.duplicate().dataset(key) == doc.dataset(key)


def test_a_reader_without_dataset_support_sees_ordinary_objects(deck):
    doc, slide, *_ = deck
    bound = payloads(doc, slide)
    stripped = SPTDocument({**doc._data, "extensions": {}}, doc._assets)
    stripped.validate().raise_for_errors()
    assert payloads(stripped, slide) == bound
    assert stripped.to_pptx() is not None


def test_a_tampered_dataset_fails_validation(deck, tmp_path):
    doc, *_ = deck
    doc._data["extensions"]["datasets"]["items"][next(iter(doc._data["extensions"]["datasets"]["items"]))]["rows"][0][1] = 999.0
    with pytest.raises(SPTError, match="digest"):
        doc.validate().raise_for_errors()


def test_documents_without_datasets_are_byte_identical_after_an_edit():
    doc = SPTDocument.new()
    doc.apply([{"op": "rename_presentation", "title": "Same"}])
    assert doc._data["extensions"] == {}

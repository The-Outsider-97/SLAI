"""The Data ribbon on the server: native charts, tables, diagrams and connectors, their editing, validation and file compatibility."""
import uuid

import pytest

from src.utils.presentation_formats import spt_charts, spt_connectors, spt_diagrams, spt_import, spt_tables
from src.utils.presentation_formats.utils.spt_errors import ConflictError, ValidationError
from src.utils.spt import SPTDocument

B = {"x": 60, "y": 60, "width": 420, "height": 260}
GRID = [["", "North", "South"], ["Q1", 4, 3], ["Q2", 6, 4], ["Q3", "5", "6"], ["Q4", "1,200", "7%"]]


def deck():
    doc = SPTDocument.new("Data")
    return doc, doc.query_slides()[0]["id"]


def put(doc, slide, op, **extra):
    eid = str(uuid.uuid4())
    doc.apply([{"op": op, "slide_id": slide, "element_id": eid, **extra}])
    return eid


def element(doc, slide, eid):
    return next(e for e in doc.slide_details(slide)["elements"] if e["id"] == eid)


def commands(doc, slide):
    return {c["id"]: c for c in doc.compile_slide(slide)["commands"] if "id" in c}


@pytest.mark.parametrize("kind", spt_charts.TYPES)
def test_every_chart_family_is_drawn_natively_with_an_accessible_description(kind):
    doc, slide = deck()
    eid = put(doc, slide, "insert_chart", chart_type=kind, bounds=B)
    command = commands(doc, slide)[eid]
    assert command["drawing"] and all("t" in item for item in command["drawing"])
    el = element(doc, slide, eid)
    assert el["accessibility"]["alt_text"] and kind.capitalize() in el["accessibility"]["alt_text"]


def test_chart_data_comes_from_a_grid_and_numbers_are_read_leniently():
    doc, slide = deck()
    eid = put(doc, slide, "insert_chart", chart_type="column", bounds=B, grid=GRID)
    series = element(doc, slide, eid)["payload"]["series"]
    assert series[0]["values"] == [4, 6, 5, 1200] and series[1]["values"] == [3, 4, 6, 0.07]


def test_apply(subtests):
    with subtests.test("a bad cell is named and nothing changes"):
        doc, slide = deck()
        eid = put(doc, slide, "insert_chart", bounds=B, grid=GRID)
        before = doc.revision
        with pytest.raises(ValidationError, match="Row 3, column B"):
            doc.apply([{"op": "set_chart", "element_id": eid, "grid": [["", "N"], ["a", 1], ["b", "oops"]]}])
        assert doc.revision == before
    with subtests.test("chart options and undo"):
        doc, slide = deck()
        eid = put(doc, slide, "insert_chart", chart_type="column", bounds=B, grid=GRID)
        doc.apply([{"op": "set_chart", "element_id": eid, "grouping": "stacked", "title": "Sales", "labels": True, "legend": "top"}])
        p = element(doc, slide, eid)["payload"]
        assert p["grouping"] == "stacked" and p["title"] == "Sales"
        doc.undo()
        assert "title" not in element(doc, slide, eid)["payload"]
    with subtests.test("tables merge split insert delete and text round trip"):
        doc, slide = deck()
        eid = put(doc, slide, "insert_table", bounds=B, rows=3, columns=3)
        doc.apply([{"op": "edit_table", "element_id": eid, "action": "from_text", "text": "a\tb\tc\n1\t2\t3\n4\t5\t6"}])
        doc.apply([{"op": "edit_table", "element_id": eid, "action": "merge", "range": [0, 0, 0, 1]}])
        rows = element(doc, slide, eid)["payload"]["rows"]
        assert rows[0][0]["colspan"] == 2 and rows[0][1]["covered"]
        doc.apply([{"op": "edit_table", "element_id": eid, "action": "insert_rows", "at": 1, "count": 1}])
        assert len(element(doc, slide, eid)["payload"]["rows"]) == 4
        doc.apply([{"op": "edit_table", "element_id": eid, "action": "split", "at": [0, 0]}])
        assert "colspan" not in str(element(doc, slide, eid)["payload"]["rows"][0][0]) or element(doc, slide, eid)["payload"]["rows"][0][0].get("colspan", 1) == 1
        text = spt_tables.to_text(element(doc, slide, eid)["payload"])
        assert text.startswith("a b\t") and "1\t2\t3" in text        # merging joined the two cells' text
    with subtests.test("editing the outline keeps node ids and links"):
        doc, slide = deck()
        eid = put(doc, slide, "insert_diagram", layout="process", outline="Plan\nBuild\nShip", links="Ship -> Plan : repeat", bounds=B)
        before = {n["text"]: n["id"] for n in element(doc, slide, eid)["payload"]["nodes"]}
        edge = element(doc, slide, eid)["payload"]["edges"][0]["id"]
        doc.apply([{"op": "set_diagram", "element_id": eid, "outline": "Plan\nBuild\nTest\nShip", "links": "Ship -> Plan : repeat"}])
        p = element(doc, slide, eid)["payload"]
        after = {n["text"]: n["id"] for n in p["nodes"]}
        assert after["Plan"] == before["Plan"] and after["Ship"] == before["Ship"] and p["edges"][0]["id"] == edge
    with subtests.test("changing a diagram arrangement keeps the content"):
        doc, slide = deck()
        eid = put(doc, slide, "insert_diagram", layout="hierarchy", outline="A\n  B\n  C", bounds=B)
        texts = [n["text"] for n in element(doc, slide, eid)["payload"]["nodes"]]
        doc.apply([{"op": "set_diagram", "element_id": eid, "layout": "cycle"}])
        assert [n["text"] for n in element(doc, slide, eid)["payload"]["nodes"]] == texts
    with subtests.test("removing an object leaves the connector ending where it met it"):
        doc, slide = deck()
        a, b = shapes_pair(doc, slide)
        c = put(doc, slide, "insert_connector", start={"element_id": a, "anchor": "right"}, end={"element_id": b, "anchor": "left"})
        doc.apply([{"op": "remove_element", "element_id": b}])
        end = element(doc, slide, c)["payload"]["end"]
        assert end == {"x": 400.0, "y": 330.0}
        doc.undo()
        assert element(doc, slide, c)["payload"]["end"]["element_id"] == b
    with subtests.test("a connector cannot join objects of another slide"):
        doc, slide = deck()
        a, _ = shapes_pair(doc, slide)
        second = doc.apply([{"op": "add_slide"}]) and doc.query_slides()[-1]["id"]
        with pytest.raises(ValidationError):
            put(doc, second, "insert_connector", start={"element_id": a, "anchor": "right"}, end={"x": 10, "y": 10})
    with subtests.test("duplicated slides keep their connectors attached to the copies"):
        doc, slide = deck()
        a, b = shapes_pair(doc, slide)
        c = put(doc, slide, "insert_connector", start={"element_id": a, "anchor": "right"}, end={"element_id": b, "anchor": "left"})
        doc.apply([{"op": "duplicate_slide", "slide_id": slide}])
        copy = doc.query_slides()[1]["id"]
        els = doc.slide_details(copy)["elements"]
        ids = {e["id"] for e in els}
        link = next(e for e in els if e["kind"] == "connector")["payload"]
        assert link["start"]["element_id"] in ids and link["start"]["element_id"] != a and link["end"]["element_id"] in ids


def test_chart_data_table_is_available_for_screen_readers():
    doc, slide = deck()
    eid = put(doc, slide, "insert_chart", bounds=B, grid=GRID)
    rows = spt_charts.table(element(doc, slide, eid)["payload"])
    assert rows[0] == ["", "Q1", "Q2", "Q3", "Q4"] and rows[1][0] == "North"


def test_read(subtests):
    with subtests.test("import formats give the same grid"):
        csv = b"Region,North,South\nQ1,4,3\nQ2,6,4\n"
        tsv = csv.replace(b",", b"\t")
        js = b'[{"Region":"Q1","North":4,"South":3},{"Region":"Q2","North":6,"South":4}]'
        yml = b"- Region: Q1\n  North: 4\n  South: 3\n- Region: Q2\n  North: 6\n  South: 4\n"
        grids = [spt_import.read(n, raw)["rows"] for n, raw in (("a.csv", csv), ("a.tsv", tsv), ("a.json", js), ("a.yaml", yml))]
        assert all([[str(c) for c in r] for r in g] == [[str(c) for c in r] for r in grids[0]] for g in grids)
    with subtests.test("pptx export writes a real table and shapes with honest findings"):
        import io, zipfile
        from xml.dom import minidom
        doc, slide = deck()
        ids = _put_everything(doc, slide)
        raw, report = doc.to_pptx()
        xml = zipfile.ZipFile(io.BytesIO(raw)).read("ppt/slides/slide1.xml").decode()
        minidom.parseString(xml)                                          # well formed
        assert "<a:tbl>" in xml and 'gridSpan' not in xml or "<a:tbl>" in xml
        assert 'rowSpan="2"' in xml and 'vMerge="1"' in xml and "firstRow" in xml
        kinds = {(f["feature"], f["mapping"]) for f in report.as_dict()["findings"]}
        assert ("chart", "approximate") in kinds and ("diagram", "approximate") in kinds and ("connector", "approximate") in kinds
        assert not any(f["feature"] == "table" for f in report.as_dict()["findings"])


def test_a_table_too_large_is_refused_with_the_limits():
    doc, slide = deck()
    with pytest.raises(ValidationError, match="200 rows"):
        put(doc, slide, "insert_table", bounds=B, rows=500, columns=3)


@pytest.mark.parametrize("layout", spt_diagrams.LAYOUTS)
def test_every_diagram_layout_is_drawn_from_its_nodes(layout):
    doc, slide = deck()
    outline = "CEO\n  Product\n  Sales" if layout == "hierarchy" else "One\nTwo\nThree\nFour"
    eid = put(doc, slide, "insert_diagram", layout=layout, outline=outline, bounds=B)
    assert commands(doc, slide)[eid]["drawing"]


def test_a_link_to_a_missing_node_is_explained():
    doc, slide = deck()
    with pytest.raises(ValidationError, match="not one of the lines"):
        put(doc, slide, "insert_diagram", layout="process", outline="A\nB", links="A -> Z", bounds=B)


def shapes_pair(doc, slide):
    a = str(uuid.uuid4()); b = str(uuid.uuid4())
    doc.apply([{"op": "insert_shape", "slide_id": slide, "element_id": a, "kind": "rectangle", "bounds": {"x": 40, "y": 40, "width": 100, "height": 60}},
               {"op": "insert_shape", "slide_id": slide, "element_id": b, "kind": "rectangle", "bounds": {"x": 400, "y": 300, "width": 100, "height": 60}}])
    return a, b


@pytest.mark.parametrize("route", spt_connectors.ROUTES)
def test_connectors_follow_the_objects_they_join(route):
    doc, slide = deck()
    a, b = shapes_pair(doc, slide)
    c = put(doc, slide, "insert_connector", start={"element_id": a, "anchor": "right"}, end={"element_id": b, "anchor": "left"}, route=route)
    first = commands(doc, slide)[c]["bounds"]
    doc.apply([{"op": "update_element", "element_id": b, "updates": {"bounds": {"x": 600, "y": 400, "width": 100, "height": 60}}}])
    second = commands(doc, slide)[c]["bounds"]
    assert second["x"] + second["width"] > first["x"] + first["width"] + 150


def requires(doc):
    import io, json, zipfile
    with zipfile.ZipFile(io.BytesIO(doc.dumps())) as archive:
        return json.loads(archive.read("manifest.json"))["requires"]


def test_apply_2(subtests):
    with subtests.test("new objects need a reader that knows them and plain old ones do not"):
        doc, slide = deck()
        old = put(doc, slide, "insert_chart", chart_type="line", bounds=B)
        plain = {"chart_type": "line", "categories": ["a", "b"], "series": [{"name": "s", "values": [1, 2]}]}
        doc.apply([{"op": "update_element", "element_id": old, "updates": {"payload": plain}}])
        assert "data-objects-v1" not in requires(doc)
        put(doc, slide, "insert_chart", chart_type="radar", bounds=B)
        assert "data-objects-v1" in requires(doc)
    with subtests.test("table widths rows and a wrong edit are handled in words"):
        doc, slide = deck()
        eid = put(doc, slide, "insert_table", bounds=B, rows=2, columns=3)
        doc.apply([{"op": "edit_table", "element_id": eid, "action": "resize", "col_widths": [0.5, 0.25, 0.25]}])
        assert element(doc, slide, eid)["payload"]["col_widths"] == [0.5, 0.25, 0.25]
        for bad, text in (({"action": "delete_rows", "first": 0, "last": 1}, "at least one row"), ({"action": "merge", "range": [0, 0, 5, 5]}, "outside the table"),
                          ({"action": "resize", "col_widths": [1, 2]}, "one positive number"), ({"action": "nonsense"}, "Choose a table action")):
            with pytest.raises(ValidationError, match=text):
                doc.apply([{"op": "edit_table", "element_id": eid, **bad}])
        doc.apply([{"op": "edit_table", "element_id": eid, "action": "fit_to_slide"}])
        assert element(doc, slide, eid)["bounds"]["width"] > 800
    with subtests.test("a table cannot carry markup or unknown keys"):
        doc, slide = deck()
        eid = put(doc, slide, "insert_table", bounds=B, rows=2, columns=2)
        with pytest.raises(ValidationError):
            doc.apply([{"op": "edit_table", "element_id": eid, "action": "format", "range": [0, 0, 0, 0], "style": {"onclick": "x"}}])
        doc.apply([{"op": "edit_table", "element_id": eid, "action": "set_cells", "at": [0, 0], "values": [["<img src=x onerror=alert(1)>"]]}])
        assert "<img" in spt_tables.to_text(element(doc, slide, eid)["payload"])          # kept as text; the screen only ever sets text content
    with subtests.test("charts refuse what cannot be drawn and say why"):
        doc, slide = deck()
        eid = put(doc, slide, "insert_chart", chart_type="pie", bounds=B, grid=[["", "S"], ["a", 1], ["b", 2]])
        for bad, text in (({"chart_type": "waterfall"}, "Choose a chart type"), ({"grid": [["", "S"], ["a", -1], ["b", 0]]}, "add up to more than zero"),
                          ({"grid": [["only a header"]]}, "header row")):
            with pytest.raises(ValidationError, match=text):
                doc.apply([{"op": "set_chart", "element_id": eid, **bad}])
        with pytest.raises(ValidationError, match="Choose a chart type"):
            put(doc, slide, "insert_chart", chart_type="3d-pie", bounds=B)


def _put_everything(doc, slide):
    ids = {}
    ids["chart"] = put(doc, slide, "insert_chart", chart_type="pie", bounds={"x": 20, "y": 20, "width": 300, "height": 200}, grid=GRID[:4], title="Share")
    ids["donut"] = put(doc, slide, "insert_chart", chart_type="donut", bounds={"x": 330, "y": 20, "width": 300, "height": 200})
    ids["table"] = put(doc, slide, "insert_table", bounds={"x": 20, "y": 230, "width": 400, "height": 120}, rows=3, columns=3)
    doc.apply([{"op": "edit_table", "element_id": ids["table"], "action": "from_text", "text": "Name\tQ1\tQ2\nA\t1\t2\nB\t3\t4"},
               {"op": "edit_table", "element_id": ids["table"], "action": "merge", "range": [1, 1, 2, 1]}])
    ids["diagram"] = put(doc, slide, "insert_diagram", layout="cycle", outline="Plan\nDo\nCheck", bounds={"x": 440, "y": 230, "width": 300, "height": 200})
    a, b = shapes_pair(doc, slide)
    ids["connector"] = put(doc, slide, "insert_connector", start={"element_id": a, "anchor": "right"}, end={"element_id": b, "anchor": "top"}, route="orthogonal", label="go")
    return ids


def test_svg_export_draws_every_data_object_without_placeholders():
    from src.utils.presentation_formats.spt_interchange import slide_to_svg
    doc, slide = deck()
    _put_everything(doc, slide)
    svg, report = doc.to_svg(slide)
    text = svg.decode()
    assert "accessible placeholder" not in str(report.as_dict()) and "<path" in text and "Share" in text and "Plan" in text and "Name" in text


def test_add_chart_charts(subtests):
    # Files made before the Data tab stored a bare chart or table. They open unchanged and now draw as real charts and tables.
    with subtests.test("older charts and tables still open and are drawn natively"):
        doc, slide = deck()
        chart = doc.add_chart(slide, [{"name": "Sales", "values": [1, 3, 2]}], {"x": 10, "y": 10, "width": 300, "height": 200}, chart_type="line", categories=["a", "b", "c"], alt_text="Sales by letter")
        bar = doc.add_chart(slide, [{"name": "Sales", "values": [1, 3, 2]}], {"x": 10, "y": 220, "width": 300, "height": 200}, chart_type="bar", categories=["a", "b", "c"], alt_text="Sales by letter")
        table = doc.add_table(slide, [["Name", "Score"], ["Ann", 9], ["Bo", "7"]], {"x": 330, "y": 10, "width": 300, "height": 120})
        seen = commands(doc, slide)
        assert seen[chart]["drawing"] and seen[bar]["drawing"] and [c["text"] for c in seen[table]["table"]["cells"]] == ["Name", "Score", "Ann", "9", "Bo", "7"]
        assert "data-objects-v1" not in requires(doc)                      # nothing a reader of that time could not open
        again = SPTDocument.from_bytes(doc.dumps())
        assert commands(again, again.query_slides()[0]["id"])[chart]["drawing"]
    with subtests.test("default new charts are columns"):
        doc, slide = deck()
        eid = doc.add_chart(slide, [{"name": "s", "values": [1, 2]}], {"x": 0, "y": 0, "width": 200, "height": 100}, categories=["a", "b"], alt_text="two values")
        assert element(doc, slide, eid)["payload"]["chart_type"] == "column"


def test_the_import_and_preview_routes_explain_bad_input_and_change_nothing():
    import requests
    from test_spt_templates_browser import local_app

    doc, slide = deck()
    eid = put(doc, slide, "insert_chart", chart_type="column", bounds=B, grid=GRID[:3])
    revision = doc.revision
    with local_app(doc) as url, requests.Session() as client:
        client.get(url + "/?token=spt-editor-test").raise_for_status()
        client.headers.update({"X-SLAI-Spt": "1"})
        ok = client.post(url + "/api/data/import", params={"name": "a.csv", "slide": slide, "element": eid}, data=b"Q,North,South\nQ1,4,3\nQ2,6,5\n").json()["data"]
        assert ok["rows"][1] == ["Q1", "4", "3"] and ok["compare"]["changed"] == 1
        assert ok["source"]["format"] == "csv" and len(ok["source"]["digest"]) == 16
        for name, raw, text in (("bad.json", b"{not json", "could not be read"), ("empty.csv", b"", "Choose a file"), ("big.csv", b"a,b\n" + b"1,2\n" * 3_000_000, "too large")):
            answer = client.post(url + "/api/data/import", params={"name": name}, data=raw)
            assert answer.status_code in (400, 413) and text in answer.text, (name, answer.text[:200])
        preview = client.post(url + "/api/data/preview", json={"kind": "diagram", "payload": {"layout": "cycle"}, "outline": "A\nB\nC", "width": 300, "height": 200}).json()["data"]
        assert preview["items"] and "Cycle diagram" in preview["summary"]
        bad = client.post(url + "/api/data/preview", json={"kind": "chart", "payload": {"chart_type": "pie"}, "grid": [["", "S"], ["a", "x"]]})
        assert bad.status_code == 400 and "Row 2, column B" in bad.text
        assert client.get(url + "/api/data/tables").json()["data"]["charts"][0] == "column"
    assert doc.revision == revision                                      # looking, previewing and refusing never edit the deck


def test_the_stage_two_demo_deck_opens_and_exports_every_kind_of_object():
    import io, zipfile
    from pathlib import Path
    pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
    from applications.spt import server
    deck = SPTDocument.open(Path(server.__file__).parent / "examples" / "stage2-demo.spt")
    slides = deck.query_slides()
    assert len(slides) == 8
    raw, report = deck.to_pptx()
    names = zipfile.ZipFile(io.BytesIO(raw)).namelist()
    assert sum(n.startswith("ppt/slides/slide") and n.endswith(".xml") for n in names) == 8
    xml = "".join(zipfile.ZipFile(io.BytesIO(raw)).read(n).decode() for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml"))
    assert "<a:tbl>" in xml and "Connector" in xml or "cxnSp" in xml or "grpSp" in xml
    for slide in slides:
        svg, _ = deck.to_svg(slide["id"])
        assert b"<svg" in svg

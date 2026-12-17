"""The Data tab in the real editor: charts with preview and import, tables, diagrams, connectors, a show and an offline copy."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_spt_studio import browser, open_editor  # noqa: F401,E402
from test_spt_templates_browser import local_app, settle  # noqa: E402

from src.utils.spt import SPTDocument  # noqa: E402


def things(doc, kind):
    slide = doc.query_slides()[0]["id"]
    return [e for e in doc.slide_details(slide)["elements"] if e["kind"] == kind]


def data_tab(page):
    page.locator('button.ribbon-tab[aria-controls="tabData"]').click()


def test_a_chart_is_previewed_while_typing_imported_from_a_file_and_edited_later(browser, tmp_path):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Charts")
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        data_tab(page)
        page.locator("#insertChart").click()
        expect(page.locator("#chartPreview svg")).to_be_visible()
        page.locator("#chartKind").select_option("line")
        page.locator("#chartTitle").fill("Sales")
        expect(page.locator("#chartPreview")).to_contain_text("Sales")
        page.locator('.data-cell[data-r="1"][data-c="1"]').fill("oops")           # not a number: said in words, the picture stays
        expect(page.locator("dialog [role=status]").first).to_contain_text("Row 2, column B")
        page.locator('.data-cell[data-r="1"][data-c="1"]').fill("10")
        csv = tmp_path / "north.csv"
        csv.write_text("Region,2024,2025\nNorth,5,9\nSouth,7,\"1,200\"\n", encoding="utf-8")
        with page.expect_file_chooser() as chooser:
            page.locator("#chartImport").click()
        chooser.value.set_files(str(csv))
        expect(page.locator("#chartSource")).to_contain_text("north.csv")
        page.get_by_role("button", name="Insert chart").click()
        settle(page)
        chart = things(doc, "chart")[0]
        assert chart["payload"]["chart_type"] == "line" and chart["payload"]["title"] == "Sales"
        assert chart["payload"]["series"][1]["values"] == [9, 1200] and chart["payload"]["data_source"]["name"] == "north.csv"
        expect(page.locator('[data-object] [role="img"]').first).to_be_visible()      # drawn, not a placeholder
        assert page.locator(".slide-placeholder").count() == 0
        # the chart is chosen: edit its type from the dialog and undo it
        page.locator("#editChart").click()
        page.locator("#chartKind").select_option("donut")
        page.get_by_role("button", name="Apply", exact=True).click()
        settle(page)
        assert things(doc, "chart")[0]["payload"]["chart_type"] == "donut"
        before = doc.revision
        page.locator("#undo").click()
        settle(page)
        assert things(doc, "chart")[0]["payload"]["chart_type"] == "line" and doc.revision == before + 1
        # refreshing from the same file says so, and a changed file is counted before anything changes
        page.locator("#editChart").click()
        csv.write_text("Region,2024,2025\nNorth,5,9\nSouth,8,\"1,200\"\n", encoding="utf-8")
        page.once("dialog", lambda d: (setattr(page, "_asked", d.message), d.accept()))
        with page.expect_file_chooser() as chooser:
            page.locator("#chartRefresh").click()
        chooser.value.set_files(str(csv))
        settle(page)
        assert "1 cell changes" in page._asked
        page.get_by_role("button", name="Cancel").click()


def test_a_table_is_typed_merged_formatted_and_stays_a_real_table_on_the_slide(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Tables")
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        data_tab(page)
        page.locator("#insertTable").click()
        page.locator("#newRows").fill("3")
        page.locator("#newCols").fill("3")
        page.get_by_role("button", name="Insert table").click()
        settle(page)
        assert len(things(doc, "table")) == 1
        page.locator("#editTable").click()
        page.locator('.data-cell[data-r="0"][data-c="0"]').fill("Name")
        page.locator('.data-cell[data-r="0"][data-c="0"]').press("Tab")
        settle(page)
        page.locator('.table-grid .data-cell[data-r="0"][data-c="1"]').fill("Q1")
        page.locator('.table-grid .data-cell[data-r="0"][data-c="1"]').press("Tab")
        settle(page)
        assert doc.slide_details(doc.query_slides()[0]["id"])["elements"][0]["payload"]["rows"][0][:2] == ["Name", "Q1"]
        page.locator('.table-grid .data-cell[data-r="1"][data-c="0"]').click()
        page.locator('.table-grid .data-cell[data-r="2"][data-c="1"]').click(modifiers=["Shift"])
        page.locator("#tblMerge").click()
        settle(page)
        merged = things(doc, "table")[0]["payload"]["rows"][1][0]
        assert merged["rowspan"] == 2 and merged["colspan"] == 2
        expect(page.locator("#tblSplit")).to_be_enabled()
        page.locator("#tblBold").click()
        settle(page)
        assert things(doc, "table")[0]["payload"]["rows"][1][0]["bold"] is True
        page.locator('.table-grid .data-cell[data-r="0"][data-c="2"]').click()
        page.locator("#tblMerge").click()                                           # merging one cell is explained, nothing breaks
        expect(page.locator("dialog [role=status]").first).to_contain_text("at least two cells")
        page.get_by_role("button", name="Done").click()
        th = page.locator('[data-object] table.spt-table th[scope="col"]')
        expect(th.first).to_be_visible()
        assert page.locator('[data-object] table.spt-table [rowspan="2"][colspan="2"]').count() >= 1


def test_a_diagram_follows_its_text_and_connectors_follow_their_objects(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Diagrams")
    slide = doc.query_slides()[0]["id"]
    doc.apply([{"op": "insert_shape", "slide_id": slide, "element_id": "11111111-1111-4111-8111-111111111111", "kind": "rectangle", "bounds": {"x": 60, "y": 60, "width": 120, "height": 70}},
               {"op": "insert_shape", "slide_id": slide, "element_id": "22222222-2222-4222-8222-222222222222", "kind": "ellipse", "bounds": {"x": 600, "y": 380, "width": 120, "height": 70}}])
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        data_tab(page)
        page.locator("#insertDiagram").click()
        page.locator("#diagramLayout").select_option("hierarchy")
        page.locator("#diagramOutline").fill("Team\n  Design\n  Build")
        expect(page.locator("#diagramPreview")).to_contain_text("Hierarchy diagram")
        page.locator("#diagramLinks").fill("Design -> Nowhere")
        expect(page.locator("dialog [role=status]").first).to_contain_text("not one of the lines")
        page.locator("#diagramLinks").fill("")
        page.get_by_role("button", name="Insert diagram").click()
        settle(page)
        assert [n["text"] for n in things(doc, "diagram")[0]["payload"]["nodes"]] == ["Team", "Design", "Build"]
        # a connector between the two shapes: pick the first, then the second
        page.locator("#connectTool").click()
        page.locator(".object-hit[data-object=\"11111111-1111-4111-8111-111111111111\"]").click()
        page.locator(".object-hit[data-object=\"22222222-2222-4222-8222-222222222222\"]").click()
        settle(page)
        link = things(doc, "connector")[0]["payload"]
        assert link["start"]["element_id"].startswith("1111") and link["end"]["element_id"].startswith("2222")
        assert link["start"]["anchor"] == "right" and link["end"]["anchor"] == "left"
        # the panel offers the route; changing it is one edit
        page.locator("#connRoute").select_option("curved")
        settle(page)
        assert things(doc, "connector")[0]["payload"]["route"] == "curved"


def test_the_offline_web_copy_and_a_show_draw_every_data_object_with_a_moving_connector(tmp_path):
    """Offline: the copy has no server, so every picture must travel inside the page, and a connector must follow a moving object."""
    from playwright.sync_api import sync_playwright
    from applications.spt import share
    sys.path.insert(0, str(Path(__file__).parent))
    from test_spt_data import _put_everything, put, shapes_pair, deck

    doc, slide = deck()
    ids = _put_everything(doc, slide)
    first = doc.slide_details(slide)["elements"]
    a = next(e for e in first if e["kind"] == "shape")["id"]
    track = {"id": "33333333-3333-4333-8333-333333333333", "target_id": a, "property": "x", "effect": "keyframe", "order": 0, "easing": "linear",
             "duration": 2.0, "delay": 0.0, "trigger": "absolute", "keyframes": [{"offset": 0, "value": 40.0}, {"offset": 1, "value": 300.0}]}
    doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": [track]}])
    web = share.show_data(doc)
    moving = [f for seg in web["slides"][0]["segments"] for f in seg["frames"] if f]
    connector_frames = [c["drawing"] for frame in moving for c in frame if c["id"] == ids["connector"]]
    assert connector_frames and connector_frames[0] != connector_frames[-1]            # the line follows the object frame by frame
    page_html, _, _ = share.build(doc, "web", options={}, pictures=[b"x"], client_dir=Path("applications/spt/dist"))
    out = tmp_path / "copy.html"
    out.write_bytes(page_html)
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1280, "height": 800})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(out.as_uri())
        page.wait_for_timeout(1200)
        text = page.content()
        assert not errors, errors
        assert page.locator("div.slide-placeholder").count() == 0
        assert page.locator("table.spt-table").count() >= 1 and page.locator('[role="img"] path').count() > 5
        b.close()

"""The shape gallery, settings and on-slide handles in the real editor."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_spt_studio import browser, open_editor  # noqa: F401,E402
from test_spt_templates_browser import local_app, settle  # noqa: E402

from src.utils.spt import SPTDocument  # noqa: E402


def shapes_on(doc):
    slide = doc.query_slides()[0]["id"]
    return [e for e in doc.slide_details(slide)["elements"] if e["kind"] == "shape"]


def test_the_gallery_searches_inserts_and_changes_a_shape_with_settings_and_a_handle(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Gallery")
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        page.locator("#insertShape").click()
        expect(page.locator(".shape-tile").first).to_be_visible()
        assert page.locator(".shape-tile").count() >= 30
        page.locator(".shape-search").fill("circuit")                         # a keyword, not a name
        assert {t.get_attribute("aria-label") for t in page.locator(".shape-tile").all()} == {"Resistor", "Ground", "Capacitor"}
        page.locator(".shape-search").fill("star")
        page.locator('[data-shape="star"]').click()
        settle(page)
        star = shapes_on(doc)[-1]
        assert star["payload"]["shape"] == "star" and star["name"] == "Star" and len(star["payload"]["geometry"]["vertices"]) == 10
        expect(page.locator('[data-param="points"]')).to_be_visible()
        page.locator('[data-param="points"]').fill("8")
        page.locator('[data-param="points"]').press("Tab")
        settle(page)
        assert len(shapes_on(doc)[-1]["payload"]["geometry"]["vertices"]) == 16
        page.locator('[data-param="inner"]').fill("5")                          # outside the range: said out loud, nothing changes
        page.locator('[data-param="inner"]').press("Tab")
        assert shapes_on(doc)[-1]["payload"]["params"]["inner"] == 0.4

        handle = page.locator("[data-shape-handle]")
        expect(handle).to_have_count(1)
        box = handle.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 - 12, steps=6)
        page.mouse.up()
        settle(page)
        assert shapes_on(doc)[-1]["payload"]["params"]["inner"] > 0.4          # pulled toward the centre: a fatter star
        revision = doc.revision
        page.locator("#undo").click()
        settle(page)
        assert shapes_on(doc)[-1]["payload"]["params"]["inner"] == 0.4 and doc.revision == revision + 1

        page.locator("#shapeChange").click()
        page.locator('[data-shape="hexagon"]').click()
        settle(page)
        assert shapes_on(doc)[-1]["payload"]["shape"] == "hexagon"


def test_convert_to_outline_and_save_my_shape_then_insert_it_again(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Mine")
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        page.locator("#insertShape").click()
        page.locator('[data-shape="cloud"]').click()
        settle(page)
        page.locator("#shapeKeep").click()
        dialog = page.locator("dialog[open] input")
        dialog.fill("My cloud")
        page.locator("dialog[open] .btn.primary").click()
        settle(page)
        page.locator("#shapeOutline").click()
        settle(page)
        owned = shapes_on(doc)[-1]["payload"]
        assert owned["shape"] == "custom" and "params" not in owned
        expect(page.locator("[data-shape-handle]")).to_have_count(0)
        page.locator("#insertShape").click()
        page.locator('[data-mine]').first.click()
        settle(page)
        again = shapes_on(doc)[-1]
        assert again["name"] == "My cloud" and again["payload"]["geometry"] == owned["geometry"]

"""The Smart tools in the real editor: suggest, preview, apply, undo, and shared data feeding a chart."""

import sys
from pathlib import Path

import pytest

from src.utils.spt import SPTDocument

sys.path.insert(0, str(Path(__file__).parent))
from test_spt_studio import browser, local_app, open_editor  # noqa: E402,F401

BOX = {"width": 320, "height": 90}


def test_animation_suggestion_is_previewed_applied_and_undone(browser):  # noqa: F811
    from playwright.sync_api import expect

    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    for n, text in enumerate(("Measure", "Decide", "Build")):
        doc.add_text(slide, text, {"x": 120, "y": 110 + 130 * n, **BOX})
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        page.get_by_role("tab", name="Assistant").click()
        page.locator("#smartAnimation").click()
        dialog = page.locator("dialog[open]")
        choices = dialog.locator(".smart-changes input[type=checkbox]")
        expect(choices).to_have_count(2)
        choices.nth(0).check()
        choices.nth(1).check()
        expect(choices.nth(0)).not_to_be_checked()                      # the two are alternatives
        dialog.get_by_role("button", name="Preview").click()
        expect(dialog.locator(".smart-slide")).to_have_count(2)         # now and after
        assert not doc.slide_details(slide)["timeline"]["tracks"]
        dialog.get_by_role("button", name="Apply").click()
        expect(page.locator("dialog[open]")).to_have_count(0)
        tracks = doc.slide_details(slide)["timeline"]["tracks"]
        assert [t["trigger"] for t in sorted(tracks, key=lambda t: t["order"])] == ["on-click", "with-previous", "with-previous"]
        page.locator("#undo").click()
        page.wait_for_timeout(700)
        assert not doc.slide_details(slide)["timeline"]["tracks"]
        assert not errors, errors


def test_apply_without_a_preview_shows_the_preview_first(browser):  # noqa: F811
    from playwright.sync_api import expect

    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    doc.add_text(slide, "One", {"x": 120, "y": 120, **BOX})
    doc.add_text(slide, "Two", {"x": 126, "y": 380, **BOX})
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        open_editor(page, url)
        revision = doc.revision
        page.get_by_role("tab", name="Assistant").click()
        page.locator("#smartLayout").click()
        dialog = page.locator("dialog[open]")
        dialog.locator(".smart-changes input[type=checkbox]").first.check()
        dialog.get_by_role("button", name="Apply").click()
        expect(dialog.locator(".smart-slide")).to_have_count(2)
        assert doc.revision == revision
        dialog.get_by_role("button", name="Apply").click()
        expect(page.locator("dialog[open]")).to_have_count(0)
        assert doc.revision == revision + 1


def test_shared_data_is_created_linked_and_refreshes_a_chart(browser):  # noqa: F811
    from playwright.sync_api import expect

    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    chart = doc.add_chart(slide, [{"name": "Old", "values": [1]}], {"x": 120, "y": 120, "width": 520, "height": 320},
                          categories=["x"], alt_text="Revenue by region")

    def payload():
        return next(e for e in doc.slide_details(slide)["elements"] if e["id"] == chart)["payload"]

    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        open_editor(page, url)
        page.locator("#canvas").press("Control+a")
        page.get_by_role("tab", name="Assistant").click()
        page.locator("#smartDatasets").click()
        dialog = page.locator("dialog[open]")
        dialog.get_by_role("button", name="New dataset").click()
        dialog.locator("#datasetName").fill("Sales")
        dialog.locator("#datasetRows").fill("Region,Revenue\nNorth,12\nSouth,30.5")
        dialog.get_by_role("button", name="Add dataset").click()
        expect(dialog.get_by_text("Not shown anywhere yet.")).to_be_visible()
        dialog.get_by_role("button", name="Link selected object").click()
        dialog.get_by_role("button", name="Link", exact=True).click()
        expect(dialog.get_by_text("Shown by:", exact=False)).to_be_visible()
        assert payload()["categories"] == ["North", "South"] and payload()["series"][0]["values"] == [12, 30.5]
        dialog.get_by_role("button", name="Edit data").click()
        dialog.locator("#datasetRows").fill("Region,Revenue\nNorth,12\nSouth,44")
        dialog.get_by_role("button", name="Save and update linked objects").click()
        expect(dialog.get_by_text("Shown by:", exact=False)).to_be_visible()
        assert payload()["series"][0]["values"] == [12, 44]


@pytest.mark.parametrize("width", [390])
def test_the_review_dialog_fits_a_narrow_window(browser, width):  # noqa: F811
    from playwright.sync_api import expect

    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    for n in range(3):
        doc.add_text(slide, f"Item {n}", {"x": 120, "y": 110 + 130 * n, **BOX})
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        open_editor(page, url)
        page.get_by_role("tab", name="Assistant").click()
        page.locator("#smartAnimation").click()
        dialog = page.locator("dialog[open]")
        dialog.locator(".smart-changes input[type=checkbox]").first.check()
        dialog.get_by_role("button", name="Preview").click()
        expect(dialog.locator(".smart-slide")).to_have_count(2)
        page.set_viewport_size({"width": width, "height": 800})
        page.wait_for_timeout(300)
        box = dialog.bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= width + 1

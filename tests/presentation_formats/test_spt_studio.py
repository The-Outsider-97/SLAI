"""HTTP and optional real-browser checks for the same entry point used by the launcher."""

import base64
import shutil
import threading
from contextlib import contextmanager

import pytest

from applications.spt import design_review
from applications.spt.server import make_server
from src.utils.spt import SPTDocument


@contextmanager
def local_app(doc):
    server = make_server(doc, token="spt-editor-test")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_http_open_replacement_stale_guard_and_failed_upload_preserve_deck():
    import requests

    doc = design_review()
    with local_app(doc) as url, requests.Session() as client:
        assert client.get(url + "/api/document").status_code == 401
        client.get(url + "/?token=spt-editor-test").raise_for_status()
        state = client.get(url + "/api/document").json()["data"]
        guard = {k: state[k] for k in ("generation", "revision")}
        assert client.post(url + "/api/new", json=guard).status_code == 401
        client.headers.update({"X-SLAI-Spt": "1"})
        assert client.post(url + "/api/open", params=guard, data=b"invalid").status_code == 400
        assert client.get(url + "/api/download", params=guard).content == doc.dumps()
        replacement = client.post(url + "/api/open", params=guard, data=doc.dumps()).json()["data"]
        assert (
            replacement["revision"] == guard["revision"]
            and replacement["generation"] != guard["generation"]
        )
        assert client.post(url + "/api/edit", json={**guard, "action": "undo"}).status_code == 409


@pytest.fixture
def browser():
    pw = pytest.importorskip("playwright.sync_api")
    executable = shutil.which("chromium") or shutil.which("google-chrome")
    with pw.sync_playwright() as driver:
        if not executable:
            from pathlib import Path

            if not Path(driver.chromium.executable_path).is_file():
                pytest.skip(
                    "Install a Playwright Chromium browser to run the visual integration tests"
                )
        instance = driver.chromium.launch(
            executable_path=executable, headless=True, args=["--no-sandbox"]
        )
        yield instance
        instance.close()


def test_browser_author_arrange_image_undo_download_and_reopen(browser, tmp_path):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 1360, "height": 920}, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url + "/?token=spt-editor-test")
        expect(page.locator("#status")).to_have_text("Ready")
        page.locator("#insertText").click()
        page.locator("#objectText").fill("Courtyard access")
        page.get_by_role("button", name="Apply object").click()
        expect(page.locator("#canvas .slide-text")).to_have_text("Courtyard access")
        page.locator("#insertShape").click()
        page.locator("#shape").select_option("ellipse")
        page.locator("#x").fill("350")
        page.get_by_role("button", name="Apply object").click()
        expect(page.locator("#canvas ellipse")).to_have_count(1)
        ellipse = page.locator("#canvas ellipse").bounding_box()
        cx, cy = ellipse["x"] + ellipse["width"] / 2, ellipse["y"] + ellipse["height"] / 2
        page.mouse.move(cx, cy)
        page.mouse.down()
        page.mouse.move(cx + 73, cy + 18, steps=6)
        page.mouse.up()
        expect(page.locator("#x")).not_to_have_value("350")
        before = float(page.locator("#x").input_value())
        assert before % 8 == 0
        page.locator("#canvas").press("ArrowRight")
        expect(page.locator("#x")).to_have_value(str(int(before + 1)))
        page.locator("#undo").click()
        expect(page.locator("#x")).to_have_value(str(int(before)))
        ids = page.locator("#objects option").evaluate_all("(opts) => opts.map(o => o.value)")
        page.locator("#objects").select_option(ids)
        expect(page.locator("#count")).to_have_text("2 selected")
        page.locator("#arrangement summary").click()
        page.locator("#axis").select_option("y")
        page.locator("#arrange").click()
        page.locator("#insertImage").click()
        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jVmQAAAAASUVORK5CYII="
        )
        page.locator("#imageFile").set_input_files(
            {"name": "pixel.png", "mimeType": "image/png", "buffer": png}
        )
        page.locator("#imageDescription").fill("Sample material")
        page.locator("#imageForm button.primary").click()
        expect(page.locator("#canvas image")).to_have_count(1)
        page.locator("#addSlide").click()
        expect(page.locator("#position")).to_have_text("Slide 2 of 2")
        page.locator("#slideTitle").fill("Decision")
        with page.expect_download() as downloaded:
            page.locator("#saveDeck").click()
        output = tmp_path / "saved.spt"
        downloaded.value.save_as(output)
        doc = SPTDocument.open(output)
        slides = doc.query_slides()
        assert [s["title"] for s in slides] == ["Title slide", "Decision"]
        items = doc.slide_details(slides[0]["id"])["elements"]
        assert items[0]["bounds"]["y"] == items[1]["bounds"]["y"]
        assert items[2]["accessibility"]["alt_text"] == "Sample material"
        page.locator("#newDeck").click()
        expect(page.locator("#position")).to_have_text("Slide 1 of 1")
        page.locator("#fileOpen").set_input_files(output)
        expect(page.locator("#position")).to_have_text("Slide 1 of 2")
        expect(page.locator("#canvas .slide-text")).to_have_text("Courtyard access")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert errors == []
        page.close()


def test_browser_keyboard_branch_notes_and_synchronized_audience(browser):
    from playwright.sync_api import expect

    with local_app(design_review()) as url:
        context = browser.new_context(reduced_motion="reduce")
        page = context.new_page()
        page.goto(url + "/?token=spt-editor-test")
        expect(page.locator("#status")).to_have_text("Ready")
        page.locator("#present").click()
        expect(page.locator("#showTitle")).to_have_text("Courtyard options")
        assert "Advance once" in page.locator("#showNotes").inner_text()
        with context.expect_page() as opened:
            page.get_by_text("Open audience window").click()
        audience = opened.value
        expect(audience.locator("#screen .slide-text").first).to_have_text("Courtyard options")
        assert "Advance once" not in audience.locator("body").text_content()
        expect(audience.locator("#screen [role=link]")).to_have_count(0)
        page.keyboard.press("ArrowRight")
        expect(audience.locator("#screen [role=link]")).to_have_count(1)
        audience.locator("#screen").focus()
        audience.keyboard.press("Tab")
        expect(audience.get_by_role("link", name="Explore the entrance →")).to_be_focused()
        audience.keyboard.press("Enter")
        expect(page.locator("#showTitle")).to_have_text("Courtyard entrance")
        page.keyboard.press("ArrowLeft")
        expect(page.locator("#progress")).to_contain_text("Cue 1 of 1")
        page.keyboard.press("ArrowRight")
        expect(page.locator("#showTitle")).to_have_text("Review decision")
        page.keyboard.press("b")
        expect(audience.locator("#screen > *")).to_have_count(0)
        page.keyboard.press("b")
        expect(audience.locator("#screen .slide-text").first).to_have_text("Review decision")
        page.keyboard.press("Escape")
        expect(page.locator("#slideList li")).to_have_count(3)
        expect(audience.locator("#endMessage")).to_have_text("Waiting for a presentation")
        context.close()


def test_browser_author_link_retime_sequence_and_present_from_current(browser):
    from playwright.sync_api import expect

    with local_app(design_review()) as url:
        page = browser.new_page(reduced_motion="reduce")
        page.goto(url + "/?token=spt-editor-test")
        expect(page.locator("#status")).to_have_text("Ready")
        expect(page.locator("#slideList .thumb .slide-text").first).to_be_attached()
        page.locator("#objects").select_option(index=3)
        expect(page.locator("#objectText")).to_have_value("Explore the entrance →")
        page.locator("#linkTarget").select_option(index=3)
        page.locator("#objectForm button").click()
        page.locator("#animations summary").click()
        page.locator("#effect").select_option("out")
        page.locator("#addEffect").click()
        expect(page.locator("#tracks li")).to_have_count(2)
        page.locator("#tracks li").last.get_by_role("button", name="Timing").click()
        page.locator("#duration").fill("0.8")
        page.locator("#addEffect").click()
        expect(page.locator("#addEffect")).to_have_text("Add effect")
        page.locator("#tracks li").last.get_by_role("button", name="Timing").click()
        expect(page.locator("#duration")).to_have_value("0.8")
        page.locator("#cancelTiming").click()
        page.keyboard.press("Shift+F5")
        expect(page.locator("#showTitle")).to_have_text("Courtyard options")
        page.keyboard.press("ArrowRight")
        expect(page.locator("#screen [role=link]")).to_have_count(1)
        page.keyboard.press("ArrowRight")
        expect(page.locator("#screen [role=link]")).to_have_count(0)
        page.keyboard.press("ArrowLeft")
        page.get_by_role("link", name="Explore the entrance →").click()
        expect(page.locator("#showTitle")).to_have_text("Review decision")
        page.locator("#showSlides").select_option(index=1)
        page.locator("#jump").click()
        expect(page.locator("#showTitle")).to_have_text("Courtyard entrance")
        page.close()

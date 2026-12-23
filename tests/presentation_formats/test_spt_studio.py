"""HTTP and optional real-browser checks for the same entry point used by the launcher."""

import base64
import shutil
import threading
from contextlib import contextmanager

import pytest

pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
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


def open_editor(page, url, home=False):
    """Open the editor. Home is the start page; tests that are about editing step past it, the Home tests pass ``home=True``."""
    from playwright.sync_api import expect

    page.goto(url + "/?token=spt-editor-test")
    expect(page.locator("#status")).to_have_text("Ready")
    if home:
        expect(page.locator("#home")).to_be_visible()
        return
    if page.locator("#home").is_visible():
        page.locator("#homeBtn").click()
    expect(page.locator("#home")).to_be_hidden()
    expect(page.locator("dialog.slai-startup")).to_have_count(0)  # the shared start-up screen


def test_browser_author_arrange_image_undo_download_and_reopen(browser, tmp_path):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 1360, "height": 920}, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        page.locator("#insertText").click()
        page.locator("#objectText").fill("Courtyard access")
        page.locator("#objectText").press("Tab")  # a change applies when the field is left
        expect(page.locator("#canvas .slide-text")).to_have_text("Courtyard access")
        page.locator("#insertShape").click()
        page.locator('[data-shape="ellipse"]').click()
        page.locator("#x").fill("350")
        with page.expect_response("**/api/docs/*/edit"):  # measure the drawing after the move, not the one it replaces
            page.locator("#x").press("Tab")
        page.wait_for_timeout(300)
        expect(page.locator("#canvas ellipse")).to_have_count(1)
        ellipse = page.locator("#canvas ellipse").bounding_box()
        cx, cy = ellipse["x"] + ellipse["width"] / 2, ellipse["y"] + ellipse["height"] / 2
        page.mouse.move(cx, cy)
        page.mouse.down()
        page.mouse.move(cx + 73, cy + 18, steps=6)
        page.mouse.up()
        expect(page.locator("#x")).not_to_have_value("350")
        page.wait_for_timeout(500)                       # the last drag step may still be landing on a slow machine
        before = float(page.locator("#x").input_value())
        # the grid is one of several snap targets now (objects, margins, guides), so the landing point is not always a multiple of 8
        page.locator("#canvas").press("ArrowRight")
        expect(page.locator("#x")).to_have_value(f"{before + 1:.3f}".rstrip("0").rstrip("."))
        page.locator("#undo").click()
        expect(page.locator("#x")).to_have_value(f"{before:.3f}".rstrip("0").rstrip("."))
        page.locator("#canvas").press("Control+a")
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
        page.locator("dialog").get_by_role("button", name="Insert image").click()
        expect(page.locator("#canvas image")).to_have_count(1)
        page.locator("#addSlide").click()
        expect(page.locator("#position")).to_have_text("Slide 2 of 2")
        page.locator("#slideTitle").fill("Decision")  # saved even though the field was never left
        with page.expect_download() as downloaded:
            page.locator("#saveDeck").click()
        output = tmp_path / "saved.spt"
        downloaded.value.save_as(output)
        doc = SPTDocument.open(output)
        slides = doc.query_slides()
        assert [s["title"] for s in slides] == ["Title slide", "Decision"]
        items = doc.slide_details(slides[0]["id"])["elements"]
        assert items[0]["bounds"]["y"] == pytest.approx(items[1]["bounds"]["y"], abs=1e-9)    # aligned to one line, within float noise
        assert items[2]["accessibility"]["alt_text"] == "Sample material"
        page.locator("#menu").click()
        page.get_by_role("menuitem", name="New").click()
        expect(page.locator("#position")).to_have_text("Slide 1 of 1")
        page.locator("#fileOpen").set_input_files(output)
        expect(page.locator("#position")).to_have_text("Slide 1 of 2")
        expect(page.locator("#canvas .slide-text")).to_have_text("Courtyard access")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        expect(page.locator("#slideList")).to_be_hidden()  # panels fold to icon rails on a phone
        page.get_by_role("button", name="Show slides").click()
        expect(page.locator("#slideList li")).to_have_count(2)
        page.get_by_role("button", name="Hide slides").click()
        expect(page.locator("#slideList")).to_be_hidden()
        assert errors == []
        page.close()


def test_typing_in_the_text_field_is_not_taken_over_by_the_editor_that_opens_for_a_new_text_box(browser, tmp_path):
    """Regression for the intermittent blank text after save and reopen.

    A new text box is inserted and sized, and only then does its on-slide editor open and take the keyboard. Words typed into
    the Text field in the meantime used to be followed by a Tab that landed in that editor, which stored a tab character
    over them (about one run in twenty, by timing alone). The two requests that make the window are held in the page, so the
    order is certain and the test does not depend on timing."""
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 1360, "height": 920}, accept_downloads=True)
        page.add_init_script("""
            window.__sizing = true; window.__typed = true; window.__held = 0;
            const real = window.fetch;
            window.fetch = async (input, init) => {
                const body = typeof init?.body === "string" ? init.body.replace(/[ \\n]/g, "") : "";
                if (body.includes('"amend":true')) { window.__held++; while (window.__sizing) await new Promise(r => setTimeout(r, 20)); }
                else if (body.includes('"set_text"')) { while (window.__typed) await new Promise(r => setTimeout(r, 20)); }
                return real(input, init);
            };""")
        open_editor(page, url)
        page.locator("#insertText").click()
        page.wait_for_function("window.__held > 0")                    # the box exists; its sizing is waiting
        expect(page.locator("#objectText")).to_be_enabled()
        page.locator("#objectText").fill("Courtyard access")
        page.evaluate("window.__sizing = false")                       # the box is sized, which is when its editor used to open
        page.wait_for_timeout(400)
        page.keyboard.press("Tab")                                     # moves on from whichever field has the keyboard
        page.wait_for_timeout(200)
        page.evaluate("window.__typed = false")
        page.wait_for_timeout(600)
        with page.expect_download() as downloaded:
            page.locator("#saveDeck").click()
        output = tmp_path / "saved.spt"
        downloaded.value.save_as(output)
        doc = SPTDocument.open(output)
        text = doc.slide_details(doc.query_slides()[0]["id"])["elements"][0]["payload"]["paragraphs"]
        assert [r["text"] for p in text for r in p["runs"]] == ["Courtyard access"]
        page.close()


def test_browser_keyboard_branch_notes_and_synchronized_audience(browser):
    from playwright.sync_api import expect

    with local_app(design_review()) as url:
        context = browser.new_context(reduced_motion="reduce")
        page = context.new_page()
        open_editor(page, url)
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
        open_editor(page, url)
        expect(page.locator("#slideList .thumb .slide-text").first).to_be_attached()
        page.locator("#layers [data-row]", has_text="Explore the entrance").first.locator(".layer-name").click()
        expect(page.locator("#objectText")).to_have_value("Explore the entrance →")
        page.locator("#linkTarget").select_option(label="3 · Review decision")  # by name: the list also holds non-slide actions
        page.locator("#animations summary").click()
        page.locator("#effect").select_option("fade-out")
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


def test_http_serves_the_client_and_remembers_appearance(tmp_path):
    import requests

    def serve_once():
        server = make_server(SPTDocument.new(), token="spt-editor-test", data_dir=tmp_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread

    def stop(server, thread):
        server.shutdown()
        server.server_close()
        thread.join()

    server, thread = serve_once()
    try:
        with requests.Session() as client:
            url = server.base_url
            client.get(url + "/?token=spt-editor-test").raise_for_status()
            for path in (
                "/",
                "/present.html",
                "/styles.css",
                "/js/spt/src/client/main.js",
                "/js/tools/web/shell/shell.js",
                "/tools/slai-ui.css",
                "/tools/shell.css",
                "/startup/loader.js",
                "/assets/logo.png",
            ):
                assert client.get(url + path).status_code == 200, path
            assert client.get(url + "/api/config").json()["data"]["appearance"] == {}
            headers = {"X-SLAI-Spt": "1"}
            bad = client.post(url + "/api/appearance", json={"theme": "neon"}, headers=headers)
            assert bad.status_code == 400
            client.post(url + "/api/appearance", json={"theme": "dark"}, headers=headers)
    finally:
        stop(server, thread)
    server, thread = serve_once()
    try:
        with requests.Session() as client:
            client.get(server.base_url + "/?token=spt-editor-test").raise_for_status()
            config = client.get(server.base_url + "/api/config").json()["data"]
            assert config["appearance"] == {"theme": "dark"}
    finally:
        stop(server, thread)


def test_browser_typed_changes_stay_with_their_object_and_ribbon_settings(browser):
    from playwright.sync_api import expect

    doc = design_review()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1360, "height": 920})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        page.locator("#layers [data-row]", has_text="Courtyard options").first.locator(".layer-name").click()
        page.locator("#objectText").fill("Typed then clicked away")
        # Click another object on the slide without leaving the field first.
        page.locator("#canvas .slide-text").nth(1).click()
        expect(page.locator("#canvas .slide-text").first).to_have_text("Typed then clicked away")
        expect(page.locator("#objectText")).to_have_value(
            "Review the entrance before choosing a route."
        )
        page.get_by_role("tab", name="Design").click()
        page.locator("#deckTitle").fill("Renamed review")
        page.locator("#deckTitle").press("Tab")  # a change applies when the field is left
        page.get_by_role("tab", name="Transition").click()
        page.locator("#transition").select_option("fade")
        expect(page.locator("#transitionTime")).to_have_value("0.4")
        page.get_by_role("tab", name="Design").click()
        expect(page.locator("#deckTitle")).to_have_value("Renamed review")
        page.locator(".theme-toggle").click()
        expect(page.locator("html")).to_have_attribute("data-theme", "dark")
        assert errors == []
        page.close()

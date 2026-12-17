"""Home and the draft journal in the real editor: start page, unfinished typing that survives a stop, favourites, a launch with a file."""
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_spt_studio import browser, open_editor  # noqa: F401,E402

from applications.spt.server import make_server  # noqa: E402
from src.utils.spt import SPTDocument  # noqa: E402


@contextmanager
def app(doc, data):
    """An editor with its own workspace folder, so a second one started on the same folder is a restart."""
    server = make_server(doc, token="spt-editor-test", data_dir=Path(data))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def deck_with_text(title="Draft deck"):
    doc = SPTDocument.new(title)
    slide = doc.query_slides()[0]["id"]
    doc.add_text(slide, "Original words", {"x": 120, "y": 120, "width": 600, "height": 90})
    return doc


def test_home_is_the_start_page_and_leaves_the_decks_alone(browser):
    from playwright.sync_api import expect

    with tempfile.TemporaryDirectory() as data, app(SPTDocument.new(), data) as server:
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        open_editor(page, server.base_url, home=True)
        expect(page.locator("#home")).to_be_visible()
        expect(page.locator("#homeBody")).to_contain_text("Latest")
        expect(page.locator("#homeBody")).to_contain_text("Favorites")
        expect(page.locator(".deck-item")).to_have_count(1)
        page.locator("#homeNew").click()                         # a new blank presentation, and Home steps aside
        expect(page.locator("#home")).to_be_hidden()
        expect(page.locator(".deck-item")).to_have_count(2)
        page.locator("#homeBtn").click()
        expect(page.locator("#home")).to_be_visible()
        expect(page.locator(".deck-item")).to_have_count(2)      # showing Home closed nothing
        page.keyboard.press("Escape")
        expect(page.locator("#home")).to_be_hidden()
        page.close()


def test_a_file_named_at_launch_opens_at_once_and_a_setting_turns_home_off(browser):
    from playwright.sync_api import expect

    with tempfile.TemporaryDirectory() as data, app(deck_with_text(), data) as server:
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        open_editor(page, server.base_url)                       # open_editor fails if Home is in the way after one click
        page.goto(server.base_url + "/")
        expect(page.locator("#status")).to_have_text("Ready")
        expect(page.locator("#home")).to_be_hidden()             # launched with a file: no Home
        page.close()
    with tempfile.TemporaryDirectory() as data, app(SPTDocument.new(), data) as server:
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        open_editor(page, server.base_url, home=True)
        page.locator("#homeStartup").uncheck()
        page.wait_for_timeout(300)
        page.reload()
        expect(page.locator("#status")).to_have_text("Ready")
        expect(page.locator("#home")).to_be_hidden()
        page.locator("#homeBtn").click()
        expect(page.locator("#homeStartup")).not_to_be_checked()
        page.close()


def test_favorites_and_latest_with_status(browser):
    from playwright.sync_api import expect

    with tempfile.TemporaryDirectory() as data, app(deck_with_text("Pinned deck"), data) as server:
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        open_editor(page, server.base_url)
        page.locator("#homeBtn").click()
        latest = page.locator("section[aria-labelledby=homeLatest] .home-item")
        expect(latest).to_have_count(1)
        expect(latest).to_contain_text("Pinned deck")
        expect(latest).to_contain_text("Open in a tab")
        latest.locator("button[aria-pressed]").click()
        favourite = page.locator("section[aria-labelledby=homeFavorites] .home-item")
        expect(favourite).to_have_count(1)
        page.locator("#homeSearch").fill("nothing like it")
        expect(page.locator("section[aria-labelledby=homeLatest] .home-item")).to_have_count(0)
        page.locator("#homeSearch").fill("pinned")
        expect(page.locator("section[aria-labelledby=homeLatest] .home-item")).to_have_count(1)
        page.locator("#homeSearch").fill("")
        page.once("dialog", lambda d: d.accept())
        page.locator("section[aria-labelledby=homeLatest] button", has_text="Clear history").click()
        page.locator("dialog button", has_text="Clear history").click()
        expect(page.locator("section[aria-labelledby=homeLatest] .home-item")).to_have_count(0)
        expect(favourite).to_have_count(1)                       # clearing the history keeps the pins
        page.close()


def type_unfinished(page):
    """Select the text, start typing into it on the slide, and leave without leaving the box."""
    from playwright.sync_api import expect

    page.locator("#canvas [data-object]").first.click()
    page.keyboard.press("F2")
    area = page.locator("#inlineText")
    expect(area).to_be_visible()
    area.fill("")
    page.keyboard.type("Words typed just before it stopped")
    return area


def test_unfinished_typing_survives_a_stop_and_comes_back_as_one_undoable_edit(browser):
    from playwright.sync_api import expect

    with tempfile.TemporaryDirectory() as data:
        with app(deck_with_text(), data) as server:
            page = browser.new_page(viewport={"width": 1280, "height": 860})
            open_editor(page, server.base_url)
            page.locator("#addSlide").click()                    # an edit, so there is a recovery copy to come back to
            expect(page.locator("#saveState")).to_contain_text("Recovery copy saved", timeout=15000)
            page.locator("#slidePick").select_option(index=0)      # back to the slide with the text
            type_unfinished(page)
            expect(page.locator("#saveState")).to_contain_text("Pending edits")
            page.wait_for_function(
                "fetch('/api/drafts').then(r => r.json()).then(j => (j.data || j).length > 0)", timeout=8000)
            # The process stops here: nothing was committed, nothing is flushed.
        page.close()
        with app(SPTDocument.new(), data) as server:
            page = browser.new_page(viewport={"width": 1280, "height": 860})
            open_editor(page, server.base_url, home=True)
            recovered = page.locator("section[aria-labelledby=homeRecovered] .home-item")
            expect(recovered).to_have_count(2)                   # the unsaved presentation and its unfinished edit
            draft = recovered.filter(has_text="Words typed just before it stopped")
            expect(draft).to_have_count(1)
            draft.locator("button", has_text="Restore edit").click()
            expect(page.locator("#home")).to_be_hidden()
            expect(page.locator("#canvas")).to_contain_text("Words typed just before it stopped")
            page.locator("#undo").click()
            expect(page.locator("#canvas")).to_contain_text("Original words")   # one undo takes the whole draft back
            page.close()


def test_a_draft_is_not_offered_twice_and_ime_text_waits_for_the_word(browser):
    from playwright.sync_api import expect

    with tempfile.TemporaryDirectory() as data, app(deck_with_text(), data) as server:
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        open_editor(page, server.base_url)
        page.locator("#canvas [data-object]").first.click()
        page.keyboard.press("F2")
        area = page.locator("#inlineText")
        area.fill("")
        area.dispatch_event("compositionstart")
        area.fill("にほ")                                          # a word still being composed
        page.wait_for_timeout(900)
        drafts = page.evaluate("fetch('/api/drafts').then(r => r.json()).then(j => j.data || j)")
        assert not drafts                                        # nothing is kept for half a word
        area.dispatch_event("compositionend")
        page.wait_for_function("fetch('/api/drafts').then(r => r.json()).then(j => (j.data || j).length > 0)", timeout=5000)
        page.locator("#canvas").click(position={"x": 5, "y": 5})  # leave the box: committed, the draft closes
        expect(page.locator("#canvas")).to_contain_text("にほ")
        page.wait_for_function("fetch('/api/drafts').then(r => r.json()).then(j => (j.data || j).length === 0)", timeout=5000)
        page.close()


def test_a_reload_with_unfinished_typing_offers_it_and_a_changed_deck_asks_first(browser):
    from playwright.sync_api import expect

    with tempfile.TemporaryDirectory() as data, app(deck_with_text(), data) as server:
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        open_editor(page, server.base_url)
        type_unfinished(page)
        page.wait_for_function("fetch('/api/drafts').then(r => r.json()).then(j => (j.data || j).length > 0)", timeout=8000)
        page.reload()
        expect(page.locator("#status")).to_have_text("Ready")
        offer = page.locator("dialog", has_text="Unfinished edits found")
        expect(offer).to_be_visible()
        expect(offer).to_contain_text("Words typed just before it stopped")
        offer.locator("button", has_text="Decide later").click()
        expect(page.locator("#canvas")).to_contain_text("Original words")        # nothing was applied behind the person's back
        page.locator("#addSlide").click()                        # the deck moves on: the draft now began on an older revision
        page.reload()
        offer = page.locator("dialog", has_text="Unfinished edits found")
        expect(offer).to_contain_text("changed after this edit began")
        offer.locator("button", has_text="Review and restore").click()
        page.locator("dialog button", has_text="Restore anyway").click()
        expect(offer).to_be_hidden()
        page.locator("#slidePick").select_option(index=0)
        expect(page.locator("#canvas")).to_contain_text("Words typed just before it stopped")
        page.close()


def test_ending_a_show_returns_to_the_project_not_to_home(browser):
    from playwright.sync_api import expect

    with tempfile.TemporaryDirectory() as data, app(SPTDocument.new(), data) as server:
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        open_editor(page, server.base_url, home=True)             # Home is the start page, and "Show on start" stays on
        page.locator("#homeBtn").click()
        expect(page.locator("#home")).to_be_hidden()
        page.locator("#present").click()
        expect(page.locator("#showTitle")).to_be_visible()
        page.locator("#exit").click()                              # End show
        expect(page.locator("#status")).to_have_text("Ready")
        expect(page.locator("#home")).to_be_hidden()               # the editor, with the deck that was open
        expect(page.locator(".deck-item.active")).to_have_count(1)
        assert "resume" not in page.url
        expect(page.locator("dialog[open]")).to_have_count(0)       # no recovery offer for work that was never lost (the start-up screen may still be fading out, so this waits; a recovery offer would stay and fail)
        page.reload()                                              # a later start is a start: Home again
        expect(page.locator("#home")).to_be_visible()


def test_dark_appearance_darkens_the_bars_the_home_page_and_keeps_the_tab_yellow(browser):
    from playwright.sync_api import expect

    def rgb(page, selector, prop="backgroundColor"):
        text = page.evaluate("([s, p]) => getComputedStyle(document.querySelector(s))[p]", [selector, prop])
        return [int(float(v)) for v in text[text.index("(") + 1 : text.index(")")].replace("/", ",").split(",")[:3]]

    def luminance(c):
        return sum(c) / 3

    with tempfile.TemporaryDirectory() as data, app(SPTDocument.new(), data) as server:
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        open_editor(page, server.base_url, home=True)
        for theme in ("light", "dark"):
            page.evaluate("t => { document.documentElement.dataset.theme = t; }", theme)
            page.wait_for_timeout(700)                            # the shared theme fade
            top, status, home = (luminance(rgb(page, s)) for s in (".app-top", ".app-status", "#home"))
            ink = luminance(rgb(page, "#home", "color"))
            ribbon_text = luminance(rgb(page, ".ribbon-tab", "color"))
            tab, accent = rgb(page, ".deck-item.active"), rgb(page, "#present")
            assert tab == accent                                   # the open tab is the buttons' yellow in both appearances
            assert tab[0] > 150 and tab[2] < 80
            if theme == "dark":
                assert max(top, status, home) < 70                 # no white bars or page left
                assert ink > 200 and ribbon_text > 150             # and the words on them stay readable
            else:
                assert min(top, status, home) > 240 and ink < 80

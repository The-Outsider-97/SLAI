"""Real-browser checks of the Templates tab, placeholders and the one-row ribbon. Skipped where no Chromium is installed."""

import base64

import pytest

import threading
from contextlib import contextmanager

from test_spt_studio import browser, open_editor  # noqa: F401  (shared fixtures)
pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt.server import make_server
from src.utils.spt import SPTDocument

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jVmQAAAAASUVORK5CYII=")
TABS = ["Home", "Design", "Transition", "Sound", "Slide show", "View", "Assistant"]


@contextmanager
def local_app(doc, tmp_path_factory=None):
    """Like the studio tests' helper, but with its own data folder so saved templates never reach the real one."""
    import tempfile

    with tempfile.TemporaryDirectory() as data:
        server = make_server(doc, token="spt-editor-test", data_dir=__import__("pathlib").Path(data))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.base_url
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


def settle(page):
    """Let the scroll a click caused be reported: a menu opened in the same frame would be closed by that late scroll event."""
    page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    page.wait_for_timeout(400)


def templates_tab(page):
    from playwright.sync_api import expect

    page.locator("#paneTemplates").click()
    expect(page.locator(".tpl-card")).to_have_count(6)


def test_templates_tab_lists_cards_and_keeps_slide_state_between_tabs(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Many")
    for title in ("Two", "Three"):
        doc.add_slide(title)
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        page.locator('#slidesPane li[data-slide] button').nth(1).click()
        expect(page.locator("#position")).to_have_text("Slide 2 of 3")
        templates_tab(page)
        names = page.locator(".tpl-card .tpl-name").all_inner_texts()
        assert names == ["Blank", "Corporate Azure", "Creative Studio", "Executive Red", "Organic Earth", "Architectural Minimal"]
        expect(page.locator("#tplList")).to_contain_text("My templates")
        page.locator("#tplSearch").fill("earth")
        expect(page.locator(".tpl-card")).to_have_count(1)
        page.locator("#tplSearch").fill("")
        page.locator('.tpl-card[data-template="organic-earth"]').click()
        expect(page.locator("#tplDetail")).to_contain_text("10 layouts")
        expect(page.locator("#tplDetail .tpl-layout")).to_have_count(10)
        page.locator("#paneSlides").click()
        expect(page.locator("#position")).to_have_text("Slide 2 of 3")          # selection, scroll and editing state survive
        assert page.locator("#paneSlides").get_attribute("aria-selected") == "true"
        assert errors == []


def test_new_deck_from_template_opens_in_its_own_tab_on_the_title_layout(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        templates_tab(page)
        page.locator('.tpl-card[data-template="executive-red"]').click()
        page.locator("#tplDetail").get_by_role("button", name="New presentation").click()
        expect(page.locator(".deck-tab")).to_have_count(2)
        expect(page.locator("#slidesPane .role-tag")).to_have_text("Title slide")
        expect(page.locator("#canvas [data-master]").first).to_be_attached()
        # empty placeholders show a prompt on the editing surface only
        expect(page.locator("#canvas .placeholder-prompt").first).to_be_attached()
        assert page.locator("#canvas [data-master]").count() >= 3


def test_typing_into_a_placeholder_replaces_its_prompt_and_layout_menu_keeps_the_words(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.from_template(__import__("src.utils.presentation_formats.spt_template_library", fromlist=["builtin"]).builtin("corporate-azure"), "Talk")
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        title = page.locator('#canvas [data-object]').first
        prompts_before = page.locator("#canvas .placeholder-prompt").count()
        assert prompts_before >= 2
        box = page.locator('#canvas .placeholder-prompt').first.bounding_box()
        page.mouse.click(box["x"] + 6, box["y"] + 6)
        page.keyboard.press("Enter")
        area = page.locator("#inlineText")
        expect(area).to_be_visible()
        area.fill("Annual plan")
        page.locator("#canvas").click(position={"x": 5, "y": 5})
        expect(page.locator("#canvas")).to_contain_text("Annual plan")
        assert page.locator("#canvas .placeholder-prompt").count() == prompts_before - 1
        page.locator(".ribbon-tab", has_text="Design").click()
        page.locator("#layoutMenu").click()
        page.get_by_role("menuitem", name="Two columns").click()
        expect(page.locator("#slidesPane .role-tag")).to_have_text("Two columns")
        expect(page.locator("#canvas")).to_contain_text("Annual plan")
        page.locator("#undo").click()
        expect(page.locator("#slidesPane .role-tag")).to_have_text("Title slide")
        assert title is not None


def test_apply_dialog_previews_then_applies_without_losing_text_and_undo_restores(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Plain")
    slide = doc.query_slides()[0]["id"]
    doc.add_text(slide, "Quarterly review", {"x": 60, "y": 60, "width": 600, "height": 70}, style={"font_size": 40})
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        templates_tab(page)
        page.locator('.tpl-card[data-template="creative-studio"]').click()
        page.get_by_role("button", name="Apply to deck…").click()
        dialog = page.locator("dialog")
        expect(dialog).to_contain_text("will change layout")
        assert dialog.locator(".tpl-preview svg").count() == 1
        page.locator("dialog input[value=theme]").check()
        expect(dialog).to_contain_text("Only the colours and fonts change")
        page.locator("dialog input[value=all]").check()
        dialog.get_by_role("button", name="Apply").click()
        expect(page.locator("#canvas")).to_contain_text("Quarterly review")
        expect(page.locator("#slidesPane .role-tag")).to_have_text("Title slide")
        expect(page.locator(".tpl-used")).to_have_text("In this deck")
        page.locator("#undo").click()
        expect(page.locator("#slidesPane .role-tag")).to_have_count(0)
        expect(page.locator("#canvas")).to_contain_text("Quarterly review")


def test_save_as_template_shows_it_under_my_templates_and_it_makes_new_decks(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        templates_tab(page)
        page.locator('.tpl-card[data-template="organic-earth"]').click()
        page.get_by_role("button", name="Apply to deck…").click()
        page.locator("dialog").get_by_role("button", name="Apply").click()
        page.locator("#tplSave").click()
        page.get_by_label("Template name").fill("Garden club")
        page.locator("dialog").get_by_role("button", name="Save").click()
        expect(page.locator('#tplList :text("Garden club")')).to_be_visible()
        text = page.locator("#tplList").inner_text().lower()
        assert text.index("garden club") > text.index("my templates")
        card = page.locator(".tpl-card", has_text="Garden club")
        if card.get_attribute("aria-pressed") != "true":          # a template that was just saved is already the chosen one
            card.click()
        page.locator("#tplDetail").get_by_role("button", name="New presentation").click()
        expect(page.locator(".deck-tab")).to_have_count(2)
        expect(page.locator("#canvas [data-master]").first).to_be_attached()


def test_picture_inserted_with_an_empty_picture_frame_selected_fills_the_frame(browser):
    from playwright.sync_api import expect

    from src.utils.presentation_formats.spt_template_library import builtin

    doc = SPTDocument.from_template(builtin("corporate-azure"), "Talk", role="text-image")
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        before = page.locator("#canvas [data-object]").count()
        page.locator("#insertImage").click()
        page.locator("#imageFile").set_input_files({"name": "dot.png", "mimeType": "image/png", "buffer": PNG})
        page.locator("#imageDescription").fill("A dot")
        page.locator("dialog").get_by_role("button", name="Insert image").click()
        expect(page.locator("#canvas image")).to_have_count(1)
        assert page.locator("#canvas [data-object]").count() == before          # it took the frame's place; nothing was added


@pytest.mark.parametrize("width", [1440, 1100, 820, 560])
def test_ribbon_is_one_row_per_group_at_every_width_and_every_command_stays_reachable(browser, width):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": width, "height": 700})
        open_editor(page, url)
        heights = set()
        for tab in TABS:
            page.locator(".ribbon-tab", has_text=tab).click()
            info = page.evaluate("""() => {
                const panel = [...document.querySelectorAll('.ribbon-panel')].find(p => !p.hidden && !p.classList.contains('ribbon-more'));
                const rows = [...panel.querySelectorAll('.ribbon-group')].map(g => g.querySelectorAll(':scope > .ribbon-controls').length);
                const clipped = [...panel.querySelectorAll('button, select, input')].filter(el => {
                    const r = el.getBoundingClientRect(), p = panel.getBoundingClientRect();
                    return el.offsetParent && r.width && (r.left < p.left - 1 || r.right > p.right + 1);
                }).length;
                const tops = [...panel.querySelectorAll('.ribbon-group')].map(g => Math.round(g.getBoundingClientRect().top));
                return {rows: Math.max(...rows), clipped, stacked: new Set(tops).size, height: Math.round(panel.getBoundingClientRect().height)};
            }""")
            assert info["rows"] == 1 and info["clipped"] == 0 and info["stacked"] == 1, (width, tab, info)
            heights.add(info["height"])
        assert len(heights) == 1                                                # a stable height on every tab
        if width <= 820:
            page.locator(".ribbon-tab", has_text="View").click()
            page.locator(".ribbon-panel:not([hidden]) .more-btn").click()
            expect(page.locator(".ribbon-more:not([hidden])")).to_be_visible()
            expect(page.locator(".ribbon-more:not([hidden]) #guidesMenu, #guidesMenu").first).to_be_attached()


def test_guides_group_is_a_single_row_with_a_menu_for_every_guide_command(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        page.locator(".ribbon-tab", has_text="View").click()
        row = page.locator("#guidesMenu").locator("xpath=ancestor::*[contains(@class,'ribbon-controls')][1]")
        labels = [t.strip() for t in row.locator("button, select, label").all_inner_texts() if t.strip()]
        assert [l.split("\n")[0] for l in labels] == ["Guides ▾", "All slides", "Show guides", "Lock guides"], labels
        page.locator("#guidesMenu").click()
        items = [t.strip() for t in page.get_by_role("menuitem").all_inner_texts()]
        for wanted in ("Add horizontal guide", "Add vertical guide", "Manage guides", "Delete selected guide", "Clear guides"):
            assert any(wanted.lower() in i.lower() for i in items), (wanted, items)
        assert page.locator("#snapGuides").count() == 1                         # Snap to Guides stays with the snapping group
        page.keyboard.press("Escape")


def test_dark_theme_keeps_the_same_ribbon_height_and_card_text_readable(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900}, color_scheme="dark")
        open_editor(page, url)
        light = browser.new_page(viewport={"width": 1440, "height": 900}, color_scheme="light")
        open_editor(light, url)
        measure = "() => Math.round([...document.querySelectorAll('.ribbon-panel')].find(p => !p.hidden && !p.classList.contains('ribbon-more')).getBoundingClientRect().height)"
        assert page.evaluate(measure) == light.evaluate(measure)
        templates_tab(page)
        colour = page.evaluate("() => { const n = document.querySelector('.tpl-name'); const s = getComputedStyle(n); return [s.color, getComputedStyle(n.closest('.tpl-card')).backgroundColor]; }")
        assert colour[0] != colour[1]


def test_enter_on_an_empty_picture_frame_asks_for_a_picture_instead_of_text(browser):
    from playwright.sync_api import expect

    from src.utils.presentation_formats.spt_template_library import builtin

    doc = SPTDocument.from_template(builtin("organic-earth"), "Talk", role="text-image")
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        frame = page.locator("#canvas [data-object]").filter(has=page.locator(".placeholder-prompt")).filter(has_text="image").first
        box = frame.bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.keyboard.press("Enter")
        expect(page.locator("#imageFile")).to_be_visible()
        assert page.locator("#inlineText").count() == 0


def test_template_editing_mode_opens_a_copy_with_a_master_and_saves_it_as_my_template(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        templates_tab(page)
        page.locator('.tpl-card[data-template="architectural-minimal"]').click()
        settle(page)
        page.locator("#tplDetail").get_by_role("button", name="More actions").click()
        page.get_by_role("menuitem", name="Edit template").click()
        expect(page.locator("#templateBar")).to_contain_text("Editing template")
        expect(page.locator("#templateBar")).to_contain_text("a copy")
        expect(page.locator("#position")).to_have_text("Slide 1 of 11")            # the Master and ten layouts
        expect(page.locator("#templateBar")).to_contain_text("Master")
        page.locator("#templateBar").get_by_role("button", name="Save template").click()
        page.get_by_label("Template name").fill("Drawing office")
        page.locator("dialog").get_by_role("button", name="Save").click()
        page.locator("#paneTemplates").click()
        expect(page.locator('.tpl-card[data-template]', has_text="Drawing office")).to_be_visible()
        # the original is untouched
        expect(page.locator('.tpl-card[data-template="architectural-minimal"]')).to_have_count(1)


@contextmanager
def shared_app(doc):
    """An editor plus a second handle on its template library (another window of the same workspace)."""
    import tempfile
    from pathlib import Path

    from applications.spt.templates import Library
    from applications.spt.workspace import Workspace

    with tempfile.TemporaryDirectory() as data:
        server = make_server(doc, token="spt-editor-test", data_dir=Path(data))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.base_url, Library(Workspace(Path(data)))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


def test_an_old_search_answer_never_replaces_a_newer_one(browser):
    from playwright.sync_api import expect

    held = []

    def hold_the_first(route):
        from urllib.parse import parse_qs, urlparse

        if parse_qs(urlparse(route.request.url).query).get("q") == ["cre"]:
            held.append((route, route.fetch()))                         # the answer to "cre" is kept back
        else:
            route.continue_()

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        templates_tab(page)
        page.route("**/templates?*", hold_the_first)
        page.locator("#tplSearch").fill("cre")
        page.wait_for_timeout(500)
        assert len(held) == 1
        page.locator("#tplSearch").fill("azure")                       # typed later, answered at once
        expect(page.locator(".tpl-card")).to_have_count(1)
        expect(page.locator(".tpl-card").first).to_have_attribute("data-template", "corporate-azure")
        route, response = held[0]
        route.fulfill(response=response)                               # the old answer arrives last
        page.wait_for_timeout(500)
        expect(page.locator(".tpl-card")).to_have_count(1)
        expect(page.locator(".tpl-card").first).to_have_attribute("data-template", "corporate-azure")
        page.locator(".ribbon-tab", has_text="Design").click()         # and after changing tab
        page.locator("#paneSlides").click()
        page.locator("#paneTemplates").click()
        expect(page.locator(".tpl-card")).to_have_count(1)


def test_apply_refuses_a_template_that_changed_after_its_preview_and_shows_the_new_one(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Plain")
    slide = doc.query_slides()[0]["id"]
    doc.add_text(slide, "Quarterly review", {"x": 60, "y": 60, "width": 600, "height": 70}, style={"font_size": 40})
    with shared_app(doc) as (url, other_window):
        mine = other_window.save(other_window.get("creative-studio"), name="Mine")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        page.locator("#paneTemplates").click()
        expect(page.locator(".tpl-card")).to_have_count(7)
        page.locator(f'.tpl-card[data-template="{mine["id"]}"]').click()
        page.get_by_role("button", name="Apply to deck…").click()
        dialog = page.locator("dialog")
        expect(dialog).to_contain_text("will change layout")
        other_window.save({**other_window.get(mine["id"]), "description": "changed in another window"})   # after the preview
        before = page.locator("#slidesPane .role-tag").count()
        dialog.get_by_role("button", name="Apply").click()
        expect(page.locator(".toast, [role=status], [role=alert]").filter(has_text="changed after the preview").first).to_be_visible()
        assert page.locator("#slidesPane .role-tag").count() == before         # nothing was applied
        expect(dialog).to_contain_text("will change layout")                   # the dialog looked again
        dialog.get_by_role("button", name="Apply").click()                     # and now applies what it showed
        expect(page.locator("#slidesPane .role-tag")).to_have_text("Title slide")


def test_saving_the_template_being_edited_after_another_window_did_keeps_mine_as_a_copy(browser):
    from playwright.sync_api import expect

    with shared_app(SPTDocument.new()) as (url, other_window):
        mine = other_window.save(other_window.get("organic-earth"), name="Garden")
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        page.locator("#paneTemplates").click()
        page.locator(f'.tpl-card[data-template="{mine["id"]}"]').click()
        settle(page)
        page.locator("#tplDetail").get_by_role("button", name="More actions").click()
        page.get_by_role("menuitem", name="Edit template").click()
        expect(page.locator("#templateBar")).to_contain_text("Editing template")
        other_window.save({**other_window.get(mine["id"]), "description": "theirs"}, expected_version=1)
        page.locator("#templateBar").get_by_role("button", name="Save template").click()
        dialog = page.locator("dialog")
        dialog.get_by_role("button", name="Save").click()
        expect(page.locator(".toast, [role=status], [role=alert]").filter(has_text="changed in another window").first).to_be_visible()
        assert other_window.get(mine["id"])["description"] == "theirs"          # theirs was not overwritten
        assert dialog.locator("input[type=checkbox]").first.is_checked()        # "save as new" is now ticked
        dialog.get_by_role("button", name="Save").click()
        expect(page.locator("dialog")).to_have_count(0)
        assert len(other_window.cards(query="garden")) == 2


def test_ribbon_tray_state_focus_and_escape_survive_resizing_and_tab_changes(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = browser.new_page(viewport={"width": 700, "height": 700})
        open_editor(page, url)
        page.locator(".ribbon-tab", has_text="View").click()
        more = page.locator(".ribbon-panel:not([hidden]) .more-btn")
        expect(more).to_have_attribute("aria-expanded", "false")
        more.click()
        expect(more).to_have_attribute("aria-expanded", "true")
        expect(page.locator(".ribbon-more:not([hidden])")).to_be_visible()
        page.evaluate("document.querySelector('.ribbon-more:not([hidden]) button, .ribbon-more:not([hidden]) select').focus()")
        page.set_viewport_size({"width": 660, "height": 700})                   # a resize while the tray is open and focused inside it
        settle(page)
        expect(page.locator(".ribbon-panel:not([hidden]) .more-btn")).to_have_attribute("aria-expanded", "true")
        inside = page.evaluate("!!document.activeElement.closest('.ribbon-more') && !document.querySelector('.ribbon-more').hidden")
        assert inside                                                           # focus was kept, in the tray that is still open
        page.set_viewport_size({"width": 1500, "height": 700})                  # room for everything: the tray goes away
        settle(page)
        assert page.evaluate("document.activeElement !== document.body")        # focus did not fall to the page
        assert page.locator(".ribbon-more:not([hidden])").count() == 0
        page.set_viewport_size({"width": 700, "height": 700})
        settle(page)
        more = page.locator(".ribbon-panel:not([hidden]) .more-btn")
        expect(more).to_have_attribute("aria-expanded", "false")                # closed means closed, however it got there
        more.focus()
        more.press("Enter")
        expect(more).to_have_attribute("aria-expanded", "true")
        more.focus()
        page.keyboard.press("Escape")                                           # Escape works from the button too
        expect(more).to_have_attribute("aria-expanded", "false")
        expect(page.locator(".ribbon-more:not([hidden])")).to_have_count(0)
        assert page.evaluate("document.activeElement.classList.contains('more-btn')")
        more.click()
        page.locator(".ribbon-tab", has_text="Home").click()                   # another tab: the open tray must not float over it
        expect(page.locator(".ribbon-more:not([hidden])")).to_have_count(0)
        page.locator(".ribbon-tab", has_text="View").click()
        expect(page.locator(".ribbon-panel:not([hidden]) .more-btn")).to_have_attribute("aria-expanded", "false")

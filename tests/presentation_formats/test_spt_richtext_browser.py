"""Real-browser checks of the on-slide rich text editor: typing, the formatting bar, lists, links, paste, Escape, undo, Find and Replace."""

import pytest

from src.utils.spt import SPTDocument
from tests.presentation_formats.test_spt_studio import browser, local_app, open_editor  # noqa: F401


def paragraphs(page):
    state = page.evaluate("fetch('/api/document').then(r => r.json())")
    return state


def new_page(browser, url):
    page = browser.new_page(viewport={"width": 1360, "height": 920})
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    open_editor(page, url)
    page.errors = errors
    return page


def stored(page):
    """The paragraphs of the first element on the slide, as the server holds them."""
    return page.evaluate(
        """async () => {
          const t = new URLSearchParams(location.search).get('token');
          const r = await fetch('/api/document', {headers: {'X-SLAI-Spt': '1'}});
          const d = (await r.json()).data;
          return d.slide.elements[0].payload.paragraphs;
        }"""
    )


def type_box(page, text):
    page.locator("#insertText").click()
    box = page.locator("#inlineText")
    box.wait_for()
    page.keyboard.press("Control+A")
    page.keyboard.type(text)
    return box


def test_format_mixed_runs_bar_state_and_one_undo(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = new_page(browser, url)
        type_box(page, "alpha beta gamma")
        page.keyboard.press("Control+Home")
        for _ in range(5):
            page.keyboard.press("Shift+ArrowRight")
        page.keyboard.press("Control+B")
        expect(page.locator('.rt-bar [title^="Bold"]')).to_have_attribute("aria-pressed", "true")
        # select everything: bold is now mixed
        page.keyboard.press("Control+A")
        expect(page.locator('.rt-bar [title^="Bold"]')).to_have_attribute("aria-pressed", "mixed")
        page.keyboard.press("Control+I")
        page.locator(".rt-bar .rt-color").first.evaluate(
            "el => { el.value = '#aa0000'; el.dispatchEvent(new Event('input', {bubbles: true})); }"
        )
        page.locator("#canvas").click(position={"x": 5, "y": 5})  # leaves the box: one edit
        expect(page.locator("#inlineText")).to_have_count(0)
        runs = stored(page)[0]["runs"]
        assert "".join(r["text"] for r in runs) == "alpha beta gamma"
        assert runs[0]["text"] == "alpha" and runs[0]["style"].get("bold") is True
        assert all(r["style"].get("italic") is True and r["style"].get("color") == "#aa0000" for r in runs)
        assert not any(r["style"].get("bold") for r in runs[1:])
        page.locator("#undo").click()
        page.wait_for_timeout(600)
        assert not any(r["style"].get("italic") or r["style"].get("bold") for r in stored(page)[0]["runs"])  # one Undo took back the whole formatting edit
        assert page.errors == []


def test_escape_cancels_and_blur_commits(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = new_page(browser, url)
        type_box(page, "kept")
        page.locator("#canvas").click(position={"x": 5, "y": 5})
        expect(page.locator("#canvas .slide-text")).to_have_text("kept")
        page.locator("#canvas .slide-text").dblclick()
        page.keyboard.press("Control+A")
        page.keyboard.type("thrown away")
        page.keyboard.press("Escape")
        expect(page.locator("#inlineText")).to_have_count(0)
        assert stored(page)[0]["runs"][0]["text"] == "kept"
        assert page.errors == []


def test_lists_enter_exit_numbering_and_indent(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = new_page(browser, url)
        type_box(page, "one")
        page.keyboard.press("Control+Shift+7")
        page.keyboard.press("End")
        page.keyboard.press("Enter")
        page.keyboard.type("two")
        page.keyboard.press("Tab")           # indent a list item
        page.keyboard.press("Enter")
        page.keyboard.press("Enter")          # Enter on an empty item leaves the list
        page.keyboard.type("plain")
        page.locator("#canvas").click(position={"x": 5, "y": 5})
        paras = stored(page)
        assert [p["runs"][0]["text"] for p in paras] == ["one", "two", "plain"]
        assert paras[0]["style"]["list"]["kind"] == "number"
        assert paras[1]["style"]["list"]["level"] == 1
        assert "list" not in (paras[2].get("style") or {})
        text = page.locator("#canvas .slide-text").inner_text()
        assert "1." in text and "plain" in text
        assert page.errors == []


def test_paste_is_sanitized_and_plain_fallback(browser):
    with local_app(SPTDocument.new()) as url:
        page = new_page(browser, url)
        type_box(page, "x")
        page.evaluate(
            """() => {
              const box = document.querySelector('#inlineText');
              const data = new DataTransfer();
              data.setData('text/html', '<p>Hi <b>bold</b><script>window.hacked=1</script> <a href="javascript:alert(1)">bad</a> <a href="https://example.org/a">good</a></p><p onclick="window.hacked=2">second</p>');
              data.setData('text/plain', 'Hi bold bad good\\nsecond');
              box.focus();
              document.execCommand('selectAll');
              box.dispatchEvent(new ClipboardEvent('paste', {clipboardData: data, bubbles: true, cancelable: true}));
            }"""
        )
        page.locator("#canvas").click(position={"x": 5, "y": 5})
        paras = stored(page)
        assert [("".join(r["text"] for r in p["runs"])) for p in paras] == ["Hi bold bad good", "second"]
        runs = paras[0]["runs"]
        assert any(r["style"].get("bold") for r in runs if r["text"] == "bold")
        assert [r["style"].get("link") for r in runs if r["text"] == "good"] == ["https://example.org/a"]
        assert not any((r["style"].get("link") or "").startswith("javascript") for r in runs)
        assert page.evaluate("window.hacked") is None
        assert page.errors == []


def test_link_dialog_validates_and_unicode_rtl_emoji(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = new_page(browser, url)
        type_box(page, "مرحبا 👩‍👩‍👧 é")
        page.keyboard.press("Control+A")
        page.keyboard.press("Control+K")
        link = page.locator(".rt-link")
        link.fill("javascript:alert(1)")
        link.press("Enter")
        assert page.locator(".rt-link").evaluate("el => el.validationMessage") != ""
        link.fill("https://example.org/")
        link.press("Enter")
        page.locator(".rt-bar [title^='Right-to-left']").click()
        page.locator("#canvas").click(position={"x": 5, "y": 5})
        paras = stored(page)
        assert "".join(r["text"] for r in paras[0]["runs"]) == "مرحبا 👩‍👩‍👧 é"
        assert paras[0]["style"]["direction"] == "rtl"
        assert all(r["style"].get("link") == "https://example.org/" for r in paras[0]["runs"])
        anchors = page.locator("#canvas .slide-text a")
        expect(anchors.first).to_have_attribute("href", "https://example.org/")
        assert page.errors == []


def test_find_replace_deck_and_single_undo(browser):
    from playwright.sync_api import expect

    with local_app(SPTDocument.new()) as url:
        page = new_page(browser, url)
        type_box(page, "Sales grew; sales fell")
        page.locator("#canvas").click(position={"x": 5, "y": 5})
        page.keyboard.press("Control+F")
        dialog = page.locator("dialog")
        dialog.get_by_label("Find", exact=True).fill("sales")
        expect(dialog.locator(".fr-item")).to_have_count(2)
        dialog.get_by_label("Replace with").fill("revenue")
        dialog.get_by_role("button", name="Replace all").click()
        page.get_by_role("button", name="Replace all").last.click()  # the confirmation
        expect(page.locator("#canvas .slide-text")).to_have_text("revenue grew; revenue fell")
        page.locator("dialog button.btn", has_text="Close").click()
        page.locator("#undo").click()
        expect(page.locator("#canvas .slide-text")).to_have_text("Sales grew; sales fell")
        assert page.errors == []

"""Hostile text in a deck must stay text in the editor and in the exported page that plays the show. Skipped where no Chromium is installed."""

from pathlib import Path

import pytest

pytest.importorskip("applications.spt.app", reason="applications/spt/app is not in this checkout")

from test_spt_studio import browser, open_editor  # noqa: F401  (shared fixtures)
from test_spt_templates_browser import local_app
pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt import share
from applications.spt.app.settings import ROOT
from src.utils.spt import SPTDocument

HOSTILE = '</script><script>window.__pwned = 1</script><img id="injected" src=x onerror="window.__pwned = 2"><svg onload="window.__pwned = 3"></svg>'


def hostile_deck():
    doc = SPTDocument.new("Hostile " + HOSTILE)
    slide = doc.query_slides()[0]["id"]
    doc.add_text(slide, HOSTILE, {"x": 40, "y": 40, "width": 600, "height": 120}, alt_text=HOSTILE)
    doc.add_shape(slide, {"x": 40, "y": 220, "width": 300, "height": 100}, text=HOSTILE)
    doc.apply([{"op": "update_slide", "slide_id": slide, "updates": {"title": HOSTILE, "notes": [HOSTILE]}}])
    return doc


def test_the_editor_shows_hostile_text_as_text(browser):
    with local_app(hostile_deck()) as url:
        page = browser.new_page(viewport={"width": 1360, "height": 920})
        dialogs = []
        page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
        open_editor(page, url)
        page.wait_for_timeout(600)
        assert page.evaluate("window.__pwned") is None
        assert page.locator("#injected").count() == 0
        assert page.locator("#canvas script, #canvas svg[onload]").count() == 0
        shown = page.evaluate("document.getElementById('canvas').textContent")       # the canvas is SVG: textContent, not innerText
        assert "<script>" in shown or "</script>" in shown, "the hostile text should be drawn as plain text"
        assert not dialogs
        page.close()


def test_the_exported_page_that_plays_the_show_shows_hostile_text_as_text(browser, tmp_path):
    doc = hostile_deck()
    raw, _, _ = share.build(doc, "web", options={}, client_dir=ROOT / "dist")
    target = tmp_path / "show.html"
    target.write_bytes(raw)
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    errors, dialogs = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
    page.goto(target.as_uri())
    page.wait_for_timeout(1000)
    assert page.evaluate("window.__pwned") is None, "script text from the deck ran"
    assert page.locator("#injected").count() == 0 and page.locator("svg[onload]").count() == 0
    assert "<script>" in page.inner_text("body") or "</script>" in page.inner_text("body"), "the hostile text should be visible as plain text"
    assert not dialogs and not errors, errors
    assert "PRIVATE" not in page.content()
    page.close()

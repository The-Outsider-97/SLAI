"""Real-browser checks of the inspector's Style section and the Objects & Layers panel. Skipped where no Chromium is installed."""

import re
import base64
from pathlib import Path

from test_spt_studio import browser, open_editor  # noqa: F401  (shared fixtures)
from test_spt_templates_browser import local_app
from src.utils.spt import SPTDocument

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jVmQAAAAASUVORK5CYII=")
BOX = lambda x: {"x": x, "y": 80, "width": 160, "height": 100}


def named(doc, slide, names):
    ids = []
    for number, name in enumerate(names):
        eid = doc.add_shape(slide, BOX(30 + number * 40), shape="rectangle")
        doc.apply([{"op": "update_element", "element_id": eid, "updates": {"name": name}}])
        ids.append(eid)
    return ids


def one_shape():
    doc = SPTDocument.new("Style")
    slide = doc.query_slides(limit=1)[0]["id"]
    return doc, slide, doc.add_shape(slide, BOX(100), shape="rectangle", style={"fill": "#427865"})


def settle(page):
    page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    page.wait_for_timeout(250)


def stack(doc, slide):
    items = doc.slide_details(slide)["elements"]
    return [e["name"] for e in sorted((e for e in items if e["kind"] != "group"), key=lambda e: (e["z_index"], items.index(e)))]


def test_inspector_gradient_stops_stroke_and_effects_draw_undo_and_reset(browser):
    from playwright.sync_api import expect

    doc, slide, shape = one_shape()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        page.locator("#layers [data-row] .layer-name").first.click()
        tools = page.locator("#styleTools")
        expect(tools).to_be_visible()
        tools.get_by_label("Fill", exact=True).select_option("linear")
        expect(page.locator("#canvas linearGradient")).to_have_count(1)
        expect(page.locator("#canvas linearGradient stop")).to_have_count(2)
        assert page.locator("#canvas [data-body] rect").last.get_attribute("fill").startswith("url(#")
        angle = tools.locator("label", has_text="Angle").locator("input")
        angle.fill("0")
        angle.press("Tab")
        expect(page.locator("#canvas linearGradient")).to_have_attribute("x2", "1")
        tools.get_by_role("button", name="Add stop").click()
        expect(page.locator("#canvas linearGradient stop")).to_have_count(3)
        tools.get_by_role("button", name="Remove stop 2").click()
        expect(page.locator("#canvas linearGradient stop")).to_have_count(2)
        stored = doc.slide_details(slide)["elements"][0]["style"]["fill_paint"]
        assert [s["id"] for s in stored["stops"]] == ["s1", "s2"] and "fill" not in doc.slide_details(slide)["elements"][0]["style"]
        # stroke details and effects
        tools.get_by_label("Dash", exact=True).select_option("dash")
        tools.get_by_label("Join", exact=True).select_option("round")
        expect(page.locator("#canvas [data-body] rect").last).to_have_attribute("stroke-linejoin", "round")
        tools.get_by_label("Shadow").check()
        expect(page.locator("#canvas filter")).to_have_count(1)
        expect(page.locator("#canvas [data-body] > g[filter]")).to_have_count(1)
        tools.get_by_label("Reflection").check()
        expect(page.locator("#canvas [data-reflection]")).to_have_count(1)
        tools.get_by_label("Blend with what is behind").select_option("multiply")
        expect(page.locator("#canvas [data-body]").last).to_have_attribute("style", re.compile("multiply"))
        page.locator("#undo").click()                       # the blend, then the reflection, one revision each
        page.locator("#undo").click()
        expect(page.locator("#canvas [data-reflection]")).to_have_count(0)
        expect(page.locator("#canvas filter")).to_have_count(1)
        # a plain colour replaces the gradient
        tools.get_by_label("Fill", exact=True).select_option("solid")
        expect(page.locator("#canvas linearGradient")).to_have_count(0)
        tools.get_by_label("Fill", exact=True).select_option("pattern")
        expect(page.locator("#canvas pattern")).to_have_count(1)
        assert not errors, errors


def test_picture_adjustments_and_mask_are_non_destructive(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Pic")
    slide = doc.query_slides(limit=1)[0]["id"]
    doc.add_image(slide, PNG, BOX(100), media_type="image/png", filename="p.png", alt_text="A pixel")
    asset = next(iter(doc._assets))
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        page.locator("#layers [data-row] .layer-name").first.click()
        tools = page.locator("#styleTools")
        tools.get_by_label("Shape", exact=True).select_option("ellipse")
        expect(page.locator("#canvas clipPath")).to_have_count(1)
        gray = tools.get_by_label("Grayscale %")
        gray.fill("100")
        gray.press("Tab")
        expect(page.locator("#canvas filter feColorMatrix")).to_have_count(1)
        assert doc.slide_details(slide)["elements"][0]["style"]["adjust"] == {"grayscale": 1.0}
        assert list(doc._assets) == [asset] and doc._assets[asset] == PNG          # the file is never touched
        assert not errors, errors


def test_layers_panel_reorders_hides_locks_searches_groups_and_isolates(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Layers")
    slide = doc.query_slides(limit=1)[0]["id"]
    named(doc, slide, ["Alpha", "Bravo", "Charlie", "Delta"])
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        row = lambda name: page.locator("#layers [data-row]", has_text=name).first
        label = lambda name: row(name).locator(".layer-name")
        names = lambda: page.locator("#layers [data-row] .layer-name").all_inner_texts()
        assert [n.split(" ·")[0] for n in names()] == ["Delta", "Charlie", "Bravo", "Alpha"]          # front first
        # drag Alpha (back) above Delta (front)
        row("Alpha").drag_to(row("Delta"), target_position={"x": 40, "y": 2})
        expect(row("Alpha")).to_be_visible()
        settle(page)
        assert stack(doc, slide) == ["Bravo", "Charlie", "Delta", "Alpha"]
        # keyboard: Alt+ArrowDown sends the focused row one step back
        row("Alpha").focus()
        page.keyboard.press("Alt+ArrowDown")
        settle(page)
        assert stack(doc, slide) == ["Bravo", "Charlie", "Alpha", "Delta"]
        page.locator("#undo").click()
        page.locator("#undo").click()
        settle(page)
        assert stack(doc, slide) == ["Alpha", "Bravo", "Charlie", "Delta"]
        # shown on the slide / hidden while editing / locked are different switches
        row("Bravo").hover()      # the pencil and lock show on hover
        row("Bravo").get_by_role("button", name="Hide while editing").click()
        settle(page)
        element = next(e for e in doc.slide_details(slide)["elements"] if e["name"] == "Bravo")
        assert element["edit_hidden"] is True and element["visible"] is True
        assert {c["id"] for c in doc.compile_slide(slide)["commands"]} >= {element["id"]}              # a show still draws it
        expect(page.locator("#canvas [data-object]")).to_have_count(3)
        row("Charlie").get_by_role("button", name="Hide on the slide").click()
        settle(page)
        assert next(e for e in doc.slide_details(slide)["elements"] if e["name"] == "Charlie")["visible"] is False
        row("Delta").hover()      # the pencil and lock show on hover
        row("Delta").get_by_role("button", name="Lock").click()
        settle(page)
        assert next(e for e in doc.slide_details(slide)["elements"] if e["name"] == "Delta")["locked"] is True
        # search
        page.locator("#layerSearch").fill("alp")
        expect(page.locator("#layers [data-row]")).to_have_count(1)
        page.locator("#layerSearch").fill("")
        expect(page.locator("#layers [data-row]")).to_have_count(4)
        # group two objects, then take one out again by dragging it above the group's own row
        label("Alpha").click()
        label("Bravo").click(modifiers=["Control"])
        page.locator("#canvas").press("Control+g")                                   # Bravo is still hidden while editing
        settle(page)
        assert not any(e["kind"] == "group" for e in doc.slide_details(slide)["elements"])
        row("Bravo").hover()
        row("Bravo").get_by_role("button", name="Show while editing").click()
        settle(page)
        label("Alpha").click()
        label("Bravo").click(modifiers=["Control"])
        page.locator("#canvas").press("Control+g")
        settle(page)
        expect(page.locator('#layers [aria-expanded="true"]')).to_have_count(1)
        assert sum(1 for e in doc.slide_details(slide)["elements"] if e["kind"] == "group") == 1
        page.locator('#layers [aria-expanded="true"] button').first.click()                              # collapse
        expect(page.locator('#layers [aria-expanded="false"]')).to_have_count(1)
        expect(page.locator("#layers [data-row]")).to_have_count(3)
        page.locator('#layers [aria-expanded="false"] button').first.click()
        # a group never goes into a group
        group_row = page.locator("#layers [aria-expanded]").first
        group_row.drag_to(row("Delta"), target_position={"x": 40, "y": 2})
        settle(page)
        assert sum(1 for e in doc.slide_details(slide)["elements"] if e["kind"] == "group") == 1
        # isolate dims everything else
        label("Delta").click()
        page.locator("#layerIsolate").click()
        dim = page.locator("#canvas [data-object]").evaluate_all("(n) => n.filter((x) => x.style.opacity === '0.12').length")
        assert dim >= 1
        page.locator("#layerIsolate").click()
        assert page.locator("#canvas [data-object]").evaluate_all("(n) => n.filter((x) => x.style.opacity === '0.12').length") == 0
        assert not errors, errors


def test_layers_panel_lists_template_art_apart_and_never_selects_it(browser):
    from playwright.sync_api import expect
    from src.utils.presentation_formats.spt_template_library import builtin

    doc = SPTDocument.sample(builtin("creative-studio"))
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        open_editor(page, url)
        expect(page.locator("#layers .layer-heading")).to_have_text("From the template (change it in Templates)")
        art = page.locator("#layers .layer-row.template")
        assert art.count() >= 1
        art.first.locator(".layer-name").click()
        expect(page.locator("#count")).not_to_contain_text("selected")


def test_paint_and_effects_match_in_thumbnails_the_show_and_the_web_page(browser, tmp_path):
    from playwright.sync_api import expect
    from applications.spt import share

    doc, slide, shape = one_shape()
    doc.apply([{"op": "update_element", "element_id": shape, "updates": {"style": {
        "fill_paint": {"type": "radial", "stops": [{"offset": 0, "color": "#ffffff"}, {"offset": 1, "color": "#1d4ed8"}]},
        "shadow": {"x": 4, "y": 6, "blur": 8}, "stroke": "#111111", "stroke_width": 3, "stroke_dash": "dot"}}}])
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        expect(page.locator("#slideList radialGradient")).to_have_count(1)           # the thumbnail
        expect(page.locator("#canvas radialGradient")).to_have_count(1)             # the editor
        page.goto(url + "/present.html?token=spt-editor-test")
        page.wait_for_timeout(800)
        assert page.locator("svg radialGradient").count() >= 1 and page.locator("svg filter").count() >= 1      # the live show
        assert not errors, errors
    out = tmp_path / "deck.html"
    out.write_bytes(share.build(doc, "web", options={}, client_dir=Path("applications/spt/dist"))[0])
    web = browser.new_page(viewport={"width": 1280, "height": 800})
    problems = []
    web.on("pageerror", lambda exc: problems.append(str(exc)))
    web.goto(out.as_uri())
    web.wait_for_timeout(900)
    assert web.locator("svg radialGradient").count() >= 1 and web.locator("svg filter").count() >= 1 and not problems, problems

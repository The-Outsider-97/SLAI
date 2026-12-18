"""The Keyframe Timeline and the motion path in the real editor: one row of waypoints, keys recorded without the path on top."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_spt_studio import browser, open_editor  # noqa: F401,E402
from test_spt_templates_browser import local_app, settle  # noqa: E402

from src.utils.spt import SPTDocument  # noqa: E402


def moving_deck(**path):
    doc = SPTDocument.new("Motion")
    slide = doc.query_slides()[0]["id"]
    element = doc.add_shape(slide, {"x": 100, "y": 100, "width": 120, "height": 80})
    doc.apply([{"op": "set_motion_path", "element_id": element, "slide_id": slide, "trigger": "absolute",
                "points": [{"x": 200, "y": 0, "duration": 1}, {"x": 200, "y": 100, "duration": 1.5}, {"x": 0, "y": 100, "duration": 1}], **path}])
    return doc, slide, element


def tracks(doc, slide):
    return doc.slide_details(slide, include_elements=False)["timeline"]["tracks"]


def open_timeline(page):
    from playwright.sync_api import expect

    page.locator("#canvas [data-object]").first.click()
    page.locator("#openTimeline").click()
    expect(page.locator("#timeline")).to_be_visible()
    settle(page)


def x_at(doc, slide, element, t):
    command = next(c for c in doc.compile_slide(slide, time_seconds=t)["commands"] if c["id"] == element)
    return round(command["bounds"]["x"], 6), round(command["bounds"]["y"], 6)


def test_a_path_is_one_row_of_waypoints_and_a_key_moves_with_the_group_whole(browser):
    from playwright.sync_api import expect

    doc, slide, element = moving_deck(shape="smooth")
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        open_timeline(page)
        expect(page.locator("#timeRows .path-key")).to_have_count(3)
        expect(page.locator("#timeRows .time-track")).to_have_count(1)                # not one row per axis
        page.locator("#timeRows .path-key").nth(0).click()
        expect(page.locator("#timeHint")).to_contain_text("Path point 1")
        expect(page.locator("#timeNew")).to_have_value("1")
        page.locator("#timeNew").fill("1.5")
        page.locator("#timeMove").click()
        expect(page.locator("#timeRows .path-key").nth(0)).to_have_attribute("title", "Path point 1 · 1.5 s")
        assert {t["duration"] for t in tracks(doc, slide)} == {4.0}                  # x, y and turn move together: 1.5 + 1.5 + 1
        page.locator("#timeRows .path-key").nth(2).click()
        page.locator("#timeDelete").click()
        expect(page.locator("#timeRows .path-key")).to_have_count(2)
        page.locator("#undo").click()
        expect(page.locator("#timeRows .path-key")).to_have_count(3)


def test_a_key_recorded_at_a_time_on_the_path_is_not_doubled(browser):
    from playwright.sync_api import expect

    doc, slide, element = moving_deck()
    before = x_at(doc, slide, element, 1.0)
    assert before == (300.0, 100.0)
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        open_timeline(page)
        page.locator("#timeRecord").check()
        page.locator("#timeValue").fill("1")
        page.locator("#timeValue").dispatch_event("change")
        page.locator("#timeProp").select_option("x")
        expect(page.locator("#timeKey")).to_have_value("100")                         # the property layer; the stage shows 300
        page.locator("#timeAddProperty").click()
        expect(page.locator("#timeRows details summary", has_text="Properties")).to_be_visible()
        assert x_at(doc, slide, element, 1.0) == before                               # 500 would be the path counted twice


def test_convert_to_keys_and_back_looks_identical_and_undoes(browser):
    from playwright.sync_api import expect

    doc, slide, element = moving_deck(shape="curve", orient="follow")
    times = [i * 0.25 for i in range(0, 16)]
    path_view = [x_at(doc, slide, element, t) for t in times]
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        open_timeline(page)
        expect(page.locator("#timeConvert")).to_be_enabled()
        page.locator("#timeConvert").click()
        expect(page.locator("#timeRows .path-key")).to_have_count(0)
        expect(page.locator("#timeRows .time-track button", has_text="x")).to_be_visible()
        assert [x_at(doc, slide, element, t) for t in times] == path_view
        # the keys are straight, evenly eased legs through the same points, so they map back to waypoints exactly
        page.locator("#timeToPath").click()
        expect(page.locator("#timeRows .path-key").first).to_be_visible()
        assert [x_at(doc, slide, element, t) for t in times] == path_view
        page.locator("#undo").click()
        page.locator("#undo").click()
        expect(page.locator("#timeRows .path-key")).to_have_count(3)
        assert {t["effect"] for t in tracks(doc, slide)} == {"path"}


def test_a_plain_path_goes_to_keys_and_back_in_the_editor(browser):
    from playwright.sync_api import expect

    doc = SPTDocument.new("Plain")
    slide = doc.query_slides()[0]["id"]
    element = doc.add_shape(slide, {"x": 100, "y": 100, "width": 120, "height": 80})
    doc.apply([{"op": "set_motion_path", "element_id": element, "slide_id": slide, "trigger": "absolute",
                "points": [{"x": 120, "y": 30, "duration": 1}, {"x": 20, "y": 90, "duration": 1.5}]}])
    times = [i * 0.25 for i in range(0, 12)]
    path_view = [x_at(doc, slide, element, t) for t in times]
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        open_timeline(page)
        page.locator("#timeConvert").click()
        expect(page.locator("#timeRows .path-key")).to_have_count(0)
        expect(page.locator("#timeToPath")).to_be_enabled()
        page.locator("#timeToPath").click()
        expect(page.locator("#timeRows .path-key")).to_have_count(2)
        assert [x_at(doc, slide, element, t) for t in times] == path_view

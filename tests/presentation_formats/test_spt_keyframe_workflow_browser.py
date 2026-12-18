"""The plain way of keying: put an object where it starts and Set key; go later, put it where it ends and Set key.

Position, scale, rotation, colour and shape all key together, the object stays where it was left after the last key, and
each key is where it was set in time. These drive the real editor, then read what the show would draw at several times."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_spt_studio import browser, open_editor  # noqa: F401,E402
from test_spt_templates_browser import local_app, settle  # noqa: E402

from src.utils.spt import SPTDocument  # noqa: E402


def deck():
    doc = SPTDocument.new("Keys")
    slide = doc.query_slides()[0]["id"]
    one = doc.add_shape(slide, {"x": 100, "y": 100, "width": 120, "height": 80})
    return doc, slide, one


def tracks(doc, slide):
    return {t["property"]: t for t in doc.slide_details(slide, include_elements=False)["timeline"]["tracks"]}


def times(t):
    return [round(t["delay"] + k["offset"] * t["duration"], 4) for k in t["keyframes"]]


def values(t):
    return [k["value"] for k in t["keyframes"]]


def start(page):
    page.locator("#canvas [data-object]").first.click()
    if not page.locator("#timeline").is_visible():                    # it opens by itself when the editor remembers it was open
        page.locator("#openTimeline").click()
    settle(page)


def go(page, seconds):
    page.locator("#timeValue").fill(str(seconds))
    page.locator("#timeValue").press("Enter")
    settle(page)


def field(page, selector, value):
    box = page.locator(selector)
    box.fill(str(value))
    box.press("Enter")
    settle(page)


def recolor(page, selector, value):
    page.locator(selector).evaluate("(e, v) => { e.value = v; e.dispatchEvent(new Event('input', {bubbles: true})); e.dispatchEvent(new Event('change', {bubbles: true})); }", value)
    settle(page)


def drawn(page, seconds):
    """What the stage draws at a time: the object's transform and fill."""
    go(page, seconds)
    shape = page.locator("#canvas [data-object]").first
    transform = shape.get_attribute("transform")
    nums = lambda word: [float(v) for v in transform.split(word + "(")[1].split(")")[0].replace(",", " ").split()]  # noqa: E731
    fills = page.evaluate("() => [...document.querySelectorAll('#canvas [data-object] [fill]')].map(e => e.getAttribute('fill')).filter(f => f !== 'transparent' && f !== 'none')")
    return {"translate": nums("translate"), "rotate": nums("rotate")[0], "scale": nums("scale"), "fills": fills}


def test_set_key_then_move_later_and_set_key_animates_position_rotation_colour_and_holds(browser):
    doc, slide, one = deck()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        start(page)
        page.locator("#timeAdd").click()                                  # the object where it starts, at 0 s
        settle(page)
        made = tracks(doc, slide)
        assert {"x", "y", "scale_x", "scale_y", "rotation", "opacity", "fill_color", "stroke_color"} <= set(made), set(made)
        assert "geometry" not in made, "keying everything must not turn a plain shape into a free outline"
        go(page, 2)                                                       # later: put it somewhere else
        field(page, "#x", 300)
        field(page, "#y", 150)
        field(page, "#rot", 45)
        field(page, "#w", 200)
        recolor(page, "#color", "#ff0000")
        page.locator("#timeAdd").click()                                  # and Set key again
        settle(page)
        made = tracks(doc, slide)
        for name, want in (("x", [100.0, 300.0]), ("y", [100.0, 150.0]), ("rotation", [0.0, 45.0]), ("fill_color", ["#427865", "#ff0000"])):
            assert values(made[name]) == want and times(made[name]) == [0.0, 2.0], (name, made[name])
        for name in ("scale_x", "scale_y", "opacity", "stroke_color"):          # keyed too, at the value they had
            assert times(made[name]) == [0.0, 2.0] and len(set(map(str, values(made[name])))) == 1, name
        assert values(made["width"]) == [120.0, 200.0] and times(made["width"]) == [0.0, 2.0], made["width"]
        at0, at1, at2, at3, at9 = (drawn(page, t) for t in (0, 1, 2, 3, 9))
        assert at0["rotate"] == 0 and at0["fills"][0] == "#427865"
        assert 0 < at1["rotate"] < 45 and at1["fills"][0] not in ("#427865", "#ff0000")      # on its way
        assert at2["rotate"] == 45 and at2["fills"][0] == "#ff0000"
        assert at3 == at2 == at9, "after the last key the object stays where it was left"
        go(page, 3)
        page.locator("#timeAdd").click()                                  # a size that is animated is keyed with the rest
        settle(page)
        width = tracks(doc, slide)["width"]
        assert times(width) == [0.0, 2.0, 3.0] and values(width) == [120.0, 200.0, 200.0], width
        assert not errors, errors
        page.close()


def test_a_first_key_set_later_starts_from_where_the_object_was(browser):
    doc, slide, one = deck()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        start(page)
        go(page, 2)
        page.locator("#timeProp").select_option("x")
        page.locator("#timeKey").fill("340")
        page.locator("#timeAddProperty").click()
        settle(page)
        x = tracks(doc, slide)["x"]
        assert times(x) == [0.0, 2.0] and values(x) == [100.0, 340.0], x
        assert drawn(page, 0)["translate"][0] == 100 and drawn(page, 5)["translate"][0] == 340
        page.locator("#timeScope").select_option("transform")             # Set key with a group keys only that group
        go(page, 3)
        page.locator("#timeAdd").click()
        settle(page)
        assert set(tracks(doc, slide)) == {"x", "y", "scale_x", "scale_y", "rotation"}
        page.close()


def test_keys_can_be_set_before_the_first_one_and_after_the_last_and_stay_in_time(browser):
    doc, slide, one = deck()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        start(page)
        page.locator("#timeScope").select_option("transform")
        go(page, 1)
        page.locator("#timeAdd").click()                                  # 1 s: x = 100
        settle(page)
        go(page, 4)
        field(page, "#x", 400)
        page.locator("#timeAdd").click()                                  # 4 s: x = 400
        settle(page)
        go(page, 2.5)
        field(page, "#x", 275)                                            # recorded without pressing anything: 2.5 s
        go(page, 0.5)
        field(page, "#x", 60)                                             # before the first key
        go(page, 7)
        field(page, "#x", 700)                                            # after the last
        x = tracks(doc, slide)["x"]
        assert times(x) == [0.0, 0.5, 1.0, 2.5, 4.0, 7.0] and values(x) == [100.0, 60.0, 100.0, 275.0, 400.0, 700.0], (times(x), values(x))
        assert x["keyframes"][0]["offset"] == 0.0 and x["keyframes"][-1]["offset"] == 1.0
        assert [drawn(page, t)["translate"][0] for t in (0, 0.5, 1, 2.5, 4, 7, 10)] == pytest.approx([100, 60, 100, 275, 400, 700, 700], abs=1e-3)
        page.close()


def test_deformation_keys_with_the_rest_and_the_shape_holds_after_the_last_key(browser):
    doc, slide, one = deck()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        start(page)
        page.locator("#timeScope").select_option("shape")
        page.locator("#timeAdd").click()                                  # the outline as it is at 0 s
        settle(page)
        outline0 = values(tracks(doc, slide)["geometry"])[0]
        go(page, 2)
        page.locator("#vertices").click()
        field(page, "#vertexX", 0.12)
        page.locator("#vertexMove").click()
        settle(page)
        page.locator("#vertexDone").click()
        settle(page)
        geometry = tracks(doc, slide)["geometry"]
        assert times(geometry) == [0.0, 2.0], geometry
        assert values(geometry)[0] == outline0 and values(geometry)[1] != outline0
        shape = lambda t: (go(page, t), page.locator("#canvas [data-object] path").first.get_attribute("d"))[1]  # noqa: E731
        d0, d1, d2, d6 = shape(0), shape(1), shape(2), shape(6)
        assert d0 != d2 and d1 not in (d0, d2), "the outline moves between the keys"
        assert d6 == d2, "and stays deformed after the last one"
        assert not errors, errors
        page.close()


def test_key_property_still_sets_one_property_with_the_typed_value(browser):
    doc, slide, one = deck()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        start(page)
        page.locator("#timeProp").select_option("rotation")
        go(page, 3)
        page.locator("#timeKey").fill("360")
        page.locator("#timeAddProperty").click()
        settle(page)
        made = tracks(doc, slide)
        assert list(made) == ["rotation"] and times(made["rotation"]) == [0.0, 3.0] and values(made["rotation"]) == [0.0, 360.0]
        page.close()

"""Keyframe group editing in the real editor: select, drag, stretch, keyboard, copy and paste, segments, presets, mute, loop."""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_spt_studio import browser, open_editor  # noqa: F401,E402
from test_spt_templates_browser import local_app, settle  # noqa: E402

from src.utils.spt import SPTDocument  # noqa: E402


def keyed_deck():
    doc = SPTDocument.new("Keys")
    slide = doc.query_slides()[0]["id"]
    one = doc.add_shape(slide, {"x": 100, "y": 100, "width": 120, "height": 80})
    track = {"id": str(uuid.uuid4()), "target_id": one, "property": "x", "effect": "keyframe", "order": 0, "easing": "linear",
             "duration": 3.0, "delay": 0.0, "trigger": "absolute",
             "keyframes": [{"offset": o, "value": v} for o, v in ((0, 100.0), (1 / 3, 200.0), (2 / 3, 300.0), (1, 400.0))]}
    doc.apply([{"op": "set_animation_sequence", "slide_id": slide, "tracks": [track]}])
    return doc, slide, one, track["id"]


def track(doc, slide, tid):
    return next(t for t in doc.slide_details(slide, include_elements=False)["timeline"]["tracks"] if t["id"] == tid)


def times(t):
    return [round(t["delay"] + k["offset"] * t["duration"], 4) for k in t["keyframes"]]


def open_timeline(page):
    from playwright.sync_api import expect

    page.locator("#canvas [data-object]").first.click()
    page.locator("#openTimeline").click()
    expect(page.locator("#timeline")).to_be_visible()
    settle(page)
    expect(page.locator("#timeRows .time-key")).to_have_count(4)


def test_select_shift_stretch_reverse_delete_and_one_undo_each(browser):
    from playwright.sync_api import expect

    doc, slide, one, tid = keyed_deck()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_editor(page, url)
        open_timeline(page)
        keys = page.locator("#timeRows .time-key")
        keys.nth(1).click()
        keys.nth(2).click(modifiers=["Shift"])                      # a range from the first click to this one
        expect(page.locator("#keyCount")).to_have_text("2 keys selected")
        keys.nth(3).click(modifiers=["Control"])                    # toggled in
        expect(page.locator("#keyCount")).to_have_text("3 keys selected")
        keys.nth(3).click(modifiers=["Control"])                    # and out again
        expect(page.locator("#keyCount")).to_have_text("2 keys selected")
        page.locator("#keyShift").fill("0.5")
        page.locator("#keyShiftApply").click()
        settle(page)
        expect(page.locator("#keyCount")).to_have_text("2 keys selected")                 # the selection survives the edit
        assert times(track(doc, slide, tid)) == [0.0, 1.5, 2.5, 3.0]
        page.locator("#undo").click()
        settle(page)
        assert times(track(doc, slide, tid)) == [0.0, 1.0, 2.0, 3.0]                # one gesture, one undo step
        page.locator("#keySelectAll").click()
        expect(page.locator("#keyCount")).to_have_text("4 keys selected")
        page.locator("#keyStretch").fill("2")
        page.locator("#keyStretchApply").click()
        settle(page)
        assert times(track(doc, slide, tid)) == [0.0, 2.0, 4.0, 6.0]
        page.locator("#keyClear").click()
        keys.nth(0).click()
        keys.nth(3).click(modifiers=["Shift"])
        page.locator("#keyReverse").click()
        settle(page)
        assert [k["value"] for k in track(doc, slide, tid)["keyframes"]] == [400.0, 300.0, 200.0, 100.0]
        keys.nth(1).click()
        page.locator("#timeRows").press("Delete")                                    # the keyboard deletes the selection
        settle(page)
        assert len(track(doc, slide, tid)["keyframes"]) == 3
        assert errors == []


def test_drag_snaps_to_the_playhead_and_alt_drag_stretches(browser):
    doc, slide, one, tid = keyed_deck()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        open_timeline(page)
        keys = page.locator("#timeRows .time-key")
        lane = page.locator("#timeRows .key-lane").first.bounding_box()
        scale = lane["width"] / float(page.locator("#scrub").get_attribute("max"))                  # pixels per second
        page.locator("#snapGrid").check()
        page.locator("#gridSize").select_option(".5")
        page.locator("#timeline").evaluate("el => { el.scrollTop = 0; }")        # the rows, not the tools, are in view
        box = keys.nth(1).bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 0.48 * scale, y, steps=6)           # about 0.48 s later: within reach of the half-second grid, which takes it to 0.5 s
        page.mouse.up()
        settle(page)
        assert times(track(doc, slide, tid))[1] == 1.5
        # alt-drag the last key to stretch every selected key around the earliest
        page.locator("#keySelectAll").click()
        page.locator("#timeline").evaluate("el => { el.scrollTop = 0; }")
        box = keys.nth(3).bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.keyboard.down("Alt")
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x - 1.5 * scale, y, steps=6)
        page.mouse.up()
        page.keyboard.up("Alt")
        settle(page)
        result = times(track(doc, slide, tid))
        assert abs(result[-1] - 1.5) < 0.3 and result[0] == 0.0 and all(a < b for a, b in zip(result, result[1:]))


def test_copy_paste_segments_presets_mute_filter_and_stepping(browser):
    from playwright.sync_api import expect

    doc, slide, one, tid = keyed_deck()
    two = doc.add_shape(slide, {"x": 400, "y": 300, "width": 80, "height": 80})
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        open_timeline(page)
        keys = page.locator("#timeRows .time-key")
        keys.nth(0).click()
        keys.nth(1).click(modifiers=["Shift"])
        page.locator("#segHold").click()
        settle(page)
        assert track(doc, slide, tid)["keyframes"][0]["easing"] == "step"
        page.locator("#keyCopy").click()
        page.locator("#canvas [data-object]").nth(1).click()
        expect(page.locator("#keyPaste")).to_be_enabled()
        page.locator("#pastePlacement").select_option("relative")
        page.locator("#keyPaste").click()
        settle(page)
        copied = next(t for t in doc.slide_details(slide, include_elements=False)["timeline"]["tracks"] if t["target_id"] == two)
        assert copied["property"] == "x" and [k["value"] for k in copied["keyframes"]] == [400.0, 500.0]      # starts where it is
        # a preset becomes ordinary keys on the selected object
        page.locator("#timeReuse summary").click()
        page.locator("#presetPick").select_option("fade-in")
        page.locator("#presetApply").click()
        settle(page)
        assert any(t["target_id"] == two and t["property"] == "opacity" for t in doc.slide_details(slide, include_elements=False)["timeline"]["tracks"])
        # filter rows, mute one and keep it in the file
        page.locator("#timeFilter").fill("opacity")
        expect(page.locator("#timeRows .time-track")).to_have_count(1)
        page.locator("#timeRows .time-track .track-flag").first.click()
        settle(page)
        assert any(t.get("muted") for t in doc.slide_details(slide, include_elements=False)["timeline"]["tracks"])
        expect(page.locator("#timeRows .time-track.muted")).to_have_count(1)
        page.locator("#timeFilter").fill("")
        # step to the next key
        page.locator("#canvas [data-object]").first.click()
        page.locator("#timeValue").fill("0")
        page.locator("#timeValue").press("Tab")
        settle(page)
        page.locator("#keyNext").click()
        expect(page.locator("#timeValue")).to_have_value("1")


def test_keyboard_walks_keys_nudges_and_clears_and_loop_range_is_set_from_a_selection(browser):
    from playwright.sync_api import expect

    doc, slide, one, tid = keyed_deck()
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        open_timeline(page)
        keys = page.locator("#timeRows .time-key")
        keys.nth(0).click()
        keys.nth(0).focus()
        page.keyboard.press("ArrowRight")                          # focus and selection move to the next key
        expect(page.locator("#keyCount")).to_have_text("1 key selected")
        expect(keys.nth(1)).to_have_attribute("aria-pressed", "true")
        page.keyboard.press("Shift+ArrowRight")                      # and Shift extends from where it started
        expect(page.locator("#keyCount")).to_have_text("2 keys selected")
        page.keyboard.press("Alt+ArrowRight")                        # Alt nudges the selected keys by 0.05 s
        settle(page)
        assert times(track(doc, slide, tid))[1:3] == [1.05, 2.05]
        page.locator("#loopSel").click()
        expect(page.locator("#loopOn")).to_be_checked()
        assert float(page.locator("#loopIn").input_value()) == 1.05 and float(page.locator("#loopOut").input_value()) == 2.05
        keys.nth(1).focus()
        page.keyboard.press("Escape")
        expect(page.locator("#keyCount")).to_have_text("No keys selected")
        page.locator("#timeRecord").check()
        expect(page.locator("#timeMode")).to_contain_text("Recording keys")             # the mode is said out loud
        page.locator("#timeRecord").uncheck()
        expect(page.locator("#timeMode")).to_have_text("Base editing")

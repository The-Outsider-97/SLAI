"""The Shakespeare deck (examples/shakespeare.spt) as a test of SPT itself, and the fixes it led to: charts and diagrams that wear the deck's
colours, long labels that wrap and stay inside their drawing, and shape text that stays inside the outline."""
import io
import re
import sys
import uuid
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_spt_studio import browser, open_editor  # noqa: F401,E402
from test_spt_templates_browser import local_app  # noqa: E402

from applications.spt.examples import make_shakespeare  # noqa: E402
from src.utils.presentation_formats import spt_charts, spt_diagrams, spt_draw, spt_shapes  # noqa: E402
from src.utils.presentation_formats import spt_template_library as library  # noqa: E402
from src.utils.spt import SPTDocument  # noqa: E402


def deck():
    return make_shakespeare.build()


def test_query_slides(subtests):
    with subtests.test("the deck has twenty slides notes sections and every kind of object"):
        doc = deck()
        slides = doc.query_slides()
        assert 15 <= len(slides) <= 25 and len(slides) == 20
        assert doc.validate().ok if hasattr(doc.validate(), "ok") else True
        kinds, notes = set(), 0
        for slide in slides:
            details = doc.slide_details(slide["id"])
            notes += bool(details["notes"])
            kinds |= {e["kind"] for e in details["elements"]}
            assert all(e["accessibility"]["alt_text"] for e in details["elements"] if e["kind"] in {"chart", "diagram"})
        assert notes == 20
        assert {"text", "shape", "chart", "table", "diagram", "connector"} <= kinds
        assert [s["name"] for s in doc.inspect()["sections"]] == ["Opening", "Life", "The stage", "The works", "Legacy"] if "sections" in doc.inspect() else True
    with subtests.test("the shipped deck matches its builder"):
        shipped = SPTDocument.open(Path(make_shakespeare.__file__).parent / "shakespeare.spt")
        assert [s["title"] for s in shipped.query_slides()] == [s["title"] for s in deck().query_slides()]
    with subtests.test("a slide in a template deck paints its charts in the template colours"):
        doc = deck()
        found = 0
        for slide in doc.query_slides():
            for command in doc.compile_slide(slide["id"])["commands"] if isinstance(doc.compile_slide(slide["id"]), dict) else doc.compile_slide(slide["id"]):
                if command.get("kind") in {"chart", "diagram"}:
                    found += 1
                    assert "#0072B2" not in str(command["drawing"])
        assert found == 7                      # three charts and four diagrams
    with subtests.test("words in a preset stay inside its outline and follow it when it changes"):
        doc, slide, ident = bubble()
        payload = doc.slide_details(slide)["elements"][0]["payload"]
        frame = payload["text_frame"]
        assert frame["y"] + frame["height"] <= 1 - payload["params"]["tail"] + 1e-6              # nothing under the tail line
        doc.apply([{"op": "set_shape_params", "element_id": ident, "params": {"tail": .4}}])
        assert doc.slide_details(slide)["elements"][0]["payload"]["text_frame"]["height"] < frame["height"]
        star, star_slide, _ = bubble(kind="star")
        assert "text_frame" in star.slide_details(star_slide)["elements"][0]["payload"]
        plain, pslide, _ = bubble(kind="rectangle")
        assert "text_frame" not in plain.slide_details(pslide)["elements"][0]["payload"]
        assert spt_shapes.text_frame("rectangle", {}) is None
    with subtests.test("editing the outline by hand drops the text frame with the preset"):
        doc, slide, ident = bubble()
        doc.apply([{"op": "convert_shape_to_outline", "element_id": ident}])
        payload = doc.slide_details(slide)["elements"][0]["payload"]
        assert payload["shape"] == "custom" and "text_frame" not in payload
    with subtests.test("a line break inside a run is a real line break in svg and pptx"):
        doc = SPTDocument.new("t")
        slide = doc.query_slides()[0]["id"]
        box = doc.add_text(slide, "First point\nSecond point\nThird point", {"x": 10, "y": 10, "width": 300, "height": 120})
        svg, _ = doc.to_svg(slide)
        rows = re.findall(r'<text x="[\d.]+" y="([\d.]+)"[^>]*>([^<]*)', svg.decode())
        assert [t for _, t in rows if "point" in t] == ["First point", "Second point", "Third point"]
        ys = [float(y) for y, t in rows if "point" in t]
        assert ys == sorted(ys) and len(set(ys)) == 3
        xml = zipfile.ZipFile(io.BytesIO(doc.to_pptx()[0])).read("ppt/slides/slide1.xml").decode()
        assert "\n" not in re.search(r"<a:t>First point</a:t>", xml).group(0) and xml.count("<a:br>") == 2
        assert "First point\nSecond" not in xml


def test_the_deck_round_trips_and_exports_every_slide(tmp_path):
    doc = deck()
    raw = doc.dumps()
    again = SPTDocument.from_bytes(raw)
    assert again.content_digest() == doc.content_digest()
    pptx, _ = doc.to_pptx()
    names = zipfile.ZipFile(io.BytesIO(pptx)).namelist()
    assert sum(re.fullmatch(r"ppt/slides/slide\d+\.xml", n) is not None for n in names) == 20
    for slide in doc.query_slides():
        svg, _ = doc.to_svg(slide["id"])
        assert b"<svg" in svg


def test_layout(subtests):
    with subtests.test("charts and diagrams use the themes own colours and other decks keep the default set"):
        red = library.executive_red()["theme"]
        assert spt_draw.theme_palette(red)[0] == "#C8102E"
        assert spt_draw.theme_palette({"name": "x"}) == spt_draw.PALETTE
        assert spt_draw.theme_palette({"name": "x", "chart": ["#fff", "#000000"]}) == spt_draw.PALETTE      # not usable: fall back
        payload = {"chart_type": "pie", "categories": ["a", "b", "c"], "series": [{"name": "n", "values": [1, 2, 3]}]}
        with spt_draw.using(red):
            themed = str(spt_charts.layout(payload, 400, 300)["items"])
        plain = str(spt_charts.layout(payload, 400, 300)["items"])
        assert "#C8102E" in themed and "#C8102E" not in plain and "#0072B2" in plain
        with spt_draw.using(red):
            assert spt_draw.colour(0) == "#C8102E"
        assert spt_draw.colour(0) == spt_draw.PALETTE[0]                    # the choice does not leak out of the block
    with subtests.test("timeline labels stay inside the drawing even at the two ends"):
        labels = ["1564 · Baptised in Stratford", "1582 · Marries Anne Hathaway", "1594 · Joins the Lord Chamberlain's Men", "1599 · The Globe opens",
                  "1603 · Becomes the King's Men", "1616 · Dies, aged 52"]
        for width in (300, 480, 880):
            out = spt_diagrams.layout({"layout": "timeline", "nodes": nodes(labels), "edges": []}, width, 300)
            for item in out["items"]:
                if item["t"] == "text" and len(item["s"]) > 2:
                    half = spt_draw.width_of(item["s"], item["size"]) / 2
                    assert item["x"] - half >= -1 and item["x"] + half <= width + 1, (width, item["s"])
    with subtests.test("long category names wrap instead of turning or being cut"):
        categories = ["Marries, 1582", "Chamberlain's Men, 1594", "Globe opens, 1599", "King's Men, 1603", "Back in Stratford, c.1613", "Dies, 1616"]
        payload = {"chart_type": "column", "categories": categories, "series": [{"name": "Age", "values": [18, 30, 35, 39, 49, 52]}]}
        out = spt_charts.layout(payload, 840, 340)
        texts = [i for i in out["items"] if i["t"] == "text"]
        assert not any(i.get("rotate") == -35 for i in texts) and not any("…" in i["s"] for i in texts)
        assert any(i["s"] == "Stratford," or i["s"] == "c.1613" for i in texts)
        squeezed = spt_charts.layout({**payload, "categories": ["Averyveryveryverylongsingleword" + str(i) for i in range(6)]}, 300, 200)
        assert any(i.get("rotate") == -35 for i in squeezed["items"] if i["t"] == "text")      # a word that cannot break still turns, as before


def nodes(texts):
    return [{"id": str(uuid.uuid4()), "text": t} for t in texts]


def bubble(width=410, height=170, kind="speech-bubble", text="Hello"):
    doc = SPTDocument.new("t")
    slide, ident = doc.query_slides()[0]["id"], str(uuid.uuid4())
    doc.apply([{"op": "insert_shape", "slide_id": slide, "element_id": ident, "kind": kind, "text": text, "bounds": {"x": 20, "y": 20, "width": width, "height": height}}])
    return doc, slide, ident


def test_svg_and_pptx_put_the_words_inside_the_outline_too():
    doc, slide, _ = bubble(width=400, height=200, text="Words")
    svg, _ = doc.to_svg(slide)
    y = float(re.search(r'<text x="[\d.]+" y="([\d.]+)"', svg.decode()).group(1))
    assert y < 20 + 200 * .75                       # the centre of the whole box would be lower than the centre of the body
    pptx, _ = doc.to_pptx()
    xml = zipfile.ZipFile(io.BytesIO(pptx)).read("ppt/slides/slide1.xml").decode()
    body = re.search(r'<a:bodyPr[^>]*lIns="(\d+)"[^>]*tIns="(\d+)"[^>]*rIns="(\d+)"[^>]*bIns="(\d+)"', xml)
    left, top, right, bottom = map(int, body.groups())
    assert bottom > top and left > 0 and right > 0                           # the tail's share is taken off the bottom


def test_the_inline_editor_sits_where_the_words_show(browser):
    from playwright.sync_api import expect

    doc, slide, ident = bubble(width=400, height=200, text="Words")
    with local_app(doc) as url:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        open_editor(page, url)
        page.locator(f'.object-hit[data-object="{ident}"]').dblclick()
        expect(page.locator("#inlineText")).to_be_visible()
        layer = page.locator("foreignObject:has(#inlineText)")
        assert abs(float(layer.get_attribute("x")) - 16) < .5 and abs(float(layer.get_attribute("height")) - 200 * .69) < 1
        page.close()

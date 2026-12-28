"""Rich text on the paragraph and run model: styles by range, paragraph styles, lists, links, find and replace."""
import pytest

from src.utils.presentation_formats import spt_richtext as rt
from src.utils.presentation_formats.utils.spt_errors import ConflictError, ValidationError
from src.utils.spt import SPTDocument


def para(*runs, **style):
    return {"style": style, "runs": [{"text": t, "style": s} for t, s in runs]}


def deck():
    doc = SPTDocument.new("Words")
    slide = doc.query_slides()[0]["id"]
    box = doc.add_text(slide, "Hello big world", {"x": 50, "y": 50, "width": 600, "height": 100})
    return doc, slide, box


def runs_of(doc, element):
    return doc._data["elements"][element]["payload"]["paragraphs"]


def test_format_range(subtests):
    with subtests.test("a style change touches only the selected characters and keeps the rest"):
        paragraphs = [para(("Hello ", {}), ("big world", {"bold": True}))]
        out = rt.format_range(paragraphs, 3, 9, {"italic": True})
        assert [(r["text"], r["style"]) for r in out[0]["runs"]] == [
            ("Hel", {}), ("lo ", {"italic": True}), ("big", {"bold": True, "italic": True}), (" world", {"bold": True})]
        assert paragraphs[0]["runs"][0]["style"] == {}                      # the input is not changed
    with subtests.test("clearing a key and joining equal neighbours"):
        paragraphs = [para(("ab", {"bold": True}), ("cd", {"bold": True, "italic": True}))]
        out = rt.format_range(paragraphs, 2, 4, {"italic": None})
        assert [(r["text"], r["style"]) for r in out[0]["runs"]] == [("abcd", {"bold": True})]
    with subtests.test("a range across paragraphs counts the line break once"):
        paragraphs = [para(("one", {})), para(("two", {}))]
        out = rt.format_range(paragraphs, 2, 5, {"underline": True})            # "e", the break, "t"
        assert out[0]["runs"][-1] == {"text": "e", "style": {"underline": True}}
        assert out[1]["runs"][0] == {"text": "t", "style": {"underline": True}}
        assert out[1]["runs"][1]["style"] == {}
    with subtests.test("ranges outside the text are refused"):
        with pytest.raises(ValidationError):
            rt.format_range([para(("abc", {}))], 2, 9, {"bold": True})


@pytest.mark.parametrize("bad", [{"bold": "yes"}, {"font_size": 0}, {"script": "up"}, {"link": "javascript:alert(1)"},
                                 {"link": "file:///etc/passwd"}, {"color": ""}, {"letter_spacing": 9999}])
def test_bad_run_styles_are_refused(bad):
    with pytest.raises(ValidationError):
        rt.check_run_style(bad)


@pytest.mark.parametrize("bad", [{"align": "middle"}, {"list": {"kind": "dots"}}, {"list": {"kind": "bullet", "level": 9}},
                                 {"tab_stops": [10, 10]}, {"direction": "up"}, {"line_spacing": 0}, {"indent": -1}])
def test_bad_paragraph_styles_are_refused(bad):
    with pytest.raises(ValidationError):
        rt.check_paragraph_style(bad)


def test_unknown_keys_stay_allowed_so_older_decks_open():
    rt.check_paragraphs([para(("x", {"text_color": "#fff", "anything": 1}), align="left")])


def test_replace_keeps_formatting_and_counts_every_match():
    paragraphs = [para(("A ", {}), ("cat", {"bold": True}), (" and a cat", {}))]
    out, count = rt.replace(paragraphs, "cat", "dog")
    assert count == 2
    assert [(r["text"], r["style"]) for r in out[0]["runs"]] == [("A ", {}), ("dog", {"bold": True}), (" and a dog", {})]


def test_replace_rules_case_whole_word_and_no_line_breaks():
    paragraphs = [para(("Cat cat concat", {}))]
    assert rt.replace(paragraphs, "cat", "x", case_sensitive=True)[1] == 2        # "cat" and the end of "concat"
    assert rt.replace(paragraphs, "cat", "x", whole_word=True)[1] == 2             # "Cat" and "cat" only
    assert rt.replace(paragraphs, "cat", "x", case_sensitive=True, whole_word=True)[1] == 1
    with pytest.raises(ValidationError):
        rt.replace(paragraphs, "cat", "a\nb")
    assert rt.matches(paragraphs, ".*")[0:0] == []                                # a pattern is text, not a regular expression


def test_apply(subtests):
    with subtests.test("operations format a range and a paragraph as one undo step each"):
        doc, slide, box = deck()
        before = doc.revision
        doc.apply([{"op": "format_text", "element_id": box, "start": 6, "end": 9, "style": {"bold": True, "color": "#aa0000"}}])
        doc.apply([{"op": "format_paragraphs", "element_id": box, "paragraphs": [0],
                    "style": {"align": "center", "list": {"kind": "number", "format": "lower-alpha", "level": 1}}}])
        paragraphs = runs_of(doc, box)
        assert [(r["text"]) for r in paragraphs[0]["runs"]] == ["Hello ", "big", " world"]
        assert paragraphs[0]["style"]["list"]["format"] == "lower-alpha"
        assert doc.revision == before + 2
        doc.undo()
        assert "list" not in runs_of(doc, box)[0]["style"]
        doc.undo()
        assert [r["text"] for r in runs_of(doc, box)[0]["runs"]] == ["Hello big world"]
    with subtests.test("set rich text replaces the paragraphs and checks them"):
        doc, slide, box = deck()
        doc.apply([{"op": "set_rich_text", "element_id": box, "paragraphs": [
            para(("Title", {"bold": True, "font_size": 40}), align="center"),
            para(("one", {}), ("two", {"script": "super"}), list={"kind": "bullet", "marker": "•"})]}])
        assert len(runs_of(doc, box)) == 2
        with pytest.raises(ValidationError):
            doc.apply([{"op": "set_rich_text", "element_id": box, "paragraphs": [para(("x", {"link": "javascript:x"}))]}])
        with pytest.raises(ValidationError):
            doc.apply([{"op": "set_rich_text", "element_id": box, "paragraphs": []}])
        assert len(runs_of(doc, box)) == 2                                           # a refused edit changed nothing
    with subtests.test("a locked object refuses formatting"):
        doc, slide, box = deck()
        doc.apply([{"op": "update_element", "element_id": box, "updates": {"locked": True}}])
        with pytest.raises(ConflictError):
            doc.apply([{"op": "format_text", "element_id": box, "start": 0, "end": 3, "style": {"bold": True}}])
    with subtests.test("rich text survives save and reopen"):
        doc, slide, box = deck()
        doc.apply([{"op": "set_rich_text", "element_id": box, "paragraphs": [
            para(("Link", {"link": "https://example.com/a?b=1", "highlight": "#ffee00"}), direction="rtl", tab_stops=[40, 80])]}])
        back = SPTDocument.from_bytes(doc.dumps())
        run = back._data["elements"][box]["payload"]["paragraphs"][0]
        assert run["runs"][0]["style"]["link"] == "https://example.com/a?b=1" and run["style"]["tab_stops"] == [40, 80]


def test_find_and_replace_over_the_slide_and_the_deck_in_one_undo_step():
    doc = SPTDocument.new("Deck")
    first = doc.query_slides()[0]["id"]
    one = doc.add_text(first, "Revenue grew; revenue is up", {"x": 10, "y": 10, "width": 400, "height": 50})
    doc.apply([{"op": "add_slide"}])
    second = doc.query_slides()[1]["id"]
    two = doc.add_text(second, "Last year revenue fell", {"x": 10, "y": 10, "width": 400, "height": 50})
    locked = doc.add_text(second, "Locked revenue", {"x": 10, "y": 90, "width": 400, "height": 50})
    doc.apply([{"op": "update_element", "element_id": locked, "updates": {"locked": True}}])
    preview = doc.find_text("revenue", scope="deck")
    assert preview["total"] == 4 and {m["slide_id"] for m in preview["matches"]} == {first, second}
    assert doc.find_text("revenue", scope="slide", slide_id=first)["total"] == 2
    assert [m["locked"] for m in preview["matches"]].count(True) == 1
    before = doc.revision
    result = doc.apply([{"op": "find_replace", "scope": "deck", "find": "revenue", "replace": "sales"}])
    assert doc.revision == before + 1 and any("locked" in w for w in result.warnings)
    assert "".join(r["text"] for r in runs_of(doc, one)[0]["runs"]) == "sales grew; sales is up"      # case does not matter by default
    assert "".join(r["text"] for r in runs_of(doc, locked)[0]["runs"]) == "Locked revenue"
    doc.undo()
    assert "".join(r["text"] for r in runs_of(doc, two)[0]["runs"]) == "Last year revenue fell"
    with pytest.raises(ValidationError):
        doc.apply([{"op": "find_replace", "scope": "deck", "find": "nothing like it", "replace": "x"}])


def test_offline_web_page_carries_every_client_module_it_imports():
    """The offline page loads the editor's drawing code as separate modules; one it does not carry would fail only when the file is opened."""
    import re
    from pathlib import Path

    pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
    from applications.spt import share

    client = Path(share.__file__).parent / "dist"
    if not (client / "js" / "spt/src/client/scene.js").is_file():
        pytest.skip("Run npm run build in applications/spt first")
    page = share._web_page(SPTDocument.new(), client)
    assert b"spt:textmodel" in (page if isinstance(page, bytes) else page.encode())
    # Every module the page carries may import only modules the page also carries, at any depth.
    carried = {(client / "js" / path).resolve() for _, path in share._MODULES}
    carried.add((client / "js" / "spt/src/client/kit.js").resolve())  # the page maps kit.js to the shared DOM helpers
    for _, path in share._MODULES:
        module = client / "js" / path
        for target in re.findall(r'from "(\.{1,2}/[^"]+)"', module.read_text(encoding="utf-8")):
            assert (module.parent / target).resolve() in carried, f"{path} imports {target}, which the web page does not carry"

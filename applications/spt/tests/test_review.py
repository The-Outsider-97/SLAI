"""SPT review boundaries. Native documents, editor transactions and the shared AgentHub are real."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from applications.spt import server
from applications.spt.assistant import Assistant, make_hub
from applications.spt.outline import slides_from_text
from applications.spt.review import Scope, deck_texts, slide_checks
from applications.tools.errors import BadRequest, Conflict, DependencyMissing
from src.utils.spt import SPTDocument

BOX = dict(x=8, y=8, width=170, height=70)


def request(app, **fields):
    data = {"generation": app.generation, "revision": app.document.revision, **fields}
    return SimpleNamespace(json=lambda: data, query=data)


def correct(app, result, *issues, **fields):
    fixes = [dict(id=row["id"], replacement=row["suggestions"][0]) for row in issues]
    return server.correct(app, request(app, report_id=result["report_id"], fixes=fixes, **fields))


class Checker:
    """A narrow provider contract fixture with deterministic offsets, independent of the installed dictionary."""

    def check(self, blocks, **kwargs):
        issues = []
        for key, text, _ in blocks:
            offset = text.find("tset")
            if offset >= 0:
                issues.append(dict(block=key, start=offset, end=offset + 4, text="tset",
                                   message="Check spelling", suggestions=["test"], category="spelling"))
        return SimpleNamespace(issues=issues, providers=["test checker"], reason=None, truncated=False)


def studio(doc, checker=None, **agents):
    def importer(module):
        if module.endswith("shared_memory"):
            return SimpleNamespace(SharedMemory=object)
        if module.startswith("src.agents.") and module.split(".")[-1] in agents:
            return agents[module.split(".")[-1]]
        raise ImportError("Unavailable in this fixture")

    assistant = Assistant(hub=make_hub(importer=importer))
    assistant._proofreader = checker or Checker()
    return server.Studio(doc, assistant=assistant)


def test_scopes_separate_slide_content_and_keep_the_original_slide_number():
    doc = SPTDocument.new("Deck")
    other = doc.add_text(doc.query_slides()[0]["id"], "Outside", BOX)
    sid = doc.add_slide("Inside")
    obj = doc.add_shape(sid, BOX, text="Label", alt_text="Meaning")
    doc.add_text(sid, "Other object", BOX)
    doc.apply([dict(op="update_slide", slide_id=sid, updates={"notes": ["Private"], "hidden": True})])
    single = deck_texts(doc, alt_text=True, scope=Scope.parse(dict(scope="slide", slide=sid)))
    assert [row["text"] for row in single] == ["Inside", "Label", "Meaning", "Other object", "Private"]
    selected = Scope.parse(dict(scope="selection", slide=sid, element_ids=[obj]))
    texts = deck_texts(doc, alt_text=True, scope=selected)
    assert [row["text"] for row in texts] == ["Label", "Meaning"]
    assert all(row["slide_number"] == 2 and row["hidden"] for row in texts)
    with pytest.raises(BadRequest):
        deck_texts(doc, scope=Scope.parse(dict(scope="selection", slide=sid, element_ids=[obj, other])))


@pytest.mark.parametrize("data", [
    {"scope": "typo"}, {"scope": "slide"}, {"scope": "selection", "slide": "s", "element_ids": []},
    {"scope": "selection", "slide": "s", "element_ids": "x"},
    {"scope": "selection", "slide": "s", "element_ids": [False]},
])
def test_bad_target_never_widens_to_deck(data):
    with pytest.raises(BadRequest):
        Scope.parse(data)


def test_slide_checks_are_read_only_scoped_and_actionable():
    doc = SPTDocument.new()
    first = doc.query_slides()[0]["id"]
    item = doc.add_text(first, "Your text", BOX)
    second = doc.add_slide("Plan")
    doc.add_slide("Plan")
    doc.apply([dict(op="update_slide", slide_id=second, updates={"hidden": True})])
    doc.add_chart(second, [dict(name="Visits", values=[3])], BOX, alt_text="chart.png")
    app = studio(doc)
    before = doc.dumps()
    report = server.review_slides(app, request(app))
    assert report["scanned"] == 3
    assert sum("more than once" in f["message"] for f in report["findings"]) == 2
    assert any(f["hidden"] and f["field"] == "alt" for f in report["findings"])
    scoped = slide_checks(doc, Scope("selection", first, frozenset([item])))
    assert [f["field"] for f in scoped["findings"]] == ["text"]
    assert app.assistant.hub.health()["calls"] == 0
    assert doc.dumps() == before


def test_native_corrections_coalesce_by_object_preserve_records_and_undo_together():
    doc = SPTDocument.new("Deck tset")
    sid = doc.query_slides()[0]["id"]
    doc.add_shape(sid, BOX, text="The tset", alt_text="Alt tset")
    doc.add_table(sid, [[dict(text="tset", style="bold"), "tset", 25]], BOX)
    doc.add_chart(sid, [dict(name="A tset", values=[3])], BOX, categories=["tset"], alt_text="Results")
    doc.apply([dict(op="update_slide", slide_id=sid, updates={
        "title": "Title tset", "notes": [dict(text="One tset\nTwo tset", source="keep")],
    })])
    before, revision = doc.slide_details(sid), doc.revision
    app = studio(doc)
    result = server.proofread(app, request(app))
    rows = result["issues"]
    assert len(rows) == 10 and all("_block" not in row for row in rows)
    state = correct(app, result, *rows, slide=sid)
    assert state["revision"] == revision + 1 and state["corrected"] == 10
    assert not state["audit"]["recorded"]  # missing provenance cannot claim success
    assert all("tset" not in row["text"] for row in deck_texts(doc, alt_text=True))
    slide = doc.slide_details(sid)
    assert slide["notes"] == [dict(text="One test\nTwo test", source="keep")]
    assert slide["elements"][1]["payload"]["rows"] == [[dict(text="test", style="bold"), "test", 25]]
    assert slide["elements"][2]["payload"]["series"][0]["values"] == [3]
    assert doc.title == "Deck test"
    doc.undo()
    assert doc.slide_details(sid) == before and doc.title == "Deck tset"
    with pytest.raises(Conflict):
        correct(app, result, *rows)


def test_invalid_or_locked_batch_cannot_apply_a_subset():
    doc = SPTDocument.new("tset")
    sid = doc.query_slides()[0]["id"]
    obj = doc.add_shape(sid, BOX, text="tset", alt_text="tset")
    doc.apply([dict(op="update_element", element_id=obj, updates={"locked": True})])
    app = studio(doc)
    report = server.proofread(app, request(app))
    editable, text, alt = report["issues"]
    assert text["locked"] and alt["locked"]
    revision = doc.revision
    for bad in (text, alt, editable, dict(editable, suggestions=["different"])):
        with pytest.raises(BadRequest):
            correct(app, report, editable, bad)
        assert doc.revision == revision and doc.title == "tset"
    correct(app, report, editable)
    assert doc.title == "test"


def test_reopening_identical_bytes_invalidates_every_proposal():
    doc = SPTDocument.new("tset")
    app = studio(doc)
    first = server.proofread(app, request(app))
    second = server.proofread(app, request(app))
    assert first["report_id"] != second["report_id"]
    assert len(app.proposals) == 2
    app.replace(SPTDocument.from_bytes(doc.dumps()))
    assert not app.proposals and app.document.revision == doc.revision
    for result in (first, second):
        with pytest.raises(Conflict):
            correct(app, result, *result["issues"])
    assert app.document.title == "tset"


def test_edit_during_agent_work_expires_result_without_blocking_editor():
    started, release = Event(), Event()

    class SlowChecker(Checker):
        def check(self, *args, **kwargs):
            started.set()
            assert release.wait(5)
            return super().check(*args, **kwargs)

    doc = SPTDocument.new("tset")
    app = studio(doc, SlowChecker())
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(server.proofread, app, request(app))
        assert started.wait(5)
        try:
            assert app.lock.acquire(timeout=1)
            try:
                doc.add_slide("New")
            finally:
                app.lock.release()
        finally:
            release.set()
        with pytest.raises(Conflict):
            pending.result(timeout=5)
    assert not app.proposals


def test_overlapping_changes_and_mislocated_provider_spans_refused():
    class Overlap(Checker):
        def check(self, *args, **kwargs):
            result = super().check(*args, **kwargs)
            result.issues.append(dict(result.issues[0], start=1, text="set", suggestions=["sit"]))
            return result

    class Misplaced(Checker):
        def check(self, *args, **kwargs):
            result = super().check(*args, **kwargs)
            result.issues[0]["text"] = "else"
            return result

    doc = SPTDocument.new("tset")
    app = studio(doc, Overlap())
    report = server.proofread(app, request(app))
    with pytest.raises(BadRequest, match="overlap"):
        correct(app, report, *report["issues"])
    app = studio(doc, Misplaced())
    with pytest.raises(BadRequest, match="outside"):
        server.proofread(app, request(app))
    assert not app.proposals and doc.title == "tset"


class Scan:
    max_collection_items = 3

    def identify_entities(self, payload):
        assert len(payload) <= self.max_collection_items
        rows = [dict(path="root." + key, preview=value, severity="medium", entity_type="email")
                for key, value in payload.items() if "@" in value]
        return dict(scanned_nodes=len(payload), detected_entities=rows, sensitive_attributes=[])


def privacy_app(detector):
    doc = SPTDocument.new("Team")
    sid = doc.query_slides()[0]["id"]
    doc.add_equation(sid, "equation@example.com", BOX)
    doc.add_table(sid, [["table@example.com", 1]], BOX)
    doc.apply([dict(op="update_slide", slide_id=sid, updates={
        "comments": [{"text": "comment@example.com"}], "source_refs": [{"name": "file@example.com"}],
        "notes": ["Line"] * 9 + ["last@example.com"],
    })])
    return studio(doc, privacy_agent=SimpleNamespace(PrivacyAgent=lambda *_: SimpleNamespace(data_id=detector)))


def test_privacy_batches_preserve_locations_and_never_echo_provider_previews():
    app = privacy_app(Scan())
    report = server.privacy(app, request(app))
    assert report["scanned"] == report["total"] == len(deck_texts(app.document, privacy=True))
    assert not report["truncated"] and "example.com" not in str(report)
    assert {row["field"] for row in report["findings"]} == {"equation", "table", "comment", "notes", "source"}
    assert app.assistant.hub.health()["calls"] == (report["total"] + 2) // 3


def test_incomplete_scan_and_unknown_provider_locations_are_not_clean_results():
    class Partial(Scan):
        def identify_entities(self, payload):
            return dict(scanned_nodes=0, detected_entities=[], sensitive_attributes=[])

    class Invalid(Scan):
        def identify_entities(self, payload):
            return dict(detected_entities=[dict(path="root.k500", entity_type="email")], sensitive_attributes=[])

    app = privacy_app(Partial())
    result = server.privacy(app, request(app))
    assert result["truncated"] and result["scanned"] == 0
    assert app.assistant.hub.health()["operations"][0]["failures"]
    app = privacy_app(Invalid())
    with pytest.raises(BadRequest):
        server.privacy(app, request(app))
    assert app.assistant.hub.health()["operations"][0]["failures"] == 1


def test_direct_language_path_requires_real_provider_and_dutch_needs_writer(monkeypatch):
    app = studio(SPTDocument.new())
    monkeypatch.setattr(app.assistant, "_writer_proofreader", lambda root: None)
    with pytest.raises(DependencyMissing, match="English"):
        server.proofread(app, request(app))
    with pytest.raises(DependencyMissing, match="Dutch"):
        server.proofread(app, request(app, language="nl"))
    assert not app.proposals


def test_import_preserves_notes_on_otherwise_empty_slide_and_rejects_repeated_picks():
    doc = SPTDocument.new()
    sid = doc.query_slides()[0]["id"]
    doc.apply([dict(op="update_slide", slide_id=sid, updates={"notes": ["Keep this"]})])
    app = studio(doc)
    slides, _ = slides_from_text("# One\nA\n# Two\nB", ".md", "Plan")
    outline = dict(id="outline", name="plan.md", sha256="a"*64, slides=slides)
    app.remember(request(app).json(), "reader", outline)
    with pytest.raises(BadRequest):
        server.add_outline(app, request(app, outline_id="outline", slide=sid, picks=[1, 1]))
    result = server.add_outline(app, request(app, outline_id="outline", slide=sid, picks=[1]))
    assert [row["title"] for row in result["slides"]] == ["Title slide", "Two"]
    assert doc.slide_details(sid)["notes"] == ["Keep this"]
    with pytest.raises(Conflict):
        server.add_outline(app, request(app, outline_id="outline", slide=sid, picks=[1]))


def test_outline_retains_long_titles_and_reports_actual_truncation():
    assert slides_from_text(" --- \n\n", ".md", "File") == ([], False)
    title = "A" * 280
    pages, truncated = slides_from_text("# " + title + "\n" + "# More\n" * 60, ".md", "File")
    assert len(pages) == 60 and truncated
    assert pages[0]["notes"][0] == title and len(pages[0]["title"]) == 240


def test_exact_utf16_offsets_include_paragraphs_and_notes_before_the_finding():
    doc = SPTDocument.new()
    sid = doc.query_slides()[0]["id"]
    doc.add_shape(sid, BOX, text="\U0001f331\nA tset")
    notes = ["\U0001f331", {"text": "B\ntset"}]
    doc.apply([dict(op="update_slide", slide_id=sid, updates={"notes": notes})])
    app = studio(doc)
    report = server.proofread(app, request(app))
    assert [(i["field"], i["offset"]) for i in report["issues"]] == [("text", 5), ("notes", 5)]
    assert not server.proofread(app, request(app, ignore=["TSET"]))["issues"]
    assert doc.slide_details(sid)["notes"] == notes


def test_separate_proposals_can_coexist_but_both_expire_after_one_edit():
    doc = SPTDocument.new("tset")
    app = studio(doc)
    older = server.proofread(app, request(app))
    newer = server.proofread(app, request(app))
    correct(app, older, *older["issues"])
    assert not app.proposals
    with pytest.raises(Conflict):
        correct(app, newer, *newer["issues"])


def test_partial_reader_result_is_flagged_and_refusal_cannot_be_applied():
    class Reader:
        status = "partial"

        def perform_task(self, task):
            return {"status": self.status, "payload": {"documents": [{"content": "# Hello\nWorld"}]}}

    reader = Reader()
    app = studio(SPTDocument.new(), reader_agent=SimpleNamespace(ReaderAgent=lambda *_: reader))
    req = request(app)
    req.str_query = lambda *a, **k: "deck.md"
    req.bytes = lambda _: b"# Hello\nWorld"
    outline = server.read_document(app, req)
    assert outline["partial"] and outline["slides"][0]["title"] == "Hello"
    reader.status = "error"
    with pytest.raises(BadRequest):
        server.read_document(app, req)
    assert len(app.proposals) == 1
    assert app.assistant.hub.health()["operations"][0]["failures"] == 1
    app.replace(SPTDocument.new())
    with pytest.raises(Conflict):
        server.add_outline(app, request(app, outline_id=outline["id"], picks=[0]))


def test_provenance_mirror_failure_is_distinct_from_corrupt_ledger(tmp_path):
    class Provenance:
        def audit_ledger(self, path):
            return self

        def verify_audit(self, ledger):
            return {"ok": False}

        def records(self):
            raise AssertionError("Corrupt ledger must not supply history")

        def record_audit_event(self, ledger, **fields):
            self.recorded = fields
            return {"mirrored": False, "mirror_error": "internal details"}

    agent = Provenance()
    app = studio(SPTDocument.new("tset"), provenance_agent=SimpleNamespace(ProvenanceAgent=lambda *_: agent))
    app.assistant.data_dir = tmp_path
    report = server.proofread(app, request(app))
    state = correct(app, report, *report["issues"])
    assert state["audit"]["recorded"] and state["audit"]["mirrored"] is False
    assert "internal details" not in str(state["audit"])
    assert agent.recorded["revision"] == {"before": 1, "after": 2}
    assert "tset" not in str(agent.recorded)
    assert server.history(app, request(app)) == {"intact": False, "records": []}

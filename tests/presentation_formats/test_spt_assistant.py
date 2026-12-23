"""The Assistant's own wiring: what it sends the agents, what it does with their answers, and what changes the deck.

The agents are stood in for here, so these run without SLAI's model packages. Writer's proofreading layer is the real one.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt.assistant import Assistant, writer_present, deck_texts, make_hub
from applications.spt.outline import slides_from_text
from applications.spt.server import make_server
from src.utils.spt import SPTDocument



def test_markdown_outline_keeps_every_sentence():
    long = "The north roof leaks. " + "Water enters where the flashing meets the parapet wall. " * 4
    slides, truncated = slides_from_text(
        f"# Roof\n\nIntro line.\n\n## Findings\n\n- **First** point\n- [Second](http://x) point\n\n{long}\n", ".md", "File"
    )
    assert not truncated
    assert [s["title"] for s in slides] == ["Roof", "Findings"]
    assert slides[1]["lines"] == ["• First point", "• Second point", "The north roof leaks."]
    assert slides[1]["notes"] == ["- [Second](http://x) point", long.strip()]  # a link address is kept; emphasis marks are not


def test_plain_text_headings_and_long_sections_become_several_slides():
    slides, _ = slides_from_text("Annual report\nRevenue grew.\n\nOutlook\n" + "- item\n" * 14, ".txt", "File")
    assert [s["title"] for s in slides] == ["Annual report", "Outlook", "Outlook (2)", "Outlook (3)"]
    assert sum(len(s["lines"]) for s in slides) == 15


class FakeLedger:
    def __init__(self):
        self.rows = []

    def records(self):
        return list(self.rows)


class FakeProvenance:
    def __init__(self, *_):
        self.ledger = FakeLedger()

    def audit_ledger(self, path):
        return self.ledger

    def record_audit_event(self, ledger, *, event_id, kind, actor, subject, revision, payload):
        record = {"ts": 1.0, "event_id": event_id, "kind": kind, "actor": actor, "subject": subject, "revision": revision,
                  "payload": payload}
        ledger.rows.append(record)
        return {"record": record, "mirrored": True}

    def verify_audit(self, ledger):
        return {"ok": True}


class FakeReader:
    def __init__(self, *_):
        self.seen = None

    def perform_task(self, task):
        self.seen = task
        with open(task["files"][0], "rb") as handle:
            return {"status": "ok", "payload": {"documents": [{"content": handle.read().decode()}]}}


class FakePrivacy:
    def __init__(self, *_):
        self.data_id = self

    def identify_entities(self, payload):
        key = next(k for k, v in payload.items() if "@" in v)
        return {
            "detected_entities": [
                {"path": f"root.{key}", "entity_type": "email", "preview": "ja***om", "severity": "high"}
            ],
            "sensitive_attributes": [
                {"path": f"root.{key}", "attribute": "authentication", "evidence_preview": payload[key]}
            ],
        }


def assistant_with_fakes(tmp_path, missing=()):
    classes = {"ReaderAgent": FakeReader, "PrivacyAgent": FakePrivacy, "ProvenanceAgent": FakeProvenance}

    def importer(name):
        if name.split(".")[-1] in missing:
            raise ImportError(f"No module named {name}")
        if name.endswith("shared_memory"):
            return SimpleNamespace(SharedMemory=object)
        if name.endswith(("spell_checker", "nlp_engine", "grammar_processor")):
            raise ImportError("not in this test")
        return SimpleNamespace(**classes)

    return Assistant(tmp_path, make_hub(importer=importer))


@contextmanager
def studio(tmp_path, doc=None, **options):
    """The real server around fake agents, with a signed-in client."""
    import threading

    import requests

    doc = doc or SPTDocument.new()
    server = make_server(doc, token="t", assistant=assistant_with_fakes(tmp_path, **options))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with requests.Session() as client:
            client.get(server.base_url + "/?token=t").raise_for_status()
            client.headers.update({"X-SLAI-Spt": "1"})
            api = server.base_url + "/api/"
            state = client.get(api + "document").json()["data"]
            guard = {k: state[k] for k in ("generation", "revision")}
            yield client, api, guard, state["slide"]["id"], doc
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_a_document_becomes_slides_in_one_undo_step_and_is_recorded(tmp_path):
    with studio(tmp_path) as (client, api, guard, slide, doc):
        read = client.post(
            api + "assistant/outline", params={"name": "C:\\docs\\plan.md"}, data=b"# One\n\nfirst\n\n# Two\n\nsecond\nthird\n"
        ).json()["data"]
        assert read["name"] == "plan.md" and [s["title"] for s in read["slides"]] == ["One", "Two"]
        assert doc.revision == guard["revision"]  # reading changes nothing
        state = client.post(
            api + "assistant/outline/apply",
            json={**guard, "slide": slide, "outline_id": read["id"], "picks": [0, 1]},
        ).json()["data"]
        assert {k: state["audit"][k] for k in ("recorded", "mirrored", "local")} == {"recorded": True, "mirrored": True, "local": "applied"}
        assert [s["title"] for s in state["slides"]] == ["One", "Two"]  # the untouched first slide gave way
        assert state["slide"]["source_refs"][0]["name"] == "plan.md"
        history = client.get(api + "assistant/history").json()["data"]
        assert history["intact"] and history["records"][0]["detail"]["slides"] == 2
        undone = client.post(
            api + "edit", json={"generation": state["generation"], "revision": state["revision"], "action": "undo"}
        ).json()["data"]
        assert [s["id"] for s in undone["slides"]] == [slide]


def test_stale_outline_apply_and_unsupported_files_are_refused(tmp_path):
    with studio(tmp_path) as (client, api, guard, slide, doc):
        refused = client.post(api + "assistant/outline", params={"name": "virus.exe"}, data=b"MZ")
        assert refused.status_code == 400
        read = client.post(api + "assistant/outline", params={"name": "a.txt"}, data=b"hello\n").json()["data"]
        stale = {**guard, "revision": guard["revision"] + 5, "slide": slide, "outline_id": read["id"], "picks": [0]}
        assert client.post(api + "assistant/outline/apply", json=stale).status_code == 409
        wrong = {**guard, "slide": slide, "outline_id": read["id"], "picks": [7]}
        assert client.post(api + "assistant/outline/apply", json=wrong).status_code == 400
        assert doc.revision == guard["revision"]


@pytest.mark.skipif(not writer_present(), reason="needs SLAI Writer's checking layer (applications/slai_writer), which is not in this checkout")
def test_corrections_apply_to_title_text_and_notes_only_as_offered(tmp_path):
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    element = doc.add_text(slide, "We should of met.\nSecond line.", {"x": 10, "y": 10, "width": 400, "height": 100})
    doc.apply([{"op": "update_slide", "slide_id": slide, "updates": {"title": "A  plan", "notes": ["They is ready."]}}])
    assert [t["where"] for t in deck_texts(doc)] == ["title", "text", "notes"]
    with studio(tmp_path, doc) as (client, api, guard, _, doc):
        report = client.post(api + "assistant/proofread", json=guard).json()["data"]
        assert "spelling checker is not available" in report["reason"]
        words = {i["word"]: i for i in report["issues"] if i["suggestions"]}
        assert words, report
        issue = next(i for i in report["issues"] if i["where"] == "Text" and i["suggestions"])
        invented = {**guard, "slide": slide, "report_id": report["report_id"], "fixes": [{"id": issue["id"], "replacement": "anything"}]}
        assert client.post(api + "assistant/proofread/apply", json=invented).status_code == 400
        fixes = [{"id": i["id"], "replacement": i["suggestions"][0]} for i in report["issues"] if i["suggestions"]]
        body = {**guard, "slide": slide, "report_id": report["report_id"], "fixes": fixes}
        state = client.post(api + "assistant/proofread/apply", json=body).json()["data"]
        assert state["corrected"] == len(fixes) and state["revision"] == guard["revision"] + 1
        details = doc.slide_details(slide)
        text = next(e for e in details["elements"] if e["id"] == element)["payload"]["paragraphs"]
        assert "".join(r["text"] for r in text[0]["runs"]) == "We should have met.\nSecond line."
        # The same report cannot be applied to the changed deck.
        again = {**body, "revision": state["revision"]}
        assert client.post(api + "assistant/proofread/apply", json=again).status_code == 409


def test_a_correction_across_styled_runs_keeps_the_styles():
    from applications.spt.assistant import _splice

    runs = [{"text": "We rec", "style": {}}, {"text": "ieve ", "style": {"italic": True}}, {"text": "it", "style": {}}]
    fixed = _splice(runs, 3, 10, "receive")
    assert [r["text"] for r in fixed] == ["We receive", " ", "it"] and fixed[1]["style"] == {"italic": True}


def test_privacy_findings_point_at_the_slide_without_quoting_the_line(tmp_path):
    doc = SPTDocument.new()
    slide = doc.query_slides()[0]["id"]
    doc.apply([{"op": "update_slide", "slide_id": slide, "updates": {"notes": ["Write to jane@example.com, password: x"]}}])
    with studio(tmp_path, doc) as (client, api, guard, _, _doc):
        answer = client.post(api + "assistant/privacy", json=guard)
        found = answer.json()["data"]["findings"]
        assert {f["kind"] for f in found} == {"Email address", "Mentions authentication details"}
        assert all(f["slide_id"] == slide and f["where"] == "Speaker notes" for f in found)
        assert "jane@example.com" not in answer.text


def test_a_missing_agent_says_why_and_leaves_the_editor_working(tmp_path):
    with studio(tmp_path, missing=("privacy_agent",)) as (client, api, guard, slide, _doc):
        refused = client.post(api + "assistant/privacy", json=guard)
        assert refused.status_code == 503
        assert "No module named" in refused.json()["error"]["details"]["reason"]
        assert client.post(api + "edit", json={**guard, "slide": slide, "operations": [{"op": "add_slide"}]}).ok

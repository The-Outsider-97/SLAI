"""The draft journal, draft-aware recovery and the Home lists. Real documents, a real workspace database, the real routes."""
import sqlite3
from types import SimpleNamespace

import pytest

pytest.importorskip("applications.spt", reason="SPT is a separate repository: clone The-Outsider-97/SPT into applications/spt")
from applications.spt import server
from applications.spt.workspace import DRAFT_PER_SESSION, RECENTS_KEPT, Workspace
from applications.tools.errors import BadRequest, Conflict, NotFound
from src.utils.spt import SPTDocument


def req(data=None, query=None, params=None):
    return SimpleNamespace(json=lambda: data or {}, query=query or {}, params=params or {}, str_query=lambda name, default="", max_len=200: (query or {}).get(name, default))


@pytest.fixture
def studio(tmp_path):
    return server.Studio(SPTDocument.new("Draft"), data_dir=tmp_path)


def put(studio, key, seq, base, text="Hello", kind="text", slide=None, ops=None, params=None):
    deck = studio.resolve(params["sid"] if params else None)
    slide = slide or deck.document.query_slides()[0]["id"]
    return server.draft_put(studio, req({"base": base, "kind": kind, "key": key, "seq": seq,
                                         "body": {"slide": slide, "ops": ops if ops is not None else [], "summary": text}}, params=params))


def shape(deck):
    slide = deck.document.query_slides()[0]["id"]
    return slide, deck.document.add_shape(slide, {"x": 10, "y": 10, "width": 100, "height": 40})


# --- the journal ----------------------------------------------------------------------------------------------------------------

def test_a_draft_is_durable_when_acknowledged_and_only_the_newest_is_kept(studio, tmp_path):
    deck = studio.resolve()
    ack = put(studio, "text:a", 1, deck.document.revision, "first")
    assert ack["accepted"] is True
    with sqlite3.connect(tmp_path / "studio.sqlite") as other:                      # a second connection, as after a crash
        assert other.execute("SELECT count(*) FROM drafts WHERE state='pending'").fetchone()[0] == 1
    assert put(studio, "text:a", 3, deck.document.revision, "third")["accepted"] is True
    assert put(studio, "text:a", 2, deck.document.revision, "second")["accepted"] is False      # a late, reordered request
    [row] = server.drafts_list(studio, req())
    assert row["seq"] == 3 and row["summary"] == "third" and row["state"] == "pending"


def test_lifecycle_committed_canceled_and_a_late_close_never_closes_a_newer_draft(studio):
    deck = studio.resolve()
    put(studio, "text:a", 5, deck.document.revision)
    server.draft_close(studio, req({"key": "text:a", "state": "committed", "seq": 4}))        # about an older draft
    assert len(server.drafts_list(studio, req())) == 1
    server.draft_close(studio, req({"key": "text:a", "state": "committed", "seq": 5}))
    assert server.drafts_list(studio, req()) == []
    put(studio, "text:b", 1, deck.document.revision)
    server.draft_close(studio, req({"key": "text:b", "state": "canceled"}))
    assert server.drafts_list(studio, req()) == []
    with pytest.raises(BadRequest):
        server.draft_close(studio, req({"key": "text:b", "state": "pending"}))


def test_the_journal_is_bounded(studio):
    deck = studio.resolve()
    for i in range(DRAFT_PER_SESSION):
        put(studio, f"text:{i}", 1, deck.document.revision)
    with pytest.raises(BadRequest, match="Too many"):
        put(studio, "text:extra", 1, deck.document.revision)
    assert put(studio, "text:0", 2, deck.document.revision)["accepted"] is True              # an existing target is still updated
    big = {"slide": "s", "ops": [], "summary": "x"}
    with pytest.raises(BadRequest):
        server.draft_put(studio, req({"base": 1, "kind": "bogus", "key": "k", "seq": 1, "body": big}))
    with pytest.raises(BadRequest):
        server.draft_put(studio, req({"base": 1, "kind": "text", "key": "k", "seq": 1, "body": {**big, "ops": ["not an op"]}}))


def test_a_damaged_row_is_reported_and_never_offered_or_applied(studio, tmp_path):
    deck = studio.resolve()
    put(studio, "text:a", 1, deck.document.revision)
    with sqlite3.connect(tmp_path / "studio.sqlite") as db:
        db.execute("UPDATE drafts SET body=replace(body,'Hello','HELLO')")
    [row] = server.drafts_list(studio, req())
    assert row == {**row, "damaged": True} and "summary" not in row
    with pytest.raises(BadRequest, match="damaged"):
        server.draft_restore(studio, req({"generation": deck.generation, "revision": deck.document.revision, "key": "text:a"}))


def test_nothing_is_kept_while_recovery_is_off(tmp_path):
    studio = server.Studio(SPTDocument.new("Off"), data_dir=tmp_path)
    deck = studio.resolve()
    server.preferences(studio, req({"enabled": False}))
    assert put(studio, "text:a", 1, deck.document.revision) == {"accepted": False, "reason": "disabled"}
    assert server.drafts_list(studio, req()) == []
    assert server.home(studio, req())["recovered"] == []


# --- restoring ----------------------------------------------------------------------------------------------------------------------

def finishing_ops(deck, element, text):
    return [{"op": "set_text", "element_id": element, "text": text}]


def test_restoring_applies_one_edit_that_one_undo_takes_back_and_repeating_is_harmless(studio):
    deck = studio.resolve()
    slide, element = shape(deck)
    revision = deck.document.revision
    put(studio, f"text:{element}", 1, revision, "Words typed before the crash", slide=slide, ops=finishing_ops(deck, element, "Words typed before the crash"))
    guard = {"generation": deck.generation, "revision": revision, "key": f"text:{element}"}
    first = server.draft_restore(studio, req(guard))
    assert first["applied"] is True
    assert deck.document.revision == revision + 1                                        # one transaction
    assert "Words typed before the crash" in str(deck.document.slide_details(slide)["elements"])
    assert server.drafts_list(studio, req()) == []                                         # closed: committed
    again = server.draft_restore(studio, req({**guard, "revision": deck.document.revision}))
    assert again == {"applied": False, "reason": "closed"} and deck.document.revision == revision + 1
    deck.document.undo()
    assert "Words typed before the crash" not in str(deck.document.slide_details(slide)["elements"])


def test_a_draft_is_never_applied_over_a_presentation_that_moved_on_without_being_told_to(studio):
    deck = studio.resolve()
    slide, element = shape(deck)
    put(studio, f"text:{element}", 1, deck.document.revision, "old", slide=slide, ops=finishing_ops(deck, element, "from the draft"))
    deck.document.apply([{"op": "set_text", "element_id": element, "text": "newer work"}])      # the file moved on
    guard = {"generation": deck.generation, "revision": deck.document.revision, "key": f"text:{element}"}
    with pytest.raises(Conflict, match="changed after"):
        server.draft_restore(studio, req(guard))
    assert "newer work" in str(deck.document.slide_details(slide)["elements"])
    assert len(server.drafts_list(studio, req())) == 1                                      # still waiting for a decision
    server.draft_restore(studio, req({**guard, "force": True}))
    assert "from the draft" in str(deck.document.slide_details(slide)["elements"])


def test_a_draft_for_something_that_no_longer_exists_fails_and_stays_for_a_decision(studio):
    deck = studio.resolve()
    slide, element = shape(deck)
    put(studio, f"text:{element}", 1, deck.document.revision, "x", slide=slide, ops=finishing_ops(deck, element, "gone"))
    deck.document.apply([{"op": "remove_element", "element_id": element}])
    with pytest.raises(Exception):
        server.draft_restore(studio, req({"generation": deck.generation, "revision": deck.document.revision, "key": f"text:{element}", "force": True}))
    assert len(server.drafts_list(studio, req())) == 1


def test_drafts_never_leak_between_presentations(studio):
    first = studio.resolve()
    other = studio.create(SPTDocument.new("Other"))
    put(studio, "text:a", 1, first.document.revision, "belongs to the first", params={"sid": first.generation})
    assert server.drafts_list(studio, req(params={"sid": other.generation})) == []
    gone = server.draft_restore(studio, req({"generation": other.generation, "revision": other.document.revision, "key": "text:a"}, params={"sid": other.generation}))
    assert gone == {"applied": False, "reason": "closed"}
    assert len(server.drafts_list(studio, req(params={"sid": first.generation}))) == 1
    home = server.home(studio, req(params={"sid": other.generation}))
    assert [d["session"] for d in home["recovered"] if d["kind"] == "draft"] == [first.generation]


def test_drafts_follow_their_presentation_through_a_restart_and_a_recovered_session(tmp_path):
    Workspace(tmp_path).prefs.update({"restore": True})
    studio = server.Studio(SPTDocument.new("Restart"), data_dir=tmp_path)
    deck = studio.resolve()
    deck.autosave.flush(deck.generation, True)                                              # a recovery copy exists
    put(studio, "text:a", 1, deck.document.revision, "survives a restart")
    again = server.Studio(SPTDocument.new(), data_dir=tmp_path)                             # the process was killed and started again
    revived = next(iter(again.sessions.values()))
    assert revived.document.title == "Restart" and revived.generation != deck.generation
    [row] = server.drafts_list(again, req())
    assert row["summary"] == "survives a restart" and row["session"] == revived.generation


def test_recovering_a_closed_session_carries_its_drafts_to_the_new_tab(tmp_path):
    doc = SPTDocument.new("Closed")
    slide = doc.query_slides()[0]["id"]
    element = doc.add_shape(slide, {"x": 10, "y": 10, "width": 100, "height": 40})
    studio = server.Studio(doc, data_dir=tmp_path)
    deck = studio.resolve()
    spare = studio.create(SPTDocument.new("Spare"))
    revision = deck.document.revision
    put(studio, f"text:{element}", 1, revision, "typed", slide=slide, ops=finishing_ops(deck, element, "typed"), params={"sid": deck.generation})
    studio.close_tabs([{"generation": deck.generation, "revision": revision}], discard=False)       # the tab closes; the draft waits
    [item] = [d for d in server.home(studio, req())["recovered"] if d["kind"] == "draft"]
    assert item["open"] is False and item["title"] == "Closed"
    recovered = server.recovery(studio, req({"generation": spare.generation, "revision": spare.document.revision, "session": item["session"],
                                             "action": "manual"}, params={"sid": spare.generation}))
    [row] = server.drafts_list(studio, req(params={"sid": recovered["generation"]}))
    assert row["summary"] == "typed" and row["session"] == recovered["generation"]
    done = server.draft_restore(studio, req({"generation": recovered["generation"], "revision": recovered["revision"], "key": row["key"]}, params={"sid": recovered["generation"]}))
    assert done["applied"] is True


# --- Home -------------------------------------------------------------------------------------------------------------------------------

def test_latest_lists_one_entry_per_document_even_when_opened_twice(studio):
    raw = SPTDocument.new("Same document").dumps()
    for _ in range(2):
        studio.create(SPTDocument.from_bytes(raw))
    titles = [r["title"] for r in server.home(studio, req())["latest"]]
    assert titles.count("Same document") == 1


def test_favorites_pin_unpin_sort_and_outlive_pruned_history(studio):
    store = studio.store
    decks = [studio.create(SPTDocument.new(name)) for name in ("Zebra", "Apple", "Mango")]
    for deck in decks:
        server.home_favorite(studio, req({"document": deck.document.document_id, "pin": True}))
    names = lambda sort: [f["title"] for f in server.home(studio, req(query={"sort": sort}))["favorites"]]
    assert names("manual") == ["Zebra", "Apple", "Mango"] and names("name") == ["Apple", "Mango", "Zebra"]
    server.home_favorite(studio, req({"document": decks[2].document.document_id, "pin": True, "position": 0}))
    assert names("manual")[0] == "Mango"
    for i in range(RECENTS_KEPT + 5):                                                      # history is pruned...
        store.touch_recent(f"filler-{i}", f"Filler {i}", "f.spt")
    assert len(store.recents()) == RECENTS_KEPT
    assert sorted(names("name")) == ["Apple", "Mango", "Zebra"]                            # ...favourites are not
    server.home_clear(studio, req())
    assert server.home(studio, req())["latest"] == [] and len(names("name")) == 3
    server.home_favorite(studio, req({"document": decks[0].document.document_id, "pin": False}))
    assert "Zebra" not in names("name")


def test_availability_says_what_opening_an_entry_will_do(studio):
    deck = studio.create(SPTDocument.new("Kept"))
    document = deck.document.document_id
    entry = lambda: next(r for r in server.home(studio, req())["latest"] if r["document"] == document)
    assert entry()["availability"] == "open" and entry()["session"] == deck.generation
    assert server.home_open(studio, req({"document": document})) == {"select": deck.generation}
    studio.close_tabs([{"generation": deck.generation, "revision": deck.document.revision}], discard=False)
    assert entry()["availability"] == "recovery"
    opened = server.home_open(studio, req({"document": document}))
    assert opened["state"]["title"] == "Kept"
    studio.store.discard(entry()["session"]) if entry()["availability"] == "recovery" else None
    studio.close_tabs([{"generation": opened["state"]["generation"], "revision": opened["state"]["revision"]}], discard=True)
    with sqlite3.connect(studio.store.path) as db:
        db.execute("DELETE FROM snapshots")
    assert entry()["availability"] == "missing"
    with pytest.raises(NotFound, match="Open its file again"):
        server.home_open(studio, req({"document": document}))


def test_recovered_lists_unsaved_work_with_a_preview_and_a_comparison(studio):
    deck = studio.create(SPTDocument.new("Compare me"))
    slide, element = shape(deck)
    deck.autosave.flush(deck.generation, True)                                               # "manual": the last saved version
    deck.document.add_slide("Added after the save")
    deck.autosave.flush(deck.generation, False) if False else deck.autosave.store.record(deck.generation, deck.document.snapshot(), deck.document.snapshot().dumps(), False, 5)
    session = deck.generation
    studio.sessions.pop(session)                                                              # the tab is gone without being closed: a crash
    studio.store.protected.discard(session)
    studio.active = next(iter(studio.sessions))
    [item] = [r for r in server.home(studio, req())["recovered"] if r["kind"] == "snapshot"]
    assert item["title"] == "Compare me" and item["session"] == session
    preview = server.recovery_preview(studio, req(query={"session": session}))
    assert preview["title"] == "Compare me" and preview["svg"].lstrip().startswith("<svg") and preview["slides"] == 2
    comparison = server.recovery_compare(studio, req(query={"session": session}))
    assert comparison["against"] == "the last file save" and comparison["changes"]["added"] == ["Added after the save"]

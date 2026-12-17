"""Integration boundaries for sessions, journal protection, parallel work and the shared clipboard."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from applications.spt import server
from applications.spt.workspace import Workspace
from applications.tools.errors import BadRequest, Conflict
from src.utils.spt import SPTDocument

BOX = dict(x=90, y=12, width=120, height=50)
GUIDE = dict(id="line", name="Caption", color="#209971", axis="y", position=62.25,
             scope="deck", snap=True, locked=False, visible=True)
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="64" height="32"><rect width="12" height="12"/></svg>'


def version(deck):
    return dict(generation=deck.generation, revision=deck.document.revision)


def req(deck, **changes):
    data = {**version(deck), **changes}
    return SimpleNamespace(params={"sid": deck.generation}, query=data, json=lambda: data)


def first(deck):
    return deck.document.query_slides()[0]["id"]


def edit(app, deck, *ops):
    return server.edit(app, req(deck, slide=first(deck), operations=list(ops)))


def two(tmp_path):
    desk = server.Studio(SPTDocument.new("One"), data_dir=tmp_path)
    one = desk.resolve()
    two = desk.create(SPTDocument.new("Two"))
    return desk, one, two


def test_independent_edits_undo_and_concurrent_save(tmp_path):
    app, a, b = two(tmp_path)
    edit(app, a, dict(op="set_guides", guides=[GUIDE]))
    edit(app, b, dict(op="add_slide", title="Other"))
    before = b.document.dumps()
    server.edit(app, req(a, action="undo"))
    assert not a.document.guides and before == b.document.dumps()
    server.edit(app, req(a, action="redo"))
    assert a.document.guides and not b.document.guides and app.active == b.generation
    with ThreadPoolExecutor(2) as pool:
        copies = list(pool.map(lambda d: server.checkpoint(app, req(d)).body, (a, b)))
    assert copies == [a.document.dumps(), b.document.dumps()]
    for d in (a, b):
        server.saved(app, req(d))
        assert not d.dirty and d.autosave.stamp and not d.autosave.error
        assert app.store.recover(d.generation, True).dumps() == d.document.dumps()
    assert a.autosave is not b.autosave and a.autosave.store is b.autosave.store
    assert a.autosave.timer is not b.autosave.timer


def test_scope_and_revision_are_both_required(tmp_path):
    app, a, b = two(tmp_path)
    with pytest.raises(Conflict):
        server.edit(app, req(a, generation=b.generation, operations=[dict(op="add_slide")]))
    with pytest.raises(Conflict):
        server.edit(app, req(a, revision=0, operations=[dict(op="add_slide")]))
    with pytest.raises(Conflict):
        server.edit(app, SimpleNamespace(params={}, json=lambda: version(a)))
    with pytest.raises(BadRequest):
        server.recovery(app, req(a, action="discard", session=b.generation))
    with pytest.raises(Conflict):
        server.saved(app, req(a))
    assert a.document.revision == b.document.revision == 1


def test_agent_completes_in_origin_after_switch_and_rejects_stale_or_foreign(tmp_path):
    started, resume = Event(), Event()

    class DelayedReader:
        def read_document(self, name, data):
            started.set()
            assert resume.wait(5)
            return {"id": "proposal", "name": name, "slides": [{"title": "Plan", "lines": [], "notes": []}]}

    app = server.Studio(SPTDocument.new("Source"), data_dir=tmp_path, assistant=DelayedReader())
    a = app.resolve()
    request = req(a)
    request.str_query = lambda *args, **kw: "outline.md"
    request.bytes = lambda _: b"# Plan"
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(server.read_document, app, request)
        assert started.wait(5)
        b = app.create(SPTDocument.new("Other"))
        resume.set()
        report = job.result(timeout=5)
    assert app.active == b.generation and not b.proposals
    assert a.proposal({**version(a), "id": report["id"]}, "reader", "id")["name"] == "outline.md"
    for deck in (b, a):
        if deck is a:
            edit(app, a, dict(op="add_slide"))
        with pytest.raises(Conflict):
            server.add_outline(app, req(deck, outline_id=report["id"], picks=[0], slide=first(deck)))


def test_closed_session_cannot_receive_an_agent_result(tmp_path):
    app, a, b = two(tmp_path)
    guard = version(a)
    app.close_tabs([guard])
    with pytest.raises(Conflict):
        a.remember(guard, "reader", {"id": "late"})
    with pytest.raises(Conflict):
        app.resolve(a.generation)
    assert app.active == b.generation


def test_show_preview_and_media_unchanged_when_another_tab_edited(tmp_path):
    app, a, b = two(tmp_path)
    asset = app.store.register("a.svg", SVG)
    app.store.insert(a.document, first(a), [asset])
    opened = server.start_show(app, req(a, slide=first(a)))
    edit(app, b, dict(op="rename_presentation", title="Unrelated"))
    assert server.frame(app, req(a, view="presenter"))["show_id"] == opened["show_id"]
    assert server.frame(app, req(b)) == {"idle": True}
    with pytest.raises(Conflict):
        server.control(app, req(b, action="stop", show_id=opened["show_id"], sequence=opened["sequence"]))
    with pytest.raises(Conflict):
        app.close_tabs([version(a)], True)
    image = req(b)
    image.params["asset_id"] = asset
    with pytest.raises(BadRequest):
        server.image(app, image)
    image.params["sid"] = a.generation
    assert server.image(app, image).body
    for _ in range(2):
        server.copy(app, req(a, slide=first(a), element_ids="all"))
        server.paste(app, req(b, slide=first(b)))
    assert b.document.inspect()["assets"] == 1 and b.document.inspect()["objects"] == 2
    assert SPTDocument.from_bytes(b.document.dumps()).visual_asset(asset)[1]


def test_batch_closure_prechecks_every_revision_and_reopens_saved_copy(tmp_path):
    app, a, b = two(tmp_path)
    old = version(b)
    edit(app, b, dict(op="set_guides", guides=[GUIDE]))
    with pytest.raises(Conflict):
        app.close_tabs([version(a), old], True)
    with pytest.raises(Conflict):
        app.close_tabs([version(a), version(b)])
    assert len(app.sessions) == 2
    server.checkpoint(app, req(b))
    server.saved(app, req(b))
    edit(app, b, dict(op="set_guides", guides=[]))
    app.close_tabs([version(b)], True)
    assert app.active == a.generation
    reopened = server.layout(app, req(a, action="reopen"))
    assert reopened["guides"] == [GUIDE] and reopened["generation"] != b.generation
    app.close_tabs([version(d) for d in app.sessions.values()])
    assert len(app.sessions) == 1 and app.document.title == "Untitled"


def test_workspace_restores_order_view_active_dirty_and_guides_without_authority(tmp_path):
    app, a, b = two(tmp_path)
    app.store.prefs.update({"restore": True})
    app.settings["restore"] = True
    edit(app, a, dict(op="set_guides", guides=[GUIDE]), dict(op="add_slide"))
    for d in [a, b]:
        app.pin(d)
    s = a.document.query_slides()[1]["id"]
    app.update_layout({"generation": a.generation, "active": a.generation, "order": [b.generation, a.generation],
                       "view": {"slide": s, "selection": [], "time": 1.25, "zoom": 175, "left": 9, "top": 11,
                                "timeline": True, "path": "never restore authority"}})
    fresh = server.Studio(SPTDocument.new(), data_dir=tmp_path)
    assert [t["title"] for t in fresh.listing()["tabs"]] == ["Two", "One"]
    d = fresh.resolve()
    assert d.document.guides == [GUIDE] and d.dirty and d.view["slide"] == s
    assert d.view["zoom"] == 175 and d.view["time"] == 1.25 and d.view["top"] == 11 and "path" not in d.view
    assert d.autosave.path is None and d.generation != a.generation
    assert not fresh.warnings and not next(iter(fresh.sessions.values())).dirty
    assert {row["session"] for row in fresh.store.history()} == set(fresh.sessions)
    for deck in list(fresh.sessions.values()) + list(app.sessions.values()):
        if deck.autosave.timer:
            deck.autosave.timer.cancel()


def test_stale_bad_and_duplicate_entries_are_not_trusted(tmp_path):
    store = Workspace(tmp_path)
    store.prefs.update({"restore": True})
    doc = SPTDocument.new("Recovered")
    store.record("a", doc, doc.dumps(), False, 2)
    row = dict(generation="a", name="Recovered.spt", revision=22, view={})
    store.layout({"tabs": [row, row, {**row, "generation": "missing"}, None]})
    app = server.Studio(SPTDocument.new(), data_dir=tmp_path)
    assert len(app.sessions) == 1 and app.document.title == "Recovered" and len(app.warnings) >= 2
    assert app.dirty and app.autosave.timer is None


def test_retention_and_stale_view_protection(tmp_path):
    app, a, b = two(tmp_path)
    for i in range(13):
        app.create(SPTDocument.new("Open " + str(i)))
    for deck in app.sessions.values():
        app.pin(deck)
    for i in range(14):
        app.store.record(str(i), a.document, a.document.dumps(), False, 1)
    assert len(app.store.history()) == 25
    assert all(app.store.recover(sid, True) for sid in app.sessions)
    with pytest.raises(Conflict):
        app.update_layout({"generation": a.generation, "order": [a.generation, b.generation]})
    assert app.active != a.generation

@pytest.mark.parametrize("changed", [False, True])
def test_launch_keeps_external_edits_and_recovered_work_independent(tmp_path, changed):
    store = Workspace(tmp_path)
    store.prefs.update({"restore": True})
    path = tmp_path / "Plan.spt"
    SPTDocument.new("Plan").save(path)
    app = server.Studio(SPTDocument.open(path, mode="write"), data_dir=tmp_path)
    a = app.resolve()
    edit(app, a, dict(op="add_slide", title="Draft"))
    a.autosave.timer.cancel()
    a.autosave.flush(a.generation)
    app.persist()
    if changed:
        newer = SPTDocument.open(path, mode="write")
        newer.add_slide("External")
        path.write_bytes(newer.dumps())
    before = path.read_bytes()
    restored = server.Studio(SPTDocument.open(path, mode="write"), data_dir=tmp_path, write_file=True)
    assert len(restored.sessions) == 1 + changed
    recovered = next(iter(restored.sessions.values()))
    assert recovered.document.query_slides()[1]["title"] == "Draft"
    assert recovered.autosave.path is None and recovered.dirty
    assert path.read_bytes() == before and restored.warnings
    if changed:
        assert restored.document.query_slides()[1]["title"] == "External"
        assert restored.autosave.path == path and not restored.dirty


def test_clean_relaunch_restores_only_once_and_reveal_uses_launch_path(tmp_path, monkeypatch):
    Workspace(tmp_path).prefs.update({"restore": True})
    path = tmp_path / "Plan.spt"
    SPTDocument.new("Plan").save(path)
    old = server.Studio(SPTDocument.open(path, mode="write"), data_dir=tmp_path)
    app = server.Studio(SPTDocument.open(path, mode="write"), data_dir=tmp_path, write_file=True)
    assert len(app.sessions) == 1 and not app.dirty and app.autosave.path == path
    assert len(app.store.history()) == 1 and app.generation != old.generation
    opened = []
    monkeypatch.setattr(server.os, "startfile", opened.append, raising=False)
    server.reveal(app, req(app, path="foreign"))
    assert opened == [str(path.parent)]
    server.checkpoint(app, req(app, detached=True))
    with pytest.raises(Conflict):
        server.saved(app, req(app))
    server.saved(app, req(app, detached=True, name="Elsewhere.spt"))
    with pytest.raises(BadRequest):
        server.reveal(app, req(app))
    assert not app.summary()["canReveal"] and app.autosave.path is None


def test_repeated_upload_refocuses_existing_draft_and_concurrent_open_is_atomic(tmp_path):
    app, a, b = two(tmp_path)
    raw = SPTDocument.new("Shared").dumps()

    def upload(deck):
        request = req(deck, name="Shared.spt")
        request.bytes = lambda _: raw
        return server.open_file(app, request)

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(upload, [a, b]))
    assert len(app.sessions) == 3 and results[0]["generation"] == results[1]["generation"]
    shared = app.resolve()
    edit(app, shared, dict(op="set_guides", guides=[GUIDE]))
    assert upload(a)["guides"] == [GUIDE] and app.active == shared.generation
    assert len(app.sessions) == 3
    shared.autosave.timer.cancel()
    raw = SPTDocument.new("Unrelated").dumps()
    assert upload(a)["generation"] != shared.generation and len(app.sessions) == 4

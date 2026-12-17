"""Template library: stale previews, simultaneous saves, and a search that never loads a template it does not need."""
import json
import threading
from types import SimpleNamespace

import pytest

from applications.spt import server
from applications.spt.templates import Library, identity
from applications.spt.workspace import Workspace
from applications.tools.errors import Conflict
from src.utils.presentation_formats.spt_template_library import builtin
from src.utils.spt import SPTDocument


def req(deck, **changes):
    data = {"generation": deck.generation, "revision": deck.document.revision, **changes}
    return SimpleNamespace(params={}, query=data, json=lambda: data)


def desk(tmp_path):
    studio = server.Studio(SPTDocument.new("One"), data_dir=tmp_path)
    return studio, studio.resolve()


def mine(lib, name="Garden"):
    return lib.save(builtin("organic-earth"), name=name)


# ---------------------------------------------------------------- F13: a preview is bound to the template it showed
def test_apply_refuses_a_template_that_changed_after_its_preview(tmp_path):
    studio, deck = desk(tmp_path)
    saved = mine(studio.library)
    preview = server.template_apply(deck, req(deck, template=saved["id"], scope="all", preview=True))
    shown = preview["template"]
    assert shown["version"] == 1 and shown["digest"] == identity(studio.library.get(saved["id"]))["digest"]
    studio.library.save({**studio.library.get(saved["id"]), "description": "changed elsewhere"})          # another window saves
    before = deck.document.revision
    with pytest.raises(Conflict) as refused:
        server.template_apply(deck, req(deck, template=saved["id"], scope="all", template_digest=shown["digest"]))
    assert refused.value.details["template"]["version"] == 2
    assert deck.document.revision == before                                  # nothing was applied
    fresh = server.template_apply(deck, req(deck, template=saved["id"], scope="all", preview=True))["template"]
    assert fresh["version"] == 2 and fresh["digest"] != shown["digest"]
    done = server.template_apply(deck, req(deck, template=saved["id"], scope="all", template_digest=fresh["digest"]))
    assert deck.document.revision > before                                   # the version that was shown again does apply


def test_apply_after_the_deck_itself_moved_on_is_refused(tmp_path):
    studio, deck = desk(tmp_path)
    shown = server.template_apply(deck, req(deck, template="corporate-azure", scope="all", preview=True))
    stale = req(deck, template="corporate-azure", scope="all", template_digest=shown["template"]["digest"])
    deck.document.add_text(deck.document.query_slides()[0]["id"], "typed meanwhile", {"x": 40, "y": 40, "width": 200, "height": 40})
    with pytest.raises(Conflict):
        server.template_apply(deck, SimpleNamespace(params={}, query=stale.query, json=lambda: stale.query))


# ---------------------------------------------------------------- F14: one writer wins, the others get a conflict
def test_a_save_from_an_old_version_is_refused_and_changes_nothing(tmp_path):
    lib = Library(Workspace(tmp_path))
    saved = mine(lib)
    first = lib.save({**saved, "description": "mine"}, expected_version=1)
    assert first["version"] == 2
    with pytest.raises(Conflict) as refused:
        lib.save({**saved, "description": "theirs"}, expected_version=1)
    assert refused.value.details == {"current_version": 2, "expected_version": 1, "deleted": False}
    kept = lib.get(saved["id"])
    assert kept["description"] == "mine" and kept["version"] == 2
    assert [c["version"] for c in lib.cards()] and lib.cards(query="garden")[0]["version"] == 2     # the card agrees


def test_saving_a_template_that_was_deleted_meanwhile_is_a_conflict_not_a_resurrection(tmp_path):
    lib = Library(Workspace(tmp_path))
    saved = mine(lib)
    lib.manage({"action": "delete", "id": saved["id"]})
    with pytest.raises(Conflict) as refused:
        lib.save(saved, expected_version=1)
    assert refused.value.details["deleted"] is True
    assert lib.cards(query="garden") == []


def test_simultaneous_saves_have_exactly_one_winner(tmp_path):
    lib = Library(Workspace(tmp_path))
    saved = mine(lib)
    gate, results = threading.Barrier(8), []

    def writer(n):
        gate.wait()
        try:
            results.append(("ok", lib.save({**saved, "description": f"writer {n}"}, expected_version=1)["version"]))
        except Conflict:
            results.append(("conflict", None))

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(r[0] for r in results) == ["conflict"] * 7 + ["ok"]
    assert lib.get(saved["id"])["version"] == 2


def test_a_rename_and_a_save_do_not_lose_each_other(tmp_path):
    lib = Library(Workspace(tmp_path))
    saved = mine(lib)
    lib.manage({"action": "rename", "id": saved["id"], "name": "Allotment"})
    after = lib.save({**lib.get(saved["id"]), "description": "beans"}, expected_version=1)
    assert (after["name"], after["description"], after["version"]) == ("Allotment", "beans", 2)
    assert [c["name"] for c in lib.cards(query="allot")] == ["Allotment"]


def test_two_new_templates_with_one_name_get_two_ids(tmp_path):
    lib = Library(Workspace(tmp_path))
    ids = {lib.save(builtin("organic-earth"), name="Same")["id"] for _ in range(3)}
    assert len(ids) == 3


def test_saving_the_template_being_edited_conflicts_when_another_window_saved_first(tmp_path):
    studio, deck = desk(tmp_path)
    saved = mine(studio.library)
    editing = studio.create(SPTDocument.template_deck(studio.library.get(saved["id"])))
    studio.library.save({**studio.library.get(saved["id"]), "description": "other window"}, expected_version=1)
    with pytest.raises(Conflict):
        server.template_save(editing, req(editing, name="Garden"))
    assert studio.library.get(saved["id"])["description"] == "other window"          # theirs is untouched
    copy = server.template_save(editing, req(editing, name="Garden mine", as_new=True))        # keeping mine as a copy works
    assert copy["template"]["id"] != saved["id"]
    assert studio.library.get(saved["id"])["version"] == 2


# ---------------------------------------------------------------- F10: search and paging read cards, not templates
def test_search_and_paging_read_only_the_card_column(tmp_path):
    store = Workspace(tmp_path)
    lib = Library(store)
    names = [f"Deck {n:02d}" for n in range(12)]
    for name in names:
        lib.save(builtin("corporate-azure"), name=name)
    bodies = []
    real = store.template
    store.template = lambda key: bodies.append(key) or real(key)               # a body read by id would show here
    full = [c["name"] for c in lib.cards(query="deck")]
    page = lib.cards(query="deck", limit=5, offset=5)
    assert [c["name"] for c in page] == full[5:10] and len(page) == 5
    assert lib.cards(query="deck 03")[0]["name"] == "Deck 03"
    assert bodies == []
    with store.db() as db:
        sizes = db.execute("SELECT length(meta) AS m, length(body) AS b FROM templates").fetchall()
    assert all(0 < row["m"] < row["b"] / 4 for row in sizes)                  # a card is a small part of the template


def test_templates_saved_before_the_card_column_existed_are_listed_and_filled_in_once(tmp_path):
    store = Workspace(tmp_path)
    lib = Library(store)
    saved = mine(lib)
    with store.db() as db:
        db.execute("UPDATE templates SET meta=NULL")                           # as the database was before this change
    assert [c["id"] for c in lib.cards(query="garden")] == [saved["id"]]
    with store.db() as db:
        assert db.execute("SELECT count(*) FROM templates WHERE meta IS NULL").fetchone()[0] == 0
        assert json.loads(db.execute("SELECT meta FROM templates").fetchone()["meta"])["id"] == saved["id"]


def test_the_templates_route_pages(tmp_path):
    studio, deck = desk(tmp_path)
    for n in range(4):
        studio.library.save(builtin("corporate-azure"), name=f"Mine {n}")
    everything = server.template_list(deck, req(deck))["templates"]
    page = server.template_list(deck, req(deck, limit="3", offset="2"))["templates"]
    assert [c["id"] for c in page] == [c["id"] for c in everything][2:5]
    with pytest.raises(Exception):
        server.template_list(deck, req(deck, limit="x"))

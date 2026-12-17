"""Seeded random edit sequences against the invariants every edit must keep.

Each run applies a few hundred operations drawn from the whole vocabulary an author can reach (text, shapes, groups, layers, sections,
slides, charts and tables bound to datasets, templates, effects, keyframes, links and interactions, clipboard), some of them
deliberately wrong. After every step:

* a refused edit changed nothing (same content, same revision, same undo history): no partial commits;
* an accepted edit moved the revision by exactly one and leaves a document that validates, saves, reopens and saves to the same bytes;
* undo returns the content that was there before the edit and redo returns the content after it;
* every reference (links, sections, bindings, groups, effect targets) resolves, which validation checks and this test re-checks directly;
* playing the show never changes what was authored.

The seeds are fixed, so a failure is a reproducible test case: the failure message names the seed and the step.
"""
from __future__ import annotations

import random
from copy import deepcopy
from uuid import uuid4

import pytest

from src.utils.presentation_formats.spt_template_library import builtin
from src.utils.presentation_formats.utils.spt_errors import SPTError
from src.utils.spt import SPTDocument

BOX = {"x": 40, "y": 40, "width": 300, "height": 120}
COLS = [{"key": "region", "name": "Region", "type": "text"}, {"key": "revenue", "name": "Revenue", "type": "number"}]
STEPS = 120
SEEDS = list(range(8))


def uid():
    return str(uuid4())


def content(doc):
    """What the document says, apart from its revision counter (undo creates a new revision with old content)."""
    data = deepcopy(doc._data)
    data.pop("revision", None)
    return data, sorted(doc._assets)


class Fuzz:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.doc = SPTDocument.new(f"Invariants {seed}")
        self.clip = None
        self.datasets = []

    # ------------------------------------------------------------------------------------------ picking things that exist (or nearly)
    def slide(self):
        return self.rng.choice(self.doc._data["slide_order"])

    def element(self, kinds=None):
        pool = [e for e in self.doc._data["elements"].values() if not kinds or e["kind"] in kinds]
        return self.rng.choice(pool) if pool else None

    def some(self, slide=None, at_least=1):
        slide = slide or self.slide()
        ids = [i for i in next(s for s in self.doc._data["slides"] if s["id"] == slide)["object_ids"]]
        return slide, self.rng.sample(ids, min(len(ids), self.rng.randint(at_least, 3))) if len(ids) >= at_least else []

    def bounds(self):
        return {"x": self.rng.randint(0, 800), "y": self.rng.randint(0, 400), "width": self.rng.randint(20, 400), "height": self.rng.randint(20, 300)}

    # ------------------------------------------------------------------------------------------ the vocabulary: each returns a callable
    def vocabulary(self):
        rng, doc = self.rng, self.doc
        return [
            ("text", lambda: doc.apply([{"op": "insert_object", "slide_id": self.slide(), "element_id": uid(), "kind": "text", "bounds": self.bounds(), "text": rng.choice(["Hello", "", "Line\nTwo", "ünï"])}])),
            ("shape", lambda: doc.apply([{"op": "insert_object", "slide_id": self.slide(), "element_id": uid(), "kind": "shape", "bounds": self.bounds()}])),
            ("table", lambda: doc.add_table(self.slide(), [["a", "b"], ["1", "2"]], BOX)),
            ("chart", lambda: doc.add_chart(self.slide(), [{"name": "s", "values": [1, 2, 3], "color": "#aa0000"}], BOX, categories=["a", "b", "c"], alt_text="chart")),
            ("add_slide", lambda: doc.add_slide(rng.choice(["A", "B", "C"]))),
            ("duplicate_slide", lambda: doc.apply([{"op": "duplicate_slide", "slide_id": self.slide()}])),
            ("remove_slide", lambda: doc.apply([{"op": "remove_slide", "slide_id": self.slide()}])),
            ("reorder", lambda: doc.apply([{"op": "reorder_slides", "slide_order": rng.sample(doc._data["slide_order"], len(doc._data["slide_order"]))}])),
            ("update_slide", lambda: doc.apply([{"op": "update_slide", "slide_id": self.slide(), "updates": {"title": rng.choice(["T", "Ünï", "x" * 40]), "hidden": rng.random() < 0.2}}])),
            ("move", lambda: self.on_element(lambda e: doc.apply([{"op": "update_element", "element_id": e["id"], "updates": {"bounds": self.bounds()}}]))),
            ("set_text", lambda: self.on_element(lambda e: doc.apply([{"op": "set_text", "element_id": e["id"], "text": rng.choice(["x", "", "a\nb\nc"])}]), ("text", "shape"))),
            ("remove_element", lambda: self.on_element(lambda e: doc.apply([{"op": "remove_element", "element_id": e["id"]}]))),
            ("group", lambda: self.group()),
            ("ungroup", lambda: self.on_element(lambda e: doc.apply([{"op": "ungroup_elements", "slide_id": self.slide_of(e), "element_ids": [e["id"]]}]), grouped=True)),
            ("animate", lambda: self.animate()),
            ("keys", lambda: self.keys()),
            ("arrange", lambda: self.arrange()),
            ("section", lambda: doc.apply([{"op": "add_section", "section_id": uid(), "name": rng.choice(["One", "Two"]), "slide_ids": [self.slide()]}])),
            ("section_edit", lambda: self.section_edit()),
            ("link", lambda: self.on_element(lambda e: doc.apply([{"op": "set_slide_link", "element_id": e["id"], "target_slide_id": self.slide()}]))),
            ("action", lambda: self.on_element(lambda e: doc.apply([{"op": "set_object_action", "element_id": e["id"], "action": rng.choice([{"slide_id": self.slide()}, {"kind": "return"}])}]))),
            ("dataset", lambda: self.dataset()),
            ("bind", lambda: self.bind()),
            ("transition", lambda: doc.apply([{"op": "set_transition", "slide_id": self.slide(), "transition": {"kind": rng.choice(["fade", "push", "none", "morph"]), "duration": 0.4, "direction": "left"}}])),
            ("effect", lambda: self.on_element(lambda e: doc.apply([{"op": "add_effect", "slide_id": self.slide_of(e), "element_id": e["id"], "effect": rng.choice(["fade-in", "fly-in", "type-letters", "no-such-effect"])}]))),
            ("copy_paste", lambda: self.copy_paste()),
            ("template", lambda: self.template()),
            ("wrong_id", lambda: doc.apply([{"op": "update_element", "element_id": "no-such-element", "updates": {"bounds": self.bounds()}}])),
            ("wrong_op", lambda: doc.apply([{"op": "no_such_operation"}])),
            ("empty", lambda: doc.apply([])),
            ("half_bad_batch", lambda: doc.apply([{"op": "add_slide", "title": "never"}, {"op": "remove_slide", "slide_id": "missing"}])),
            ("stale", lambda: doc.apply([{"op": "add_slide", "title": "stale"}], expected_revision=doc.revision - 1)),
        ]

    def on_element(self, act, kinds=None, grouped=False):
        element = self.element(kinds)
        if grouped:
            members = [e for e in self.doc._data["elements"].values() if e.get("parent_id")]
            element = rng_choice(self.rng, members) if members else element
        if element is None:
            raise SPTError("nothing to act on")
        return act(element)

    def slide_of(self, element):
        return next(s["id"] for s in self.doc._data["slides"] if element["id"] in s["object_ids"])

    def group(self):
        slide, ids = self.some(at_least=2)
        return self.doc.apply([{"op": "group_elements", "slide_id": slide, "element_ids": ids, "group_id": uid()}])

    def arrange(self):
        slide, ids = self.some()
        mode = self.rng.choice(["front", "back", "forward", "backward", "move", "start", "center", "end", "distribute", "no-such-mode"])
        extra = {"axis": self.rng.choice(["x", "y"])} if mode in {"start", "center", "end", "distribute"} else {"dx": 7, "dy": -3} if mode == "move" else {}
        return self.doc.apply([{"op": "arrange_elements", "slide_id": slide, "element_ids": ids, "mode": mode, **extra}])

    def animate(self):
        element = self.element()
        if element is None:
            raise SPTError("nothing to animate")
        track = {"target_id": element["id"], "property": self.rng.choice(["opacity", "shift_x", "shift_y"]), "trigger": self.rng.choice(["on-click", "with-previous", "after-previous", "absolute"]),
                 "duration": 1, "keyframes": [{"offset": 0, "value": 0}, {"offset": 1, "value": self.rng.choice([1, 40])}]}
        return self.doc.apply([{"op": "add_animation", "slide_id": self.slide_of(element), "track": track}])

    def keys(self):
        tracks = [(s["id"], t) for s in self.doc._data["slides"] for t in s["timeline"]["tracks"] if len(t["keyframes"]) > 1]
        if not tracks:
            raise SPTError("no tracks")
        slide, track = self.rng.choice(tracks)
        keys = [{"track_id": track["id"], "key_id": f"#{i}"} for i in range(1, 2)]
        return self.doc.apply([{"op": "edit_keys", "slide_id": slide, "action": "move", "delta": self.rng.choice([0.1, -0.1, 5.0]), "keys": keys}])

    def section_edit(self):
        sections = self.doc._data.get("sections") or []
        if not sections:
            raise SPTError("no sections")
        section = self.rng.choice(sections)
        pick = self.rng.choice(["remove", "rename", "duplicate", "members"])
        if pick == "remove":
            return self.doc.apply([{"op": "remove_section", "section_id": section["id"]}])
        if pick == "duplicate":
            return self.doc.apply([{"op": "duplicate_section", "section_id": section["id"], "new_section_id": uid()}])
        updates = {"name": "Renamed"} if pick == "rename" else {"slide_ids": self.rng.sample(self.doc._data["slide_order"], 1)}
        return self.doc.apply([{"op": "update_section", "section_id": section["id"], "updates": updates}])

    def dataset(self):
        key = uid()
        self.datasets.append(key)
        rows = [[self.rng.choice(["N", "S", "E"]), float(self.rng.randint(1, 99))] for _ in range(self.rng.randint(1, 5))]
        return self.doc.apply([{"op": "put_dataset", "dataset": {"id": key, "name": "Sales", "columns": COLS, "rows": rows}}])

    def bind(self):
        element = self.element({"chart", "table", "text"})
        datasets = list((self.doc._data.get("datasets") or {}).keys()) if isinstance(self.doc._data.get("datasets"), dict) else self.datasets
        if element is None or not datasets:
            raise SPTError("nothing to bind")
        binding = {"chart": {"dataset": self.rng.choice(datasets), "category": "region", "series": ["revenue"], "aggregate": "sum"},
                   "table": {"dataset": self.rng.choice(datasets), "columns": ["region", "revenue"]},
                   "text": {"dataset": self.rng.choice(datasets), "column": "revenue", "aggregate": "sum"}}[element["kind"]]
        return self.doc.apply([{"op": "bind_dataset", "element_id": element["id"], "binding": binding}])

    def copy_paste(self):
        slide, ids = self.some()
        clip = self.doc.copy(slide, ids)
        return self.doc.paste(clip, slide_id=self.slide())

    def template(self):
        return self.doc.apply_template(self.rng.choice(builtin()), scope=self.rng.choice(["all", "no-such-scope"]))


def rng_choice(rng, items):
    return rng.choice(items)


def references_resolve(doc):
    data = doc._data
    slides, elements = set(data["slide_order"]), data["elements"]
    owned = [i for s in data["slides"] for i in s["object_ids"]]
    assert len(owned) == len(set(owned)) and set(owned) == set(elements), "every element belongs to exactly one slide"
    assert slides == {s["id"] for s in data["slides"]}
    for section in data.get("sections") or []:
        assert set(section.get("slide_ids", [])) <= slides, "a section names a slide that is gone"
    for element in elements.values():
        target = element.get("action") or {}
        if isinstance(target, dict) and target.get("slide_id"):
            assert target["slide_id"] in slides, "a link points at a slide that is gone"
        if element.get("parent_id"):
            assert element["parent_id"] in elements and element["parent_id"] != element["id"], "a group parent is gone"
    for slide in data["slides"]:
        for track in slide["timeline"]["tracks"]:
            assert track.get("target_id") in elements or track.get("target_id") in {None, slide["id"]} or track.get("target_id") in slides, "an effect targets an object that is gone"


@pytest.mark.parametrize("seed", SEEDS)
def test_random_edit_sequences_keep_every_invariant(seed):
    fuzz = Fuzz(seed)
    doc, rng = fuzz.doc, fuzz.rng
    accepted = refused = shows = 0
    for step in range(STEPS):
        name, act = rng.choice(fuzz.vocabulary())
        where = f"seed {seed} step {step} ({name})"
        before, revision, history = content(doc), doc.revision, doc.history_state()
        try:
            act()
        except SPTError:
            refused += 1
            assert content(doc) == before, f"{where}: a refused edit changed the document"
            assert doc.revision == revision and doc.history_state() == history, f"{where}: a refused edit moved the revision or the history"
            continue
        except Exception as exc:                                                            # noqa: BLE001
            raise AssertionError(f"{where}: stray {type(exc).__name__}: {exc}") from exc
        accepted += 1
        if content(doc) == before:
            continue                                                                        # an accepted no-op
        assert doc.revision == revision + 1, f"{where}: revision moved by {doc.revision - revision}"
        assert not doc.validate().errors if hasattr(doc.validate(), "errors") else doc.validate().ok, f"{where}: the result does not validate"
        references_resolve(doc)
        raw = doc.dumps()
        reopened = SPTDocument.from_bytes(raw, mode="write")
        assert reopened.dumps() == raw, f"{where}: save, reopen and save changed the bytes"
        after = content(doc)
        if doc.history_state()["undo"] and rng.random() < 0.5:
            doc.undo()
            assert content(doc) == before, f"{where}: undo did not restore the content before the edit"
            doc.redo()
            assert content(doc) == after, f"{where}: redo did not restore the content after the edit"
        if step % 7 == 0:
            digest, revision_now = doc.content_digest(), doc.revision
            try:
                show = doc.start_show()
            except SPTError:
                continue                                                                    # every slide hidden: nothing to show
            for action in ("next", "next", "back", "blank", "blank", "pause", "pause", "next"):
                try:
                    show.control(action)
                except SPTError:
                    pass
            show.frame()
            assert doc.content_digest() == digest and doc.revision == revision_now, f"{where}: playing the show changed the authored document"
            shows += 1
    assert accepted > STEPS // 4 and refused > 0 and shows > 5, f"seed {seed} did not exercise enough: accepted {accepted}, refused {refused}, shows {shows}"


def test_history_entries_are_never_shared_with_the_live_document():
    """The undo and redo stacks hold the replaced document without copying it, so nothing may write to a document that is also on a stack."""
    doc = SPTDocument.new("History aliasing")
    first = doc.apply([{"op": "add_slide", "title": "One"}])
    del first
    states = [content(doc)]
    for n in range(4):
        doc.apply([{"op": "add_slide", "title": f"Slide {n}"}])
        states.append(content(doc))
    for want in reversed(states[:-1]):                                                      # walk all the way back
        doc.undo()
        assert content(doc) == want
    doc.add_asset(b"\x89PNG\r\n\x1a\n" + b"0" * 32, media_type="image/png", filename="dot.png")   # an in-place write on the live document
    assert not doc.history_state()["redo"], "a new edit must end the redo history"
    doc.undo()
    assert content(doc) == states[0], "writing to the live document changed an entry on the undo stack"
    for want in states[1:]:                                                                 # the redo side after an undo: edit, then undo and redo
        doc.redo() if doc.history_state()["redo"] else None
    after_undo = content(doc)
    doc.apply([{"op": "add_slide", "title": "Extra"}])
    doc.undo()
    assert content(doc) == after_undo
    doc.redo()
    doc.undo()
    assert content(doc) == after_undo

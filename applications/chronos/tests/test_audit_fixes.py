"""Regression tests for the findings of the Chronos audit (F04-F13). Each class names the finding it covers."""
from __future__ import annotations

import copy
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from applications.chronos import rules as R
from applications.chronos.brain import ModelBook
from applications.chronos.heur import Ctx, PROBE_FIT, STYLES, build_plan, classify_plan, random_plan
from applications.chronos.match import Match, seats_for
from applications.chronos.npc import Npc
from applications.chronos.opponent import InvalidModel, OpponentModel
from applications.chronos.search import SearchResult, choose, make_candidates, run_search
from applications.chronos.seeds import LEGACY_STREAM, STREAM
from applications.chronos.store import Store


def played(mode: str = "player-npc", seed: int = 5, turns: int = 2) -> Match:
    m = Match("g", mode, R.Rules(), seats_for(mode))
    npcs = [Npc("rookie", seed, stream=STREAM), Npc("rookie", seed + 1, stream=STREAM)]
    m.npc_stream = STREAM
    while not m.over and len(m.history) < turns:
        if m.phase == "choice":
            for s in (0, 1):
                if m.needs_choice(s):
                    m.submit_choice(s, R.CONTINUE)
            continue
        for s in (0, 1):
            m.submit_plan(s, npcs[s].plan(m.state, s))
        m.resolve()
    return m


def finished(seed: int = 3) -> Match:
    m = Match(f"f{seed}", "player-npc", R.Rules(), seats_for("player-npc"))
    npcs = [Npc("veteran", seed), Npc("rookie", seed + 1)]
    while not m.over:
        if m.phase == "choice":
            for s in (0, 1):
                if m.needs_choice(s):
                    m.submit_choice(s, R.CONTINUE)
            continue
        for s in (0, 1):
            m.submit_plan(s, npcs[s].plan(m.state, s))
        m.resolve()
    return m


class SavedGameValidation(unittest.TestCase):
    """F04: a saved document is validated completely before a game is rebuilt from it."""

    def document(self) -> dict:
        return played().to_json()

    def rejects(self, doc: dict) -> str:
        with self.assertRaises(R.RuleError) as ctx:
            Match.from_json(doc)
        self.assertEqual(ctx.exception.code, "corrupt_save")
        return str(ctx.exception)

    def test_a_valid_document_round_trips_and_is_not_mutated(self):
        doc = self.document()
        before = copy.deepcopy(doc)
        back = Match.from_json(doc)
        self.assertEqual(doc, before)
        self.assertEqual(back.to_json(), before)
        self.assertEqual(back.npc_stream, STREAM)

    def test_corruption_corpus_is_rejected(self):
        base = self.document()
        size = base["rules"]["size"] if isinstance(base.get("rules"), dict) else R.Rules().size
        cases = {}
        for name in ("duplicate tile", "empty positions", "tile off the board", "boolean position", "short positions", "unknown phase",
                     "pending choice without pause", "turn beyond the limit", "not an object", "missing history"):
            doc = copy.deepcopy(base)
            if name == "duplicate tile":
                doc["pos"][1] = doc["pos"][0] if doc["pos"][0] >= 0 else 0
                doc["pos"][0] = doc["pos"][1]
            elif name == "empty positions":
                doc["pos"] = []
            elif name == "tile off the board":
                doc["pos"][2] = size * size
            elif name == "boolean position":
                doc["pos"][3] = True
            elif name == "short positions":
                doc["pos"] = doc["pos"][:-1]
            elif name == "unknown phase":
                doc["phase"] = "dreaming"
            elif name == "pending choice without pause":
                doc["phase"] = "choice"
                doc["paused"] = None
            elif name == "turn beyond the limit":
                doc["turn"] = 10 ** 6
            elif name == "not an object":
                doc = []
            elif name == "missing history":
                del doc["history"]
            cases[name] = doc
        for name, doc in cases.items():
            with self.subTest(name):
                self.rejects(doc)

    def test_older_rules_unfinished_game_keeps_its_specific_error(self):
        doc = self.document()
        doc["rulesVersion"] = "chronos.rules.v0"
        self.assertNotEqual(doc["phase"], "over")
        with self.assertRaises(R.RuleError) as ctx:
            Match.from_json(doc)
        self.assertEqual(ctx.exception.code, "rules_version")

    def test_a_game_without_a_stream_is_a_legacy_game(self):
        doc = self.document()
        doc.pop("npcStream", None)
        self.assertEqual(Match.from_json(doc).npc_stream, LEGACY_STREAM)

    def test_completed_older_game_still_replays(self):
        m = finished()
        doc = m.to_json()
        doc.pop("npcStream", None)
        back = Match.from_json(doc)
        self.assertTrue(back.over)
        self.assertEqual([h for h in back.history], [h for h in m.history])


class QuarantineStore(unittest.TestCase):
    """F04/F05: a document that cannot be restored is moved aside with its reason, never deleted and never loaded."""

    def test_corrupt_game_is_quarantined_and_next_unfinished_game_is_found(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            good, bad = played(), played(seed=9)
            good.id, bad.id = "good", "bad"
            store.save_match(good)
            store.save_match(bad)
            doc = bad.to_json()
            doc["pos"] = doc["pos"][:5]
            store.db.execute("UPDATE matches SET doc = ?, updated = updated + 10 WHERE id = 'bad'", (json.dumps(doc),))
            self.assertEqual(store.latest_unfinished(), "bad")
            with self.assertRaises(R.RuleError):
                store.load_match("bad")
            self.assertEqual(store.latest_unfinished(skip=("bad",)), "good")
            self.assertTrue(store.quarantine_match("bad", "positions"))
            self.assertIsNone(store.load_match("bad"))
            self.assertEqual(store.latest_unfinished(), "good")
            q = store.quarantined("match")
            self.assertEqual([(r["key"], r["reason"]) for r in q], [("bad", "positions")])
            self.assertFalse(store.quarantine_match("bad", "again"))
            store.close()

    def test_torn_json_does_not_break_listing_or_search(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            m = played()
            store.save_match(m)
            store.db.execute("UPDATE matches SET doc = '{not json' WHERE id = ?", (m.id,))
            self.assertIsNone(store.latest_unfinished())             # json_valid guards the query
            with self.assertRaises(R.RuleError):
                store.load_match(m.id)
            store.close()

    def test_torn_model_document_is_reported_and_quarantined(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            store.db.execute("INSERT INTO opponents (key, doc, updated) VALUES ('player', '{torn', 0)")
            self.assertIn("corrupt", store.load_model("player"))
            self.assertEqual(store.models(), {})                       # listing skips a torn document
            self.assertTrue(store.quarantine_model("player", "torn"))
            self.assertIsNone(store.load_model("player"))
            self.assertEqual(store.quarantined("opponent")[0]["key"], "player")
            store.close()


class OpponentModelValidation(unittest.TestCase):
    """F05: impossible values in a saved model are refused, never trusted and never silently repaired."""

    def doc(self) -> dict:
        model = OpponentModel("player")
        state = R.State.initial(R.Rules())
        plan = build_plan(Ctx(state, 1), "core_rush", random.Random(0), noise=0)
        for _ in range(3):
            model.observe(state, 1, plan)
        return json.loads(json.dumps(model.to_json()))

    def test_valid_model_loads(self):
        doc = self.doc()
        self.assertEqual(OpponentModel("player", doc).to_json()["counts"], doc["counts"])

    def test_invalid_values_are_refused(self):
        base = self.doc()
        mutations = {
            "negative count": lambda d: d["counts"].__setitem__("hunt", -1.0),
            "nan count": lambda d: d["counts"].__setitem__("hunt", float("nan")),
            "infinite count": lambda d: d["counts"].__setitem__("hunt", float("inf")),
            "unknown style": lambda d: d["counts"].__setitem__("sorcery", 1.0),
            "rate above one": lambda d: d.__setitem__("strategos_rate", 1.5),
            "negative games": lambda d: d.__setitem__("games", -2),
            "boolean games": lambda d: d.__setitem__("games", True),
            "brier out of range": lambda d: d.__setitem__("brier", 7.0),
            "hits above total": lambda d: d.update(pred_hits=9, pred_total=2),
            "moves_mean too large": lambda d: d.__setitem__("moves_mean", 99),
            "openings not an object": lambda d: d.__setitem__("openings", [1, 2]),
            "malformed opening": lambda d: d.__setitem__("openings", {"x": {"plan": "nope", "count": 1}}),
            "too many openings": lambda d: d.__setitem__("openings", {str(i): {"plan": [[0, 1]], "count": 1} for i in range(200)}),
        }
        for name, mutate in mutations.items():
            doc = copy.deepcopy(base)
            mutate(doc)
            with self.subTest(name), self.assertRaises(InvalidModel):
                OpponentModel("player", doc)

    def test_model_book_recovers_from_a_bad_model_and_reports_it(self):
        saved, quarantined = {"player": {**self.doc(), "brier": 9.0}, "npc:rookie": {"corrupt": "not valid JSON"}}, []
        book = ModelBook(saved.get, saved.__setitem__, lambda k, why: quarantined.append((k, why)))
        self.assertEqual(book.get("player").turns, 0)               # a fresh model, not the invalid one
        self.assertEqual(book.get("npc:rookie").turns, 0)
        self.assertEqual({k for k, _ in quarantined}, {"player", "npc:rookie"})
        self.assertEqual(set(book.recovered), {"player", "npc:rookie"})
        self.assertEqual(book.get("npc:veteran").turns, 0)
        self.assertNotIn("npc:veteran", book.recovered)


class RestrictedSearch(unittest.TestCase):
    """F06: when the allowed styles are restricted, every candidate and every reported style belongs to them, including emergency tactics."""

    def test_candidates_stay_inside_the_allowed_styles(self):
        state = R.State.initial(R.Rules())
        for side in (0, 1):
            for allowed in (["core_hold"], ["guard"], ["guard", "probe"], ["hunt", "core_rush"]):
                cands = make_candidates(Ctx(state, side), allowed, 3, random.Random(1))
                self.assertTrue(cands)
                self.assertTrue({c.style for c in cands} <= set(allowed), (allowed, {c.style for c in cands}))

    def test_probe_candidate_only_when_probe_is_allowed(self):
        state = R.State.initial(R.Rules())
        without = make_candidates(Ctx(state, 0), ["guard"], 3, random.Random(2))
        self.assertNotIn("probe", {c.style for c in without})

    def test_search_result_under_ordinary_and_exhausted_budget(self):
        state = R.State.initial(R.Rules())
        for limit in (5.0, 0.0):
            result = run_search(state, 0, OpponentModel("f"), ["guard"], random.Random(3), samples=4, per_style=2, time_limit_s=limit)
            self.assertEqual(result.allowed, ("guard",))
            self.assertTrue(all(c.style == "guard" for c in result.candidates), limit)
            self.assertTrue(result.candidates)

    def test_exhausted_budget_falls_back_to_an_allowed_style_that_is_not_core_hold(self):
        state = R.State.initial(R.Rules())
        result = run_search(state, 0, OpponentModel("f"), ["hunt"], random.Random(4), samples=4, per_style=1, time_limit_s=0.0)
        self.assertEqual({c.style for c in result.candidates}, {"hunt"})

    def test_unknown_or_empty_styles_are_refused(self):
        state = R.State.initial(R.Rules())
        with self.assertRaises(ValueError):
            run_search(state, 0, OpponentModel("f"), [], random.Random(1))
        with self.assertRaises(ValueError):
            run_search(state, 0, OpponentModel("f"), ["sorcery"], random.Random(1))

    def test_search_reports_coverage_and_a_bound(self):
        state = R.State.initial(R.Rules())
        result = run_search(state, 0, OpponentModel("f"), STYLES, random.Random(5), samples=6, per_style=2, time_limit_s=10)
        self.assertGreaterEqual(result.samples, 1)
        self.assertGreaterEqual(result.stratified_columns, 1)
        if result.security_upper is not None:
            self.assertGreaterEqual(result.security_upper + 1e-9, result.security)
            self.assertGreaterEqual(result.gap, 0.0)


class ChoiceNumerics(unittest.TestCase):
    """F10: the final draw cannot underflow, divide by zero or pick an ineligible plan, however small the temperature."""

    def result(self) -> SearchResult:
        return run_search(R.State.initial(R.Rules()), 0, OpponentModel("f"), STYLES, random.Random(7), samples=6, per_style=2, time_limit_s=10)

    def test_tiny_temperatures_do_not_fail(self):
        result = self.result()
        for t in (1e-6, 1e-12, 1e-300):
            cand, info = choose(result, random.Random(1), confidence=0.5, chosen_style=None, style_bonus=0.07, temperature=t)
            self.assertIn(cand, result.candidates)
            self.assertTrue(math.isfinite(info["probability"]) and 0.0 < info["probability"] <= 1.0, (t, info))

    def test_bad_temperature_is_refused(self):
        result = self.result()
        for t in (0.0, -1.0, float("nan"), float("inf"), True, "hot"):
            with self.subTest(t), self.assertRaises(ValueError):
                choose(result, random.Random(1), confidence=0.5, chosen_style=None, style_bonus=0.07, temperature=t)

    def test_non_finite_candidates_are_never_chosen(self):
        result = self.result()
        result.candidates[0].mean = float("nan")
        for seed in range(20):
            cand, _ = choose(result, random.Random(seed), confidence=0.1, chosen_style=None, style_bonus=0.0)
            self.assertTrue(math.isfinite(cand.mean))

    def test_all_non_finite_falls_back_without_error(self):
        result = self.result()
        for c in result.candidates:
            c.mean = float("nan")
        cand, info = choose(result, random.Random(1), confidence=0.5, chosen_style=None, style_bonus=0.0)
        self.assertTrue(info["degenerate"])
        self.assertIn(cand, result.candidates)

    def test_mismatched_mix_is_refused(self):
        result = self.result()
        result.mix = result.mix[:-1] or [1.0, 1.0]
        if len(result.mix) != len(result.candidates):
            with self.assertRaises(ValueError):
                choose(result, random.Random(1), confidence=0.5, chosen_style=None, style_bonus=0.0)


class ProbeClassification(unittest.TestCase):
    """F11: ``probe`` means "no known style explains this plan"; it is not a claim about intent."""

    def test_empty_plan_is_probe(self):
        self.assertEqual(classify_plan(R.State.initial(R.Rules()), 0, []), "probe")

    def test_a_noise_free_style_plan_is_read_as_a_style(self):
        state = R.State.initial(R.Rules())
        for style in ("core_rush", "core_hold", "hunt", "guard"):
            plan = build_plan(Ctx(state, 0), style, random.Random(0), noise=0.0)
            self.assertNotEqual(classify_plan(state, 0, plan), "probe", style)

    def test_random_legal_plans_are_mostly_unexplained(self):
        state = R.State.initial(R.Rules())
        rng = random.Random(11)
        probes = sum(classify_plan(state, 0, random_plan(state, 0, rng)) == "probe" for _ in range(60))
        self.assertGreater(probes / 60, 0.3)                       # calibration: ~70% on synthetic uniform plans; this is a loose floor, not an accuracy claim

    def test_threshold_is_documented_value(self):
        self.assertEqual(PROBE_FIT, 0.30)


class CalibrationTool(unittest.TestCase):
    """F11: the calibration is reproducible from the repository, and its shape is what the documentation states."""

    def test_measure_is_deterministic_and_well_formed(self):
        from applications.chronos.calibrate_classifier import measure
        a, b = measure(11, 2), measure(11, 2)
        self.assertEqual(a, b)
        self.assertEqual(a["probeFit"], PROBE_FIT)
        self.assertGreater(a["positions"], 10)
        for kind in ("styles", "random", "probe"):
            self.assertGreater(a[kind]["plans"], 0)
            self.assertTrue(0.0 <= a[kind]["readAsProbe"] <= 1.0)
        self.assertLess(a["styles"]["readAsProbe"], a["random"]["readAsProbe"])      # unexplained plans are mostly the random ones


class NpcResumeDeterminism(unittest.TestCase):
    """F13: an NPC rebuilt after a restart plays exactly what the uninterrupted one would have."""

    def play(self, interrupt_at: int | None) -> list:
        m = Match("det", "player-npc", R.Rules(), seats_for("player-npc"))
        m.npc_stream = STREAM
        plans = []
        npc = Npc("veteran", 21, stream=STREAM)
        turn = 0
        while not m.over and turn < 6:
            if m.phase == "choice":
                for s in (0, 1):
                    if m.needs_choice(s):
                        m.submit_choice(s, R.CONTINUE)
                continue
            if interrupt_at is not None and turn == interrupt_at:
                m = Match.from_json(json.loads(json.dumps(m.to_json())))      # save and restore
                npc = Npc("veteran", 21, stream=m.npc_stream)                  # a new process rebuilds the NPC
            mine = npc.plan(m.state, 1)
            m.submit_plan(0, Npc("rookie", 5, stream=STREAM).plan(m.state, 0))
            m.submit_plan(1, mine)
            plans.append(mine)
            m.resolve()
            turn += 1
        return plans

    def test_interrupted_and_uninterrupted_play_agree(self):
        straight = self.play(None)
        for at in (1, 2, 3):
            self.assertEqual(self.play(at), straight, at)

    def test_legacy_stream_is_still_the_default(self):
        self.assertEqual(Npc("rookie", 1).stream, LEGACY_STREAM)

    def test_decisions_do_not_depend_on_earlier_draws(self):
        state = R.State.initial(R.Rules())
        a, b = Npc("veteran", 4, stream=STREAM), Npc("veteran", 4, stream=STREAM)
        a.plan(state, 0)                       # b skips this call: the stream must not have advanced
        self.assertEqual(a.plan(state, 0), b.plan(state, 0))


if __name__ == "__main__":
    unittest.main()

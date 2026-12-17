"""Rules, deployment privacy, temporal tactics and real application/storage integration.

Generated invariant checks use fixed seeds and the existing unittest infrastructure.
The route tests execute production Router/Request handlers in process; they do not
claim to test HTTP transport. test_routes supplies the separate socket-based tests.
"""
from __future__ import annotations

import copy
import io
import itertools
import json
import random
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from applications.chronos import rules as R
from applications.chronos.app import ChronosApp, load_settings
from applications.chronos.brain import opponent_key
from applications.chronos.bridge import SlaiBridge
from applications.chronos.heur import Ctx, STYLES, build_plan, random_plan, situation
from applications.chronos.learner import ChronosLearner, FEATURES, feature_vector, schema_fingerprint
from applications.chronos.match import DEPLOYMENT, Match, describe_turn, seats_for
from applications.chronos.opponent import OpponentModel
from applications.chronos.routes import router
from applications.chronos.search import Candidate, SearchResult, choose, make_candidates, run_search, simulate, small_plan_space
from applications.chronos.store import Store
from applications.chronos.tests.support import make_brain
from applications.chronos.training import BatchConfig, run_batch
from applications.tools.errors import AppError
from applications.tools.server import Request


def match(rules: R.Rules | None = None) -> Match:
    return Match("expansion", "player-npc", rules or R.Rules(), seats_for("player-npc"), seed=731)


class Formations(unittest.TestCase):
    def test_exact_options_and_kind_distinct_patterns(self):
        self.assertEqual(len(R.FORMATION_NAMES), 6)
        self.assertEqual(R.FORMATION_NAMES[-1], "custom")
        signatures = set()
        for pattern in R.FORMATION_PATTERNS:
            self.assertEqual(sorted(pattern), sorted(R.LINEUP))
            signature = min(pattern, tuple(reversed(pattern)))
            self.assertNotIn(signature, signatures, "A renamed or reflected formation is not distinct")
            signatures.add(signature)

    def test_all_formations_all_boards_sides_and_limits(self):
        for size, limit, side, key in itertools.product(R.SIZES, R.MATCH_MOVE_LIMITS, (0, 1), R.FORMATION_NAMES[:-1]):
            rules = R.Rules(size=size, moves_per_turn=limit)
            tiles = R.formation_tiles(rules, side, key)
            self.assertEqual(R.validate_formation(rules, side, tiles), tiles)
            self.assertEqual(R.identify_formation(rules, side, tiles), key)
            self.assertEqual(R.parse_formation(rules, side, R.formation_view(rules, side, tiles)), tiles)
        classic = R.State.initial(R.Rules())
        self.assertEqual(classic.pos, R.formation_tiles(classic.rules, 0) + R.formation_tiles(classic.rules, 1))

    def test_custom_identity_and_coordinate_attacks_are_refused(self):
        rules = R.Rules()
        valid = R.formation_view(rules, 0, R.formation_tiles(rules, 0))
        bad = [valid[:-1], [*valid, valid[0]]]
        for update in ({"piece": "B1"}, {"piece": "A10"}, {"piece": "dragon"}, {"to": [1, 0]}, {"to": [0, -1]}, {"to": [False, 0]}, {"to": [0, 0.0]}):
            example = copy.deepcopy(valid)
            example[1].update(update)
            bad.append(example)
        duplicate = copy.deepcopy(valid)
        duplicate[1]["to"] = duplicate[0]["to"]
        bad.append(duplicate)
        for example in bad:
            with self.assertRaises(R.RuleError):
                R.parse_formation(rules, 0, example)

    def test_private_commitments_reveal_together_and_lock(self):
        m = match()
        m.begin_deployment()
        a = R.formation_tiles(m.rules, 0, "central_concentration")
        b = R.formation_tiles(m.rules, 1, "flank_reinforcement")
        m.submit_formation(0, a)
        for viewer in (None, 1):
            view = m.view(viewer)
            self.assertIsNone(view["seed"])
            self.assertIsNone(view["initialPosition"])
            self.assertIsNone(view["deployment"]["formations"])
            self.assertTrue(all(p["tile"] == -1 for p in view["board"]["pieces"] if p["side"] == 0))
        before = m.to_json()
        with self.assertRaises(R.RuleError):
            m.submit_formation(0, a)
        self.assertEqual(before, m.to_json())
        restored = Match.from_json(before)
        self.assertEqual(restored.phase, DEPLOYMENT)
        restored.submit_formation(1, b)
        self.assertEqual(restored.phase, "planning")
        self.assertEqual(restored.state.pos, a + b)
        self.assertEqual(restored.state.formations, ("central_concentration", "flank_reinforcement"))
        with self.assertRaises(R.RuleError):
            restored.submit_formation(1, b)
        with self.assertRaises(R.RuleError):
            restored.begin_deployment()

    def test_custom_save_load_modify_and_atomic_rename_are_portable(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory))
            try:
                rules = R.Rules(size=13, capacity=9)                      # a nine-piece army: its formations are portable between boards
                tiles = R.formation_tiles(rules, 1, "strategos_protection")
                store.save_formation("Shield", rules, 1, tiles)
                loaded = store.formations(R.Rules(size=9), 0)[0]
                self.assertEqual(R.identify_formation(R.Rules(), 0, R.parse_formation(R.Rules(), 0, loaded["pieces"])), "strategos_protection")
                tiles[0], tiles[4] = tiles[4], tiles[0]
                store.save_formation("Changed shield", rules, 1, tiles, previous="Shield")
                self.assertEqual([p["name"] for p in store.formations(rules, 1)], ["Changed shield"])
                self.assertEqual(R.parse_formation(rules, 1, store.formations(rules, 1)[0]["pieces"]), tiles)
                store.save_formation("Other", rules, 1, tiles)
                with self.assertRaises(R.RuleError):
                    store.save_formation("Other", rules, 1, tiles, previous="Changed shield")
                self.assertEqual(len(store.formations(rules, 1)), 2)
                self.assertEqual(store.formations(R.Rules(size=13), 1), [])      # a thirteen-piece army cannot use a nine-piece deployment
            finally:
                store.close()


class Timing(unittest.TestCase):
    def test_immutable_new_limits_and_historical_compatibility(self):
        for limit in range(1, 10):
            rules = R.Rules(moves_per_turn=limit)
            if limit in R.MATCH_MOVE_LIMITS:
                rules.validate_new_match()
            else:
                with self.assertRaises(R.RuleError):
                    rules.validate_new_match()
            with self.assertRaises(FrozenInstanceError):
                rules.moves_per_turn = 6
            old = match(rules).to_json()
            old["rulesVersion"] = "chronos.rules.v2"
            for key in ("deployments", "initialPosition", "formations", "migratedFrom", "armies", "armyChoices"):
                old.pop(key, None)
            old["rules"].pop("delays")
            old["rules"].pop("maxDelays")
            restored = Match.from_json(old)
            self.assertEqual(restored.rules.moves_per_turn, limit)
            self.assertFalse(restored.rules.tactical_delays)
            self.assertEqual(restored.migrated_from, "chronos.rules.v2")
        old_self = Match("old-self", "slai-slai", R.Rules(), seats_for("slai-slai")).to_json()
        old_self["rulesVersion"], old_self["mode"] = "chronos.rules.v2", "npc-slai"
        self.assertEqual(Match.from_json(old_self).mode, "slai-slai")

    def test_delay_is_a_real_slot_and_does_not_skip_the_foe(self):
        m = match(R.Rules(tactical_delays=True))
        plans = [[(0, 9), R.DELAY, (1, 10)], [(9, 63), (10, 64), (11, 65)]]
        for side in (0, 1):
            R.validate_plan(m.state, side, plans[side])
            m.submit_plan(side, plans[side])
        record = m.resolve()
        self.assertEqual(record["slots"][1]["moves"][0]["outcome"], "delay")
        self.assertEqual(record["slots"][1]["moves"][1]["piece"], "B2")
        self.assertEqual(record["slots"][2]["moves"][0]["piece"], "A2")
        self.assertEqual(m.state.pos[1], 10)
        self.assertIn("P1 delays", " ".join(describe_turn(record, 9)))
        self.assertEqual(Match.from_json(m.to_json()).to_json(), m.to_json())

    def test_invalid_delays_and_movement_obligations(self):
        for limit in R.MATCH_MOVE_LIMITS:
            state = R.State.initial(R.Rules(moves_per_turn=limit, tactical_delays=True))
            for n in range(1, 10):
                s = state.copy()
                for piece in range(n, 9):
                    s.kill(piece)
                low, high = R.required_moves(s, 0)
                self.assertEqual((low, high), (n if n < limit else 1, min(n, limit)))
                plan = random_plan(s, 0, random.Random(n), max(low, min(high, limit-1)))
                for candidate in R.delay_variants(s, 0, plan):
                    R.validate_plan(s, 0, candidate)
                    self.assertGreaterEqual(len(R.movement_orders(candidate)), low)
            illegal = [[R.DELAY], [(0, 9), R.DELAY], [R.DELAY, R.DELAY, (0, 9)], [R.DELAY, (0, 9), (0, 18)], [R.DELAY, *[(p, 9+p) for p in range(limit)]]]
            for plan in illegal:
                with self.assertRaises(R.RuleError):
                    R.validate_plan(state, 0, plan)
                with self.assertRaises(R.RuleError):
                    R.resolve_turn(state.copy(), [plan, random_plan(state, 1, random.Random(1))])
        disabled = R.State.initial(R.Rules())
        for entry in ([R.DELAY, (0, 9)],):
            with self.assertRaises(R.RuleError):
                R.validate_plan(disabled, 0, entry)
        with self.assertRaises(R.RuleError):
            R.resolve_slot(disabled, [R.DELAY, None])

    def test_wire_roundtrip_and_delay_cannot_smuggle_a_movement(self):
        state = R.State.initial(R.Rules(tactical_delays=True))
        plan = [(0, 9), R.DELAY, (1, 10)]
        self.assertEqual(R.parse_plan(state, 0, R.plan_view(R.Rules(), plan)), plan)
        self.assertEqual(R.parse_plan(state, 0, [{"action": "delay"}]), [R.DELAY])
        for raw in ([{"action": "delay", "piece": "A1", "to": [1, 0]}], [{"action": "wait", "piece": "A1", "to": [1, 0]}]):
            with self.assertRaises(R.RuleError):
                R.parse_plan(state, 0, raw)

    def test_delay_changes_an_interception_and_search_can_find_it(self):
        state = R.State.initial(R.Rules(tactical_delays=True))
        state.place(0, 2*9+2)
        state.place(R.strategos_of(1), 3*9+2)
        target = 4*9+2
        plain, delayed, foe = [(0, target)], [R.DELAY, (0, target)], [(R.strategos_of(1), target)]
        self.assertEqual(simulate(state, 0, plain, foe)[2], 0)
        self.assertEqual(simulate(state, 0, delayed, foe)[2], 1)
        candidates = make_candidates(Ctx(state, 0), STYLES, 1, random.Random(3))
        self.assertIn(tuple(delayed), {c.key for c in candidates})
        for c in candidates:
            R.validate_plan(state, 0, c.plan)
            c.mean, risk, result = simulate(state, 0, c.plan, foe)
            c.worst = c.mean
            c.win, c.lose, c.row = float(result > 0), float(result < 0), [c.mean]
        selected, _ = choose(SearchResult(candidates, 1, len(candidates), 0, [1/len(candidates)]*len(candidates), -1), random.Random(2),
                             confidence=1.0, chosen_style=None, style_bonus=0)
        self.assertEqual(simulate(state, 0, selected.plan, foe)[2], 1)
        self.assertIn(R.DELAY, selected.plan)

    def test_no_indiscriminate_delay_when_values_are_equal(self):
        a, b = Candidate([(0, 9)], "probe", mean=.1, worst=.1, row=[.1]), Candidate([R.DELAY, (0, 9)], "probe", mean=.1, worst=.1, row=[.1])
        result = SearchResult([a, b], 1, 2, 0, [.5, .5], .1)
        for seed in range(100):
            self.assertIs(choose(result, random.Random(seed), confidence=0, chosen_style=None, style_bonus=0)[0], a)

    def test_eliminated_later_order_keeps_its_slot_after_a_delay(self):
        state = R.State.initial(R.Rules(tactical_delays=True))
        state.place(0, 2*9+2)
        state.place(9, 3*9+2)
        result = R.resolve_turn(state, [[R.DELAY, (0, 2*9+3)], [(9, 2*9+2)]])
        self.assertEqual(result.slots[1]["moves"][0]["outcome"], "void")
        self.assertEqual(result.slots[1]["slot"], 1)

    def test_delayed_mutual_choice_can_be_saved_and_resumed(self):
        m = match(R.Rules(tactical_delays=True))
        positions = [-1]*18
        positions[4], positions[13] = 3*9+2, 5*9+2
        m.state = R.State(m.rules, positions)
        for side, piece in ((0, 4), (1, 13)):
            m.submit_plan(side, [R.DELAY, (piece, 4*9+2)])
        m.resolve()
        self.assertEqual(m.phase, "choice")
        restored = Match.from_json(m.to_json())
        for side in (0, 1):
            restored.submit_choice(side, R.CONTINUE)
        self.assertTrue(restored.over)
        self.assertEqual(restored.outcome.reason, "wipeout")

    def test_exact_count_agrees_with_complete_enumeration(self):
        for limit, delays in itertools.product(R.MATCH_MOVE_LIMITS, (False, True)):
            pos = [-1]*18
            pos[0], pos[9] = 0, 80
            state = R.State(R.Rules(moves_per_turn=limit, tactical_delays=delays), pos, strategoi_gone=True)
            plans = small_plan_space(state, 0, 1000)
            self.assertIsNotNone(plans)
            self.assertEqual(len(plans), R.plan_complexity(state, 0)["legalPlans"])
            for plan in plans:
                R.validate_plan(state, 0, plan)
        self.assertEqual(R.plan_complexity(state, 0)["customPhysicalFormationsByArmy"]["6/0"], 252)

    def test_generated_legal_timelines_are_deterministic_across_all_variants(self):
        rng = random.Random(20261207)
        for size, limit, delays in itertools.product(R.SIZES, R.MATCH_MOVE_LIMITS, (False, True)):
            rules = R.Rules(size=size, moves_per_turn=limit, tactical_delays=delays)
            for _ in range(12):
                state = R.State.initial(rules, [R.formation_tiles(rules, s, rng.choice(R.FORMATION_NAMES[:-1])) for s in (0, 1)])
                plans = []
                for side in (0, 1):
                    plan = random_plan(state, side, rng)
                    variants = R.delay_variants(state, side, plan)
                    plan = rng.choice([plan, *variants])
                    R.validate_plan(state, side, plan)
                    plans.append(plan)
                a, b = state.copy(), state.copy()
                ar, br = R.resolve_turn(a, plans), R.resolve_turn(b, plans)
                self.assertEqual(a.pos, b.pos)
                self.assertEqual(ar, br)
                occupied = [p for p in a.pos if p >= 0]
                self.assertEqual(len(occupied), len(set(occupied)))


class Integration(unittest.TestCase):
    def test_routes_setup_saved_custom_confirmation_and_gameplay(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = load_settings(data_dir=directory)
            app = ChronosApp(settings, None, bridge=SlaiBridge(enabled=()), start_agents=False)
            def call(method, path, body=None):
                handler, params = router.match(method, path)
                data = json.dumps(body or {}).encode()
                return handler(app, Request(method, path, {}, {}, io.BytesIO(data), len(data), params))
            try:
                for limit in R.MATCH_MOVE_LIMITS:
                    view = call("POST", "/api/matches", {"mode": "player-npc", "movesPerTurn": limit, "tacticalDelays": True})["match"]
                    mid = view["id"]
                    self.assertEqual(view["phase"], DEPLOYMENT)
                    self.assertTrue(all(p["tile"] < 0 for p in view["board"]["pieces"] if p["side"] == 1))
                    catalog = call("GET", f"/api/matches/{mid}/formations")
                    self.assertEqual([a["scouts"] for a in catalog["armies"]], list(R.ARMY_SCOUTS))
                    self.assertTrue(all(len(a["predefined"]) == 5 and a["cavalry"] == 0 for a in catalog["armies"]))
                    pieces = next(a for a in catalog["armies"] if a["scouts"] == R.CLASSIC_SCOUTS)["predefined"][2]["pieces"]
                    call("PUT", f"/api/matches/{mid}/formations", {"pieces": pieces, "name": "My defence"})
                    with self.assertRaises(AppError):
                        call("POST", f"/api/matches/{mid}/deployment", {"formation": "classic"})
                    with self.assertRaises(AppError):
                        call("GET", f"/api/matches/{mid}/export")
                    view = call("POST", f"/api/matches/{mid}/deployment", {"formation": "custom", "pieces": pieces, "confirmed": True})["match"]
                    self.assertEqual(view["phase"], "planning")
                    m = app.get(mid)
                    plan = [R.DELAY, random_plan(m.state, 0, random.Random(limit), 1)[0]]
                    played = call("POST", f"/api/matches/{mid}/plan", {"plan": R.plan_view(R.Rules(), plan)})
                    self.assertEqual(played["turnsPlayed"], 1)
                    self.assertEqual(app.store.load_match(mid).rules, m.rules)
                    with self.assertRaises(AppError):
                        call("POST", f"/api/matches/{mid}/deployment", {"formation": "classic", "confirmed": True})
                for bad in (1, 2, 7, 9, True, 4.5, "5"):
                    with self.assertRaises(AppError):
                        call("POST", "/api/matches", {"mode": "player-npc", "movesPerTurn": bad})
            finally:
                app.close()

    def test_ai_formations_features_search_and_real_learning_all_configurations(self):
        with tempfile.TemporaryDirectory() as directory:
            brain, _ = make_brain(Path(directory), learning="off", per_style=1, samples=4, think_ms=150)
            learner = ChronosLearner("train", None, min_episodes=2, max_episodes=2, seed=4)
            self.assertTrue(learner.available, learner.error)
            try:
                for size, limit, delays in itertools.product(R.SIZES, R.MATCH_MOVE_LIMITS, (False, True)):
                    rules = R.Rules(size=size, moves_per_turn=limit, tactical_delays=delays)
                    army, key = brain.select_deployment(rules, 0, seed=14)
                    self.assertEqual((army, key), brain.select_deployment(rules, 0, seed=14))
                    self.assertIn(key, R.FORMATION_NAMES[:-1])
                    self.assertEqual(R.validate_army(rules, army), army)
                    m = match(rules)
                    m.begin_deployment()
                    m.submit_formation(0, R.formation_tiles(rules, 0, key, army), army)
                    m.submit_formation(1, R.formation_tiles(rules, 1, "distributed_defence"))
                    model = OpponentModel(opponent_key(m, 0))
                    sit = situation(m.state, 0)
                    features = feature_vector(sit, model.features())
                    self.assertEqual(len(features), len(FEATURES))
                    result = run_search(m.state, 0, model, STYLES, random.Random(2), per_style=1, samples=4, time_limit_s=.1, lookahead_turns=2)
                    for candidate in result.candidates:
                        R.validate_plan(m.state, 0, candidate.plan)
                    episode = (f"learn-{size}-{limit}-{delays}", 0)
                    live = learner.begin_turn(episode, 1, sit)
                    got = learner.choose(live, 1, features, set(STYLES), {s: 0.0 for s in STYLES})
                    self.assertIsNotNone(got)
                    learner.executed(live, got[1], got[0])
                    learner.finish(episode, 0)
                self.assertGreater(learner.c["updates_applied"], 0)
                self.assertEqual(learner.services["chronos.style"].config.schema_fingerprint, schema_fingerprint())
            finally:
                learner.close()
                if brain.tactics.repo is not None:
                    brain.tactics.repo.close()
                brain.bridge.close()

    def test_opponent_temporal_preferences_roundtrip_and_ruleset_separation(self):
        m = match(R.Rules(tactical_delays=True))
        model = OpponentModel("opponent")
        plan = [R.DELAY, (9, 63)]
        model.observe(m.state, 1, plan)
        loaded = OpponentModel("opponent", model.to_json())
        self.assertEqual(loaded.to_json(), model.to_json())
        self.assertEqual(loaded.order_counts[0][-1], 1)
        self.assertEqual(loaded.formation_counts["classic"], 1)
        self.assertNotEqual(opponent_key(m, 0), opponent_key(match(R.Rules(moves_per_turn=6)), 0))
        for seed in range(100):
            R.validate_plan(m.state, 1, loaded.sample_plan(m.state, 1, random.Random(seed)))

    def test_live_batch_supports_combined_rules_and_custom_selfplay(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = BatchConfig(games=2, sizes=(9,), opponents=("self",), mode="off", samples=3, per_style=1, think_ms=80,
                              max_turns=4, moves_per_turn=6, tactical_delays=True, formations=("custom", "central_concentration"),
                              custom_slots=(1, 0, 2, 3, 4, 5, 6, 8, 7))
            report = run_batch(cfg, Path(directory))
            self.assertEqual(len(report["records"]), 2)
            self.assertEqual(report["config"]["moves_per_turn"], 6)

    def test_slai_reads_an_opponent_plan_that_contains_a_delay(self):
        """Regression: the revealed plan of a resolved turn holds ``delay`` entries, which the opponent reader must accept (it used to reject them as pieces)."""
        with tempfile.TemporaryDirectory() as directory:
            brain, store = make_brain(Path(directory), learning="train", think_ms=80, samples=4, per_style=1)
            rules = R.Rules(moves_per_turn=5, tactical_delays=True)
            m = Match("delay-read", "player-slai", rules, seats_for("player-slai"), seed=5)
            m.begin_deployment()
            for side in (0, 1):
                m.submit_formation(side, R.formation_tiles(rules, side, "classic"))
            plan, _ = brain.decide_plan(m, 1)
            m.submit_plan(1, plan)
            base = build_plan(Ctx(m.state, 0), "core_rush", random.Random(0), noise=0.0, moves=4)
            delayed = next(iter(R.delay_variants(m.state, 0, base)))
            self.assertIn(R.DELAY, delayed)
            m.submit_plan(0, delayed)
            record = m.resolve()
            self.assertEqual(sum(1 for item in record["plans"][0] if item["piece"] == "delay"), 1)
            brain.observe(m, record)                                               # raised RuleError("'delay' is not a piece") before the fix
            self.assertIn("1", record["reads"])
            self.assertGreater(next(iter(store.values()))["delay_rate"], 0.1)


if __name__ == "__main__":
    unittest.main()

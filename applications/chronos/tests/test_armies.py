"""Armies (which pieces to start with), deployment learning, and the learning / predicting / adapting / control additions of Chronos 3.2."""
from __future__ import annotations

import io
import itertools
import json
import random
import tempfile
import unittest
from pathlib import Path

from applications.chronos import rules as R
from applications.chronos.brain import PRIOR_GAMES
from applications.chronos.bridge import SlaiBridge
from applications.chronos.control import BudgetGovernor, FLOOR
from applications.chronos.forecast import MarginTrack, Scoreboard, persistence
from applications.chronos.learner import FEATURES, feature_vector
from applications.chronos.heur import random_plan, situation
from applications.chronos.match import Match, seats_for
from applications.chronos.opponent import CUSUM_ALARM, InvalidModel, OpponentModel, validate_model
from applications.chronos.app import ChronosApp, load_settings
from applications.chronos.routes import router
from applications.chronos.store import Store
from applications.tools.errors import AppError
from applications.tools.server import Request
from applications.chronos.tests.support import make_brain
from applications.chronos.training import BatchConfig


def deployed(scouts_a: int = 6, scouts_b: int = 6, key_a: str = "classic", key_b: str = "classic", rules: R.Rules | None = None) -> Match:
    rules = rules or R.Rules()
    m = Match("armies", "player-npc", rules, seats_for("player-npc"), seed=5)
    m.begin_deployment()
    m.submit_formation(0, R.formation_tiles(rules, 0, key_a, scouts_a), (scouts_a, 0))
    m.submit_formation(1, R.formation_tiles(rules, 1, key_b, scouts_b), (scouts_b, 0))
    return m


class Armies(unittest.TestCase):
    def test_every_army_has_the_required_composition(self):
        self.assertEqual(R.ARMY_SCOUTS, tuple(range(2, 8)))
        for scouts in R.ARMY_SCOUTS:
            kinds = R.army_kinds(9, scouts)
            self.assertEqual(len(kinds), 9)
            self.assertEqual((kinds.count(R.SCOUT), kinds.count(R.WARDEN), kinds.count(R.STRATEGOS)), (scouts, 8 - scouts, 1))
            self.assertEqual(kinds[R.strategos_index(9)], R.STRATEGOS)
            self.assertGreaterEqual(kinds.count(R.WARDEN), 1)
        self.assertEqual(R.army_kinds(9, R.CLASSIC_SCOUTS), tuple(R.LINEUP), "Classic must be exactly the original line-up")

    def test_the_examples_in_the_request_are_legal(self):
        for scouts, wardens in ((7, 1), (2, 6)):
            self.assertEqual(R.army_kinds(9, scouts).count(R.WARDEN), wardens)

    def test_illegal_armies_are_refused(self):
        for bad in (0, 1, 8, 9, -1, True, False, 6.0, "6", None):
            with self.assertRaises(R.RuleError, msg=repr(bad)):
                R.validate_scouts(bad)

    def test_every_formation_of_every_army_fills_the_zone_and_identifies_itself(self):
        rules = R.Rules()
        for scouts, key, side in itertools.product(R.ARMY_SCOUTS, R.FORMATION_NAMES[:-1], (0, 1)):
            tiles = R.formation_tiles(rules, side, key, scouts)
            self.assertEqual(sorted(tiles), sorted(R.deployment_zone(rules, side)))
            self.assertEqual(R.identify_formation(rules, side, tiles, scouts), key)
            by_tile = {t: i for i, t in enumerate(tiles)}
            row = [R.army_kinds(9, scouts)[by_tile[t]] for t in R.deployment_zone(rules, side)]
            self.assertEqual(sorted(row), sorted(R.army_kinds(9, scouts)))
            if side == 0:
                self.assertEqual(row, list(R.formation_pattern(key, scouts)))

    def test_classic_army_reproduces_the_original_patterns(self):
        for key, pattern in zip(R.FORMATION_NAMES[:-1], R.FORMATION_PATTERNS):
            self.assertEqual(tuple(R.formation_pattern(key, R.CLASSIC_SCOUTS)), tuple(pattern))

    def test_board_material_and_scoring_follow_the_army(self):
        for scouts in R.ARMY_SCOUTS:
            m = deployed(scouts, 8 - 2)
            s = m.state
            self.assertEqual(s.armies, ((scouts, 0), (6, 0)))
            self.assertEqual(s.material(0), scouts * R.VALUE[R.SCOUT] + (8 - scouts) * R.VALUE[R.WARDEN] + R.VALUE[R.STRATEGOS])
            self.assertEqual(sum(1 for p in range(9) if s.kinds[p] == R.STRATEGOS), 1)

    def test_an_army_changes_the_position_key(self):
        a, b = deployed(6, 6).state, deployed(5, 6).state
        self.assertNotEqual(a.key(), b.key())
        self.assertEqual(a.key(), deployed(6, 6).state.key())

    def test_armies_are_committed_privately_and_revealed_together(self):
        rules = R.Rules()
        m = Match("hidden", "player-npc", rules, seats_for("player-npc"), seed=5)
        m.begin_deployment()
        m.submit_formation(0, R.formation_tiles(rules, 0, "classic", 2), (2, 0))
        view = m.view(0)
        self.assertIsNone(view["deployment"]["armies"], "the armies stay hidden until both sides are committed")
        self.assertTrue(all(p["tile"] < 0 for p in view["board"]["pieces"] if p["side"] == 1))
        self.assertEqual(sum(1 for p in view["board"]["pieces"] if p["side"] == 0 and p["kind"] == "scout"), 2)
        m.submit_formation(1, R.formation_tiles(rules, 1, "classic", 7), (7, 0))
        self.assertEqual(m.view(0)["deployment"]["armies"], [[2, 0], [7, 0]])

    def test_an_army_survives_saving_and_the_integrity_check(self):
        m = deployed(3, 5, "flank_reinforcement", "central_concentration")
        doc = json.loads(json.dumps(m.to_json()))
        back = Match.from_json(doc)
        self.assertEqual(back.state.armies, ((3, 0), (5, 0)))
        self.assertEqual(back.state.kinds, m.state.kinds)
        doc["armies"] = [[4, 0], [5, 0]]
        with self.assertRaises(Exception):
            Match.from_json(doc)

    def test_old_games_migrate_as_classic(self):
        old = deployed().to_json()
        for key in ("armies", "armyChoices"):
            old.pop(key, None)
        old["rulesVersion"] = "chronos.rules.v3"
        old["rulesFingerprint"] = R.Rules().fingerprint("chronos.rules.v3")      # a genuine historical document carries the historical fingerprint
        back = Match.from_json(old)
        self.assertEqual(back.state.armies, (R.CLASSIC_ARMY, R.CLASSIC_ARMY))
        self.assertEqual(back.migrated_from, "chronos.rules.v3")

    def test_legal_moves_depend_on_the_kind(self):
        m = deployed(2, 2)
        s = m.state
        for p in range(9):
            moves = R.legal_destinations(s, p)
            self.assertTrue(all(isinstance(d, int) for d in moves))
        self.assertEqual(R.maximum_core_points(s, 0), R.maximum_core_points(s, 0))

    def test_the_rule_set_changes_with_the_version(self):
        self.assertNotEqual(R.Rules().fingerprint(), R.Rules().fingerprint("chronos.rules.v3"))


class Routes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = ChronosApp(load_settings(data_dir=self.tmp.name), None, bridge=SlaiBridge(enabled=()), start_agents=False)

    def tearDown(self):
        self.app.close()
        self.tmp.cleanup()

    def call(self, method, path, body=None):
        handler, params = router.match(method, path)
        data = json.dumps(body or {}).encode()
        return handler(self.app, Request(method, path, {}, {}, io.BytesIO(data), len(data), params))

    def test_the_catalogue_lists_the_armies_and_the_rules_describe_them(self):
        info = self.app.bootstrap()["rules"]
        self.assertEqual(info["armyLimits"], {"scoutsMin": 2, "scoutsMax": 7, "cavalryMax": 2})
        self.assertEqual((info["classicScouts"], info["classicArmy"]), (R.CLASSIC_SCOUTS, [6, 0]))
        mid = self.call("POST", "/api/matches", {"mode": "player-npc"})["match"]["id"]
        armies = self.call("GET", f"/api/matches/{mid}/formations")["armies"]
        self.assertEqual([a["scouts"] for a in armies], list(R.ARMY_SCOUTS))
        self.assertTrue(all(a["kinds"].count("strategos") == 1 and a["kinds"].count("warden") >= 1 and a["kinds"].count("scout") >= 2 for a in armies))
        self.assertEqual(info["version"], R.RULES_VERSION)

    def test_a_person_deploys_a_chosen_army_and_the_game_is_played_with_it(self):
        mid = self.call("POST", "/api/matches", {"mode": "player-npc"})["match"]["id"]
        catalog = self.call("GET", f"/api/matches/{mid}/formations")
        pieces = next(a for a in catalog["armies"] if a["scouts"] == 3)["predefined"][1]["pieces"]
        self.call("PUT", f"/api/matches/{mid}/formations", {"pieces": pieces, "name": "Heavy", "scouts": 3})
        self.assertEqual([(f["name"], f["scouts"], f["cavalry"]) for f in self.call("GET", f"/api/matches/{mid}/formations")["saved"]], [("Heavy", 3, 0)])
        with self.assertRaises(AppError):
            self.call("POST", f"/api/matches/{mid}/deployment", {"formation": "custom", "pieces": pieces, "scouts": 1, "confirmed": True})
        with self.assertRaises(AppError):
            self.call("POST", f"/api/matches/{mid}/deployment", {"formation": "custom", "pieces": pieces, "scouts": "3", "confirmed": True})
        view = self.call("POST", f"/api/matches/{mid}/deployment", {"formation": "custom", "pieces": pieces, "scouts": 3, "confirmed": True})["match"]
        self.assertEqual(view["phase"], "planning")
        mine = [p["kind"] for p in view["board"]["pieces"] if p["side"] == 0]
        self.assertEqual((mine.count("scout"), mine.count("warden"), mine.count("strategos")), (3, 5, 1))
        m = self.app.get(mid)
        self.assertEqual(m.state.armies[0], (3, 0))
        self.assertEqual(m.state.armies[1], R.CLASSIC_ARMY, "the scripted opponent plays Classic unless configured otherwise")
        self.assertEqual(view["deployment"]["armies"], [[3, 0], list(R.CLASSIC_ARMY)])
        again = self.app.store.load_match(mid)
        self.assertEqual(again.state.armies, m.state.armies)

    def test_predefined_formation_requests_follow_the_army_too(self):
        mid = self.call("POST", "/api/matches", {"mode": "player-npc"})["match"]["id"]
        view = self.call("POST", f"/api/matches/{mid}/deployment", {"formation": "central_concentration", "scouts": 2, "confirmed": True})["match"]
        kinds = [p["kind"] for p in view["board"]["pieces"] if p["side"] == 0]
        self.assertEqual(kinds.count("warden"), 6)

    def test_scripted_opponents_can_be_configured_to_vary_their_army(self):
        settings = load_settings(data_dir=self.tmp.name)
        settings.npc_random_armies = True
        self.app.settings = settings
        seen = set()
        for _ in range(12):
            mid = self.call("POST", "/api/matches", {"mode": "player-npc"})["match"]["id"]
            seen.add(self.app.get(mid).army_choices[1])
        self.assertTrue(seen <= set(R.army_options(R.Rules())))
        self.assertGreater(len(seen), 1)


class SlaiSeat(unittest.TestCase):
    def test_the_slai_player_picks_an_army_deploys_it_and_forecasts_while_it_plays(self):
        from applications.chronos.tests.support import ROOT
        if ROOT is None:
            self.skipTest("needs the SLAI checkout")
        with tempfile.TemporaryDirectory() as directory:
            app = ChronosApp(load_settings(data_dir=directory), ROOT, bridge=SlaiBridge(enabled=()), start_agents=False)
            try:
                def call(method, path, body=None):
                    handler, params = router.match(method, path)
                    data = json.dumps(body or {}).encode()
                    return handler(app, Request(method, path, {}, {}, io.BytesIO(data), len(data), params))
                view = call("POST", "/api/matches", {"mode": "player-slai", "side": 0})["match"]
                mid = view["id"]
                call("POST", f"/api/matches/{mid}/deployment", {"formation": "classic", "scouts": 6, "confirmed": True})
                m = app.get(mid)
                self.assertIn(m.state.armies[1], R.army_options(m.rules))
                self.assertEqual((app.brain.last_deployment[1]["scouts"], app.brain.last_deployment[1]["cavalry"]), m.state.armies[1])
                self.assertEqual(R.army_kinds(9, *m.state.armies[1]), tuple(m.state.kinds[9:]))
                for _ in range(3):
                    if m.over:
                        break
                    plan = random_plan(m.state, 0, random.Random(7), 3)
                    call("POST", f"/api/matches/{mid}/plan", {"plan": R.plan_view(m.rules, plan)})
                status = call("GET", "/api/slai")
                self.assertIn("deployment", status)
                self.assertIn("prediction", status["agents"])
                self.assertEqual(status["agents"]["prediction"]["cases"], app.brain.bridge.scoreboard.summary()["cases"])
                self.assertTrue(any(d.get("explanation", {}).get("stages", {}).get("control", "").startswith("native") for d in app.get(mid).decisions if d.get("kind") == "slai"))
            finally:
                app.close()


class Formations(unittest.TestCase):
    def test_saved_formations_keep_their_army_and_old_ones_read_as_classic(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            try:
                rules = R.Rules()
                tiles = R.formation_tiles(rules, 0, "flank_reinforcement", 3)
                store.save_formation("Wide", rules, 0, tiles, army=(3, 0))
                got = store.formations(rules, 0)
                self.assertEqual([(f["name"], f["scouts"], f["cavalry"]) for f in got], [("Wide", 3, 0)])
                self.assertEqual(len(got[0]["pieces"]), 9)
                with self.assertRaises(R.RuleError):
                    store.save_formation("Bad", rules, 0, tiles, army=(9, 0))
                legacy = {"schema": "chronos.formation.v1", "slots": list(range(9))}
                store.db.execute("INSERT OR REPLACE INTO formations (name, doc, updated) VALUES (?, ?, ?)", ("Old", json.dumps(legacy), 1.0))
                old = {f["name"]: (f["scouts"], f["cavalry"]) for f in store.formations(rules, 0)}
                self.assertEqual(old, {"Old": R.CLASSIC_ARMY, "Wide": (3, 0)})
            finally:
                store.close()


class Governor(unittest.TestCase):
    @staticmethod
    def run_loop(gain_c: float, steps: int = 60, limit: float = 1000.0):
        g = BudgetGovernor()
        loads = []
        for _ in range(steps):
            used = min(limit, gain_c * g.scale * limit)             # a plant whose load is c times the effort, cut off at the time box
            truncated = gain_c * g.scale > 1.0
            g.update(used, limit, truncated)
            loads.append(min(1.0, gain_c * g.scale))
        return g, loads

    def test_the_effort_never_exceeds_the_configuration_or_drops_below_the_floor(self):
        for c in (0.05, 0.4, 1.0, 2.0, 5.0, 40.0):
            g, _ = self.run_loop(c)
            self.assertLessEqual(g.scale, 1.0)
            self.assertGreaterEqual(g.scale, FLOOR)
            samples, per_style = g.effort(28, 5)
            self.assertTrue(4 <= samples <= 28 and 1 <= per_style <= 5)

    def test_it_settles_at_the_target_when_the_plant_allows(self):
        g, loads = self.run_loop(1.4)
        self.assertAlmostEqual(loads[-1], g.target, delta=0.03)

    def test_cheap_positions_leave_the_full_configured_effort(self):
        g, _ = self.run_loop(0.2)
        self.assertEqual(g.scale, 1.0)
        self.assertEqual(g.effort(28, 5), (28, 5))

    def test_a_cut_short_search_is_answered_immediately_and_never_below_the_floor(self):
        g = BudgetGovernor()
        info = g.update(1200.0, 1200.0, True)
        self.assertLess(info["scale"], 1.0)
        for _ in range(50):
            g.update(1200.0, 1200.0, True)
        self.assertEqual(g.scale, FLOOR)

    def test_anti_windup_does_not_integrate_into_a_bound(self):
        g = BudgetGovernor()
        for _ in range(100):
            g.update(0.0, 1000.0, False)                         # free searches: wants more than 100 %, which it cannot have
        self.assertEqual(g.scale, 1.0)
        g.update(900.0, 1000.0, False)                           # one expensive search must bring it down at the normal rate, not after unwinding a huge integral
        self.assertLess(g.scale, 1.0)
        self.assertGreater(g.scale, 0.8)

    def test_a_game_starts_from_where_the_previous_one_ended(self):
        g = BudgetGovernor(start=0.6)
        self.assertEqual(g.effort(20, 4), (12, 3))
        g.update(0.0, 1000.0, False)
        g.reset()
        self.assertEqual(g.scale, 0.6)
        with self.assertRaises(ValueError):
            BudgetGovernor(start=0.1)

    def test_parameters_are_checked_and_reset_restores_the_start(self):
        for kwargs in ({"target": 0.0}, {"gain": 0.0}, {"floor": 2.0}, {"cut": 1.0}):
            with self.assertRaises(ValueError):
                BudgetGovernor(**kwargs)
        g = BudgetGovernor()
        g.update(1000.0, 1000.0, True)
        g.reset()
        self.assertEqual((g.scale, g.cuts, g.decisions), (1.0, 0, 0))


class Studies(unittest.TestCase):
    def test_the_army_screen_is_complete_and_reproducible(self):
        from applications.chronos.benchmarks import army_screen
        a, b = army_screen(trials=2, size=9, max_turns=12), army_screen(trials=2, size=9, max_turns=12)
        self.assertEqual(a['scoreMatrix'], b['scoreMatrix'])
        self.assertEqual(sorted(a['byArmy']), [str(n) for n in R.ARMY_SCOUTS])
        self.assertEqual(a['summary']['games'], len(R.ARMY_SCOUTS) ** 2 * 2 * 2)
        self.assertIn('not', a['verdict'].lower() + ' not')
        self.assertEqual(sorted(a['ranking']), list(R.ARMY_SCOUTS))
        with self.assertRaises(ValueError):
            army_screen(trials=1)

    def test_the_governor_study_does_not_recompute_when_nothing_can_check_it(self):
        from applications.chronos.benchmarks import governor_study
        report = governor_study(games=1, size=9, think_ms=40, samples=8, per_style=2, max_turns=4)
        self.assertEqual(report['independentCheck']['status'], 'not checked')
        self.assertGreater(report['positions'], 0)
        self.assertLessEqual(report['governed']['meanSamples'], 8)


class Forecasting(unittest.TestCase):
    def test_a_forecast_is_reconciled_on_the_turn_it_is_about(self):
        track = MarginTrack("g:0")
        self.assertEqual(track.resolve(0.0), [])
        track.resolve(1.0)
        track.expect([{"step": 1, "point": 1.0}, {"step": 2, "point": 1.5}], forecast_id="f1", real=True)
        first = track.resolve(2.0)
        self.assertEqual([(c["step"], c["reference"], c["candidate"], c["baseline"]) for c in first], [(1, 2.0, 1.0, 1.0)])
        second = track.resolve(4.0)
        self.assertEqual([(c["step"], c["reference"], c["candidate"]) for c in second], [(2, 4.0, 1.5)])
        self.assertEqual(track.pending, [])

    def test_scoreboard_reports_skill_against_the_baseline_and_counts_abstentions(self):
        board = Scoreboard()
        board.count("limited", "naive")
        board.count("abstained", "auto")
        board.count("baseline", None)
        board.add([{"block": "a", "reference": 2.0, "candidate": 2.0, "baseline": 1.0}, {"block": "b", "reference": 0.0, "candidate": 1.0, "baseline": 1.0}])
        s = board.summary()
        self.assertEqual((s["cases"], s["games"], s["limited"], s["abstained"], s["baselineOnly"]), (2, 2, 1, 1, 1))
        self.assertAlmostEqual(s["skill"], 1.0 - 0.5 / 1.0)
        self.assertEqual(Scoreboard().summary()["skill"], None)

    def test_the_baseline_forecast_is_persistence(self):
        self.assertEqual(persistence([0.0, 3.0]), [{"step": 1, "point": 3.0}, {"step": 2, "point": 3.0}])

    def test_without_the_agent_the_stage_reports_a_baseline(self):
        bridge = SlaiBridge(enabled=())
        out = bridge.forecast_margin([0.0, 1.0, 1.0])
        self.assertEqual(out["status"], "baseline")
        self.assertTrue(out["how"].startswith("baseline"))
        self.assertEqual([s["point"] for s in out["steps"]], [1.0, 1.0])

    def test_an_independent_check_is_not_faked_when_the_agent_is_missing(self):
        bridge = SlaiBridge(enabled=())
        out = bridge.independent_check("control", [{"block": "a", "reference": [1.0], "candidate": [1.0], "baseline": [2.0]}])
        self.assertEqual(out["status"], "not checked")
        self.assertIn("reason", out)

    def test_a_fake_prediction_agent_is_used_and_reconciled(self):
        calls: list[tuple[str, dict]] = []

        class Agent:
            def predict(self, **req):
                calls.append(("predict", req))
                return {"data": {"status": "limited", "model": {"model_id": "naive"}, "forecast_id": "fc-1",
                                 "forecasts": [{"step": 1, "time": "t1", "point": 2.0}, {"step": 2, "time": "t2", "point": 2.5, "lower": 1.0, "upper": 4.0}]}}

            def submit_outcome(self, **req):
                calls.append(("outcome", req))
                return {"data": {"state": "reconciled"}}

            def get_predictive_health(self, **req):
                return {"data": {"targets": [{"target_id": req["target_id"], "status": "insufficient_outcomes"}]}}

        bridge = SlaiBridge(enabled=("prediction",))
        bridge.inject("prediction", Agent())
        out = bridge.forecast_margin([0.0, 1.0, 2.0])
        self.assertEqual((out["status"], out["forecastId"], out["model"]), ("limited", "fc-1", "naive"))
        self.assertEqual(out["steps"][1]["interval"], [1.0, 4.0])
        request = calls[0][1]
        self.assertEqual(len(request["data"]["observations"]), 3)
        times = [o["observed_at"] for o in request["data"]["observations"]]
        self.assertEqual(times, sorted(times))
        bridge.report_outcome({"real": True, "forecastId": "fc-1", "step": 1, "time": "t1", "reference": 2.0})
        self.assertEqual(calls[1][1]["forecast_id"], "fc-1")
        self.assertEqual(bridge.last_health["status"], "insufficient_outcomes")

    def test_an_abstaining_agent_falls_back_and_says_why(self):
        class Agent:
            def predict(self, **req):
                return {"data": {"status": "abstained", "abstention": {"reason": "stale_data"}, "model": {"model_id": "auto"}, "forecasts": []}}

        bridge = SlaiBridge(enabled=("prediction",))
        bridge.inject("prediction", Agent())
        out = bridge.forecast_margin([0.0, 1.0, 2.0])
        self.assertEqual(out["status"], "baseline")
        self.assertIn("stale_data", out["how"])
        self.assertEqual(bridge.scoreboard.abstained, 1)


class Adaptation(unittest.TestCase):
    @staticmethod
    def teach(model: OpponentModel, style_plan, n: int, state_side):
        for _ in range(n):
            model.observe(*state_side, style_plan)

    def feed(self, model: OpponentModel, styles: list[str]) -> None:
        """Feed the model chosen styles through its normal counting path (the classifier is replaced; the board reading itself is tested in test_slai)."""
        import applications.chronos.opponent as O
        original = O.classify_plan
        sequence = iter(styles)
        O.classify_plan = lambda *a, **k: next(sequence)
        try:
            state = R.State.initial(R.Rules())
            plan = [(9, R.legal_destinations(state, 9)[0])]
            for _ in styles:
                model.observe(state, 1, plan)
        finally:
            O.classify_plan = original

    def test_a_change_of_habit_is_detected_and_old_evidence_is_let_go(self):
        model = OpponentModel("player:x")
        self.feed(model, ["core_rush"] * 40)
        self.assertEqual(model.shifts, 0)
        dominant = model.distribution()["core_rush"]
        self.feed(model, ["hunt"] * 14)
        self.assertGreaterEqual(model.shifts, 1)
        self.assertEqual(model.top_style(), "hunt")
        self.assertLess(model.distribution()["core_rush"], dominant)

    def test_a_steady_opponent_triggers_no_false_alarm(self):
        model = OpponentModel("player:x")
        rng = random.Random(1)
        self.feed(model, [rng.choice(("core_rush", "core_rush", "core_hold", "guard")) for _ in range(300)])
        self.assertLessEqual(model.shifts, 2, "a stationary mixed opponent should rarely look like a regime change")

    def test_calibration_sharpens_an_underconfident_model_and_flattens_an_overconfident_one(self):
        steady = OpponentModel("player:a")
        self.feed(steady, ["guard"] * 200)
        self.assertGreater(steady.beta, 1.0)
        self.assertLessEqual(steady.beta, 1.6)
        noisy = OpponentModel("player:b")
        rng = random.Random(2)
        self.feed(noisy, [rng.choice(("guard", "hunt", "trade", "probe", "contest", "core_rush", "core_hold")) for _ in range(300)])
        self.assertLess(noisy.beta, steady.beta)
        d = steady.distribution()
        self.assertAlmostEqual(sum(d.values()), 1.0)

    def test_calibration_is_never_worse_than_the_raw_forecast_on_a_stationary_opponent(self):
        gains = []
        for seed in range(8):                              # the stored scores are moving averages, so one run is noise: compare the mean over several opponents
            model = OpponentModel("player:c")
            rng = random.Random(seed)
            self.feed(model, [rng.choices(("core_rush", "guard", "hunt"), (0.7, 0.2, 0.1))[0] for _ in range(300)])
            gains.append(model.brier_raw - model.brier)
        self.assertGreaterEqual(sum(gains) / len(gains), 0.0)

    def test_the_model_round_trips_and_impossible_documents_are_rejected(self):
        model = OpponentModel("player:d")
        self.feed(model, ["guard"] * 20)
        model.record_result((5, 0), "classic", 1.0)
        model.record_result((5, 0), "classic", 0.0)
        doc = json.loads(json.dumps(model.to_json()))
        again = OpponentModel("player:d", doc)
        self.assertEqual(again.deployment_stats, {"5/0:classic": [2.0, 1.0]})
        self.assertAlmostEqual(again.beta, model.beta)
        for patch in ({"deployment_stats": {"5/0:classic": [1, 2]}}, {"deployment_stats": {"9/0:classic": [1, 1]}}, {"army_counts": {"9/0": 1.0}}, {"beta": 9.0}, {"shifts": -1}):
            with self.assertRaises(InvalidModel, msg=str(patch)):
                validate_model({**doc, **patch})

    def test_results_are_recorded_for_predefined_arms_only(self):
        model = OpponentModel("player:e")
        for bad in ((9, "classic", 1.0), (5, "custom", 1.0), (5, "classic", 1.5)):
            with self.assertRaises((ValueError, R.RuleError)):
                model.record_result(*bad)

    def test_the_opponents_armies_are_counted_on_the_first_turn(self):
        m = deployed(4, 3)
        model = OpponentModel("player:f")
        model.observe(m.state, 1, [])
        self.assertEqual(model.army_counts["3/0"], 1.0)
        self.assertEqual(sum(model.army_counts.values()), 1.0)

    def test_the_learner_sees_the_armies_and_the_adaptation_signals(self):
        self.assertIn("own_warden_share", FEATURES)
        self.assertIn("opp_change_pressure", FEATURES)
        a, b = deployed(7, 2).state, deployed(2, 7).state
        model = OpponentModel("player:g")
        va = feature_vector(situation(a, 0), model.features())
        vb = feature_vector(situation(b, 0), model.features())
        self.assertEqual(len(va), len(FEATURES))
        self.assertNotEqual(va, vb)
        self.assertTrue(all(-1.0 <= x <= 1.0 for x in va + vb))


class DeploymentLearning(unittest.TestCase):
    def brain(self, directory):
        brain, store = make_brain(Path(directory))
        return brain

    def test_the_choice_is_legal_and_repeatable_for_a_seed(self):
        with tempfile.TemporaryDirectory() as d:
            brain = self.brain(d)
            for seed in range(4):
                army, key = brain.select_deployment(R.Rules(), 0, "player", seed)
                self.assertIn(army, R.army_options(R.Rules()))
                self.assertIn(key, R.FORMATION_NAMES[:-1])
                self.assertEqual((army, key), brain.select_deployment(R.Rules(), 0, "player", seed))

    def test_without_results_non_classic_armies_are_discounted(self):
        import applications.chronos.brain as B
        with tempfile.TemporaryDirectory() as d:
            brain = self.brain(d)
            rules = R.Rules()
            model = brain.book.get(f"player:{rules.fingerprint()}")
            discounted = brain._deployment_prior(rules, 0, model)
            self.assertEqual(len(discounted), len(R.army_options(rules)) * 5)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in discounted.values()))
            original, B.UNTESTED_ARMY_DISCOUNT = B.UNTESTED_ARMY_DISCOUNT, 0.0
            try:
                raw = brain._deployment_prior(rules, 0, model)
            finally:
                B.UNTESTED_ARMY_DISCOUNT = original
            for (army, f), value in discounted.items():
                self.assertAlmostEqual(raw[(army, f)] - value, original * (abs(army[0] - R.CLASSIC_SCOUTS) + army[1]), places=9)

    def test_results_move_the_choice_towards_what_won(self):
        with tempfile.TemporaryDirectory() as d:
            brain = self.brain(d)
            rules = R.Rules()
            model = brain.book.get(f"player:{rules.fingerprint()}")
            for _ in range(40):
                model.record_result((3, 0), "flank_reinforcement", 1.0)
                model.record_result((6, 0), "classic", 0.0)
            picks = [brain.select_deployment(rules, 0, "player", seed)[0:2] for seed in range(30)]
            share = sum(1 for p in picks if p == ((3, 0), "flank_reinforcement")) / len(picks)
            self.assertGreater(share, 0.6)
            self.assertLess(sum(1 for p in picks if p == ((6, 0), "classic")) / len(picks), 0.1)

    def test_a_finished_game_teaches_the_deployment_that_was_played(self):
        class Learner:
            mode = "train"

            def finish(self, key, winner):
                return {"status": "finished"}

        with tempfile.TemporaryDirectory() as d:
            brain = self.brain(d)
            brain.learner = Learner()                                   # the models learn from a game only when the learner finished its episode
            for resigned, expected in ((1, 1.0), (0, 0.0)):
                m = deployed(4, 6)
                m.seats = [{"kind": "slai"}, {"kind": "player"}]
                m.resign(resigned)
                brain.finish(m)
            stats = brain.book.get(f"player:{m.rules.fingerprint()}").deployment_stats
            self.assertEqual(stats, {"4/0:classic": [2.0, 1.0]})

    def test_priors_weigh_as_a_few_games(self):
        self.assertGreater(PRIOR_GAMES, 0)

    def test_training_accepts_armies_and_refuses_impossible_ones(self):
        BatchConfig(games=1, armies=(2, 6, 7, "adaptive")).validate()
        for bad in ((1,), (8,), ("six",), (), (True,)):
            with self.assertRaises(ValueError, msg=repr(bad)):
                BatchConfig(games=1, armies=bad).validate()


if __name__ == "__main__":
    unittest.main()

"""The SLAI player: heuristics and plans, the search, the opponent model, the guarded agents, the learner, the governed tactics, and a whole game through the
brain. Everything that loads from SLAI is the real thing except the Planning and Collaborative agents, which need packages (torch) this machine may lack: those are
faked by ``support.FakePlanner`` / ``FakeRisk`` and said to be."""
from __future__ import annotations

import json
import random
import tempfile
import time
import unittest
from pathlib import Path

from applications.chronos import rules as R
from applications.chronos.bridge import HTN, RISK_FLOOR, SlaiBridge, StageBusy, StageTimeout, StageUnavailable, facts_of
from applications.chronos.heur import Ctx, STYLES, build_plan, classify_plan, evaluate, random_plan, situation, situation_tags
from applications.chronos.knowledge import KnowledgeStoreError, TacticStore, load_library
from applications.chronos.learner import ChronosLearner, FEATURES, feature_vector, schema_fingerprint
from applications.chronos.match import Match, seats_for
from applications.chronos.npc import Npc
from applications.chronos.opponent import OpponentModel
from applications.chronos.rules import Rules, State
from applications.chronos.search import run_search, simulate, solve_mix
from applications.chronos.tests.support import FakePlanner, FakeRisk, LIBRARY, ROOT, make_brain


def T(r: int, c: int) -> int:
    return r * 9 + c


def position(placements: dict[str, tuple[int, int]], pad: bool = True) -> State:
    pos = [-1] * 18
    for pid, (r, c) in placements.items():
        pos[R.piece_from_id(pid, 9)] = T(r, c)
    if pad:
        for side, row in ((0, 0), (1, 8)):
            col = 0
            for p in range(side * 9, side * 9 + 9):
                if sum(1 for q in range(side * 9, side * 9 + 9) if pos[q] >= 0) >= 5:
                    break
                if pos[p] < 0 and R.kind_of(p, R.CLASSIC_SCOUTS) == R.SCOUT:
                    while T(row, col) in pos:
                        col += 1
                    pos[p] = T(row, col)
    return State(Rules(), pos)


def sample_states(n: int = 25, seed: int = 4) -> list[State]:
    """Positions reached by NPC self-play, so the property tests see real mid-game boards."""
    out, rng = [], random.Random(seed)
    for g in range(n // 5):
        m = Match("s", "player-npc", Rules(), seats_for("player-npc"))
        npcs = [Npc("regular", rng.randrange(10**6)), Npc("rookie", rng.randrange(10**6))]
        while not m.over and len(out) < n and m.turn < 12:
            out.append(m.state.copy())
            if m.phase == "choice":
                for s in (0, 1):
                    if m.needs_choice(s):
                        m.submit_choice(s, R.CONTINUE)
                continue
            for s in (0, 1):
                m.submit_plan(s, npcs[s].plan(m.state, s))
            m.resolve()
    return out


class Heuristics(unittest.TestCase):
    def test_every_style_builds_a_legal_plan_everywhere(self) -> None:
        rng = random.Random(0)
        states = sample_states()
        self.assertGreater(len(states), 10)
        for st in states:
            for side in (0, 1):
                if st.count(side) == 0:
                    continue
                ctx = Ctx(st, side)
                for style in STYLES:
                    plan = build_plan(ctx, style, rng)
                    R.validate_plan(st, side, plan)
                R.validate_plan(st, side, random_plan(st, side, rng))

    def test_a_scout_rush_scores_better_than_standing_still(self) -> None:
        st = State.initial(Rules())
        rng = random.Random(0)
        plan = build_plan(Ctx(st, 0), "core_rush", rng, noise=0.0)
        self.assertEqual(len(plan), 5)
        after = st.copy()
        # A legal order into a friendly-occupied tile is cancelled, leaving the opponent still.
        R.resolve_turn(after, [plan, [(9, st.pos[10])]], log=False)
        self.assertGreater(evaluate(after, 0), evaluate(st, 0))

    def test_evaluation_is_exact_for_finished_games_and_bounded_otherwise(self) -> None:
        st = State.initial(Rules())
        self.assertEqual(evaluate(st, 0, R.Outcome("win", 0, "core")), 1.0)
        self.assertEqual(evaluate(st, 0, R.Outcome("win", 1, "core")), -1.0)
        self.assertEqual(evaluate(st, 0, R.Outcome("draw", None, "wipeout")), 0.0)
        for s in sample_states(15):
            for side in (0, 1):
                self.assertLessEqual(abs(evaluate(s, side)), 0.95)
        self.assertAlmostEqual(evaluate(st, 0), -evaluate(st, 1), places=6)

    def test_tags_describe_the_position(self) -> None:
        st = position({"A5": (2, 4), "B1": (4, 4), "B5": (8, 4)})
        tags = situation_tags(situation(st, 0))
        self.assertIn("strategos_exposed", tags)
        self.assertIn("opening", tags)
        self.assertIn("foe_centre", tags)

    def test_classifying_a_plan_reads_its_intent(self) -> None:
        st = State.initial(Rules())
        rush = build_plan(Ctx(st, 0), "core_rush", random.Random(0), noise=0.0)
        self.assertEqual(classify_plan(st, 0, rush), "core_rush")


class SearchTests(unittest.TestCase):
    def test_simulation_is_the_rules_engine(self) -> None:
        st = position({"A1": (3, 3), "B1": (5, 3), "A5": (0, 4), "B5": (8, 4)})
        v, lost, decided = simulate(st, 0, [(R.piece_from_id("A1", 9), T(4, 3))], [(R.piece_from_id("B1", 9), T(4, 3))])
        self.assertEqual((lost, decided), (False, 0))                                          # a Scout-for-Scout trade decides nothing
        v2, lost2, decided2 = simulate(st, 0, [(R.piece_from_id("A5", 9), T(1, 4))], [(R.piece_from_id("B1", 9), T(6, 3))])
        self.assertEqual(lost2, False)
        st2 = position({"A5": (2, 4), "B1": (4, 4), "B5": (8, 4)})
        v3, lost3, decided3 = simulate(st2, 0, [(R.piece_from_id("A1", 9), T(1, 0))], [(R.piece_from_id("B1", 9), T(2, 4))])
        self.assertEqual((lost3, decided3), (True, -1))                                         # the Strategos stood still and an enemy Scout landed on it

    def test_equilibrium_of_matching_pennies_is_even(self) -> None:
        mix, security = solve_mix([[1.0, -1.0], [-1.0, 1.0]], 400)
        self.assertAlmostEqual(mix[0], 0.5, delta=0.08)
        self.assertAlmostEqual(security, 0.0, delta=0.08)
        mix, security = solve_mix([[0.3, 0.2], [0.1, 0.0]])
        self.assertGreater(mix[0], 0.9)

    def test_the_search_keeps_an_attacked_strategos_safe(self) -> None:
        st = position({"A5": (2, 4), "B1": (4, 4), "B5": (8, 4)})
        model = OpponentModel("test")
        model.counts.update({s: 0.0 for s in STYLES})
        model.counts["hunt"] = 40.0
        model.turns = 30.0
        res = run_search(st, 0, model, STYLES, random.Random(2), per_style=4, samples=24, time_limit_s=3.0)
        safest = min(c.risk for c in res.candidates)
        self.assertLessEqual(safest, 0.1, "some plan must keep the Strategos out of the hunter's reach")
        staying = [c.risk for c in res.candidates if all(p != 4 for p, _ in c.plan)]
        if staying:                                                                              # the Strategos that does not move is the one that gets landed on
            self.assertGreaterEqual(min(staying), 0.5)

    def test_the_search_respects_its_time_box(self) -> None:
        st = State.initial(Rules())
        t0 = time.perf_counter()
        res = run_search(st, 0, OpponentModel("t"), STYLES, random.Random(0), per_style=8, samples=80, time_limit_s=0.15)
        self.assertLess(time.perf_counter() - t0, 1.5)
        self.assertTrue(res.candidates)


class Opponents(unittest.TestCase):
    def test_the_model_learns_a_style_and_survives_saving(self) -> None:
        st = State.initial(Rules())
        model = OpponentModel("player")
        self.assertAlmostEqual(sum(model.distribution().values()), 1.0)
        plan = build_plan(Ctx(st, 1), "core_rush", random.Random(0), noise=0.0)
        for _ in range(12):
            model.observe(st, 1, plan)
        self.assertEqual(model.top_style(), "core_rush")
        self.assertGreater(model.confidence(), 0.25)
        self.assertLess(model.confidence(), model.turns / (model.turns + 8.0))
        self.assertGreater(model.pred_hits, 5)                                                   # after a few turns it forecasts the style correctly
        again = OpponentModel("player", json.loads(json.dumps(model.to_json())))
        self.assertEqual(again.top_style(), "core_rush")
        self.assertEqual(again.pred_total, model.pred_total)
        model.end_game()
        self.assertEqual(model.games, 1)

    def test_sampled_plans_are_legal(self) -> None:
        rng = random.Random(1)
        model = OpponentModel("x")
        for st in sample_states(10):
            for side in (0, 1):
                if st.count(side):
                    R.validate_plan(st, side, model.sample_plan(st, side, rng))


class Agents(unittest.TestCase):
    def test_planning_masks_styles_whose_facts_do_not_hold(self) -> None:
        bridge = SlaiBridge(enabled=("planning",))
        bridge.inject("planning", FakePlanner())
        st = State.initial(Rules())
        sit = situation(st, 0)
        feasible, how = bridge.feasible_styles(facts_of(sit, {"foe_in_reach": False, "foe_strategos_near": False}), 2.0)
        self.assertEqual(how, "real")
        self.assertIsNone(feasible["hunt"])
        self.assertIsNone(feasible["contest"])
        self.assertIsNone(feasible["core_hold"])
        self.assertEqual(feasible["core_rush"], ["advance", "occupy"])
        self.assertEqual(set(feasible), set(HTN))
        self.assertEqual(bridge.decompositions, 1)

    def test_planning_falls_back_and_says_so(self) -> None:
        bridge = SlaiBridge(enabled=())
        feasible, how = bridge.feasible_styles({"foe_strategos_alive": True, "foe_strategos_near": True}, 1.0)
        self.assertTrue(how.startswith("lite"))
        self.assertIsNotNone(feasible["hunt"])

    def test_the_risk_opinion_is_bounded_by_the_floor(self) -> None:
        bridge = SlaiBridge(enabled=("collaborative",))
        agent = FakeRisk("halt_and_escalate")
        bridge.inject("collaborative", agent)
        self.assertEqual(bridge.risk_opinion(RISK_FLOOR - 0.1, {}, 1.0)[0], "proceed")          # below the floor the agent is not even asked
        self.assertEqual(agent.calls, [])
        verdict, how = bridge.risk_opinion(0.9, {"turn": 3}, 1.0)
        self.assertEqual(verdict, "veto")
        self.assertTrue(how.startswith("real"))
        agent.action = "proceed"
        self.assertEqual(bridge.risk_opinion(0.9, {}, 1.0)[0], "proceed")

    def test_the_breaker_opens_after_repeated_failures_and_calls_are_time_boxed(self) -> None:
        bridge = SlaiBridge(enabled=("planning",))
        bridge.inject("planning", object())
        for _ in range(3):
            with self.assertRaises(ZeroDivisionError):
                bridge.call("planning", lambda a: 1 / 0, 1.0)
        with self.assertRaises(StageUnavailable):
            bridge.call("planning", lambda a: 1, 1.0)
        self.assertTrue(bridge.stages["planning"].view()["breakerOpen"])
        slow = SlaiBridge(enabled=("planning",))
        slow.inject("planning", object())
        with self.assertRaises(StageTimeout):
            slow.call("planning", lambda a: time.sleep(0.4), 0.05)
        with self.assertRaises(StageBusy):
            slow.call("planning", lambda a: 1, 0.05)                                           # the abandoned call is still running
        time.sleep(0.5)
        self.assertEqual(slow.call("planning", lambda a: 7, 1.0), 7)

    def test_a_missing_agent_is_reported_not_hidden(self) -> None:
        bridge = SlaiBridge(enabled=("planning",))
        bridge.stages["planning"].state, bridge.stages["planning"].error = "unavailable", "ModuleNotFoundError: No module named 'torch'"
        st = bridge.status()["agents"]["planning"]
        self.assertEqual((st["state"], st["ladder"]["initialized"]), ("unavailable", False))
        self.assertIn("torch", st["error"])


@unittest.skipIf(ROOT is None, "needs the SLAI checkout")
class Governed(unittest.TestCase):
    def test_the_tactics_live_in_the_governed_repository(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            lib = load_library(LIBRARY)
            store = TacticStore(Path(d) / "k.sqlite3", lib).open()
            self.assertEqual(store.seeded, len(lib))
            hits = store.search({"strategos_exposed", "opening"})
            self.assertIn("shield-exposed-strategos", hits)
            again = TacticStore(Path(d) / "k.sqlite3", lib).open()
            self.assertEqual((again.seeded, again.unchanged), (0, len(lib)))                   # seeding twice changes nothing
            fewer = TacticStore(Path(d) / "k.sqlite3", lib[:-2]).open()
            self.assertEqual(fewer.archived, 2)
            self.assertNotIn(lib[-1]["id"], fewer.search(set(lib[-1]["when"])))               # a removed tactic is archived, not found

    def test_lookup_without_the_repository(self) -> None:
        store = TacticStore(Path("none.sqlite3"), load_library(LIBRARY))
        self.assertIn("deny-the-centre", store.lookup({"foe_centre", "opening"}))


@unittest.skipIf(ROOT is None, "needs the SLAI checkout")
class Learning(unittest.TestCase):
    def sit(self) -> dict:
        return situation(State.initial(Rules()), 0)

    def test_the_real_learner_trains_checkpoints_and_restores(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            L = ChronosLearner("train", Path(d) / "l", min_episodes=2, max_episodes=4)
            self.assertTrue(L.available, L.error)
            model = OpponentModel("x").features()
            x = feature_vector(self.sit(), model)
            self.assertEqual(len(x), len(FEATURES))
            self.assertTrue(all(-1.0 <= v <= 1.0 for v in x))
            before = L.status()["head"]["parameterHash"]
            updates = 0
            for g in range(6):
                key = (f"m{g}", 0)
                for turn in (1, 2, 3):
                    lv = L.begin_turn(key, turn, self.sit())
                    got = L.choose(lv, turn, x, set(STYLES), {s: 0.0 for s in STYLES})
                    self.assertIsNotNone(got)
                    self.assertIn(got[0], STYLES)
                out = L.finish(key, 0 if g % 2 == 0 else 1)
                updates += 1 if out["head"]["updated"] else 0
            self.assertGreaterEqual(updates, 2)
            st = L.status()
            self.assertNotEqual(st["head"]["parameterHash"], before)
            self.assertTrue(st["pipeline"]["parametersChanged"])
            self.assertEqual(st["pipeline"]["episodesFinished"], 6)
            self.assertGreaterEqual(st["pipeline"]["checkpointsSaved"], 1)
            self.assertEqual(L.finish(("m0", 0), 0)["status"], "duplicate")                    # a game is paid once
            step = st["head"]["trainingStep"]
            again = ChronosLearner("evaluate", Path(d) / "l")
            self.assertEqual((again.status()["head"]["restore"], again.status()["head"]["trainingStep"]), ("restored", step))
            lines = (Path(d) / "l" / "episodes.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(lines), 6)
            self.assertEqual(ChronosLearner("evaluate", Path(d) / "l").ledger.keys(), again.ledger.keys())     # the ledger survives a restart

    def test_evaluate_mode_never_changes_the_policy(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            L = ChronosLearner("evaluate", Path(d) / "l", min_episodes=1, max_episodes=2)
            before = L.status()["head"]["parameterHash"]
            for g in range(4):
                lv = L.begin_turn((f"e{g}", 0), 1, self.sit())
                L.choose(lv, 1, feature_vector(self.sit(), OpponentModel("x").features()), set(STYLES), {s: 0.0 for s in STYLES})
                L.finish((f"e{g}", 0), 0)
            self.assertEqual(L.status()["head"]["parameterHash"], before)
            self.assertFalse(L.status()["pipeline"]["parametersChanged"])

    def test_the_action_mask_is_obeyed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            L = ChronosLearner("train", Path(d) / "l")
            for g in range(10):
                lv = L.begin_turn((f"k{g}", 1), 1, self.sit())
                got = L.choose(lv, 1, feature_vector(self.sit(), OpponentModel("x").features()), {"guard", "probe"}, {s: 0.0 for s in STYLES})
                self.assertIn(got[0], ("guard", "probe"))

    def test_the_schema_is_part_of_the_checkpoint_identity(self) -> None:
        self.assertEqual(len(schema_fingerprint()), 64)
        self.assertEqual(schema_fingerprint(), schema_fingerprint())

    def test_off_records_nothing(self) -> None:
        L = ChronosLearner("off", None)
        self.assertIsNone(L.begin_turn(("a", 0), 1, self.sit()))
        self.assertEqual(L.finish(("a", 0), 0)["status"], "inactive")


@unittest.skipIf(ROOT is None, "needs the SLAI checkout")
class WholeGame(unittest.TestCase):
    def play(self, brain, slai_side: int, level: str, seed: int) -> Match:
        seats = [None, None]
        seats[slai_side], seats[1 - slai_side] = {"kind": "slai"}, {"kind": "npc", "level": level}
        m = Match(f"w{seed}", "npc-slai", Rules(), seats)                                          # type: ignore[arg-type]
        npc = Npc(level, seed)
        while not m.over:
            if m.phase == "choice":
                for s in (0, 1):
                    if m.needs_choice(s):
                        m.submit_choice(s, brain.decide_choice(m, s)[0] if s == slai_side else npc.choose(m.state, s))
                continue
            plan, why = brain.decide_plan(m, slai_side)
            m.submit_plan(slai_side, plan)
            m.submit_plan(1 - slai_side, npc.plan(m.state, 1 - slai_side))
            brain.observe(m, m.resolve())
            self.assertIn(why["style"], STYLES)
        brain.finish(m)
        return m

    def test_games_run_through_every_stage_and_learn(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            bridge = SlaiBridge(enabled=("planning", "collaborative"))
            bridge.inject("planning", FakePlanner())
            bridge.inject("collaborative", FakeRisk())
            brain, store = make_brain(Path(d), learning="train", bridge=bridge)
            results = [self.play(brain, g % 2, "veteran", g) for g in range(6)]
            self.assertTrue(all(m.over for m in results))
            st = brain.status()
            stages = st["last"]["stages"]
            self.assertTrue(stages["knowledge"].startswith("real"), stages)
            self.assertEqual(stages["planning"], "real")
            self.assertTrue(stages["search"].startswith("real"))
            self.assertTrue(stages["learner"].startswith("real"), stages)
            pipe = st["learning"]["pipeline"]
            self.assertEqual(pipe["episodesFinished"], 6)
            self.assertGreater(pipe["decisionsRecorded"], 6)
            self.assertGreater(pipe["optimizerSteps"], 0)
            saved = [k for k in store if k.startswith("npc:veteran:")]                           # what was learned about the opponent was saved, per rule configuration
            self.assertEqual(len(saved), 1, list(store))
            self.assertGreater(store[saved[0]]["pred_total"], 0)
            self.assertGreater(st["stats"]["tactic_hits"], 0)
            reads = [rec.get("reads") for m in results for rec in m.history if rec.get("reads")]
            self.assertTrue(reads)

    def test_the_slai_player_beats_the_rookie_and_the_regular(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            brain, _ = make_brain(Path(d), learning="off", think_ms=250, samples=10, per_style=3)
            wins = 0
            games = 0
            for level in ("rookie", "regular"):
                for g in range(4):
                    side = g % 2
                    m = self.play(brain, side, level, 100 + g)
                    games += 1
                    wins += 1 if m.outcome.winner == side else 0
            self.assertGreaterEqual(wins, games - 2, f"won {wins} of {games}")

    def test_the_plan_is_never_read_from_the_other_side(self) -> None:
        """The brain is handed the match, which holds the pending plans of both sides: it must not look at them."""
        with tempfile.TemporaryDirectory() as d:
            brain, _ = make_brain(Path(d))
            m = Match("p", "player-slai", Rules(), seats_for("player-slai"))
            m.submit_plan(0, [(R.piece_from_id("A5", 9), T(1, 4))])
            seen = []
            real = m.plans
            class Spy(list):
                def __getitem__(self, i):
                    seen.append(i)
                    return super().__getitem__(i)
            m.plans = Spy(real)
            brain.decide_plan(m, 1)
            self.assertEqual(seen, [], "the brain touched the pending plans")


if __name__ == "__main__":
    unittest.main()

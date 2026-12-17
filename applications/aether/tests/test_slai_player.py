"""The SLAI player with SLAI's real knowledge repository and external learner. The agents are switched off through the bridge's own ``enabled`` setting
(loading them takes half a minute), so every agent stage must report its fallback honestly. Nothing of SLAI is stubbed."""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from applications.aether import rules as R
from applications.aether.app import build_player, load_settings
from applications.aether.bridge import SlaiBridge
from applications.aether.match import Match
from applications.aether.store import Store


class SlaiPlayer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        self.settings = load_settings(data_dir=str(self.data))
        self.settings.slai.update({"learning_min_episodes": 1, "learning_max_episodes": 1})
        self.store = Store(self.data)
        self.bridge = SlaiBridge(enabled=(), data_dir=self.data)
        self.learner, self.brain, _ = build_player(self.settings, self.store, self.bridge, learning="train", think="quick", seed=7)

    def tearDown(self) -> None:
        self.learner.close()
        self.bridge.close()
        self.store.close()
        self.tmp.cleanup()

    def play(self, match: Match, turns: int) -> list[dict]:
        rng = random.Random(1)
        explanations = []
        while match.state.turn <= turns and not match.over:
            before = match.state
            if match.to_move == "slai":
                actions, explanation = self.brain.decide_turn(match.id, before, match.seats)
                explanations.append(explanation)
                for action in actions:
                    done = match.apply(action)
                    if done:
                        break
            else:
                done = match.apply(rng.choice(R.legal_actions(match.state)))
                if done is None:
                    continue
            if done:
                self.brain.observe(match.seats, done.before, tuple(done.actions))
        return explanations

    def test_the_learning_service_and_tactics_come_up(self) -> None:
        self.assertTrue(self.learner.active(), self.learner.error)
        self.assertTrue(self.brain.tactics.opened, self.brain.tactics.last_error)

    def test_stages_that_did_not_run_say_so(self) -> None:
        match = Match.new("honest", "npc-slai", side=R.RED, first=R.BLUE, seed=21)
        stages = self.play(match, 1)[0]["stages"]
        self.assertTrue(stages["knowledge"].startswith("real"), stages)
        self.assertTrue(stages["reasoning"].startswith("lite"), stages)
        self.assertTrue(stages["planning"].startswith("lite"), stages)
        self.assertTrue(stages["search"].startswith("real"), stages)
        self.assertTrue(stages["learner"].startswith("real"), stages)
        self.assertEqual(self.brain.status()["agents"]["ready"], 0)

    def test_a_finished_match_updates_the_policy_once_and_is_kept(self) -> None:
        match = Match.new("learn", "npc-slai", side=R.RED, first=R.BLUE, seed=22)
        self.play(match, 8)
        if not match.over:
            match.resign(R.RED)
        first = self.brain.finish(match.id, match.state, match.seats)["2"]["learner"]
        self.assertEqual(first["status"], "finished")
        self.assertGreater(first["decisions"], 0)
        self.assertTrue(first["head"]["updated"], first["head"])
        self.assertNotEqual(first["head"]["param_hash_before"], first["head"]["param_hash_after"])
        again = self.brain.finish(match.id, match.state, match.seats)["2"]["learner"]
        self.assertEqual(again["status"], "duplicate")
        self.learner.flush()
        self.learner.close()
        restarted, _, _ = build_player(self.settings, self.store, self.bridge, learning="evaluate", think="quick", seed=7)
        try:
            self.assertEqual(restarted.status()["head"]["parameterHash"], first["head"]["param_hash_after"][:16])
        finally:
            restarted.close()

    def test_the_opponent_model_is_remembered(self) -> None:
        match = Match.new("watch", "player-slai", side=R.RED, first=R.RED, seed=23)
        self.play(match, 4)
        saved = self.store.load_model("player")
        self.assertIsNotNone(saved)
        _, fresh, _ = build_player(self.settings, self.store, self.bridge, learning="evaluate", think="quick", seed=7)
        kept, live = fresh.book.get("player").view(), self.brain.book.get("player").view()
        self.assertEqual((kept["likelyStyle"], kept["turnsSeen"]), (live["likelyStyle"], live["turnsSeen"]))
        for habit in ("disruptRate", "pushRate", "lockRate", "wellsRate"):
            self.assertAlmostEqual(kept[habit], live[habit], delta=0.002)          # saved to four decimals

    def test_a_corrupt_opponent_model_is_set_aside(self) -> None:
        self.store.db.execute("INSERT INTO opponents (key, doc, updated) VALUES ('player', '[1,2', 0)")
        model = self.brain.book.get("player")
        self.assertIn("player", self.brain.book.recovered)
        self.assertEqual(model.key, "player")
        self.assertIsNone(self.store.load_model("player"))

    def test_advice_teaches_nothing(self) -> None:
        state = R.new_game(24, R.RED)
        match = Match.new("ask", "player-slai", side=R.RED, first=R.RED, seed=24)
        actions, explanation = self.brain.decide_turn(match.id, state, match.seats, advice=True)
        self.assertTrue(actions)
        self.assertIn("advice", explanation["stages"]["learner"])
        counters = self.learner.status()["counters"]
        self.assertEqual((counters["decisions"], counters["episodes_started"], self.brain.stats["decisions"]), (0, 0, 1))

    def test_it_takes_a_win(self) -> None:
        from .test_players import one_rotation_from_winning

        state = one_rotation_from_winning()
        seats = Match.new("w", "player-slai", side=R.BLUE, first=R.RED, seed=1).seats
        actions, explanation = self.brain.decide_turn("w", state, seats)
        self.assertTrue(explanation["turnPlayed"]["winning"])
        for action in actions:
            state = R.apply(state, action)
            if state.winner:
                break
        self.assertEqual(state.winner, R.RED)


if __name__ == "__main__":
    unittest.main()

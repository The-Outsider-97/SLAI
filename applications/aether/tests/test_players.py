"""Evaluation, search, NPCs, the opponent model, inferences and tuned weights."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from applications.aether import heur as H
from applications.aether import infer as I
from applications.aether import npc as NPC
from applications.aether import rules as R
from applications.aether import search as S
from applications.aether import weights as W
from applications.aether.opponent import InvalidModel, OpponentModel, read_turn

from .support import at, horizontal, position, vertical


def played(seed: int, turns: int) -> R.State:
    """A reproducible position reached by random legal play."""
    rng = random.Random(seed)
    state = R.new_game(seed)
    while state.turn <= turns and not state.winner:
        state = R.apply(state, rng.choice(R.legal_actions(state)))
    return state


def one_rotation_from_winning(active: int = R.RED) -> R.State:
    tiles = {(0, 2): vertical(R.RED), (1, 2): vertical(R.RED), (2, 2): horizontal(R.RED), (3, 2): vertical(R.RED), (4, 2): vertical(R.RED), (4, 4): vertical()}
    return position(tiles, red=(0, 2), blue=(4, 4), active=active, turn=9)


class Searching(unittest.TestCase):
    def test_a_winning_turn_is_taken(self) -> None:
        result = S.search(one_rotation_from_winning(), budget_s=0.5)
        self.assertIsNotNone(result.winning)
        self.assertEqual(result.winning.state.winner, R.RED)

    def test_the_opponents_win_in_one_is_seen(self) -> None:
        self.assertIsNotNone(S.has_winning_turn(one_rotation_from_winning(R.RED)))
        self.assertIsNone(S.has_winning_turn(R.new_game(1)))

    def test_only_examined_turns_can_be_chosen_when_time_runs_out(self) -> None:
        """Regression: an unanswered turn used to look better than the answered ones, so a hurried search picked exactly what it had not examined."""
        for seed in (2, 5, 9):
            with self.subTest(seed):
                result = S.search(played(seed, 7), budget_s=0.0, per_style=6, beam=6)
                self.assertTrue(result.candidates)
                for cand in result.candidates:
                    self.assertTrue(cand.terminal is not None or cand.loses or cand.reply_feats is not None)
                for cand in result.by_style.values():
                    self.assertTrue(any(cand is c for c in result.candidates))

    def test_an_answer_is_not_cut_short_by_the_deadline(self) -> None:
        state = played(3, 6)
        hurried = {c.actions: c.reply_feats for c in S.search(state, budget_s=0.0, per_style=3, beam=6).candidates}
        patient = {c.actions: c.reply_feats for c in S.search(state, budget_s=30.0, per_style=3, beam=6).candidates}
        self.assertTrue(set(hurried) & set(patient))
        for actions in set(hurried) & set(patient):
            self.assertEqual(hurried[actions], patient[actions])

    def test_every_chosen_turn_is_legal(self) -> None:
        state = played(4, 8)
        for cand in S.search(state, budget_s=0.2).by_style.values():
            current = state
            for action in cand.actions:
                self.assertIsNone(R.action_error(current, action))
                current = R.apply(current, action)


class Standing(unittest.TestCase):
    def test_it_does_not_count_early_and_grows_towards_the_limit(self) -> None:
        tiles = {(0, 0): vertical(R.RED, R.RED), (4, 4): vertical(R.BLUE)}
        early = position(tiles, red=(0, 0), blue=(4, 4), turn=H.ENDGAME_FROM)
        late = position(tiles, red=(0, 0), blue=(4, 4), turn=R.MAX_TURNS)
        middle = position(tiles, red=(0, 0), blue=(4, 4), turn=(H.ENDGAME_FROM + R.MAX_TURNS) // 2)
        self.assertEqual(H.standing(early, R.RED), 0.0)
        self.assertEqual((H.standing(late, R.RED), H.standing(late, R.BLUE)), (1.0, -1.0))
        self.assertTrue(0.0 < H.standing(middle, R.RED) < 1.0)

    def test_features_have_one_value_per_name(self) -> None:
        self.assertEqual(len(H.features(played(6, 10), R.BLUE)), len(H.FEATURES))


class Opponents(unittest.TestCase):
    def test_every_level_plays_legal_turns(self) -> None:
        state = played(8, 5)
        for level in NPC.LEVELS:
            with self.subTest(level):
                current = state
                for action in NPC.choose(state, level, random.Random(1)):
                    self.assertIsNone(R.action_error(current, action))
                    current = R.apply(current, action)

    def test_every_level_takes_a_win(self) -> None:
        for level in NPC.LEVELS:
            with self.subTest(level):
                state = one_rotation_from_winning()
                for action in NPC.choose(state, level, random.Random(1)):
                    state = R.apply(state, action)
                    if state.winner:
                        break
                self.assertEqual(state.winner, R.RED)

    def test_the_model_counts_what_it_sees_and_survives_a_round_trip(self) -> None:
        before = R.new_game(1, R.RED)
        actions = next(iter(R.turns_of(before)))[0]
        style, _ = read_turn(before, actions)
        self.assertIn(style, H.STYLES)
        model = OpponentModel("player")
        model.observe(before, actions)
        again = OpponentModel("player", model.to_json())
        self.assertEqual(again.view(), model.view())

    def test_an_impossible_saved_model_is_refused(self) -> None:
        doc = OpponentModel("player").to_json()
        doc["counts"] = {s: -1.0 for s in H.STYLES}
        with self.assertRaises(InvalidModel):
            OpponentModel("player", doc)


class Inferences(unittest.TestCase):
    def test_conclusions_chain(self) -> None:
        found = I.derive({("foe", "path", "close"): 1.0, ("self", "path", "close"): 0.7})
        self.assertIn(("match", "is", "race"), found)
        self.assertAlmostEqual(found[("self", "should", "finish")], 0.63)
        self.assertGreater(I.bias_of(found, H.STYLES)["sever"], 0)


class TunedWeights(unittest.TestCase):
    def test_a_good_file_is_used_and_a_bad_one_is_ignored_with_the_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            self.assertEqual(W.load(data)[1], "built in")
            path = W.path_of(data)
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(W.document(H.STYLE_WEIGHTS, {})), encoding="utf-8")
            self.assertEqual(W.load(data)[1], "tuned")
            bad = W.document(H.STYLE_WEIGHTS, {})
            bad["weights"]["balance"][0] = 1e9
            path.write_text(json.dumps(bad), encoding="utf-8")
            table, source = W.load(data)
            self.assertEqual(table, H.STYLE_WEIGHTS)
            self.assertIn("ignored", source)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), bad)

    def test_weights_for_other_rules_are_refused(self) -> None:
        doc = W.document(H.STYLE_WEIGHTS, {})
        doc["rules"] = "something-else"
        with self.assertRaises(ValueError):
            W.parse(doc)


if __name__ == "__main__":
    unittest.main()

"""The parts of the training tool that decide what is claimed: pairings, summaries, intervals and the weight scaling."""
from __future__ import annotations

import unittest

from applications.aether import heur as H
from applications.aether import rules as R
from applications.aether import training as T
from applications.aether import weights as W


class Pairings(unittest.TestCase):
    def test_four_matches_share_tiles_and_cover_both_sides_and_openings(self) -> None:
        four = [T.pairing(i, 100) for i in range(4)]
        self.assertEqual({(side, first) for side, first, _ in four}, {(1, 1), (2, 1), (1, 2), (2, 2)})
        self.assertEqual({tiles for _, _, tiles in four}, {100})
        self.assertEqual(T.pairing(4, 100)[2], 101)

    def test_slai_takes_the_side_it_is_given(self) -> None:
        for side in R.PLAYERS:
            table = T.seats("veteran", side)
            self.assertEqual((table[side]["kind"], table[R.other(side)]["kind"], table[R.other(side)]["level"]), ("slai", "npc", "veteran"))
        self.assertEqual([s["kind"] for s in T.seats("self", 1).values()], ["slai", "slai"])


class Summaries(unittest.TestCase):
    def test_counts_score_and_reasons(self) -> None:
        got = T.summary([(1, 1, "path", 20), (2, 1, "path", 30), (1, R.DRAW, "turns", 61), (2, 2, "wells", 29)])
        self.assertEqual((got["matches"], got["wins"], got["draws"], got["losses"], got["score"], got["averageTurns"]), (4, 2, 1, 1, 0.625, 35.0))
        self.assertEqual(got["how"], {"drawn by turns": 1, "lost by path": 1, "won by path": 1, "won by wells": 1})
        self.assertLess(got["interval95"][0], got["score"])
        self.assertGreater(got["interval95"][1], got["score"])

    def test_the_interval_stays_inside_zero_and_one(self) -> None:
        self.assertEqual(T.wilson(0, 0), (0.0, 1.0))
        low, high = T.wilson(10, 10)
        self.assertTrue(0.6 < low < 1.0 and high == 1.0)


class Tuning(unittest.TestCase):
    def test_scaling_keeps_every_style_usable_as_a_weights_file(self) -> None:
        table = T.scaled({"path": 2.5, "wells": 0.4})
        self.assertEqual(W.parse(W.document(table, {})).keys(), H.STYLE_WEIGHTS.keys())
        self.assertEqual(T.scaled({}), dict(H.STYLE_WEIGHTS))
        self.assertEqual(sorted(c for cols in T.GROUPS.values() for c in cols), list(range(len(H.FEATURES))))

    def test_the_clockless_search_match_repeats_itself(self) -> None:
        args = (dict(H.STYLE_WEIGHTS), "rookie", 1, 1, 5, 6.0, 2)
        self.assertEqual(T.search_match(*args), T.search_match(*args))


if __name__ == "__main__":
    unittest.main()

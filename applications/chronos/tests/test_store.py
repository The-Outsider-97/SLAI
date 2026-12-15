"""Saving games, the scoreboard, the opponent models and backups."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from applications.chronos import rules as R
from applications.chronos.match import Match, seats_for
from applications.chronos.npc import Npc
from applications.chronos.rules import Rules
from applications.chronos.store import Store, seat_key


def finished_game(mode: str, seed: int) -> Match:
    m = Match(f"g{seed}", mode, Rules(), seats_for(mode))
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


class StoreTests(unittest.TestCase):
    def test_a_game_round_trips_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            m = finished_game("player-npc", 3)
            store.save_match(m)
            back = store.load_match(m.id)
            self.assertEqual(back.to_json(), m.to_json())
            self.assertEqual([r["id"] for r in store.recent()], [m.id])
            self.assertIsNone(store.latest_unfinished())
            store.close()

    def test_an_unfinished_game_is_found_again(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            m = Match("open", "player-npc", Rules(), seats_for("player-npc"))
            m.submit_plan(0, Npc("rookie", 1).plan(m.state, 0))
            store.save_match(m)
            self.assertEqual(store.latest_unfinished(), "open")
            self.assertEqual([p is not None for p in store.load_match("open").plans], [False, False])        # a plan not yet played is never written down: a restart asks for it again
            self.assertTrue(store.delete_match("open"))
            self.assertFalse(store.delete_match("open"))
            self.assertIsNone(store.load_match("open"))
            store.close()

    def test_scoreboard_counts_finished_games_only(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            store.save_match(finished_game("player-npc", 1))
            store.save_match(finished_game("player-npc", 2))
            store.save_match(Match("open", "player-npc", Rules(), seats_for("player-npc")))
            board = store.scoreboard()
            self.assertEqual(board["games"], 2)
            self.assertEqual(sum(g["winsA"] + g["winsB"] + g["draws"] for g in board["groups"]), 2)
            store.close()

    def test_opponent_models_are_kept_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            store.save_model("npc:veteran", {"turns": 3})
            self.assertEqual(store.load_model("npc:veteran"), {"turns": 3})
            self.assertEqual(set(store.models()), {"npc:veteran"})
            store.reset_models()
            self.assertIsNone(store.load_model("npc:veteran"))
            store.close()

    def test_backups_are_files(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            store.save_match(finished_game("player-npc", 4))
            path = store.backup("test")
            self.assertTrue(path.is_file() and path.stat().st_size > 0)
            store.close()

    def test_seat_keys_separate_kinds_of_opponent(self) -> None:
        self.assertEqual(seat_key({"kind": "npc", "level": "rookie"}), "npc:rookie")
        self.assertEqual(seat_key({"kind": "player"}), "player")


if __name__ == "__main__":
    unittest.main()

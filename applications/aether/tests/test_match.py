"""Matches, their saved form, the scoreboard and the store."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from applications.aether import rules as R
from applications.aether import scoring
from applications.aether.match import MODES, Match, MatchError, seats_for
from applications.aether.store import Store

from .support import at, position, vertical


def first_action(match: Match) -> tuple[str, int]:
    return R.legal_actions(match.state)[0]


class Seats(unittest.TestCase):
    def test_the_three_modes_seat_the_right_players(self) -> None:
        self.assertEqual(MODES, ("player-slai", "npc-slai", "player-npc"))
        for mode, kinds in (("player-slai", ("player", "slai")), ("npc-slai", ("npc", "slai")), ("player-npc", ("player", "npc"))):
            for side in R.PLAYERS:
                seats = seats_for(mode, side, "veteran")
                self.assertEqual((seats[side]["kind"], seats[R.other(side)]["kind"]), kinds)
                self.assertTrue(all(s.get("level") == "veteran" for s in seats.values() if s["kind"] == "npc"))

    def test_unknown_mode_or_side_is_refused(self) -> None:
        with self.assertRaises(MatchError):
            seats_for("pvp")
        with self.assertRaises(MatchError):
            seats_for("player-npc", 3)
        with self.assertRaises(MatchError):
            Match.new("m", "player-npc", first=0)


class Playing(unittest.TestCase):
    def test_a_turn_is_reported_when_its_second_action_is_played(self) -> None:
        match = Match.new("m", "player-npc", first=R.RED, seed=3)
        self.assertIsNone(match.apply(first_action(match)))
        done = match.apply(first_action(match))
        self.assertEqual((len(done.actions), done.before.active, match.state.active, match.count), (2, R.RED, R.BLUE, 2))

    def test_an_illegal_action_changes_nothing(self) -> None:
        match = Match.new("m", "player-npc", seed=3)
        before = (match.state, match.count)
        with self.assertRaises(MatchError) as caught:
            match.apply(("PLACE", 99))
        self.assertEqual((caught.exception.code, (match.state, match.count)), ("illegal", before))

    def test_targets_are_offered_only_on_a_persons_turn(self) -> None:
        person = Match.new("m", "player-npc", side=R.RED, first=R.RED, seed=3).view()
        computer = Match.new("m", "player-npc", side=R.RED, first=R.BLUE, seed=3).view()
        self.assertEqual((person["toMove"], computer["toMove"], computer["targets"]), ("player", "npc", None))
        self.assertTrue(person["targets"]["PLACE"] and person["targets"]["SHIFT"])
        self.assertEqual(len(person["upcoming"]), 2)

    def test_the_log_can_be_read_from_a_given_line(self) -> None:
        match = Match.new("m", "player-npc", first=R.RED, seed=3)
        match.apply(first_action(match))
        match.apply(first_action(match))
        self.assertEqual([e["n"] for e in match.view(since=1)["log"]], [2])

    def test_resigning_ends_the_match(self) -> None:
        match = Match.new("m", "player-slai", seed=3)
        match.resign(R.RED)
        self.assertEqual((match.state.winner, match.state.reason, match.to_move), (R.BLUE, "resign", None))
        with self.assertRaises(MatchError):
            match.resign(R.BLUE)


class Saving(unittest.TestCase):
    def mid_turn(self) -> Match:
        match = Match.new("abc", "npc-slai", seed=11)
        for _ in range(5):
            match.apply(first_action(match))
        return match

    def test_a_match_saved_in_the_middle_of_a_turn_comes_back_whole(self) -> None:
        match = self.mid_turn()
        again = Match.from_json(copy.deepcopy(match.to_json()))
        self.assertEqual(again.to_json(), match.to_json())
        self.assertEqual(len(again.current_turn.actions), 1)

    def test_a_damaged_document_is_refused_whole(self) -> None:
        good = self.mid_turn().to_json()
        damage = {
            "mode": lambda d: d.update(mode="pvp"),
            "seats": lambda d: d["seats"]["1"].update(kind="player"),
            "missing": lambda d: d.pop("state"),
            "turn": lambda d: d.update(turnActions=[["PLACE", 99]]),
            "position": lambda d: d.update(turnActions=[]),
            "log": lambda d: d.update(log="nothing"),
            "type": lambda d: d.update(seed="eleven"),
        }
        for name, change in damage.items():
            with self.subTest(name):
                doc = copy.deepcopy(good)
                change(doc)
                with self.assertRaises(MatchError) as caught:
                    Match.from_json(doc)
                self.assertEqual(caught.exception.code, "corrupt_save")


class Scoreboard(unittest.TestCase):
    def won_by_path(self) -> R.State:
        state = position({(r, 2): vertical(R.RED) for r in range(4)} | {(4, 4): vertical()}, red=(0, 2), blue=(4, 4), turn=9)
        state = R.apply(R.apply(state, ("ROTATE", at(0, 2))), ("ROTATE", at(0, 2)))
        return state

    def test_points_are_signed_from_the_person_at_the_screen(self) -> None:
        state = R.resign(R.new_game(1), R.RED)                        # Blue wins
        seats = seats_for("player-npc", R.RED)
        self.assertLess(scoring.match_record(state, seats)["points"], 0)
        self.assertGreater(scoring.match_record(state, seats_for("player-npc", R.BLUE))["points"], 0)

    def test_an_unfinished_or_drawn_match_scores_nothing(self) -> None:
        record = scoring.match_record(R.new_game(1), seats_for("npc-slai"))
        self.assertEqual((record["winner"], record["score"], record["points"]), ("In Progress", 0, 0))


class Storing(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name))

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_save_restore_history_and_tally(self) -> None:
        match = Match.new("one", "player-slai", seed=5)
        self.store.save_match(match)
        self.assertEqual(self.store.latest_unfinished(), "one")
        self.assertEqual(self.store.history(), [])
        match.resign(R.RED)
        self.store.save_match(match)
        self.assertIsNone(self.store.latest_unfinished())
        row = self.store.history()[0]
        self.assertEqual((row["id"], row["winner"], row["number"], row["red"], row["blue"]), ("one", "Blue Architect", 1, "Player", "SLAI"))
        tally = self.store.tally()[0]
        self.assertEqual((tally["games"], tally["winsA"] + tally["winsB"], tally["draws"]), (1, 1, 0))
        self.assertEqual(self.store.load_match("one").to_json(), match.to_json())

    def test_a_corrupt_save_is_reported_not_repaired_and_can_be_set_aside(self) -> None:
        self.store.save_match(Match.new("bad", "player-npc", seed=5))
        self.store.db.execute("UPDATE matches SET doc = ? WHERE id = 'bad'", ("{not json",))
        with self.assertRaises(MatchError):
            self.store.load_match("bad")
        self.assertEqual(self.store.db.row("SELECT doc FROM matches WHERE id = 'bad'")["doc"], "{not json")
        self.assertTrue(self.store.quarantine_match("bad", "not json"))
        self.assertIsNone(self.store.load_match("bad"))
        self.assertEqual(self.store.db.row("SELECT doc FROM quarantine WHERE key = 'bad'")["doc"], "{not json")


if __name__ == "__main__":
    unittest.main()

"""A whole game: secrecy of plans, the secret choice, Sudden Death, the turn limit, saving and loading."""
from __future__ import annotations

import json
import unittest

from applications.chronos import rules as R
from applications.chronos.match import CHOICE, OVER, PLANNING, Match, describe_turn, seats_for
from applications.chronos.rules import Rules, State

SZ = 9


def T(r: int, c: int) -> int:
    return r * SZ + c


def match_with(placements: dict[str, tuple[int, int]], pad: bool = True, **kw: object) -> Match:
    """A game from a chosen position. With ``pad`` each side is topped up to five pieces parked on its home row (with fewer than five, every piece must move)."""
    m = Match("t", "player-npc", Rules(**kw), seats_for("player-npc"))                   # type: ignore[arg-type]
    pos = [-1] * 18
    for pid, (r, c) in placements.items():
        pos[R.piece_from_id(pid, 9)] = T(r, c)
    if pad:
        for side, row in ((0, 0), (1, 8)):
            spare = [p for p in range(side * 9, side * 9 + 9) if pos[p] < 0 and R.kind_of(p, R.CLASSIC_SCOUTS) == R.SCOUT]
            col = 0
            while sum(1 for p in range(side * 9, side * 9 + 9) if pos[p] >= 0) < 5 and spare:
                while T(row, col) in pos:
                    col += 1
                pos[spare.pop(0)] = T(row, col)
    m.state = State(m.rules, pos)
    return m


def mv(pid: str, r: int, c: int) -> R.Move:
    return (R.piece_from_id(pid, 9), T(r, c))


class Flow(unittest.TestCase):
    def test_a_turn_waits_for_both_plans_and_keeps_them_secret(self) -> None:
        m = Match("t", "player-npc", Rules(), seats_for("player-npc"))
        m.submit_plan(0, [mv("A1", 1, 0)])
        self.assertFalse(m.ready())
        self.assertEqual(m.view(0)["planned"], [True, False])
        self.assertNotIn('"piece"', json.dumps(m.view(0)))                                        # the plan itself is nowhere in the view
        with self.assertRaises(R.RuleError):
            m.resolve()
        with self.assertRaises(R.RuleError) as e:
            m.submit_plan(0, [mv("A2", 1, 1)])
        self.assertEqual(e.exception.code, "already_planned")
        m.submit_plan(1, [mv("B1", 7, 0)])
        rec = m.resolve()
        self.assertEqual(rec["plans"][0], [{"piece": "A1", "to": [1, 0]}])
        self.assertEqual((m.phase, m.turn), (PLANNING, 2))

    def test_an_illegal_plan_is_refused_and_changes_nothing(self) -> None:
        m = Match("t", "player-npc", Rules(), seats_for("player-npc"))
        with self.assertRaises(R.RuleError):
            m.submit_plan(0, [mv("A4", 3, 3)])
        self.assertEqual(m.plans, [None, None])

    def test_seats(self) -> None:
        self.assertEqual([s["kind"] for s in seats_for("player-slai", 0)], ["player", "slai"])
        self.assertEqual([s["kind"] for s in seats_for("player-slai", 1)], ["slai", "player"])
        self.assertEqual([s["kind"] for s in seats_for("npc-slai", 0)], ["npc", "slai"])
        self.assertEqual(seats_for("player-npc", 1, "rookie")[0], {"kind": "npc", "level": "rookie"})
        self.assertEqual([s["kind"] for s in seats_for("slai-slai")], ["slai", "slai"])
        with self.assertRaises(R.RuleError):
            seats_for("unknown-mode")

    def test_win_by_core_points(self) -> None:
        m = match_with({"A5": (3, 3), "A4": (2, 4), "B5": (8, 4), "B1": (8, 0)})
        m.submit_plan(0, [mv("A4", 3, 4)])
        m.submit_plan(1, [mv("B1", 7, 0)])
        rec = m.resolve()
        self.assertEqual((m.phase, m.outcome.winner, m.outcome.reason), (OVER, 0, "core"))
        self.assertEqual(rec["outcome"]["reason"], "core")
        self.assertEqual(rec["points"], [5, 0])

    def test_resigning(self) -> None:
        m = Match("t", "player-npc", Rules(), seats_for("player-npc"))
        m.resign(0)
        self.assertEqual((m.phase, m.outcome.winner, m.outcome.reason), (OVER, 1, "resigned"))
        with self.assertRaises(R.RuleError):
            m.resign(1)


class MutualStrategos(unittest.TestCase):
    def collision(self) -> Match:
        m = match_with({"A5": (3, 2), "B5": (5, 2), "A1": (0, 0), "B1": (8, 8)})
        m.submit_plan(0, [mv("A5", 4, 2), mv("A1", 1, 0)])
        m.submit_plan(1, [mv("B5", 4, 2), mv("B1", 7, 8)])
        return m

    def test_the_turn_pauses_for_the_choice(self) -> None:
        m = self.collision()
        rec = m.resolve()
        self.assertEqual((m.phase, rec["outcome"]["kind"]), (CHOICE, "mutual"))
        self.assertEqual([m.needs_choice(0), m.needs_choice(1)], [True, True])
        self.assertEqual(len(rec["slots"]), 1)                                                   # slot 2 has not been played yet
        with self.assertRaises(R.RuleError):
            m.submit_plan(0, [mv("A1", 1, 0)])

    def test_both_continue_the_turn_goes_on_without_strategoi(self) -> None:
        m = self.collision()
        m.resolve()
        self.assertIsNone(m.submit_choice(0, "continue"))
        rec = m.submit_choice(1, "continue")
        self.assertEqual((m.phase, m.turn, m.state.strategoi_gone), (PLANNING, 2, True))
        self.assertEqual(len(rec["slots"]), 2)                                                   # slot 2 was played after the choice
        self.assertEqual(rec["choices"], ["continue", "continue"])
        self.assertIsNone(rec["outcome"])

    def test_one_stops_the_other_wins(self) -> None:
        m = self.collision()
        m.resolve()
        m.submit_choice(0, "stop")
        m.submit_choice(1, "continue")
        self.assertEqual((m.phase, m.outcome.winner, m.outcome.reason), (OVER, 1, "mutual_concede"))

    def test_both_stop_is_a_draw(self) -> None:
        m = self.collision()
        m.resolve()
        m.submit_choice(0, "stop")
        m.submit_choice(1, "stop")
        self.assertEqual((m.outcome.kind, m.outcome.winner), ("draw", None))

    def test_a_wipeout_after_continuing_is_a_draw(self) -> None:
        m = match_with({"A5": (3, 2), "B5": (5, 2), "A1": (2, 2), "B1": (6, 2)}, pad=False)
        m.submit_plan(0, [mv("A5", 4, 2), mv("A1", 3, 2)])
        m.submit_plan(1, [mv("B5", 4, 2), mv("B1", 5, 2)])
        m.resolve()
        m.submit_choice(0, "continue")
        m.submit_choice(1, "continue")
        # slot 2 moved A1 to (3,2) and B1 to (5,2): both still alive; now clash them on the next turn
        self.assertEqual(m.phase, PLANNING)
        m.submit_plan(0, [mv("A1", 4, 2)])
        m.submit_plan(1, [mv("B1", 4, 2)])
        m.resolve()
        self.assertEqual((m.outcome.kind, m.outcome.reason), ("draw", "wipeout"))

    def test_choices_are_checked(self) -> None:
        m = self.collision()
        m.resolve()
        with self.assertRaises(R.RuleError):
            m.submit_choice(0, "maybe")
        m.submit_choice(0, "continue")
        with self.assertRaises(R.RuleError) as e:
            m.submit_choice(0, "stop")
        self.assertEqual(e.exception.code, "already_chose")


class Endings(unittest.TestCase):
    def test_sudden_death_then_most_points(self) -> None:
        # both sides reach five on the same slot with equal pieces and no centre: Sudden Death starts
        placements = {"A5": (3, 3), "A4": (2, 4), "B5": (5, 5), "B4": (6, 4)}
        m = match_with(placements)
        m.submit_plan(0, [mv("A4", 3, 4)])
        m.submit_plan(1, [mv("B4", 5, 4)])
        rec = m.resolve()
        self.assertEqual((m.phase, m.state.sudden_death, m.turn), (PLANNING, True, 2))
        self.assertIn("one more turn", rec["note"])                                              # the record says why a Sudden Death turn follows
        m.submit_plan(0, [mv("A5", 4, 3)])                                                       # A moves its Strategos towards the centre: 2 + 3... still counted at the end
        m.submit_plan(1, [mv("B4", 4, 4)])                                                       # B puts a Warden on the centre: 4 points + the Strategos 3 = 7
        rec2 = m.resolve()
        self.assertTrue(rec2["suddenDeath"])
        self.assertEqual((m.phase, m.outcome.reason), (OVER, "sudden_death"))
        self.assertEqual(m.outcome.winner, 1)

    def test_turn_limit_adjudicates(self) -> None:
        m = match_with({"A5": (0, 4), "B5": (8, 4), "A1": (3, 3)}, max_turns=4)
        for _ in range(4):
            self.assertEqual(m.phase, PLANNING)
            m.submit_plan(0, [mv("A5", 1, 4)] if m.turn % 2 else [mv("A5", 0, 4)])
            m.submit_plan(1, [mv("B5", 7, 4)] if m.turn % 2 else [mv("B5", 8, 4)])
            m.resolve()
        self.assertEqual((m.phase, m.outcome.reason, m.outcome.winner), (OVER, "turn_limit", 0))


class Saving(unittest.TestCase):
    def test_round_trip_in_every_phase(self) -> None:
        m = MutualStrategos().collision()
        m.resolve()
        again = Match.from_json(json.loads(json.dumps(m.to_json())))
        self.assertEqual((again.phase, again.state.pos, again.turn), (CHOICE, m.state.pos, m.turn))
        again.submit_choice(0, "continue")
        again.submit_choice(1, "continue")
        self.assertEqual((again.phase, again.state.strategoi_gone), (PLANNING, True))
        done = Match.from_json(json.loads(json.dumps(again.to_json())))
        self.assertEqual(done.view()["board"], again.view()["board"])


if __name__ == "__main__":
    unittest.main()

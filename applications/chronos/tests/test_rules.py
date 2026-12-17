"""The rules of Chronos, rule by rule (the printed rules' examples and the cases they leave open)."""
from __future__ import annotations

import unittest

from applications.chronos import rules as R
from applications.chronos.rules import Rules, State

SZ = 9


def T(r: int, c: int, size: int = SZ) -> int:
    return r * size + c


def empty(rules: Rules | None = None) -> State:
    rules = rules or Rules()
    return State(rules, [-1] * 18)


def put(state: State, piece: str, r: int, c: int) -> int:
    p = R.piece_from_id(piece, 9)
    state.place(p, T(r, c, state.rules.size))
    return p


class Setup(unittest.TestCase):
    def test_lineup_and_values(self) -> None:
        s = State.initial(Rules())
        row0 = [R.KIND_NAMES[R.kind_of(s.cell[T(0, c)], R.CLASSIC_SCOUTS)] for c in range(9)]
        self.assertEqual(row0, ["scout"] * 3 + ["warden", "strategos", "warden"] + ["scout"] * 3)
        self.assertEqual([s.material(0), s.material(1)], [6 + 4 + 3] * 2)
        self.assertEqual(s.pos[R.strategos_of(0)], T(0, 4))
        self.assertEqual(s.pos[R.strategos_of(1)], T(8, 4))

    def test_larger_boards_keep_the_lineup_centred(self) -> None:
        s = State.initial(Rules(size=13, capacity=9))      # the historical nine-piece army on the larger board
        self.assertEqual(s.pos[R.strategos_of(0)], 0 * 13 + 6)
        self.assertEqual(s.pos[R.strategos_of(1)], 12 * 13 + 6)
        self.assertTrue(R.in_core(s.rules, 6 * 13 + 6))
        self.assertFalse(R.in_core(s.rules, 4 * 13 + 6))


class Movement(unittest.TestCase):
    def test_reach_of_each_piece(self) -> None:
        s = empty()
        scout = put(s, "A1", 4, 4)
        warden = put(s, "A4", 2, 2)
        reach = {divmod(d, SZ) for d in R.legal_destinations(s, scout)}
        self.assertEqual(reach, {(2, 4), (6, 4), (4, 2), (4, 6), (3, 4), (5, 4), (4, 3), (4, 5), (3, 3), (3, 5), (5, 3), (5, 5)})
        self.assertEqual({divmod(d, SZ) for d in R.legal_destinations(s, warden)}, {(1, 2), (3, 2), (2, 1), (2, 3)})

    def test_edges_are_respected(self) -> None:
        s = empty()
        corner = put(s, "A1", 0, 0)
        self.assertEqual({divmod(d, SZ) for d in R.legal_destinations(s, corner)}, {(1, 0), (2, 0), (0, 1), (0, 2), (1, 1)})


class Plans(unittest.TestCase):
    def setUp(self) -> None:
        self.s = State.initial(Rules())

    def plan(self, *moves: tuple[str, int, int]) -> list[R.Move]:
        return [(R.piece_from_id(p, 9), T(r, c)) for p, r, c in moves]

    def test_up_to_five_and_at_least_one(self) -> None:
        ok = self.plan(("A1", 1, 0), ("A2", 1, 1), ("A3", 1, 2), ("A7", 1, 6), ("A8", 1, 7))
        R.validate_plan(self.s, 0, ok)
        with self.assertRaises(R.RuleError) as e:
            R.validate_plan(self.s, 0, ok + self.plan(("A9", 1, 8)))
        self.assertEqual(e.exception.code, "too_many_moves")
        with self.assertRaises(R.RuleError) as e:
            R.validate_plan(self.s, 0, [])
        self.assertEqual(e.exception.code, "too_few_moves")

    def test_no_piece_twice(self) -> None:
        with self.assertRaises(R.RuleError) as e:
            R.validate_plan(self.s, 0, self.plan(("A1", 1, 0), ("A1", 2, 0)))
        self.assertEqual(e.exception.code, "twice")

    def test_out_of_reach_and_not_yours(self) -> None:
        with self.assertRaises(R.RuleError) as e:
            R.validate_plan(self.s, 0, self.plan(("A4", 2, 3)))              # a Warden moves one tile only
        self.assertEqual(e.exception.code, "out_of_reach")
        with self.assertRaises(R.RuleError) as e:
            R.validate_plan(self.s, 0, self.plan(("B1", 7, 0)))
        self.assertEqual(e.exception.code, "not_yours")

    def test_fewer_than_five_pieces_must_all_move(self) -> None:
        s = empty()
        for i, p in enumerate(("A1", "A2", "A5")):
            put(s, p, 0, i)
        put(s, "B5", 8, 4)
        self.assertEqual(R.required_moves(s, 0), (3, 3))
        with self.assertRaises(R.RuleError) as e:
            R.validate_plan(s, 0, [(R.piece_from_id("A1", 9), T(1, 0))])
        self.assertEqual(e.exception.code, "too_few_moves")
        R.validate_plan(s, 0, [(R.piece_from_id("A1", 9), T(1, 0)), (R.piece_from_id("A2", 9), T(1, 1)), (R.piece_from_id("A5", 9), T(1, 2))])
        self.assertEqual(R.required_moves(s, 1), (1, 1))

    def test_parse(self) -> None:
        plan = R.parse_plan(self.s, 0, [{"piece": "A5", "to": [2, 4]}])
        self.assertEqual(plan, [(4, T(2, 4))])
        for bad in ([{"piece": "Z1", "to": [1, 1]}], [{"piece": "A1", "to": [9, 1]}], "x", [{"piece": "A1"}]):
            with self.assertRaises(R.RuleError):
                R.parse_plan(self.s, 0, bad)


class Slots(unittest.TestCase):
    def test_plain_move(self) -> None:
        s = empty()
        a = put(s, "A1", 2, 2)
        put(s, "A5", 0, 4)
        put(s, "B5", 8, 4)
        dead, status = R.resolve_slot(s, [(a, T(3, 2)), None])
        self.assertEqual((dead, status), ([], [R.MOVED, R.IDLE]))
        self.assertEqual(s.pos[a], T(3, 2))
        self.assertEqual(s.cell[T(2, 2)], -1)

    def test_same_tile_eliminates_both(self) -> None:
        s = empty()
        a, b = put(s, "A1", 3, 3), put(s, "B1", 5, 3)
        dead, status = R.resolve_slot(s, [(a, T(4, 3)), (b, T(4, 3))])
        self.assertEqual(sorted(dead), sorted([a, b]))
        self.assertEqual(status, [R.CLASH, R.CLASH])
        self.assertEqual(s.count(0) + s.count(1), 0)

    def test_braced_enemy_both_eliminated(self) -> None:
        s = empty()
        a, b = put(s, "A1", 3, 3), put(s, "B1", 4, 3)
        dead, status = R.resolve_slot(s, [(a, T(4, 3)), None])
        self.assertEqual(sorted(dead), sorted([a, b]))
        self.assertEqual(status[0], R.BRACED)

    def test_an_enemy_that_moves_away_is_not_there(self) -> None:
        s = empty()
        a, b = put(s, "A1", 3, 3), put(s, "B1", 4, 3)
        dead, status = R.resolve_slot(s, [(a, T(4, 3)), (b, T(5, 3))])
        self.assertEqual(dead, [])
        self.assertEqual((s.pos[a], s.pos[b]), (T(4, 3), T(5, 3)))

    def test_swapping_places_is_allowed(self) -> None:
        s = empty()
        a, b = put(s, "A1", 3, 3), put(s, "B1", 4, 3)
        dead, _ = R.resolve_slot(s, [(a, T(4, 3)), (b, T(3, 3))])
        self.assertEqual(dead, [])
        self.assertEqual((s.pos[a], s.pos[b]), (T(4, 3), T(3, 3)))

    def test_blocked_by_an_enemy_in_the_middle_but_not_by_a_friend(self) -> None:
        s = empty()
        a, e = put(s, "A1", 2, 2), put(s, "B1", 3, 2)
        dead, status = R.resolve_slot(s, [(a, T(4, 2)), None])
        self.assertEqual((dead, status[0], s.pos[a]), ([], R.BLOCKED, T(2, 2)))
        s2 = empty()
        a2, f = put(s2, "A1", 2, 2), put(s2, "A2", 3, 2)
        dead, status = R.resolve_slot(s2, [(a2, T(4, 2)), None])
        self.assertEqual((status[0], s2.pos[a2]), (R.MOVED, T(4, 2)))

    def test_no_friendly_elimination(self) -> None:
        s = empty()
        a, f = put(s, "A1", 2, 2), put(s, "A2", 3, 2)
        dead, status = R.resolve_slot(s, [(a, T(3, 2)), None])
        self.assertEqual((dead, status[0]), ([], R.CANCELLED))
        self.assertEqual((s.pos[a], s.pos[f]), (T(2, 2), T(3, 2)))

    def test_second_piece_to_the_same_tile_is_cancelled_in_a_turn(self) -> None:
        s = empty()
        a, b = put(s, "A1", 2, 2), put(s, "A2", 2, 3)
        put(s, "A5", 0, 4), put(s, "B5", 8, 4)
        put(s, "A7", 0, 0), put(s, "A8", 0, 8)  # five pieces permit a partial movement plan
        res = R.resolve_turn(s, [[(a, T(3, 3)), (b, T(3, 3))], [(R.strategos_of(1), T(8, 5))]])
        self.assertEqual([m["outcome"] for sl in res.slots for m in sl["moves"] if m["side"] == 0], [R.MOVED, R.CANCELLED])
        self.assertEqual((s.pos[a], s.pos[b]), (T(3, 3), T(2, 3)))

    def test_a_tile_after_a_clash_is_free(self) -> None:
        s = empty()
        a, b, c = put(s, "A1", 3, 3), put(s, "A2", 3, 5), put(s, "B1", 5, 3)
        put(s, "A5", 0, 4), put(s, "B5", 8, 4)
        put(s, "A7", 0, 0), put(s, "A8", 0, 8)
        put(s, "B7", 8, 0), put(s, "B8", 8, 1), put(s, "B9", 8, 8)
        res = R.resolve_turn(s, [[(a, T(4, 3)), (b, T(4, 4))], [(c, T(4, 3))]])
        self.assertEqual(sorted(res.slots[0]["eliminated"]), ["A1", "B1"])
        self.assertEqual(s.pos[b], T(4, 4))

    def test_void_move_still_counts(self) -> None:
        """A piece killed earlier in the turn has its later move voided: the slot is spent, nothing happens."""
        s = empty()
        a, b, c = put(s, "A1", 3, 3), put(s, "B1", 5, 3), put(s, "A2", 0, 0)
        put(s, "A5", 0, 4), put(s, "B5", 8, 4)
        put(s, "A7", 0, 7), put(s, "A8", 0, 8)
        put(s, "B7", 8, 0), put(s, "B8", 8, 1), put(s, "B9", 8, 8)
        res = R.resolve_turn(s, [[(c, T(1, 0)), (a, T(3, 4))], [(b, T(3, 3))]])
        first = {m["piece"]: m["outcome"] for m in res.slots[0]["moves"]}
        self.assertEqual(first["B1"], R.BRACED)                                                  # B1 lands on the stationary A1: both fall
        self.assertEqual({m["piece"]: m["outcome"] for m in res.slots[1]["moves"]}["A1"], R.VOID)
        self.assertEqual((s.pos[a], s.pos[b]), (-1, -1))


class Strategos(unittest.TestCase):
    def base(self) -> tuple[State, int, int]:
        s = empty()
        # Legal one-order plans need at least five surviving pieces. Harmless home-rank
        # Scouts isolate the Strategos interaction while keeping the submitted plans legal.
        for side, row in (("A", 0), ("B", 7)):
            for number, col in ((2, 0), (3, 1), (7, 7), (8, 8)):
                put(s, f"{side}{number}", row, col)
        return s, put(s, "A5", 2, 2), put(s, "B5", 6, 6)

    def test_strategos_eliminated_loses(self) -> None:
        s, a5, b5 = self.base()
        scout = put(s, "B1", 3, 2)
        put(s, "A1", 8, 0)
        res = R.resolve_turn(s, [[(a5, T(2, 3))], [(scout, T(2, 2))]])           # the Strategos moves away: the Scout lands on an empty tile
        self.assertIsNone(res.outcome)
        s, a5, b5 = self.base()
        scout = put(s, "B1", 3, 2)
        put(s, "A1", 8, 0)
        res = R.resolve_turn(s, [[(R.piece_from_id("A1", 9), T(8, 1))], [(scout, T(2, 2))]])
        self.assertEqual((res.outcome.kind, res.outcome.winner, res.outcome.reason), ("win", 1, "strategos"))

    def test_strategos_moving_into_a_clash_loses(self) -> None:
        s, a5, b5 = self.base()
        scout = put(s, "B1", 4, 2)
        put(s, "A1", 8, 0)
        res = R.resolve_turn(s, [[(a5, T(3, 2))], [(scout, T(3, 2))]])
        self.assertEqual((res.outcome.winner, res.outcome.reason), (1, "strategos"))
        self.assertEqual(sorted(res.slots[0]["eliminated"]), ["A5", "B1"])

    def test_both_strategoi_together_ask_for_the_secret_choice(self) -> None:
        s, a5, b5 = self.base()
        s.place(b5, T(4, 2))
        res = R.resolve_turn(s, [[(a5, T(3, 2))], [(b5, T(3, 2))]])
        self.assertEqual(res.outcome.kind, "mutual")
        self.assertFalse(res.finished)

    def test_mutual_choice_table(self) -> None:
        self.assertIsNone(R.mutual_outcome("continue", "continue"))
        self.assertEqual(R.mutual_outcome("stop", "stop").kind, "draw")
        o = R.mutual_outcome("continue", "stop")
        self.assertEqual((o.kind, o.winner), ("win", 0))
        o = R.mutual_outcome("stop", "continue")
        self.assertEqual((o.kind, o.winner), ("win", 1))
        with self.assertRaises(R.RuleError):
            R.mutual_outcome("maybe", "stop")

    def test_after_both_continue_the_strategoi_are_not_missed(self) -> None:
        s = empty()
        a, b = put(s, "A1", 3, 3), put(s, "B1", 8, 8)
        s.strategoi_gone = True
        self.assertEqual(R.check_end(s).reason, "insufficient_scoring_potential")

    def test_wipeout_is_a_draw_and_one_sided_annihilation_a_win(self) -> None:
        s = empty()
        s.strategoi_gone = True
        self.assertEqual(R.check_end(s).kind, "draw")
        put(s, "A1", 3, 3)
        o = R.check_end(s)
        self.assertEqual((o.kind, o.winner, o.reason), ("win", 0, "annihilation"))


class Core(unittest.TestCase):
    def points(self, *placements: tuple[str, int, int]) -> tuple[int, int]:
        s = empty()
        for p, r, c in placements:
            put(s, p, r, c)
        return s.core_points()

    def test_the_printed_examples(self) -> None:
        self.assertEqual(self.points(("A5", 4, 4)), (6, 0))                                             # a Strategos on the centre
        self.assertEqual(self.points(("A5", 3, 3), ("A4", 3, 4)), (5, 0))                              # Strategos and Warden
        self.assertEqual(self.points(("A4", 3, 3), ("A6", 4, 4)), (6, 0))                              # two Wardens, one on the centre
        self.assertEqual(self.points(("A5", 3, 3), ("A1", 3, 4), ("A2", 5, 5)), (5, 0))                # Strategos and two Scouts
        self.assertEqual(self.points(("A4", 3, 3), ("A6", 3, 4), ("A1", 5, 5)), (5, 0))                # two Wardens and a Scout
        self.assertEqual(self.points(("A1", 2, 3)), (0, 0))                                             # outside the core

    def test_five_points_win_at_once_for_one_side(self) -> None:
        s = empty()
        put(s, "A5", 3, 3), put(s, "A4", 3, 4), put(s, "B5", 8, 4)
        o = R.check_end(s)
        self.assertEqual((o.kind, o.winner, o.reason), ("win", 0, "core"))

    def test_four_points_do_not(self) -> None:
        s = empty()
        put(s, "A4", 3, 3), put(s, "A6", 3, 4), put(s, "A5", 0, 4), put(s, "B5", 8, 4)
        self.assertIsNone(R.check_end(s))

    def test_both_at_five_the_centre_decides(self) -> None:
        s = empty()
        put(s, "A5", 3, 3), put(s, "A4", 3, 4)                      # 5
        put(s, "B1", 4, 4), put(s, "B2", 5, 5), put(s, "B3", 5, 3)    # 2 + 1 + 1 = 4, add another
        put(s, "B4", 5, 4)                                           # 2 -> 6
        self.assertEqual(s.core_points(), (5, 6))
        s.place(R.strategos_of(1), T(8, 4))
        o = R.check_end(s)
        self.assertEqual((o.kind, o.winner, o.reason), ("win", 1, "tiebreak_centre"))

    def test_both_at_five_fewest_pieces_decides(self) -> None:
        s = empty()
        put(s, "A5", 3, 3), put(s, "A4", 3, 4)                                          # 5 points, two pieces
        put(s, "B1", 3, 5), put(s, "B2", 5, 3), put(s, "B3", 5, 5), put(s, "B7", 4, 3), put(s, "B8", 4, 5)   # five Scouts = 5
        put(s, "B5", 8, 4)
        self.assertEqual(s.core_points(), (5, 5))
        o = R.check_end(s)
        self.assertEqual((o.kind, o.winner, o.reason), ("win", 0, "tiebreak_fewest"))

    def test_still_level_goes_to_sudden_death(self) -> None:
        s = empty()
        put(s, "A5", 3, 3), put(s, "A4", 3, 4)
        put(s, "B5", 5, 5), put(s, "B4", 5, 4)
        o = R.check_end(s)
        self.assertEqual(o.kind, "sudden_death")
        s.sudden_death = True
        self.assertIsNone(R.check_end(s))
        self.assertEqual(R.settle_sudden_death(s).kind, "draw")
        s.kill(R.piece_from_id("B4", 9))
        s.place(R.piece_from_id("B4", 9), T(0, 0))
        self.assertEqual(R.settle_sudden_death(s).winner, 0)

    def test_turn_limit(self) -> None:
        s = empty()
        put(s, "A5", 0, 4), put(s, "B5", 8, 4), put(s, "A1", 3, 3)
        self.assertEqual(R.adjudicate_turn_limit(s).winner, 0)
        s2 = empty()
        put(s2, "A5", 0, 4), put(s2, "B5", 8, 4)
        self.assertEqual(R.adjudicate_turn_limit(s2).kind, "draw")


if __name__ == "__main__":
    unittest.main()

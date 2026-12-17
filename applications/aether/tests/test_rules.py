"""The rules of Aether Shift, rule by rule, including each defect of the original game that was corrected (see docs/RULES.md)."""
from __future__ import annotations

import random
import unittest
from dataclasses import replace

from applications.aether import rules as R
from applications.aether.tests.support import at, horizontal, position, tile, vertical


class Setup(unittest.TestCase):
    def test_initial_board_and_architects(self) -> None:
        state = R.new_game(1)
        self.assertEqual(state.pos, (at(0, 2), at(4, 2)))
        self.assertEqual(sum(1 for t in state.board if t), 7)
        self.assertEqual(R.cell_view(state.board[at(2, 2)])["type"], "CROSS")
        self.assertTrue(all(not state.board[c] for c in R.WELLS))
        self.assertEqual([R.resonators_left(state, p) for p in R.PLAYERS], [4, 4])
        self.assertEqual(state.left, 2)

    def test_openings_match_the_original_shapes(self) -> None:
        self.assertEqual(R.cell_view(tile(R.STRAIGHT))["open"], [True, False, True, False])
        self.assertEqual(R.cell_view(tile(R.CURVE))["open"], [True, True, False, False])
        self.assertEqual(R.cell_view(tile(R.T_JUNCTION))["open"], [False, True, True, True])
        self.assertEqual(R.cell_view(tile(R.CURVE, 1))["open"], [False, True, True, False])      # clockwise
        self.assertEqual(R.cell_view(tile(R.CROSS, 3))["open"], [True, True, True, True])

    def test_deck_is_seeded_and_fair(self) -> None:
        self.assertEqual(R.make_deck(5), R.make_deck(5))
        self.assertNotEqual(R.make_deck(5), R.make_deck(6))
        for start in (0, 6, 12):
            self.assertEqual(sorted(R.make_deck(5)[start:start + 6]), [0, 0, 1, 1, 2, 2])
        self.assertEqual(len(R.make_deck(5)), sum(1 for t in R.initial_board() if not t))

    def test_public_view_hides_the_order_of_later_tiles(self) -> None:
        state = R.new_game(3)
        views = {R.public_view(state, random.Random(i)).deck for i in range(20)}
        self.assertGreater(len(views), 1)
        for deck in views:
            self.assertEqual(deck[:2], state.deck[:2])
            self.assertEqual(sorted(deck), sorted(state.deck))


class Placing(unittest.TestCase):
    def test_place_next_to_the_architect_takes_the_visible_tile_in_your_colour(self) -> None:
        state = R.new_game(2)
        after = R.apply(state, ("PLACE", at(0, 1)))
        view = R.cell_view(after.board[at(0, 1)])
        self.assertEqual(view["type"], R.TYPE_NAMES[R.upcoming(state)[0]])
        self.assertEqual((view["rotation"], view["color"], after.placed, after.left), (0, "red", 1, 1))

    def test_place_needs_an_empty_adjacent_square(self) -> None:
        state = R.new_game(2)
        self.assertIsNotNone(R.action_error(state, ("PLACE", at(0, 2))))
        self.assertIsNotNone(R.action_error(state, ("PLACE", at(3, 0))))
        with self.assertRaises(R.IllegalAction):
            R.apply(state, ("PLACE", at(3, 0)))


class Rotating(unittest.TestCase):
    def test_no_one_may_rotate_a_locked_tile_not_even_its_owner(self) -> None:
        for lock in R.PLAYERS:
            state = position({(2, 2): vertical(R.NEUTRAL, lock), (0, 0): vertical(), (4, 4): vertical()}, red=(0, 0), blue=(4, 4))
            self.assertIn("locked", R.action_error(state, ("ROTATE", at(2, 2))))

    def test_a_cross_cannot_be_rotated_as_a_free_pass(self) -> None:
        self.assertIsNotNone(R.action_error(R.new_game(1), ("ROTATE", at(2, 2))))

    def test_rotate_turns_a_quarter_clockwise(self) -> None:
        after = R.apply(R.new_game(1), ("ROTATE", at(0, 2)))
        self.assertEqual(R.cell_view(after.board[at(0, 2)])["rotation"], 90)


class Shifting(unittest.TestCase):
    def test_every_row_and_column_can_be_pushed_both_ways(self) -> None:
        offered = {R.shift_from_click(cell, d) for cell in range(R.CELLS) for d in R.click_directions(cell)}
        self.assertEqual(offered, set(R.SHIFT_IDS))

    def test_corners_offer_two_pushes_and_edges_one(self) -> None:
        self.assertEqual(R.click_directions(at(0, 0)), ("down", "right"))
        self.assertEqual(R.click_directions(at(4, 4)), ("up", "left"))
        self.assertEqual(R.click_directions(at(0, 2)), ("down",))
        self.assertEqual(R.click_directions(at(2, 2)), ())
        self.assertIsNone(R.shift_from_click(at(0, 2), "up"))

    def test_push_wraps_and_carries_architects(self) -> None:
        state = position({(0, 4): vertical(), (0, 0): horizontal(), (4, 4): vertical()}, red=(0, 4), blue=(4, 4))
        after = R.apply(state, ("SHIFT", R.shift_id("row", 0, 1)))
        self.assertEqual(after.pos[0], at(0, 0))
        self.assertEqual(after.board[at(0, 0)], state.board[at(0, 4)])
        self.assertEqual(after.board[at(0, 1)], state.board[at(0, 0)])

    def test_a_line_holding_a_resonator_cannot_move(self) -> None:
        state = position({(0, 0): vertical(R.RED, R.RED), (3, 3): vertical(), (4, 4): vertical()}, red=(3, 3), blue=(4, 4))
        for sid in (R.shift_id("row", 0, 1), R.shift_id("row", 0, -1), R.shift_id("col", 0, 1), R.shift_id("col", 0, -1)):
            self.assertIn("locked", R.action_error(state, ("SHIFT", sid)))
        self.assertIsNone(R.action_error(state, ("SHIFT", R.shift_id("col", 3, 1))))

    def test_the_opponents_push_cannot_be_undone_immediately(self) -> None:
        state = R.new_game(4)
        push = R.shift_id("col", 1, 1)
        state = R.apply(state, ("SHIFT", push))
        state = R.apply(state, ("ROTATE", at(0, 2)))
        self.assertEqual(state.active, R.BLUE)
        self.assertIsNotNone(R.action_error(state, ("SHIFT", R.shift_inverse(push))))
        self.assertIsNone(R.action_error(state, ("SHIFT", push)))
        state = R.apply(state, ("ROTATE", at(4, 2)))
        state = R.apply(state, ("ROTATE", at(4, 2)))
        self.assertIsNone(R.action_error(state, ("SHIFT", R.shift_inverse(push))))      # one turn only

    def test_a_push_that_changes_nothing_is_not_a_move(self) -> None:
        state = position({(1, 1): vertical(), (3, 3): vertical()}, red=(1, 1), blue=(3, 3))
        self.assertIsNotNone(R.action_error(state, ("SHIFT", R.shift_id("row", 0, 1))))


class Advancing(unittest.TestCase):
    def test_both_openings_must_meet(self) -> None:
        state = position({(1, 1): horizontal(), (1, 2): horizontal(), (2, 1): vertical(), (4, 4): vertical()}, red=(1, 1), blue=(4, 4))
        self.assertIsNone(R.action_error(state, ("ADVANCE", at(1, 2))))
        self.assertIsNotNone(R.action_error(state, ("ADVANCE", at(2, 1))))
        self.assertIsNotNone(R.action_error(state, ("ADVANCE", at(1, 3))))
        self.assertEqual(R.apply(state, ("ADVANCE", at(1, 2))).pos[0], at(1, 2))


class Attuning(unittest.TestCase):
    def test_attune_locks_and_spends_a_resonator(self) -> None:
        after = R.apply(R.new_game(1), ("ATTUNE", at(0, 2)))
        self.assertEqual(R.tile_lock(after.board[at(0, 2)]), R.RED)
        self.assertEqual(R.resonators_left(after, R.RED), 3)
        self.assertIsNotNone(R.action_error(after, ("ATTUNE", at(0, 2))))

    def test_a_grey_tile_cannot_capture_a_well_but_a_coloured_one_can(self) -> None:
        for colour, allowed in ((R.NEUTRAL, False), (R.RED, True), (R.BLUE, True)):
            state = position({(0, 0): vertical(colour), (4, 4): vertical()}, red=(0, 0), blue=(4, 4))
            self.assertEqual(R.action_error(state, ("ATTUNE", at(0, 0))) is None, allowed)

    def test_only_your_own_square_and_only_with_resonators(self) -> None:
        state = position({(1, 1): vertical(R.NEUTRAL), (1, 3): vertical(), (4, 4): vertical()}, red=(1, 1), blue=(4, 4))
        self.assertIsNotNone(R.action_error(state, ("ATTUNE", at(1, 3))))
        spent = {(0, c): vertical(R.NEUTRAL, R.RED) for c in range(1, 5)}
        broke = position({**spent, (1, 1): vertical(), (4, 4): vertical()}, red=(1, 1), blue=(4, 4))
        self.assertIn("no resonators", R.action_error(broke, ("ATTUNE", at(1, 1))))


def _column(col: int, colour: int, gap: int | None = None) -> dict[tuple[int, int], int]:
    return {(r, col): (horizontal(colour) if r == gap else vertical(colour)) for r in range(5)}


class PathVictory(unittest.TestCase):
    def test_a_path_counts_only_for_its_colour_and_grey(self) -> None:
        board = position({**_column(0, R.RED), (4, 4): vertical()}, red=(0, 0), blue=(4, 4)).board
        self.assertEqual(len(R.winning_path(board, R.RED)), 5)
        self.assertEqual(R.winning_path(board, R.BLUE), ())
        grey = position({**_column(0, R.NEUTRAL), (4, 4): vertical()}, red=(0, 0), blue=(4, 4)).board
        self.assertTrue(R.winning_path(grey, R.RED) and R.winning_path(grey, R.BLUE))

    def test_the_path_must_open_onto_both_edges(self) -> None:
        tiles = _column(1, R.NEUTRAL)
        tiles[(0, 1)] = tile(R.CURVE, 1)                 # opens east and south, not north
        board = position({**tiles, (4, 4): vertical()}, red=(1, 1), blue=(4, 4)).board
        self.assertEqual(R.winning_path(board, R.RED), ())
        self.assertEqual(R.winning_path(board, R.BLUE), ())

    def test_completing_your_path_wins_at_once(self) -> None:
        state = position({**_column(0, R.RED, gap=2), (4, 4): vertical()}, red=(0, 0), blue=(4, 4))
        after = R.apply(state, ("ROTATE", at(2, 0)))
        self.assertEqual((after.winner, after.reason, after.left), (R.RED, "path", 1))
        self.assertEqual(after.win_path, tuple(at(r, 0) for r in range(5)))
        self.assertEqual(R.legal_actions(after), [])

    def test_completing_the_opponents_path_wins_it_for_them(self) -> None:
        state = position({**_column(0, R.BLUE, gap=2), (4, 4): vertical()}, red=(4, 4), blue=(0, 0))
        after = R.apply(state, ("ROTATE", at(2, 0)))
        self.assertEqual((after.winner, after.reason), (R.BLUE, "path"))

    def test_if_one_action_completes_both_the_player_who_acted_wins(self) -> None:
        for active in R.PLAYERS:
            state = position({**_column(0, R.NEUTRAL, gap=2), (4, 4): vertical()}, red=(0, 0), blue=(4, 4), active=active)
            self.assertEqual(R.apply(state, ("ROTATE", at(2, 0))).winner, active)

    def test_nobody_can_win_in_the_first_two_turns_of_the_game(self) -> None:
        frontier = [R.new_game(1)]
        for _ in range(3):                              # three single actions by Red, the fastest side to move
            frontier = [R.apply(s, a, check=False) for s in frontier for a in R.legal_actions(s)]
            self.assertFalse(any(s.winner for s in frontier))
            frontier = list({(s.board, s.pos): replace(s, active=R.RED, left=2, shifts_prev=(), seen=()) for s in frontier}.values())


class WellVictory(unittest.TestCase):
    def test_three_wells_win_when_the_turn_ends(self) -> None:
        tiles = {(0, 0): vertical(R.RED, R.RED), (0, 4): vertical(R.RED, R.RED), (4, 0): vertical(R.RED), (4, 4): vertical(), (2, 2): vertical()}
        state = position(tiles, red=(4, 0), blue=(4, 4))
        mid = R.apply(state, ("ATTUNE", at(4, 0)))
        self.assertEqual(mid.winner, 0)                  # not before the second action
        after = R.apply(mid, ("ROTATE", at(2, 2)))
        self.assertEqual((after.winner, after.reason), (R.RED, "wells"))


class TurnsAndAdjudication(unittest.TestCase):
    def test_two_actions_then_the_other_architect(self) -> None:
        state = R.apply(R.new_game(1), ("ROTATE", at(0, 2)))
        self.assertEqual((state.active, state.left, state.turn), (R.RED, 1, 1))
        state = R.apply(state, ("ROTATE", at(0, 2)))
        self.assertEqual((state.active, state.left, state.turn), (R.BLUE, 2, 2))

    def test_turn_limit_is_decided_on_wells_then_reach_then_drawn(self) -> None:
        base = {(1, 1): vertical(), (3, 3): vertical(), (2, 2): horizontal()}

        def last_turn(extra):
            state = position({**base, **extra}, red=(1, 1), blue=(3, 3), turn=R.MAX_TURNS)
            return R.apply(R.apply(state, ("ROTATE", at(2, 2))), ("ROTATE", at(2, 2)))

        self.assertEqual((last_turn({(0, 0): vertical(R.BLUE, R.BLUE)}).winner, last_turn({(0, 0): vertical(R.BLUE, R.BLUE)}).detail), (R.BLUE, "wells"))
        reach = last_turn({(0, 3): vertical(R.RED)})
        self.assertEqual((reach.winner, reach.reason, reach.detail), (R.RED, "limit", "reach"))
        even = last_turn({})
        self.assertEqual((even.winner, even.detail), (R.DRAW, "even"))

    def test_a_position_repeated_three_times_is_adjudicated(self) -> None:
        state = R.new_game(1)
        for _ in range(40):
            if state.winner:
                break
            target = state.position(state.active)
            state = R.apply(state, ("ROTATE", target))
            state = R.apply(state, ("ROTATE", target))      # a straight turned twice is where it started, but turned
        self.assertEqual(state.reason, "repetition")
        self.assertLess(state.turn, R.MAX_TURNS)

    def test_resignation(self) -> None:
        state = R.resign(R.new_game(1), R.RED)
        self.assertEqual((state.winner, state.reason), (R.BLUE, "resign"))
        with self.assertRaises(R.IllegalAction):
            R.resign(state, R.BLUE)


class Consistency(unittest.TestCase):
    def test_listed_actions_are_exactly_the_allowed_ones_over_random_games(self) -> None:
        everything = [(k, c) for k in ("PLACE", "ROTATE", "ADVANCE", "ATTUNE") for c in range(R.CELLS)] + [("SHIFT", s) for s in R.SHIFT_IDS]
        for seed in range(6):
            rng, state = random.Random(seed), R.new_game(seed, first=1 + seed % 2)
            while not state.winner:
                legal = R.legal_actions(state)
                self.assertTrue(legal)
                self.assertEqual(sorted(legal), sorted(a for a in everything if R.action_error(state, a) is None))
                state = R.apply(state, rng.choice(legal))
                self.assertTrue(all(state.board[p] for p in state.pos), "an architect always stands on a tile")
                self.assertTrue(all(0 <= R.resonators_left(state, p) <= 4 for p in R.PLAYERS))
                self.assertEqual(sum(1 for t in state.board if t), 7 + state.placed)
            self.assertLessEqual(state.turn, R.MAX_TURNS)

    def test_save_and_load_round_trip_and_rejects_tampering(self) -> None:
        rng, state = random.Random(9), R.new_game(9)
        for _ in range(25):
            if not state.winner:
                state = R.apply(state, rng.choice(R.legal_actions(state)))
        self.assertEqual(R.from_dict(R.to_dict(state)), state)
        for field, bad in (("board", [0] * 24), ("pos", [99, 0]), ("active", 3), ("v", 0), ("placed", 99), ("deck", [3])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                R.from_dict({**R.to_dict(state), field: bad})
        with self.assertRaises(ValueError):
            R.from_dict({"v": R.RULES_VERSION})


if __name__ == "__main__":
    unittest.main()

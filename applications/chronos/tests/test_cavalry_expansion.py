"""Rules v5: the 15x15 board, full-capacity armies on 11x11 and 13x13, and the optional Cavalry.

The geometry is checked against a reference written here from the written rules (not from ``rules.KIND_RANGES``), the movement and scoring rules on constructed
positions, and the persistence, API and AI layers on every board and army they can meet."""
from __future__ import annotations

import io
import itertools
import json
import random
import tempfile
import unittest
from pathlib import Path

from applications.chronos import rules as R
from applications.chronos.app import ChronosApp, load_settings
from applications.chronos.bridge import SlaiBridge
from applications.chronos.heur import Ctx, STYLES, evaluate, random_plan, situation
from applications.chronos.match import Match, seats_for
from applications.chronos.npc import LEVELS, Npc
from applications.chronos.opponent import OpponentModel
from applications.chronos.routes import router
from applications.chronos.search import make_candidates, run_search
from applications.chronos.tests.support import make_brain
from applications.tools.errors import AppError
from applications.tools.server import Request

CAPACITY = {9: 9, 11: 11, 13: 13, 15: 30}
ROWS = {9: 1, 11: 1, 13: 1, 15: 2}


def rules_for(size: int, cavalry: bool = False, **kw) -> R.Rules:
    return R.Rules(size=size, cavalry=cavalry, **kw)


def board_state(size: int = 13, cavalry: bool = True, army=(3, 2), *, gone: bool = True) -> R.State:
    """An empty board with the armies' kinds: pieces are then placed one by one."""
    rules = rules_for(size, cavalry)
    return R.State(rules, [-1] * (2 * rules.capacity), strategoi_gone=gone, armies=[army, army])


def populated(size: int = 13, cavalry: bool = True, army=(3, 2), *, gone: bool = True) -> R.State:
    """Both armies on their classic deployments."""
    rules = rules_for(size, cavalry)
    state = R.State.initial(rules, [R.formation_tiles(rules, s, "classic", army) for s in (0, 1)], [army, army])
    state.strategoi_gone = gone
    return state


def cleared(state: R.State) -> R.State:
    """The same armies, every piece off the board (pieces are then placed one by one)."""
    for p in range(2 * state.cap):
        state.kill(p)
    return state


def kind_index(state: R.State, side: int, kind: int, n: int = 0) -> int:
    """The n-th piece of ``side`` that is of ``kind``."""
    return [p for p in range(side * state.cap, (side + 1) * state.cap) if state.kinds[p] == kind][n]


def tile(size: int, row: int, col: int) -> int:
    return row * size + col


# ---------------------------------------------------------------------------------------------------------------------------------------- reference geometry
def reference_reach(size: int, kind: int, src: int) -> dict[int, tuple[int, ...]]:
    """Destination -> crossed tiles in order, from the written rules: Scout 1-2 straight and 1 diagonal; Warden 1 straight; Strategos 1 in any of 8 directions;
    Cavalry 1-3 straight and 1-2 diagonal. Every step stays on the board and goes along one line."""
    straight = {R.SCOUT: 2, R.WARDEN: 1, R.STRATEGOS: 1, R.CAVALRY: 3}[kind]
    diagonal = {R.SCOUT: 1, R.WARDEN: 0, R.STRATEGOS: 1, R.CAVALRY: 2}[kind]
    r0, c0 = divmod(src, size)
    out: dict[int, tuple[int, ...]] = {}
    for dr, dc in itertools.product((-1, 0, 1), repeat=2):
        if (dr, dc) == (0, 0):
            continue
        limit = straight if dr == 0 or dc == 0 else diagonal
        for n in range(1, limit + 1):
            r, c = r0 + dr * n, c0 + dc * n
            if not (0 <= r < size and 0 <= c < size):
                break
            out[r * size + c] = tuple((r0 + dr * k) * size + c0 + dc * k for k in range(1, n))
    return out


class Boards(unittest.TestCase):
    def test_capacity_rows_and_zone_of_every_board(self):
        for size in R.SIZES:
            rules = rules_for(size)
            self.assertEqual((rules.capacity, rules.rows), (CAPACITY[size], ROWS[size]))
            for side in (0, 1):
                zone = R.deployment_zone(rules, side)
                self.assertEqual(len(zone), CAPACITY[size], size)
                self.assertEqual(list(zone), sorted(zone))
                expected_rows = range(ROWS[size]) if side == 0 else range(size - ROWS[size], size)
                self.assertEqual({t // size for t in zone}, set(expected_rows))
        self.assertEqual(R.SIZES, (9, 11, 13, 15))

    def test_the_core_is_three_by_three_with_a_double_centre_on_every_board(self):
        for size in R.SIZES:
            rules = rules_for(size)
            mid = size // 2
            mods = [R.modifier(rules, t) for t in range(size * size)]
            self.assertEqual(sorted(set(mods)), [0, 1, 2])
            self.assertEqual((mods.count(2), mods.count(1)), (1, 8))
            self.assertEqual(mods[mid * size + mid], 2)
            self.assertEqual(R.scoring_multipliers(rules), (2, 1, 1, 1, 1, 1, 1, 1, 1))

    def test_unsupported_boards_and_capacities_are_refused(self):
        for bad in (7, 8, 10, 12, 14, 16, 17, 0, -9, True, 9.0, "9", None):
            with self.assertRaises((R.RuleError, TypeError, ValueError), msg=repr(bad)):
                rules_for(bad).validate_new_match()
        for size, capacity in ((15, 9), (9, 11), (11, 13), (13, 11), (9, 30), (11, 30)):
            with self.assertRaises(R.RuleError, msg=(size, capacity)):
                R.Rules(size=size, capacity=capacity).validate_new_match()
        for size in (11, 13):                                              # the historical nine-piece army stays available for old games
            self.assertTrue(R.Rules(size=size, capacity=9).legacy)
        self.assertFalse(R.Rules(size=11).legacy)

    def test_cavalry_is_only_a_match_option_on_13_and_15(self):
        for size in R.SIZES:
            allowed = size in (13, 15)
            self.assertEqual(R.CAVALRY_SIZES, (13, 15))
            if allowed:
                rules_for(size, True).validate_new_match()
            else:
                with self.assertRaises(R.RuleError, msg=size):
                    rules_for(size, True).validate_new_match()
        self.assertFalse(R.Rules().cavalry, "the option is off by default")
        for bad in (1, 0, "yes", None):
            with self.assertRaises((R.RuleError, TypeError), msg=repr(bad)):
                R.Rules(size=13, cavalry=bad).validate_new_match()


class Armies(unittest.TestCase):
    def test_every_legal_army_of_every_board(self):
        for size in R.SIZES:
            for cavalry in ((False, True) if size in (13, 15) else (False,)):
                rules = rules_for(size, cavalry)
                options = R.army_options(rules)
                self.assertEqual(len(options), len(set(options)))
                self.assertIn(R.CLASSIC_ARMY, options)
                for scouts, cav in options:
                    kinds = R.army_kinds(rules.capacity, scouts, cav)
                    self.assertEqual(len(kinds), rules.capacity)
                    self.assertEqual((kinds.count(R.SCOUT), kinds.count(R.CAVALRY), kinds.count(R.STRATEGOS)), (scouts, cav, 1))
                    self.assertGreaterEqual(kinds.count(R.WARDEN), 1)
                    self.assertTrue(2 <= scouts <= 7 and 0 <= cav <= (2 if cavalry else 0))
                    self.assertEqual(R.validate_army(rules, (scouts, cav)), (scouts, cav))
                self.assertEqual(len(options), 6 * (3 if cavalry else 1))

    def test_composition_is_exact_and_integral(self):
        rules = rules_for(13, True)
        for bad in ((1, 0), (8, 0), (6, 3), (6, -1), (True, 0), (6, True), (6.0, 0), (6, 0.0), ("6", 0), (None, 0), (6,), (6, 0, 0), None, [6, 0, 1]):
            with self.assertRaises(R.RuleError, msg=repr(bad)):
                R.validate_army(rules, bad)
        self.assertEqual(R.validate_army(rules, [6, 2]), (6, 2), "a JSON list is an army")
        with self.assertRaises(R.RuleError):
            R.validate_army(rules_for(13, False), (6, 1))                  # Cavalry only when the match enables it
        with self.assertRaises(R.RuleError):
            R.validate_army(rules_for(9), (6, 1))

    def test_at_least_one_warden_on_every_board(self):
        for size, cav in ((9, 0), (11, 0), (13, 2), (15, 2)):
            cap = CAPACITY[size]
            self.assertEqual(R.army_kinds(cap, 7, cav).count(R.WARDEN), cap - 8 - cav)
        with self.assertRaises(R.RuleError):
            R.validate_army(rules_for(9), (8, 0))                          # 8 Scouts + the Strategos leave no Warden

    def test_the_strategos_stands_in_the_middle_of_the_identifiers(self):
        for cap, index in ((9, 4), (11, 5), (13, 6), (30, 14)):
            self.assertEqual(R.strategos_index(cap), index)
            for army in ((2, 0), (7, 0)):
                self.assertEqual(R.army_kinds(cap, *army)[index], R.STRATEGOS)
        self.assertEqual(R.army_kinds(9, 6), tuple(R.LINEUP), "the historical Classic line-up is unchanged")


class Identifiers(unittest.TestCase):
    def test_ids_round_trip_on_every_capacity(self):
        for cap in (9, 11, 13, 30):
            for p in range(2 * cap):
                pid = R.piece_id(p, cap)
                self.assertEqual(R.piece_from_id(pid, cap), p)
                self.assertEqual(pid[0], "A" if p < cap else "B")
        self.assertEqual([R.piece_id(p, 30) for p in (0, 8, 9, 29, 30, 39, 59)], ["A1", "A9", "A10", "A30", "B1", "B10", "B30"])
        self.assertEqual(R.piece_from_id("B10", 30), 39)
        self.assertEqual(R.piece_from_id("A9", 9), 8)

    def test_only_canonical_identifiers_are_accepted(self):
        for bad in ("A0", "A31", "B31", "A01", "A001", "a1", "C1", "A", "", " A1", "A1 ", "A1\n", "A-1", "A+1", "A1.0", "AA1", "A١", "Ａ1", 1, None, True, 1.5, b"A1"):
            with self.assertRaises(R.RuleError, msg=repr(bad)):
                R.piece_from_id(bad, 30)
        with self.assertRaises(R.RuleError):
            R.piece_from_id("A10", 9)                                      # nine pieces: A1..A9 only
        with self.assertRaises(R.RuleError):
            R.piece_from_id("B14", 13)
        self.assertEqual(R.piece_from_id("B13", 13), 25)

    def test_a_position_near_the_last_tile_of_the_fifteen_board(self):
        rules = rules_for(15, True)
        state = cleared(populated(15, True, (3, 2)))
        last = 15 * 15 - 1
        self.assertEqual(last, 224)
        cav = kind_index(state, 0, R.CAVALRY)
        state.place(cav, last - 3)
        self.assertEqual(R.reach(15, R.CAVALRY, last - 3).__len__(), len(reference_reach(15, R.CAVALRY, last - 3)))
        R.validate_plan(state, 0, [(cav, last)])
        res = R.resolve_slot(state, [(cav, last), None])
        self.assertEqual(state.pos[cav], 224)
        self.assertEqual(state.cell[224], cav)
        with self.assertRaises(R.RuleError):
            R.validate_plan(state, 0, [(cav, 225)])                        # off the board


class Geometry(unittest.TestCase):
    def test_every_tile_kind_and_board_matches_the_reference(self):
        for size in R.SIZES:
            for kind in (R.SCOUT, R.WARDEN, R.STRATEGOS, R.CAVALRY):
                for src in range(size * size):
                    expected = reference_reach(size, kind, src)
                    got = {d: tuple(c) for d, c in R.reach(size, kind, src)}
                    self.assertEqual(got, expected, (size, kind, src))
                    for dst, crossed in expected.items():
                        self.assertEqual(R.path_of(size, kind, src, dst), crossed)
                    for dst in set(range(size * size)) - set(expected):
                        self.assertIsNone(R.path_of(size, kind, src, dst))

    def test_interior_counts(self):
        for size in R.SIZES:
            mid = (size // 2) * size + size // 2
            self.assertEqual([len(R.reach(size, k, mid)) for k in (R.SCOUT, R.WARDEN, R.STRATEGOS, R.CAVALRY)], [12, 4, 8, 20])
        self.assertEqual(len(R.reach(13, R.CAVALRY, 0)), 8)               # a corner: 3 + 3 straight, 2 diagonal

    def test_the_cavalry_never_wraps_rows_and_never_leaves_the_line(self):
        for size in (13, 15):
            for src in range(size * size):
                r0, c0 = divmod(src, size)
                for dst, crossed in R.reach(size, R.CAVALRY, src):
                    r, c = divmod(dst, size)
                    dr, dc = r - r0, c - c0
                    self.assertTrue(dr == 0 or dc == 0 or abs(dr) == abs(dc))
                    self.assertLessEqual(max(abs(dr), abs(dc)), 3 if dr == 0 or dc == 0 else 2)
                    self.assertEqual(len(crossed), max(abs(dr), abs(dc)) - 1)

    def test_scout_and_warden_orders_and_geometry_are_unchanged(self):
        for size in R.SIZES:
            src = (size // 2) * size + size // 2
            self.assertEqual({d for d, c in R.reach(size, R.SCOUT, src) if c}, {src + 2, src - 2, src + 2 * size, src - 2 * size})
            self.assertTrue(all(len(c) <= 1 for _, c in R.reach(size, R.SCOUT, src)))
            self.assertEqual({d for d, _ in R.reach(size, R.WARDEN, src)}, {src + 1, src - 1, src + size, src - size})


class PathBlocking(unittest.TestCase):
    """A Cavalry on 13x13 at row 6, column 3 moves along row 6 to columns 4, 5 and 6."""

    def setUp(self):
        self.state = cleared(populated(13, True, (3, 2)))
        self.cav = kind_index(self.state, 0, R.CAVALRY)
        self.state.place(self.cav, tile(13, 6, 3))
        self.far = tile(13, 6, 6)

    def enemy(self, row: int, col: int, n: int = 0) -> int:
        p = kind_index(self.state, 1, R.SCOUT, n)
        self.state.place(p, tile(13, row, col))
        return p

    def play(self, foe=None) -> int:
        return R.resolve_slot(self.state, [(self.cav, self.far), foe])[1][0]

    def test_a_clear_line_lets_it_through(self):
        self.assertEqual(self.play(), R.MOVED)
        self.assertEqual(self.state.pos[self.cav], self.far)

    def test_an_enemy_on_the_first_or_second_tile_blocks_it(self):
        for col in (4, 5):
            state = self.state.copy()
            state.place(kind_index(state, 1, R.SCOUT), tile(13, 6, col))
            status = R.resolve_slot(state, [(self.cav, self.far), None])[1][0]
            self.assertEqual(status, R.BLOCKED, col)
            self.assertEqual(state.pos[self.cav], tile(13, 6, 3))

    def test_both_crossed_tiles_blocked_is_one_block(self):
        self.enemy(6, 4, 0)
        self.enemy(6, 5, 1)
        self.assertEqual(self.play(), R.BLOCKED)

    def test_an_enemy_on_the_destination_is_fought_not_blocked(self):
        victim = self.enemy(6, 6)
        status = self.play()
        self.assertEqual(status, R.BRACED, "a stationary enemy on the destination is a collision, the rules' own outcome")
        self.assertEqual((self.state.pos[victim], self.state.pos[self.cav]), (-1, -1))

    def test_diagonal_paths_are_checked_too(self):
        state = self.state.copy()
        state.place(self.cav, tile(13, 4, 4))
        enemy = kind_index(state, 1, R.SCOUT)
        state.place(enemy, tile(13, 5, 5))
        self.assertEqual(R.resolve_slot(state, [(self.cav, tile(13, 6, 6)), None])[1][0], R.BLOCKED)
        clear = self.state.copy()
        clear.place(self.cav, tile(13, 4, 4))
        self.assertEqual(R.resolve_slot(clear, [(self.cav, tile(13, 6, 6)), None])[1][0], R.MOVED)

    def test_a_departing_blocker_still_blocks_because_the_slot_reads_its_start(self):
        blocker = self.enemy(6, 5)
        status = R.resolve_slot(self.state, [(self.cav, self.far), (blocker, tile(13, 7, 5))])[1]
        self.assertEqual(status[0], R.BLOCKED)
        self.assertEqual(status[1], R.MOVED)
        self.assertEqual(self.state.pos[self.cav], tile(13, 6, 3))

    def test_friendly_pieces_do_not_block_but_a_friendly_destination_cancels(self):
        mine = kind_index(self.state, 0, R.SCOUT)
        self.state.place(mine, tile(13, 6, 4))
        self.assertEqual(self.play(), R.MOVED, "crossing a friend is allowed")
        self.assertEqual(self.state.pos[mine], tile(13, 6, 4))
        again = cleared(populated(13, True, (3, 2)))
        cav = kind_index(again, 0, R.CAVALRY)
        friend = kind_index(again, 0, R.SCOUT)
        again.place(cav, tile(13, 6, 3))
        again.place(friend, tile(13, 6, 6))
        self.assertEqual(R.resolve_slot(again, [(cav, tile(13, 6, 6)), None])[1][0], R.CANCELLED)
        self.assertEqual(again.pos[cav], tile(13, 6, 3))

    def test_two_cavalry_meeting_on_one_tile_clash(self):
        foe = kind_index(self.state, 1, R.CAVALRY)
        self.state.place(foe, tile(13, 6, 9))
        status = R.resolve_slot(self.state, [(self.cav, self.far), (foe, self.far)])[1]
        self.assertEqual(status, [R.CLASH, R.CLASH])
        self.assertEqual((self.state.pos[self.cav], self.state.pos[foe]), (-1, -1))

    def test_validation_accepts_a_blocked_path_because_blocking_depends_on_the_slot(self):
        self.enemy(6, 5)
        R.validate_plan(self.state, 0, [(self.cav, self.far)])

    def test_a_scout_blocked_across_its_middle_tile_still_works_as_before(self):
        state = cleared(populated(13, True, (3, 2)))
        scout, enemy = kind_index(state, 0, R.SCOUT), kind_index(state, 1, R.SCOUT)
        state.place(scout, tile(13, 6, 3))
        state.place(enemy, tile(13, 6, 4))
        self.assertEqual(R.resolve_slot(state, [(scout, tile(13, 6, 5)), None])[1][0], R.BLOCKED)


class CavalryScoring(unittest.TestCase):
    def test_values_and_the_scoring_table(self):
        self.assertEqual(R.VALUE, (1, 2, 3, 2))
        self.assertEqual(R.SCORE_VALUE, (1, 2, 3, 0))

    def test_a_cavalry_on_the_core_and_the_centre_scores_nothing(self):
        state = cleared(populated(13, True, (3, 2)))
        cav = kind_index(state, 0, R.CAVALRY)
        scout = kind_index(state, 0, R.SCOUT)
        centre = tile(13, 6, 6)
        state.place(cav, centre)
        self.assertEqual(state.core_points(), (0, 0))
        state.place(scout, tile(13, 6, 7))
        self.assertEqual(state.core_points(), (1, 0), "only the Scout scores: no centre multiplier for the Cavalry")
        state.place(cav, tile(13, 5, 5))
        state.place(scout, centre)
        self.assertEqual(state.core_points(), (2, 0), "a Scout on the centre scores double")

    def test_a_cavalry_on_the_centre_means_no_centre_holder_but_it_still_blocks_the_tile(self):
        state = cleared(populated(13, True, (3, 2)))
        cav = kind_index(state, 0, R.CAVALRY)
        state.place(cav, tile(13, 6, 6))
        self.assertEqual(state.centre_piece(), cav)
        self.assertIsNone(state.centre_holder())
        warden = kind_index(state, 1, R.WARDEN)
        state.place(warden, tile(13, 6, 7))
        self.assertEqual(R.resolve_slot(state, [None, (warden, tile(13, 6, 6))])[1][1], R.BRACED, "the centre can be contested: a Cavalry there is fought like any piece")
        self.assertEqual((state.pos[cav], state.pos[warden]), (-1, -1))
        state.place(warden, tile(13, 6, 7))
        R.resolve_slot(state, [None, (warden, tile(13, 6, 6))])
        self.assertEqual(state.centre_holder(), 1)

    def test_the_centre_tiebreak_ignores_a_cavalry_and_falls_to_fewest_pieces(self):
        state = cleared(populated(13, True, (3, 2)))
        # Both sides hold five points on the core. Side 0 uses two scoring pieces, side 1 three; a Cavalry sits on the centre.
        state.place(kind_index(state, 0, R.STRATEGOS), tile(13, 5, 5))
        state.place(kind_index(state, 0, R.WARDEN), tile(13, 5, 6))
        state.place(kind_index(state, 1, R.WARDEN, 0), tile(13, 7, 5))
        state.place(kind_index(state, 1, R.WARDEN, 1), tile(13, 7, 6))
        state.place(kind_index(state, 1, R.SCOUT), tile(13, 7, 7))
        state.place(kind_index(state, 0, R.CAVALRY), tile(13, 6, 6))
        state.place(kind_index(state, 0, R.CAVALRY, 1), tile(13, 12, 0))
        state.place(kind_index(state, 1, R.STRATEGOS), tile(13, 12, 6))
        state.place(kind_index(state, 0, R.WARDEN, 1), tile(13, 0, 0))
        self.assertEqual(state.core_points(), (5, 5))
        self.assertIsNone(state.centre_holder())
        self.assertEqual(state.core_pieces(), (2, 3), "the Cavalry is not counted among the pieces on the core")
        end = R.check_end(state)
        self.assertEqual((end.kind, end.reason, end.winner), ("win", "tiebreak_fewest", 0))
        state.place(kind_index(state, 0, R.CAVALRY), tile(13, 5, 7))
        scout = kind_index(state, 0, R.SCOUT)
        state.place(scout, tile(13, 6, 6))
        self.assertEqual(state.centre_holder(), 0, "a scoring piece on the centre decides it")

    def test_the_scoring_bound_counts_only_scoring_pieces(self):
        state = populated(13, True, (3, 2))
        full = R.maximum_core_points(state, 0)
        for p in [q for q in state.alive(0) if state.kinds[q] == R.CAVALRY]:
            state.kill(p)
        self.assertEqual(R.maximum_core_points(state, 0), full, "removing a Cavalry changes nothing")
        for p in list(state.alive(0)):
            if state.kinds[p] != R.CAVALRY:
                state.kill(p)
        survivors = [p for p in state.alive(0)]
        self.assertTrue(survivors == [] or all(state.kinds[p] == R.CAVALRY for p in survivors))
        self.assertEqual(R.maximum_core_points(state, 0), 0)

    def test_the_bound_equals_the_best_placement_found_by_brute_force(self):
        rng = random.Random(11)
        mods = [2, 1, 1, 1, 1, 1, 1, 1, 1]
        for trial in range(40):
            state = populated(13, True, (rng.randint(2, 4), rng.randint(0, 2)))
            scorers = [p for p in state.alive(0) if state.kinds[p] != R.CAVALRY]
            keep = set(rng.sample(scorers, rng.randint(0, 5)))
            for p in range(state.cap):
                if p not in keep and not (state.kinds[p] == R.CAVALRY and rng.random() < .5):
                    state.kill(p)
            values = [R.SCORE_VALUE[state.kinds[p]] for p in keep]
            best = max((sum(v * mods[t] for v, t in zip(values, slots)) for slots in itertools.permutations(range(9), len(values))), default=0)
            self.assertEqual(R.maximum_core_points(state, 0), best, trial)

    def test_the_bound_is_monotone_when_pieces_are_lost(self):
        rng = random.Random(5)
        state = populated(15, True, (4, 2))
        last = R.maximum_core_points(state, 0)
        order = rng.sample(state.alive(0), len(state.alive(0)))
        for p in order:
            state.kill(p)
            now = R.maximum_core_points(state, 0)
            self.assertLessEqual(now, last)
            last = now

    def test_a_side_of_only_cavalry_cannot_win_on_the_core(self):
        state = populated(13, True, (3, 2), gone=True)
        for p in state.alive(0):
            if state.kinds[p] != R.CAVALRY:
                state.kill(p)
        self.assertEqual(R.scoring_potential(state)[0], 0)
        self.assertEqual(len(state.alive(0)), 2, "the side still has pieces, so it is not annihilated")
        state.place(kind_index(state, 1, R.WARDEN), tile(13, 6, 6))
        end = R.check_end(state)
        self.assertEqual((end.kind, end.winner, end.reason), ("win", 1, "insufficient_scoring_potential"))

    def test_material_counts_the_cavalry_at_two(self):
        state = populated(13, True, (3, 2))
        wardens = 13 - 1 - 3 - 2
        self.assertEqual(state.material(0), 3 * 1 + wardens * 2 + 3 + 2 * 2)


class Formations(unittest.TestCase):
    def test_every_predefined_formation_of_every_board_army_and_side_is_a_legal_deployment(self):
        for size in R.SIZES:
            for cavalry in ((False, True) if size in (13, 15) else (False,)):
                rules = rules_for(size, cavalry)
                for army in R.army_options(rules):
                    for key in R.FORMATION_NAMES[:-1]:
                        for side in (0, 1):
                            tiles = R.formation_tiles(rules, side, key, army)
                            self.assertEqual(sorted(tiles), sorted(R.deployment_zone(rules, side)), (size, army, key, side))
                            self.assertEqual(R.validate_formation(rules, side, tiles), tiles)
                            self.assertEqual(R.parse_formation(rules, side, R.formation_view(rules, side, tiles)), tiles)
                            self.assertEqual(R.identify_formation(rules, side, tiles, army), key, (size, army, key, side))

    def test_the_five_predefined_formations_differ_on_every_board_and_army(self):
        for size in R.SIZES:
            for cavalry in ((False, True) if size in (13, 15) else (False,)):
                rules = rules_for(size, cavalry)
                for army in R.army_options(rules):
                    kinds = R.army_kinds(rules.capacity, *army)
                    seen = {}
                    for key in R.FORMATION_NAMES[:-1]:
                        tiles = R.formation_tiles(rules, 0, key, army)
                        layout = tuple(sorted((t, kinds[i]) for i, t in enumerate(tiles)))
                        self.assertNotIn(layout, seen, (size, army, key, seen.get(layout)))
                        seen[layout] = key

    def test_the_cavalry_and_strategos_have_a_defined_place(self):
        rules = rules_for(15, True)
        kinds = R.army_kinds(30, 3, 2)
        for key in R.FORMATION_NAMES[:-1]:
            tiles = R.formation_tiles(rules, 0, key, (3, 2))
            by_kind = {k: [tiles[i] for i, kk in enumerate(kinds) if kk == k] for k in (R.STRATEGOS, R.CAVALRY)}
            self.assertEqual(len(by_kind[R.STRATEGOS]), 1)
            self.assertEqual(len(by_kind[R.CAVALRY]), 2)
            self.assertEqual(rules.size - 1 - max(t // 15 for t in by_kind[R.STRATEGOS]) + 0, rules.size - 1 - by_kind[R.STRATEGOS][0] // 15)

    def test_the_historical_nine_by_nine_layouts_are_preserved(self):
        rules = R.Rules()
        for key, pattern in zip(R.FORMATION_NAMES[:-1], R.FORMATION_PATTERNS):
            tiles = R.formation_tiles(rules, 0, key)
            row = [R.KIND_NAMES.index("scout")] * 9
            kinds = R.army_kinds(9, 6)
            for i, t in enumerate(tiles):
                row[t] = kinds[i]
            self.assertEqual(tuple(row), tuple(pattern), key)
        self.assertEqual(R.formation_tiles(rules, 0, "classic"), list(range(9)))
        self.assertEqual(R.formation_tiles(rules, 1, "classic"), list(range(72, 81)))
        legacy = R.Rules(size=13, capacity=9)
        self.assertEqual(sorted(R.formation_tiles(legacy, 0, "classic")), list(range(2, 11)))

    def test_a_custom_deployment_must_use_the_whole_zone_and_nothing_else(self):
        rules = rules_for(15)
        zone = list(R.deployment_zone(rules, 0))
        R.validate_formation(rules, 0, zone[::-1])
        for bad in (zone[:-1], zone + [zone[0]], zone[:-1] + [100], [*zone[:-1], 15 * 15], [*zone[:-1], True], [*zone[:-1], "3"], "x", None, R.deployment_zone(rules, 1)):
            with self.assertRaises(R.RuleError, msg=repr(bad)[:60]):
                R.validate_formation(rules, 0, bad)

    def test_a_custom_formation_is_a_permutation_of_the_army_within_the_zone(self):
        rules = rules_for(13, True)
        army = (4, 2)
        rng = random.Random(8)
        zone = list(R.deployment_zone(rules, 1))
        for _ in range(20):
            rng.shuffle(zone)
            state = R.State.initial(rules, [R.formation_tiles(rules, 0, "classic", army), zone], [army, army])
            self.assertEqual(state.formations[1], "custom")


class PrivacyAndPersistence(unittest.TestCase):
    def match(self, size=15, cavalry=True, armies=((2, 2), (7, 0))) -> Match:
        rules = rules_for(size, cavalry)
        m = Match("exp", "player-npc", rules, seats_for("player-npc"), seed=3)
        m.begin_deployment()
        for side in (0, 1):
            m.submit_formation(side, R.formation_tiles(rules, side, "distributed_defence", armies[side]), armies[side])
        return m

    def test_army_and_formation_are_committed_together_and_revealed_together(self):
        rules = rules_for(15, True)
        m = Match("hid", "player-npc", rules, seats_for("player-npc"), seed=1)
        m.begin_deployment()
        m.submit_formation(0, R.formation_tiles(rules, 0, "classic", (2, 2)), (2, 2))
        view = m.view(0)
        self.assertIsNone(view["deployment"]["armies"])
        theirs = [p for p in view["board"]["pieces"] if p["side"] == 1]
        self.assertEqual(len(theirs), 30)
        self.assertTrue(all(p["tile"] < 0 for p in theirs), "the other army has no position before the reveal")
        with self.assertRaises(R.RuleError) as error:
            m.submit_formation(0, R.formation_tiles(rules, 0, "classic", (7, 0)), (7, 0))
        self.assertEqual(error.exception.code, "deployment_locked")
        self.assertEqual(m.army_choices[0], (2, 2), "a refused change leaves the commitment alone")
        m.submit_formation(1, R.formation_tiles(rules, 1, "classic", (5, 1)), (5, 1))
        self.assertEqual(m.view(0)["deployment"]["armies"], [[2, 2], [5, 1]])
        self.assertTrue(all(p["tile"] >= 0 for p in m.view(0)["board"]["pieces"]))

    def test_what_the_other_side_committed_is_not_visible_before_the_reveal(self):
        rules = rules_for(15, True)
        views = []
        for army, key in (((7, 0), "classic"), ((2, 2), "flank_reinforcement")):
            m = Match("hid", "player-npc", rules, seats_for("player-npc"), seed=1)
            m.begin_deployment()
            m.submit_formation(1, R.formation_tiles(rules, 1, key, army), army)
            views.append(json.dumps(m.view(0), sort_keys=True))
            self.assertIsNone(m.view(0)["deployment"]["armies"])
        self.assertEqual(views[0], views[1], "the viewer who has not committed sees nothing of the other commitment")
        self.assertNotIn("(7, 0)", views[0])

    def test_v5_round_trip_on_every_board(self):
        for size, cavalry, armies in ((9, False, ((2, 0), (7, 0))), (11, False, ((4, 0), (5, 0))), (13, True, ((3, 2), (7, 1))), (15, False, ((6, 0), (2, 0))), (15, True, ((7, 2), (2, 2)))):
            m = self.match(size, cavalry, armies)
            doc = json.loads(json.dumps(m.to_json()))
            self.assertEqual(doc["rulesVersion"], R.RULES_VERSION)
            self.assertEqual((doc["rules"]["capacity"], doc["rules"]["cavalry"]), (CAPACITY[size], cavalry))
            back = Match.from_json(doc)
            self.assertEqual(back.state.key(), m.state.key())
            self.assertEqual(back.state.kinds, m.state.kinds)
            self.assertEqual(back.rules, m.rules)
            self.assertEqual(back.fingerprint(), m.fingerprint())

    def test_the_fingerprint_covers_the_new_fields(self):
        base = R.Rules(size=13)
        self.assertNotEqual(base.fingerprint(), R.Rules(size=13, cavalry=True).fingerprint())
        self.assertNotEqual(base.fingerprint(), R.Rules(size=13, capacity=9).fingerprint())
        self.assertNotEqual(R.Rules(size=15).fingerprint(), R.Rules(size=15, cavalry=True).fingerprint())

    def test_historical_fingerprints_do_not_include_the_new_fields_and_do_not_change(self):
        for version in R.MIGRATABLE_VERSIONS:
            for size in (9, 11, 13):
                rules = R.Rules(size=size, capacity=9)
                expected = R.Rules(size=size, capacity=9)
                self.assertEqual(rules.fingerprint(version), expected.fingerprint(version))
        import hashlib
        r = R.Rules()
        old = hashlib.sha256(json.dumps(("chronos.rules.v4", R.ACTION_SCHEMA, r.size, r.moves_per_turn, r.win_points, r.max_turns, r.tactical_delays, r.max_delays)).encode()).hexdigest()
        self.assertEqual(r.fingerprint("chronos.rules.v4"), old, "the v4 fingerprint is byte-for-byte what it was")
        with self.assertRaises(R.RuleError):
            R.Rules(size=13, cavalry=True).fingerprint("chronos.rules.v4")        # an old version cannot describe the new rules
        with self.assertRaises(R.RuleError):
            R.Rules(size=15).fingerprint("chronos.rules.v3")

    def test_legacy_documents_replay_unchanged(self):
        for size in (9, 11, 13):
            rules = R.Rules(size=size, capacity=9)
            m = Match("old", "player-npc", rules, seats_for("player-npc"), seed=2)
            m.begin_deployment()
            for side in (0, 1):
                m.submit_formation(side, R.formation_tiles(rules, side, "classic"), R.CLASSIC_ARMY)
            for version in ("chronos.rules.v3", "chronos.rules.v4"):
                doc = json.loads(json.dumps(m.to_json()))
                doc["rulesVersion"] = version
                doc["rulesFingerprint"] = rules.fingerprint(version)
                doc["rules"].pop("capacity", None)
                doc["rules"].pop("cavalry", None)
                doc.pop("armies", None); doc.pop("armyChoices", None)
                back = Match.from_json(doc)
                self.assertEqual(back.rules.capacity, 9)
                self.assertFalse(back.rules.cavalry)
                self.assertEqual(back.state.pos, m.state.pos)
                self.assertEqual(back.state.kinds, m.state.kinds)
                self.assertEqual(back.migrated_from, version)

    def test_unknown_or_tampered_documents_are_refused(self):
        m = self.match(13, True, ((3, 2), (4, 1)))
        good = json.loads(json.dumps(m.to_json()))
        Match.from_json(json.loads(json.dumps(good)))

        def tampered(change):
            doc = json.loads(json.dumps(good))
            change(doc)
            with self.assertRaises((R.RuleError, ValueError, KeyError, TypeError)):
                Match.from_json(doc)

        tampered(lambda d: d.update(rulesVersion="chronos.rules.v99"))
        tampered(lambda d: d.update(rulesVersion="chronos.rules.v6"))
        tampered(lambda d: d.update(rulesFingerprint="0" * 64))
        tampered(lambda d: d["rules"].update(capacity=30))                      # a 13x13 board never holds thirty pieces
        tampered(lambda d: d["rules"].update(capacity=9, cavalry=True))
        tampered(lambda d: d["rules"].update(cavalry=False))                    # armies carry Cavalry the rules do not allow
        tampered(lambda d: d["rules"].pop("capacity"))
        tampered(lambda d: d["rules"].pop("cavalry"))
        tampered(lambda d: d.update(armies=[[3, 3], [4, 1]]))
        tampered(lambda d: d.update(armies=[[True, 2], [4, 1]]))
        tampered(lambda d: d.update(armies=[[3, 2]]))
        tampered(lambda d: d.update(actionSchema="chronos.plan.v1"))
        legacy = json.loads(json.dumps(good))
        legacy["rulesVersion"] = "chronos.rules.v4"
        with self.assertRaises((R.RuleError, ValueError, KeyError)):
            Match.from_json(legacy)                                              # a historical version cannot carry Cavalry or a 13-piece army

    def test_saved_formations_are_kept_apart_by_army_size(self):
        from applications.chronos.store import Store
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            try:
                r13, r15 = rules_for(13, True), rules_for(15, True)
                tiles = R.formation_tiles(r15, 0, "flank_reinforcement", (3, 2))
                store.save_formation("Big", r15, 0, tiles, army=(3, 2))
                got = store.formations(r15, 0)
                self.assertEqual([(f["name"], f["scouts"], f["cavalry"]) for f in got], [("Big", 3, 2)])
                self.assertEqual(len(got[0]["pieces"]), 30)
                self.assertEqual(store.formations(r13, 0), [])
                self.assertEqual(store.formations(rules_for(15), 0), [], "a match without Cavalry cannot use a Cavalry army")
                with self.assertRaises(R.RuleError):
                    store.save_formation("Bad", rules_for(15), 0, tiles, army=(3, 2))
            finally:
                store.close()


class Api(unittest.TestCase):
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

    def new(self, **body):
        return self.call("POST", "/api/matches", {"mode": "player-npc", **body})["match"]

    def test_every_board_can_be_started_and_the_option_defaults_to_off(self):
        for size in R.SIZES:
            view = self.new(size=size)
            self.assertEqual((view["rules"]["size"], view["rules"]["capacity"], view["rules"]["cavalry"], view["rules"]["deploymentRows"]), (size, CAPACITY[size], False, ROWS[size]))
            self.assertEqual(sum(1 for p in view["board"]["pieces"] if p["side"] == 0), CAPACITY[size])

    def test_cavalry_is_refused_where_it_does_not_exist_and_must_be_a_boolean(self):
        for size in (9, 11):
            with self.assertRaises(AppError, msg=size):
                self.new(size=size, cavalry=True)
        for bad in (1, 0, "true", "yes", None, [], {}):
            with self.assertRaises(AppError, msg=repr(bad)):
                self.new(size=13, cavalry=bad)
        for size in (13, 15):
            self.assertTrue(self.new(size=size, cavalry=True)["rules"]["cavalry"])
        for size in (7, 10, 17, 0, -1, "13", 13.5, True):
            with self.assertRaises(AppError, msg=repr(size)):
                self.new(size=size)

    def test_the_catalogue_follows_the_board_and_the_option(self):
        for size, cavalry in ((9, False), (13, False), (13, True), (15, True)):
            view = self.new(size=size, cavalry=cavalry)
            catalog = self.call("GET", f"/api/matches/{view['id']}/formations")
            self.assertEqual((catalog["capacity"], catalog["rows"], catalog["cavalry"]), (CAPACITY[size], ROWS[size], cavalry))
            self.assertEqual(len(catalog["zone"]), CAPACITY[size])
            self.assertEqual(len(catalog["armies"]), 6 * (3 if cavalry else 1))
            for army in catalog["armies"]:
                self.assertEqual(len(army["kinds"]), CAPACITY[size])
                self.assertEqual(len(army["predefined"]), 5)
                self.assertTrue(all(len(f["pieces"]) == CAPACITY[size] for f in army["predefined"]))

    def test_a_cavalry_army_is_deployed_and_played_on_the_fifteen_board(self):
        view = self.new(size=15, cavalry=True)
        mid = view["id"]
        catalog = self.call("GET", f"/api/matches/{mid}/formations")
        army = next(a for a in catalog["armies"] if (a["scouts"], a["cavalry"]) == (3, 2))
        pieces = army["predefined"][2]["pieces"]
        for bad in ({"scouts": 3, "cavalry": 3}, {"scouts": 3, "cavalry": True}, {"scouts": 3, "cavalry": "2"}, {"scouts": True, "cavalry": 2}, {"scouts": 3.0, "cavalry": 2}, {"scouts": 30, "cavalry": 2}):
            with self.assertRaises(AppError, msg=repr(bad)):
                self.call("POST", f"/api/matches/{mid}/deployment", {"formation": "custom", "pieces": pieces, "confirmed": True, **bad})
        view = self.call("POST", f"/api/matches/{mid}/deployment", {"formation": "custom", "pieces": pieces, "scouts": 3, "cavalry": 2, "confirmed": True})["match"]
        self.assertEqual(view["phase"], "planning")
        mine = [p["kind"] for p in view["board"]["pieces"] if p["side"] == 0]
        self.assertEqual((mine.count("scout"), mine.count("cavalry"), mine.count("strategos"), mine.count("warden")), (3, 2, 1, 24))
        m = self.app.get(mid)
        plan = random_plan(m.state, 0, random.Random(4), 5)
        played = self.call("POST", f"/api/matches/{mid}/plan", {"plan": R.plan_view(m.rules, plan)})
        self.assertEqual(played["turnsPlayed"], 1)
        self.assertEqual(self.app.store.load_match(mid).state.key(), self.app.get(mid).state.key())

    def test_forged_identifiers_and_pieces_are_refused(self):
        view = self.new(size=15, cavalry=True)
        mid = view["id"]
        army = self.call("GET", f"/api/matches/{mid}/formations")["armies"][0]
        pieces = army["predefined"][0]["pieces"]
        for change in ({"piece": "A31"}, {"piece": "A01"}, {"piece": "B1"}, {"piece": "a1"}, {"piece": "A0"}, {"to": [15, 0]}, {"to": [0, -1]}, {"to": [True, 0]}):
            forged = json.loads(json.dumps(pieces))
            forged[3].update(change)
            with self.assertRaises(AppError, msg=str(change)):
                self.call("POST", f"/api/matches/{mid}/deployment", {"formation": "custom", "pieces": forged, "scouts": army["scouts"], "cavalry": army["cavalry"], "confirmed": True})
        with self.assertRaises(AppError):                                          # a nine-piece deployment is not an army of thirty
            self.call("POST", f"/api/matches/{mid}/deployment", {"formation": "custom", "pieces": pieces[:9], "scouts": army["scouts"], "cavalry": 0, "confirmed": True})

    def test_a_plan_cannot_use_a_move_the_piece_does_not_have(self):
        view = self.new(size=13, cavalry=True)
        mid = view["id"]
        army = next(a for a in self.call("GET", f"/api/matches/{mid}/formations")["armies"] if (a["scouts"], a["cavalry"]) == (4, 2))
        self.call("POST", f"/api/matches/{mid}/deployment", {"formation": "custom", "pieces": army["predefined"][0]["pieces"], "scouts": 4, "cavalry": 2, "confirmed": True})
        m = self.app.get(mid)
        scout = kind_index(m.state, 0, R.SCOUT)
        src = m.state.pos[scout]
        far = src + 3 * 13 if src // 13 < 9 else src - 3 * 13                      # three tiles straight: a Cavalry move, not a Scout move
        with self.assertRaises(AppError):
            self.call("POST", f"/api/matches/{mid}/plan", {"plan": [{"piece": R.piece_id(scout, 13), "to": list(divmod(far, 13))}]})


class ArtificialPlayers(unittest.TestCase):
    CASES = ((9, False), (11, False), (13, False), (13, True), (15, False), (15, True))

    def states(self, rng, per_board=4):
        for size, cavalry in self.CASES:
            rules = rules_for(size, cavalry)
            options = R.army_options(rules)
            for army in rng.sample(options, min(per_board, len(options))):
                for key in rng.sample(R.FORMATION_NAMES[:-1], 2):
                    tiles = [R.formation_tiles(rules, s, key, army) for s in (0, 1)]
                    yield rules, army, R.State.initial(rules, tiles, [army, army])

    def test_every_scripted_level_plays_legal_plans_on_every_board_and_army(self):
        rng = random.Random(21)
        for rules, army, state in self.states(rng):
            for level in LEVELS:
                npc = Npc(level, 4)
                for side in (0, 1):
                    R.validate_plan(state, side, npc.plan(state, side))

    def test_the_search_candidates_are_legal_and_include_cavalry_plans_when_there_is_cavalry(self):
        rng = random.Random(22)
        for size in (13, 15):
            rules = rules_for(size, True)
            army = (3, 2)
            state = R.State.initial(rules, [R.formation_tiles(rules, s, "classic", army) for s in (0, 1)], [army, army])
            candidates = make_candidates(Ctx(state, 0), STYLES, 3, rng)
            self.assertTrue(candidates)
            for c in candidates:
                R.validate_plan(state, 0, c.plan)
            self.assertTrue(any(state.kinds[p] == R.CAVALRY for c in candidates for p, _ in c.plan), "Cavalry moves are searched, not excluded")
            self.assertTrue(any(all(state.kinds[p] != R.CAVALRY for p, _ in c.plan) for c in candidates), "and so are plans without them")

    def test_a_bounded_search_returns_legal_plans_on_the_largest_boards(self):
        for size, cavalry in ((13, True), (15, False), (15, True)):
            rules = rules_for(size, cavalry)
            army = (2, 2) if cavalry else (6, 0)
            state = R.State.initial(rules, [R.formation_tiles(rules, s, "central_concentration", army) for s in (0, 1)], [army, army])
            result = run_search(state, 0, OpponentModel("x"), STYLES, random.Random(1), per_style=1, samples=3, time_limit_s=1.0, lookahead_turns=1)
            self.assertTrue(result.candidates)
            for c in result.candidates:
                R.validate_plan(state, 0, c.plan)

    def test_the_evaluation_never_counts_a_cavalry_as_scoring(self):
        state = cleared(populated(13, True, (3, 2)))
        cav = kind_index(state, 0, R.CAVALRY)
        scout = kind_index(state, 0, R.SCOUT)
        state.place(kind_index(state, 1, R.STRATEGOS), tile(13, 12, 6))
        state.place(kind_index(state, 0, R.STRATEGOS), tile(13, 0, 6))
        state.place(cav, tile(13, 6, 6))
        with_cavalry = evaluate(state, 0)
        state.place(cav, tile(13, 2, 2))
        away = evaluate(state, 0)
        state.place(scout, tile(13, 6, 6))
        scoring = evaluate(state, 0)
        self.assertGreater(scoring, away, "a Scout on the centre is worth more than a Cavalry anywhere")
        self.assertLess(abs(with_cavalry - away), 0.5, "a Cavalry's value is small and bounded; it does not score")
        sit = situation(state, 0)
        self.assertEqual((sit["own_cavalry"], sit["capacity"], sit["cavalry_enabled"]), (2, 13, True))

    def test_deployment_selection_is_legal_on_every_board(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            brain, _ = make_brain(Path(d))
            for size, cavalry in self.CASES:
                rules = rules_for(size, cavalry)
                army, key = brain.select_deployment(rules, 0, "player", 3)
                self.assertIn(army, R.army_options(rules))
                self.assertEqual(R.validate_army(rules, army), army)
                self.assertIn(key, R.FORMATION_NAMES[:-1])
                self.assertEqual(army[1] > 0, army[1] > 0 and cavalry, "no Cavalry is chosen where it is not enabled")


if __name__ == "__main__":
    unittest.main()

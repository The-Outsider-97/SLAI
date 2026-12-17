"""Boundary cases for rules v2, including live/search/persistence parity."""
import json
import tempfile
import unittest
from pathlib import Path

from applications.chronos import rules as R
from applications.chronos.match import Match, seats_for
from applications.chronos.search import simulate
from applications.chronos.store import Store


LEGACY_SIZES = (9, 11, 13)          # the boards on which the nine-piece army of rules v2 to v4 was ever played


def position(pieces, size=9, gone=True):
    state = R.State(R.Rules(size=size, capacity=9), [-1] * 18, strategoi_gone=gone)
    for pid, row, col in pieces:
        state.place(R.piece_from_id(pid, 9), row * size + col)
    return state


class RevisedMovement(unittest.TestCase):
    def test_strategos_geometry_and_two_tile_rejection_on_every_board(self):
        for size in LEGACY_SIZES:
            mid = size // 2
            for row, col, count in ((mid, mid, 8), (0, mid, 5), (0, 0, 3)):
                state = position([('A5', row, col)], size)
                destinations = R.legal_destinations(state, 4)
                self.assertEqual(len(destinations), count)
                self.assertTrue(all(max(abs(t // size - row), abs(t % size - col)) == 1 for t in destinations))
                for dr, dc in R.STRATEGOS_DIRECTIONS:
                    r, c = row + 2 * dr, col + 2 * dc
                    if 0 <= r < size and 0 <= c < size:
                        with self.assertRaises(R.RuleError):
                            R.validate_plan(state, 0, [(4, r * size + c)])
                        before = state.key()
                        _, status = R.resolve_slot(state, [(4, r * size + c), None])
                        self.assertEqual(status[0], R.VOID)
                        self.assertEqual(state.key(), before)

    def test_each_adjacent_move_validates_and_resolves(self):
        for dr, dc in R.STRATEGOS_DIRECTIONS:
            state = position([('A5', 4, 4)])
            dst = (4 + dr) * 9 + 4 + dc
            R.validate_plan(state, 0, [(4, dst)])
            self.assertEqual(R.resolve_slot(state, [(4, dst), None])[1][0], R.MOVED)

    def test_friendly_cancellation_and_strategos_collision(self):
        state = position([('A5', 4, 4), ('A1', 4, 5), ('B5', 5, 6)], gone=False)
        self.assertEqual(R.resolve_slot(state, [(4, 41), None])[1][0], R.CANCELLED)
        state = position([('A5', 4, 4), ('B5', 4, 6)], gone=False)
        R.resolve_slot(state, [(4, 41), (13, 41)])
        self.assertEqual(R.check_end(state).kind, 'mutual')

    def test_scout_and_warden_geometry_is_unchanged(self):
        for size in LEGACY_SIZES:
            tile = (size // 2) * size + size // 2
            self.assertEqual(len(R.reach(size, R.SCOUT, tile)), 12)
            self.assertEqual(len(R.reach(size, R.WARDEN, tile)), 4)


class ScoringPotential(unittest.TestCase):
    def test_material_examples_independent_of_occupancy(self):
        for ids, expected in ((['A5'], 6), (['A4', 'A6'], 6), (['A4'], 4), (['A4', 'A1'], 5), ([], 0)):
            for size in LEGACY_SIZES:
                state = position([(pid, 0, i) for i, pid in enumerate(ids)], size)
                self.assertEqual(R.maximum_core_points(state, 0), expected)

    def test_the_upper_bound_dominates_all_value_assignments(self):
        # Enumerate core assignments for every material subset of one side. The optimistic
        # sorted matching bound must equal the best assignment when access is unconstrained.
        import itertools
        for mask in range(1 << 9):
            ids = [p for p in range(9) if mask & (1 << p)]
            state = R.State(R.Rules(), [p if p in ids else -1 for p in range(18)])
            values = [R.VALUE[R.kind_of(p, R.CLASSIC_SCOUTS)] for p in ids]
            expected = sum(values) + max(values, default=0)
            self.assertEqual(R.maximum_core_points(state, 0), expected)

    def test_lead_wins_if_either_or_both_cannot_reach_target(self):
        for pieces, winner in (([('A4', 3, 3), ('B4', 8, 8)], 0),
                               ([('A5', 0, 0), ('B4', 3, 3)], 1),
                               ([('A1', 3, 3), ('B5', 8, 8)], 0)):
            state = position(pieces)
            outcome = R.check_end(state)
            self.assertEqual((outcome.reason, outcome.winner), ('insufficient_scoring_potential', winner))

    def test_tied_points_continue_and_attainable_five_does_not_activate(self):
        state = position([('A4', 0, 0), ('B4', 8, 8)])
        self.assertTrue(R.alternative_victory_active(state))
        self.assertIsNone(R.check_end(state))
        for a in ([('A5', 0, 0)], [('A4', 0, 0), ('A1', 0, 1)], [('A4', 0, 0), ('A6', 0, 1)]):
            state = position(a + [('B5', 8, 8)])
            self.assertFalse(R.alternative_victory_active(state))
            self.assertIsNone(R.check_end(state))

    def test_precedence_and_sudden_death_are_preserved(self):
        state = position([('A1', 3, 3), ('B5', 8, 8)], gone=False)
        self.assertEqual(R.check_end(state).reason, 'strategos')
        state = position([('A5', 4, 4), ('B4', 8, 8)])
        self.assertEqual(R.check_end(state).reason, 'core')
        state.sudden_death = True
        self.assertIsNone(R.check_end(state))
        self.assertFalse(R.alternative_victory_active(state))

    def test_target_configuration_is_respected(self):
        state = R.State(R.Rules(win_points=7), [-1] * 18, strategoi_gone=True)
        state.place(4, 30)
        state.place(13, 80)
        self.assertEqual(R.check_end(state).reason, 'insufficient_scoring_potential')


class EndToEndRules(unittest.TestCase):
    def game(self):
        m = Match('v2', 'player-npc', R.Rules(), seats_for('player-npc'))
        m.state = position([('A4', 2, 3), ('B4', 8, 8)])
        return m

    def test_slot_result_api_save_and_replay_consistency(self):
        m = self.game()
        for side, plan in enumerate(([(3, 30)], [(12, 71)])):
            m.submit_plan(side, plan)
        before = m.state.copy()
        self.assertEqual(simulate(before, 0, [(3, 30)], [(12, 71)])[2], 1)
        record = m.resolve()
        self.assertTrue(m.over)
        self.assertEqual(record['outcome'], m.view()['outcome'])
        self.assertEqual(record['scoringPotential'], [4, 4])
        self.assertTrue(record['slots'][0]['alternativeVictory'])
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d))
            store.save_match(m)
            self.assertEqual(store.load_match('v2').to_json(), m.to_json())
            self.assertEqual(store.recent()[0]['reason'], 'insufficient_scoring_potential')
            store.close()

    def test_last_slot_mutual_continuation_checks_terminal_state(self):
        m = Match('mutual', 'player-npc', R.Rules(), seats_for('player-npc'))
        m.state = position([('A5', 3, 2), ('B5', 5, 2)], gone=False)
        m.submit_plan(0, [(4, 38)])
        m.submit_plan(1, [(13, 38)])
        m.resolve()
        m.submit_choice(0, R.CONTINUE)
        m.submit_choice(1, R.CONTINUE)
        self.assertEqual(m.outcome.reason, 'wipeout')

    def test_simulation_matches_live_sudden_death_and_turn_limit(self):
        for sudden in (False, True):
            m = Match('boundary', 'player-npc', R.Rules(max_turns=4), seats_for('player-npc'))
            m.state.turn = 4
            m.state.sudden_death = sudden
            m.state.place(0, 30)
            before = m.state.copy()
            plans = [[(4, 13)], [(13, 67)]]
            result = simulate(before, 0, *plans)
            for side in (0, 1):
                m.submit_plan(side, plans[side])
            m.resolve()
            self.assertTrue(m.over)
            self.assertEqual(result[0], 1.0)
            self.assertEqual(m.outcome.winner, 0)
            self.assertEqual(m.outcome.reason, 'sudden_death' if sudden else 'turn_limit')

    def test_legacy_replay_is_kept_but_active_legacy_is_rejected(self):
        m = self.game()
        data = m.to_json()
        data.pop('rulesVersion')
        with self.assertRaises(R.RuleError) as error:
            Match.from_json(data)
        self.assertEqual(error.exception.code, 'rules_version')
        m.resign(0)
        data = m.to_json()
        data.pop('rulesVersion')
        legacy = Match.from_json(data)
        self.assertEqual(legacy.rules_version, 'chronos.rules.v1')
        self.assertFalse(legacy.board()['alternativeVictory'])

    def test_python_client_geometry_fixture_covers_every_tile(self):
        path = Path(__file__).resolve().parents[1] / 'tests_ts/fixtures/reach.json'
        data = json.loads(path.read_text())
        self.assertEqual(len(data), sum(s*s*4 for s in R.SIZES))
        for size, kind, tile, reach in data:
            self.assertEqual(reach, sorted([d, list(crossed)] for d, crossed in R.reach(size, kind, tile)))

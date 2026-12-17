"""Deterministic checks of learning mechanics and search safeguards, not strength claims."""
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from applications.chronos import rules as R
from applications.chronos.brain import BrainConfig, ModelBook, SlaiBrain
from applications.chronos.bridge import SlaiBridge
from applications.chronos.heur import Ctx, STYLES, build_plan, situation
from applications.chronos.knowledge import TacticStore, load_library
from applications.chronos.learner import ChronosLearner, feature_vector, potential, schema_fingerprint
from applications.chronos.match import Match, seats_for
from applications.chronos.opponent import OpponentModel
from applications.chronos.search import Candidate, SearchResult, choose, run_search, simulate, small_plan_space
from applications.chronos.training import BatchConfig, compare_evaluations, run_batch


class LearningMechanics(unittest.TestCase):
    def learner(self, mode='train', **kwargs):
        learner = ChronosLearner(mode, None, **kwargs)
        self.assertTrue(learner.active(), learner.error)
        return learner

    def decide(self, learner, key, turn, sit):
        live = learner.begin_turn(key, turn, sit)
        result = learner.choose(live, turn, feature_vector(sit, OpponentModel('f').features()), set(STYLES), dict.fromkeys(STYLES, 0.0))
        self.assertIsNotNone(result)
        return live, result

    def test_potential_credit_telescopes_and_terminal_outcome_stays_exact(self):
        for winner in (None, 0, 1):
            learner = self.learner(min_episodes=100, max_episodes=100)
            sit = situation(R.State.initial(R.Rules()), 0)
            initial = potential(sit)
            for turn in (1, 2, 3):
                sit = {**sit, 'own_points': turn-1}
                self.decide(learner, ('credit', 0), turn, sit)
            out = learner.finish(('credit', 0), winner)
            expected_terminal = 0 if winner is None else 1 if winner == 0 else -1
            self.assertEqual(out['terminal_reward'], expected_terminal)
            episode = learner.services['chronos.style'].store.take()[0]
            gamma = learner.hyper['gamma']
            discounted = sum(gamma**i*t.reward for i, t in enumerate(episode.transitions))
            self.assertAlmostEqual(discounted, gamma**2*expected_terminal - learner.shaping*initial)

    def test_retry_does_not_duplicate_a_decision_or_shaping_event(self):
        learner = self.learner()
        sit = situation(R.State.initial(R.Rules()), 0)
        live, result = self.decide(learner, ('retry', 0), 1, sit)
        again, repeated = self.decide(learner, ('retry', 0), 1, sit)
        self.assertIs(live, again)
        self.assertEqual(result, repeated)
        self.assertEqual(learner.c['answered'], 1)
        self.assertEqual(learner.c['feedback'], 0)
        learner.finish(('retry', 0), 0)
        self.assertEqual(learner.finish(('retry', 0), 0)['status'], 'duplicate')

    def test_frozen_evaluation_and_on_policy_updates(self):
        for mode in ('train', 'evaluate'):
            learner = self.learner(mode, min_episodes=2, max_episodes=2)
            before = learner.services['chronos.style'].policy.parameter_hash
            sit = situation(R.State.initial(R.Rules()), 0)
            for game in range(6):
                self.decide(learner, (f'g{game}', 0), 1, sit)
                learner.finish((f'g{game}', 0), 0)
            after = learner.services['chronos.style'].policy.parameter_hash
            self.assertEqual(before == after, mode == 'evaluate')

    def test_rules_and_features_are_bound_into_the_service_schema(self):
        learner = self.learner()
        self.assertEqual(learner.services['chronos.style'].config.schema_fingerprint, schema_fingerprint())
        with patch('applications.chronos.learner.RULES_VERSION', 'different-rules'):
            self.assertNotEqual(learner.services['chronos.style'].config.schema_fingerprint, schema_fingerprint())

    def test_a_claim_survives_interruption_without_double_reward(self):
        with tempfile.TemporaryDirectory() as directory:
            learner = self.learner()
            # Test receipt durability independently of optional filesystem checkpoint support.
            learner.state_dir = directory
            sit = situation(R.State.initial(R.Rules()), 0)
            self.decide(learner, ('interrupted', 0), 1, sit)
            dispatch = learner._dispatch
            learner._dispatch = lambda services, payload: {'status': 'error', 'code': 'interrupted'} if payload['op'] == 'end_episode' else dispatch(services, payload)
            self.assertEqual(learner.finish(('interrupted', 0), 0)['status'], 'error')
            restored = self.learner()
            restored.state_dir = directory
            self.assertIsNone(restored.begin_turn(('interrupted', 0), 1, sit))
            result = restored.finish(('interrupted', 0), 0)
            self.assertEqual((result['status'], result['receipt']), ('duplicate', 'interrupted'))
            self.assertEqual(restored.c['episodes_finished'], 0)
            learner.close()
            restored.close()

    def test_receipts_outlive_the_bounded_in_memory_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            learner = self.learner(min_episodes=100, max_episodes=100)
            learner.state_dir = directory
            sit = situation(R.State.initial(R.Rules()), 0)
            with patch('applications.chronos.learner.LEDGER_KEEP', 2):
                for game in range(3):
                    key = (f'ledger-{game}', 0)
                    self.decide(learner, key, 1, sit)
                    learner.finish(key, 0)
            self.assertNotIn('ledger-0:0', learner.ledger)
            self.assertEqual(learner.finish(('ledger-0', 0), 0)['status'], 'duplicate')
            learner.close()


class Adaptation(unittest.TestCase):
    def test_changed_behavior_discounts_old_evidence(self):
        state = R.State.initial(R.Rules())
        model = OpponentModel('human')
        rush = build_plan(Ctx(state, 1), 'core_rush', random.Random(0), noise=0)
        hold = build_plan(Ctx(state, 1), 'core_hold', random.Random(0), noise=0)
        for _ in range(30):
            model.observe(state, 1, rush)
        previous = model.confidence()
        for _ in range(4):
            model.observe(state, 1, hold)
        self.assertLess(model.confidence(), previous)
        for _ in range(20):
            model.observe(state, 1, hold)
        self.assertEqual(model.top_style(), 'core_hold')
        restored = OpponentModel('human', json.loads(json.dumps(model.to_json())))
        self.assertEqual(restored.openings, model.openings)
        self.assertAlmostEqual(restored.brier, model.brier)

    def test_observation_volume_does_not_make_random_behavior_confident(self):
        state = R.State.initial(R.Rules())
        model = OpponentModel('variable')
        plan = build_plan(Ctx(state, 1), 'core_rush', random.Random(0), noise=0)
        with patch('applications.chronos.opponent.classify_plan', side_effect=list(STYLES)*20):
            for _ in range(len(STYLES)*20):
                model.observe(state, 1, plan)
        self.assertLess(model.confidence(), .05)

    def test_profile_and_legacy_rules_isolation(self):
        saved = {}
        book = ModelBook(saved.get, saved.__setitem__)
        human = book.get('player')
        human.counts['hunt'] = 10
        book.save('player')
        self.assertEqual(book.get('npc:veteran').counts['hunt'], 0)
        data = human.to_json()
        data['rules'] = 'chronos.rules.v1'
        self.assertEqual(OpponentModel('player', data).turns, 0)


class BatchWorkflow(unittest.TestCase):
    def test_completed_batch_resumes_without_replaying_games(self):
        with tempfile.TemporaryDirectory() as directory:
            config = BatchConfig(games=2, sizes=(9,), opponents=('rookie',), mode='off', samples=4, per_style=1, max_turns=4, think_ms=30000)
            first = run_batch(config, Path(directory))
            resumed = run_batch(config, Path(directory))
            self.assertEqual(first['records'], resumed['records'])
            self.assertEqual(first['summary']['games'], 2)
            self.assertFalse((Path(directory)/'policy').exists())

    def evaluation(self, directory, **changes):
        config = BatchConfig(games=2, sizes=(9,), opponents=('rookie',), mode='evaluate', samples=4, per_style=1, max_turns=4, think_ms=30000,
                             memory_policy=True, **changes)
        return run_batch(config, Path(directory))

    def test_degradation_comparison_requires_matched_frozen_games(self):
        import copy
        with tempfile.TemporaryDirectory() as directory:
            baseline = self.evaluation(directory)
            candidate = self.evaluation(directory, namespace='candidate')
            self.assertNotEqual(baseline['runId'], candidate['runId'])
            result = compare_evaluations(baseline, candidate)
            self.assertFalse(result['automaticPromotion'])
            # Two games are one matched pair: far below the cluster minimum, so nothing may be classified.
            self.assertEqual(result['status'], 'inconclusive')
            self.assertIn('cluster', result['reason'])
            # Different game seeds are not matched games.
            other = self.evaluation(directory, namespace='other', seed=baseline['config']['seed'] + 1)
            with self.assertRaises(ValueError):
                compare_evaluations(baseline, other)
            # A training run is not a frozen evaluation.
            with tempfile.TemporaryDirectory() as second:
                training = run_batch(BatchConfig(games=2, sizes=(9,), opponents=('rookie',), mode='off', samples=4, per_style=1, max_turns=4, think_ms=30000), Path(second))
            with self.assertRaises(ValueError):
                compare_evaluations(baseline, training)
            # Tampering with a bound record or the summary is detected.
            forged = copy.deepcopy(candidate)
            forged['records'][0]['outcome'] = 'forged'
            with self.assertRaises(ValueError):
                compare_evaluations(baseline, forged)
            forged = copy.deepcopy(candidate)
            forged['summary']['score'] = 1.0 - forged['summary']['score'] + .25
            with self.assertRaises(ValueError):
                compare_evaluations(baseline, forged)
            # A fake report with only a summary can never be compared.
            fake = {'rules': R.RULES_VERSION, 'config': baseline['config'], 'summary': {'score': .9}}
            with self.assertRaises(ValueError):
                compare_evaluations(fake, fake)


    def test_learned_and_unlearned_policies_can_be_compared_on_matched_games(self):
        """The tooling for the learned-versus-unlearned question (F19): a fresh policy and a stored checkpoint are evaluated frozen on the same held-out games.
        This checks the mechanics only; with so few games the comparison is, correctly, inconclusive."""
        kw = dict(sizes=(9,), opponents=('rookie',), samples=4, per_style=1, max_turns=4, think_ms=30000)
        with tempfile.TemporaryDirectory() as directory:
            run_batch(BatchConfig(games=4, mode='train', seed=101, **kw), Path(directory))
            unlearned = run_batch(BatchConfig(games=2, mode='evaluate', seed=202, memory_policy=True, **kw), Path(directory))
            learned = run_batch(BatchConfig(games=2, mode='evaluate', seed=202, **kw), Path(directory))
            self.assertNotEqual(unlearned['policyBefore'], learned['policyBefore'])           # different policies ...
            self.assertNotEqual(unlearned['runId'], learned['runId'])                         # ... are different experiments: results are never reused across them (F03)
            self.assertTrue(all(r['experimentId'] == learned['runId'] for r in learned['records']))
            self.assertTrue(all(r['experimentId'] == unlearned['runId'] for r in unlearned['records']))
            self.assertEqual(unlearned['policyBefore'], unlearned['policyAfter'])             # ... each frozen throughout
            self.assertEqual(learned['policyBefore'], learned['policyAfter'])
            result = compare_evaluations(unlearned, learned)
            self.assertEqual(result['status'], 'inconclusive')
            self.assertFalse(result['automaticPromotion'])
            self.assertEqual(result['pairedDifference']['clusters'], 1)


class SearchSafeguards(unittest.TestCase):
    def test_small_opponent_plan_space_is_complete_and_bounded(self):
        state = R.State(R.Rules(), [-1]*18, strategoi_gone=True)
        state.place(0, 0)
        state.place(12, 49)
        state.place(14, 51)
        plans = small_plan_space(state, 1)
        self.assertEqual(len(plans), 32)
        for plan in plans:
            R.validate_plan(state, 1, plan)
        self.assertIsNone(small_plan_space(state, 1, limit=31))
        result = run_search(state, 0, OpponentModel('f'), STYLES, random.Random(3), samples=4, per_style=1, time_limit_s=30)
        self.assertTrue(result.exhaustive_opponent)
        self.assertEqual(result.samples, 32)

    def test_sampled_terminal_win_is_preferred_over_style_or_exploration(self):
        candidates = [Candidate([(0, 9)], 'guard', mean=.9, worst=.9),
                      Candidate([(0, 18)], 'core_rush', mean=1, worst=1, win=1)]
        result = SearchResult(candidates, 10, 20, 1, [1, 0], .9)
        for seed in range(30):
            selected, _ = choose(result, random.Random(seed), confidence=0, chosen_style='guard', style_bonus=1)
            self.assertIs(selected, candidates[1])

    def test_sampled_preventable_defeats_are_excluded(self):
        candidates = [Candidate([(0, 9)], 'guard', mean=.3, worst=.1),
                      Candidate([(0, 18)], 'hunt', mean=.8, worst=-1, lose=.1)]
        result = SearchResult(candidates, 10, 20, 1, [0, 1], .1)
        for seed in range(30):
            self.assertIs(choose(result, random.Random(seed), confidence=1, chosen_style='hunt', style_bonus=1)[0], candidates[0])

    def test_repeated_seeded_search_is_reproducible_and_legal(self):
        state = R.State.initial(R.Rules())
        results = [run_search(state, 0, OpponentModel('f'), STYLES, random.Random(4), samples=8, per_style=2, time_limit_s=30) for _ in range(2)]
        self.assertEqual([(c.plan, c.row) for c in results[0].candidates], [(c.plan, c.row) for c in results[1].candidates])
        for candidate in results[0].candidates:
            R.validate_plan(state, 0, candidate.plan)

    def test_caching_keeps_authoritative_simulation_values(self):
        state = R.State.initial(R.Rules())
        a = build_plan(Ctx(state, 0), 'core_rush', random.Random(0), noise=0)
        b = build_plan(Ctx(state, 1), 'guard', random.Random(0), noise=0)
        cache = {}
        reference = simulate(state, 0, a, b)
        self.assertEqual(simulate(state, 0, a, b, evaluation_cache=cache), reference)
        self.assertEqual(simulate(state, 0, a, b, evaluation_cache=cache), reference)
        self.assertEqual(len(cache), 1)

    def test_off_does_not_write_opponent_learning_records(self):
        store = {}
        bridge = SlaiBridge(enabled=())
        brain = SlaiBrain(bridge, ChronosLearner('off'), TacticStore(Path('unused'), []), ModelBook(store.get, store.__setitem__), BrainConfig())
        match = Match('off', 'npc-slai', R.Rules(), seats_for('npc-slai'))
        record = {'turn': 1, 'before': match.state.pos[:], 'plans': [[], []], 'slots': []}
        brain.observe(match, record)
        self.assertFalse(store)
        self.assertFalse(brain.book.models)
        bridge.close()

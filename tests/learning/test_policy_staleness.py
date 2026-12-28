"""F02: a decision is credited only against the behaviour that sampled it (audit F02, regression for overlapping episodes)."""
from __future__ import annotations

import os, sys, unittest

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np

from src.agents.learning.contracts import EpisodeRecord, Observation, Transition
from src.agents.learning.external_dispatch import dispatch
from src.agents.learning.external_learning import ExternalLearningConfig, ExternalLearningService
from src.agents.learning.softmax_policy import PolicyHyperparameters, ResidualSoftmaxPolicy

D, A = 2, 2


def obs() -> Observation:
    return Observation.make([1.0, 1.0], feature_dim=D, action_dim=A)


def service(lr: float = 0.5, **kw) -> ExternalLearningService:
    return ExternalLearningService(ExternalLearningConfig(
        name="stale", feature_dim=D, action_dim=A, hyper=PolicyHyperparameters(learning_rate=lr, baseline_momentum=0.9), seed=5,
        min_episodes_per_update=1, **kw))


class StaleBehaviourIsNotCredited(unittest.TestCase):
    def test_overlapping_episode_gets_no_gradient_but_still_feeds_the_baseline(self):
        svc = service()
        svc.start_episode("a"); svc.start_episode("b")
        da = svc.decide("a", "a0", obs())
        db = svc.decide("b", "b0", obs())
        self.assertAlmostEqual(da.action.probability, 0.5)                       # both were sampled from the untouched policy
        behaviour0 = svc.policy.behavior_fingerprint
        svc.feedback("b", "b0", 1.0)
        rb = svc.end_episode("b", terminal_reward=0.0)
        self.assertTrue(rb.updated); self.assertEqual(rb.credited_transitions, 1); self.assertEqual(rb.stale_policy_episodes, 0)
        self.assertNotEqual(svc.policy.behavior_fingerprint, behaviour0)
        # the probability that the policy would now assign to a's action is no longer the one it was sampled with
        self.assertNotAlmostEqual(float(svc.policy.probabilities(obs())[da.action.index]), da.action.probability, places=3)
        h, base = svc.policy.parameter_hash, svc.policy.baseline_mean
        ra = svc.end_episode("a", terminal_reward=1.0)
        self.assertFalse(ra.updated); self.assertEqual(ra.skip_reason, "no_on_policy_transitions")
        self.assertEqual((ra.credited_transitions, ra.stale_policy_episodes, ra.stale_policy_transitions, ra.unversioned_policy_transitions), (0, 1, 1, 0))
        self.assertEqual(svc.policy.parameter_hash, h)                           # not one parameter moved
        self.assertNotEqual(svc.policy.baseline_mean, base)                      # ...but its return was still observed by the baseline
        self.assertEqual(svc.status()["counters"]["stale_policy_episodes"], 1)

    def test_stale_behaviour_is_not_credited(self):
        with self.subTest("sequential episodes are credited"):
            svc = service()
            for i in range(3):
                svc.start_episode(f"e{i}"); svc.decide(f"e{i}", "d", obs()); svc.feedback(f"e{i}", "d", 1.0)
                r = svc.end_episode(f"e{i}")
                self.assertEqual((r.credited_transitions, r.stale_policy_episodes), (1, 0), r)
            self.assertEqual(svc.status()["counters"].get("stale_policy_episodes", 0), 0)
        with self.subTest("a mixed version episode is excluded as a whole"):
            svc = service()
            svc.start_episode("m"); svc.decide("m", "m0", obs())
            svc.start_episode("x"); svc.decide("x", "x0", obs()); svc.feedback("x", "x0", 1.0); self.assertTrue(svc.end_episode("x").updated)
            svc.decide("m", "m1", obs())                                             # sampled by the new behaviour, which is the current one
            r = svc.end_episode("m", terminal_reward=1.0)
            self.assertEqual((r.credited_transitions, r.stale_policy_episodes, r.stale_policy_transitions), (0, 1, 2))
        with self.subTest("baseline only change does not make behaviour stale"):
            p = ResidualSoftmaxPolicy(D, A, PolicyHyperparameters(learning_rate=0.5))
            b0, s0 = p.behavior_fingerprint, p.state_hash
            p.baseline_mean, p.baseline_count, p._hash_cache = 0.7, 3, None
            self.assertNotEqual(p.state_hash, s0); self.assertEqual(p.behavior_fingerprint, b0)
            q = ResidualSoftmaxPolicy(D, A, PolicyHyperparameters(learning_rate=0.5, temperature=2.0))
            self.assertNotEqual(q.behavior_fingerprint, b0)                          # temperature changes the sampled distribution
        with self.subTest("unversioned transitions are never credited"):
            p = ResidualSoftmaxPolicy(D, A, PolicyHyperparameters(learning_rate=0.5))
            ts = tuple(Transition(episode_id="u", decision_id=f"u{i}", sequence=i, observation=obs(), action=1, reward=1.0, next_observation=None,
                                  terminated=i == 2, truncated=False, policy_version="", timestamp=1.0) for i in range(3))
            h = p.parameter_hash
            res = p.update([EpisodeRecord("u", ts, True, False, 3.0, 0.0, 1.0, "")])
            self.assertFalse(res.updated)
            self.assertEqual((res.credited_transitions, res.stale_policy_episodes, res.stale_policy_transitions, res.unversioned_policy_transitions), (0, 1, 3, 3))
            self.assertEqual(p.parameter_hash, h)
        with self.subTest("creditable for"):
            t = Transition(episode_id="e", decision_id="d", sequence=0, observation=obs(), action=1, reward=0.0, next_observation=None,
                           terminated=True, truncated=False, policy_version="v1", timestamp=1.0)
            self.assertTrue(t.creditable_for("v1")); self.assertFalse(t.creditable_for("v2"))
            self.assertFalse(Transition(**{**t.__dict__, "executed_action": 0}).creditable_for("v1"))      # overridden: still not credited
            self.assertFalse(Transition(**{**t.__dict__, "policy_version": ""}).creditable_for(""))        # unversioned never matches

    def test_the_json_front_door_reports_the_stale_counts(self):
        services: dict = {}
        cfg = {"op": "configure", "name": "j", "feature_dim": D, "action_dim": A, "min_episodes_per_update": 1, "hyper": {"learning_rate": 0.5}}
        self.assertEqual(dispatch(services, cfg)["status"], "ok")
        f = [1.0, 1.0]
        for e in ("a", "b"):
            self.assertEqual(dispatch(services, {"op": "start_episode", "name": "j", "episode_id": e})["status"], "ok")
            self.assertEqual(dispatch(services, {"op": "decide", "name": "j", "episode_id": e, "decision_id": e + "0", "features": f})["status"], "ok")
        dispatch(services, {"op": "feedback", "name": "j", "episode_id": "b", "decision_id": "b0", "reward": 1.0})
        self.assertTrue(dispatch(services, {"op": "end_episode", "name": "j", "episode_id": "b"})["update"]["updated"])
        upd = dispatch(services, {"op": "end_episode", "name": "j", "episode_id": "a", "terminal_reward": 1.0})["update"]
        self.assertEqual((upd["stale_policy_episodes"], upd["credited_transitions"]), (1, 0))


if __name__ == "__main__":
    unittest.main()

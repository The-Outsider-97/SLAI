"""Cluster statistics and deterministic decision streams (audit F14, F13)."""
import math
import random
import unittest

from applications.chronos import stats
from applications.chronos.seeds import LEGACY_STREAM, STREAM, decision_seed


def rec(game, result, **extra):
    return {"game": game, "result": result, **extra}


def batch(results):
    """results: one result per game, games 2k and 2k+1 form a cluster."""
    return [rec(i, r) for i, r in enumerate(results)]


class ClusterScores(unittest.TestCase):
    def test_draw_scores_half_and_a_pair_is_one_cluster(self):
        scores = stats.cluster_scores(batch(["win", "draw", "loss", "loss"]))
        self.assertEqual(scores, {0: 0.75, 1: 0.0})

    def test_unknown_result_is_refused(self):
        with self.assertRaises(ValueError):
            stats.game_score({"result": "abandoned"})

    def test_benchmark_records_cluster_by_size_opponent_seed(self):
        a = {"size": 9, "opponent": "rookie", "seed": 3, "result": "win"}
        b = {**a, "result": "loss"}
        c = {**a, "seed": 4}
        self.assertEqual(stats.cluster_key(a), stats.cluster_key(b))
        self.assertNotEqual(stats.cluster_key(a), stats.cluster_key(c))

    def test_interval_is_over_clusters_not_games(self):
        # 16 games but 8 clusters: the interval uses 7 degrees of freedom
        records = batch(["win", "loss"] * 8)
        summary = stats.score_summary(records)
        self.assertEqual(summary["clusters"], 8)
        self.assertEqual(summary["games"], 16)
        self.assertAlmostEqual(summary["mean"], 0.5)
        self.assertAlmostEqual(summary["sd"], 0.0)  # every pair scores exactly 0.5
        self.assertEqual(summary["interval"], [0.5, 0.5])

    def test_single_cluster_has_no_interval(self):
        out = stats.score_summary(batch(["win", "loss"]))
        self.assertEqual(out["clusters"], 1)
        self.assertIsNone(out["interval"])
        self.assertEqual(stats.t_interval([])["mean"], None)

    def test_t_critical_values(self):
        self.assertAlmostEqual(stats.t_critical(7), 2.365)
        self.assertAlmostEqual(stats.t_critical(1000), 1.96)
        with self.assertRaises(ValueError):
            stats.t_critical(0)


class PairedDifference(unittest.TestCase):
    def test_unequal_groups_are_refused_not_dropped(self):
        with self.assertRaises(ValueError):
            stats.paired_difference(batch(["win", "win", "loss", "loss"]), batch(["win", "win"]))

    def test_too_few_clusters_is_inconclusive_even_for_a_huge_difference(self):
        out = stats.paired_difference(batch(["win", "win"] * 7), batch(["loss", "loss"] * 7))
        self.assertEqual(out["clusters"], 7)
        self.assertEqual(out["status"], "inconclusive")
        self.assertIn("at least 8", out["reason"])

    def test_identical_batches_are_inconclusive_with_zero_difference(self):
        a = batch(["win", "loss", "draw", "win"] * 4)
        out = stats.paired_difference(a, a)
        self.assertEqual(out["mean"], 0.0)
        self.assertEqual(out["status"], "inconclusive")

    def test_constant_gain_with_zero_variance_is_a_gain(self):
        # perfectly correlated difference: every cluster improves by the same amount
        base = batch(["loss", "draw"] * 8)          # each cluster scores 0.25
        better = batch(["draw", "win"] * 8)          # each cluster scores 0.75
        out = stats.paired_difference(base, better)
        self.assertEqual(out["status"], "gain")
        self.assertAlmostEqual(out["mean"], 0.5)

    def test_clear_degradation(self):
        base = batch(["win", "win"] * 8)
        worse = batch(["loss", "draw"] * 8)
        self.assertEqual(stats.paired_difference(base, worse)["status"], "degradation")

    def test_noise_is_not_classified(self):
        rng = random.Random(5)
        pool = ["win", "loss", "draw"]
        a = batch([rng.choice(pool) for _ in range(20)])
        b = batch([rng.choice(pool) for _ in range(20)])
        self.assertEqual(stats.paired_difference(a, b)["status"], "inconclusive")

    def test_false_classification_rate_under_the_null_is_near_nominal(self):
        """Both policies draw their game results from the same distribution: how often is a gain or degradation reported? A simulation of this implementation
        with synthetic outcomes, not a measurement on Chronos games."""
        rng = random.Random(2024)
        trials, flagged = 400, 0
        for _ in range(trials):
            a = batch([rng.choice(["win", "loss"]) for _ in range(24)])
            b = batch([rng.choice(["win", "loss"]) for _ in range(24)])
            flagged += stats.paired_difference(a, b)["status"] != "inconclusive"
        rate = flagged / trials
        self.assertLess(rate, 0.12, rate)  # nominal 5%; generous bound for 400 trials

    def test_bootstrap_matches_the_archived_algorithm(self):
        values = [0.0, 0.25, 0.5, 0.75, 1.0, 0.5]
        rng = random.Random(9)
        import statistics
        samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(5000))
        self.assertEqual(stats.bootstrap_interval(values, 9), [samples[125], samples[4874]])


class DecisionStreams(unittest.TestCase):
    def test_seed_depends_on_position_not_history(self):
        self.assertEqual(decision_seed(1, "npc", 3, 0, "plan"), decision_seed(1, "npc", 3, 0, "plan"))
        seeds = {decision_seed(1, "npc", t, s, p) for t in range(5) for s in (0, 1) for p in ("plan", "choice")}
        self.assertEqual(len(seeds), 20)
        self.assertNotEqual(decision_seed(1, "npc", 3, 0), decision_seed(2, "npc", 3, 0))

    def test_stream_names(self):
        self.assertNotEqual(STREAM, LEGACY_STREAM)
        self.assertTrue(math.isfinite(decision_seed(0, 0, 0, 0)))


class SampleSizePlanning(unittest.TestCase):
    def test_known_value_and_monotonicity(self):
        n = stats.required_clusters(0.35, 0.10)
        self.assertTrue(95 <= n <= 100, n)                              # (1.96 + 0.84)^2 * 3.5^2 = 96, plus the t correction
        self.assertGreater(stats.required_clusters(0.35, 0.05), n)       # a smaller effect needs more pairs
        self.assertGreater(stats.required_clusters(0.5, 0.10), n)        # more noise needs more pairs
        self.assertGreater(stats.required_clusters(0.35, 0.10, power=0.9), n)

    def test_never_below_the_classification_minimum(self):
        self.assertEqual(stats.required_clusters(0.001, 1.0), stats.MIN_CLUSTERS)

    def test_planned_size_actually_resolves_the_planned_difference(self):
        """A simulation of the planning formula itself (synthetic games, not Chronos): each pair is two coin-flip games, so the per-pair difference has sd 0.5
        exactly. At the planned number of pairs a true difference of the planned margin should be reported as a gain in roughly the planned share of experiments."""
        rng = random.Random(7)
        sd, margin = 0.5, 0.15
        n = stats.required_clusters(sd, margin, power=0.8)
        trials, hits = 500, 0
        for _ in range(trials):
            a, b = [], []
            for k in range(n):
                for g in (2 * k, 2 * k + 1):
                    a.append(rec(g, "win" if rng.random() < 0.5 else "loss"))
                    b.append(rec(g, "win" if rng.random() < 0.5 + margin else "loss"))
            hits += stats.paired_difference(a, b)["status"] == "gain"
        self.assertTrue(0.68 <= hits / trials <= 0.92, hits / trials)    # planned 0.80; the formula is an approximation

    def test_bad_inputs_are_refused(self):
        for sd, margin in ((0, .1), (-1, .1), (.3, 0), (float("nan"), .1), (.3, float("inf"))):
            with self.subTest(sd=sd, margin=margin), self.assertRaises(ValueError):
                stats.required_clusters(sd, margin)
        with self.assertRaises(ValueError):
            stats.required_clusters(.3, .1, power=1.0)
        with self.assertRaises(ValueError):
            stats.required_clusters(5.0, 0.001, limit=50)


if __name__ == "__main__":
    unittest.main()

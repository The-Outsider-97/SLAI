"""Statistical primitives against independent references: textbook values, SciPy, closed forms and brute-force computation."""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy import stats

from src.agents.experimentation.experimentation_analysis import Analyzer, ExactSignInference, NewcombeInference, TInference, adjust_pvalues
from src.agents.experimentation.experimentation_types import Decision, HypothesisType
from src.agents.experimentation.modules.experimental_design import DesignEngine
from src.agents.experimentation.modules.information_gain import beta_bernoulli_eig, discrete_eig, normal_mean_eig
from src.agents.experimentation.modules.power_analysis import PowerAnalyzer
from src.agents.experimentation.modules.replication_engine import ReplicationEngine
from src.agents.experimentation.modules.sequential_testing import SequentialTester
from src.agents.experimentation.utils.experimentation_errors import ExperimentationValidationError, InvalidProtocolError, StatisticalAssumptionError, UnsupportedDesignError
from tests.agents.experimentation_kit import settings

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 renamed trapz


class PowerTests(unittest.TestCase):
    def setUp(self):
        self.p = PowerAnalyzer(settings())

    def req(self, **kw):
        base = {"design": "two_arm", "outcome": "continuous", "alpha": 0.05, "alternative": "two_sided", "solve": "n", "power": 0.8, "effect": 0.5, "variance": {"sd": 1.0, "source": "pilot"}}
        base.update(kw)
        return self.p.estimate(base)

    def test_two_sample_matches_gpower_and_exact_noncentral_t(self):
        out = self.req()
        self.assertEqual(out["n_per_arm"], 64)                                   # G*Power: d=0.5, alpha=.05, power=.8 -> 64 per group
        n = out["n_per_arm"]
        ncp = 0.5 / math.sqrt(2 / n)
        df = 2 * n - 2
        crit = stats.t.ppf(0.975, df)
        power = stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp)
        self.assertAlmostEqual(out["achieved_power"], power, places=9)
        self.assertGreaterEqual(out["achieved_power"], 0.8)
        smaller = n - 1
        ncp2 = 0.5 / math.sqrt(2 / smaller)
        crit2 = stats.t.ppf(0.975, 2 * smaller - 2)
        self.assertLess(stats.nct.sf(crit2, 2 * smaller - 2, ncp2) + stats.nct.cdf(-crit2, 2 * smaller - 2, ncp2), 0.8)  # n is the smallest sufficient size

    def test_paired_matches_gpower(self):
        self.assertEqual(self.req(design="paired", variance={"sd_diff": 1.0, "source": "pilot"})["n_pairs"], 34)

    def test_binary_two_proportions(self):
        out = self.req(outcome="binary", effect=0.1, baseline_rate=0.3, variance={"source": "historical"})
        self.assertIn(out["n_per_arm"], range(350, 362))
        self.assertIn("approximation", out["method"])

    def test_mde_and_power_are_inverse_of_sample_size(self):
        mde = self.req(solve="mde", n_per_arm=64)["minimum_detectable_effect"]
        self.assertAlmostEqual(mde, 0.499, delta=0.002)
        power = self.req(solve="power", n_per_arm=64)["achieved_power"]
        self.assertAlmostEqual(power, 0.8015, delta=0.001)

    def test_cluster_design_effect_and_unequal_allocation(self):
        out = self.req(design="cluster", cluster={"mean_cluster_size": 20, "icc": 0.05}, variance={"sd": 1.0, "source": "historical"})
        self.assertEqual(out["unit"], "clusters")
        self.assertAlmostEqual(out["design_effect"], 1 + 19 * 0.05, places=9)
        base = self.req()["n_per_arm"]
        self.assertGreater(out["n_per_arm"] * 20, base)                          # clustering costs units
        unequal = self.req(allocation_ratio=[1, 2])
        self.assertGreater(unequal["total_units"], 2 * base - 2)                 # unequal allocation is less efficient

    def test_inputs_are_never_invented(self):
        with self.assertRaises(Exception):
            self.req(variance=None)
        with self.assertRaises(ExperimentationValidationError):
            self.p.estimate({k: v for k, v in {"design": "two_arm", "outcome": "continuous", "alpha": 0.05, "alternative": "two_sided", "solve": "n", "power": 0.8, "effect": 0.5}.items()})
        with self.assertRaises(UnsupportedDesignError):
            self.req(design="paired", outcome="binary", effect=0.1, baseline_rate=0.3, variance={"source": "historical"})
        with self.assertRaises(ExperimentationValidationError):
            self.req(alpha=float("nan"))
        with self.assertRaises(Exception):
            self.req(effect=0.0)


class InferenceTests(unittest.TestCase):
    def test_inference(self):
        with self.subTest("welch t matches scipy p value and interval"):
            rng = np.random.default_rng(1)
            x, y = rng.normal(0, 1, 30), rng.normal(0.8, 1.5, 40)
            vx, vy = x.var(ddof=1) / 30, y.var(ddof=1) / 40
            se = math.sqrt(vx + vy)
            df = (vx + vy) ** 2 / (vx ** 2 / 29 + vy ** 2 / 39)
            inf = TInference(float(y.mean() - x.mean()), se, df)
            ref = stats.ttest_ind(y, x, equal_var=False)
            self.assertAlmostEqual(2 * min(inf.p_greater(0), inf.p_less(0)), float(ref.pvalue), places=12)
            ci = ref.confidence_interval(0.95)
            np.testing.assert_allclose(inf.ci(0.95), (ci.low, ci.high), rtol=1e-10)
        with self.subTest("newcombe hybrid score matches the published example"):
            # Newcombe (1998), Statistics in Medicine 17:873-890, Table II example 1: 56/70 vs 48/80 -> 0.2000 (0.0524, 0.3339)
            inf = NewcombeInference(56, 70, 48, 80)
            lo, hi = inf.ci(0.95)
            self.assertAlmostEqual(inf.effect, 0.2, places=12)
            self.assertAlmostEqual(lo, 0.0524, delta=6e-4)
            self.assertAlmostEqual(hi, 0.3339, delta=6e-4)
            # p-value by interval inversion is consistent with the interval: p < .05 one-sided iff the 90% two-sided interval excludes 0
            self.assertLess(inf.p_greater(0.0), 0.025 + 1e-3)
            self.assertGreater(inf.p_greater(0.0), 0.0)
        with self.subTest("newcombe stays inside the unit range at the boundary"):
            lo, hi = NewcombeInference(0, 20, 0, 20).ci(0.95)
            self.assertLess(lo, 0.0 + 1e-12)
            self.assertGreater(hi, 0.0)
            lo, hi = NewcombeInference(20, 20, 0, 20).ci(0.95)
            self.assertLessEqual(hi, 1.0 + 1e-12)
            self.assertGreater(lo, 0.5)
        with self.subTest("mcnemar exact matches binomial test"):
            b, c = 17, 6
            inf = ExactSignInference(b, c, 100)
            ref = stats.binomtest(b, b + c, 0.5, alternative="greater").pvalue
            self.assertAlmostEqual(inf.p_greater(0.0), ref, places=12)
            self.assertAlmostEqual(inf.effect, 0.11, places=12)
            with self.assertRaises(UnsupportedDesignError):
                inf.p_greater(0.05)                                                  # an exact margin test is not offered; it is not approximated silently
            self.assertEqual(ExactSignInference(0, 0, 40).p_greater(0.0), 1.0)
        with self.subTest("non significant results are inconclusive not null accepted"):
            a = Analyzer(settings())
            out = a.decide(TInference(0.01, 0.5, 30), kind=HypothesisType.SUPERIORITY, direction="greater", delta=0.2, alpha=0.05, adjusted=False)
            self.assertEqual(out["decision"], Decision.INCONCLUSIVE)
            self.assertNotIn("accept", " ".join(d.value for d in Decision))
            # a precise estimate whose interval excludes the smallest meaningful effect IS evidence against a meaningful effect
            tight = a.decide(TInference(0.01, 0.02, 500), kind=HypothesisType.SUPERIORITY, direction="greater", delta=0.2, alpha=0.05, adjusted=False)
            self.assertEqual(tight["decision"], Decision.EVIDENCE_AGAINST_MEANINGFUL_EFFECT)
        with self.subTest("direction less orients the effect"):
            a = Analyzer(settings())
            better = a.decide(TInference(-0.8, 0.1, 100), kind=HypothesisType.SUPERIORITY, direction="less", delta=0.2, alpha=0.05, adjusted=False)
            worse = a.decide(TInference(0.8, 0.1, 100), kind=HypothesisType.SUPERIORITY, direction="less", delta=0.2, alpha=0.05, adjusted=False)
            self.assertEqual(better["decision"], Decision.SUPPORTED)
            self.assertNotEqual(worse["decision"], Decision.SUPPORTED)
        with self.subTest("non inferiority uses the margin"):
            a = Analyzer(settings())
            ok = a.decide(TInference(-0.05, 0.05, 100), kind=HypothesisType.NON_INFERIORITY, direction="greater", delta=0.3, alpha=0.05, adjusted=False)
            bad = a.decide(TInference(-0.25, 0.1, 100), kind=HypothesisType.NON_INFERIORITY, direction="greater", delta=0.3, alpha=0.05, adjusted=False)
            self.assertEqual(ok["decision"], Decision.NON_INFERIOR)
            self.assertEqual(bad["decision"], Decision.INCONCLUSIVE)

    def test_tost_equivalence_matches_two_one_sided_tests(self):
        a = Analyzer(settings())
        inf = TInference(0.05, 0.1, 60)
        margin = 0.35
        out = a.decide(inf, kind=HypothesisType.EQUIVALENCE, direction="two_sided", delta=margin, alpha=0.05, adjusted=False)
        p_lo = float(stats.t.sf((0.05 + margin) / 0.1, 60))
        p_hi = float(stats.t.cdf((0.05 - margin) / 0.1, 60))
        self.assertAlmostEqual(out["p_value"], max(p_lo, p_hi), places=12)
        self.assertEqual(out["decision"], Decision.EQUIVALENT)
        # duality with the (1 - 2 alpha) interval lying inside the margin
        lo, hi = inf.ci(0.90)
        self.assertTrue(-margin < lo and hi < margin)
        # a wide interval is inconclusive, never "equivalent" and never "accept the null"
        wide = a.decide(TInference(0.05, 0.3, 60), kind=HypothesisType.EQUIVALENCE, direction="two_sided", delta=margin, alpha=0.05, adjusted=False)
        self.assertEqual(wide["decision"], Decision.INCONCLUSIVE)


class MultiplicityTests(unittest.TestCase):
    P = [0.01, 0.04, 0.03, 0.005]

    def test_multiplicity(self):
        with self.subTest("adjustments match hand computation"):
            self.assertEqual(adjust_pvalues(self.P, "bonferroni"), [0.04, 0.16, 0.12, 0.02])
            np.testing.assert_allclose(adjust_pvalues(self.P, "holm"), [0.03, 0.06, 0.06, 0.02], atol=1e-12)
            np.testing.assert_allclose(adjust_pvalues(self.P, "benjamini_hochberg"), [0.02, 0.04, 0.04, 0.02], atol=1e-12)
        with self.subTest("adjusted p values never decrease and are capped"):
            rng = np.random.default_rng(3)
            for _ in range(200):
                p = list(rng.random(7) ** 3)
                for method in ("holm", "bonferroni", "benjamini_hochberg"):
                    adj = adjust_pvalues(p, method)
                    self.assertTrue(all(a >= q - 1e-15 for a, q in zip(adj, p)))
                    self.assertTrue(all(0.0 <= a <= 1.0 for a in adj))
                h = adjust_pvalues(p, "holm")
                order = np.argsort(p)
                self.assertTrue(all(h[order[i]] <= h[order[i + 1]] + 1e-15 for i in range(6)))     # monotone in the raw ordering
                self.assertTrue(all(hh <= b + 1e-12 for hh, b in zip(h, adjust_pvalues(p, "bonferroni"))))  # Holm dominates Bonferroni
        with self.subTest("unknown method is rejected"):
            with self.assertRaises(UnsupportedDesignError):
                adjust_pvalues([0.1], "sidak_magic")


class FactorialTests(unittest.TestCase):
    def test_effects_are_recovered_and_aliasing_is_reported(self):
        s = settings()
        d = DesignEngine(s)
        spec = d.parse({"type": "factorial", "factors": [{"name": n, "levels": ["lo", "hi"]} for n in "ABC"], "replicates": 3})
        coded = d.coded_matrix(spec.factorial)
        rng = np.random.default_rng(5)
        rows, assign = [], {}
        k = 0
        for cell, label in enumerate(spec.arms):
            for _ in range(3):
                a, b, c = coded[cell]
                y = 10 + 2.0 * a - 1.0 * b + 0.0 * c + 0.5 * a * b + float(rng.normal(0, 0.05))
                uid = f"u{k:03d}"
                k += 1
                assign[uid] = {"unit_id": uid, "arm": label}
                rows.append({"unit_id": uid, "arm": label, "index": k, "values": {"y": y}})
        out = Analyzer(s).estimate(method="factorial_ols", design="factorial", arms=spec.arms, rows=rows, assignments=assign, endpoint="y", endpoint_type="continuous", policy="reject", factorial=spec)
        eff = out["effects"]
        self.assertAlmostEqual(eff["A"].effect, 4.0, delta=0.1)                  # effect = mean(high) - mean(low) = 2 x coefficient
        self.assertAlmostEqual(eff["B"].effect, -2.0, delta=0.1)
        self.assertAlmostEqual(eff["C"].effect, 0.0, delta=0.1)
        self.assertAlmostEqual(eff["A:B"].effect, 1.0, delta=0.1)
        self.assertEqual(out["info"]["residual_df"], 24 - 7)

    def test_factorial(self):
        with self.subTest("fractional resolution and aliasing"):
            d = DesignEngine(settings())
            four = d.parse({"type": "factorial", "factors": [{"name": n, "levels": ["lo", "hi"]} for n in "ABCD"], "generators": ["D=ABC"], "replicates": 2})
            self.assertEqual(d.resolution(four.factorial), 4)
            al = d.aliasing(four.factorial)
            self.assertEqual(al["defining_relation"], ["ABCD"])
            pairs = {a["effect"]: a["aliased_with"] for a in al["alias_sets"]}
            self.assertEqual(pairs["A:B"], ["C:D"])
            five = d.parse({"type": "factorial", "factors": [{"name": n, "levels": ["lo", "hi"]} for n in "ABCDE"], "generators": ["D=AB", "E=AC"], "replicates": 2})
            self.assertEqual(d.resolution(five.factorial), 3)
            self.assertEqual(len(five.arms), 8)
        with self.subTest("orthogonal balanced columns"):
            d = DesignEngine(settings())
            spec = d.parse({"type": "factorial", "factors": [{"name": n, "levels": ["lo", "hi"]} for n in "ABCD"], "replicates": 2})
            m = d.coded_matrix(spec.factorial)
            np.testing.assert_allclose(m.T @ m, 16 * np.eye(4), atol=1e-12)
            self.assertTrue(np.allclose(m.sum(axis=0), 0))
        with self.subTest("invalid factorials are rejected"):
            d = DesignEngine(settings())
            for bad in ({"type": "factorial", "factors": [{"name": "A", "levels": ["lo", "hi"]}]},                         # one factor
                        {"type": "factorial", "factors": [{"name": "A", "levels": ["x", "x"]}, {"name": "B", "levels": ["lo", "hi"]}]},
                        {"type": "factorial", "factors": [{"name": n, "levels": ["lo", "hi"]} for n in "ABC"], "generators": ["C=AB", "B=AC", "A=BC"]}):
                with self.assertRaises(Exception):
                    d.parse(bad)
            for name in ("response_surface", "latin_hypercube", "central_composite"):
                with self.assertRaises(ExperimentationValidationError):                # unknown design types are rejected, never approximated
                    d.parse({"type": name})


class SequentialTests(unittest.TestCase):
    def setUp(self):
        self.t = SequentialTester(settings())

    def test_sprt_boundaries_and_decisions(self):
        rule = self.t.parse({"kind": "sprt_bernoulli", "p0": 0.5, "p1": 0.7, "alpha": 0.05, "beta": 0.1, "max_samples": 500})
        upper, lower = math.log((1 - 0.1) / 0.05), math.log(0.1 / (1 - 0.05))
        out = self.t.evaluate(rule, [1.0] * 100)
        self.assertEqual(out["decision"], "reject_h0")
        self.assertAlmostEqual(out["upper_boundary"], upper)
        self.assertAlmostEqual(out["lower_boundary"], lower)
        step = math.log(0.7 / 0.5)
        self.assertEqual(out["n_used"], math.ceil(upper / step))
        self.assertGreater(out["n_ignored_after_stop"], 0)                      # later observations never change the decision
        self.assertEqual(self.t.evaluate(rule, [0.0] * 100)["decision"], "accept_h0_boundary")
        self.assertIn("not a general acceptance", self.t.evaluate(rule, [0.0] * 100)["interpretation"])
        self.assertEqual(self.t.evaluate(rule, [1.0, 0.0] * 3)["decision"], "continue")

    def test_confidence_sequence_requires_bounded_observations(self):
        rule = self.t.parse({"kind": "confidence_sequence_bounded", "alpha": 0.05, "max_samples": 1000, "lower": 0.0, "upper": 1.0, "theta0": 0.5})
        with self.assertRaises(InvalidProtocolError):
            self.t.evaluate(rule, [0.2, 1.7])
        self.assertEqual(self.t.evaluate(rule, [0.95] * 400)["decision"], "reject_h0_greater")

    def test_unknown_or_invalid_rules_are_rejected(self):
        for bad in ({"kind": "alpha_spending_obrien_fleming"}, {"kind": "sprt_bernoulli", "p0": 0.5, "p1": 0.5, "alpha": 0.05, "beta": 0.1, "max_samples": 10},
                    {"kind": "sprt_bernoulli", "p0": 0.5, "p1": 0.7, "alpha": 0.9, "beta": 0.1, "max_samples": 10}):
            with self.assertRaises(Exception):
                self.t.parse(bad)


class InformationGainTests(unittest.TestCase):
    def test_information_gain(self):
        with self.subTest("normal mean closed form"):
            for prior_sd, noise_sd, n in ((1.0, 1.0, 1), (2.0, 0.5, 10), (0.3, 3.0, 400)):
                self.assertAlmostEqual(normal_mean_eig(prior_sd, noise_sd, n), 0.5 * math.log(1 + n * prior_sd ** 2 / noise_sd ** 2), places=12)
        with self.subTest("beta bernoulli matches brute force"):
            a, b, n = 2.0, 3.0, 12
            prior = stats.beta(a, b)
            total = 0.0
            for k in range(n + 1):
                pred = math.comb(n, k) * math.exp(math.lgamma(a + k) + math.lgamma(b + n - k) - math.lgamma(a + b + n) - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)))
                post = stats.beta(a + k, b + n - k)
                grid = np.linspace(1e-9, 1 - 1e-9, 400001)
                kl = _trapezoid(post.pdf(grid) * (np.log(post.pdf(grid)) - np.log(prior.pdf(grid))), grid)
                total += pred * kl
            self.assertAlmostEqual(beta_bernoulli_eig(a, b, n), total, places=4)
        with self.subTest("discrete noiseless and uninformative channels"):
            self.assertAlmostEqual(discrete_eig([0.5, 0.5], [[1, 0], [0, 1]], 1e-12), math.log(2), places=9)      # perfect observation
            self.assertAlmostEqual(discrete_eig([0.5, 0.5], [[0.5, 0.5], [0.5, 0.5]], 1e-12), 0.0, places=9)      # uninformative
            bsc = discrete_eig([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], 1e-12)
            self.assertAlmostEqual(bsc, math.log(2) + 0.9 * math.log(0.9) + 0.1 * math.log(0.1), places=9)         # I(X;Y) of a binary symmetric channel
        with self.subTest("eig is nonnegative and monotone in sample size"):
            vals = [beta_bernoulli_eig(1, 1, n) for n in (1, 5, 20, 80)]
            self.assertTrue(all(v >= 0 for v in vals))
            self.assertEqual(vals, sorted(vals))


class SynthesisTests(unittest.TestCase):
    def test_fixed_and_random_effects_match_manual_computation(self):
        eff, se = [0.3, 0.5, 0.9], [0.1, 0.12, 0.15]
        studies = [{"id": f"s{i}", "effect": e, "standard_error": s, "estimand_digest": "E"} for i, (e, s) in enumerate(zip(eff, se))]
        out = ReplicationEngine(settings()).synthesize(studies)
        w = np.array([1 / s ** 2 for s in se])
        fixed = float(np.sum(w * eff) / w.sum())
        q = float(np.sum(w * (np.array(eff) - fixed) ** 2))
        tau2 = max(0.0, (q - 2) / (w.sum() - np.sum(w ** 2) / w.sum()))
        self.assertAlmostEqual(out["fixed_effect"]["estimate"], fixed, places=12)
        self.assertAlmostEqual(out["heterogeneity"]["Q"], q, places=10)
        self.assertAlmostEqual(out["heterogeneity"]["tau2"], tau2, places=12)
        self.assertAlmostEqual(out["heterogeneity"]["I2"], max(0.0, (q - 2) / q), places=12)
        wr = 1 / (np.array(se) ** 2 + tau2)
        self.assertAlmostEqual(out["random_effects"]["estimate"], float(np.sum(wr * eff) / wr.sum()), places=12)
        self.assertTrue(any(f["code"] == "heterogeneity" for f in out["findings"]))

    def test_synthesis(self):
        with self.subTest("two studies get no random effects and incomparable studies fail closed"):
            r = ReplicationEngine(settings())
            two = r.synthesize([{"id": "a", "effect": 0.4, "standard_error": 0.1, "estimand_digest": "E"}, {"id": "b", "effect": 0.45, "standard_error": 0.1, "estimand_digest": "E"}])
            self.assertIsNone(two["random_effects"])
            with self.assertRaises(StatisticalAssumptionError):
                r.synthesize([{"id": "a", "effect": 0.4, "standard_error": 0.1, "estimand_digest": "E1"}, {"id": "b", "effect": 0.45, "standard_error": 0.1, "estimand_digest": "E2"}])
            with self.assertRaises(StatisticalAssumptionError):
                r.synthesize([{"id": "a", "effect": 0.4, "standard_error": 0.1, "estimand_digest": "E", "unit_ids": ["u1"]}, {"id": "b", "effect": 0.45, "standard_error": 0.1, "estimand_digest": "E", "unit_ids": ["u1"]}])
        with self.subTest("replication comparison criteria"):
            r = ReplicationEngine(settings())
            orig = {"id": "o", "effect": 0.5, "standard_error": 0.1, "estimand_digest": "E"}
            self.assertEqual(r.compare(orig, {"id": "r", "effect": 0.42, "standard_error": 0.08, "estimand_digest": "E"})["verdict"], "consistent")
            self.assertEqual(r.compare(orig, {"id": "r", "effect": -0.2, "standard_error": 0.1, "estimand_digest": "E"})["verdict"], "contradicts")
            self.assertEqual(r.compare(orig, {"id": "r", "effect": 0.05, "standard_error": 0.05, "estimand_digest": "E"})["verdict"], "inconsistent_magnitude")
            self.assertEqual(r.compare(orig, {"id": "r", "effect": 0.2, "standard_error": 0.3, "estimand_digest": "E"})["verdict"], "consistent_but_imprecise")
            with self.assertRaises(StatisticalAssumptionError):
                r.compare(orig, {"id": "r", "effect": 0.4, "standard_error": 0.1, "estimand_digest": "OTHER"})


if __name__ == "__main__":
    unittest.main()

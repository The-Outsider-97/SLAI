"""Monte-Carlo ensembles: error rates, coverage, multiplicity, optional stopping and pseudoreplication under known truth.

Every ensemble uses fixed seeds, so a failure reproduces exactly; tolerances are wide enough for the stated number of replications
(about +/- 4 binomial standard errors) and tight enough to catch a miscalibrated test.
"""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy import stats

from src.agents.experimentation.experimentation_analysis import Analyzer, TInference, adjust_pvalues
from src.agents.experimentation.experimentation_types import Decision, HypothesisType
from src.agents.experimentation.modules.sequential_testing import SequentialTester
from src.agents.experimentation.utils.experimentation_errors import StatisticalAssumptionError
from tests.agents.experimentation_kit import engine, protocol, run_and_analyze, settings, sim_runner

ARMS = ["control", "treatment"]


def welch(rng, n, effect, sd=1.0):
    x, y = rng.normal(0, sd, n), rng.normal(effect, sd, n)
    vx, vy = x.var(ddof=1) / n, y.var(ddof=1) / n
    se = math.sqrt(vx + vy)
    return TInference(float(y.mean() - x.mean()), se, (vx + vy) ** 2 / (vx ** 2 / (n - 1) + vy ** 2 / (n - 1)))


def band(rate, p, reps, k=4.0):
    return abs(rate - p) <= k * math.sqrt(p * (1 - p) / reps)


class ErrorRateEnsembles(unittest.TestCase):
    REPS = 3000

    def test_error_rate_ensembles(self):
        with self.subTest("type i error is controlled at the margin"):
            a, rng = Analyzer(settings()), np.random.default_rng(101)
            hits = sum(a.decide(welch(rng, 40, 0.2), kind=HypothesisType.SUPERIORITY, direction="greater", delta=0.2, alpha=0.05, adjusted=False)["decision"] is Decision.SUPPORTED for _ in range(self.REPS))
            self.assertTrue(band(hits / self.REPS, 0.05, self.REPS), hits / self.REPS)          # H0 at its boundary: rejection rate == alpha
        with self.subTest("two sided zero effect false positive rate"):
            a, rng = Analyzer(settings()), np.random.default_rng(102)
            hits = sum(a.decide(welch(rng, 30, 0.0), kind=HypothesisType.TWO_SIDED, direction="two_sided", delta=0.0, alpha=0.05, adjusted=False)["decision"] is Decision.SUPPORTED for _ in range(self.REPS))
            self.assertTrue(band(hits / self.REPS, 0.05, self.REPS), hits / self.REPS)
        with self.subTest("power matches the noncentral t calculation"):
            rng, n, d = np.random.default_rng(103), 64, 0.5
            rej = sum(2 * min(i.p_greater(0.0), i.p_less(0.0)) < 0.05 for i in (welch(rng, n, d) for _ in range(self.REPS)))
            crit, df, ncp = stats.t.ppf(0.975, 2 * n - 2), 2 * n - 2, d / math.sqrt(2 / n)
            expected = float(stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp))
            self.assertTrue(band(rej / self.REPS, expected, self.REPS), (rej / self.REPS, expected))
            self.assertAlmostEqual(expected, 0.80, delta=0.01)
        with self.subTest("confidence interval coverage"):
            rng, cover = np.random.default_rng(104), 0
            for _ in range(self.REPS):
                lo, hi = welch(rng, 25, 0.3, sd=2.0).ci(0.95)
                cover += lo <= 0.3 <= hi
            self.assertTrue(band(cover / self.REPS, 0.95, self.REPS), cover / self.REPS)
        with self.subTest("equivalence error rate at the margin"):
            a, rng = Analyzer(settings()), np.random.default_rng(105)
            hits = sum(a.decide(welch(rng, 50, 0.4), kind=HypothesisType.EQUIVALENCE, direction="two_sided", delta=0.4, alpha=0.05, adjusted=False)["decision"] is Decision.EQUIVALENT for _ in range(self.REPS))
            self.assertLessEqual(hits / self.REPS, 0.05 + 4 * math.sqrt(0.05 * 0.95 / self.REPS))   # TOST is conservative at the margin; never above alpha
        with self.subTest("binary newcombe coverage and size"):
            rng = np.random.default_rng(106)
            from src.agents.experimentation.experimentation_analysis import NewcombeInference
            cover = rej = 0
            reps = 2000
            for _ in range(reps):
                x1, x2 = int(rng.binomial(80, 0.4)), int(rng.binomial(80, 0.4))
                inf = NewcombeInference(x1, 80, x2, 80)
                lo, hi = inf.ci(0.95)
                cover += lo <= 0.0 <= hi
                rej += inf.p_greater(0.0) < 0.025
            self.assertGreaterEqual(cover / reps, 0.93)                                          # Newcombe hybrid score is slightly conservative, never anti-conservative
            self.assertLessEqual(rej / reps, 0.025 + 4 * math.sqrt(0.025 * 0.975 / reps))
        with self.subTest("binary sample size approximation against monte carlo power of the analysis"):
            from src.agents.experimentation.experimentation_analysis import NewcombeInference
            from src.agents.experimentation.modules.power_analysis import PowerAnalyzer

            n = PowerAnalyzer(settings()).estimate({"design": "two_arm", "outcome": "binary", "alpha": 0.05, "alternative": "two_sided", "solve": "n", "power": 0.8,
                                                    "effect": 0.1, "baseline_rate": 0.3, "variance": {"source": "historical"}})["n_per_arm"]
            rng, reps, hits = np.random.default_rng(107), 2000, 0
            for _ in range(reps):
                inf = NewcombeInference(int(rng.binomial(n, 0.4)), n, int(rng.binomial(n, 0.3)), n)
                hits += min(inf.p_greater(0.0), inf.p_less(0.0)) * 2 < 0.05
            power = hits / reps
            self.assertTrue(0.74 <= power <= 0.84, (n, power))        # the planning formula is an approximation; the Newcombe analysis is slightly conservative


class MultiplicityEnsembles(unittest.TestCase):
    def test_multiplicity_ensembles_controls(self):
        with self.subTest("holm controls fwer and unadjusted testing does not"):
            rng, reps, m = np.random.default_rng(201), 3000, 5
            raw_any = holm_any = bonf_any = 0
            for _ in range(reps):
                p = [2 * min(i.p_greater(0.0), i.p_less(0.0)) for i in (welch(rng, 25, 0.0) for _ in range(m))]
                raw_any += min(p) < 0.05
                holm_any += min(adjust_pvalues(p, "holm")) < 0.05
                bonf_any += min(adjust_pvalues(p, "bonferroni")) < 0.05
            raw, holm = raw_any / reps, holm_any / reps
            self.assertGreater(raw, 0.17)                                                        # 1-(0.95)^5 = 0.226
            self.assertLessEqual(holm, 0.05 + 4 * math.sqrt(0.05 * 0.95 / reps))
            self.assertGreaterEqual(holm, bonf_any / reps)                                       # Holm dominates Bonferroni in power
        with self.subTest("benjamini hochberg controls fdr"):
            rng, reps, m, m1 = np.random.default_rng(202), 1000, 20, 5
            fdp = []
            for _ in range(reps):
                p = [2 * min(i.p_greater(0.0), i.p_less(0.0)) for i in (welch(rng, 30, 0.0 if j >= m1 else 1.0) for j in range(m))]
                rej = [q <= 0.05 for q in adjust_pvalues(p, "benjamini_hochberg")]
                r = sum(rej)
                fdp.append(sum(rej[m1:]) / r if r else 0.0)
            self.assertLessEqual(float(np.mean(fdp)), 0.05 * (m - m1) / m + 0.015)               # E[FDP] <= q * m0/m


class OptionalStoppingEnsembles(unittest.TestCase):
    def test_peeking_inflates_fixed_horizon_error_and_sequential_rules_do_not(self):
        rng, reps, looks = np.random.default_rng(301), 1500, 20
        peek = 0
        for _ in range(reps):
            x = rng.normal(0, 1, looks * 10)
            for k in range(1, looks + 1):
                n = 10 * k
                if abs(x[:n].mean() * math.sqrt(n)) > 1.96:
                    peek += 1
                    break
        self.assertGreater(peek / reps, 0.15)                                                # naive repeated significance testing: ~0.25 with 20 looks

        t = SequentialTester(settings())
        sprt = t.parse({"kind": "sprt_bernoulli", "p0": 0.5, "p1": 0.65, "alpha": 0.05, "beta": 0.2, "max_samples": 300})
        cs = t.parse({"kind": "confidence_sequence_bounded", "alpha": 0.05, "max_samples": 300, "lower": 0.0, "upper": 1.0, "theta0": 0.5})
        sprt_hits = cs_hits = 0
        reps_s = 800
        for _ in range(reps_s):
            obs = [float(v) for v in rng.random(300) < 0.5]
            sprt_hits += t.evaluate(sprt, obs)["decision"] == "reject_h0"
            cs_hits += t.evaluate(cs, obs)["decision"].startswith("reject")
        slack = 4 * math.sqrt(0.05 * 0.95 / reps_s)
        self.assertLessEqual(sprt_hits / reps_s, 0.05 + slack)                               # Wald: P(reject | H0) <= alpha, continuously monitored
        self.assertLessEqual(cs_hits / reps_s, 0.05 + slack)                                 # anytime-valid: same guarantee under continuous monitoring

    def test_sprt_has_power_and_stops_early_under_the_alternative(self):
        t, rng = SequentialTester(settings()), np.random.default_rng(302)
        rule = t.parse({"kind": "sprt_bernoulli", "p0": 0.5, "p1": 0.65, "alpha": 0.05, "beta": 0.2, "max_samples": 400})
        res = [t.evaluate(rule, [float(v) for v in rng.random(400) < 0.65]) for _ in range(300)]
        self.assertGreaterEqual(np.mean([r["decision"] == "reject_h0" for r in res]), 0.8 - 0.07)
        self.assertLess(np.mean([r["n_used"] for r in res]), 400)


class PseudoreplicationEnsemble(unittest.TestCase):
    def rows(self, rng, n_units=20, reps=10, effect=0.0, icc_sd=1.0):
        rows, assign = [], {}
        for i in range(n_units):
            uid, arm = f"u{i:03d}", ARMS[i % 2]
            u = rng.normal(0, icc_sd)                                                        # shared unit effect makes repeated rows dependent
            assign[uid] = {"unit_id": uid, "arm": arm}
            for r in range(reps):
                rows.append({"unit_id": uid, "arm": arm, "index": len(rows), "values": {"y": float(u + (effect if arm == "treatment" else 0.0) + rng.normal(0, 0.5))}})
        return rows, assign

    def test_pseudoreplication_ensemble_rows_aggregation(self):
        with self.subTest("repeated rows are rejected unless aggregation is declared"):
            a, rng = Analyzer(settings()), np.random.default_rng(401)
            rows, assign = self.rows(rng)
            with self.assertRaises(StatisticalAssumptionError):
                a.estimate(method="welch_t", design="two_arm", arms=ARMS, rows=rows, assignments=assign, endpoint="y", endpoint_type="continuous", policy="reject")
        with self.subTest("aggregation keeps the error rate and pooling rows destroys it"):
            a, rng, reps = Analyzer(settings()), np.random.default_rng(402), 600
            agg = naive = 0
            for _ in range(reps):
                rows, assign = self.rows(rng)
                out = a.estimate(method="welch_t", design="two_arm", arms=ARMS, rows=rows, assignments=assign, endpoint="y", endpoint_type="continuous", policy="aggregate_mean")
                inf = out["inference"]
                agg += 2 * min(inf.p_greater(0.0), inf.p_less(0.0)) < 0.05
                x = np.array([r["values"]["y"] for r in rows if r["arm"] == "control"])
                y = np.array([r["values"]["y"] for r in rows if r["arm"] == "treatment"])
                naive += stats.ttest_ind(y, x, equal_var=False).pvalue < 0.05                    # treating 200 rows as 200 independent units
            self.assertTrue(band(agg / reps, 0.05, reps, k=4.5), agg / reps)
            self.assertGreater(naive / reps, 0.4)                                                # grossly anti-conservative


class EndToEndEnsembles(unittest.TestCase):
    """Whole pipeline (protocol -> randomize -> run -> analyze) over independent simulated systems."""

    def one(self, effect, seed_tag, n=200):
        eng = engine(sim_runner(effect=effect))
        proto = protocol(assignment={"algorithm": "permuted_block", "seed": seed_tag, "block_size": 4})
        out = run_and_analyze(eng, proto, n, eid=f"e{seed_tag}")
        return out["report"]["primary"], out["decision"]

    def test_pipeline_size_power_and_coverage(self):
        reps = 70
        boundary = [self.one(0.2, 1000 + i) for i in range(reps)]       # true effect equals the smallest meaningful effect
        strong = [self.one(0.8, 2000 + i) for i in range(reps)]
        false_pos = sum(d == "supported" for _, d in boundary) / reps
        power = sum(d == "supported" for _, d in strong) / reps
        cover = sum(p["ci"][0] <= 0.8 <= p["ci"][1] for p, _ in strong) / reps
        self.assertLessEqual(false_pos, 0.05 + 4 * math.sqrt(0.05 * 0.95 / reps), false_pos)
        self.assertGreaterEqual(power, 0.9, power)
        self.assertGreaterEqual(cover, 0.95 - 4 * math.sqrt(0.05 * 0.95 / reps), cover)
        self.assertTrue(all(d != "accepted_null" for _, d in boundary + strong))


if __name__ == "__main__":
    unittest.main()

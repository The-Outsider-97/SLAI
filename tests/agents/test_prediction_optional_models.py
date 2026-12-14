"""The opt-in models: Cox regression, the particle filter and the Gaussian process.

Reference values come from the published Freireich leukaemia trial, a brute-force partial likelihood and
the exact Kalman filter.  Synthetic data establishes mechanics only.
"""
from __future__ import annotations

import math
import random
import unittest

import numpy as np
from scipy.optimize import minimize

from src.agents.prediction.models import event_models, temporal_models
from src.agents.prediction.prediction_types import ModelManifest, TargetType
from src.agents.prediction.utils.prediction_errors import (ModelArtifactError, PredictionValidationError,
                                                          UnsupportedModelError)
from tests.agents.prediction_fixtures import FAILURE, NOW, STEP, T, engine, request, series

# Freireich et al. (1963): weeks of remission; "+" (censored) rows are False.  The standard Cox example.
TREATED = [(6, 1), (6, 1), (6, 1), (6, 0), (7, 1), (9, 0), (10, 1), (10, 0), (11, 0), (13, 1), (16, 1), (17, 0), (19, 0),
           (20, 0), (22, 1), (23, 1), (25, 0), (32, 0), (32, 0), (34, 0), (35, 0)]
PLACEBO = [(t, 1) for t in (1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23)]
PUMP = {"target_id": "pump", "type": "state", "unit": "m"}


def freireich() -> list[dict]:
    return [{"duration": t, "event_observed": bool(e), "covariates": {"placebo": arm}}
            for arm, group in ((0, TREATED), (1, PLACEBO)) for t, e in group]


def cox_request(events, subject, **extra):
    return {"target": dict(FAILURE), "horizon": {"steps": 3, "step_seconds": 4.0},
            "data": {"events": events, "subject": subject}, "model": {"id": "cox"}, **extra}


class CoxTests(unittest.TestCase):
    def test_matches_the_published_leukaemia_analysis(self):
        out = engine().predict(T, cox_request(freireich(), {"placebo": 1}))
        diagnostics = out["diagnostics"]
        self.assertAlmostEqual(diagnostics["log_hazard_ratios"]["placebo"], 1.509, places=3)  # Breslow ties
        self.assertAlmostEqual(diagnostics["standard_errors"]["placebo"], 0.410, places=3)
        self.assertGreater(diagnostics["proportional_hazards_p"]["placebo"], 0.3)
        self.assertEqual(out["status"], "limited")
        self.assertIn("experimental", out["warnings"][-1])
        treated = engine().predict(T, cox_request(freireich(), {"placebo": 0}))
        for high, low in zip(out["forecasts"], treated["forecasts"]):
            self.assertGreater(high["event_probability"], low["event_probability"])
            self.assertLessEqual(high["interval"][0], high["event_probability"])
            self.assertLessEqual(high["event_probability"], high["interval"][1])

    def test_coefficients_maximise_the_partial_likelihood(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(150, 2))
        time = rng.exponential(1.0 / np.exp(0.8 * x[:, 0] - 0.5 * x[:, 1]))
        censor = rng.exponential(2.0, size=150)
        durations, observed = np.round(np.minimum(time, censor), 2), time <= censor

        def negative(beta):
            risk = np.exp(x @ beta)
            return -sum(float(x[i] @ beta) - math.log(risk[durations >= durations[i]].sum()) for i in np.flatnonzero(observed))

        brute = minimize(negative, np.zeros(2), method="BFGS", options={"gtol": 1e-8}).x
        model = event_models.cox_fit(durations, observed, x)
        np.testing.assert_allclose(model.coefficients, brute, atol=1e-4)

    def test_abstains_when_assumptions_or_support_fail(self):
        def reason(events, subject):
            return engine().predict(T, cox_request(events, subject))["abstention"]["reason"]

        self.assertEqual(reason(freireich()[:12], {"placebo": 0}), "insufficient_event_support")
        self.assertEqual(reason(freireich(), {"placebo": 7}), "out_of_support")
        separated = [{"duration": i + 1, "event_observed": True, "covariates": {"x": float(i < 20)}} for i in range(40)]
        self.assertEqual(reason(separated, {"x": 1.0}), "not_identified")
        constant = [{**row, "covariates": {"placebo": 1}} for row in freireich()]
        self.assertEqual(reason(constant, {"placebo": 1}), "not_identified")
        rng = np.random.default_rng(3)  # hazards that cross: early risk in one arm, late risk in the other
        crossing = [{"duration": float(t), "event_observed": True, "covariates": {"arm": arm}}
                    for arm, shape in ((0, 0.6), (1, 4.0)) for t in 20 * rng.weibull(shape, size=150) + 0.01]
        out = engine().predict(T, cox_request(crossing, {"arm": 1}))
        self.assertEqual(out["abstention"]["reason"], "not_identified", out)
        self.assertIn("proportional-hazards", out["abstention"]["detail"])

    def test_covariates_are_validated_and_kaplan_meier_says_it_ignores_them(self):
        with self.assertRaises(PredictionValidationError):
            engine().predict(T, cox_request(freireich(), {"other": 1}))
        mixed = freireich()
        del mixed[3]["covariates"]
        with self.assertRaises(PredictionValidationError):
            engine().predict(T, cox_request(mixed, {"placebo": 1}))
        out = engine().predict(T, {**cox_request(freireich(), {"placebo": 1}), "model": {"id": "kaplan_meier"}})
        self.assertIn("covariates are ignored by kaplan_meier", out["warnings"])


def walk(n=60, *, noise=0.4, outliers=0.0, seed=4):
    rng = random.Random(seed)
    level, truth, rows = 0.0, [], []
    for i in range(n):
        level += rng.gauss(0.0, 0.1)
        truth.append(level)
        value = level + rng.gauss(0.0, noise)
        if rng.random() < outliers:
            value += rng.choice((-1, 1)) * 8.0
        rows.append({"observed_at": NOW - (n - 1 - i) * STEP, "value": [value]})
    return truth, rows


def state_request(rows, model="particle", parameters=None, **data):
    linear = {"A": [[1.0]], "C": [[1.0]], "Q": [[0.01]], "R": [[0.16]], **(parameters or {})}
    return {"target": dict(PUMP), "horizon": {"steps": 3, "step_seconds": STEP},
            "data": {"observations": rows, "initial_state": [0.0], "initial_covariance": [[1.0]], **data},
            "model": {"id": model, "parameters": linear}}


class ParticleTests(unittest.TestCase):
    def test_agrees_with_the_exact_kalman_filter_when_noise_is_gaussian(self):
        _, rows = walk()
        exact = engine().predict(T, state_request(rows, "kalman"))
        approximate = engine().predict(T, state_request(rows))
        for a, b in zip(approximate["forecasts"], exact["forecasts"]):
            spread = math.sqrt(b["covariance"][0][0])
            self.assertAlmostEqual(a["mean"][0], b["mean"][0], delta=0.15 * spread)
            self.assertAlmostEqual(math.sqrt(a["covariance"][0][0]), spread, delta=0.15 * spread)
        again = engine().predict(T, state_request(rows))
        self.assertEqual(again["forecasts"], approximate["forecasts"], "the same request draws the same particles")

    def test_heavy_tailed_likelihood_resists_outliers(self):
        truth, rows = walk()
        spiked = [dict(row) for row in rows]
        spiked[-1]["value"] = [truth[-1] + 8.0]

        def shift(**kwargs):
            clean, dirty = (engine().predict(T, state_request(data, **kwargs))["forecasts"][0]["mean"][0]
                            for data in (rows, spiked))
            return abs(dirty - clean)

        self.assertGreater(shift(model="kalman"), 1.0)
        self.assertLess(shift(parameters={"observation_df": 3.0}), 0.2)

    def test_registered_nonlinear_model_needs_the_allowlist_and_stays_experimental(self):
        class Saturating:
            state_dim = observation_dim = 1

            def initial(self, count, rng):
                return rng.normal(1.0, 0.5, size=(count, 1))

            def transition(self, particles, rng):
                return 5.0 * np.tanh(particles / 2.0) + rng.normal(0.0, 0.05, size=particles.shape)

            def log_likelihood(self, particles, observation):
                return -0.5 * ((observation[0] - particles[:, 0]) / 0.2) ** 2

        manifest = ModelManifest(model_id="saturating", version="1", target_type=TargetType.STATE, artifact_sha256="a" * 64,
                                 trained_data_through=NOW - 86400, validated_at=NOW - 3600, validation_method="temporal_holdout",
                                 validation_metric="mae", validation_score=0.1, max_horizon=10)
        rng = random.Random(1)
        level, rows = 1.0, []
        for i in range(40):
            level = 5.0 * math.tanh(level / 2.0) + rng.gauss(0.0, 0.05)
            rows.append({"observed_at": NOW - (39 - i) * STEP, "value": [level + rng.gauss(0.0, 0.2)]})
        payload = {"target": dict(PUMP), "horizon": {"steps": 3, "step_seconds": STEP}, "data": {"observations": rows},
                   "model": {"id": "saturating"}}
        blocked = engine()
        with self.assertRaises(ModelArtifactError):
            blocked.bind_trusted_runtime(predictors=[(manifest, Saturating())])
        allowed = engine(models__manifest_allowlist=[{"model_id": "saturating", "version": "1", "artifact_sha256": "a" * 64}])
        allowed.bind_trusted_runtime(predictors=[(manifest, Saturating())])
        out = allowed.predict(T, payload)
        self.assertEqual(out["status"], "limited", out)
        self.assertAlmostEqual(out["forecasts"][2]["mean"][0], level, delta=0.3)
        with self.assertRaises(UnsupportedModelError):
            allowed.predict(T, {**payload, "model": {"id": "unknown-model"}})


class GaussianProcessTests(unittest.TestCase):
    def test_learns_a_nonlinear_map_that_a_linear_autoregression_cannot(self):
        def logistic(n, seed):
            rng = np.random.default_rng(seed)
            y = [0.3]
            for _ in range(n - 1):
                y.append(float(np.clip(3.7 * y[-1] * (1 - y[-1]) + rng.normal(0, 0.005), 0.01, 0.99)))
            return np.asarray(y)

        settings = engine().settings.models
        params = {**{k: settings[k] for k in ("gp_lags", "gp_window", "gp_lengthscales", "gp_noise", "ridge_lambda", "ar_order")},
                  "seasonal_period": None}
        errors = {"gp": [], "ar_ridge": []}
        for seed in range(12):
            y = logistic(121, seed)
            for name in errors:
                errors[name].append(abs(temporal_models.FORECASTERS[name](y[:-1], 1, params)[0] - y[-1]))
        self.assertLess(np.mean(errors["gp"]), 0.4 * np.mean(errors["ar_ridge"]))
        self.assertTrue(np.all(temporal_models.gaussian_process(np.full(60, 2.0), 4, params) == 2.0))

    def test_only_runs_when_named_and_is_marked_experimental(self):
        data = series(120)
        named = engine().predict(T, request(data, model="gp"))
        self.assertEqual((named["status"], named["model"]["model_id"]), ("limited", "gp"), named)
        auto = engine().predict(T, request(data, model={"id": "auto", "candidates": ["naive", "gp"]}))
        self.assertEqual(auto["model"]["model_id"], "naive")
        short = engine().predict(T, request(series(20), model="gp"))
        self.assertEqual(short["abstention"]["reason"], "insufficient_history", short)


if __name__ == "__main__":
    unittest.main()

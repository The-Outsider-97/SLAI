"""Model mathematics against independent references: closed forms, brute force and published results."""
from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from src.agents.control.modules import state_estimation as control_estimation
from src.agents.prediction import prediction_evaluation as pe
from src.agents.prediction import prediction_uncertainty as pu
from src.agents.prediction.models import event_models, state_models, temporal_models as tm
from src.agents.prediction.utils.prediction_errors import PredictionNumericalError, PredictionValidationError

PARAMS = {"seasonal_period": 4, "smoothing_alphas": (0.3,), "smoothing_betas": (0.0,), "damping_phis": (1.0,),
          "ar_order": 3, "ridge_lambda": 0.7, "prior_precision": 2.0}


class SeriesModelTests(unittest.TestCase):
    y = np.array([3.0, 5.0, 4.0, 8.0, 7.0, 9.0, 8.0, 12.0, 11.0, 13.0, 12.0, 16.0, 15.0, 17.0, 16.0, 20.0])

    def test_series_model(self):
        with self.subTest("baselines"):
            np.testing.assert_allclose(tm.naive(self.y, 3, PARAMS), [20, 20, 20])
            np.testing.assert_allclose(tm.seasonal_naive(self.y, 6, PARAMS), [15, 17, 16, 20, 15, 17])
            slope = (20 - 3) / 15
            np.testing.assert_allclose(tm.drift(self.y, 3, PARAMS), [20 + slope, 20 + 2 * slope, 20 + 3 * slope])
        with self.subTest("simple exponential smoothing matches the weighted average form"):
            a, n = 0.3, len(self.y)
            expected = (1 - a) ** (n - 1) * self.y[0] + sum(a * (1 - a) ** (n - 1 - t) * self.y[t] for t in range(1, n))
            np.testing.assert_allclose(tm.holt(self.y, 3, PARAMS), [expected] * 3)
        with self.subTest("damped trend matches the component form"):
            alpha, beta_star, phi = 0.4, 0.2, 0.9
            level, trend = self.y[0], self.y[1] - self.y[0]
            for value in self.y[1:]:
                previous = level
                level = alpha * value + (1 - alpha) * (level + phi * trend)
                trend = beta_star * (level - previous) + (1 - beta_star) * phi * trend
            expected = [level + sum(phi ** j for j in range(1, h + 1)) * trend for h in (1, 2, 3)]
            params = {**PARAMS, "smoothing_alphas": (alpha,), "smoothing_betas": (beta_star,), "damping_phis": (phi,)}
            np.testing.assert_allclose(tm.holt(self.y, 3, params), expected)
        with self.subTest("one pass smoothing equals refitting every prefix"):
            rng = np.random.default_rng(3)
            y = np.cumsum(rng.normal(size=60))
            params = {**PARAMS, "smoothing_alphas": (0.1, 0.5, 0.9), "smoothing_betas": (0.0, 0.1), "damping_phis": (0.9, 1.0)}
            lengths = [6, 17, 33, 60]
            np.testing.assert_allclose(tm.rolling("holt", y, lengths, 4, params), np.vstack([tm.holt(y[:n], 4, params) for n in lengths]))
        with self.subTest("declared season makes the autoregression work on seasonal changes"):
            t = np.arange(120)
            y = 5 + 0.3 * t + 4 * np.sin(2 * np.pi * t / 12)
            params = {**PARAMS, "seasonal_period": 12, "ar_order": 4}
            future = np.arange(120, 150)
            np.testing.assert_allclose(tm.ar_ridge(y, 30, params), 5 + 0.3 * future + 4 * np.sin(2 * np.pi * future / 12))
            self.assertEqual(tm.min_history("ar_ridge", params), 24)
        with self.subTest("bayesian regression predictive against the posterior written out"):
            rng = np.random.default_rng(5)
            y = np.empty(400)
            y[0] = 0.0
            for t in range(1, len(y)):
                y[t] = 0.8 * y[t - 1] + rng.normal(0, 1.0)
            params = {**PARAMS, "ar_order": 1, "prior_precision": 1e-6}
            out = tm.bayesian_ar_predictive(y, 2, params)
            for h, predictive in enumerate(out, start=1):
                slope, intercept = np.polyfit(y[:-h], y[h:], 1)
                residual = y[h:] - (slope * y[:-h] + intercept)
                self.assertAlmostEqual(predictive["loc"], intercept + slope * y[-1], places=3)
                self.assertAlmostEqual(predictive["scale"], math.sqrt(residual @ residual / len(residual)), delta=0.02)
                self.assertAlmostEqual(predictive["df"], 2 * (0.01 + (len(y) - h) / 2))
        with self.subTest("constant and short series stay finite"):
            constant = np.full(20, 4.0)
            for name in ("naive", "drift", "holt", "ar_ridge", "bayesian_ar"):
                np.testing.assert_allclose(tm.FORECASTERS[name](constant, 3, PARAMS), [4, 4, 4], err_msg=name)
            with self.assertRaises(PredictionValidationError):
                tm.seasonal_naive(np.array([1.0, 2.0]), 2, PARAMS)
            with self.assertRaises(PredictionValidationError):
                tm.bayesian_ar_predictive(np.arange(12.0) ** 1.1, 40, PARAMS)

    def test_ridge_autoregression_matches_augmented_least_squares(self):
        y = self.y
        z = (y - y.mean()) / y.std()
        order = min(3, (len(y) - 2) // 4)
        X = np.array([[z[t - j] for j in range(order)] for t in range(order - 1, len(z) - 1)])
        target = z[order:]
        design = np.column_stack([np.ones(len(X)), X])
        penalty = np.diag([0.0] + [math.sqrt(PARAMS["ridge_lambda"])] * order)
        coefficients = np.linalg.lstsq(np.vstack([design, penalty]), np.concatenate([target, np.zeros(order + 1)]), rcond=None)[0]
        window, expected = list(z[-order:][::-1]), []
        for _ in range(3):
            expected.append(coefficients[0] + float(np.dot(coefficients[1:], window)))
            window = [expected[-1], *window[:-1]]
        no_season = {**PARAMS, "seasonal_period": None}
        np.testing.assert_allclose(tm.ar_ridge(y, 3, no_season), np.array(expected) * y.std() + y.mean())


class StateModelTests(unittest.TestCase):
    def test_state_model(self):
        with self.subTest("constant acceleration kinematics"):
            model = state_models.kinematic_model("constant_acceleration", 2, 0.5)
            x0 = np.array([0.0, 10.0, 2.0, 0.0, 1.0, -2.0])  # positions, velocities, accelerations
            means, covariances = state_models.propagate(model, x0, 4)
            self.assertIsNone(covariances)
            for k, mean in enumerate(means, start=1):
                t = 0.5 * k
                np.testing.assert_allclose(mean[:2], [2.0 * t + 0.5 * 1.0 * t * t, 10.0 - 0.5 * 2.0 * t * t])
        with self.subTest("linear propagation mean and covariance"):
            model = state_models.linear_model({"A": [[0.9, 0.2], [0.0, 0.8]], "B": [[0.0], [1.0]], "Q": [[0.1, 0.0], [0.0, 0.2]]}, 4, filtering=False)
            inputs = np.array([[1.0], [0.5], [0.0]])
            P0 = np.eye(2)
            means, covariances = state_models.propagate(model, np.array([1.0, 1.0]), 3, inputs=inputs, P0=P0)
            x, P = np.array([1.0, 1.0]), P0
            for k in range(3):
                x, P = control_estimation.predict(model.A, model.B, x, P, inputs[k], model.Q)
                np.testing.assert_allclose(means[k], x)
                np.testing.assert_allclose(covariances[k], P)
            np.testing.assert_allclose(covariances[2], np.linalg.matrix_power(model.A, 3) @ P0 @ np.linalg.matrix_power(model.A, 3).T
                                       + sum(np.linalg.matrix_power(model.A, i) @ model.Q @ np.linalg.matrix_power(model.A, i).T for i in range(3)))
        with self.subTest("scalar kalman filter matches the recursion by hand"):
            model = state_models.linear_model({"A": [[1.0]], "Q": [[0.5]], "R": [[2.0]]}, 4, filtering=True)
            observations = np.array([[1.0], [3.0], [np.nan], [2.0]])
            x, P = 0.0, 10.0
            for t, y in enumerate([1.0, 3.0, None, 2.0]):
                if t:
                    P += 0.5
                if y is not None:
                    gain = P / (P + 2.0)
                    x, P = x + gain * (y - x), (1 - gain) * P
            filtered, covariance, diagnostics = state_models.kalman_filter(model, np.array([0.0]), np.array([[10.0]]), observations)
            self.assertAlmostEqual(float(filtered[0]), x)
            self.assertAlmostEqual(float(covariance[0, 0]), P)
            self.assertEqual(diagnostics["updates"], 3)
        with self.subTest("kalman filter is consistent with the control estimator"):
            model = state_models.linear_model({"A": [[1.0, 0.1], [0.0, 1.0]], "C": [[1.0, 0.0]], "Q": [[1e-3, 0], [0, 1e-2]], "R": [[0.25]]}, 4, filtering=True)
            rng = np.random.default_rng(1)
            observations = rng.normal(size=(25, 1)).cumsum(axis=0)
            x, P = np.zeros(2), 5 * np.eye(2)
            for t, row in enumerate(observations):
                if t:
                    x, P = control_estimation.predict(model.A, np.zeros((2, 1)), x, P, np.zeros(1), model.Q)
                x, P, _ = control_estimation.update(model.C, x, P, row, model.R)
            ours_x, ours_P, _ = state_models.kalman_filter(model, np.zeros(2), 5 * np.eye(2), observations)
            np.testing.assert_allclose(ours_x, x, rtol=1e-10)
            np.testing.assert_allclose(ours_P, P, rtol=1e-10)

    def test_hidden_markov_filter_matches_enumeration_of_every_path(self):
        model = state_models.markov_model({"initial": [0.6, 0.4], "transition": [[0.7, 0.3], [0.1, 0.9]],
                                           "emission": [[0.9, 0.1], [0.2, 0.8]]}, 2, 8)
        symbols = [0, 1, -1, 1]
        weights = np.zeros(2)
        for path in itertools.product(range(2), repeat=len(symbols)):
            p = model.initial[path[0]]
            for a, b in zip(path, path[1:]):
                p *= model.transition[a, b]
            for state, symbol in zip(path, symbols):
                if symbol >= 0:
                    p *= model.emission[state, symbol]
            weights[path[-1]] += p
        belief, log_likelihood = state_models.hmm_filter(model, symbols)
        np.testing.assert_allclose(belief, weights / weights.sum())
        self.assertAlmostEqual(log_likelihood, math.log(weights.sum()))
        states, emissions = state_models.hmm_predict(model, belief, 2)
        np.testing.assert_allclose(states[1], belief @ np.linalg.matrix_power(model.transition, 2))
        np.testing.assert_allclose(emissions.sum(axis=1), [1, 1])

    def test_invalid_state_models_are_rejected(self):
        with self.assertRaises(PredictionValidationError):
            state_models.linear_model({"A": [[1.0]], "Q": [[1.0]], "R": [[0.0]]}, 4, filtering=True)   # singular R
        with self.assertRaises(PredictionValidationError):
            state_models.linear_model({"A": [[1.0, 0.0]]}, 4, filtering=False)                          # not square
        with self.assertRaises(PredictionValidationError):
            state_models.linear_model({"A": [[1.0]], "Q": [[-1.0]]}, 4, filtering=False)                # not PSD
        with self.assertRaises(PredictionValidationError):
            state_models.markov_model({"initial": [0.5, 0.6], "transition": [[1, 0], [0, 1]], "emission": [[1], [1]]}, 1, 8)
        impossible = state_models.markov_model({"initial": [1, 0], "transition": [[1, 0], [0, 1]], "emission": [[1, 0], [0, 1]]}, 2, 8)
        with self.assertRaises(PredictionValidationError):
            state_models.hmm_filter(impossible, [1])
        explosive = state_models.linear_model({"A": [[1e6]]}, 4, filtering=False)
        with self.assertRaises(PredictionNumericalError):
            state_models.propagate(explosive, np.array([1e6]), 100)


class EventAndScoreTests(unittest.TestCase):
    def test_event_and_score(self):
        with self.subTest("dirichlet multinomial baseline"):
            probabilities, counts = event_models.category_probabilities([0, 0, 0, 1], 3, 1.0)
            np.testing.assert_allclose(probabilities, [4 / 7, 2 / 7, 1 / 7])
            np.testing.assert_allclose(counts, [3, 1, 0])
        with self.subTest("conformal ranks"):
            residuals = np.arange(1.0, 20.0)
            self.assertEqual(pu.conformal_bounds(residuals, 0.9), (1.0, 19.0))
            self.assertIsNone(pu.conformal_bounds(residuals[:-1], 0.9))
            self.assertEqual(pu.conformal_bounds(np.arange(1.0, 40.0), 0.9), (2.0, 38.0))
        with self.subTest("split conformal coverage on exchangeable errors"):
            rng = np.random.default_rng(11)
            hits = []
            for _ in range(4000):
                sample = rng.standard_t(3, size=40)
                low, high = pu.conformal_bounds(sample[:-1], 0.9)
                hits.append(low <= sample[-1] <= high)
            self.assertGreaterEqual(float(np.mean(hits)), 0.89)
            self.assertLess(float(np.mean(hits)), 0.93)
        with self.subTest("adaptive level widens after misses"):
            rng = np.random.default_rng(2)
            shifted = np.concatenate([rng.normal(0, 1, 100), rng.normal(0, 4, 60)])
            calm = rng.normal(0, 1, 160)
            self.assertGreater(pu.adaptive_level(shifted, 0.9, 0.02, 20)["coverage"], pu.adaptive_level(calm, 0.9, 0.02, 20)["coverage"])
        with self.subTest("student t and gaussian intervals"):
            self.assertAlmostEqual(pu.gaussian(0.0, 1.0, 0.95, ())["interval"][1], 1.959964, places=5)
            self.assertAlmostEqual(pu.student_t(0.0, 1.0, 10, 0.95, ())["interval"][1], 2.228139, places=5)
        with self.subTest("temperature scaling recovers an overconfident factor"):
            rng = np.random.default_rng(4)
            true_logits = rng.normal(size=(6000, 3)) * 1.5
            codes = np.array([rng.choice(3, p=p) for p in pu.softmax(true_logits)])
            fitted = pu.fit_temperature(true_logits * 3.0, codes)
            self.assertAlmostEqual(fitted["temperature"], 3.0, delta=0.2)
            self.assertLess(fitted["nll_after"], fitted["nll_before"])
        with self.subTest("proper scores"):
            rng = np.random.default_rng(8)
            draws = rng.normal(1.0, 2.0, 200_000)
            self.assertAlmostEqual(pe.crps_gaussian(1.0, 2.0, 2.5), pe.crps_samples(draws, 2.5), delta=0.01)
            small = np.array([1.0, 4.0, 2.0])
            brute = np.mean(np.abs(small - 3)) - 0.5 * np.mean(np.abs(small[:, None] - small[None, :]))
            self.assertAlmostEqual(pe.crps_samples(small, 3.0), float(brute))
            self.assertAlmostEqual(pe.pinball(10.0, 0.9, 12.0), 1.8)
            self.assertAlmostEqual(pe.pinball(10.0, 0.9, 8.0), 0.2)
            p = np.array([[0.8, 0.2], [0.3, 0.7]])
            self.assertAlmostEqual(pe.brier(p, np.array([0, 0])), ((0.04 + 0.04) + (0.49 + 0.49)) / 2)
            self.assertAlmostEqual(pe.log_loss(p, np.array([0, 1]), 1e-12), -(math.log(0.8) + math.log(0.7)) / 2)
            self.assertIsNone(pe.mase_scale(np.full(10, 2.0)))
            self.assertIsNone(pe.point_metrics(np.array([1.0]), np.array([2.0]), None)["mase"])

    def test_kaplan_meier_reproduces_the_published_6_mp_remission_curve(self):
        # Freireich et al. (1963), treatment arm; + marks censored times
        times = "6 6 6 6+ 7 9+ 10 10+ 11+ 13 16 17+ 19+ 20+ 22 23 25+ 32+ 32+ 34+ 35+".split()
        durations = np.array([float(t.rstrip("+")) for t in times])
        observed = np.array([not t.endswith("+") for t in times])
        curve = event_models.kaplan_meier(durations, observed)
        for t, s in ((6, 0.857), (7, 0.807), (10, 0.753), (13, 0.690), (16, 0.627), (22, 0.538), (23, 0.448)):
            self.assertAlmostEqual(curve.at(t), s, places=3)
        _, low, high = curve.interval(0.0, 6.0, 0.95)  # published log-log limits at t = 6
        self.assertAlmostEqual(low, 0.620, places=3)
        self.assertAlmostEqual(high, 0.952, places=3)
        conditional, _, _ = curve.interval(10.0, 22.0, 0.95)
        self.assertAlmostEqual(conditional, curve.at(22) / curve.at(10))
        self.assertTrue(curve.identified(35.0))
        self.assertFalse(curve.identified(35.1))


if __name__ == "__main__":
    unittest.main()

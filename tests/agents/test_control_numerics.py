"""Numerical correctness against references computed independently of the code under test.

Each reference is a closed form, a different algorithm (value iteration, joint Gaussian conditioning,
exhaustive active-set enumeration, exhaustive disturbance vertices) or hand arithmetic.
"""
from __future__ import annotations

import itertools
import unittest

import numpy as np

from src.agents.control.control_interface import solve_qp
from src.agents.control.control_types import SystemDefinition
from src.agents.control.modules import pid_controller, predictive_controller, state_estimation
from src.agents.control.modules.robust_controller import disturbance_tube
from src.agents.control.modules.state_space_controller import analyze, design_lqr, spectral_radius, steady_state_target
from src.agents.control.modules.system_identification import RecursiveLeastSquares, identify
from src.agents.control.modules.trajectory_tracking import ReferenceUnavailable, trajectory
from src.agents.control.utils.control_errors import (ControlBudgetError, ControlModelError, ControlNumericalError,
                                                     ControlValidationError)
from tests.agents.control_fixtures import COUPLED_MIMO, DOUBLE_INTEGRATOR, SCALAR_STABLE, settings

SETTINGS = settings()


def plant(spec, **changes):
    return SystemDefinition.from_mapping({**spec, **changes}, SETTINGS)


class _Context:
    """The minimal fields a control law reads."""

    def __init__(self, y, r, previous, dt, envelope):
        self.measurement, self.previous_input, self.dt, self.envelope = np.array(y, float), previous, dt, envelope
        self.reference = type("R", (), {"output": np.array(r, float)})()


class PIDTests(unittest.TestCase):
    def build(self, loop, **constraints):
        system = plant(SCALAR_STABLE, constraints=constraints)
        controller = pid_controller.PIDController(system, {"loops": [{"input": 0, "output": 0, **loop}]})
        return system, controller

    def run_steps(self, system, controller, measurements, reference=1.0):
        state, previous, outputs = controller.initial_state(), None, []
        for y in measurements:
            out = controller.compute(state, _Context([y], [reference], previous, 0.1, system.constraints))
            state, previous = out.state, out.input
            outputs.append(float(out.input[0]))
        return outputs

    def test_pidtests(self):
        with self.subTest("pi matches hand arithmetic"):
            system, controller = self.build({"kp": 2.0, "ki": 5.0})
            # e = 1, 0.8, 0.5 ; I before each step = 0, 0.5, 0.9 ; u = 2 e + I
            np.testing.assert_allclose(self.run_steps(system, controller, [0.0, 0.2, 0.5]), [2.0, 2.1, 1.9], atol=1e-12)
        with self.subTest("derivative acts on filtered measurement not on setpoint"):
            system, controller = self.build({"kp": 0.0, "kd": 1.0, "derivative_filter": 0.1})
            # a = 0.5, b = kd/(tau+dt) = 5 ; D1 = -5*0.2 = -1 ; D2 = 0.5*(-1) - 5*0 = -0.5
            np.testing.assert_allclose(self.run_steps(system, controller, [0.0, 0.2, 0.2]), [0.0, -1.0, -0.5], atol=1e-12)
            state = controller.initial_state()
            first = controller.compute(state, _Context([0.0], [0.0], None, 0.1, system.constraints))
            jump = controller.compute(first.state, _Context([0.0], [100.0], first.input, 0.1, system.constraints))
            self.assertEqual(float(jump.input[0]), 0.0)
        with self.subTest("back calculation bounds integrator windup"):
            _, wound = self.build({"kp": 1.0, "ki": 10.0, "anti_windup": "none"}, input_lower=[-1], input_upper=[1])
            system, unwound = self.build({"kp": 1.0, "ki": 10.0}, input_lower=[-1], input_upper=[1])
            for controller, expected_large in ((wound, True), (unwound, False)):
                state, previous = controller.initial_state(), None
                for _ in range(50):
                    out = controller.compute(state, _Context([0.0], [1.0], previous, 0.1, system.constraints))
                    state, previous = out.state, out.input
                    self.assertLessEqual(abs(out.input[0]), 1.0 + 1e-12)
                    self.assertTrue(out.saturated or _ == 0)
                self.assertEqual(state["integral"][0] > 10, expected_large)
        with self.subTest("slew limit and actual sample time"):
            system, controller = self.build({"kp": 100.0}, input_rate_limit=[2.0])
            out = controller.compute(controller.initial_state(), _Context([0.0], [1.0], np.zeros(1), 0.25, system.constraints))
            self.assertAlmostEqual(float(out.input[0]), 0.5)
            self.assertTrue(out.saturated)
        with self.subTest("bumpless initialisation reproduces the current input"):
            system, controller = self.build({"kp": 2.0, "ki": 1.0})
            state = controller.initial_state(np.array([0.7]))
            out = controller.compute(state, _Context([0.3], [1.0], np.array([0.7]), 0.1, system.constraints))
            self.assertAlmostEqual(float(out.input[0]), 0.7)
        with self.subTest("relay estimate agrees with bisection of the ultimate gain"):
            # three cascaded lags, discretised: oscillates under proportional feedback at a finite gain
            a = float(np.exp(-0.1))
            system = plant(SCALAR_STABLE, A=[[a, 0, 0], [1 - a, a, 0], [0, 1 - a, a]], B=[[1 - a], [0], [0]], C=[[0, 0, 1]],
                           units={"state": ["a", "b", "c"], "input": ["u"], "output": ["y"]})
            low, high = 0.1, 100.0
            for _ in range(60):
                mid = (low + high) / 2
                low, high = (mid, high) if spectral_radius(system.A - mid * system.B @ system.C) < 1 else (low, mid)
            result = pid_controller.relay_tune(system, input_index=0, output_index=0, amplitude=1.0, steps=3000)
            self.assertEqual(result["status"], "candidate")
            self.assertLess(abs(result["ultimate_gain"] - low) / low, 0.25)     # describing-function approximation


class LQRTests(unittest.TestCase):
    def test_lqrtests(self):
        with self.subTest("scalar solution matches the closed form"):
            a, b, q, r = 1.2, 0.1, 1.0, 1.0
            # b^2 p^2 + (r - a^2 r - q b^2) p - q r = 0, positive root
            linear = r - a * a * r - q * b * b
            p = (-linear + np.sqrt(linear ** 2 + 4 * b * b * q * r)) / (2 * b * b)
            design = design_lqr(np.array([[a]]), np.array([[b]]), np.eye(1) * q, np.eye(1) * r, SETTINGS)
            self.assertAlmostEqual(float(design.P[0, 0]), p, places=8)
            self.assertAlmostEqual(float(design.K[0, 0]), a * b * p / (r + b * b * p), places=8)
        with self.subTest("coupled mimo matches value iteration"):
            system = plant(COUPLED_MIMO)
            A, B, Q, R = system.A, system.B, np.diag([2.0, 1.0]), np.diag([0.5, 0.2])
            P = Q.copy()
            for _ in range(5000):
                P = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
            design = design_lqr(A, B, Q, R, SETTINGS)
            np.testing.assert_allclose(design.P, P, rtol=1e-8)
            self.assertLess(design.closed_loop_radius, 1.0)
        with self.subTest("structural analysis"):
            A = np.diag([1.1, 0.5])
            self.assertFalse(analyze(A, np.array([[0.0], [1.0]]), np.eye(2))["stabilizable"])
            result = analyze(A, np.array([[1.0], [0.0]]), np.array([[1.0, 0.0]]))
            self.assertEqual((result["controllable"], result["stabilizable"], result["observable"], result["detectable"]),
                             (False, True, False, True))
        with self.subTest("unusable problems are refused"):
            with self.assertRaises(ControlModelError):
                design_lqr(np.diag([1.1, 0.5]), np.array([[0.0], [1.0]]), np.eye(2), np.eye(1), SETTINGS)
            with self.assertRaises(ControlModelError):      # unstable mode carries no cost
                design_lqr(np.diag([1.1, 0.5]), np.array([[1.0], [1.0]]), np.diag([0.0, 1.0]), np.eye(1), SETTINGS)
            with self.assertRaises(ControlNumericalError):
                design_lqr(np.eye(2) * 0.5, np.eye(2), np.eye(2), np.diag([1.0, 1e-12]), SETTINGS)
        with self.subTest("steady state target"):
            system = plant(DOUBLE_INTEGRATOR)
            x, u = steady_state_target(system.A, system.B, np.eye(2), np.array([2.0, 0.0]))
            np.testing.assert_allclose([*x, *u], [2, 0, 0], atol=1e-10)
            self.assertIsNone(steady_state_target(system.A, system.B, np.eye(2), np.array([0.0, 1.0])))


class KalmanTests(unittest.TestCase):
    def test_filter_matches_joint_gaussian_conditioning(self):
        rng = np.random.default_rng(7)
        A, B = np.array([[1.0, 0.1], [0.0, 0.95]]), np.array([[0.005], [0.1]])
        C, Qw, R = np.array([[1.0, 0.0]]), np.diag([0.01, 0.02]), np.array([[0.05]])
        x0, P0, steps = np.array([0.5, -0.2]), np.diag([1.0, 0.5]), 6
        inputs, measurements = rng.standard_normal((steps - 1, 1)), rng.standard_normal((steps, 1))
        # joint mean/covariance of (x_0..x_{N-1}) built directly from the model
        means = [x0]
        for k in range(steps - 1):
            means.append(A @ means[-1] + B @ inputs[k])
        var = [P0]
        for _ in range(steps - 1):
            var.append(A @ var[-1] @ A.T + Qw)
        cov = np.block([[np.linalg.matrix_power(A, max(i - j, 0)) @ var[min(i, j)] @ np.linalg.matrix_power(A, max(j - i, 0)).T
                         for j in range(steps)] for i in range(steps)])
        H = np.kron(np.eye(steps), C)
        S = H @ cov @ H.T + np.kron(np.eye(steps), R)
        gain = np.linalg.solve(S, H @ cov).T
        posterior_mean = np.concatenate(means) + gain @ (measurements.ravel() - H @ np.concatenate(means))
        posterior_cov = cov - gain @ H @ cov
        x, P = x0, P0
        for k in range(steps):
            if k:
                x, P = state_estimation.predict(A, B, x, P, inputs[k - 1], Qw)
            x, P, _ = state_estimation.update(C, x, P, measurements[k], R)
        np.testing.assert_allclose(x, posterior_mean[-2:], atol=1e-10)
        np.testing.assert_allclose(P, posterior_cov[-2:, -2:], atol=1e-10)

    def test_policy_handles_missing_outliers_and_unknown_input(self):
        system = plant(DOUBLE_INTEGRATOR, C=[[1, 0]], units={"state": ["m", "m/s"], "input": ["a"], "output": ["m"]},
                       process_noise=[[1e-6, 0], [0, 1e-4]], measurement_noise=[[0.01]])
        estimator = state_estimation.Estimator(system, {"x0": [0, 0], "P0": [[1, 0], [0, 1]]}, SETTINGS)
        state = estimator.initial_state()
        first, state = estimator.step(state, np.array([0.1]), None, 1)
        self.assertEqual(first.status, "ok")
        unknown, unchanged = estimator.step(state, np.array([0.1]), None, 1)
        self.assertEqual((unknown.status, unknown.reason), ("uncertain", "applied_input_unknown"))
        self.assertEqual(unchanged, state)
        missing, after = estimator.step(state, np.array([np.nan]), np.zeros(1), 1)
        self.assertEqual((missing.status, missing.missing_channels), ("predicted", 1))
        self.assertGreater(np.trace(missing.covariance), np.trace(first.covariance))
        current = state
        for _ in range(3):
            outlier, current = estimator.step(current, np.array([500.0]), np.zeros(1), 1)
            self.assertLess(abs(outlier.x[0]), 5.0)
        self.assertEqual((outlier.status, outlier.reason), ("uncertain", "innovations_inconsistent"))

    def test_output_feedback_requires_declared_noise_and_prior(self):
        system = plant(DOUBLE_INTEGRATOR, C=[[1, 0]], units={"state": ["m", "m/s"], "input": ["a"], "output": ["m"]})
        with self.assertRaises(ControlModelError):
            state_estimation.Estimator(system, {"x0": [0, 0], "P0": [[1, 0], [0, 1]]}, SETTINGS)


def enumerate_qp(H, f, G, g):
    """Exact strictly convex QP solution by trying every active set."""
    best = None
    for size in range(len(f) + 1):
        for active in itertools.combinations(range(len(g)), size):
            Ga = G[list(active)]
            kkt = np.block([[H, Ga.T], [Ga, np.zeros((size, size))]])
            try:
                solution = np.linalg.solve(kkt, np.concatenate([-f, g[list(active)]]))
            except np.linalg.LinAlgError:
                continue
            x, multipliers = solution[:len(f)], solution[len(f):]
            if np.all(G @ x <= g + 1e-9) and np.all(multipliers >= -1e-9):
                value = 0.5 * x @ H @ x + f @ x
                if best is None or value < best[0]:
                    best = (value, x)
    return None if best is None else best[1]


class QuadraticProgramTests(unittest.TestCase):
    def test_quadratic_program(self):
        with self.subTest("solutions match active set enumeration"):
            rng = np.random.default_rng(11)
            for _ in range(40):
                n, rows = 3, 4
                M = rng.standard_normal((n, n))
                H, f = M @ M.T + 0.2 * np.eye(n), 4 * rng.standard_normal(n)
                A, b = rng.standard_normal((rows, n)), rng.uniform(0.1, 1.0, rows)
                G = np.vstack([A, np.eye(n), -np.eye(n)])
                g = np.concatenate([b, np.ones(2 * n)])
                result = solve_qp(H, f, lb=-np.ones(n), ub=np.ones(n), A_ub=A, b_ub=b, A_eq=None, b_eq=None, time_limit=5.0,
                                  settings=SETTINGS)
                self.assertEqual(result.status, "optimal", result.diagnostics)
                np.testing.assert_allclose(result.x, enumerate_qp(H, f, G, g), atol=2e-3)
                self.assertTrue(np.all(G @ result.x <= g + 1e-7))
        with self.subTest("infeasibility and budget are reported not solved"):
            result = solve_qp(np.eye(1), np.zeros(1), lb=np.zeros(1), ub=np.ones(1), A_ub=np.ones((1, 1)), b_ub=-np.ones(1),
                              A_eq=None, b_eq=None, time_limit=1.0, settings=SETTINGS)
            self.assertEqual((result.status, result.x), ("infeasible", None))
            small = settings(limits__max_constraint_rows=1)
            result = solve_qp(np.eye(1), np.zeros(1), lb=np.zeros(1), ub=np.ones(1), A_ub=np.ones((2, 1)), b_ub=np.ones(2),
                              A_eq=None, b_eq=None, time_limit=1.0, settings=small)
            self.assertEqual(result.status, "failed")
        with self.subTest("timeout yields no solution"):
            result = solve_qp(np.eye(60), -np.ones(60), lb=np.zeros(60), ub=np.ones(60), A_ub=np.ones((1, 60)), b_ub=np.ones(1),
                              A_eq=None, b_eq=None, time_limit=1e-6, settings=SETTINGS)
            self.assertEqual((result.status, result.x), ("timeout", None))


class MPCTests(unittest.TestCase):
    def test_mpctests(self):
        with self.subTest("condensed prediction matches stepwise simulation"):
            system = plant(COUPLED_MIMO)
            rng = np.random.default_rng(3)
            x, U = rng.standard_normal(2), rng.standard_normal((5, 2))
            Phi, Gamma = predictive_controller.prediction_matrices(system.A, system.B, 5)
            z = x
            for k in range(5):
                z = system.A @ z + system.B @ U[k]
                np.testing.assert_allclose(Phi[k] @ x + Gamma[k] @ U.ravel(), z, atol=1e-12)
        with self.subTest("unconstrained first move equals backward riccati"):
            system = plant(COUPLED_MIMO)
            controller = predictive_controller.MPCController(system, {"Q": [[1, 0], [0, 1]], "R": [[1, 0], [0, 1]], "horizon": 8,
                                                                      "terminal": "cost_only"}, SETTINGS)
            P = controller.design.P
            for _ in range(8):
                K = np.linalg.solve(np.eye(2) + system.B.T @ P @ system.B, system.B.T @ P @ system.A)
                P = np.eye(2) + system.A.T @ P @ (system.A - system.B @ K)
            x = np.array([1.0, -0.5])
            horizon = predictive_controller.Horizon(controller.Phi, controller.Gamma, np.full((8, 2), -np.inf), np.full((8, 2), np.inf),
                                                    np.full((8, 2), -np.inf), np.full((8, 2), np.inf), np.full(2, np.inf))
            H, f = predictive_controller.tracking_cost(horizon, x, np.zeros((9, 2)), np.zeros((8, 2)), np.eye(2), np.eye(2), controller.design.P)
            np.testing.assert_allclose(np.linalg.solve(H, -f)[:2], -K @ x, atol=1e-9)
        with self.subTest("decision budget"):
            with self.assertRaises(ControlBudgetError):
                predictive_controller.MPCController(plant(COUPLED_MIMO), {"Q": [[1, 0], [0, 1]], "R": [[1, 0], [0, 1]], "horizon": 40},
                                                    settings(limits__max_decision_variables=10))

    def test_admissible_set_is_invariant_and_admissible(self):
        system = plant(DOUBLE_INTEGRATOR)
        design = design_lqr(system.A, system.B, np.eye(2), np.eye(1), SETTINGS)
        e = system.constraints
        H, h = predictive_controller.state_input_rows(2, design.K, e.state_lower, e.state_upper, e.input_lower, e.input_upper,
                                                      np.zeros(2), np.zeros(1))
        Acl = system.A - system.B @ design.K
        G, g = predictive_controller.admissible_set(Acl, H, lambda _: h, 60, 2000)
        rng = np.random.default_rng(5)
        inside = [z for z in rng.uniform([-5, -1], [5, 1], (4000, 2)) if np.all(G @ z <= g)]
        self.assertGreater(len(inside), 100)
        for z in inside[:300]:
            for _ in range(80):
                self.assertTrue(np.all(H @ z <= h + 1e-8))
                z = Acl @ z
        outside = [z for z in rng.uniform([-5, -1], [5, 1], (500, 2)) if np.any(G @ z > g + 1e-6)]
        for z in outside[:100]:                               # maximality: excluded points do violate eventually
            violated = False
            for _ in range(200):
                violated = violated or bool(np.any(H @ z > h + 1e-9))
                z = Acl @ z
            self.assertTrue(violated)


class TubeTests(unittest.TestCase):
    def test_disturbance_reach_matches_exhaustive_vertices(self):
        system = plant(DOUBLE_INTEGRATOR)
        design = design_lqr(system.A, system.B, np.eye(2), np.eye(1), SETTINGS)
        Acl, wbar = system.A - system.B @ design.K, np.array([0.01, 0.02])
        tube = disturbance_tube(Acl, wbar, SETTINGS)
        rows, steps = np.array([[1.0, 0.0], [0.3, -1.0]]), 4
        worst = np.full(2, -np.inf)
        for signs in itertools.product([-1, 1], repeat=2 * steps):
            e = np.zeros(2)
            for k in range(steps):
                e = Acl @ e + wbar * np.array(signs[2 * k:2 * k + 2])
            worst = np.maximum(worst, rows @ e)
        np.testing.assert_allclose(tube.partial(rows, steps), worst, atol=1e-12)
        long_run = sum(np.abs(rows @ np.linalg.matrix_power(Acl, k)) @ wbar for k in range(2000))
        self.assertTrue(np.all(tube.limit(rows) >= long_run - 1e-12))
        self.assertTrue(np.all(tube.limit(rows) <= long_run * 1.1))


class IdentificationTests(unittest.TestCase):
    def data(self, noise=0.0, samples=200, seed=2, excite=True):
        rng = np.random.default_rng(seed)
        A, B = np.array([[0.9, 0.1], [-0.05, 0.8]]), np.array([[0.0], [0.5]])
        x, states, inputs = np.zeros(2), [], []
        for _ in range(samples):
            u = rng.standard_normal(1) if excite else np.zeros(1)
            states.append(x.tolist())
            inputs.append(u.tolist())
            x = A @ x + B @ u + noise * rng.standard_normal(2)
        states.append(x.tolist())
        return A, B, {"states": states, "inputs": inputs}

    def test_identification(self):
        with self.subTest("noiseless record recovers the model"):
            A, B, data = self.data()
            result = identify(data, SETTINGS)
            self.assertEqual(result["status"], "accepted")
            self.assertTrue(result["candidate_only"])
            np.testing.assert_allclose(result["A"], A, atol=1e-9)
            np.testing.assert_allclose(result["B"], B, atol=1e-9)
        with self.subTest("noisy estimate lies within its uncertainty"):
            A, _, data = self.data(noise=0.02, samples=2000)
            result = identify(data, SETTINGS)
            self.assertEqual(result["status"], "accepted")
            self.assertTrue(np.all(np.abs(np.array(result["A"]) - A) <= 4 * np.array(result["A_std_error"])))
        with self.subTest("poor data is rejected"):
            for data in (self.data(excite=False)[2], self.data(samples=8)[2], self.data(noise=5.0)[2]):
                self.assertEqual(identify(data, SETTINGS)["status"], "rejected")
            with self.assertRaises(ControlValidationError):
                identify({"states": [[0.0]], "inputs": [[0.0]]}, SETTINGS)
        with self.subTest("recursive estimator matches regularised batch solution"):
            _, _, data = self.data(noise=0.05, samples=100)
            x, u = np.array(data["states"]), np.array(data["inputs"])
            rls = RecursiveLeastSquares(2, 1, initial_covariance=1e4)
            for k in range(len(u)):
                rls.update(x[k], u[k], x[k + 1])
            Z = np.hstack([x[:-1], u])
            batch = np.linalg.solve(Z.T @ Z + np.eye(3) / 1e4, Z.T @ x[1:]).T
            np.testing.assert_allclose(rls.theta, batch, atol=1e-8)
        with self.subTest("forgetting without excitation reports windup"):
            rls = RecursiveLeastSquares(1, 1, forgetting=0.95, initial_covariance=1e6, max_covariance_trace=1e8)
            statuses = {rls.update([0.0], [0.0], [0.0]) for _ in range(500)}
            self.assertIn("covariance_windup", statuses)


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.system = plant(DOUBLE_INTEGRATOR, frame="plant")

    def reference(self, states, times=(0.0, 1.0), time=0.0, horizon=4, **extra):
        spec = {"times": list(times), "states": states, "units": ["m", "m/s"], "frame": "plant", **extra}
        return trajectory(spec, self.system, time, horizon, SETTINGS, model_based=True)

    def test_interpolation_and_feedforward(self):
        accel = 0.5                      # exact solution of the ZOH double integrator
        times = [0.1 * k for k in range(11)]
        states = [[0.5 * accel * t * t, accel * t] for t in times]
        result = self.reference(states, times, time=0.2)
        np.testing.assert_allclose(result.states[:, 1], [accel * (0.2 + 0.1 * k) for k in range(5)])
        np.testing.assert_allclose(result.inputs[:, 0], accel, atol=1e-9)

    def test_infeasible_expired_and_mismatched_references(self):
        fine = [0.1 * k for k in range(11)]
        too_fast = [[1.5 * t * t, 3.0 * t] for t in fine]                       # needs 3 m/s^2, the limit is 1
        for states, times, time, reason in (([[0, 0], [1, 0]], (0.0, 1.0), 0.0, "reference_not_dynamically_feasible"),
                                            ([[0, 0], [0, 0]], (0.0, 1.0), 5.0, "reference_expired_or_not_started"),
                                            (too_fast, fine, 0.0, "reference_needs_inadmissible_input")):
            with self.assertRaises(ReferenceUnavailable) as caught:
                self.reference(states, times, time=time)
            self.assertEqual(caught.exception.reason, reason)
        with self.assertRaises(ControlValidationError):
            self.reference([[0, 0], [0, 0]], frame="world")
        with self.assertRaises(ControlValidationError):
            self.reference([[0, 0], [0, 0]], times=(1.0, 0.0))


class ContractTests(unittest.TestCase):
    def test_contract(self):
        with self.subTest("invalid plants are refused"):
            for changes in ({"A": [[float("nan")]]}, {"A": [[1, 2]]}, {"B": [[1], [1]]}, {"sample_period": 0},
                            {"time_base": "wall"}, {"units": {"state": ["K"], "input": ["W", "W"]}},
                            {"process_noise": [[-1.0]]}, {"constraints": {"input_lower": [1], "input_upper": [-1]}},
                            {"disturbance_bound": [-0.1]}, {"surprise": 1}):
                with self.assertRaises((ControlValidationError, ControlModelError), msg=str(changes)):
                    plant(SCALAR_STABLE, **changes)
        with self.subTest("dimension budget"):
            with self.assertRaises((ControlBudgetError, ControlValidationError)):
                SystemDefinition.from_mapping({**SCALAR_STABLE, "A": np.eye(20).tolist()}, SETTINGS)


if __name__ == "__main__":
    unittest.main()

"""Closed-loop behaviour on real dynamic rollouts, and failure handling at the session and effect boundary."""
from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from src.agents.control.control_engine import ControlEngine
from src.agents.control.control_interface import GatewayEffectPort, tuning_evaluator
from src.agents.control.utils.control_errors import (ControlAuthorizationError, ControlBudgetError, ControlDependencyError,
                                                     ControlModelError, ControlReplayError, ControlRevisionError,
                                                     ControlSessionError, ControlValidationError)
from tests.agents.control_fixtures import (COUPLED_MIMO, DOUBLE_INTEGRATOR, LQR1, LQR2, MPC2, NOISY_POSITION, PID_DINT,
                                           SCALAR_STABLE, SCALAR_UNSTABLE, Approvals, Effects, FakeClock, Protection,
                                           Safety, engine_with, observation, open_session, settings)

T = "t1"


def rollout(engine, spec, profile, **scenario):
    defaults = {"x0": [1.0] * len(spec["A"]), "reference": {"state": [0.0] * len(spec["A"])}, "steps": 150}
    return engine.evaluate_controller(T, {"system_id": spec["system_id"], "profile": profile, "scenario": {**defaults, **scenario}})


class ClosedLoopTests(unittest.TestCase):
    def test_closed_loop(self):
        with self.subTest("step response on stable unstable and coupled plants"):
            mimo = {"controller": {"type": "lqr", "Q": [[1, 0], [0, 1]], "R": [[1, 0], [0, 1]]}}
            for plant, profile in ((SCALAR_STABLE, LQR1), (SCALAR_UNSTABLE, {"controller": {"type": "lqr", "Q": [[1]], "R": [[1]]}}),
                                   (COUPLED_MIMO, mimo)):
                engine = engine_with(plant)
                result = rollout(engine, plant, profile, include_trajectory=True)
                self.assertEqual(result["status"], "completed", (plant["system_id"], result["stop_reasons"]))
                self.assertLess(np.abs(result["trajectory"]["x"][-1]).max(), 1e-3, plant["system_id"])
                self.assertEqual(result["state_violation_steps"], 0)
        with self.subTest("constrained controllers respect limits and settle"):
            engine = engine_with(DOUBLE_INTEGRATOR)
            # LQR and PID are not constraint-aware and start inside their unconstrained region; MPC starts where bounds bind
            for profile, start in ((LQR2, [0.8, 0]), (PID_DINT, [0.4, 0]), (MPC2, [3, 0])):
                result = rollout(engine, DOUBLE_INTEGRATOR, profile, x0=start, steps=200, include_trajectory=True)
                u, x = np.array(result["trajectory"]["u"]), np.array(result["trajectory"]["x"])
                self.assertEqual(result["status"], "completed", (profile["controller"]["type"], result["stop_reasons"]))
                self.assertLessEqual(np.abs(u).max(), 1 + 1e-6)
                self.assertLessEqual(np.abs(x[:, 1]).max(), 1 + 1e-6)
                self.assertLess(np.abs(x[-1]).max(), 0.05)
                if profile is MPC2:
                    self.assertGreater(np.abs(x[:, 1]).max(), 0.95)      # the velocity bound was actually active
        with self.subTest("unconstrained law is rejected rather than violating a bound"):
            engine = engine_with(DOUBLE_INTEGRATOR)
            result = rollout(engine, DOUBLE_INTEGRATOR, LQR2, x0=[3, 0])
            self.assertEqual(result["status"], "stopped")
            self.assertIn("constraint_violation:predicted_state[1].lower", result["stop_reasons"])
            self.assertEqual(result["state_violation_steps"], 0)
        with self.subTest("slew limited mpc and disturbance rejection by pid"):
            engine = engine_with(DOUBLE_INTEGRATOR)
            result = rollout(engine, DOUBLE_INTEGRATOR, {**MPC2, "constraints": {"input_rate_limit": [2.0]}}, x0=[1, 0], steps=150,
                             include_trajectory=True)
            u = np.array([[0.0], *result["trajectory"]["u"]])
            self.assertEqual(result["status"], "completed", result["stop_reasons"])
            self.assertLessEqual(np.abs(np.diff(u, axis=0)).max(), 0.2 + 1e-6)
            pid = {"controller": {"type": "pid", "loops": [{"input": 0, "output": 0, "kp": 2.0, "ki": 0.5, "kd": 3.0}]}}
            load = [[0.0, -0.02]] * 600                      # constant velocity disturbance
            result = rollout(engine, DOUBLE_INTEGRATOR, pid, x0=[0, 0], reference={"state": [1.0, 0.0]}, steps=600,
                             disturbances=load, include_trajectory=True)
            self.assertLess(abs(result["trajectory"]["y"][-1][0] - 1.0), 0.02)
        with self.subTest("output feedback with noise and model mismatch"):
            engine = engine_with(NOISY_POSITION)
            profile = {**LQR2, "estimator": {"x0": [0, 0], "P0": [[1, 0], [0, 1]]}}
            result = rollout(engine, NOISY_POSITION, profile, x0=[1, 0], steps=300, seed=5, measurement_noise_std=[0.05],
                             disturbance_std=[0.001, 0.005], plant={"B": [[0.004], [0.08]]}, include_trajectory=True)
            self.assertEqual(result["status"], "completed", result["stop_reasons"])
            self.assertLess(np.abs(np.array(result["trajectory"]["x"])[-50:, 0]).mean(), 0.1)
            self.assertLess(abs(result["summary"]["mean_nis"] - 1.0), 0.5)
        with self.subTest("trajectory tracking"):
            engine = engine_with({**DOUBLE_INTEGRATOR, "frame": "plant"})
            times = [0.1 * k for k in range(121)]
            states = [[0.2 * (1 - np.cos(0.5 * t)) / 0.25, 0.4 * np.sin(0.5 * t)] for t in times]
            reference = {"trajectory": {"times": times, "states": states, "units": ["m", "m/s"], "frame": "plant"}}
            for profile in (LQR2, MPC2):
                result = rollout(engine, DOUBLE_INTEGRATOR, profile, x0=[0, 0], reference=reference, steps=90)
                self.assertEqual(result["status"], "completed", result["stop_reasons"])
                self.assertLess(result["metrics"]["rmse"][0], 0.08)
        with self.subTest("robust mpc completes under worst case disturbance where nominal is stopped"):
            plant = {**DOUBLE_INTEGRATOR, "disturbance_bound": [0.0, 0.03]}
            engine = engine_with(plant)
            push = [[0.0, 0.03]] * 120                       # worst case, always towards the velocity limit
            scenario = {"x0": [-2, 0], "reference": {"state": [0, 0]}, "steps": 120, "disturbances": push}
            robust = {"controller": {"type": "robust_mpc", "Q": [[1, 0], [0, 1]], "R": [[0.1]], "horizon": 15}}
            nominal = {"controller": {**robust["controller"], "type": "mpc"}}
            held = rollout(engine, plant, robust, include_trajectory=True, **scenario)
            self.assertEqual(held["status"], "completed", held["stop_reasons"])
            self.assertEqual(held["state_violation_steps"], 0)
            self.assertGreater(np.array(held["trajectory"]["x"])[:, 1].max(), 0.99)    # the tightened bound was used
            stopped = rollout(engine, plant, nominal, **scenario)
            self.assertEqual(stopped["status"], "stopped")                             # its plan ignores the disturbance
            self.assertEqual(stopped["stop_reasons"], ["constraint_violation:predicted_state[1].upper"])
        with self.subTest("predictive and barrier filters keep an aggressive law safe"):
            engine = engine_with(DOUBLE_INTEGRATOR)
            aggressive = {"type": "pid", "loops": [{"input": 0, "output": 0, "kp": 8.0, "kd": 0.5}]}
            unfiltered = rollout(engine, DOUBLE_INTEGRATOR, {"controller": aggressive}, x0=[-3, 0])
            self.assertEqual(unfiltered["status"], "stopped")                    # candidate rejected, never clipped
            self.assertTrue(any("predicted_state" in r for r in unfiltered["stop_reasons"]))
            for safety_filter in ({"method": "predictive", "horizon": 20, "Q": [[1, 0], [0, 1]], "R": [[1]]},
                                  {"method": "cbf", "gamma": 0.1}):
                result = rollout(engine, DOUBLE_INTEGRATOR, {"controller": aggressive, "safety_filter": safety_filter},
                                 x0=[-3, 0], steps=80)
                self.assertEqual(result["state_violation_steps"], 0)
                if safety_filter["method"] == "predictive":
                    self.assertEqual(result["status"], "completed", result["stop_reasons"])

    def test_infeasible_filter_never_approves_the_nominal_input(self):
        engine = engine_with(DOUBLE_INTEGRATOR)
        out = engine.evaluate_constraints(T, {"system_id": "dint", "state": [4.99, 1.0], "input": [1.0],
                                              "safety_filter": {"method": "cbf", "gamma": 0.1}})
        self.assertEqual((out["safety_filter"]["status"], out["safety_filter"]["input"]), ("infeasible", None))

    def test_offline_tuning_uses_the_existing_tuner_contract(self):
        engine = engine_with(DOUBLE_INTEGRATOR)

        def cost(parameters, seed):
            profile = {"controller": {"type": "pid", "loops": [{"input": 0, "output": 0, **parameters}]}}
            result = rollout(engine, DOUBLE_INTEGRATOR, profile, x0=[1, 0], seed=seed, steps=60)
            return {"cost": result["metrics"]["iae"][0] + (100.0 if result["status"] != "completed" else 0.0),
                    "violations": float(result["state_violation_steps"])}

        evaluator = tuning_evaluator(cost, constraints={"violations": 0.0})
        request = type("Request", (), {"seeds": (0, 1), "run_id": "run-1"})()
        weak = evaluator(request, "a", {"kp": 0.2, "kd": 0.2})
        good = evaluator(request, "b", {"kp": 2.0, "kd": 3.0})
        broken = evaluator(request, "c", {"nonsense": 1})
        self.assertLess(good.objective_value, weak.objective_value)
        self.assertTrue(good.constraints_passed)
        self.assertEqual(broken.status.value, "failed")


class SessionFailureTests(unittest.TestCase):
    def setUp(self):
        self.engine = engine_with(DOUBLE_INTEGRATOR)
        self.sid = open_session(self.engine, DOUBLE_INTEGRATOR, LQR2)

    def compute(self, sequence, measurement=(1.0, 0.0), **extra):
        request = {"session_id": self.sid, "observation": observation(sequence, list(measurement), applied=extra.pop("applied", None)),
                   "reference": {"state": [0, 0]}, **extra}
        return self.engine.compute_input(T, request)

    def test_tenant_isolation(self):
        with self.assertRaises(ControlSessionError):
            self.engine.get_status("t2", {"session_id": self.sid})
        with self.assertRaises(ControlValidationError):
            self.engine.analyze_stability("t2", {"system_id": "dint"})

    def test_stale_out_of_order_irregular_and_gapped_observations(self):
        self.assertEqual(self.compute(5)["status"], "proposed")
        for obs, status, reason in ((observation(5, [1, 0]), "stale", "sequence_not_increasing"),
                                    ({"sequence": 6, "timestamp": 0.4, "measurement": [1, 0]}, "stale", "timestamp_not_increasing"),
                                    ({"sequence": 6, "timestamp": 0.65, "measurement": [1, 0]}, "rejected", "irregular_sample_period"),
                                    (observation(60, [1, 0]), "uncertain", "observation_gap_too_large_reset_required")):
            out = self.engine.compute_input(T, {"session_id": self.sid, "observation": obs, "reference": {"state": [0, 0]}})
            self.assertEqual((out["status"], out["reasons"], out["input"]), (status, [reason], None))

    def test_wall_clock_staleness_uses_the_engine_clock(self):
        clock = FakeClock(1000.0)
        engine = engine_with({**SCALAR_STABLE, "time_base": "unix"}, clock=clock)
        sid = open_session(engine, SCALAR_STABLE, LQR1)
        for timestamp, reason in ((990.0, "observation_too_old"), (1010.0, "observation_from_the_future")):
            out = engine.compute_input(T, {"session_id": sid, "reference": {"state": [0]},
                                           "observation": {"sequence": 1, "timestamp": timestamp, "measurement": [1]}})
            self.assertEqual(out["reasons"], [reason])

    def test_missing_measurement_and_missing_applied_input(self):
        self.compute(0)
        out = self.compute(1, (None, None))
        self.assertEqual((out["status"], out["escalation_required"], out["input"]), ("uncertain", True, None))
        sid = open_session(self.engine, DOUBLE_INTEGRATOR, {"controller": {"type": "pid", "loops": [
            {"input": 0, "output": 0, "kp": 1.0, "ki": 0.5, "kd": 2.0}]}})
        request = {"session_id": sid, "reference": {"state": [0, 0]}}
        first = self.engine.compute_input(T, {**request, "observation": observation(0, [1, 0])})
        blocked = self.engine.compute_input(T, {**request, "observation": observation(1, [1, 0])})
        self.assertEqual((blocked["status"], blocked["reasons"]), ("blocked", ["applied_input_unknown"]))
        retried = self.engine.compute_input(T, {**request, "observation": observation(1, [1, 0], applied=first["input"])})
        self.assertEqual(retried["status"], "proposed")

    def test_idempotent_retry_and_conflicting_reuse(self):
        first = self.compute(0, request_id="req-1")
        again = self.compute(0, request_id="req-1")
        self.assertTrue(again["replayed_response"])
        self.assertEqual(again["proposal_id"], first["proposal_id"])
        with self.assertRaises(ControlReplayError):
            self.compute(1, request_id="req-1")

    def test_revision_checks_and_lifecycle(self):
        with self.assertRaises(ControlRevisionError):
            self.compute(0, expected_revision=99)
        self.engine.pause_session(T, {"session_id": self.sid})
        with self.assertRaises(ControlSessionError):
            self.compute(0)
        self.assertEqual(self.engine.reset_session(T, {"session_id": self.sid})["status"], "initialized")
        self.assertEqual(self.compute(0)["status"], "proposed")
        self.engine.close_session(T, {"session_id": self.sid})
        self.assertEqual(self.engine.close_session(T, {"session_id": self.sid})["status"], "closed")
        for call in (lambda: self.compute(1), lambda: self.engine.reset_session(T, {"session_id": self.sid})):
            with self.assertRaises(ControlSessionError):
                call()

    def test_reset_keeps_the_sequence_so_old_observations_cannot_replay(self):
        self.compute(7)
        self.engine.reset_session(T, {"session_id": self.sid})
        self.assertEqual(self.compute(7)["reasons"], ["sequence_not_increasing"])

    def test_bumpless_profile_switch(self):
        first = self.compute(0, (0.5, 0.0))
        pid = {"controller": {"type": "pid", "loops": [{"input": 0, "output": 0, "kp": 1.0, "ki": 0.5, "kd": 2.0}]}}
        self.engine.reset_session(T, {"session_id": self.sid, "profile": pid, "initial_input": first["input"]})
        out = self.compute(1, (0.5, 0.0))
        self.assertAlmostEqual(out["input"][0], first["input"][0], places=9)

    def test_violating_state_is_infeasible_and_offers_only_a_bound_fallback(self):
        mpc = open_session(self.engine, DOUBLE_INTEGRATOR, MPC2)
        request = {"session_id": mpc, "reference": {"state": [0, 0]}}
        out = self.engine.compute_input(T, {**request, "observation": observation(0, [6, 0])})
        self.assertEqual((out["status"], out["input"], out["fallback"]), ("infeasible", None, None))
        self.engine.bind_trusted_runtime(fallbacks={(T, "dint"): {"input": [-0.5], "authorization": "change-42"}})
        out = self.engine.compute_input(T, {**request, "observation": observation(1, [6, 0])})
        self.assertEqual(out["fallback"], {"input": [-0.5], "authorization": "change-42"})
        self.engine.bind_trusted_runtime(fallbacks={(T, "dint"): {"input": [-50], "authorization": "bad"}})
        self.assertIsNone(self.engine.compute_input(T, {**request, "observation": observation(2, [6, 0])})["fallback"])

    def test_deadline_exceeded_produces_no_command(self):
        sid = open_session(self.engine, DOUBLE_INTEGRATOR, {**MPC2, "deadline_seconds": 1e-4})
        out = self.engine.compute_input(T, {"session_id": sid, "observation": observation(0, [1, 0]), "reference": {"state": [0, 0]}})
        self.assertEqual((out["status"], out["input"]), ("timeout", None))

    def test_pause_during_computation_cancels_the_result(self):
        session = self.engine._session(T, self.sid)
        entered, release, results = threading.Event(), threading.Event(), []
        real = session.runtime.controller.compute

        def slow(*args):
            entered.set()
            release.wait(10)
            return real(*args)

        with patch.object(session.runtime.controller, "compute", slow):
            worker = threading.Thread(target=lambda: results.append(self.compute(0)))
            worker.start()
            self.assertTrue(entered.wait(10))
            pauser = threading.Thread(target=lambda: self.engine.pause_session(T, {"session_id": self.sid}))
            pauser.start()
            deadline = time.time() + 10
            while not session.cancelled.is_set() and time.time() < deadline:
                time.sleep(0.01)
            release.set()
            worker.join(10)
            pauser.join(10)
        self.assertEqual((results[0]["status"], results[0]["input"]), ("cancelled", None))

    def test_concurrent_calls_on_one_session_are_serialised(self):
        outcomes = []

        def call(k):
            outcomes.append(self.compute(k)["status"])

        workers = [threading.Thread(target=call, args=(k,)) for k in range(8)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(30)
        self.assertEqual(len(outcomes), 8)
        self.assertTrue(set(outcomes) <= {"proposed", "stale", "rejected", "uncertain"})
        history = self.engine.get_status(T, {"session_id": self.sid})["diagnostics"]
        self.assertEqual(history["steps"], 8)

    def test_safety_veto_and_unavailable_safety_service_block(self):
        safety = Safety()
        self.engine.bind_trusted_runtime(safety=safety)
        safety.allow = False
        self.assertEqual(self.compute(0)["reasons"], ["safety_veto:policy"])
        safety.fail = True
        out = self.compute(1)
        self.assertEqual((out["status"], out["input"], out["reasons"]), ("blocked", None, ["safety_veto:safety_review_unavailable"]))

    def test_invalid_requests_and_budgets(self):
        with self.assertRaises(ControlValidationError):
            self.compute(0, (float("inf"), 0.0))
        with self.assertRaises(ControlValidationError):
            self.engine.compute_input(T, {"session_id": self.sid, "observation": observation(0, [1, 0]),
                                          "reference": {"state": [0, 0]}, "callback": "x"})
        with self.assertRaises(ControlValidationError):
            open_session(self.engine, DOUBLE_INTEGRATOR, {"controller": {"type": "os.system"}})
        with self.assertRaises(ControlBudgetError):
            engine_with(SCALAR_STABLE, settings=settings(limits__max_payload_items=100)).identify_system(
                T, {"data": {"states": [[0.0]] * 201, "inputs": [[0.0]] * 200}})
        small = engine_with(SCALAR_STABLE, settings=settings(limits__max_sessions=1))
        open_session(small, SCALAR_STABLE, LQR1)
        with self.assertRaises(ControlBudgetError):
            open_session(small, SCALAR_STABLE, LQR1)
        with self.assertRaises(ControlModelError):
            engine = engine_with({**SCALAR_STABLE, "D": [[1.0]]})
            open_session(engine, SCALAR_STABLE, LQR1)

    def test_plant_versions_are_pinned_and_migration_is_explicit(self):
        changed = {**DOUBLE_INTEGRATOR, "B": [[0.004], [0.08]]}
        self.assertEqual(self.engine.register_system(T, {"system": changed})["system_version"], 2)
        self.assertEqual(self.engine.register_system(T, {"system": DOUBLE_INTEGRATOR})["system_version"], 1)
        self.assertEqual(self.engine.get_status(T, {"session_id": self.sid})["system_version"], 1)
        with self.assertRaises(ControlRevisionError):
            self.engine.reset_session(T, {"session_id": self.sid, "system_version": 2})
        self.assertEqual(self.engine.reset_session(T, {"session_id": self.sid, "system_version": 2, "migrate": True})["system_version"], 2)


class LiveBoundaryTests(unittest.TestCase):
    """Live operation is off in the shipped configuration; these tests enable it against in-memory doubles."""

    PLANT = {**SCALAR_STABLE, "time_base": "unix", "constraints": {"input_lower": [-5], "input_upper": [5]}}

    def setUp(self):
        from src.agents.safety.secure_memory import SecureMemory

        self.clock = FakeClock(1000.0)
        self.store = SecureMemory(namespace=f"control-{id(self)}")
        self.approvals, self.effects, self.protection = Approvals(self.clock), Effects(), Protection()
        self.engine = self.make_engine()
        self.engine.register_system(T, {"system": self.PLANT})
        self.sid = open_session(self.engine, self.PLANT, LQR1, mode="live")
        self.sequence = 0

    def make_engine(self, **overrides):
        return ControlEngine(settings(live__enabled=True, **overrides), memory_store=self.store, approvals=self.approvals,
                             effects=self.effects, protection=self.protection, clock=self.clock)

    def propose(self):
        self.sequence += 1
        self.clock.now = 1000.0 + 0.1 * self.sequence
        return self.engine.compute_input(T, {"session_id": self.sid, "reference": {"state": [0]},
                                             "observation": {"sequence": self.sequence, "timestamp": self.clock.now,
                                                             "measurement": [1.0]}})

    def authorise(self):
        return self.engine.request_dispatch_authorization(T, {"session_id": self.sid})["approval_id"]

    def dispatch(self, proposal, approval):
        return self.engine.dispatch_proposal(T, {"session_id": self.sid, "proposal_id": proposal["proposal_id"],
                                                 "approval_id": approval})

    def test_approved_current_proposal_is_dispatched_exactly_once(self):
        approval = self.authorise()
        proposal = self.propose()
        self.assertEqual(self.effects.commands, [])                          # computing never actuates
        self.assertEqual(self.dispatch(proposal, approval)["status"], "applied")
        again = self.dispatch(proposal, approval)
        self.assertEqual((again["status"], again["reason"]), ("blocked", "proposal_already_used"))
        self.assertEqual(len(self.effects.commands), 1)
        spent = self.dispatch(self.propose(), approval)                      # one approval, one actuation
        self.assertEqual(spent["reason"], "approval_rejected:consumed")
        self.assertEqual(len(self.effects.commands), 1)

    def test_bounded_reuse_must_be_declared_and_is_exhausted(self):
        self.approvals.max_uses = 2
        approval = self.authorise()
        outcomes = [self.dispatch(self.propose(), approval) for _ in range(3)]
        self.assertEqual([o["status"] for o in outcomes], ["applied", "applied", "blocked"])
        self.assertEqual(len(self.effects.commands), 2)

    def test_every_missing_authority_blocks_before_the_effect(self):
        approval = self.authorise()
        cases = []
        stale = self.propose()
        current = self.propose()
        cases.append((stale, approval, "proposal_not_current"))
        cases.append((current, "apr-99", "approval_missing_or_expired"))
        for proposal, approval_id, reason in cases:
            self.assertEqual(self.dispatch(proposal, approval_id)["reason"], reason)
        self.protection.ok = False
        self.assertEqual(self.dispatch(current, approval)["reason"], "independent_protection_unhealthy")
        self.protection.ok = True
        self.approvals.revoked.add(approval)
        self.assertEqual(self.dispatch(current, approval)["reason"], "approval_rejected:revoked")
        self.approvals.revoked.clear()
        self.clock.now += 1.0
        self.assertEqual(self.dispatch(current, approval)["reason"], "proposal_expired")
        self.clock.now += 7200
        self.assertEqual(self.dispatch(current, approval)["reason"], "proposal_expired")
        self.assertEqual(self.effects.commands, [])

    def test_approval_does_not_survive_a_material_change(self):
        approval = self.authorise()
        self.engine.reset_session(T, {"session_id": self.sid, "profile": {"controller": {"type": "lqr", "Q": [[9]], "R": [[1]]}}})
        out = self.dispatch(self.propose(), approval)
        self.assertEqual(out["reason"], "approval_missing_or_expired")
        self.assertEqual(self.effects.commands, [])

    def test_unknown_outcome_pauses_and_is_reconciled_without_replay(self):
        approval = self.authorise()
        self.effects.outcome = "raise"
        self.assertEqual(self.dispatch(self.propose(), approval)["status"], "unknown")
        self.assertEqual(self.engine.get_status(T, {"session_id": self.sid})["status"], "paused")
        with self.assertRaises(ControlSessionError):
            self.engine.reset_session(T, {"session_id": self.sid})
        self.assertEqual(self.engine.reconcile_dispatch(T, {"session_id": self.sid})["status"], "unknown")
        self.effects.inspect_outcome = "applied"
        self.assertEqual(self.engine.reconcile_dispatch(T, {"session_id": self.sid})["status"], "applied")
        self.assertEqual(len(self.effects.commands), 1)
        self.assertEqual(self.engine.reset_session(T, {"session_id": self.sid})["status"], "initialized")

    def test_rejected_effect_is_not_recorded_as_applied(self):
        approval = self.authorise()
        self.effects.outcome = "rejected"
        out = self.dispatch(self.propose(), approval)
        self.assertEqual((out["status"], out["dispatched"]), ("rejected", False))
        self.assertFalse(self.engine.get_status(T, {"session_id": self.sid})["applied_input_known"])

    def test_restart_recovers_paused_and_never_replays(self):
        approval = self.authorise()
        self.effects.outcome = "raise"
        proposal = self.propose()
        self.dispatch(proposal, approval)
        restarted = self.make_engine()
        status = restarted.get_status(T, {"session_id": self.sid})
        self.assertEqual((status["status"], status["pending_dispatch"]), ("paused", "unknown"))
        with self.assertRaises(ControlSessionError):
            restarted.reset_session(T, {"session_id": self.sid})
        out = restarted.dispatch_proposal(T, {"session_id": self.sid, "proposal_id": proposal["proposal_id"], "approval_id": approval})
        self.assertEqual(out["status"], "blocked")
        self.assertEqual(len(self.effects.commands), 1)
        with self.assertRaises(ControlSessionError):
            restarted.get_status("t2", {"session_id": self.sid})

    def test_stored_snapshot_contains_no_telemetry_and_pins_the_configuration(self):
        self.propose()
        self.engine.pause_session(T, {"session_id": self.sid})
        snapshot = self.engine.memory.load(T, self.sid)
        self.assertFalse({"loop", "history", "outstanding", "approval"} & set(snapshot))
        changed = self.make_engine(timing__period_tolerance=0.2)
        with self.assertRaises(ControlRevisionError):
            changed.reset_session(T, {"session_id": self.sid})
        self.assertEqual(changed.reset_session(T, {"session_id": self.sid, "migrate": True})["status"], "initialized")

    def test_live_requires_enablement_and_every_trusted_dependency(self):
        for engine in (ControlEngine(memory_store=self.store, approvals=self.approvals, effects=self.effects, protection=self.protection),
                       ControlEngine(settings(live__enabled=True), effects=self.effects, protection=self.protection,
                                     approvals=self.approvals)):
            engine.register_system(T, {"system": self.PLANT})
            self.assertFalse(engine.live_ready)
            with self.assertRaises(ControlAuthorizationError):
                open_session(engine, self.PLANT, LQR1, mode="live")
        with self.assertRaises(ControlDependencyError):
            ControlEngine(effects=object())
        with self.assertRaises(ControlDependencyError):
            GatewayEffectPort(object(), None, operation="control.apply", principal="control")

    def test_advisory_sessions_cannot_dispatch(self):
        sid = open_session(self.engine, self.PLANT, LQR1)
        with self.assertRaises(ControlAuthorizationError):
            self.engine.dispatch_proposal(T, {"session_id": sid, "proposal_id": "p", "approval_id": "a"})


if __name__ == "__main__":
    unittest.main()

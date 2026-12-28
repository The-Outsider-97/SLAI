"""Prediction connected to Learning, Adaptive, Simulation and Control, using the real components.

Synthetic data establishes mechanics only.
"""
from __future__ import annotations

import importlib.util
import math
import random
import time
import unittest
import uuid

from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.control.modules.trajectory_tracking import ReferenceUnavailable, reference_from_forecast
from src.agents.control.utils.control_errors import ControlValidationError
from src.agents.prediction_agent import PredictionAgent
from tests.agents.control_fixtures import LQR1, SCALAR_STABLE, engine_with, observation, open_session
from tests.agents.prediction_fixtures import NOW, STEP, T, Clock, engine, outcome, request, series

TANK = {"target_id": "tank", "type": "state", "unit": "m"}
needs_torch = unittest.skipUnless(importlib.util.find_spec("torch"), "Learning and Adaptive need torch")


def prediction_agent(case: unittest.TestCase, memory: SharedMemory, clock: Clock, **config) -> PredictionAgent:
    agent = PredictionAgent(memory, None, config=config)
    case.addCleanup(agent.shutdown)
    agent._engine.clock = clock
    return agent


def ask(agent: PredictionAgent, operation: str, payload: dict) -> dict:
    out = agent.execute({"operation": operation, "payload": payload})
    assert out.get("ok"), out
    return out["data"]


def settle(agent: PredictionAgent, clock: Clock, result: dict, values: list[float]) -> None:
    clock.now += (len(values) + 1) * STEP
    for step, value in enumerate(values, 1):
        ask(agent, "submit_outcome", outcome(result, step, value))


class LearningHookupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory, self.clock = SharedMemory(), Clock()
        self.inbox = f"learning:signals:test-{uuid.uuid4().hex}"

    def agent(self, **config) -> PredictionAgent:
        return prediction_agent(self, self.memory, self.clock, learning_inbox_key=self.inbox, **config)

    def test_nothing_is_sent_unless_enabled(self):
        agent = self.agent()
        result = ask(agent, "predict", {**request(model="naive"), "tenant_id": T})
        clock_values = [13.0, 13.0, 13.0]
        self.clock.now += 4 * STEP
        for step, value in enumerate(clock_values, 1):
            ask(agent, "submit_outcome", {**outcome(result, step, value), "tenant_id": T})
        self.assertIsNone(self.memory.get(self.inbox))
        self.assertIsNone(self.memory.get(f"prediction:advisory:{T}:load"))

    @needs_torch
    def test_reconciled_error_reaches_the_real_learning_agent_once_and_is_not_a_reward(self):
        from src.agents.learning_agent import LearningAgent

        agent = self.agent(publish_learning_evidence=True, default_tenant_id=T)
        result = ask(agent, "predict", request(model="naive"))
        self.clock.now += 4 * STEP
        for step in (1, 2):
            ask(agent, "submit_outcome", outcome(result, step, 13.0))
        self.assertIsNone(self.memory.get(self.inbox), "partial reconciliation is not evidence yet")
        ask(agent, "submit_outcome", outcome(result, 3, 13.0))
        ask(agent, "submit_outcome", outcome(result, 3, 13.0))  # a duplicate adds nothing
        [signal] = self.memory.get(self.inbox)
        expected = sum(abs(13.0 - f["point"]) for f in result["forecasts"]) / 3
        self.assertAlmostEqual(signal["value"], expected)
        self.assertEqual((signal["metric"], signal["validated"], signal["strategy"] if "strategy" in signal else None),
                         ("forecast_absolute_error", False, None))

        learner = LearningAgent(self.memory, None, config={"signal_inbox_key": self.inbox})
        rewards = len(learner.performance_history)
        report = learner.perform_task({"mode": "ingest_pending"})
        self.assertEqual((report.get("processed"), report.get("errors")), (1, []), report)
        self.assertEqual(len(learner.performance_history), rewards)
        self.assertEqual(self.memory.get(self.inbox), [])

    @needs_torch
    def test_the_adaptive_and_prediction_writers_share_one_inbox(self):
        """Regression: Adaptive used SharedMemory.append, which replaced the list Learning reads."""
        from src.agents.adaptive_agent import AdaptiveAgent
        from src.agents.learning_agent import LearningAgent

        adaptive = AdaptiveAgent(self.memory, None, config={"learning_signal_inbox_key": self.inbox})
        for number in (1, 2):
            adaptive._enqueue_learning_signal({"signal_id": f"{self.inbox}:{number}", "source_agent": "adaptive",
                                               "kind": "outcome", "metric": "reward", "value": 1.0,
                                               "direction": "higher_better", "provenance": "execution"})
        agent = self.agent(publish_learning_evidence=True, default_tenant_id=T)
        settle(agent, self.clock, ask(agent, "predict", request(model="naive")), [13.0, 13.0, 13.0])
        self.assertEqual(len(self.memory.get(self.inbox)), 3)
        report = LearningAgent(self.memory, None, config={"signal_inbox_key": self.inbox}).perform_task({"mode": "ingest_pending"})
        self.assertEqual((report.get("processed"), report.get("errors")), (3, []), report)


@needs_torch
class AdaptiveHookupTests(unittest.TestCase):
    def setUp(self) -> None:
        from src.agents.adaptive_agent import AdaptiveAgent

        self.memory, self.clock = SharedMemory(), Clock(time.time())
        self.tenant = f"tenant-{uuid.uuid4().hex[:8]}"
        self.agent = prediction_agent(self, self.memory, self.clock, publish_advisory=True, default_tenant_id=self.tenant)
        self.adaptive = AdaptiveAgent(self.memory, None, config={
            "consume_prediction_advisory": True, "prediction_advisory_tenant": self.tenant,
            "prediction_advisory_targets": {"cooling": "load"}})
        self.adaptive.current_task_type, self.adaptive.current_goal = "cooling", None
        self.adaptive.skills = {0: object(), 1: object()}
        self.adaptive.policy_manager.select_skill = lambda state, explore=False: 0
        self.memory.set("learning:guidance:adaptive:cooling", {
            "preferred_strategy": "skill:1", "strategy_statistics": {"skill:1": {"count": 9, "mean": 1.0}}})

    def forecast(self, model: str = "naive") -> dict:
        data = series(80, end=self.clock.now)
        return ask(self.agent, "predict", request(data, model=model, steps=1))

    def select(self) -> int:
        self.adaptive._prepare_task_context({"type": "cooling", "context": {}})
        return self.adaptive._select_skill([0.0])

    def test_advisory_carries_reliability_not_values_and_degradation_withholds_guidance(self):
        self.assertEqual(self.select(), 1, "without an advisory learned guidance applies")
        self.forecast()
        advisory = self.memory.get(f"prediction:advisory:{self.tenant}:load")
        self.assertEqual((advisory["reliability"], advisory["outcomes"]), ("unknown", 0))
        self.assertNotIn("first_step", advisory)
        self.assertEqual(self.select(), 1)
        self.assertEqual(self.adaptive.current_task_context["prediction_advisory"]["forecast_current"], True)

        rng = random.Random(3)
        for index in range(80):  # accurate at first, then the process jumps
            result = self.forecast()
            last = result["forecasts"][0]["point"]
            settle(self.agent, self.clock, result, [last + rng.gauss(0.0, 0.05) if index < 40 else last + 8.0 + rng.gauss(0.0, 0.05)])
        advisory = self.memory.get(f"prediction:advisory:{self.tenant}:load")
        self.assertEqual(advisory["reliability"], "degraded", advisory)
        self.adaptive.prediction_advisory_max_age_seconds = 10 ** 9
        advisory["published_epoch"] = time.time()
        self.memory.set(f"prediction:advisory:{self.tenant}:load", advisory)
        self.assertEqual(self.select(), 0, "the policy's own choice stands")

    def test_stale_foreign_or_disabled_advisories_are_ignored(self):
        key = f"prediction:advisory:{self.tenant}:load"
        base = {"schema": "slai.prediction.advisory.v1", "tenant_id": self.tenant, "target_id": "load", "forecast_id": "fc",
                "reliability": "degraded", "published_epoch": time.time(), "valid_until_epoch": time.time() + 60}
        for broken in ({"published_epoch": time.time() - 10 ** 7}, {"tenant_id": "other"}, {"target_id": "other"},
                       {"schema": "nope"}, {"published_epoch": "soon"}):
            self.memory.set(key, {**base, **broken})
            self.assertEqual(self.select(), 1, broken)
        self.memory.set(key, base)
        self.assertEqual(self.select(), 0)
        self.adaptive.consume_prediction_advisory = False
        self.assertEqual(self.select(), 1)

    def test_an_outcome_for_an_old_forecast_does_not_replace_the_newer_advisory(self):
        old = self.forecast()
        self.clock.now += 5 * STEP
        new = self.forecast()
        ask(self.agent, "submit_outcome", outcome(old, 1, 12.0))
        advisory = self.memory.get(f"prediction:advisory:{self.tenant}:load")
        self.assertEqual((advisory["forecast_id"], advisory["outcomes"]), (new["forecast_id"], 1))


class SimulationHookupTests(unittest.TestCase):
    def setUp(self) -> None:
        from src.agents.simulation.simulation_models import CallableSimulationModel
        from src.agents.simulation_agent import SimulationAgent

        self.simulation = SimulationAgent(SharedMemory(), None)
        self.model_id = f"tank-{uuid.uuid4().hex[:8]}"
        self.simulation.register_model(CallableSimulationModel(
            lambda state, action, rng: [state[0] + action + rng.normal(0.0, 0.1)], model_id=self.model_id, stochastic=True))
        self.clock = Clock()
        self.engine = engine(self.clock)

    def ask(self, **parameters) -> dict:
        return self.engine.predict(T, {
            "target": TANK, "horizon": {"steps": 3, "step_seconds": STEP},
            "data": {"state": [1.0], "observed_at": NOW, "actions": [1.0, 1.0, -1.0]},
            "model": {"id": "simulation", "parameters": {"simulation_model_id": self.model_id, "samples": 400, "seed": 5, **parameters}}})

    def test_scenario_trajectory_from_a_registered_simulation_model(self):
        self.engine.bind_trusted_runtime(adapters={"simulation": self.simulation})
        result = self.ask()
        self.assertEqual((result["result_kind"], result["status"]), ("scenario_trajectory", "limited"), result)
        means = [f["mean"][0] for f in result["forecasts"]]
        for got, expected in zip(means, (2.0, 3.0, 2.0)):
            self.assertAlmostEqual(got, expected, delta=0.05)
        low, high = result["forecasts"][2]["intervals"][0]
        from statistics import NormalDist

        expected = 2 * NormalDist().inv_cdf(0.5 + result["coverage"] / 2) * 0.1 * math.sqrt(3)  # three independent shocks
        self.assertAlmostEqual(high - low, expected, delta=0.12 * expected)
        self.assertIn("scenario-conditioned", result["warnings"][0])
        self.assertEqual(self.ask()["forecasts"][0]["mean"], result["forecasts"][0]["mean"], "seeded, so repeatable")
        self.clock.now += 5 * STEP
        with self.assertRaisesRegex(Exception, "scenario-conditioned"):
            self.engine.submit_outcome(T, outcome(result, 1, 2.0))

    def test_a_deterministic_model_gives_a_single_path(self):
        from src.agents.simulation.simulation_models import CallableSimulationModel

        model_id = f"ramp-{uuid.uuid4().hex[:8]}"
        self.simulation.register_model(CallableSimulationModel(lambda state, action: [state[0] + action], model_id=model_id))
        self.engine.bind_trusted_runtime(adapters={"simulation": self.simulation})
        result = self.ask(simulation_model_id=model_id, samples=20)
        self.assertEqual([f["mean"] for f in result["forecasts"]], [[2.0], [3.0], [2.0]], result)

    def test_abstains_when_unbound_or_refused(self):
        self.assertEqual(self.ask()["abstention"]["reason"], "model_unavailable")
        self.engine.bind_trusted_runtime(adapters={"simulation": self.simulation})
        self.assertEqual(self.ask(simulation_model_id="never-registered")["abstention"]["reason"], "model_unavailable")


class ControlHookupTests(unittest.TestCase):
    def forecast(self) -> tuple[dict, object]:
        clock = Clock()
        predictor = engine(clock)
        rng = random.Random(2)
        data = [{"observed_at": NOW - (59 - i) * 0.1, "value": 1.0 + rng.gauss(0.0, 0.002)} for i in range(60)]
        result = predictor.predict(T, request(data, target={"target_id": "temp", "type": "continuous", "unit": "K"},
                                              steps=20, step=0.1, model="naive"))
        return predictor.get_prediction(T, {"forecast_id": result["forecast_id"]}), clock

    def test_control_hookup(self):
        with self.subTest("a forecast becomes a reference that control tracks"):
            view, _ = self.forecast()
            reference = reference_from_forecast(view, origin_time=0.0, initial=[1.0], units=["K"], frame="plant",
                                                kind="states")
            track = reference["trajectory"]
            self.assertEqual(len(track["times"]), 21)
            self.assertAlmostEqual(track["times"][-1], 2.0, places=4)
            plant = {**SCALAR_STABLE, "frame": "plant"}
            control = engine_with(plant)
            session = open_session(control, plant, LQR1)
            proposal = control.track_trajectory("t1", {"session_id": session, "observation": observation(1, [0.8]), "trajectory": track})
            self.assertEqual(proposal["status"], "proposed", proposal)
        with self.subTest("unusable mismatched or non value forecasts are refused"):
            view, clock = self.forecast()
            common = {"origin_time": 0.0, "initial": [1.0], "units": ["K"], "frame": "plant"}
            limited = {**view, "prediction": {**view["prediction"], "status": "limited"}}
            with self.assertRaisesRegex(ReferenceUnavailable, "status_not_accepted"):
                reference_from_forecast(limited, **common)
            with self.assertRaises(ControlValidationError):
                reference_from_forecast(view, **{**common, "units": ["W"]})
            with self.assertRaisesRegex(ReferenceUnavailable, "not_usable"):
                reference_from_forecast({**view, "usable": False}, **common)
            scenario = {**view, "prediction": {**view["prediction"], "result_kind": "scenario_trajectory"}}
            with self.assertRaisesRegex(ReferenceUnavailable, "not_a_value_trajectory"):
                reference_from_forecast(scenario, **common)


if __name__ == "__main__":
    unittest.main()

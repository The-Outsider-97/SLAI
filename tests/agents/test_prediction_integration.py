"""Prediction against the real Planning, Financial, memory, provenance, shared-memory and Governance components."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.agents.agent_factory import AgentFactory
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.financial.financial_intelligence import FinancialIntelligence
from src.agents.governance.agent_gate import AgentGate, install_gate
from src.agents.governance.processing_context import GovernanceDenied
from src.agents.planning.plan_success_predictor import PlanSuccessPredictor
from src.agents.prediction.prediction_engine import PredictionEngine
from src.agents.prediction.utils.prediction_errors import (ForecastNotFoundError, PredictionDependencyError,
                                                           PredictionPersistenceError,
                                                           PredictionValidationError)
from src.agents.prediction_agent import PredictionAgent, approve_calibration, bind_trusted_runtime
from src.agents.provenance.provenance_store import ProvenanceStore
from src.agents.provenance_agent import ProvenanceAgent
from src.agents.safety.secure_memory import SecureMemory
from tests.agents.prediction_fixtures import NOW, STEP, T, Clock, outcome, request, series
from tests.compliance._fixtures import GovernanceTestCase

PLAN = [{"id": "fetch", "name": "fetch", "duration": 30.0, "start_time": 0.0, "end_time": 30.0},
        {"id": "train", "name": "train", "duration": 120.0, "start_time": 30.0, "end_time": 150.0, "dependencies": ["fetch"]},
        {"id": "report", "name": "report", "duration": 10.0, "start_time": 150.0, "end_time": 160.0, "dependencies": ["train"]}]
OUTCOMES = {"target_id": "plan", "type": "categorical", "categories": ["success", "failure"]}


def plan_predictor(directory: str, **config) -> PlanSuccessPredictor:
    return PlanSuccessPredictor(config={"observation_log": str(Path(directory) / "observations.jsonl"),
                                        "record_observations": False, **config})


def plan_request() -> dict:
    return {"target": OUTCOMES, "horizon": {"steps": 1, "step_seconds": 3600}, "data": {"plan": PLAN},
            "model": {"id": "plan_success"}}


class PlanningAdapterTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def predict(self, predictor):
        engine = PredictionEngine()
        engine.bind_trusted_runtime(adapters={"plan_success": predictor})
        return engine.predict(T, plan_request())

    def test_shadow_mode_reports_planning_probabilities_as_provisional(self):
        owner = plan_predictor(self.directory, mode="shadow")
        direct = owner.predict_plan(PLAN, plan_id="p1")
        result = self.predict(owner)
        self.assertEqual(result["status"], "limited", result)
        self.assertAlmostEqual(result["forecasts"][0]["probabilities"]["success"], direct["success_probability"])
        self.assertEqual(result["model"]["artifact_digest"], direct["model_sha256"])
        self.assertTrue(any("shadow mode" in w for w in result["warnings"]))
        self.assertEqual(result["diagnostics"]["owner"], "planning")

    def test_collect_disabled_and_missing_model_abstain_like_planning(self):
        for config in ({"mode": "collect"}, {"enabled": False}, {"model_path": str(Path(self.directory) / "none.json")}):
            result = self.predict(plan_predictor(self.directory, **config))
            self.assertEqual((result["status"], result["abstention"]["reason"]), ("abstained", "model_unavailable"), config)
        self.assertEqual(PredictionEngine().predict(T, plan_request())["abstention"]["reason"], "model_unavailable")

    def test_outcome_of_a_plan_forecast_reconciles(self):
        clock = Clock()
        engine = PredictionEngine(clock=clock)
        engine.bind_trusted_runtime(adapters={"plan_success": plan_predictor(self.directory, mode="shadow")})
        result = engine.predict(T, plan_request())
        clock.now += 600
        out = engine.submit_outcome(T, {"forecast_id": result["forecast_id"], "target_id": "plan", "observed_at": clock.now,
                                        "category": "success"})
        self.assertEqual(out["state"], "reconciled")


class FinancialAdapterTests(unittest.TestCase):
    def test_values_stay_exactly_financials_decimals(self):
        day = 86_400.0
        service = FinancialIntelligence()
        engine = PredictionEngine(clock=Clock())
        engine.bind_trusted_runtime(adapters={"financial": service})
        base = datetime.fromtimestamp(NOW, tz=timezone.utc)
        rows = [{"observed_at": (base - timedelta(days=9 - i)).isoformat(), "value": f"{100 + i}.10", "source_id": "ledger",
                 "retrieved_at": (base - timedelta(days=9 - i)).isoformat()} for i in range(10)]
        body = {"target": {"target_id": "price", "type": "continuous", "unit": "EUR"}, "horizon": {"steps": 2, "step_seconds": day},
                "model": {"id": "financial", "method": "drift"},
                "data": {"instrument_id": "ABC", "field_name": "close", "observations": rows, "currency": "EUR"}}
        result = engine.predict(T, body)
        self.assertEqual(result["status"], "limited", result)
        self.assertEqual([f["exact"] for f in result["forecasts"]], ["110.10", "111.10"])
        self.assertNotIn("interval", result["forecasts"][0])
        self.assertEqual(result["diagnostics"]["source_ids"], ["ledger"])
        rows[0]["value"] = 100.1
        with self.assertRaisesRegex(PredictionValidationError, "decimal strings"):
            engine.predict(T, body)


class PersistenceAndProvenanceTests(unittest.TestCase):
    def test_records_survive_a_restart_in_protected_memory_and_stay_tenant_scoped(self):
        store = SecureMemory(namespace=f"prediction-int-{id(self)}")
        clock = Clock()
        first = PredictionEngine(memory_store=store, clock=clock)
        result = first.predict(T, request(model="naive"))
        restarted = PredictionEngine(memory_store=store, clock=clock)
        view = restarted.get_prediction(T, {"forecast_id": result["forecast_id"]})
        self.assertEqual(view["prediction"]["forecasts"], result["forecasts"])
        with self.assertRaises(ForecastNotFoundError):
            restarted.get_prediction("tenant-b", {"forecast_id": result["forecast_id"]})
        clock.now += 5 * STEP
        self.assertEqual(restarted.submit_outcome(T, outcome(result, 1, 14.0))["state"], "partially_reconciled")
        third = PredictionEngine(memory_store=store, clock=clock)
        self.assertEqual(third.get_prediction(T, {"forecast_id": result["forecast_id"]})["outcomes"]["1"]["value"], 14.0)
        self.assertEqual(third.submit_outcome(T, outcome(result, 1, 14.0))["result"], "duplicate")
        third.delete_prediction(T, {"forecast_id": result["forecast_id"]})
        with self.assertRaises(ForecastNotFoundError):
            PredictionEngine(memory_store=store).get_prediction(T, {"forecast_id": result["forecast_id"]})

    def test_persistence_and_provenance(self):
        with self.subTest("the input series is not persisted"):
            store = SecureMemory(namespace=f"prediction-input-{id(self)}")
            engine = PredictionEngine(memory_store=store, clock=Clock())
            data = series()
            data[10]["value"] = 13.579111
            result = engine.predict(T, request(data, model="naive"))
            record = engine.memory.load(T, result["forecast_id"])
            self.assertNotIn("13.579111", repr(record))
        with self.subTest("a failing store is reported not swallowed"):
            class Failing(SecureMemory):
                def add(self, *args, **kwargs):
                    raise OSError("disk full")

            engine = PredictionEngine(memory_store=Failing(namespace=f"prediction-fail-{id(self)}"), clock=Clock())
            with self.assertRaises(PredictionPersistenceError):
                engine.predict(T, request(model="naive"))
            self.assertEqual(len(engine.memory), 0)
            with self.assertRaises(PredictionDependencyError):
                PredictionEngine(memory_store=object())

    def test_events_are_recorded_by_the_real_provenance_agent(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        provenance = ProvenanceAgent(SharedMemory(), None, {})
        provenance.provenance_store = ProvenanceStore(Path(directory.name) / "store.json")
        recorded = []
        real = provenance.record_event
        provenance.record_event = lambda event: recorded.append(real(event)) or recorded[-1]
        clock = Clock()
        engine = PredictionEngine(provenance=provenance, clock=clock)
        result = engine.predict(T, request(model="naive"))
        clock.now += 5 * STEP
        engine.submit_outcome(T, outcome(result, 1, 13.0))
        engine.delete_prediction(T, {"forecast_id": result["forecast_id"]})
        self.assertEqual([item["label"] for item in recorded], ["forecast_issued", "outcome_recorded", "forecast_deleted"])
        stored = provenance.provenance_store.get_entity(recorded[0]["entity_id"])
        self.assertEqual(stored["metadata"]["input_digest"], result["input"]["digest"])
        self.assertNotIn("13.0", str(stored["metadata"]))


class AgentRuntimeTests(unittest.TestCase):
    def test_factory_built_agent_round_trip_through_execute_and_shared_memory(self):
        memory = SharedMemory()
        events = []
        memory.subscribe("prediction.events", events.append)
        agent = AgentFactory().create("prediction_agent", memory)
        self.addCleanup(agent.shutdown)
        bind_trusted_runtime(agent, memory_store=SecureMemory(namespace=f"prediction-agent-{id(self)}"))
        import time

        data = series(80, end=time.time())
        data[-1]["value"] = 14.2424242
        out = agent.execute({"operation": "predict", "payload": request(data, model="naive")})
        self.assertTrue(out["ok"], out)
        forecast_id = out["data"]["forecast_id"]
        published = memory.get(f"prediction_agent.forecast:{forecast_id}")
        self.assertEqual(set(published), {"forecast_id", "operation", "status", "config_revision", "timestamp"})
        self.assertNotIn("14.2424242", str(published) + str(memory.get("prediction_agent.latest")) + str(events))
        self.assertEqual(agent.get_prediction(forecast_id=forecast_id)["data"]["state"], "pending")
        self.assertEqual(agent.get_prediction(forecast_id=forecast_id, tenant_id="other")["status"], "failed")

    def test_a_request_cannot_name_another_tenant_than_its_governance_context(self):
        agent = PredictionAgent(SharedMemory(), None)
        self.addCleanup(agent.shutdown)
        context = {"tenant_id": "tenant-a", "operation": "access", "purpose": "forecasting"}
        task = {"operation": "get_predictive_health", "payload": {"tenant_id": "tenant-b"}, "governance_context": context}
        out = agent.execute(task)
        self.assertEqual((out["status"], out["error_type"]), ("failed", "PredictionAuthorizationError"), out)

    def test_calibration_approval_is_a_host_function_not_an_agent_operation(self):
        agent = PredictionAgent(SharedMemory(), None)
        self.addCleanup(agent.shutdown)
        self.assertFalse(hasattr(agent, "approve_calibration"))
        self.assertEqual(agent.execute({"operation": "approve_calibration", "payload": {}})["status"], "failed")
        import time

        data = series(100, end=time.time())
        created = agent.calibrate(**request(data, model="naive", steps=2))["data"]
        self.assertEqual(created["status"], "candidate")
        approved = approve_calibration(agent, "default", created["calibration"]["artifact_id"], "reviewer-1")
        self.assertEqual(approved["approved_by"], "reviewer-1")


class GovernanceGateTests(GovernanceTestCase):
    def test_an_enforcing_gate_stops_direct_and_delegated_calls_before_prediction_runs(self):
        agent = PredictionAgent(SharedMemory(), None)
        self.addCleanup(agent.shutdown)
        install_gate(AgentGate(self.core, mode="enforce", classify_default_inputs=False, internal_service_identity=False))
        self.addCleanup(install_gate, None)
        calls = (lambda: agent.predict(**request(model="naive")),
                 lambda: agent.execute({"operation": "predict", "payload": request(model="naive")}),
                 lambda: agent.submit_outcome(forecast_id="f", target_id="t"),
                 lambda: agent.get_prediction(forecast_id="f"),
                 lambda: agent.delete_prediction(forecast_id="f"))
        for call in calls:
            with self.assertRaises(GovernanceDenied):
                call()
        self.assertEqual(agent.metrics_snapshot()["requests_total"], 0)


if __name__ == "__main__":
    unittest.main()

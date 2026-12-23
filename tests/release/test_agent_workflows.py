"""Checklist 03.12: complete flows across real agents, one trace per job, and effects that are checked, not assumed."""
from __future__ import annotations

import time

import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.base.modules import task_envelope as te
from src.agents.base_agent import BaseAgent

FACT = "The Amsterdam pump station moves 40 cubic metres of water per second."


class DeskAgent(BaseAgent):
    """The caller in these flows: it only sends work to other agents, through the Orchestrator."""

    def __init__(self, factory, steps):
        super().__init__(shared_memory=factory.shared_memory if hasattr(factory, "shared_memory") else None, agent_factory=factory)
        self.orchestrator, self.steps = factory.create("orchestrator"), steps

    def ask(self, specialty, request, action="execute"):
        params = {"input_data": request} if action == "execute" else request
        return self.orchestrator.execute({"task_type": "delegate", "specialty": specialty, "action": action, "params": params})

    def perform_task(self, task_data):
        return self.steps(self, task_data)


@pytest.fixture
def factory(monkeypatch):
    monkeypatch.setenv("SLAI_MODEL_SOURCE", "local")
    monkeypatch.setenv("SLAI_MODEL_OFFLINE", "1")
    factory = AgentFactory()
    missing = [name for name, entry in factory.capability_matrix().items() if entry["availability"].startswith("unavailable")]
    if missing:
        pytest.skip(f"not every agent can start here: {missing}")
    yield factory
    factory.shutdown()


def run(factory, steps, job, **request):
    desk = DeskAgent(factory, steps)
    result = desk.execute({**request, "task_envelope": te.new_envelope("desk", "execute", caller="tester", correlation_id=job,
                                                                        deadline_at=time.time() + 120)})
    return result, te.task_trace(job)


def assert_one_job(trace, agents):
    """Every task belongs to the job, hangs under another task of it, and ended in a stated way."""
    ids = {record["task_id"] for record in trace}
    roots = [record for record in trace if record["parent_task_id"] is None]
    assert len(roots) == 1 and roots[0]["agent"] == "desk" and roots[0]["state"] == "completed"
    assert all(record["parent_task_id"] in ids for record in trace if record is not roots[0])
    assert agents <= {record["agent"] for record in trace}
    assert all(record["state"] in te.STATES[1:] and record["duration_ms"] is not None for record in trace)


def test_read_store_find_record_and_verify(factory, tmp_path):
    from src.agents.verification_agent import Invariant, Transition, TransitionSystem

    note = tmp_path / "note.txt"
    note.write_text(FACT, encoding="utf-8")

    def steps(desk, task):
        parsed = desk.ask("reader", {"operation": "parse", "files": str(note), "include_documents": True})
        (document,) = parsed["payload"]["documents"]
        text = document["content_preview"].strip()
        refused = desk.ask("knowledge", {"text": text, "doc_id": "note", "metadata": {"type": "note"}}, action="add_document")
        assert refused["status"] == "error" and refused["retryable"] is False, "unclassified text must not enter the public index"
        desk.ask("knowledge", {"text": text, "doc_id": "note", "metadata": {"type": "note", "visibility": "public"}}, action="add_document")
        found = desk.ask("knowledge", {"query": "pump station water", "k": 1}, action="retrieve")
        for artifact in ("document:note", "answer:1"):
            desk.ask("provenance", {"operation": "record_event", "payload": {
                "event_type": "artifact", "payload": {"artifact_id": artifact, "artifact_type": artifact.split(":")[0]}}})
        desk.ask("provenance", {"operation": "record_event", "payload": {
            "event_type": "derivation", "payload": {"artifact_id": "answer:1", "parent_artifact_id": "document:note"}}})
        ancestors = desk.ask("provenance", {"operation": "get_ancestors", "payload": {"artifact_id": "answer:1"}})
        proof = desk.ask("verification", {
            "request_id": "steps", "operation": "invariant",
            "artifact": TransitionSystem(states=(0, 1, 2), initial_states=(0,), transitions=(Transition(0, 1, "read"), Transition(1, 2, "answer"))),
            "formal_property": Invariant("bounded", lambda state: 0 <= state <= 2)})
        return {"status": "success", "found": found, "ancestors": ancestors, "proof": proof["verification_status"]}

    result, trace = run(factory, steps, "job-read")
    assert result["status"] == "success", result
    assert FACT in str(result["found"]) and "document:note" in str(result["ancestors"]) and result["proof"] == "verified"
    assert_one_job(trace, {"orchestrator", "reader", "knowledge", "provenance", "verification"})


def test_simulate_forecast_learn_from_the_outcome_and_adapt(factory):
    """Simulation makes the data, Prediction forecasts it, the outcome reaches Learning, and Adaptive sees how reliable it was."""
    from src.agents.prediction_agent import PredictionAgent
    from src.agents.simulation.simulation_models import CallableSimulationModel

    memory = factory.create("orchestrator").shared_memory  # the agents that the Orchestrator reaches
    prediction = factory.create("prediction", memory)
    assert isinstance(prediction, PredictionAgent)
    prediction.publish_learning_evidence = prediction.publish_advisory = True
    learning = factory.create("learning", memory)
    learning.shared_memory.set(learning.signal_inbox_key, [])
    model = CallableSimulationModel(lambda state, action, rng: 0.8 * state + action + rng.normal(0, 0.1), model_id="tank", stochastic=True)
    step = 60.0

    def steps(desk, task):
        run_ = desk.ask("simulation", {"operation": "rollout", "model": model, "simulation": {
            "initial_state": 10.0, "actions": [2.0] * 61, "seed": 3, "mode": "stochastic"}})
        series = [float(item["state"]) for item in run_["trajectory"]["steps"]][1:]
        origin = time.time() - step
        forecast = desk.ask("prediction", {"operation": "predict", "payload": {
            "target": {"target_id": "tank-level", "type": "continuous", "unit": "m"}, "horizon": {"steps": 1, "step_seconds": step},
            "as_of": origin, "data": {"observations": [{"observed_at": origin - (59 - i) * step, "value": v} for i, v in enumerate(series[:60])]}}})["data"]
        outcome = desk.ask("prediction", {"operation": "submit_outcome", "payload": {
            "forecast_id": forecast["forecast_id"], "target_id": "tank-level", "observed_at": origin + step, "value": series[60]}})["data"]
        learned = desk.ask("learning", {"mode": "ingest_pending"})
        return {"status": "success", "forecast": forecast, "actual": series[60], "outcome": outcome, "learned": learned}

    result, trace = run(factory, steps, "job-learn")
    assert result["status"] == "success", result
    low, high = result["forecast"]["forecasts"][0]["interval"]
    assert high - low < 2.0 and abs(result["forecast"]["forecasts"][0]["point"] - result["actual"]) < 1.0
    assert result["outcome"]["state"] == "reconciled"
    assert result["learned"]["processed"] == 1 and not result["learned"]["errors"]
    evidence = [s for s in learning.learning_factory.signal_history if s.get("metric") == "forecast_absolute_error"]
    assert evidence and evidence[-1]["value"] == pytest.approx(abs(result["forecast"]["forecasts"][0]["point"] - result["actual"]))
    advisory = prediction.shared_memory.get("prediction:advisory:default:tank-level")
    assert advisory["outcomes"] == 1 and advisory["reliability"] == "insufficient_outcomes"
    assert_one_job(trace, {"simulation", "prediction", "learning"})


def test_a_failing_step_is_not_reported_as_success_anywhere(factory, tmp_path):
    def steps(desk, task):
        return desk.ask("reader", {"operation": "parse", "files": str(tmp_path / "missing.txt")})

    result, trace = run(factory, steps, "job-fail")
    assert result["status"] not in ("ok", "success", "completed")
    assert trace[-1]["agent"] == "desk" and trace[-1]["state"] == "failed"


def test_cancelling_a_job_stops_training_and_keeps_the_policy_in_use(factory):
    import threading

    from src.agents.learning.promotion import export_learner, version

    learning = factory.create("learning")
    before = {name: version(export_learner(name, learning.agents[name])) for name in learning.task_ids}
    sent, ended = te.new_envelope("learning", "train", caller="tester"), []

    def train():
        try:
            learning.execute({"mode": "train", "episodes": 10_000, "task_envelope": sent})
        except te.TaskCancelled:
            ended.append("cancelled")

    thread = threading.Thread(target=train)
    thread.start()
    time.sleep(3)
    assert te.cancel_task(sent["task_id"], "not needed")
    thread.join(60)
    assert ended == ["cancelled"]
    assert {name: version(export_learner(name, learning.agents[name])) for name in learning.task_ids} == before

"""Governance records by default and blocks only what is an established violation; Safety never allows on missing evidence."""
from __future__ import annotations

import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.base_agent import BaseAgent
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.governance.agent_gate import SEVERE, AgentGate, install_gate, is_severe
from src.agents.governance.core import GovernanceCore
from src.agents.governance.processing_context import Decision, GovernanceDenied, ProcessingDecision, RuleResult


class Worker(BaseAgent):
    runs = 0

    def perform_task(self, task_data):
        Worker.runs += 1
        return {"status": "success"}


@pytest.fixture(params=[None, b"k" * 40], ids=["no key", "key"])
def core(request, tmp_path):
    core = GovernanceCore(tmp_path, master_key=request.param)
    yield core
    core.close()


@pytest.fixture
def worker():
    Worker.runs = 0
    return Worker(shared_memory=SharedMemory(), agent_factory=None)


def test_ordinary_work_is_recorded_and_runs(core, worker):
    gate = AgentGate(core)
    install_gate(gate)
    assert worker.execute({"text": "Summarise the meeting"})["status"] == "success"
    assert gate.status()["stats"]["would_block"] == 1 and gate.status()["stats"]["blocked"] == 0
    assert gate.status()["blocks_severe"] is True and gate.status()["enforcing"] is False


def _halt(core):
    """Activate the stop the way the store holds it; who may do so is covered by tests/compliance/test_human_oversight.py."""
    core.oversight._db.execute("INSERT INTO emergency(scope, active, actor, reason, at) VALUES ('global', 1, 'officer', 'test', 0)")


def test_an_emergency_stop_stops_agents_in_recording_mode(core, worker):
    gate = AgentGate(core)
    install_gate(gate)
    _halt(core)
    with pytest.raises(GovernanceDenied):
        worker.execute({"text": "Summarise the meeting"})
    assert Worker.runs == 0
    assert gate.status()["stats"]["blocked_severe"] == 1


def test_severe_blocking_can_be_switched_off_and_says_so(core, worker):
    gate = AgentGate(core, block_severe=False)
    install_gate(gate)
    _halt(core)
    assert worker.execute({"text": "x"})["status"] == "success"
    assert gate.status()["blocks_severe"] is False


def _decision(rule, outcome, reason):
    return ProcessingDecision("r", outcome, (RuleResult(rule, outcome, reason),), "v", "f", 0.0)


@pytest.mark.parametrize("rule", sorted(SEVERE))
def test_each_severe_rule_blocks_only_on_a_block_outcome(rule):
    reason = (SEVERE[rule] or ("any",))[0]
    assert is_severe(_decision(rule, Decision.BLOCK, reason))
    assert not is_severe(_decision(rule, Decision.QUARANTINE, reason))


@pytest.mark.parametrize("rule, reason", [
    ("GOV-ID-01", "identity_missing_forged_expired_or_unverifiable"), ("GOV-CAP-13", "data_class_exceeds_capability_scope"),
    ("GOV-LAW-04", "no_registered_processing_activity"), ("GOV-GATE-LRN-01", "learning requires a tenant"),
])
def test_missing_setup_is_not_severe(rule, reason):
    assert not is_severe(_decision(rule, Decision.BLOCK, reason))


def test_safety_asks_for_review_when_a_required_model_is_missing(monkeypatch):
    monkeypatch.setenv("SLAI_MODEL_SOURCE", "local")
    monkeypatch.setenv("SLAI_MODEL_OFFLINE", "1")
    factory = AgentFactory()
    try:
        if factory.capability_matrix()["safety"]["availability"].startswith("unavailable"):
            pytest.skip("safety packages are not installed")
        agent = factory.create("safety")
        required = next(name for name in ("safety_guard", "cyber_safety") if agent._component_required(name))
        assert agent._decision_from_risk(0.0, degraded_components=[]) == "allow"
        assert agent._decision_from_risk(0.0, degraded_components=[required]) == "review"
        assert agent._decision_from_risk(0.0, degraded_components=["secure_hacker"]) == "allow"
    finally:
        factory.shutdown()

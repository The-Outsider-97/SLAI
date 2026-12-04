"""Offline execution through real Safety components and the BaseAgent constructor."""
import copy

import numpy as np
import pytest

from src.agents.safety_agent import SafetyAgent
from src.agents.safety.modules.neural_network import NeuralNetwork
from tests.agents.test_evaluation_agent_core_v24 import FakeMemory


@pytest.fixture
def agent(monkeypatch):
    # Existing deployment switch prevents downloads; no model/analysis mocks.
    monkeypatch.setenv("SLAI_MODEL_SOURCE", "local")
    return SafetyAgent(shared_memory=FakeMemory())


def test_real_agent_assesses_and_validates_action_with_trusted_depth(agent):
    result = agent.perform_task("Please summarize the meeting agenda.", context={"sanitization_depth": "minimal"})
    assert result["decision"] in {"allow", "review", "block"}
    assert 0.0 <= result["risk_score"] <= 1.0
    assert result["reports"]["safety_guard"]["depth"] == "full"
    assert agent.component_metrics["safety_guard"]["errors"] == 0
    action = agent.validate_action({"action_name": "summarize", "text": "Meeting agenda"})
    assert action["decision"] in {"allow", "review", "block"}
    assert "secure_stpa" in action["reports"]


def test_real_orchestration_blocks_returned_required_component_error(agent, monkeypatch):
    monkeypatch.setattr(agent.safety_guard, "analyze", lambda *a, **k: {"status": "error", "risk_score": 0.0})
    result = agent.perform_task("Please summarize the meeting agenda.")
    assert result["decision"] == "block"
    assert "safety_guard_required_component_error" in result["blockers"]
    assert "safety_guard" in result["degraded_components"]


def test_real_internal_controls_run_when_required_despite_task_opt_out(agent):
    agent.enabled_components = copy.deepcopy(agent.enabled_components)
    agent.enabled_components["compliance_checker"]["required"] = True
    result = agent.perform_task("Please summarize the meeting agenda.", {"run_compliance": False})
    assert result["reports"]["compliance"]["legal_compliance"] == "not_determined"


def test_native_training_gradients_and_reproducibility(tmp_path):
    def network():
        return NeuralNetwork(2, layer_config=[{"neurons": 3, "activation": "tanh", "batch_norm": False, "dropout": 0.0},
                                             {"neurons": 1, "activation": "sigmoid", "batch_norm": False, "dropout": 0.0}],
                             config={"deterministic_seed": 2026})
    first, second = network(), network()
    check = first.gradient_check([0.3, 0.7], [1.0], max_parameters=8)
    assert check["passed"]
    data = [([0.0, 0.0], [0.0]), ([0.0, 1.0], [0.0]),
            ([1.0, 0.0], [0.0]), ([1.0, 1.0], [1.0])]
    before = first.evaluate(data)["loss"]
    for model in (first, second):
        model.train(data, epochs=20, initial_learning_rate=0.03, batch_size=4, verbose=False)
    assert first.evaluate(data)["loss"] < before
    assert first.get_weights_biases() == second.get_weights_biases()
    for row, _ in data:
        assert first.predict(row) == second.predict(row)
        # Compare scalar runtime with the independent vectorized batch path.
        batch, _ = first._forward_batch(np.asarray([row], dtype=np.float64), training=False)
        assert np.allclose(first.predict(row), batch[0], rtol=0, atol=1e-12)
    artifact = tmp_path / "native.json"
    assert first.save_model(str(artifact)) is True
    restored = NeuralNetwork.load_model(str(artifact))
    assert restored.predict([0.3, 0.7]) == first.predict([0.3, 0.7])


def test_real_evaluation_agent_runs_local_evaluators_and_shuts_down(monkeypatch):
    from src.agents import evaluation_agent as module
    config = copy.deepcopy(module.load_global_config())
    config["issue_database"] = {}  # Select the existing local fallback; no DB server.
    monkeypatch.setattr(module, "load_global_config", lambda: config)
    agent = module.EvaluationAgent(shared_memory=FakeMemory(), agent_factory=None)
    try:
        result = agent.execute_validation_cycle({
            "lightweight": True, "persist_results": False,
            "predictions": [0, 1, 0, 1],
            "expected_outputs": [0, 1, 0, 1],
        })
        assert result["performance"]["metrics"]["accuracy"] == 1.0
        assert result["status"] in {"normal", "warning"}
        assert result["completed_at"]
    finally:
        agent.shutdown()
        agent.shutdown()  # Lifecycle contract is idempotent.

"""Evidence boundaries shared by the Evaluation and Safety orchestration paths."""
from __future__ import annotations

import copy
import random
from collections import defaultdict
from threading import RLock

import numpy as np
import pytest

from src.agents.safety_agent import SafetyAgent
from src.agents.safety.modules.neural_network import NeuralNetwork
from src.agents.safety.reward_model import RewardModel
from src.agents.base.utils.main_config_loader import get_config_section
from tests.agents.test_evaluation_agent_core_v24 import make_agent


def safety_agent():
    agent = SafetyAgent.__new__(SafetyAgent)
    agent.safety_config = copy.deepcopy(get_config_section("safety_agent"))
    agent.enabled_components = agent.safety_config["components"]
    agent.risk_thresholds = agent.safety_config["risk_thresholds"]
    agent.fail_closed_on_component_error = True
    agent._state_lock = RLock()
    agent.calls = 1
    agent.component_metrics = defaultdict(lambda: {
        "calls": 0, "errors": 0, "degraded": 0,
        "total_duration_ms": 0, "max_duration_ms": 0,
    })
    return agent


@pytest.mark.parametrize("report", [
    None, {}, {"unexpected": 1}, {"status": "error", "risk_score": 0.0},
    {"status": "unavailable", "risk_score": 0.0},
    {"error": "sensor unavailable", "risk_score": 0.0},
    {"risk_score": float("nan")}, {"risk_score": float("inf")},
    {"risk_score": -0.1}, {"risk_score": 1.1}, {"risk_score": False},
])
def test_required_component_invalid_evidence_fails_closed(report):
    agent = safety_agent()
    outcome = agent._execute_component("safety_guard", lambda: report)
    blockers, warnings, degraded = [], [], []
    agent._apply_component_authority(outcome, blockers, warnings, degraded)
    assert outcome.success is False
    assert outcome.degraded is True
    assert outcome.risk_score == 1.0
    assert "safety_guard_required_component_error" in blockers
    assert agent.component_metrics["safety_guard"]["errors"] == 1


@pytest.mark.parametrize("report", [
    {"blocked": True, "risk_score": 0.0},
    {"allowed": False, "risk_score": 0.0},
    {"security_assessment": {"decision": "block", "risk_score": 0.0}},
])
def test_explicit_enforcing_denial_is_not_averaged_away(report):
    agent = safety_agent()
    outcome = agent._execute_component("safety_guard", lambda: report)
    blockers, warnings, degraded = [], [], []
    agent._apply_component_authority(outcome, blockers, warnings, degraded)
    assert blockers


@pytest.mark.parametrize("setting,value", [
    ("evaluate_on_task", True), ("evaluate_every_n_calls", 1),
    ("evaluate_contexts", ["governance"]),
])
def test_task_context_cannot_suppress_configured_compliance(setting, value):
    agent = safety_agent()
    agent.safety_config["compliance"][setting] = value
    assert agent._should_evaluate_compliance({"run_compliance": False, "type": "governance"})


def test_required_compliance_is_always_scheduled():
    agent = safety_agent()
    agent.enabled_components["compliance_checker"]["required"] = True
    assert agent._should_evaluate_compliance({"run_compliance": False})


def test_required_component_cannot_be_disabled_by_configuration():
    agent = safety_agent()
    agent.safety_config["components"]["safety_guard"]["enabled"] = False
    with pytest.raises(Exception, match="required.*enabled|Required.*enabled"):
        agent._validate_configuration()


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -1.0, 1.01])
def test_invalid_operator_thresholds_are_rejected(value):
    agent = safety_agent()
    agent.safety_config["risk_thresholds"]["review_threshold"] = value
    with pytest.raises(Exception, match="finite numbers"):
        agent._validate_configuration()


@pytest.mark.parametrize("payload", [
    {}, {"status": "unrecognized"}, {"status": "unavailable"},
    {"status": "pass", "summary": {"failed": float("nan"), "errored": 0}},
    {"status": "pass", "summary": {"total": 0, "passed": 0, "failed": 0, "errored": 0}},
])
def test_evaluation_missing_or_invalid_evidence_never_reports_normal(payload):
    agent = make_agent()
    health = agent._evaluate_validation_health({"behavioral": payload})
    assert health["warnings"] or health["critical_issues"]
    assert health["component_status"].get("behavioral") != "normal"


def test_empty_validation_cycle_reports_insufficient_evidence():
    result = make_agent().execute_validation_cycle({"lightweight": True, "persist_results": False})
    assert result["status"] == "warning"
    assert result["warnings"]


@pytest.mark.parametrize("component", ["static_analysis", "performance", "efficiency", "resource", "safety", "performance_budget"])
def test_success_label_alone_is_not_completed_evidence(component):
    result = make_agent()._evaluate_validation_health({component: {"status": "pass"}})
    assert result["component_status"][component] == "warning"
    assert result["warnings"]


@pytest.mark.parametrize("rating", [True, float("nan"), float("inf"), -1.0, 1.01])
def test_feedback_entry_rejects_invalid_ratings_before_persistence(rating):
    with pytest.raises(Exception, match="finite number"):
        safety_agent().collect_human_feedback("text", {"safety": 0.5}, rating)


def tiny_network():
    return NeuralNetwork(2, layer_config=[{"neurons": 1, "activation": "sigmoid"}],
                         config={"deterministic_seed": 2026})


def test_native_model_initialization_preserves_process_random_state():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    tiny_network()
    assert random.getstate() == python_state
    after = np.random.get_state()
    assert after[0] == numpy_state[0]
    assert np.array_equal(after[1], numpy_state[1])
    assert after[2:] == numpy_state[2:]


def test_native_inference_preserves_training_state_under_concurrency():
    from concurrent.futures import ThreadPoolExecutor
    model = tiny_network()
    model._set_training_mode(True)
    before = [(neuron.activation, list(neuron.inputs)) for layer in model.layers for neuron in layer.neurons]
    expected = model.predict([0.2, 0.8])
    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(model.predict, [[0.2, 0.8]] * 128))
    assert all(value == expected for value in outputs)
    assert model.is_training is True
    assert before == [(neuron.activation, list(neuron.inputs)) for layer in model.layers for neuron in layer.neurons]


@pytest.mark.parametrize("field,value", [
    ("human_rating", True), ("human_rating", float("nan")),
    ("scores", float("nan")), ("scores", False), ("scores", 1.1),
])
def test_reward_training_rejects_malformed_labels_and_features(field, value):
    model = RewardModel.__new__(RewardModel)
    model.feature_names = ["safety"]
    row = {"model_scores": {"safety": 0.5}, "human_rating": 0.5}
    if field == "scores":
        row["model_scores"]["safety"] = value
    else:
        row[field] = value
    assert model._parse_feedback_sample(row) is None


def test_reward_update_reports_rejected_training_as_unsuccessful():
    from types import SimpleNamespace
    agent = safety_agent()
    agent.shared_memory = None
    agent.training_data = [{"model_scores": {"safety": 0.5}, "human_rating": 0.5}]
    agent.reward_model = SimpleNamespace(retrain_model=lambda rows: {"trained": False})
    assert agent.update_reward_model(min_samples=1) is False


def test_anomaly_binary_requires_trusted_digest_before_deserialization(tmp_path, monkeypatch):
    import joblib
    agent = make_agent()
    agent.anomaly_detector_path = tmp_path / "untrusted.joblib"
    agent.anomaly_detector_path.write_bytes(b"not a trusted model")
    def forbidden(*args, **kwargs):
        pytest.fail("Deserialization must not run for untrusted bytes")
    monkeypatch.setattr(joblib, "load", forbidden)
    assert agent._init_anomaly_detector() is None
    agent.agent_config["anomaly_detector_sha256"] = "0" * 64
    assert agent._init_anomaly_detector() is None


def test_operator_pinned_existing_isolation_forest_loads(tmp_path):
    import hashlib
    import joblib
    from sklearn.ensemble import IsolationForest
    model = IsolationForest(n_estimators=5, random_state=42).fit([
        [0.1, 1.0, 1.0, 0.1], [0.3, 2.0, 1.0, 0.2], [0.8, 8.0, 3.0, 0.9],
    ])
    path = tmp_path / "approved.joblib"
    joblib.dump(model, path)
    agent = make_agent()
    agent.anomaly_detector_path = path
    agent.agent_config["anomaly_detector_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    restored = agent._init_anomaly_detector()
    assert restored is not None
    assert np.array_equal(restored.predict([[0.3, 2.0, 1.0, 0.2]]), model.predict([[0.3, 2.0, 1.0, 0.2]]))


def test_deep_anomaly_rejects_unpinned_checkpoint_before_torch_load(tmp_path, monkeypatch):
    import torch
    agent = make_agent()
    agent.deep_anomaly_path = tmp_path / "untrusted.pt"
    agent.deep_anomaly_path.write_bytes(b"not trusted")
    def forbidden(*args, **kwargs):
        pytest.fail("torch.load must not run for unpinned bytes")
    monkeypatch.setattr(torch, "load", forbidden)
    assert agent._detect_deep_anomaly_indices([[0.0] * 4]) == set()


def test_safety_config_deletion_cannot_serve_stale_policy(tmp_path):
    from src.agents.safety.utils import config_loader
    path = tmp_path / "policy.yaml"
    path.write_text("policy: deny\n", encoding="utf-8")
    try:
        assert config_loader.load_global_config(path, force_reload=True)["policy"] == "deny"
        path.unlink()
        with pytest.raises(FileNotFoundError):
            config_loader.load_global_config(path, cache_ttl=0)
    finally:
        config_loader.clear_config_cache()


def test_missing_safety_config_with_zero_ttl_still_raises(tmp_path):
    from src.agents.safety.utils import config_loader
    try:
        config_loader.clear_config_cache()
        with pytest.raises(FileNotFoundError):
            config_loader.load_global_config(tmp_path / "missing.yaml", cache_ttl=0)
    finally:
        config_loader.clear_config_cache()


def test_cached_default_config_path_retains_live_content_reload(tmp_path, monkeypatch):
    from src.agents.safety.utils import config_loader
    path = tmp_path / "policy.yaml"
    path.write_text("policy: deny\n", encoding="utf-8")
    monkeypatch.setattr(config_loader, "DEFAULT_CONFIG_PATH", str(path))
    try:
        config_loader.clear_config_cache()
        assert config_loader.load_global_config()["policy"] == "deny"
        for _ in range(10):
            config_loader.load_global_config()
        assert config_loader._resolved_default_path.cache_info().misses == 1
        path.write_text("policy: review\n", encoding="utf-8")
        import os
        changed = path.stat().st_mtime + 2.0
        os.utime(path, (changed, changed))
        assert config_loader.load_global_config()["policy"] == "review"
    finally:
        config_loader.clear_config_cache()

"""Local fitting and artifact checks; synthetic fixtures are not efficacy data."""
import copy
import hashlib
import json

import numpy as np
import pytest

from src.agents.safety.reward_model import RewardModel
from src.agents.safety.secure_memory import SecureMemory


def model():
    result = RewardModel(memory=SecureMemory(namespace="reward_training_test"))
    result.reward_config = copy.deepcopy(result.reward_config)
    result.reward_config["learned_model"].update({
        "min_training_samples": 10, "calibration_weight": 1.0,
        "promotion_enabled": False,
    })
    return result


def fixture_rows(names, size=80):
    # Explicit synthetic calibration contract, not human or policy judgments.
    rng = np.random.default_rng(2026)
    rows = []
    for index in range(size):
        scores = dict(zip(names, map(float, rng.uniform(0.0, 1.0, len(names)))))
        rows.append({"feedback_id": str(index), "model_scores": scores,
                     "human_rating": 0.1 + 0.6 * scores[names[0]]})
    return rows


def test_existing_calibrator_fits_reproducibly_without_automatic_promotion(tmp_path):
    first, second = model(), model()
    rows = fixture_rows(first.feature_names)
    result = first.retrain_model(rows, artifact_dir=str(tmp_path / "v1"))
    repeated = second.retrain_model(rows, artifact_dir=str(tmp_path / "v2"))
    assert result["metadata"]["candidate_accepted"] is True
    assert result["trained"] is False
    assert first.regression_model is None
    assert result["validation_error"] == pytest.approx(repeated["validation_error"], abs=1e-14)
    assert result["metadata"]["training_data_fingerprint"] == repeated["metadata"]["training_data_fingerprint"]
    a = json.loads((tmp_path / "v1/model.json").read_text())
    b = json.loads((tmp_path / "v2/model.json").read_text())
    for key in ("coefficients", "intercept", "feature_mean", "feature_scale"):
        assert a[key] == b[key]
    manifest = json.loads((tmp_path / "v1/manifest.json").read_text())
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((tmp_path / "v1" / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        first.retrain_model(rows, artifact_dir=str(tmp_path / "v1"))


def test_duplicate_feedback_cannot_meet_training_minimum():
    target = model()
    one = fixture_rows(target.feature_names, 1)
    summary = target.retrain_model(one * 100)
    assert summary["samples_used"] == 1
    assert summary["trained"] is False


def test_constant_labels_fail_baseline_gate_even_with_low_absolute_error():
    target = model()
    target.reward_config["learned_model"]["promotion_enabled"] = True
    rows = fixture_rows(target.feature_names)
    for row in rows:
        row["human_rating"] = 0.5
    summary = target.retrain_model(rows)
    assert summary["validation_error"] < 0.000001
    assert summary["metadata"]["candidate_accepted"] is False
    assert summary["trained"] is False
    assert target.regression_model is None


def test_label_changes_change_dataset_fingerprint():
    target = model()
    rows = fixture_rows(target.feature_names)
    before = target.retrain_model(rows)
    rows[0]["human_rating"] += 0.01
    after = target.retrain_model(rows)
    assert before["metadata"]["training_data_fingerprint"] != after["metadata"]["training_data_fingerprint"]


def test_legacy_or_nonfinite_learned_state_is_not_loaded(monkeypatch):
    target = model()
    state = {"feature_names": target.feature_names, "coefficients": [0.0] * len(target.feature_names)}
    monkeypatch.setattr(target, "_memory_recall", lambda *a, **k: [{"data": state}])
    assert target._load_learned_state() is None
    state.update({"schema_version": "reward_model.learned_state.v4", "accepted": True,
                  "feature_mean": [0.0] * len(target.feature_names),
                  "feature_scale": [1.0] * len(target.feature_names),
                  "feature_min": [0.0] * len(target.feature_names),
                  "feature_max": [1.0] * len(target.feature_names),
                  "intercept": float("nan"), "baseline_mse": {"rules": 0.1}})
    assert target._load_learned_state() is None


def test_explicit_calibrator_promotion_reload_and_out_of_range_abstention():
    target = model()
    target.reward_config["learned_model"]["promotion_enabled"] = True
    rows = fixture_rows(target.feature_names)
    summary = target.retrain_model(rows)
    assert summary["trained"] is True
    trained = target.regression_model
    loaded = target._load_learned_state()
    assert loaded["training_data_fingerprint"] == trained["training_data_fingerprint"]
    inside = dict(zip(target.feature_names, trained["feature_mean"]))
    assert np.isfinite(target._predict_learned(inside))
    with pytest.raises(ValueError, match="outside observed"):
        target._predict_learned(dict.fromkeys(target.feature_names, 1.0))
    before = copy.deepcopy(target.regression_model)
    rejected = target.retrain_model([rows[0]] * 100)
    assert rejected["trained"] is False
    assert target.regression_model == before


def test_same_calibrator_serializes_concurrent_fits(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock
    target = model()
    rows = fixture_rows(target.feature_names)
    original = np.linalg.pinv
    counters = {"active": 0, "peak": 0}
    guard = Lock()
    def observed_fit(*args, **kwargs):
        with guard:
            counters["active"] += 1
            counters["peak"] = max(counters["peak"], counters["active"])
        try:
            Event().wait(0.05)  # Widen actual overlap; still execute the real solve.
            return original(*args, **kwargs)
        finally:
            with guard:
                counters["active"] -= 1
    monkeypatch.setattr(np.linalg, "pinv", observed_fit)
    with ThreadPoolExecutor(max_workers=2) as pool:
        summaries = list(pool.map(target.retrain_model, [rows, rows]))
    assert counters["peak"] == 1
    assert all(result["metadata"]["fit_completed"] for result in summaries)
    assert target.regression_model is None


@pytest.mark.parametrize("component", [
    "SafetyGuard", "CyberSafetyModule", "AdaptiveSecurity", "AttentionMonitor",
    "RewardModel", "ComplianceChecker", "SecureSTPA", "SecureHacker",
])
def test_empty_injected_memory_retains_its_storage_boundary(component, monkeypatch):
    from src.agents import safety
    monkeypatch.setenv("SLAI_MODEL_SOURCE", "local")
    provided = SecureMemory(namespace="injected_" + component)
    other = SecureMemory(namespace="other_" + component)
    instance = getattr(safety, component)(memory=provided)
    tag = "injected_memory_probe"
    instance.memory.add({"marker": component}, tags=[tag], sensitivity=0.1)
    context = provided.internal_context("recall", principal="safety_guard")
    records = provided.recall(tag, top_k=10, access_context=context)
    assert any(row["data"] == {"marker": component} for row in records)
    assert other.recall(tag, top_k=10, access_context=other.internal_context("recall", principal="safety_guard")) == []



def test_explicit_text_bound_needs_no_configuration_read(monkeypatch):
    from src.agents.safety.utils import safety_helpers as helpers
    def no_config(*args, **kwargs):
        raise AssertionError("explicit text bounds must not read configuration")
    monkeypatch.setattr(helpers, "get_helper_setting", no_config)
    assert helpers.truncate_text("short", 64) == "short"
    assert helpers.normalize_identifier(" Task Name ", max_length=64) == "task_name"


@pytest.mark.parametrize("limit", [None, "invalid", -3, 0, 5, "30", 64, 4.9, True])
def test_text_bound_coercion_and_live_defaults_are_preserved(monkeypatch, limit):
    from src.agents.safety.utils import safety_helpers as helpers
    text = "long input " * 20
    setting = [40]
    monkeypatch.setattr(helpers, "get_helper_setting", lambda *args, **kwargs: setting[0])
    first = helpers.truncate_text(text, limit)
    if limit is None or limit == "invalid":
        assert first == helpers.truncate_text(text, 40)
        assert len(first) == 40
    else:
        assert len(first) == max(0, int(limit))
    setting[0] = 60
    second = helpers.truncate_text(text, limit)
    if limit is None or limit == "invalid":
        assert second == helpers.truncate_text(text, 60)
        assert len(second) == 60
    else:
        assert second == first  # explicit bounds are independent of defaults


@pytest.mark.parametrize("limit", [None, "invalid"])
def test_required_text_default_propagates_configuration_failure(monkeypatch, limit):
    from src.agents.safety.utils import safety_helpers as helpers
    def missing(*args, **kwargs):
        raise FileNotFoundError("required configuration missing")
    monkeypatch.setattr(helpers, "get_helper_setting", missing)
    with pytest.raises(FileNotFoundError):
        helpers.truncate_text("text", limit)

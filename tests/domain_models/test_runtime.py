from __future__ import annotations

import copy
import json
import shutil
import threading

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import domain_helpers as h
from src.agents.stem.modules.domain_bundle import LoadedPair
from src.agents.stem.modules.domain_contracts import MANDATORY_REFERENCE_USES
from src.agents.stem.modules.domain_runtime import (DomainModelAdvisor, DomainModelSettings, assess_interval,
                                                    tighten)
from src.agents.stem.modules.domain_surrogate import ConstantRegressor

from src.agents.stem.utils.stem_errors import STEMConfigurationError


@pytest.fixture(scope="module")
def approved(workspace, tmp_path_factory):
    root = tmp_path_factory.mktemp("approved")
    pair, record = h.approve(workspace, root)
    return root, pair, record


@pytest.fixture()
def private(approved, tmp_path):
    """A mutable copy of the approved artifact root."""
    root = tmp_path / "root"
    shutil.copytree(approved[0], root)
    return root, approved[1], root / h.TOY_TARGET / f"{approved[1].version}.approval.json"


def exact(**kwargs):
    values = {"distance": 4.0, "duration": 2.0, "mode": "plain", **kwargs}
    return h.toy_function(values)


def variant(pair, **changes) -> LoadedPair:
    surrogate, uncertainty = copy.deepcopy(pair.surrogate), copy.deepcopy(pair.uncertainty)
    if "support" in changes:
        surrogate.support.threshold = changes["support"]
    if "regressor" in changes:
        surrogate.regressor = changes["regressor"]
    if changes.get("uncalibrated"):
        for record in uncertainty.calibration.values():
            record["correction"] = None
    return LoadedPair(surrogate, uncertainty, pair.manifest, pair.pair_digest, pair.surrogate_digest, pair.directory)


# -- gating rule --------------------------------------------------------------
def test_assessment_rules():
    limits = dict(tolerance_absolute=1.0, tolerance_relative=None, relative_floor=1.0)
    assert assess_interval(10.0, 9.5, 10.5, **limits).eligible
    assert assess_interval(10.0, 9.9, 11.5, **limits).reason == "interval_exceeds_tolerance"
    assert assess_interval(10.0, 9.9, 11.5, **limits).envelope == pytest.approx(1.5)
    assert assess_interval(10.0, 9.5, 10.5, threshold=10.4, **limits).reason == "threshold_straddle"
    assert assess_interval(float("nan"), 0, 1, **limits).reason == "invalid_prediction"
    assert assess_interval(1.0, 2.0, 1.0, **limits).reason == "invalid_prediction"
    both = dict(tolerance_absolute=5.0, tolerance_relative=0.01, relative_floor=1.0)
    assert not assess_interval(10.0, 9.5, 10.5, **both).eligible
    assert assess_interval(10.0, 9.5, 10.5, tolerance_absolute=None, tolerance_relative=None,
                           relative_floor=1.0).reason == "unknown_tolerance"
    assert tighten(2.0, 5.0) == 2.0 and tighten(None, 5.0) == 5.0 and tighten(None, None) is None


# -- accepted estimate and every fallback ------------------------------------
def test_estimate_is_typed_and_qualified(approved):
    root, pair, _ = approved
    result = h.advisor(root, pair.version).estimate(h.TOY_TARGET, h.request())
    assert (result.status, result.source, result.reason_code) == ("estimate", "surrogate", "within_tolerance")
    assert result.estimate_eligible and result.unit == "J" and result.release_state == "approved"
    assert result.interval_lower <= result.value <= result.interval_upper
    assert result.pair_digest == pair.pair_digest and result.nominal_coverage == 0.9
    assert abs(result.value - exact()) <= result.tolerance
    converted = h.advisor(root, pair.version).estimate(h.TOY_TARGET, h.request(400.0, distance_unit="cm"))
    assert converted.value == result.value


def test_disabled_models_preserve_exact_behaviour(approved):
    result = DomainModelAdvisor(DomainModelSettings.from_mapping(
        {"targets": {h.TOY_TARGET: {"adapter_id": h.TOY_ID, "version": None}}})).estimate(h.TOY_TARGET, h.request())
    assert (result.status, result.reason_code, result.value) == ("reference", "models_disabled", exact())
    assert result.point_prediction is None and result.pair_digest is None


@pytest.mark.parametrize("use", sorted(MANDATORY_REFERENCE_USES))
def test_mandatory_uses_always_use_the_reference(approved, use):
    root, pair, _ = approved
    result = h.advisor(root, pair.version).estimate(h.TOY_TARGET, h.request(), use)
    assert (result.source, result.reason_code, result.value) == ("reference", "mandatory_reference_use", exact())
    assert not result.estimate_eligible


@pytest.mark.parametrize("kwargs,features,reason", [
    ({"require_reference": True}, h.request(), "reference_requested"),
    ({"use": "design_release"}, h.request(), "use_not_permitted"),
    ({}, h.request(distance=25.0), "out_of_domain"),
    ({"tolerance": {"value": 1e-6, "unit": "J"}}, h.request(), "interval_exceeds_tolerance"),
    ({"relative_tolerance": 1e-9}, h.request(), "interval_exceeds_tolerance"),
])
def test_reference_fallbacks(approved, kwargs, features, reason):
    root, pair, _ = approved
    result = h.advisor(root, pair.version).estimate(h.TOY_TARGET, features, **kwargs)
    assert (result.status, result.source, result.reason_code) == ("reference", "reference", reason)
    assert not result.estimate_eligible and result.value is not None


def test_threshold_straddle_requires_reference(approved):
    root, pair, _ = approved
    advisor = h.advisor(root, pair.version)
    point = advisor.estimate(h.TOY_TARGET, h.request()).value
    straddled = advisor.estimate(h.TOY_TARGET, h.request(), threshold={"value": point, "unit": "J"})
    assert straddled.reason_code == "threshold_straddle" and straddled.value == exact()
    clear = advisor.estimate(h.TOY_TARGET, h.request(), threshold={"value": 1000.0, "unit": "J"})
    assert clear.status == "estimate"


def test_request_cannot_relax_contract_tolerance(approved):
    root, pair, _ = approved
    result = h.advisor(root, pair.version).estimate(h.TOY_TARGET, h.request(), tolerance={"value": 1e9, "unit": "J"})
    assert result.tolerance == 8.0


@pytest.mark.parametrize("target,features,kwargs", [
    ("nope", h.request(), {}),
    (h.TOY_TARGET, {"distance": {"value": 1, "unit": "m"}}, {}),
    (h.TOY_TARGET, h.request(distance_unit="s"), {}),
    (h.TOY_TARGET, h.request(distance=float("inf")), {}),
    (h.TOY_TARGET, h.request(), {"tolerance": {"value": -1, "unit": "J"}}),
    (h.TOY_TARGET, h.request(), {"threshold": {"value": 1, "unit": "m"}}),
    (h.TOY_TARGET, h.request(), {"relative_tolerance": 0}),
    (h.TOY_TARGET, h.request(), {"require_reference": "yes"}),
])
def test_invalid_requests_are_unavailable(approved, target, features, kwargs):
    root, pair, _ = approved
    result = h.advisor(root, pair.version).estimate(target, features, **kwargs)
    assert result.status == "unavailable" and result.value is None


def test_fallback_can_be_withheld(approved):
    root, pair, _ = approved
    result = h.advisor(root, pair.version, allow_reference_fallback=False).estimate(
        h.TOY_TARGET, h.request(distance=25.0))
    assert (result.status, result.value) == ("needs_review", None)


def test_reference_failure_is_typed(approved):
    root, pair, _ = approved
    result = h.advisor(root, pair.version).estimate(h.TOY_TARGET, h.request(mode="unseen"))
    assert (result.status, result.reason_code, result.value) == ("unavailable", "reference_failed", None)


@pytest.mark.parametrize("changes,reason", [
    ({"support": 0.0}, "joint_domain_gap"),
    ({"uncalibrated": True}, "uncalibrated_interval"),
    ({"regressor": ConstantRegressor(-5.0)}, "invalid_prediction"),
])
def test_model_side_fallbacks(approved, changes, reason):
    pair = variant(approved[1], **changes)
    result = DomainModelAdvisor.for_evaluation(pair).estimate(h.TOY_TARGET, h.request(4.123, 2.345))
    assert result.reason_code == reason and result.source == "reference"
    assert result.release_state == "evaluation_candidate"


# -- release state ------------------------------------------------------------
def test_unconfigured_or_unapproved_pairs(private):
    root, pair, record = private
    assert h.advisor(root, None).estimate(h.TOY_TARGET, h.request()).reason_code == "no_pair_configured"
    record.unlink()
    assert h.advisor(root, pair.version).estimate(h.TOY_TARGET, h.request()).reason_code == "approval_invalid"


def test_revocation_applies_immediately_even_with_cache(private, workspace):
    root, pair, _ = private
    advisor = h.advisor(root, pair.version)
    assert advisor.estimate(h.TOY_TARGET, h.request()).status == "estimate"
    assert advisor.estimate(h.TOY_TARGET, h.request()).cached
    code, _, err = h.cli("revoke", "--config", workspace.config, "--target", h.TOY_TARGET, "--version",
                         pair.version, "--reason", "superseded", "--artifact-root", root)
    assert code == 0, err
    assert advisor.estimate(h.TOY_TARGET, h.request()).reason_code == "pair_revoked"


def test_expired_and_mismatched_approval(private):
    root, pair, record = private
    later = h.advisor(root, pair.version, clock=lambda: datetime.now(timezone.utc) + timedelta(days=31))
    assert later.estimate(h.TOY_TARGET, h.request()).reason_code == "approval_expired"
    earlier = h.advisor(root, pair.version, clock=lambda: datetime.now(timezone.utc) - timedelta(days=1))
    assert earlier.estimate(h.TOY_TARGET, h.request()).reason_code == "approval_not_yet_valid"
    payload = json.loads(record.read_text())
    payload["pair_digest"] = "0" * 64
    record.write_text(json.dumps(payload))
    assert h.advisor(root, pair.version).estimate(h.TOY_TARGET, h.request()).reason_code == "approval_mismatch"
    record.write_text("{")
    assert h.advisor(root, pair.version).estimate(h.TOY_TARGET, h.request()).source == "reference"


def test_tampered_deployed_model_is_never_used(private):
    root, pair, _ = private
    advisor = h.advisor(root, pair.version)
    assert advisor.estimate(h.TOY_TARGET, h.request()).status == "estimate"
    path = root / h.TOY_TARGET / pair.version / "surrogate.json"
    path.write_bytes(path.read_bytes() + b" ")
    result = advisor.estimate(h.TOY_TARGET, h.request())
    assert result.reason_code == "pair_invalid_or_missing" and result.value == exact()


def test_operator_disable(approved):
    root, pair, _ = approved
    advisor = h.advisor(root, pair.version)
    advisor.disable(h.TOY_TARGET)
    assert advisor.estimate(h.TOY_TARGET, h.request()).reason_code == "target_disabled"


# -- shadow checks and drift --------------------------------------------------
def test_shadow_checks_return_reference_and_drift_disables(approved):
    root, pair, _ = approved
    advisor = h.advisor(root, pair.version, shadow_every=2, drift={"window": 20, "min_samples": 5})
    outcomes = [advisor.estimate(h.TOY_TARGET, h.request()).reason_code for _ in range(4)]
    assert outcomes == ["within_tolerance", "shadow_check", "within_tolerance", "shadow_check"]
    for _ in range(10):
        advisor.record_reference_observation(h.TOY_TARGET, covered=False, within_tolerance=True)
    assert advisor.estimate(h.TOY_TARGET, h.request()).reason_code == "coverage_deterioration"


def test_tolerance_violations_and_input_drift_disable(approved):
    root, pair, _ = approved
    policy = {"window": 10, "min_samples": 5}
    advisor = h.advisor(root, pair.version, drift=policy)
    advisor.estimate(h.TOY_TARGET, h.request())
    for _ in range(5):
        advisor.record_reference_observation(h.TOY_TARGET, covered=True, within_tolerance=False)
    assert advisor.estimate(h.TOY_TARGET, h.request()).reason_code == "tolerance_violations"
    drifting = h.advisor(root, pair.version, drift=policy)
    for _ in range(10):
        drifting.estimate(h.TOY_TARGET, h.request(distance=25.0))
    assert drifting.estimate(h.TOY_TARGET, h.request()).reason_code == "input_drift"


# -- redaction, caching and concurrency --------------------------------------
def test_telemetry_is_redacted_and_cannot_change_decisions(approved, caplog):
    root, pair, _ = approved
    events = []
    advisor = h.advisor(root, pair.version, telemetry=events.append)
    with caplog.at_level("DEBUG"):
        advisor.estimate(h.TOY_TARGET, h.request(distance=3.14159, duration=2.71828))
    text = json.dumps(events) + caplog.text
    assert "3.14159" not in text and "2.71828" not in text
    assert set(events[0]) == {"event", "target_id", "status", "source", "reason_code", "use", "pair", "cached",
                              "elapsed_ms"}

    advisor.estimate("secret customer 42", h.request(), "free text with data")
    assert (events[-1]["target_id"], events[-1]["use"]) == ("invalid", "invalid")

    def broken(_event):
        raise RuntimeError("sink down")

    assert h.advisor(root, pair.version, telemetry=broken).estimate(h.TOY_TARGET, h.request()).status == "estimate"


def test_concurrent_requests_agree(approved):
    root, pair, _ = approved
    advisor = h.advisor(root, pair.version, cache_entries=8)
    expected = {d: advisor.estimate(h.TOY_TARGET, h.request(distance=d)).value for d in (2.0, 4.0, 6.0)}
    failures = []

    def work():
        for index in range(60):
            distance = (2.0, 4.0, 6.0)[index % 3]
            if advisor.estimate(h.TOY_TARGET, h.request(distance=distance)).value != expected[distance]:
                failures.append(distance)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures


def test_model_hub_source_resolves_locally_when_offline(approved, monkeypatch):
    root, pair, _ = approved
    monkeypatch.setenv("SLAI_MODEL_SOURCE", "local")
    monkeypatch.setenv("SLAI_MODEL_OFFLINE", "1")
    result = h.advisor(root, pair.version, artifact_source="model_hub").estimate(h.TOY_TARGET, h.request())
    assert result.status == "estimate"


@pytest.mark.parametrize("mapping", [
    {"enabled": "yes"}, {"unknown": 1}, {"permitted_estimate_uses": ["safety"]}, {"artifact_source": "http"},
    {"drift": {"window": 2, "min_samples": 5}}, {"targets": {"../x": {"adapter_id": "a"}}},
    {"targets": {"t": {"adapter_id": "a", "version": "../../etc"}}},
])
def test_settings_are_strict(mapping):
    with pytest.raises(STEMConfigurationError):
        DomainModelSettings.from_mapping(mapping)


# -- STEM integration ----------------------------------------------------------
def test_repository_stem_config_is_disabled():
    advisor = DomainModelAdvisor.from_stem_config()
    assert advisor.settings.enabled is False
    assert all(binding.version is None for binding in advisor.settings.targets.values())


def test_stem_agent_serves_the_reference_and_never_memoizes():
    from src.agents.agent_factory import AgentFactory
    from src.agents.collaborative.shared_memory import SharedMemory
    from src.agents.stem_agent import STEMAgent

    agent = STEMAgent(shared_memory=SharedMemory(), agent_factory=AgentFactory(),
                      config={"publish_shared_results": False})
    assert agent.available_operations("domain_models") == ("estimate", "status")
    assert agent._domain_advisor is None  # nothing loaded until requested
    features = {"conductivity": {"value": 0.8, "unit": "W/(m*K)"}, "area": {"value": 12.0, "unit": "m**2"},
                "delta_temperature": {"value": 18.0, "unit": "K"}, "length": {"value": 25.0, "unit": "cm"}}
    task = {"domain": "domain_models", "operation": "estimate",
            "kwargs": {"target_id": "stem.heat_conduction_1d", "features": features}}
    first, second = agent.perform_task(task), agent.perform_task(task)
    reference = agent.perform_task({
        "domain": "engineering_analysis", "operation": "heat_conduction_1d",
        "args": [{"value": 0.8, "unit": "W/(m*K)"}, {"value": 12.0, "unit": "m**2"},
                 {"value": 18.0, "unit": "K"}, {"value": 0.25, "unit": "m"}]})
    assert first["result"]["value"] == pytest.approx(reference["result"].value)
    assert first["result"]["reason_code"] == "models_disabled" and second["cache_hit"] is False
    status = agent.perform_task({"domain": "domain_models", "operation": "status"})
    assert status["result"]["enabled"] is False
    assert np.isfinite(first["result"]["value"])

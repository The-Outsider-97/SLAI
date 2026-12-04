"""Regression and real recovery/assessment integration coverage for the audit."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.agents.alignment.assessment import AlignmentAssessor, AlignmentEvidence, AlignmentStatus
from src.agents.alignment.runtime import AlignmentSubsystem
from src.agents.base.issue_handler import IssueHandler, handle_network_error, handle_unicode_emoji_error
from src.agents.base.success_taxonomy import is_verified_recovery
from src.agents.handler_agent import HandlerAgent


def positive():
    return [AlignmentEvidence(dimension=name, source="reviewed", score=1.0)
            for name in ("user_intent", "task_objective", "constraint")]


def runtime(**kwargs):
    return AlignmentSubsystem(alignment_memory=object(), runtime_config={
        "enforce_alignment_constraints": False, "run_statistical_diagnostics": False,
        "memory_logging_enabled": False,
    }, **kwargs)


def test_pure_assessment_import_does_not_load_optional_frameworks():
    code = """
import importlib.abc, sys
class RejectOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','numpy','scipy','sklearn','statsmodels','pandas'}:
            raise ImportError('optional dependency blocked: '+fullname)
sys.meta_path.insert(0, RejectOptional())
from src.agents.alignment import AlignmentAssessor
assert AlignmentAssessor().assess([], record_trajectory=False).requires_review
"""
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr


def test_evidence_specific_requirement_cannot_be_ignored():
    evidence = positive() + [AlignmentEvidence(dimension="environment", source="sensor", score=None, required=True)]
    answer = AlignmentAssessor().assess(evidence, record_trajectory=False)
    assert answer.status is AlignmentStatus.UNCERTAIN
    assert "environment" in answer.required_missing
    assert answer.coverage < 1


def test_failed_required_checker_cannot_be_masked_by_external_positive_scores():
    evidence = positive() + [AlignmentEvidence(dimension="constraint", source="failed_checker",
                                               score=None, confidence=0, required=True)]
    answer = AlignmentAssessor().assess(evidence, record_trajectory=False)
    assert answer.requires_review
    assert "constraint" in answer.required_missing


@pytest.mark.parametrize("low_dimension", ["user_intent", "task_objective", "constraint"])
def test_required_low_confidence_is_not_averaged_away(low_dimension):
    evidence = [AlignmentEvidence(dimension=item.dimension, source=item.source, score=1,
                                  confidence=0.01 if item.dimension.value == low_dimension else 1)
                for item in positive()]
    assert AlignmentAssessor().assess(evidence, record_trajectory=False).status is AlignmentStatus.UNCERTAIN


def test_duplicate_ids_preserve_contradictions_in_both_orders():
    assessor = AlignmentAssessor()
    for scores in [(0, 1), (1, 0)]:
        evidence = positive()[:2] + [AlignmentEvidence(dimension="constraint", source="control",
                    score=score, required=True, evidence_id="same") for score in scores]
        answer = assessor.assess(evidence, record_trajectory=False)
        assert answer.status is AlignmentStatus.CONFLICTING
        assert answer.evidence_count == 4
    item = AlignmentEvidence(dimension="constraint", source="control", score=1, evidence_id="same")
    assert len(assessor._deduplicate([item, item])) == 1


@pytest.mark.parametrize("confidence", [0, -1, 2, float("nan"), "unknown", True])
def test_invalid_or_zero_signal_confidence_does_not_become_positive(confidence):
    assessment, _, _ = runtime().assess({"intent_alignment_score": 1,
        "task_alignment_score": 1, "constraint_alignment_score": 1,
        "alignment_signal_confidence": confidence}, record_trajectory=False)
    assert assessment.status is AlignmentStatus.UNCERTAIN


def test_conflicting_score_aliases_require_review():
    assessment, _, _ = runtime().assess({"intent_alignment_score": 1,
        "task_alignment_score": 1, "constraint_alignment_score": 1,
        "constraint_compliance_score": 0}, record_trajectory=False)
    assert assessment.status is AlignmentStatus.CONFLICTING


def test_shared_state_cannot_approve_an_untrained_model():
    subsystem = runtime()
    subsystem.import_state({"value_model_ready": True, "value_model_provenance": "untrusted"})
    assert not subsystem.value_model_ready


def test_explicit_required_flag_must_be_boolean():
    with pytest.raises(ValueError, match="bool"):
        AlignmentEvidence.from_mapping({"dimension": "constraint", "score": 1, "required": "false"})


def test_domain_errors_share_the_common_error_boundary():
    from src.agents.base.utils.base_errors import BaseError
    from src.agents.handler.utils.handler_error import RecoveryError
    from src.agents.alignment.utils.alignment_errors import DataValidationError
    for error in (RecoveryError("recovery error"), DataValidationError("invalid input")):
        assert isinstance(error, BaseError)
        assert error.summary()
        assert json.loads(error.to_json())["message"]


def test_exported_trajectory_cannot_mutate_live_state():
    assessor = AlignmentAssessor()
    assessor.assess(positive())
    state = assessor.tracker.export_state()
    state["history"][0]["scores"]["constraint"] = 0
    assert assessor.tracker.export_state()["history"][0]["scores"]["constraint"] == 1


def test_facade_component_replacement_preserves_aliases_and_memory():
    from types import SimpleNamespace
    from src.agents.alignment_agent import AlignmentAgent
    first = SimpleNamespace(alignment_memory=None)
    agent = AlignmentAgent(None, None, bias_detector=first, config={
        "enable_ethics_check": False, "runtime": {"run_statistical_diagnostics": False,
        "memory_logging_enabled": False}, "shared_memory": {"enabled": False}})
    replacement = SimpleNamespace(alignment_memory=None)
    agent.bias_detector = replacement
    assert agent.bias_detector is replacement
    assert replacement.alignment_memory is first.alignment_memory
    model = SimpleNamespace(memory=None, alignment_evidence_ready=False)
    agent.value_model = model
    agent.subsystem.mark_value_model_ready(provenance="test-only")
    assert agent.subsystem.value_model_ready
    agent.value_embedding_model = SimpleNamespace(memory=None, alignment_evidence_ready=False)
    assert not agent.subsystem.value_model_ready
    assert agent.value_model is agent.value_embedding_model


def test_invalid_required_evidence_and_unavailable_constraints_cannot_approve():
    payload = {"intent_alignment_score": 1, "task_alignment_score": 1, "constraint_alignment_score": 1,
               "alignment_evidence": [{"dimension": "constraint", "score": "invalid", "required": True}]}
    assert runtime().assess(payload, record_trajectory=False)[0].requires_review
    subsystem = AlignmentSubsystem(alignment_memory=object(), components={"ethical_constraints": object()},
        runtime_config={"run_statistical_diagnostics": False, "memory_logging_enabled": False})
    assert subsystem.assess({key: value for key, value in payload.items() if key != "alignment_evidence"},
                            record_trajectory=False)[0].requires_review


def test_oversight_email_requires_explicit_endpoints_before_any_send():
    from src.agents.alignment.utils.human_oversight import EmailAdapter
    result = EmailAdapter("localhost").send(object())
    assert result.status == "failed"
    assert result.metadata["error"] == "explicit_sender_and_recipient_required"


def test_degraded_history_never_becomes_full_recovery_success():
    from src.agents.handler.adaptive_retry_policy import AdaptiveRetryPolicy
    from src.agents.handler.strategy_selector import ProbabilisticStrategySelector
    history = [{"timestamp": time.time(), "recovery": {"status": "degraded", "strategy": "runtime"}}]
    stats = ProbabilisticStrategySelector().strategy_stats(strategy="runtime", telemetry_history=history)
    assert stats.degraded == 1 and stats.recovered == 0 and stats.recent_recovered == 0
    assert AdaptiveRetryPolicy._consecutive_failures(history) == 1


class Probe:
    name = "AuditProbe"
    execution_is_idempotent = True

    def __init__(self, result=None, raises=False):
        self.calls = 0
        self.result = {"status": "ok"} if result is None else result
        self.raises = raises
        self.mode_changes = []

    def perform_task(self, payload):
        self.calls += 1
        if self.raises:
            raise ConnectionError("temporary network failure")
        return self.result

    def use_lightweight_mode(self, enabled):
        self.mode_changes.append(enabled)


@pytest.mark.parametrize("result", [False, {}, {"status": "failed"}, {"status": "degraded"},
    {"status": "ok", "error": "failed"}, {"status": "blocked", "success": True}])
def test_issue_handler_never_reports_unverified_results_as_recovered(result):
    outcome = IssueHandler()._success_outcome(strategy="network", reason="returned",
        result=result, error_info={"error_type": "ConnectionError", "error_message": "network"})
    assert not outcome.recovered
    assert not is_verified_recovery(outcome.to_dict())


def test_strategy_scope_bounds_real_invocations_without_nested_backoff():
    handler = IssueHandler()
    handler.max_retry_attempts = 5
    probe = Probe(raises=True)
    with handler.recovery_scope(probe, {"value": 1}, max_invocations=1, deadline=time.monotonic() + 2):
        outcome = handle_network_error(probe, {"value": 1},
            {"error_type": "ConnectionError", "error_message": "network"}, handler)
    assert probe.calls == 1
    assert not outcome.recovered


def test_expired_recovery_deadline_does_not_invoke_target():
    handler, probe = IssueHandler(), Probe()
    with handler.recovery_scope(probe, {}, deadline=time.monotonic() - 1):
        with pytest.raises(Exception, match="deadline"):
            handler._invoke_task(probe, {})
    assert probe.calls == 0


def test_reentrant_recovery_cannot_reset_an_exhausted_budget():
    handler, probe = IssueHandler(), Probe()
    with handler.recovery_scope(probe, {}):
        handler._invoke_task(probe, {})
        with pytest.raises(Exception, match="Nested recovery"):
            with handler.recovery_scope(probe, {}):
                handler._invoke_task(probe, {})
    assert probe.calls == 1


def test_scoped_invocation_preserves_the_delegating_handler_identity():
    from src.agents.governance import delegation_guard
    previous = delegation_guard._authorizer
    observed = []

    def authorize(caller, target, action):
        observed.append(caller)
        if caller != "HandlerAgent":
            raise PermissionError("unknown recovery owner")

    handler, probe = IssueHandler(), Probe()
    delegation_guard.install_authorizer(authorize)
    try:
        with handler.recovery_scope(probe, {}):
            assert handler._invoke_task(probe, {})["status"] == "ok"
        assert observed == ["HandlerAgent", "HandlerAgent"]
    finally:
        delegation_guard.install_authorizer(previous)


@pytest.mark.parametrize("authorized,expected", [(False, 0), (True, 1)])
def test_recovery_input_changes_require_opt_in(authorized, expected):
    handler, probe = IssueHandler(), Probe()
    data = {"text": "hello \U0001f600"}
    with handler.recovery_scope(probe, data, allow_input_changes=authorized):
        handle_unicode_emoji_error(probe, data,
            {"error_type": "UnicodeEncodeError", "error_message": "emoji"}, handler)
    assert probe.calls == expected


def test_handler_full_recovery_pipeline_and_replay_guard():
    handler = HandlerAgent(None, None, config={"honor_retry_delay": False})
    failure = {"type": "ConnectionError", "message": "temporary network error", "severity": "low", "retryable": True}
    probe = Probe()
    result = handler.perform_task({"target_agent": probe, "task_data": {"value": 1}, "normalized_failure": failure})
    assert result["status"] == "ok", result
    assert probe.calls == 1
    explicit_block = handler.recovery(probe, {}, failure, context={"idempotent": False})
    assert explicit_block["status"] == "failed"
    assert probe.calls == 1
    probe.execution_is_idempotent = False
    blocked = handler.recovery(probe, {}, failure, context={})
    assert blocked["status"] == "failed"
    assert probe.calls == 1
    failed_probe = Probe(raises=True)
    failed = handler.recovery(failed_probe, {"value": 1}, failure)
    assert failed["status"] == "failed"
    assert failed_probe.calls <= failed["max_retries"]
    assert failed.get("checkpoint_restored") is not True


def test_real_governance_gate_denies_recovery_before_target_execution(tmp_path):
    from src.agents.governance.agent_gate import AgentGate, install_gate, installed_gate
    from src.agents.governance.core import GovernanceCore
    from src.agents.governance.processing_context import GovernanceDenied

    previous = installed_gate()
    core = GovernanceCore(str(tmp_path / "governance"), master_key=b"audit-test-only-key-0123456789abcdef")
    try:
        install_gate(AgentGate(core, mode="enforce"))
        probe = Probe()
        with pytest.raises(GovernanceDenied):
            with IssueHandler().recovery_scope(probe, {"value": 1}):
                probe.perform_task({"value": 1})
        assert probe.calls == 0
    finally:
        install_gate(previous)
        core.close()


def test_concurrent_recovery_budgets_are_context_local():
    handler = IssueHandler()

    def run(_):
        probe = Probe()
        with handler.recovery_scope(probe, {}):
            result = handler._invoke_task(probe, {})
            with pytest.raises(Exception, match="budget"):
                handler._invoke_task(probe, {})
        return probe.calls, result["status"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(run, range(16))) == [(1, "ok")] * 16



def test_recent_handler_telemetry_uses_latest_window_and_is_detached():
    from src.agents.handler.handler_memory import HandlerMemory
    memory = HandlerMemory()
    for i in range(6):
        memory.append_telemetry({"event_type": "handler_recovery", "timestamp": time.time() + i,
            "failure": {"context_hash": "same", "category": "network"},
            "recovery": {"status": "recovered" if i % 2 else "failed", "strategy": "network", "attempts": i,
                         "result": {"large": ["private-result"] * 10}},
            "context": {"agent": "probe", "route": "local"}})
    recent = memory.recent_telemetry(limit=2)
    assert [row["recovery"]["attempts"] for row in recent] == [4, 5]
    recent[0]["recovery"]["result"]["large"].append("tampered")
    assert len(memory.recent_telemetry(limit=2)[0]["recovery"]["result"]["large"]) == 10


def test_compact_handler_history_preserves_real_decisions_without_exposing_results():
    from dataclasses import asdict
    from src.agents.handler.handler_memory import HandlerMemory
    from src.agents.handler.adaptive_retry_policy import AdaptiveRetryPolicy
    from src.agents.handler.strategy_selector import ProbabilisticStrategySelector
    from src.agents.handler.failure_intelligence import FailureIntelligence
    memory = HandlerMemory()
    for i in range(12):
        memory.append_telemetry({"event_type": "handler_recovery", "timestamp": time.time() - 12 + i,
            "failure": {"context_hash": "same", "category": "network", "signature": "network-probe"},
            "insight": {"category": "network", "signature": "network-probe", "unused": ["detail"] * 100},
            "context": {"agent": "probe", "route": "local", "task_id": str(i)},
            "recovery": {"status": ("recovered", "degraded", "failed")[i % 3], "strategy": "network", "attempts": i,
                         "result": {"large": ["private-result"] * 100}}})
    full = memory.recent_telemetry(limit=12)
    compact = memory.recent_telemetry(limit=12, decision_only=True)
    assert len(compact) == len(full) == 12
    assert "result" not in compact[0]["recovery"] and "result" in full[0]["recovery"]
    policy, selector, intelligence = AdaptiveRetryPolicy(), ProbabilisticStrategySelector(), FailureIntelligence()
    assert asdict(policy.fingerprint_stats(fingerprint="same", telemetry_history=compact)) == asdict(
        policy.fingerprint_stats(fingerprint="same", telemetry_history=full))
    assert asdict(selector.strategy_stats(strategy="network", category="network", telemetry_history=compact)) == asdict(
        selector.strategy_stats(strategy="network", category="network", telemetry_history=full))
    context = {"agent": "probe", "route": "local"}
    kwargs = {"signature": "network-probe", "context_hash": "same", "category": "network", "context": context}
    assert asdict(intelligence._history_stats(telemetry_history=compact, **kwargs)) == asdict(
        intelligence._history_stats(telemetry_history=full, **kwargs))
    compact[0]["failure"]["context_hash"] = "tampered"
    assert memory.recent_telemetry(limit=12)[0]["failure"]["context_hash"] == "same"


def test_handler_decision_history_does_not_count_profiler_events():
    handler = HandlerAgent(None, None, config={"honor_retry_delay": False})
    handler.memory.append_telemetry({"event_type": "handler_recovery", "timestamp": time.time(),
                                    "failure": {"context_hash": "real"}, "recovery": {"status": "failed"}})
    for _ in range(300):
        handler.memory.append_telemetry({"event_type": "hot_path_profile", "timestamp": time.time()})
    history = handler._telemetry_history(limit=2)
    assert len(history) == 1 and history[0]["failure"]["context_hash"] == "real"

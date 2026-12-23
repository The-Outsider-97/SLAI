"""Agent-level evaluation behaviour (v2.6 checklist: independent metric definitions, scoring
correctness, baseline comparability, uncertainty, no hidden skipped tests).

Every expected number below is hand-computed from the records, so a changed error definition
or a silently-passing gate fails these tests.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from src.agents.evaluators.comparative_evaluator import ComparativeEvaluator  # noqa: E402


@pytest.fixture(scope="module")
def evaluator():
    return ComparativeEvaluator()


@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("evaluation")
    try:
        yield created
    finally:
        created.shutdown()


def absolute_error_records(count=120, blocks=10):
    """Reference 1,2,3; candidate off by 1 on the last element, baseline off by 2.

    Mean absolute error is therefore 1/3 for the candidate and 2/3 for the baseline.
    """
    return [
        {"block": f"b{index % blocks}", "reference": [1, 2, 3], "candidate": [1, 2, 4], "baseline": [1, 2, 5]}
        for index in range(count)
    ]


def test_mean_absolute_error_and_the_ratio_are_exact(evaluator) -> None:
    report = evaluator.evaluate(absolute_error_records(), profile="forecast")

    metrics = report["metrics"]
    assert metrics["cases"] == 120
    assert metrics["blocks"] == 10
    assert metrics["error"] == "absolute"
    assert metrics["candidate_error"] == pytest.approx(1 / 3, abs=1e-12)
    assert metrics["baseline_error"] == pytest.approx(2 / 3, abs=1e-12)
    assert metrics["error_ratio"] == pytest.approx(0.5, abs=1e-12)


def test_a_gate_without_data_is_reported_ungraded_rather_than_passed(evaluator) -> None:
    """No intervals were supplied, so coverage cannot be judged. The verdict says so instead of
    counting the gate as a pass."""
    report = evaluator.evaluate(absolute_error_records(), profile="forecast")

    gates = {gate["gate"]: gate for gate in report["gates"]}
    assert gates["min_coverage"]["passed"] is None
    assert gates["min_coverage"]["value"] is None
    assert report["verdict"] == "insufficient_evidence"
    assert all(gates[name]["passed"] is True for name in ("min_cases", "min_blocks", "max_error_ratio"))


def test_interval_coverage_is_counted_over_the_cases_that_have_intervals(evaluator) -> None:
    records = [
        {"block": f"b{index % 10}", "reference": [5.0], "candidate": [5.1], "baseline": [5.4],
         "interval": [4.0, 6.0] if index < 90 else [10.0, 11.0]}
        for index in range(100)
    ]

    report = evaluator.evaluate(records, profile="forecast")

    assert report["metrics"]["coverage"] == pytest.approx(0.9, abs=1e-12)
    assert report["metrics"]["coverage_cases"] == 100
    assert report["verdict"] == "meets_gates"


def test_bound_violations_are_counted_and_fail_the_gate(evaluator) -> None:
    records = [
        {"block": f"b{index % 10}", "reference": [1.0], "candidate": [1.0], "baseline": [1.2],
         "checked": {"values": [1.0], "lower": [0.0], "upper": [2.0] if index >= 3 else [0.5]}}
        for index in range(100)
    ]

    report = evaluator.evaluate(records, profile="control")

    assert report["metrics"]["violations"] == 3
    assert report["verdict"] == "does_not_meet_gates"


def test_a_claim_that_does_not_match_the_recomputed_metric_is_reported(evaluator) -> None:
    records = absolute_error_records()

    mismatched = evaluator.evaluate(records, profile="forecast", claims={"error_ratio": 0.1})
    honoured = evaluator.evaluate(records, profile="forecast", claims={"error_ratio": 0.5})

    assert mismatched["verdict"] == "claim_mismatch"
    assert mismatched["claim_mismatches"][0]["metric"] == "error_ratio"
    assert mismatched["claim_mismatches"][0]["recomputed"] == pytest.approx(0.5, abs=1e-12)
    assert honoured["claim_mismatches"] == []


def test_the_uncertainty_interval_needs_more_than_one_block(evaluator) -> None:
    single_block = [
        {"block": "only", "reference": [1, 2, 3], "candidate": [1, 2, 4], "baseline": [1, 2, 5]}
        for _ in range(120)
    ]

    one = evaluator.evaluate(single_block, profile="forecast")
    many = evaluator.evaluate(absolute_error_records(), profile="forecast")

    assert one["metrics"]["error_ratio_interval"] is None
    assert many["metrics"]["error_ratio_interval"] == [pytest.approx(0.5, abs=1e-9), pytest.approx(0.5, abs=1e-9)]


def test_the_same_records_produce_the_same_digest(evaluator) -> None:
    records = absolute_error_records()

    assert evaluator.evaluate(records, profile="forecast")["data_digest"] == \
        evaluator.evaluate(records, profile="forecast")["data_digest"]


def test_the_report_states_what_it_is_not_evidence_about(evaluator) -> None:
    report = evaluator.evaluate(absolute_error_records(), profile="forecast")

    assert "These records only" in report["scope"]


@pytest.mark.parametrize(
    "payload",
    [
        {"records": [], "profile": "forecast"},
        {"records": [{"block": "b", "reference": [1], "candidate": [1], "baseline": [1]}], "profile": "nope"},
        {"records": [{"block": "b", "reference": [1], "candidate": [1]}], "profile": "forecast"},
        {"records": [{"block": "b", "reference": [1], "candidate": [1], "baseline": [1], "extra": 1}],
         "profile": "forecast"},
    ],
)
def test_a_malformed_comparison_request_is_refused(agent, payload) -> None:
    from src.agents.evaluators.utils.evaluation_errors import ValidationFailureError

    with pytest.raises(ValidationFailureError):
        agent.perform_task({"operation": "independent_comparison", "payload": payload})


def test_an_unknown_operation_is_refused(agent) -> None:
    with pytest.raises(Exception) as raised:
        agent.perform_task({"operation": "teleport"})

    assert "teleport" in str(raised.value)


def test_test_generation_is_disabled_and_says_it_executed_nothing(agent) -> None:
    result = agent.perform_task({"operation": "generate_tests", "module": "anything"})

    assert result["status"] == "disabled"
    assert result["execution"] == "not_executed"


def test_health_telemetry_reports_unknown_rather_than_inventing_scores(agent) -> None:
    result = agent.perform_task(None)

    forecast = result["prediction"]["health_forecast"]
    assert forecast["status"] == "Unknown"
    assert all(value is None for value in forecast["metrics"].values())

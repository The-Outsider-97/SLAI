"""Agent-level observability behaviour (v2.6 checklist: trace correlation, redaction, event
reliability, diagnostic accuracy, alert latency, resource overhead).

Percentiles are checked against hand-computed values; the diagnostic tests check that a clean
run raises nothing and a genuinely bad trace raises the right signals.
"""

from __future__ import annotations

import json

import pytest

SECRET = "sk-live-ABCDEF1234567890"
TRACE = {"task_name": "release_probe", "agent_name": "prober", "operation_name": "check"}


@pytest.fixture
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("observability")
    try:
        yield created
    finally:
        created.shutdown()


def observe(agent, **payload):
    return agent.perform_task({"trace": dict(TRACE), "service": "api", **payload})


def test_latency_percentiles_match_the_hand_computed_values(agent) -> None:
    report = observe(agent, latencies=[{"subject": "api", "duration_ms": float(value)} for value in range(1, 101)])

    latency = report["performance"]["subjects"]["api"]["latency"]
    assert latency["sample_count"] == 100
    assert latency["mean_ms"] == pytest.approx(50.5, abs=1e-9)
    assert latency["min_ms"] == pytest.approx(1.0)
    assert latency["max_ms"] == pytest.approx(100.0)
    # Linear interpolation over 1..100: 1 + q * 99.
    assert latency["percentiles_ms"]["50"] == pytest.approx(50.5, abs=1e-9)
    assert latency["percentiles_ms"]["90"] == pytest.approx(90.1, abs=1e-9)
    assert latency["percentiles_ms"]["95"] == pytest.approx(95.05, abs=1e-9)
    assert latency["percentiles_ms"]["99"] == pytest.approx(99.01, abs=1e-9)


def test_the_latency_histogram_accounts_for_every_sample(agent) -> None:
    report = observe(agent, latencies=[{"subject": "api", "duration_ms": float(value)} for value in range(1, 101)])

    histogram = report["performance"]["subjects"]["api"]["latency"]["histogram"]
    assert sum(histogram.values()) == 100
    assert histogram["<= 5ms"] == 5
    assert histogram["<= 10ms"] == 5
    assert histogram["<= 25ms"] == 15
    assert histogram["<= 50ms"] == 25
    assert histogram["<= 100ms"] == 50


def test_a_clean_run_raises_no_incident(agent) -> None:
    """A steady workload with no errors used to report a critical incident built from eight
    signals, including "0.00 ms versus 0.00 ms" regressions and the observer's own open span."""
    report = observe(agent, latencies=[{"subject": "api", "duration_ms": 50.0} for _ in range(60)])

    assert report["incident"]["signals"] == []
    assert report["incident_level"] == "info"
    assert report["status"] == "ok"


def test_a_bad_trace_is_still_diagnosed(agent) -> None:
    report = observe(agent, spans=[
        {"span_id": "s1", "agent_name": "worker", "operation_name": "fetch",
         "start_ms": 0, "end_ms": 5000, "status": "error"},
        {"span_id": "s2", "agent_name": "worker", "operation_name": "parse",
         "start_ms": 5000, "end_ms": 5100, "status": "ok"},
    ])

    signal_types = {signal["signal_type"] for signal in report["incident"]["signals"]}
    assert report["incident_level"] == "critical"
    assert "critical_path_latency" in signal_types
    assert "timeout_error" in signal_types


def test_spans_are_correlated_to_the_run_they_belong_to(agent) -> None:
    report = observe(agent, spans=[
        {"span_id": "s1", "agent_name": "worker", "operation_name": "fetch",
         "start_ms": 0, "end_ms": 100, "status": "ok"},
        {"span_id": "s2", "parent_span_id": "s1", "agent_name": "worker", "operation_name": "parse",
         "start_ms": 10, "end_ms": 90, "status": "ok"},
    ])

    trace_id = report["trace_id"]
    spans = report["trace"]["spans"]
    assert trace_id
    assert all(span["trace_id"] == trace_id for span in spans)
    assert {span["span_id"]: span.get("parent_span_id") for span in spans}["s2"] == "s1"


def test_secrets_in_metadata_do_not_reach_the_report(agent) -> None:
    """Trace and span metadata is the only caller payload copied into the report, and it used
    to be copied verbatim."""
    report = observe(
        agent,
        trace={**TRACE, "metadata": {"api_key": SECRET, "region": "eu-west-1"}},
        spans=[{"span_id": "s1", "agent_name": "worker", "operation_name": "fetch",
                "start_ms": 0, "end_ms": 100, "status": "ok",
                "metadata": {"authorization": f"Bearer {SECRET}", "retries": 2}}],
    )

    serialized = json.dumps(report, default=str)
    assert SECRET not in serialized
    assert "REDACTED" in serialized
    # Harmless metadata is kept: redaction is targeted, not a blanket erase.
    assert "eu-west-1" in serialized
    assert '"retries": 2' in serialized or "'retries': 2" in serialized


def test_every_ingested_record_is_counted(agent) -> None:
    report = observe(
        agent,
        latencies=[{"subject": "api", "duration_ms": 10.0} for _ in range(5)],
        logs=[{"message": "started", "level": "info"}],
        events=[{"event": "auth", "severity": "info"}],
    )

    stats = report["ingestion"]
    assert stats["latency_samples"] == 5
    assert stats["log_records"] == 1
    assert stats["event_records"] == 1


def test_an_unsupported_operation_is_refused_rather_than_answered(agent) -> None:
    """The payload is telemetry, not a command, so a named operation used to be ignored and the
    caller was handed an ordinary report as if the request had been carried out."""
    from src.agents.observability.utils.observability_error import ObservabilityError

    with pytest.raises(ObservabilityError) as raised:
        agent.perform_task({"operation": "no_such_operation", "trace": dict(TRACE)})

    assert "no_such_operation" in str(raised.value)
    assert sorted(raised.value.context["supported"]) == ["incident_brief", "observe", "perform_task", "report"]
    # A supported operation, and no operation at all, are both accepted.
    assert agent.perform_task({"operation": "observe", "trace": dict(TRACE)})["status"] in {"ok", "degraded"}


def test_a_request_with_nothing_in_it_is_answered_without_inventing_signals(agent) -> None:
    report = agent.perform_task({})

    assert report["status"] in {"ok", "degraded"}
    assert report["incident"]["signals"] == []


def test_the_agent_releases_what_it_holds_when_it_is_shut_down() -> None:
    """ObservabilityAgent had no shutdown at all, so its sample buffers, trace records and span
    buffers were released only by dropping the reference."""
    from src.agents.agent_factory import AgentFactory
    from src.agents.runtime_contracts import RuntimeLifecycle

    created = AgentFactory().create("observability")
    created.perform_task({"trace": dict(TRACE), "latencies": [{"subject": "api", "duration_ms": 5.0}]})

    created.shutdown()

    assert created._runtime_status.lifecycle is RuntimeLifecycle.STOPPED
    created.shutdown()
    assert created._runtime_status.lifecycle is RuntimeLifecycle.STOPPED

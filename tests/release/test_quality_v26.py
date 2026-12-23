"""Agent-level quality behaviour (v2.6 checklist: structural, semantic and statistical fitness,
detector calibration, disagreement handling, data-quality gates).

Calibration is checked both ways: clean data must not be condemned, and each kind of damage
must be caught by the subsystem whose job it is.
"""

from __future__ import annotations

import time
import uuid

import pytest

PROVENANCE = {
    "source_id": "src-a",
    "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "checksum": "abc123",
    "uri": "file://data.csv",
    "owner": "team",
    "license": "internal",
}


@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("quality")
    try:
        yield created
    finally:
        created.shutdown()


@pytest.fixture
def source_id():
    """Drift baselines persist between runs, so each test compares against its own history."""
    return f"src-{uuid.uuid4().hex[:12]}"


def clean_records(source_id, count=100):
    provenance = {**PROVENANCE, "source_id": source_id}
    return [
        {"id": index, "name": f"row{index}", "value": float(index),
         "provenance": dict(provenance), "source_id": source_id}
        for index in range(count)
    ]


def evaluate(agent, records, batch_id, source_id, **extra):
    payload = {
        "operation": "evaluate_batch",
        "records": records,
        "dataset_id": source_id,
        "source_id": source_id,
        "batch_id": f"{source_id}-{batch_id}",
        "provenance": {**PROVENANCE, "source_id": source_id},
    }
    payload.update(extra)
    return agent.perform_task(payload)


def findings_of(subsystem):
    return subsystem.get("findings", [])


def check_name_of(finding):
    return finding.get("check_name") or finding.get("check")


def test_clean_well_provenanced_data_is_not_condemned(agent, source_id) -> None:
    report = evaluate(agent, clean_records(source_id), "clean", source_id)

    assert report["verdict"] in {"pass", "warn"}
    assert report["batch_score"] > 0.9
    assert report["subsystem_verdicts"]["structural"] == "pass"
    assert report["subsystem_verdicts"]["statistical"] == "pass"
    assert report["quarantine_count"] == 0


def test_type_drift_is_caught_by_the_structural_checks(agent, source_id) -> None:
    records = clean_records(source_id)
    for index in range(25):
        records[index]["value"] = "not a number"

    report = evaluate(agent, records, "drift", source_id)

    assert report["verdict"] == "block"
    assert report["subsystem_verdicts"]["structural"] == "block"


@pytest.mark.parametrize(
    "damage, check, batch_id, metric, expected",
    [("missing", "missingness", "missing", "total_missing", 30),
     ("duplicates", "duplicates", "dupes", "duplicate_records", 50),
     ("outliers", "outliers", "outliers", "outlier_record_count", 3)],
)
def test_statistical_damage_is_measured_by_the_statistical_checks(
    agent, source_id, damage, check, batch_id, metric, expected
) -> None:
    """The count is the fact; the verdict is the configured policy on top of it. A rate within
    tolerance scores 1.0 by design, so the measurement is what these tests pin."""
    records = clean_records(source_id)
    if damage == "missing":
        for index in range(30):
            records[index].pop("value")
    elif damage == "duplicates":
        records = records[:50] + records[:50]
    else:
        for index in range(3):
            records[index]["value"] = 1e9

    report = evaluate(agent, records, batch_id, source_id)

    finding = next(item for item in findings_of(report["subsystem_results"]["statistical"])
                   if check_name_of(item) == check)
    assert finding["metrics"][metric] == expected
    if damage != "outliers":
        assert finding["verdict"] == "block"
        assert report["verdict"] == "block"


def test_the_batch_verdict_follows_the_worst_subsystem(agent, source_id) -> None:
    records = clean_records(source_id)
    for index in range(25):
        records[index]["value"] = "not a number"

    report = evaluate(agent, records, "disagreement", source_id)

    verdicts = report["subsystem_verdicts"]
    assert "block" in verdicts.values()
    assert "pass" in verdicts.values()
    assert report["verdict"] == "block"


def test_data_with_no_provenance_is_blocked_and_told_why(agent, source_id) -> None:
    """The message used to list all three blocking criteria at once, so a caller could not tell
    untrusted data from unannotated data."""
    records = [{"id": index, "name": f"row{index}", "value": float(index)} for index in range(100)]

    report = agent.perform_task({
        "operation": "evaluate_batch",
        "records": records,
        "dataset_id": f"{source_id}-unannotated",
        "batch_id": f"{source_id}-no-provenance",
    })

    provenance = next(
        finding for finding in report["subsystem_results"]["semantic"]["findings"]
        if finding["check_name"] == "provenance"
    )
    assert provenance["verdict"] == "block"
    assert "blocked the batch:" in provenance["message"]
    assert "below the blocking minimum" in provenance["message"]
    assert "or source mismatch" not in provenance["message"]


def test_full_provenance_lifts_the_block(agent, source_id) -> None:
    annotated = evaluate(agent, clean_records(source_id), "annotated", source_id)
    bare = agent.perform_task({
        "operation": "evaluate_batch",
        "records": [{"id": index, "value": float(index)} for index in range(100)],
        "dataset_id": f"{source_id}-bare",
        "batch_id": f"{source_id}-bare",
    })

    assert annotated["subsystem_verdicts"]["semantic"] in {"pass", "warn"}
    assert bare["subsystem_verdicts"]["semantic"] == "block"


def test_each_finding_carries_its_own_evidence(agent, source_id) -> None:
    report = evaluate(agent, clean_records(source_id), "evidence", source_id)

    for subsystem in report["subsystem_results"].values():
        for finding in findings_of(subsystem):
            assert check_name_of(finding)
            assert finding["verdict"] in {"pass", "warn", "block"}
            assert 0.0 <= finding["score"] <= 1.0
            # Structural and semantic findings carry a message; statistical findings carry
            # their quantitative evidence instead. Either way a finding explains itself.
            assert (finding.get("message") or finding.get("metrics") or finding.get("evidence")
                    or finding.get("field_details"))


def test_a_decision_can_be_read_back_by_its_batch_id(agent, source_id) -> None:
    batch_id = f"{source_id}-readback"
    evaluate(agent, clean_records(source_id), "readback", source_id)

    stored = agent.perform_task({"operation": "latest_decision", "batch_id": batch_id})

    assert stored.get("batch_id") == batch_id
    assert stored.get("verdict") in {"pass", "warn", "block"}


@pytest.mark.parametrize("payload", [None, 42, "records", []])
def test_a_request_that_is_not_a_mapping_is_refused(agent, payload) -> None:
    from src.agents.quality.utils.quality_error import DataQualityError

    with pytest.raises(DataQualityError):
        agent.perform_task(payload)


def test_an_empty_batch_is_refused_rather_than_scored(agent, source_id) -> None:
    with pytest.raises(Exception):
        evaluate(agent, [], "empty", source_id)

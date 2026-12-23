"""Agent-level provenance behaviour (v2.6 checklist: artifact identity, lineage, custody,
integrity, reproducibility, tamper and missing-link handling).

Every test uses its own store file: the configured default writes into the repository's
tracked data/provenance/provenance_store.json, which test records must never touch.
"""

from __future__ import annotations

import pytest

from src.agents.provenance.utils.provenance_errors import (  # noqa: E402
    ProvenanceConflictError,
    ProvenanceGraphError,
    ProvenanceNotFoundError,
    ProvenanceValidationError,
)


@pytest.fixture
def agent(tmp_path):
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("provenance", config={"store_path": str(tmp_path / "store.json")})
    assert str(tmp_path) in str(created.provenance_store.storage_path)
    try:
        yield created
    finally:
        created.shutdown()


def event(agent, event_type, **payload):
    return agent.record_event({"event_type": event_type, **payload})


def ask(agent, operation, **payload):
    return agent.perform_task({"operation": operation, "payload": payload})


@pytest.fixture
def pipeline(agent):
    """raw -> clean -> features -> model, all from one registered source."""
    event(agent, "source", source_id="s1",
          source_info={"uri": "file://raw.csv", "version": "1", "digest": "a" * 64})
    for artifact_id in ("raw", "clean", "features", "model"):
        event(agent, "artifact", artifact_id=artifact_id,
              artifact_type="model" if artifact_id == "model" else "dataset",
              digest=(artifact_id * 32)[:64], source_id="s1")
    event(agent, "derivation", artifact_id="clean", parent_artifact_id="raw", transformation="clean")
    event(agent, "derivation", artifact_id="features", parent_artifact_id="clean", transformation="featurize")
    event(agent, "derivation", artifact_id="model", parent_artifact_id="features", transformation="train")
    return agent


def test_lineage_is_transitive_in_both_directions(pipeline) -> None:
    assert sorted(ask(pipeline, "get_ancestors", artifact_id="model")) == ["clean", "features", "raw"]
    assert sorted(ask(pipeline, "get_descendants", artifact_id="raw")) == ["clean", "features", "model"]


def test_a_derivation_path_follows_the_direction_of_derivation(pipeline) -> None:
    assert ask(pipeline, "get_derivation_path", source_id="raw", output_id="model") == [
        "raw", "clean", "features", "model",
    ]
    assert ask(pipeline, "get_derivation_path", source_id="model", output_id="raw") == []


def test_an_artifact_reports_its_own_parents_and_children(pipeline) -> None:
    tracked = ask(pipeline, "track_artifact", artifact_id="clean")

    assert tracked["parents"] == ["raw"]
    assert tracked["children"] == ["model"] or "features" in tracked["children"]
    assert tracked["entity"]["source_id"] == "s1"
    assert tracked["entity"]["digest"] == ("clean" * 32)[:64]


def test_re_registering_the_same_artifact_is_idempotent(agent) -> None:
    first = event(agent, "artifact", artifact_id="a1", artifact_type="dataset", digest="a" * 64)
    again = event(agent, "artifact", artifact_id="a1", artifact_type="dataset", digest="a" * 64)

    assert first == again


def test_the_same_identity_with_different_content_is_a_conflict(agent) -> None:
    event(agent, "artifact", artifact_id="a1", artifact_type="dataset", digest="a" * 64)

    with pytest.raises(ProvenanceConflictError):
        event(agent, "artifact", artifact_id="a1", artifact_type="dataset", digest="b" * 64)


def test_an_event_id_cannot_be_reused_for_a_different_payload(agent) -> None:
    agent.record_event({"event_type": "artifact", "event_id": "fixed", "artifact_id": "a2", "digest": "c" * 64})

    with pytest.raises(ProvenanceConflictError):
        agent.record_event({"event_type": "artifact", "event_id": "fixed", "artifact_id": "a3", "digest": "d" * 64})


def test_a_derivation_cycle_is_refused(agent) -> None:
    event(agent, "artifact", artifact_id="x", digest="x" * 64)
    event(agent, "artifact", artifact_id="y", digest="y" * 64)
    event(agent, "derivation", artifact_id="y", parent_artifact_id="x")

    with pytest.raises(ProvenanceGraphError):
        event(agent, "derivation", artifact_id="x", parent_artifact_id="y")


def test_custody_is_kept_in_the_order_it_happened(agent) -> None:
    event(agent, "artifact", artifact_id="clean", artifact_type="dataset", digest="c" * 64)
    event(agent, "custody", artifact_id="clean", new_custodian="alice")
    event(agent, "custody", artifact_id="clean", new_custodian="bob", previous_custodian="alice")

    history = ask(agent, "chain_of_custody", artifact_id="clean")

    assert [entry["new_custodian"] for entry in history] == ["alice", "bob"]
    assert history[1]["previous_custodian"] == "alice"
    assert history[0]["timestamp"] <= history[1]["timestamp"]


def test_a_reproducibility_report_states_what_is_missing(pipeline) -> None:
    report = ask(pipeline, "get_reproducibility_report", artifact_id="model")

    assert 0.0 <= report["completeness"] <= 1.0
    assert report["completeness"] < 1.0
    assert report["missing_requirements"]
    assert report["code_version_known"] is False
    assert report["evidence"]["lineage_records"] >= 1


@pytest.mark.parametrize(
    "operation, payload",
    [("track_artifact", {"artifact_id": "ghost"}), ("get_ancestors", {"artifact_id": "ghost"})],
)
def test_an_unknown_artifact_is_refused_not_invented(agent, operation, payload) -> None:
    with pytest.raises(ProvenanceNotFoundError):
        ask(agent, operation, **payload)


def test_an_unsupported_operation_or_event_is_refused(agent) -> None:
    with pytest.raises(ProvenanceValidationError):
        ask(agent, "teleport", artifact_id="clean")
    with pytest.raises(ProvenanceValidationError):
        agent.record_event({})
    with pytest.raises(ProvenanceValidationError):
        event(agent, "not_a_provenance_event", artifact_id="clean")


@pytest.mark.parametrize(
    "event_type, payload",
    [
        ("custody", {"artifact_id": "clean", "new_custodian": "alice", "action": "created"}),
        ("artifact", {"artifact_id": "coloured", "colour": "blue"}),
        ("derivation", {"artifact_id": "clean", "parent_artifact_id": "raw", "how": "magic"}),
    ],
)
def test_an_unsupported_payload_field_is_refused_by_name(agent, event_type, payload) -> None:
    """These used to leave the agent as a bare TypeError from the subsystem call, which no
    caller could act on and which was not even recorded as a failure."""
    event(agent, "artifact", artifact_id="clean", artifact_type="dataset", digest="c" * 64)

    with pytest.raises(ProvenanceValidationError) as raised:
        event(agent, event_type, **payload)

    assert raised.value.context["event_type"] == event_type
    assert raised.value.context["payload_fields"]


def test_a_source_must_be_identified(agent) -> None:
    with pytest.raises(ProvenanceValidationError):
        event(agent, "source", source_info={"uri": "file://x"})

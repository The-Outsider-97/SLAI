"""Behaviour checks for the Privacy agent (v2.6 checklist: purpose/consent, minimization,
retention, data-flow exposure, cross-scope access, deletion and exception handling).

Every control runs for real against the agent's own consent, minimization, retention and
memory subsystems; nothing is stubbed except the deliberately broken subsystem in the last
test, which checks that a *failing* control is still distinguished from a control that says no.
"""

from __future__ import annotations

import os
import tempfile
import time

import pytest

SUBJECT = "subject-under-test"
PURPOSE = "support"
CONTEXTS = ["crm", "runtime"]


@pytest.fixture(scope="module")
def agent():
    pytest.importorskip("torch")
    from src.agents.agent_factory import AgentFactory

    cwd = os.getcwd()
    tmp = tempfile.TemporaryDirectory()
    os.chdir(tmp.name)  # privacy state is written relative to the working directory
    try:
        created = AgentFactory().create("privacy")
        created.data_consent.register_consent_artifact(
            subject_id=SUBJECT, purpose=PURPOSE, status="granted", artifact_ref="consent-1",
            legal_basis="consent", granted_at=time.time() - 10,
            allowed_contexts=CONTEXTS, allowed_processors=["slai"],
        )
        created.data_consent.bind_purpose(
            subject_id=SUBJECT, purpose=PURPOSE, source_context="crm",
            allowed_contexts=CONTEXTS, allowed_actions=["store", "read", "log", "share"],
        )
        yield created
    finally:
        os.chdir(cwd)
        tmp.cleanup()


def evaluate(agent, **overrides):
    request = {
        "payload": {"name": "Jan Jansen", "email": "jan@example.org"},
        "purpose": PURPOSE,
        "action": "store",
        "subject_id": SUBJECT,
        "source_context": "crm",
        "retention_days": 30,
    }
    request.update(overrides)
    return agent.perform_task(request)


def test_a_registered_purpose_with_consent_is_processed(agent) -> None:
    result = evaluate(agent, record_id="rec-allowed")
    assert result["decision"] in {"allow", "modify", "escalate"}
    assert result["sanitized_payload"]  # the request produced usable, reduced data
    assert "stages" in result and "consent" in result["stages"]


def test_an_unregistered_purpose_is_refused_as_a_decision(agent) -> None:
    result = evaluate(agent, purpose="marketing", record_id="rec-purpose")
    assert result["decision"] == "block"
    assert result["policy_outcome"] is True
    assert result["error_code"]


def test_processing_outside_the_consented_context_is_refused(agent) -> None:
    result = evaluate(agent, source_context="public_web", record_id="rec-context")
    assert result["decision"] == "block"
    assert result["policy_outcome"] is True


def test_sharing_outside_the_consented_scope_is_refused(agent) -> None:
    result = evaluate(
        agent, action="share", destination_context="third_party_us", record_id="rec-transfer"
    )
    assert result["decision"] == "block"
    assert result["policy_outcome"] is True


def test_only_the_fields_the_purpose_needs_survive_minimization(agent) -> None:
    result = evaluate(
        agent,
        payload={"name": "Jan Jansen", "email": "jan@example.org", "shoe_size": 44},
        allowed_fields=["name"],
        record_id="rec-minimized",
    )
    assert set(result["sanitized_payload"]) == {"name"}
    assert "jan@example.org" not in str(result["sanitized_payload"])


def test_identifiers_in_the_accepted_payload_are_not_returned_in_the_clear(agent) -> None:
    result = evaluate(agent, record_id="rec-redaction")
    assert "Jan Jansen" not in str(result["sanitized_payload"])


def test_a_retention_obligation_is_recorded_and_deletion_can_be_completed(agent) -> None:
    evaluate(agent, record_id="rec-retained", retention_days=30)
    status = agent.data_retention.retention_status(record_id="rec-retained")
    assert status["retention_days"] == 30
    assert status["delete_after_ts"] > status["created_at"]
    assert status["status"] == "active"

    scheduled = agent.data_retention.schedule_deletion(record_id="rec-retained", reason="subject_request")
    assert scheduled["record_id"] == "rec-retained"
    completed = agent.data_retention.mark_deletion_completed(record_id="rec-retained", proof_ref="proof-1")
    assert completed["record_id"] == "rec-retained"


def test_a_request_without_retention_is_refused_before_anything_is_stored(agent) -> None:
    with pytest.raises(ValueError):
        evaluate(agent, retention_days=0, record_id="rec-no-retention")


def test_erasing_a_subject_removes_its_consent_and_further_processing_stops(agent) -> None:
    from src.agents.agent_factory import AgentFactory

    throwaway = AgentFactory().create("privacy")
    throwaway.data_consent.register_consent_artifact(
        subject_id="erase-me", purpose=PURPOSE, status="granted", artifact_ref="consent-2",
        legal_basis="consent", granted_at=time.time() - 10,
        allowed_contexts=CONTEXTS, allowed_processors=["slai"],
    )
    throwaway.data_consent.bind_purpose(
        subject_id="erase-me", purpose=PURPOSE, source_context="crm",
        allowed_contexts=CONTEXTS, allowed_actions=["store"],
    )
    memory = throwaway.data_consent.memory
    assert memory.contains_subject("erase-me") is True

    removed = memory.erase_subject("erase-me")
    assert sum(removed.values()) > 0
    assert memory.contains_subject("erase-me") is False

    after = throwaway.perform_task({
        "payload": {"name": "Jan"}, "purpose": PURPOSE, "action": "store",
        "subject_id": "erase-me", "source_context": "crm", "retention_days": 5,
    })
    assert after["decision"] == "block"
    assert after["policy_outcome"] is True


def test_a_control_that_says_no_is_a_decision_and_a_broken_control_still_fails_closed(agent) -> None:
    from src.agents.agent_factory import AgentFactory
    from src.agents.privacy.utils.privacy_error import PrivacyError, PrivacyErrorType

    broken = AgentFactory().create("privacy")
    broken.data_consent.register_consent_artifact(
        subject_id="broken-subsystem", purpose=PURPOSE, status="granted", artifact_ref="consent-3",
        legal_basis="consent", granted_at=time.time() - 10,
        allowed_contexts=CONTEXTS, allowed_processors=["slai"],
    )
    broken.data_consent.bind_purpose(
        subject_id="broken-subsystem", purpose=PURPOSE, source_context="crm",
        allowed_contexts=CONTEXTS, allowed_actions=["store"],
    )

    class FailingMinimization:
        def minimize_payload(self, *args, **kwargs):
            raise RuntimeError("minimization subsystem is down")

    broken.data_min = FailingMinimization()
    with pytest.raises(PrivacyError) as caught:
        broken.perform_task({
            "payload": {"name": "Jan"}, "purpose": PURPOSE, "action": "store",
            "subject_id": "broken-subsystem", "source_context": "crm", "retention_days": 5,
        })
    assert caught.value.error_type is PrivacyErrorType.INTERNAL_PRIVACY_ERROR

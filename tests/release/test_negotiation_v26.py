"""Agent-level negotiation behaviour (v2.6 checklist: utilities computed from stated
preferences, domain validation, advisory sessions never bind, no commitment without
authorization).

Utilities below are hand-computed from the preference weights, so a change in the scoring
model fails these tests instead of silently shifting every recommendation.
"""

from __future__ import annotations

import pytest

from src.agents.negotiation.utils.negotiation_errors import (  # noqa: E402
    NegotiationAgreementError,
    NegotiationAuthorizationError,
    NegotiationProtocolError,
    NegotiationValidationError,
)

DOMAIN = {
    "issues": {
        "price": {"type": "numeric", "min": 10, "max": 100, "step": 10},
        "delivery": ["fast", "standard", "slow"],
    }
}
PREFERENCES = {
    "origin": "confirmed",
    "reservation": 0.3,
    "issues": {
        "price": {"weight": 0.7, "direction": "decreasing"},
        "delivery": {"weight": 0.3, "scores": {"fast": 1, "standard": 0.5, "slow": 0}},
    },
}


@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("negotiation")
    try:
        yield created
    finally:
        created.shutdown()


def call(agent, operation, **payload):
    return agent.perform_task({"operation": operation, "payload": payload})


def open_session(agent, **extra):
    request = {
        "parties": ["buyer", "seller"],
        "self_party": "buyer",
        "domain": DOMAIN,
        "preferences": PREFERENCES,
        "seed": 3,
        "rounds": 8,
    }
    request.update(extra)
    return call(agent, "create_session", **request)["data"]["session"]["session_id"]


def offer_utility(agent, session_id, price, delivery):
    decision = call(
        agent, "evaluate_offer", session_id=session_id, terms={"price": price, "delivery": delivery}
    )["data"]["decision"]
    return decision["diagnostics"]["offer_utility"], decision


@pytest.mark.parametrize(
    "price, delivery, expected",
    [
        (10, "fast", 1.0),                      # best on both issues
        (100, "slow", 0.0),                     # worst on both issues
        (10, "slow", 0.7),                      # price weight only
        (100, "fast", 0.3),                     # delivery weight only
        (50, "fast", 0.7 * (100 - 50) / 90 + 0.3),
        (60, "standard", 0.7 * (100 - 60) / 90 + 0.3 * 0.5),
    ],
)
def test_offer_utility_follows_the_stated_preferences(agent, price, delivery, expected) -> None:
    session_id = open_session(agent)

    utility, _ = offer_utility(agent, session_id, price, delivery)

    assert utility == pytest.approx(expected, abs=1e-9)


def test_an_advisory_recommendation_is_never_binding(agent) -> None:
    session_id = open_session(agent)

    _, decision = offer_utility(agent, session_id, 10, "fast")

    assert decision["recommendation_only"] is True
    assert decision["binding"] is False
    assert decision["reason_codes"]


def test_a_decision_states_the_floor_it_was_judged_against(agent) -> None:
    session_id = open_session(agent)

    utility, decision = offer_utility(agent, session_id, 90, "slow")

    assert utility < PREFERENCES["reservation"]
    assert decision["diagnostics"]["floor"] == pytest.approx(PREFERENCES["reservation"])
    assert decision["diagnostics"]["floor_source"] == "reservation"
    assert decision["decision"] != "accept"


def test_a_value_outside_the_issue_grid_is_refused(agent) -> None:
    session_id = open_session(agent)

    with pytest.raises(NegotiationValidationError):
        call(agent, "evaluate_offer", session_id=session_id, terms={"price": 55, "delivery": "fast"})


def test_an_unknown_issue_value_is_refused(agent) -> None:
    session_id = open_session(agent)

    with pytest.raises(NegotiationValidationError):
        call(agent, "evaluate_offer", session_id=session_id, terms={"price": 10, "delivery": "overnight"})


def test_an_unknown_session_is_refused(agent) -> None:
    with pytest.raises(NegotiationProtocolError):
        call(agent, "evaluate_offer", session_id="ses-does-not-exist", terms={"price": 10, "delivery": "fast"})


def test_an_unsupported_operation_is_refused(agent) -> None:
    with pytest.raises(NegotiationValidationError):
        call(agent, "teleport", session_id="ses-irrelevant")


def test_an_advisory_session_cannot_commit_at_all(agent) -> None:
    session_id = open_session(agent)

    with pytest.raises(NegotiationAuthorizationError):
        call(agent, "commit_agreement", session_id=session_id)


def test_nothing_can_be_committed_without_authorization(agent) -> None:
    """The commitment chain is the only path to a binding outcome: propose, every party
    accepts, authorization is granted, and only then a commit is possible."""
    session_id = open_session(agent, mode="represented_party")
    call(
        agent,
        "step",
        session_id=session_id,
        event={"type": "offer", "party": "seller", "terms": {"price": 20, "delivery": "fast"}},
    )
    agreement = call(agent, "propose_agreement", session_id=session_id)["data"]["agreement"]
    assert agreement["state"] == "proposed"

    with pytest.raises(NegotiationAuthorizationError):
        call(agent, "commit_agreement", session_id=session_id)

    with pytest.raises(NegotiationAgreementError):
        call(agent, "request_authorization", session_id=session_id)

    with pytest.raises(NegotiationAgreementError):
        call(agent, "authorize_agreement", session_id=session_id)

    with pytest.raises(NegotiationAuthorizationError):
        call(agent, "commit_agreement", session_id=session_id)


def test_an_empty_session_has_no_agreement_to_act_on(agent) -> None:
    session_id = open_session(agent, mode="represented_party")

    for operation in ("propose_agreement", "request_authorization", "authorize_agreement", "commit_agreement"):
        with pytest.raises(NegotiationAgreementError):
            call(agent, operation, session_id=session_id)


def test_request_accounting_counts_failures(agent) -> None:
    session_id = open_session(agent)
    before = agent.metrics_snapshot()["requests_failed"]

    with pytest.raises(NegotiationValidationError):
        call(agent, "evaluate_offer", session_id=session_id, terms={"price": 55, "delivery": "fast"})

    assert agent.metrics_snapshot()["requests_failed"] == before + 1

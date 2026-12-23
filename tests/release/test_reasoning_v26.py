"""Agent-level reasoning behaviour (v2.6 checklist: rule consistency, sound inference,
contradictions, probabilistic normalization, evidence provenance, bounded search).

The strategies have their own counterexample suite in tests/test_reasoning_logic_soundness.py.
These tests check what reaches a caller through ``perform_task``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from src.agents.reasoning.utils.reasoning_errors import (  # noqa: E402
    FactNormalizationError,
    ReasoningValidationError,
)


@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("reasoning")
    try:
        yield created
    finally:
        created.shutdown()


def deduce(agent, premises, hypothesis):
    return agent.perform_task({
        "task_type": "reason",
        "problem": {"premises": list(premises), "hypothesis": hypothesis},
        "reasoning_type": "deductive",
    })


def test_a_valid_syllogism_is_supported_and_names_its_evidence(agent) -> None:
    result = deduce(agent, ["socrates is a human", "all humans are mortal"], "socrates is mortal")
    assert result["outcome"] == "supported"
    assert result["confidence"]["value"] == 1.0
    assert "socrates is a human" in result["evidence"]
    assert "all humans are mortal" in result["evidence"]


def test_an_unsound_step_is_not_taken(agent) -> None:
    # Owning a dog is not being a dog: nothing follows about Socrates.
    result = deduce(agent, ["socrates has a dog", "all dogs are loyal"], "socrates is loyal")
    assert result["outcome"] == "indeterminate"
    assert result["confidence"]["value"] == 0.0


def test_contradictory_premises_prove_nothing(agent) -> None:
    result = deduce(agent, ["system is stable", "not system is stable"], "the moon is cheese")
    assert result["outcome"] == "indeterminate"
    assert result["confidence"]["value"] == 0.0


def test_a_fact_must_be_a_statement_not_a_fragment(agent) -> None:
    with pytest.raises(FactNormalizationError):
        agent.perform_task({"task_type": "add_fact", "fact": ["human", "socrates"]})


def test_known_and_unknown_facts_are_distinguished(agent) -> None:
    assert agent.perform_task({"task_type": "add_fact", "fact": ["socrates", "is_a", "human"]})["added"] is True

    known = agent.perform_task({"task_type": "validate_fact", "fact": ["socrates", "is_a", "human"]})
    assert known["decision"] == "valid" and known["kb_confidence"] == 1.0

    unknown = agent.perform_task({"task_type": "validate_fact", "fact": ["socrates", "is_a", "fish"]})
    assert unknown["decision"] == "invalid" and unknown["kb_confidence"] == 0.0
    assert unknown["has_conflict"] is False  # unknown is not the same as contradicted


def test_probabilities_stay_within_zero_and_one(agent) -> None:
    agent.perform_task({"task_type": "add_fact", "fact": ["plato", "is_a", "human"], "confidence": 5.0})
    for fact in (["plato", "is_a", "human"], ["zeus", "is_a", "human"]):
        probability = agent.perform_task({"task_type": "probabilistic_query", "fact": fact})["probability"]
        assert 0.0 <= probability <= 1.0
    assert agent.knowledge_base[("plato", "is_a", "human")] <= 1.0


def test_forward_chaining_reports_what_it_did(agent) -> None:
    report = agent.perform_task({"task_type": "forward_chaining"})["report"]
    assert set(report) >= {"added", "iterations", "conflicts", "duration_seconds"}
    assert report["iterations"] >= 1


def test_an_unsupported_task_type_is_refused_with_the_supported_list(agent) -> None:
    with pytest.raises(ReasoningValidationError) as caught:
        agent.perform_task({"task_type": "guess_the_answer"})
    assert "reason" in caught.value.context["supported_task_types"]


def test_a_missing_required_field_is_named(agent) -> None:
    with pytest.raises(ReasoningValidationError) as caught:
        agent.perform_task({"task_type": "validate_fact"})
    assert caught.value.context["missing_field"] == "fact"


def test_a_non_mapping_request_is_refused(agent) -> None:
    with pytest.raises(ReasoningValidationError):
        agent.perform_task("prove something")


def test_health_reports_the_rules_it_actually_holds(agent) -> None:
    health = agent.health_check()
    assert health["healthy"] is True
    assert health["diagnostics"]["rule_count"] == len(health["diagnostics"]["rule_weights"])


def test_the_agent_releases_itself_when_the_factory_lets_it_go() -> None:
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("reasoning")
    assert callable(getattr(created, "shutdown", None)), "the factory releases an agent by calling shutdown()"
    created.shutdown()
    assert created.runtime_status()["lifecycle"] == "stopped"
    created.shutdown()  # releasing twice is harmless

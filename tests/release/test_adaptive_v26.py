"""Agent-level adaptive behaviour (v2.6 checklist: episode accounting, reproducibility
without frozen episodes, typed request refusal, clean shutdown).

The learners have their own unit suites; these tests check what reaches a caller through
``perform_task`` and that the agent does not replay one identical trajectory forever.
"""

from __future__ import annotations

import typing

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")


@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("adaptive")
    try:
        yield created
    finally:
        created.shutdown()


def _episode(agent):
    return agent.perform_task({"type": agent.default_task_type, "goal": "reach", "context": {}})


def test_an_episode_reports_its_own_accounting(agent) -> None:
    summary = _episode(agent)

    assert summary["steps"] > 0
    assert summary["episode"] >= 1
    assert isinstance(summary["total_reward"], float)
    assert summary["unique_skills"] <= len(summary["selected_skills"])


def test_the_reported_reward_equals_the_sum_of_per_skill_rewards(agent) -> None:
    summary = _episode(agent)

    per_skill = summary.get("per_skill_rewards")
    assert per_skill, "a full report must attribute reward to the skills that earned it"
    assert sum(per_skill.values()) == pytest.approx(summary["total_reward"], rel=1e-9, abs=1e-6)


def test_success_is_reported_against_the_configured_threshold(agent) -> None:
    summary = _episode(agent)

    assert summary["success"] == (summary["total_reward"] >= agent.success_reward_threshold)


def test_episodes_are_not_identical_replays_of_the_first(agent) -> None:
    """The configured seed used to be applied to every reset, so every episode started from
    the same state and produced a bit-identical reward: no adaptation was observable."""
    rewards = [_episode(agent)["total_reward"] for _ in range(4)]

    assert len(set(rewards)) > 1, f"every episode returned the same reward: {rewards[0]}"


def test_the_first_episode_is_reproducible_from_the_configured_seed() -> None:
    from src.agents.agent_factory import AgentFactory

    first = AgentFactory().create("adaptive")
    try:
        assert first.random_seed is not None
        reward_a = _episode(first)["total_reward"]
    finally:
        first.shutdown()

    second = AgentFactory().create("adaptive")
    try:
        reward_b = _episode(second)["total_reward"]
    finally:
        second.shutdown()

    assert reward_a == pytest.approx(reward_b, rel=1e-12, abs=1e-9)


@pytest.mark.parametrize(
    "request_payload",
    [123, "", {"operation": "teleport"}, {"context": "not-a-mapping"}],
)
def test_a_malformed_request_is_refused_with_a_typed_error(agent, request_payload) -> None:
    from src.agents.adaptive.utils.adaptive_errors import AdaptiveError
    from src.agents.base.utils.base_errors import BaseError

    with pytest.raises((AdaptiveError, BaseError)) as raised:
        agent.perform_task(request_payload)

    assert str(raised.value)


def test_a_typing_alias_type_check_reports_the_expected_type() -> None:
    """ensure_instance used to raise TypeError while formatting its own message when the
    expected type was a typing alias, which hid every adaptive type refusal."""
    from src.agents.adaptive.utils.adaptive_errors import InvalidTypeError, ensure_instance

    with pytest.raises(InvalidTypeError) as raised:
        ensure_instance("not-a-mapping", typing.Mapping, "field", component="adaptive_agent")

    assert "Mapping" in str(raised.value)
    assert "str" in str(raised.value)

"""Handler: a failure that passes is recovered, one that does not is given up in time, and a refusal is never argued with."""
from __future__ import annotations

import pytest

from src.agents.base.modules.task_envelope import TaskRefused
from src.agents.handler_agent import HandlerAgent


class Target:
    execution_is_idempotent = True

    def __init__(self, name, *script):
        self.name, self.script, self.seen = name, list(script), []

    def perform_task(self, task):
        self.seen.append(task)
        step = self.script[min(len(self.seen), len(self.script)) - 1]
        if isinstance(step, BaseException):
            raise step
        return step


OK = {"status": "success"}


@pytest.fixture
def handler():
    return HandlerAgent(None, None, config={"honor_retry_delay": False})


def recover(handler, error, target, **context):
    answer = handler.perform_task({"error": error, "target_agent": target, "task_data": {"q": 1}, "context": context})
    return answer["status"], answer["recovery_result"]


@pytest.mark.parametrize("error", [ConnectionError("reset by peer"), TimeoutError("too slow"), ConnectionResetError("gone"),
                                   ConnectionRefusedError("refused by server")])
def test_a_temporary_failure_is_recovered_by_calling_the_agent_again(handler, error):
    target = Target(f"temporary-{type(error).__name__}", OK)
    status, result = recover(handler, error, target)
    assert status == "ok" and result["status"] == "recovered" and target.seen == [{"q": 1}] and result["attempts"] == 1


def test_the_second_attempt_counts_and_the_budget_is_kept(handler):
    late = Target("late", ConnectionError("again"), OK)
    assert recover(handler, ConnectionError("x"), late)[0] == "ok" and len(late.seen) == 2
    never = Target("never", ConnectionError("again"))
    status, result = recover(handler, ConnectionError("x"), never)
    assert status == "failed" and len(never.seen) == result["attempts"] == result["max_retries"]
    assert "escalation" in result


def test_a_broken_agent_is_left_alone_after_a_few_failures(handler):
    target = Target("broken", ConnectionError("again"))
    recommendations = [recover(handler, ConnectionError("x"), target)[1]["recommendation"] for _ in range(6)]
    assert recommendations[-1] == "circuit_breaker_open" and len(target.seen) <= 6


@pytest.mark.parametrize("refusal", [PermissionError("denied"), TaskRefused("cancelled")])
def test_a_refusal_ends_the_recovery_and_does_not_count_against_the_agent(handler, refusal):
    target = Target(f"refusing-{type(refusal).__name__}", refusal)
    for number in range(1, 6):
        status, result = recover(handler, ConnectionError("x"), target)
        assert status == "failed" and result["recommendation"] == "refused_not_retried"
        assert len(target.seen) == number, "asked again after a refusal, or the breaker opened"


@pytest.mark.parametrize("error", [ValueError("bad"), KeyError("k"), PermissionError("no"), TaskRefused("no"), MemoryError()])
def test_failures_that_repeating_cannot_fix_are_escalated_at_once(handler, error):
    target = Target(f"final-{type(error).__name__}", OK)
    status, result = recover(handler, error, target)
    assert status == "failed" and target.seen == [] and result["max_retries"] == 0 and "escalation" in result


def test_work_that_may_not_be_repeated_is_not_repeated(handler):
    target = Target("payment", OK)
    assert recover(handler, ConnectionError("x"), target, idempotent=False)[1]["recommendation"] == "non_idempotent_recovery_requires_review"
    target.execution_is_idempotent = False
    recover(handler, ConnectionError("x"), target)
    assert target.seen == []


def test_the_handler_does_not_recover_itself_in_circles(handler):
    calls = handler.calls
    recover(handler, ConnectionError("x"), handler, idempotent=True)
    assert handler.calls - calls <= 3


def test_secrets_in_an_error_are_not_passed_on(handler):
    keys = ["sk-" + "a1B2" * 8, "ghp_" + "a1B2" * 9, "AKIA" + "ABCD" * 4, "hunter2-value"]
    answer = handler.perform_task({"error": ConnectionError(f"rejected {keys[0]} {keys[1]} {keys[2]} password={keys[3]}"),
                                   "target_agent": Target("secret", OK), "task_data": {}})
    for key in keys:
        assert key not in repr(answer)

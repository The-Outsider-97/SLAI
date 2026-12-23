"""Orchestrator: every usual way to hand over a request reaches the specialist, and a check never says "valid" unchecked."""
from __future__ import annotations

import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.base.modules.task_envelope import FIELD, new_envelope

ENERGY = {"domain": "physics", "operation": "kinetic_energy", "kwargs": {"mass": 2.0, "velocity": 3.0}}


@pytest.fixture(scope="module")
def orchestrator():
    factory = AgentFactory()
    yield factory.create("orchestrator")
    factory.shutdown()


@pytest.mark.parametrize("request_", [
    {"specialty": "stem", "action": "execute", "task_data": {"input_data": ENERGY}},
    {"specialty": "stem", "task_data": ENERGY},
    {"specialty": "stem", "params": ENERGY},
    {"specialty": "stem", **ENERGY},
    {"specialty": "stem", "action": "perform_task", "task_data": {"task_data": ENERGY}},
    {"specialty": "stem", "action": "perform_task", "task_data": ENERGY},
])
def test_a_request_reaches_the_specialist(orchestrator, request_):
    answer = orchestrator.perform_task(request_)
    assert answer["status"] == "success" and answer["result"] == 9.0


@pytest.mark.parametrize("action", ["execute", "perform_task"])
def test_an_envelope_beside_the_request_is_still_used(orchestrator, action):
    task = {**ENERGY, FIELD: new_envelope("stem", "execute", caller="orchestrator", idempotency_key=f"energy-{action}")}
    assert orchestrator.perform_task({"specialty": "stem", "action": action, "task_data": task})["result"] == 9.0
    wrong = {**ENERGY, FIELD: new_envelope("qnn", "execute", caller="orchestrator")}
    assert orchestrator.perform_task({"specialty": "stem", "action": action, "task_data": wrong})["status"] in ("error", "failed")


def test_a_plain_question_goes_to_reasoning(orchestrator):
    seen = []
    original = orchestrator._delegate_with_retry
    orchestrator._delegate_with_retry = lambda *call: seen.append(call) or {"status": "success"}
    try:
        orchestrator.perform_task("  Why is the sky blue?  ")
    finally:
        orchestrator._delegate_with_retry = original
    assert seen == [("reasoning", "execute", {"input_data": {"task_type": "reason", "problem": "Why is the sky blue?"}})]


@pytest.mark.parametrize("request_", [
    {"specialty": "../x", "task_data": {}}, {"specialty": None, "task_data": {}}, {"specialty": "florist", "task_data": {}},
    {"specialty": "stem", "action": "_execute_request", "task_data": {}}, {"specialty": "stem", "action": "shutdown", "task_data": {}},
    {"specialty": "stem", "task_data": {"domain": "nope", "operation": "x"}},
])
def test_what_cannot_be_delegated_comes_back_as_a_failure(orchestrator, request_):
    assert orchestrator.perform_task(request_)["status"] in ("error", "failed")


def test_schema_checks(orchestrator):
    def check(schema, data):
        return orchestrator.perform_task({"task_type": "validate_schema", "schema": schema, "data": data})
    schema = {"type": "object", "required": ["a", "b"], "properties": {"a": {"type": "integer"}}}
    assert check(["a"], {"a": 1})["valid"] is True and check(["a", "b"], {"a": 1})["missing_keys"] == ["b"]
    assert check(schema, {"a": 1, "b": 2})["valid"] is True
    wrong = check(schema, {"a": "x"})
    assert wrong["valid"] is False and wrong["missing_keys"] == ["b"] and len(wrong["problems"]) == 2
    for schema in (None, "abc", 5, {"type": "nonsense"}):
        answer = check(schema, {})
        assert answer["status"] == "failed" and "valid" not in answer
    assert orchestrator.health_check()["health"] == "healthy"


def test_cached_answers_are_separate_and_never_mixed_up(orchestrator):
    def clean(payload):
        return orchestrator.perform_task({"task_type": "sanitize_payload", "payload": payload})["sanitized_data"]
    first = clean({"a": " x ", "n": 1})
    first["a"] = "changed"
    assert clean({"a": " x ", "n": 1}) == {"a": "x", "n": 1}
    assert clean({"a": " x ", "n": True})["n"] is True and clean({"a": " x ", "n": 1.0})["n"] == 1.0
    assert type(clean({"a": " x ", "n": 1})["n"]) is int

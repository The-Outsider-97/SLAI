"""Collaborative agent: work goes to agents that can do it, risk is judged first, and one bad task does not stop the others."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.base.modules.task_envelope import TaskCancelled

AGENTS = {"reader": {"capabilities": ["read", "ocr"]}, "writer": {"capabilities": ["write"]},
          "both": {"capabilities": ["read", "write"], "current_load": 2}}


@pytest.fixture
def agent():
    factory = AgentFactory()
    agent = factory.create("collaborative")
    yield agent
    factory.shutdown()


def coordinate(agent, *tasks, **options):
    tasks = [{"id": str(number), "type": "x", **task} for number, task in enumerate(tasks)]
    result = agent.coordinate_tasks(tasks, AGENTS, **options)
    return result["status"], [(item["status"], item.get("agent"), item.get("reason")) for item in result["assignments"].values()]


def test_tasks_go_to_agents_that_can_do_them(agent):
    status, items = coordinate(agent, *({"requirements": needs} for needs in (["read"], ["write"], ["read", "write"], ["fly"])))
    assert [item[1] for item in items] == ["reader", "writer", "both", None]
    assert status == "partial" and items[3][2] == "no_capable_agent"
    status, items = coordinate(agent, *[{"requirements": ["ocr"]}] * 3, constraints={"max_tasks_per_agent": 2})
    assert [item[1] for item in items] == ["reader", "reader", None] and items[2][2] == "capable_agents_are_full"


@pytest.mark.parametrize("risk", [float("nan"), -1, "high", None, True])
def test_a_risk_that_is_no_number_is_never_read_as_no_risk(agent, risk):
    answer = agent.perform_task({"mode": "assess", "risk_score": risk})
    assert answer["status"] == "error" and "risk score" in str(answer["error"])
    status, items = coordinate(agent, {"requirements": ["read"], "risk_score": risk}, {"requirements": ["read"]})
    assert status == "partial" and items[1][0] == "assigned"
    assert items[0][0] in ("rejected_invalid_risk", "rejected_invalid_contract") and items[0][1] is None


def test_a_critical_task_is_not_carried_out_before_it_is_judged(agent, monkeypatch):
    ran = []
    monkeypatch.setattr(agent, "collaboration_manager", SimpleNamespace(run_task=lambda *call, **k: ran.append(call) or {"status": "success"}))
    status, items = coordinate(agent, {"risk_score": 0.99}, {"risk_score": 0.1})
    assert [item[0] for item in items] == ["rejected_high_risk", "delegated"] and len(ran) == 1 and status == "partial"
    assert agent.get_metrics()["assessments_completed"] == 0


def test_one_failing_task_does_not_hide_or_stop_the_others(agent, monkeypatch):
    def run(task_type, task, retries=None):
        if task["id"] == "1":
            raise TimeoutError("no answer")
        return {"status": "success"}
    monkeypatch.setattr(agent, "collaboration_manager", SimpleNamespace(run_task=run))
    status, items = coordinate(agent, {}, {}, {})
    assert status == "partial" and [item[0] for item in items] == ["delegated", "delegation_failed", "delegated"]
    assert "no answer" in items[1][2] and items[1][1] is None


def test_a_cancelled_task_stops_the_whole_coordination(agent, monkeypatch):
    calls = []

    def run(task_type, task, retries=None):
        calls.append(task["id"])
        raise TaskCancelled("cancelled by the user")
    monkeypatch.setattr(agent, "collaboration_manager", SimpleNamespace(run_task=run))
    assert coordinate(agent, {}, {}, {})[0] == "error" and calls == ["0"]


def test_an_unknown_mode_is_named_not_guessed(agent):
    answer = agent.perform_task({"mode": "asses", "risk_score": 0.9})
    assert answer["status"] == "error" and "unknown mode 'asses'" in str(answer["error"]) and "assess" in str(answer["error"])


def test_parallel_updates_of_one_shared_value_all_arrive(agent):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: agent.shared_update("collaborative:test", {f"k{n}": n}), range(200)))
    assert len(agent.shared_get("collaborative:test")) == 200

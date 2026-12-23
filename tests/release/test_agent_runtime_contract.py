"""Runtime contract of every agent the factory registers: it can be built, refuses what it does not support, and lets go.

Everything runs through the real AgentFactory and the real agents. An agent whose Python packages are not installed is skipped
with the factory's own explanation; it is never replaced by a stand-in.
"""
from __future__ import annotations

import threading
import time

import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.base.utils.base_errors import BaseStateError
from src.agents.base_agent import BaseAgent
from src.agents.collaborative.shared_memory import SharedMemory

AGENTS = sorted(AgentFactory.DEFAULT_AGENT_SPECS)
#: Threads that belong to the process, not to one agent.
PROCESS_THREADS = {"SharedMemoryExpirationCleaner"}


@pytest.fixture(scope="module", autouse=True)
def _offline():
    patch = pytest.MonkeyPatch()
    patch.setenv("SLAI_MODEL_SOURCE", "local")
    patch.setenv("SLAI_MODEL_OFFLINE", "1")
    yield
    patch.undo()


@pytest.fixture(scope="module")
def factory(_offline):
    factory = AgentFactory()
    yield factory
    factory.shutdown()


def _create(factory, name):
    availability = factory.capability_matrix()[name]["availability"]
    if availability.startswith("unavailable"):
        pytest.skip(f"{name}: {availability}")
    return factory.create(name, shared_memory=SharedMemory())


def _refused(agent, request):
    """True when the request did not come back as completed work."""
    result = agent.execute(request)
    if agent._classify_result(result) == "failure":
        return True
    text = str(result.get("status", result.get("decision", ""))).lower() if isinstance(result, dict) else ""
    return text in {"denied", "block", "blocked", "review", "uncertain"}


@pytest.mark.parametrize("name", AGENTS)
def test_agent_starts_refuses_unknown_work_and_releases_everything(factory, name):
    before = set(threading.enumerate())
    agent = _create(factory, name)
    status = agent.runtime_status()
    assert status["health"] in {"healthy", "degraded"}
    if status["health"] == "degraded":
        assert status["degradations"], "degraded health must say what is missing"

    if name != "safety":        # Safety assesses any payload; its own rule is tested below
        assert _refused(agent, {"operation": "no_such_operation"}), "an unsupported operation was answered as if it had been done"

    assert factory.release_instance(agent)
    with pytest.raises(BaseStateError):
        agent.execute({"operation": "no_such_operation"})
    deadline = time.monotonic() + 5
    while True:
        left = [t.name for t in set(threading.enumerate()) - before if t.name not in PROCESS_THREADS]
        if not left or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    assert not left, "threads survived the agent's release"


def test_every_agent_has_one_owner_and_offers_something(factory):
    matrix = factory.capability_matrix()
    assert sorted(matrix) == AGENTS
    implementations = [(row["module_path"], row["class_name"]) for row in matrix.values()]
    assert len(set(implementations)) == len(implementations)
    for name, row in matrix.items():
        assert {"execute", "perform_task"} <= set(row["actions"]), name


def test_agents_that_need_torch_say_so(factory):
    """The declaration decides the error a user sees on an installation without torch."""
    import subprocess
    import sys

    for name in AGENTS:
        report = factory.get_agent_dependency_report(name)
        if report["torch_required"] or "torch" in report["requires"]:
            continue
        code = ("import sys, logging; logging.disable(50)\n"
                "class NoTorch:\n    def find_spec(self, name, path=None, target=None):\n"
                "        if name.partition('.')[0] == 'torch': raise ModuleNotFoundError(name)\n"
                "sys.meta_path.insert(0, NoTorch())\n"
                f"from src.agents.agent_factory import AgentFactory\nAgentFactory().create({name!r})\n")
        if report["missing_packages"]:
            continue
        done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=180)
        assert done.returncode == 0, f"{name} is declared torch-free but does not start without it:\n{done.stderr[-1500:]}"


@pytest.mark.parametrize("nothing", [None, "", "   ", {}, []])
def test_safety_never_clears_an_empty_request(factory, nothing):
    agent = _create(factory, "safety")
    result = agent.perform_task(nothing)
    assert result["is_safe"] is False
    assert result["decision"] == "block"
    assert "nothing_to_assess" in result["blockers"]


def test_default_dispatcher_refuses_an_operation_it_does_not_know():
    class Oracle(BaseAgent):
        calls = 0

        def predict(self, state):
            Oracle.calls += 1
            return {"status": "success"}

    agent = Oracle(shared_memory=SharedMemory(), agent_factory=None)
    assert agent.execute({"operation": "predict", "payload": 1})["status"] == "success"
    assert agent.execute({"operation": "delete_everything", "payload": 1})["status"] == "failed"
    assert Oracle.calls == 1


@pytest.mark.parametrize("name, request_", [
    ("adaptive", None), ("adaptive", {}), ("adaptive", 42), ("adaptive", {"operation": "x", "type": "navigation"}),
    ("learning", {"operation": "x"}), ("learning", 42),
    ("evaluation", 42), ("evaluation", {"unrelated": 1}),
    ("knowledge", 42), ("knowledge", {"query": " "}),
    ("language", 42), ("language", {"operation": "x"}),
    ("planning", 42), ("planning", {"operation": "generate_plan"}), ("planning", {"goal": "not registered"}),
])
def test_malformed_requests_do_no_work(factory, name, request_):
    assert _create(factory, name).execute(request_)["status"] == "failed"


def test_planning_reports_the_plan_it_made(factory):
    from src.agents.planning.planning_types import Task, TaskType

    agent = _create(factory, "planning")
    goal = Task(name="survey", task_type=TaskType.PRIMITIVE)
    agent.register_task(goal)
    result = agent.execute({"operation": "generate_plan", "goal": "survey"})
    assert result["status"] == "success", result
    assert [step["name"] for step in result["plan"]] == ["survey"]

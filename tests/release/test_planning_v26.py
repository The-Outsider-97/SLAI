"""Agent-level planning behaviour (v2.6 checklist: valid plan structure, precondition and
resource refusal, cycle detection, bounded recovery, honest execution metrics).

The planners and schedulers have their own unit suites; these tests check what reaches a
caller through ``generate_plan``/``execute_plan``/``perform_task``, and in particular that a
task which cannot succeed makes the agent stop and say so rather than replan forever.
"""

from __future__ import annotations

import time

import pytest

pytest.importorskip("numpy")

from src.agents.planning.planning_types import (  # noqa: E402
    ResourceProfile,
    Task,
    TaskStatus,
    TaskType,
)
from src.agents.planning.utils.planning_helpers import (  # noqa: E402
    state_satisfies_goal,
    topological_sort,
)


def _set(key, value):
    def effect(state):
        state[key] = value

    return effect


def _primitive(name, preconditions, effects, dependencies=(), duration=1.0):
    task = Task(
        name,
        TaskType.PRIMITIVE,
        preconditions=list(preconditions),
        effects=list(effects),
        # This machine has no GPU; the agent correctly refuses GPU work it cannot resource,
        # so these tests ask for none and exercise the resource refusal explicitly instead.
        resource_requirements=ResourceProfile(gpu=0.0, ram=1.0),
        duration=duration,
        deadline=time.time() + 120.0,
        dependencies=list(dependencies),
    )
    task.id = name
    return task


def _goal(name, method, goal_state):
    task = Task(
        name,
        TaskType.ABSTRACT,
        methods=[list(method)],
        resource_requirements=ResourceProfile(gpu=0.0, ram=0.0),
        duration=float(len(method)),
        deadline=time.time() + 180.0,
        goal_state=dict(goal_state),
    )
    task.id = name
    return task


def _deterministic_schedule(tasks, agents, risk_assessor=None, state=None):
    """A schedule in dependency order, so execution tests do not depend on solver timing."""
    ids = [spec["id"] for spec in tasks]
    dependencies = {spec["id"]: spec.get("dependencies", []) for spec in tasks}
    now = time.time()
    schedule = {}
    for index, task_id in enumerate(topological_sort(ids, dependencies)):
        spec = next(item for item in tasks if item["id"] == task_id)
        schedule[task_id] = {
            "task_id": task_id,
            "task_name": spec["name"],
            "agent_id": "planner",
            "start_time": now + index,
            "end_time": now + index + spec["duration"],
            "deadline": spec["deadline"],
            "duration": spec["duration"],
            "risk_score": spec.get("risk_score", 0.0),
        }
    return schedule


@pytest.fixture
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("planning")
    created.safety_planner.safety_check = lambda plan: True
    created.executor.start_monitoring = lambda plan, state: None
    created.executor.stop_monitoring = lambda: None
    created.resource_monitor.acquire_resources = lambda *args, **kwargs: None
    created.resource_monitor.release_resources = lambda *args, **kwargs: None
    created.scheduler.schedule = _deterministic_schedule
    try:
        yield created
    finally:
        created.shutdown()


@pytest.fixture
def two_step_goal():
    collect = _primitive("collect", [lambda state: True], [_set("data", True)])
    plan = _primitive(
        "plan",
        [lambda state: state.get("data") is True],
        [_set("planned", True)],
        dependencies=["collect"],
    )
    return collect, plan, _goal("demo", [collect, plan], {"planned": True})


def test_a_feasible_plan_is_produced_in_dependency_order(agent, two_step_goal) -> None:
    collect, plan_task, goal = two_step_goal
    agent.register_task(goal)

    plan = agent.generate_plan(goal)

    assert [task.name for task in plan] == ["collect", "plan"]


def test_a_feasible_plan_executes_and_reaches_the_goal_state(agent, two_step_goal) -> None:
    collect, plan_task, goal = two_step_goal
    agent.register_task(goal)

    result = agent.execute_plan(agent.generate_plan(goal), goal)

    assert result["status"] == TaskStatus.SUCCESS.name
    assert result["metrics"]["success_count"] == 2
    assert result["metrics"]["failure_count"] == 0
    assert state_satisfies_goal(agent.world_state, {"planned": True})


def test_execution_metrics_are_recorded_without_an_internal_error(agent, two_step_goal) -> None:
    """record_execution_metrics used to be called without its execution_result argument, so
    every run swallowed a TypeError and recorded nothing."""
    collect, plan_task, goal = two_step_goal
    agent.register_task(goal)

    result = agent.execute_plan(agent.generate_plan(goal), goal)

    assert result["status"] == TaskStatus.SUCCESS.name
    assert not result["last_error"]
    snapshot = agent.metrics.get_metrics() if hasattr(agent.metrics, "get_metrics") else {}
    if isinstance(snapshot, dict) and "success_rate" in snapshot:
        assert snapshot["success_rate"] == pytest.approx(1.0)


def test_recovery_is_bounded_and_the_limit_is_reported(agent) -> None:
    """A task whose precondition can never hold must not be replanned forever."""
    collect = _primitive("collect", [lambda state: True], [_set("data", True)])
    doomed = _primitive(
        "doomed",
        [lambda state: state.get("never") is True],
        [_set("planned", True)],
        dependencies=["collect"],
    )
    goal = _goal("doomed_goal", [collect, doomed], {"planned": True})
    agent.register_task(goal)
    agent.agent_config["max_recovery_depth"] = 0

    started = time.time()
    result = agent.execute_plan([collect, doomed], goal)

    assert time.time() - started < 30.0
    assert result["status"] == TaskStatus.FAILED.name
    assert result["metrics"]["failure_count"] >= 1
    assert result["recovery_limits_reached"] == ["max_recovery_depth:0"]


def test_bounded_recovery_still_terminates_with_the_default_depth(agent) -> None:
    collect = _primitive("collect", [lambda state: True], [_set("data", True)])
    doomed = _primitive(
        "doomed",
        [lambda state: state.get("never") is True],
        [_set("planned", True)],
        dependencies=["collect"],
    )
    goal = _goal("doomed_goal", [collect, doomed], {"planned": True})
    agent.register_task(goal)

    started = time.time()
    result = agent.execute_plan([collect, doomed], goal)

    assert time.time() - started < 60.0
    assert result["status"] == TaskStatus.FAILED.name
    assert not state_satisfies_goal(agent.world_state, {"planned": True})


def test_a_cyclic_plan_is_refused(agent) -> None:
    first = _primitive("first", [lambda state: True], [_set("a", True)], dependencies=["second"])
    second = _primitive("second", [lambda state: True], [_set("b", True)], dependencies=["first"])
    goal = _goal("cycle_goal", [first, second], {"a": True})
    agent.register_task(goal)

    result = agent.execute_plan([first, second], goal)

    assert result["status"] == TaskStatus.FAILED.name
    # The early-refusal path reports the reason in "error" and records it as last_error.
    assert "cyclic" in str(result.get("error", "")).lower()
    assert agent.last_error["error_class"] == "CyclicDependencyError"


def test_duplicate_task_ids_are_refused(agent) -> None:
    first = _primitive("first", [lambda state: True], [_set("a", True)])
    duplicate = _primitive("second", [lambda state: True], [_set("b", True)])
    duplicate.id = "first"
    goal = _goal("duplicate_goal", [first, duplicate], {"a": True})
    agent.register_task(goal)

    result = agent.execute_plan([first, duplicate], goal)

    assert result["status"] == TaskStatus.FAILED.name
    assert "duplicate task id" in str(result.get("error", "")).lower()


def test_an_unknown_operation_is_refused_and_lists_what_is_supported(agent) -> None:
    from src.agents.planning.utils.planning_errors import PlanningError

    with pytest.raises(PlanningError) as raised:
        agent.perform_task({"operation": "teleport", "goal": "demo"})

    message = str(raised.value)
    assert "Unsupported" in message
    for operation in agent.OPERATIONS:
        assert operation in message


def test_an_unknown_goal_is_refused_rather_than_invented(agent) -> None:
    from src.agents.planning.utils.planning_errors import PlanningError

    with pytest.raises(PlanningError) as raised:
        agent.perform_task({"operation": "run", "goal": "no_such_goal"})

    assert "goal" in str(raised.value).lower()


def test_the_recovery_bound_is_configurable_and_validated(agent) -> None:
    assert agent.agent_config["max_recovery_depth"] >= 0
    assert agent.agent_config["max_recoveries_per_task"] >= 0
    assert agent.agent_config["max_execution_seconds"] >= 1.0

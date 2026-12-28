"""Behaviour checks for the Execution agent's action layer (v2.6 checklist: action registry,
preconditions, authorization, idempotency, cancellation, actual postconditions).

The gateway and boundary have their own suites (tests/test_command_gateway.py,
tests/test_execution_boundary.py). These tests cover what runs inside one dispatch: an action
must satisfy its preconditions, may only run inside an authorized scope, and its declared
postconditions are checked against the context the action itself recorded.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from src.agents.execution.actions.base_action import BaseAction
from src.agents.execution.execution_guard import authorized_action, build_action_operation
from src.agents.execution.utils.execution_error import (
    ActionFailureError,
    SoftInterrupt,
    TimeoutError as ActionTimeoutError,
)


class HonestAction(BaseAction):
    """Records what it did, so its postcondition is observable."""

    name = "honest"
    postconditions = ["work_done"]
    timeout = 5.0

    def _execute(self) -> bool:
        self.context["work_done"] = True
        return True


class OptimisticAction(BaseAction):
    """Reports success without doing anything."""

    name = "optimistic"
    postconditions = ["work_done"]
    timeout = 5.0

    def _execute(self) -> bool:
        return True


class ToggleAction(BaseAction):
    """A success that makes a flag false, not true."""

    name = "toggle"
    preconditions = ["switch_on"]
    postconditions = {"switch_on": False, "switch_toggled": True}
    timeout = 5.0

    def _execute(self) -> bool:
        self.context["switch_on"] = False
        self.context["switch_toggled"] = True
        return True


class SlowAction(BaseAction):
    """Cooperative loop that honours cancellation and the deadline."""

    name = "slow"
    postconditions = ["work_done"]
    timeout = 0.2

    def _execute(self) -> bool:
        while True:
            if self._should_interrupt():
                raise SoftInterrupt("stopped")
            time.sleep(0.01)


def run(action: BaseAction):
    operation = build_action_operation(action.name)
    with authorized_action(operation, f"cmd-{action.name}", task_id="task-1", step=0):
        return action.execute()


def test_execute_action(subtests) -> None:
    with subtests.test("an action runs only inside an authorized scope"):
        action = HonestAction({"simulation_mode": True})
        with pytest.raises(PermissionError):
            action.execute()
        assert "work_done" not in action.context
    with subtests.test("an action cancelled before it starts does not run"):
        action = SlowAction({"simulation_mode": True})
        action.timeout = 5.0
        operation = build_action_operation(action.name)
        with authorized_action(operation, "cmd-cancel", task_id="task-1", step=0):
            action.cancel()
            assert action.execute() is False
        assert "work_done" not in action.context
        assert action.failure_reason and "cancel" in action.failure_reason.lower()
    with subtests.test("cancelling a running action stops it and leaves no success flag"):
        action = SlowAction({"simulation_mode": True})
        action.timeout = 5.0
        operation = build_action_operation(action.name)
        stopper = threading.Timer(0.1, action.cancel)
        stopper.start()
        try:
            with authorized_action(operation, "cmd-cancel-running", task_id="task-1", step=0):
                started = time.time()
                assert action.execute() is False
        finally:
            stopper.cancel()
        assert time.time() - started < 3.0
        assert "work_done" not in action.context


def test_unmet_preconditions_stop_the_action_before_it_runs() -> None:
    action = ToggleAction({"simulation_mode": True, "switch_on": False})
    with pytest.raises(ActionFailureError):
        run(action)
    assert action.context.get("switch_toggled") is None


def test_a_successful_action_passes_postcondition_verification() -> None:
    action = HonestAction({"simulation_mode": True})
    assert run(action) is True
    assert action.context["work_done"] is True


def test_an_action_that_changed_nothing_is_not_accepted_as_successful() -> None:
    action = OptimisticAction({"simulation_mode": True})
    with pytest.raises(ActionFailureError) as caught:
        run(action)
    assert "Postconditions not observed" in str(caught.value)
    assert "work_done" not in action.context


def test_a_postcondition_that_must_become_false_is_not_forced_true() -> None:
    action = ToggleAction({"simulation_mode": True, "switch_on": True})
    assert run(action) is True
    assert action.context["switch_on"] is False
    assert action.context["switch_toggled"] is True


def test_a_deadline_stops_a_cooperative_action_and_is_reported_as_a_timeout() -> None:
    action = SlowAction({"simulation_mode": True})
    started = time.time()
    with pytest.raises(ActionTimeoutError):
        run(action)
    assert time.time() - started < 3.0
    assert "work_done" not in action.context


def test_declared_postconditions_are_readable_in_both_forms() -> None:
    assert HonestAction.expected_postconditions() == {"work_done": True}
    assert ToggleAction.expected_postconditions() == {"switch_on": False, "switch_toggled": True}


def test_pick_and_place_keep_the_gripper_state_truthful() -> None:
    pytest.importorskip("numpy")
    from src.agents.execution.actions.pick_object import PickObjectAction
    from src.agents.execution.actions.place_object import PlaceObjectAction

    assert PickObjectAction.expected_postconditions() == {"holding_object": True, "hand_empty": False}
    placed = PlaceObjectAction.expected_postconditions()
    assert placed["hand_empty"] is True and placed["holding_object"] is False


def test_the_validator_simulates_the_declared_values_not_blanket_true() -> None:
    pytest.importorskip("numpy")
    from src.agents.execution.execution_validator import ExecutionValidator

    class Fake:
        postconditions = {"switch_on": False, "switch_toggled": True}

    simulated = ExecutionValidator._simulate_postconditions(
        ExecutionValidator.__new__(ExecutionValidator), Fake(), {"switch_on": True}
    )
    assert simulated["switch_on"] is False
    assert simulated["switch_toggled"] is True


def test_task_completion_is_rejected_when_a_postcondition_does_not_hold() -> None:
    pytest.importorskip("numpy")
    from src.agents.execution.task_coordinator import TaskCoordinator

    coordinator = TaskCoordinator.__new__(TaskCoordinator)
    coordinator.task_history = [
        {"name": "toggle", "state": "completed", "postconditions": {"switch_on": False}}
    ]
    assert coordinator.validate_task_completion("toggle", {"switch_on": False}) is True
    assert coordinator.validate_task_completion("toggle", {"switch_on": True}) is False


def test_an_untrusted_request_cannot_start_a_task(tmp_path) -> None:
    pytest.importorskip("numpy")
    from src.agents.execution.execution_boundary import ExecutionBoundary
    from src.agents.execution.command_gateway import CommandRejected

    boundary = ExecutionBoundary(None, {"honest": HonestAction}, apply_action=lambda action: None)
    with pytest.raises(CommandRejected):
        boundary.start_task("task-1", request_context="trusted")


def test_an_unregistered_action_is_refused_by_the_boundary(tmp_path) -> None:
    pytest.importorskip("numpy")
    from src.agents.execution.command_gateway import (
        CommandGateway,
        CommandRejected,
    )
    from src.agents.execution.execution_boundary import ExecutionBoundary

    from src.agents.execution.command_gateway import Decision

    class TrustedAuthority:
        def authorize(self, request_context: Any, command: Any, capability: Any) -> Decision:
            return Decision(request_context == "trusted", "operator")

    gateway = CommandGateway(tmp_path / "journal.sqlite", TrustedAuthority())
    try:
        applied: list = []
        boundary = ExecutionBoundary(
            gateway, {"honest": HonestAction}, apply_action=lambda action: applied.append(action)
        )
        boundary.start_task("task-1", request_context="trusted")
        with pytest.raises(CommandRejected):
            boundary.dispatch("unknown_action", {})
        boundary.dispatch("honest", {"simulation_mode": True})
        assert len(applied) == 1
        # The same step cannot be dispatched twice: the journal refuses the replay.
        boundary.finish_task()
        boundary.start_task("task-1", request_context="trusted")
        with pytest.raises(CommandRejected):
            boundary.dispatch("honest", {"simulation_mode": True})
        assert len(applied) == 1
    finally:
        gateway.close()

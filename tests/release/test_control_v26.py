"""Closed-loop behaviour of the Control agent (v2.6 checklist: closed-loop stability within the
declared envelope, actuator saturation, delay/noise, disturbance rejection, fail-safe fallback).

The plant is simulated here, outside the agent, so the loop is checked against the state this
test computes itself rather than against the agent's own account of it.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from tests.agents.control_fixtures import (  # noqa: E402
    DOUBLE_INTEGRATOR, LQR1, LQR2, MPC2, NOISY_POSITION, PID_DINT, SCALAR_UNSTABLE,
    engine_with, observation,
)

TENANT = "t1"
A = np.array(DOUBLE_INTEGRATOR["A"], float)
B = np.array(DOUBLE_INTEGRATOR["B"], float)
VELOCITY_LIMIT = 1.0
INPUT_LIMIT = 1.0


def closed_loop(profile, start, *, steps=200, disturbance=None):
    """Run the agent's controller against a plant simulated in this test."""
    engine = engine_with(DOUBLE_INTEGRATOR)
    session = engine.initialize_controller(TENANT, {
        "system_id": "dint", "profile": profile, "mode": "simulation", "assume_applied": True,
    })["session_id"]
    state = np.array(start, float)
    inputs, states, last = [], [state.copy()], None
    for step in range(steps):
        last = engine.compute_input(TENANT, {
            "session_id": session,
            "observation": observation(step, state.tolist()),
            "reference": {"state": [0.0, 0.0]},
        })
        if last["input"] is None:
            break
        command = np.array(last["input"], float)
        inputs.append(command)
        state = A @ state + B @ command
        if disturbance is not None and step == disturbance[0]:
            state = state + np.array(disturbance[1], float)
        states.append(state.copy())
    return last, states, inputs


@pytest.mark.parametrize("profile", [LQR2, MPC2, PID_DINT])
def test_a_feasible_start_is_driven_to_the_reference(profile) -> None:
    final, states, inputs = closed_loop(profile, [1.0, 0.0])
    assert final["input"] is not None, final.get("reasons")
    assert np.linalg.norm(states[-1]) < 1e-6
    assert max(abs(float(command[0])) for command in inputs) <= INPUT_LIMIT + 1e-12
    assert max(abs(float(state[1])) for state in states) <= VELOCITY_LIMIT + 1e-12


def test_the_input_never_leaves_the_actuator_bounds_even_while_saturated() -> None:
    final, _, inputs = closed_loop(LQR2, [4.0, 0.0])
    assert inputs, "the controller produced no input at all"
    assert all(abs(float(command[0])) <= INPUT_LIMIT + 1e-12 for command in inputs)
    assert any(abs(float(command[0])) >= INPUT_LIMIT - 1e-9 for command in inputs)


def test_engine_with(subtests) -> None:
    with subtests.test("saturation withdraws the unconstrained stability claim"):
        engine = engine_with(DOUBLE_INTEGRATOR)
        session = engine.initialize_controller(TENANT, {
            "system_id": "dint", "profile": LQR2, "mode": "simulation", "assume_applied": True,
        })["session_id"]
        first = engine.compute_input(TENANT, {
            "session_id": session, "observation": observation(0, [4.0, 0.0]), "reference": {"state": [0.0, 0.0]},
        })
        assert first["saturated"] is True
        assert any("stability claim does not apply" in reason for reason in first["reasons"])
    with subtests.test("an estimator without a prior is refused rather than assumed"):
        from src.agents.control.utils.control_errors import ControlValidationError

        engine = engine_with(NOISY_POSITION)
        with pytest.raises(ControlValidationError):
            engine.initialize_controller(TENANT, {
                "system_id": "noisy", "profile": LQR2, "mode": "simulation", "assume_applied": True,
            })
    with subtests.test("stability of an unstable plant is reported honestly"):
        engine = engine_with(SCALAR_UNSTABLE, tenant="t2")
        plain = engine.analyze_stability("t2", {"system_id": "unstable"})
        assert plain["open_loop"]["open_loop_stable"] is False
        assert plain["open_loop"]["spectral_radius"] > 1.0

        with_controller = engine.analyze_stability("t2", {"system_id": "unstable", "profile": LQR1})
        closed = with_controller["closed_loop"]
        assert closed["linear_loop_stable"] is True
        assert closed["closed_loop_spectral_radius"] < 1.0
        # The claim is about the unconstrained loop, and says so.
        assert "unconstrained nominal loop only" == closed["stability_claim"]


def test_an_input_that_would_leave_the_envelope_is_refused_and_named() -> None:
    final, states, _ = closed_loop(LQR2, [4.0, 0.0])
    # Stopping from 4 m within +-1 m/s is not possible with |u| <= 1: the loop must refuse.
    assert final["input"] is None
    assert final["status"] == "rejected"
    assert any(reason.startswith("constraint_violation:") for reason in final["reasons"])
    assert max(abs(float(state[1])) for state in states) <= VELOCITY_LIMIT + 1e-12


def test_an_infeasible_start_is_reported_as_infeasible_not_solved() -> None:
    final, _, inputs = closed_loop(MPC2, [4.0, 0.0])
    assert inputs == []
    assert final["status"] == "infeasible"
    assert final["reasons"] == ["qp_infeasible"]


def test_a_disturbance_is_rejected() -> None:
    final, states, _ = closed_loop(LQR2, [0.0, 0.0], disturbance=(20, [0.5, 0.0]))
    assert final["input"] is not None, final.get("reasons")
    assert np.linalg.norm(states[21]) > 0.4  # the kick landed
    assert np.linalg.norm(states[-1]) < 1e-6  # and was driven out again


def test_the_estimator_tracks_a_noisy_measurement() -> None:
    rng = np.random.default_rng(7)
    engine = engine_with(NOISY_POSITION)
    profile = {**LQR2, "estimator": {"x0": [1.0, 0.0], "P0": [[0.1, 0], [0, 0.1]]}}
    session = engine.initialize_controller(TENANT, {
        "system_id": "noisy", "profile": profile, "mode": "simulation", "assume_applied": True,
    })["session_id"]
    plant_a = np.array(NOISY_POSITION["A"], float)
    plant_b = np.array(NOISY_POSITION["B"], float)
    output = np.array(NOISY_POSITION["C"], float)

    state = np.array([1.0, 0.0])
    errors = []
    for step in range(150):
        measured = float((output @ state)[0]) + rng.normal(0, 0.05)
        result = engine.compute_input(TENANT, {
            "session_id": session, "observation": observation(step, [measured]),
            "reference": {"state": [0.0, 0.0]},
        })
        assert result["input"] is not None, result.get("reasons")
        estimate = result.get("estimate") or {}
        if estimate.get("state"):
            errors.append(float(np.linalg.norm(np.array(estimate["state"], float) - state)))
        state = plant_a @ state + plant_b @ np.array(result["input"], float) + np.array([0.0, rng.normal(0, 0.01)])

    assert float(np.mean(errors[-50:])) < 0.1  # tracks within the measurement noise it is given
    assert float(np.linalg.norm(state)) < 0.2  # and the loop still settles near the reference


def test_an_advisory_session_cannot_actuate() -> None:
    from src.agents.control.utils.control_errors import ControlAuthorizationError

    engine = engine_with(DOUBLE_INTEGRATOR)
    session = engine.initialize_controller(TENANT, {
        "system_id": "dint", "profile": LQR2, "mode": "simulation", "assume_applied": True,
    })["session_id"]
    with pytest.raises(ControlAuthorizationError):
        engine.request_dispatch_authorization(TENANT, {"session_id": session})

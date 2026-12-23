"""Simulation against closed-form answers, and what it reports when a run says less than it seems to."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.base.modules.task_envelope import TaskRefused
from src.agents.simulation.simulation_models import CallableSimulationModel


@pytest.fixture(scope="module")
def agent():
    factory = AgentFactory()
    agent = factory.create("simulation")

    def decay(state, parameters, dt):
        return {"x": state["x"] * math.exp(-parameters["k"] * dt)}

    def walk(state, rng, interventions):
        state["log"].append(1)
        return {"x": state["x"] + rng.normal() + sum(item.payload for item in interventions), "log": state["log"]}

    def failing(state):
        raise ValueError("boom")

    agent.register_model(CallableSimulationModel(model_id="decay", transition_fn=decay))
    agent.register_model(CallableSimulationModel(model_id="walk", transition_fn=walk, stochastic=True))
    agent.register_model(CallableSimulationModel(model_id="failing", transition_fn=failing))
    yield agent
    factory.shutdown()


DECAY = {"model_id": "decay", "initial_state": {"x": 8.0}, "parameters": {"k": 0.5}, "time_step": 0.1}
WALK = {"model_id": "walk", "initial_state": {"x": 0.0, "log": []}, "actions": [None] * 9, "mode": "stochastic", "seed": 5}


def last(result):
    return result.trajectory.steps[-1].state["x"]


def test_known_dynamics_time_and_horizon(agent):
    result = agent.simulate({"operation": "rollout", **DECAY, "actions": [None] * 12_000, "horizon_time": 1000})
    assert result.trajectory.transition_count == 10_000 and result.trajectory.steps[-1].simulation_time == 1000.0
    short = agent.simulate({"operation": "rollout", **DECAY, "actions": [None] * 7})
    assert last(short) == pytest.approx(8 * math.exp(-0.35), rel=1e-12)
    assert last(agent.simulate({"operation": "replay", "model_id": "decay", "source_result": short})) == last(short)


def test_seeded_runs_repeat_and_do_not_touch_each_other(agent):
    start = WALK["initial_state"]
    first, second = (agent.simulate({"operation": "rollout", **WALK}) for _ in range(2))
    assert last(first) == last(second) and start == {"x": 0.0, "log": []}
    assert [len(step.state["log"]) for step in first.trajectory.steps] == list(range(10))
    assert last(agent.simulate({"operation": "replay", "model_id": "walk", "source_result": first})) == last(first)


def test_monte_carlo_of_a_random_walk(agent):
    batch = agent.simulate({"operation": "monte_carlo", **WALK, "options": {"sample_count": 2000}})
    ends = np.array([last(result) for result in batch.results])
    assert len(set(ends)) == 2000
    assert abs(ends.mean()) < 4 * 3 / math.sqrt(2000) and abs(ends.var(ddof=1) - 9) < 4 * 9 * math.sqrt(2 / 2000)


def test_a_counterfactual_differs_by_exactly_its_intervention(agent):
    outcome = agent.simulate({"operation": "counterfactual", **WALK, "interventions": [{"payload": 2.5, "step": 3}]})
    assert last(outcome.alternate) - last(outcome.baseline) == pytest.approx(2.5, abs=1e-12)


def test_an_intervention_without_effect_is_reported(agent):
    ignored = agent.simulate({"operation": "counterfactual", **DECAY, "actions": [None] * 3, "interventions": [{"payload": 1}]})
    assert "does not take interventions" in ignored.alternate.warnings[0] and not ignored.baseline.warnings
    late = agent.simulate({"operation": "counterfactual", **WALK, "interventions": [{"payload": 1, "step": 50, "intervention_id": "late"}]})
    assert "never applied" in late.alternate.warnings[0] and "late" in late.alternate.warnings[0]
    exact = agent.simulate({"operation": "rollout", **{**WALK, "actions": [None] * 1100}, "time_step": 0.1,
                            "interventions": [{"payload": 1, "time": 100.1}]})
    assert not exact.warnings


def test_a_batch_without_any_result_is_a_failure(agent):
    request = {"operation": "monte_carlo", **DECAY, "model_id": "failing", "actions": [None],
               "options": {"sample_count": 5, "continue_on_error": True}}
    with pytest.raises(Exception, match="every Monte Carlo sample failed"):
        agent.simulate(request)
    for count in (2.7, "many", True, 0):
        with pytest.raises(Exception, match="sample_count"):
            agent.simulate({**request, "options": {"sample_count": count}})


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), TaskRefused("cancelled")])
def test_a_stopped_batch_stops_even_when_failed_samples_are_allowed(agent, stop):
    calls = []

    def sample(sample_index):
        calls.append(sample_index)
        raise stop
    with pytest.raises(type(stop)):
        agent.rollout_engine.monte_carlo.run(sample, sample_count=20, continue_on_error=True)
    assert len(calls) == 1


# ------------------------------------------------------------------ what the numbers claim
def test_a_95_percent_interval_covers_the_truth_95_percent_of_the_time(agent):
    rng = np.random.default_rng(0)
    for size in (3, 5, 30):
        hits = 0
        for _ in range(4000):
            low, high = agent.analysis.summarize_distribution(rng.normal(size=size)).confidence_interval
            hits += low <= 0 <= high
        assert abs(hits / 4000 - 0.95) < 0.015, size
    assert agent.analysis.summarize_distribution([3.0]).confidence_interval is None


def test_convergence_is_reached_with_enough_samples_and_not_before(agent):
    rng = np.random.default_rng(1)

    def settled(values, **options):
        answer = agent.perform_task({"operation": "analysis", "options": {"kind": "convergence", "values": list(values), **options}})
        return answer["convergence"]["converged"]
    assert sum(settled(rng.normal(1, 1, 40_000)) for _ in range(20)) >= 18
    assert not any(settled(rng.normal(1, 1, 400)) for _ in range(20))
    assert settled([0.0] * 100) and not settled([0.0] * 10)
    assert not settled(np.linspace(1, 1.05, 100_000) + np.repeat([0, 1.0], [99_980, 20]))       # still moving at the end
    assert not settled(rng.normal(0, 1, 40_000)) and settled(rng.normal(0, 1, 40_000), absolute_tolerance=0.02)


@pytest.mark.parametrize("offset, scale", [(0, 1), (1000, 1), (-1e5, 1), (0, 1e-9)])
def test_sobol_indices_of_the_ishigami_function(agent, offset, scale):
    def model(x):
        return offset + scale * (np.sin(x[:, 0]) + 7 * np.sin(x[:, 1]) ** 2 + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0]))
    rng = np.random.default_rng(2)
    a, b = rng.uniform(-np.pi, np.pi, (2, 40_000, 3))
    hybrids = {}
    for column in range(3):
        mixed = a.copy()
        mixed[:, column] = b[:, column]
        hybrids[f"x{column + 1}"] = model(mixed).tolist()
    found = agent.simulate({"operation": "sensitivity", "options": {
        "method": "sobol", "y_a": model(a).tolist(), "y_b": model(b).tolist(), "y_ab": hybrids}})
    assert found.first_order == pytest.approx({"x1": 0.3139, "x2": 0.4424, "x3": 0.0}, abs=0.03)
    assert found.total_order == pytest.approx({"x1": 0.5576, "x2": 0.4424, "x3": 0.2437}, abs=0.03)


def test_a_constant_output_has_no_sobol_indices(agent):
    with pytest.raises(Exception, match="variance"):
        agent.analysis.sobol_indices([5.0] * 10, [5.0] * 10, {"x": [5.0] * 10})

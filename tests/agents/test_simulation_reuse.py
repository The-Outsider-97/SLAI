"""Opt-in reuse of stored simulation results: only for provably identical, reproducible runs of registered models."""
from __future__ import annotations

import numpy as np
import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.simulation import CallableSimulationModel, Intervention, SimulationMode, SimulationRequest
from src.agents.simulation.utils.simulation_helpers import NotFingerprintable, strict_fingerprint
from src.agents.simulation_agent import SimulationAgent


@pytest.fixture()
def agent():
    return SimulationAgent(SharedMemory(), AgentFactory())


def counting_model(model_id="decay", version="1", stochastic=False, calls=None):
    calls = calls if calls is not None else []

    def transition(state, action, parameters, rng, dt):
        calls.append(1)
        noise = float(rng.normal(0, 0.01)) if stochastic else 0.0
        return state * (1.0 - parameters.get("rate", 0.1) * dt) + (action or 0) + noise

    return CallableSimulationModel(transition, model_id=model_id, version=version, stochastic=stochastic), calls


def run(agent, *, model_id="decay", reuse=True, seed=7, state=10.0, rate=0.1, steps=20, **extra):
    request = SimulationRequest(initial_state=state, actions=[0.0] * steps, parameters={"rate": rate}, seed=seed, time_step=0.5, **extra)
    return agent.simulate({"operation": "rollout", "simulation": request, "model_id": model_id, "options": {"reuse": reuse}})


def final(result):
    return result.trajectory.steps[-1].state


def test_an_identical_seeded_request_is_served_without_running_the_model(agent):
    model, calls = counting_model()
    agent.register_model(model)
    first = run(agent)
    executed = len(calls)
    second = run(agent)
    assert len(calls) == executed and executed > 0
    assert final(second) == final(first)
    assert second.run_id != first.run_id
    note = second.metadata["reuse"]
    assert note["reused"] is True and note["reused_from_run_id"] == first.run_id and note["original_duration_seconds"] >= 0
    assert "reuse" not in first.metadata
    assert agent.capabilities()["result_reuse"]["hits"] == 1


def test_reuse_requires_the_request_to_opt_in(agent):
    model, calls = counting_model()
    agent.register_model(model)
    run(agent, reuse=False)
    before = len(calls)
    run(agent, reuse=False)
    assert len(calls) == 2 * before
    assert agent.capabilities()["result_reuse"]["hits"] == 0


@pytest.mark.parametrize("change", [dict(state=10.5), dict(rate=0.2), dict(seed=8), dict(steps=21)])
def test_any_change_to_the_inputs_is_a_miss(agent, change):
    model, calls = counting_model()
    agent.register_model(model)
    base = run(agent)
    count = len(calls)
    other = run(agent, **change)
    assert len(calls) > count and "reuse" not in other.metadata
    assert final(other) != final(base) or change.get("steps") == 21 or change.get("seed") == 8


def test_changing_interventions_is_a_miss_but_their_generated_ids_do_not_matter(agent):
    model, calls = counting_model()
    agent.register_model(model)
    run(agent, interventions=(Intervention(payload=1.0, step=3),))
    count = len(calls)
    again = run(agent, interventions=(Intervention(payload=1.0, step=3),))      # new auto-generated intervention id
    assert len(calls) == count and again.metadata["reuse"]["reused"]
    different = run(agent, interventions=(Intervention(payload=2.0, step=3),))
    assert len(calls) > count and "reuse" not in different.metadata


def test_re_registering_a_model_invalidates_stored_results(agent):
    first_model, first_calls = counting_model()
    agent.register_model(first_model)
    run(agent)
    second_model, second_calls = counting_model()                               # same id and version, different object
    agent.register_model(second_model, replace=True)
    result = run(agent)
    assert second_calls and "reuse" not in result.metadata
    agent.unregister_model("decay")
    third, third_calls = counting_model()
    agent.register_model(third)
    run(agent)
    assert third_calls


def test_a_new_model_version_is_a_miss(agent):
    v1, _ = counting_model(version="1")
    agent.register_model(v1)
    run(agent)
    v2, calls = counting_model(version="2")
    agent.register_model(v2, replace=True)
    assert "reuse" not in run(agent).metadata and calls


def test_unseeded_stochastic_runs_are_never_reused(agent):
    model, calls = counting_model(model_id="noisy", stochastic=True)
    agent.register_model(model)
    stochastic = dict(model_id="noisy", mode=SimulationMode.STOCHASTIC)
    run(agent, seed=None, **stochastic)
    count = len(calls)
    run(agent, seed=None, **stochastic)
    assert len(calls) == 2 * count
    seeded = run(agent, seed=3, **stochastic)
    again = run(agent, seed=3, **stochastic)
    assert again.metadata["reuse"]["reused"] and final(again) == final(seeded)


def test_requests_with_callables_or_budgets_are_never_reused(agent):
    model, calls = counting_model()
    agent.register_model(model)
    run(agent, termination_condition=lambda state, step, time: False)
    count = len(calls)
    run(agent, termination_condition=lambda state, step, time: False)
    assert len(calls) == 2 * count
    before = len(calls)
    run(agent, timeout_seconds=60.0)
    per_run = len(calls) - before
    run(agent, timeout_seconds=60.0)
    assert len(calls) == before + 2 * per_run


def test_inline_models_are_not_reused(agent):
    model, calls = counting_model()
    request = SimulationRequest(initial_state=1.0, actions=[0.0] * 5, seed=1, time_step=0.5)
    for _ in range(2):
        agent.simulate({"operation": "rollout", "simulation": request, "model": model, "options": {"reuse": True}})
    assert len(calls) == 10


def test_a_reused_result_is_independent_of_the_stored_one(agent):
    def transition(state, action):
        return {"x": state["x"] + 1, "history": state["history"] + [state["x"]]}
    agent.register_model(CallableSimulationModel(transition, model_id="dict-model"))
    request = SimulationRequest(initial_state={"x": 0, "history": []}, actions=[None] * 4, seed=1, time_step=1.0)
    agent.simulate({"operation": "rollout", "simulation": request, "model_id": "dict-model", "options": {"reuse": True}})
    second = agent.simulate({"operation": "rollout", "simulation": request, "model_id": "dict-model", "options": {"reuse": True}})
    final(second)["history"].append("tampered")
    third = agent.simulate({"operation": "rollout", "simulation": request, "model_id": "dict-model", "options": {"reuse": True}})
    assert "tampered" not in final(third)["history"]


def test_the_capacity_is_bounded_and_zero_disables_reuse():
    small = SimulationAgent(SharedMemory(), AgentFactory(), config={"result_reuse_max_entries": 2})
    model, calls = counting_model()
    small.register_model(model)
    for seed in (1, 2, 3):
        run(small, seed=seed)
    assert small.capabilities()["result_reuse"]["entries"] == 2
    off = SimulationAgent(SharedMemory(), AgentFactory(), config={"result_reuse_max_entries": 0})
    other, other_calls = counting_model()
    off.register_model(other)
    run(off)
    count = len(other_calls)
    run(off)
    assert len(other_calls) == 2 * count and off.capabilities()["result_reuse"]["hits"] == 0


# ----------------------------------------------------------------------------- strict fingerprint
def test_fingerprint_distinguishes_values_that_print_alike():
    class A:
        def __repr__(self): return "same"
    with pytest.raises(NotFingerprintable):
        strict_fingerprint(A())
    assert strict_fingerprint(1) != strict_fingerprint(1.0) != strict_fingerprint("1") != strict_fingerprint(True)
    assert strict_fingerprint({"a": 1, "b": 2}) == strict_fingerprint({"b": 2, "a": 1})
    assert strict_fingerprint([1, 2]) != strict_fingerprint((1, 2))
    assert strict_fingerprint(np.array([1.0, 2.0])) != strict_fingerprint(np.array([1.0, 2.0], dtype=np.float32))
    assert strict_fingerprint(np.zeros((2, 3))) != strict_fingerprint(np.zeros((3, 2)))
    assert strict_fingerprint(0.1 + 0.2) != strict_fingerprint(0.3)
    with pytest.raises(NotFingerprintable):
        strict_fingerprint(np.array([object()], dtype=object))
    with pytest.raises(NotFingerprintable):
        strict_fingerprint({(1, 2): 3})


def test_cache_snapshots_are_private_and_unpicklable_results_still_work():
    from src.agents.simulation.simulation_memory import ResultReuseCache

    cache = ResultReuseCache(4)
    plain = {"steps": [1.0, 2.0], "meta": {"k": "v"}}
    cache.put("a", plain)
    plain["steps"].append(3.0)                               # the caller keeps changing its own object
    first = cache.get("a")
    first["steps"].append(99.0)                              # and a reader changes the copy it received
    assert cache.get("a") == {"steps": [1.0, 2.0], "meta": {"k": "v"}}

    local = {"callback": (lambda: 1), "values": [1, 2]}      # a local lambda cannot be pickled: deep copy keeps it working
    cache.put("b", local)
    again = cache.get("b")
    assert again["values"] == [1, 2] and again is not local and again["values"] is not local["values"]

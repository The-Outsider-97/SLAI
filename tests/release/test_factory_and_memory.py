"""Factory start cost, capability routing, and shared-memory accounting."""
from __future__ import annotations

import subprocess
import sys

import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.factory.utils.factory_errors import AgentInitializationError, AgentSelectionError


@pytest.fixture
def factory():
    factory = AgentFactory(config={"agent_factory": {"probe_torch_runtime": True}})
    yield factory
    factory.shutdown()


def test_starting_the_factory_does_not_import_torch():
    code = ("import sys, logging; logging.disable(50)\nfrom src.agents.agent_factory import AgentFactory\n"
            "f = AgentFactory(); f.capability_matrix(); f.create('simulation')\nprint('torch' in sys.modules)")
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=120)
    assert done.stdout.strip().endswith("False"), done.stderr[-1500:]


def test_a_broken_torch_blocks_only_agents_that_need_it(factory, monkeypatch):
    monkeypatch.setattr(factory, "_load_torch_runtime", lambda: {"status": "unavailable", "error": "OSError: c10.dll"})
    factory._torch_verified = False
    with pytest.raises(AgentInitializationError, match="torch required"):
        factory.create("alignment")
    factory.create("simulation")
    assert factory.capability_matrix()["alignment"]["availability"].startswith("unavailable")


def test_missing_package_is_named_and_recoverable(factory, monkeypatch):
    monkeypatch.setitem(factory.DEFAULT_REQUIREMENTS, "simulation", {"slai_package_that_is_not_there": "the-package"})
    with pytest.raises(AgentInitializationError, match="the-package"):
        factory.create("simulation")
    monkeypatch.setitem(factory.DEFAULT_REQUIREMENTS, "simulation", {})
    assert factory.create("simulation")


def test_routing_by_action_rejects_with_reasons(factory):
    assert factory.find_capable_agents("generate_plan") == ["planning"]
    chosen = factory.route_agent(["simulation", "governance"], {}, required_action="compliance_report", create_if_missing=False)
    assert chosen == "governance"
    with pytest.raises(AgentSelectionError) as failure:
        factory.route_agent(["simulation", "stem"], {}, required_action="generate_plan", create_if_missing=False)
    assert set(failure.value.context["rejected"]) == {"simulation", "stem"}


def test_routing_skips_an_unavailable_agent(factory):
    identity = factory._get_metadata("planning").identity
    factory.unavailable_agents[identity] = "disabled for this test"
    with pytest.raises(AgentSelectionError) as failure:
        factory.route_agent(["planning"], {}, required_action="generate_plan", create_if_missing=False)
    assert failure.value.context["rejected"]["planning"] == "disabled for this test"


def test_a_write_measures_only_the_value_it_adds(monkeypatch):
    memory = SharedMemory()
    memory.clear_all()
    measured = []
    original = SharedMemory._calculate_size
    monkeypatch.setattr(SharedMemory, "_calculate_size", lambda self, value: measured.append(value) or original(self, value))
    for i in range(30):
        memory.set("release:counter", {"i": i})
    assert len(measured) == 30


def test_memory_accounting_stays_exact_through_overwrites_and_deletes():
    memory = SharedMemory()
    memory.clear_all()
    for i in range(40):
        memory.set(f"release:k{i % 4}", list(range(i)))
    exact = sum(memory._calculate_key_size_locked(key) for key in memory._data)
    assert memory.current_memory == exact == sum(memory._size_by_key.values())
    memory.delete("release:k1")
    assert memory.current_memory == sum(memory._calculate_key_size_locked(key) for key in memory._data)
    assert "release:k1" not in memory._version_sizes


def test_an_empty_injected_memory_is_still_the_callers():
    """An empty memory is falsy, so ``given or default`` silently swapped it for a private one."""
    from src.agents.financial.financial_memory import FinancialMemory
    from src.agents.financial_agent import FinancialAgent

    memory = FinancialMemory()
    assert not memory
    assert FinancialAgent(shared_memory=SharedMemory(), agent_factory=None, memory=memory).memory is memory


def _agents_with_own_shutdown():
    import ast
    from pathlib import Path

    for name, spec in sorted(AgentFactory.DEFAULT_AGENT_SPECS.items()):
        tree = ast.parse(Path(spec["module_path"].replace(".", "/") + ".py").read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == spec["class_name"]:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "shutdown":
                        yield pytest.param(name, ast.unparse(item), id=name)


@pytest.mark.parametrize("name, source", _agents_with_own_shutdown())
def test_shutdown_does_not_skip_its_work_when_the_factory_has_already_said_stopping(name, source):
    assert "RuntimeLifecycle.STOPPING, RuntimeLifecycle.STOPPED}" not in source, "use BaseAgent._begin_shutdown()"


def test_release_through_the_factory_runs_the_cleanup_once(factory, monkeypatch):
    agent = factory.create("execution")
    closed = []
    original = agent.execution_memory.close
    monkeypatch.setattr(agent.execution_memory, "close", lambda: closed.append(True) or original())
    assert factory.release_instance(agent)
    agent.shutdown()
    assert closed == [True]
    assert agent.runtime_status()["lifecycle"] == "stopped"


def test_metric_history_is_bounded_and_its_cost_does_not_grow():
    from src.agents.base.light_metric_store import LightMetricStore

    store = LightMetricStore()
    store.max_records_per_metric = 20
    searches = []
    original = store._memory.search
    store._memory.search = lambda **kwargs: searches.append(1) or original(**kwargs)
    for i in range(100):
        store.record_value("latency", float(i), category="release")
    assert len(searches) <= 1
    kept = original(namespace="lm_metrics", key_prefix="values/release/latency/", limit=1000)
    assert len(kept) == 20
    assert sorted(entry.value for entry in kept) == [float(i) for i in range(80, 100)]


def test_observability_calls_do_not_slow_down_as_reports_accumulate(factory):
    import statistics
    import time

    agent = factory.create("observability", shared_memory=SharedMemory())
    took = []
    for _ in range(120):
        start = time.perf_counter()
        agent.execute({"task_name": "release"})
        took.append(time.perf_counter() - start)
    # Reports themselves grow to their configured window, so some increase is expected; the defect was a factor of about 30.
    assert statistics.median(took[-20:]) < 8 * statistics.median(took[5:25])


def test_two_spatial_agents_do_not_share_a_world(factory):
    def sphere(entity_id):
        return {"operation": "upsert_entity", "entity": {
            "entity_id": entity_id, "position": [0, 0, 0], "geometry": {"type": "sphere", "center": [0, 0, 0], "radius": 1.0}}}

    first = factory.create("spatial", config={"project": "one"})
    second = factory.create("spatial", config={"project": "two"})
    assert first is not second
    first.perform_task(sphere("a"))
    second.perform_task(sphere("b"))
    assert second.perform_task({"operation": "collision_pairs"})["result"]["objects"] == 1


def test_events_of_parallel_tasks_are_all_kept_and_only_new_ones_are_measured(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from src.agents.collaborative.shared_memory import SharedMemory

    memory = SharedMemory()
    memory.delete("events:test") if hasattr(memory, "delete") else None
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: memory.append_event("events:test", {"n": n}, limit=500), range(300)))
    assert sorted(event["n"] for event in memory.get("events:test")) == list(range(300))
    measured = []
    original = SharedMemory._calculate_size
    monkeypatch.setattr(SharedMemory, "_calculate_size", lambda self, value: measured.append(value) or original(self, value))
    memory.append_event("events:test", {"n": 300}, limit=100)
    assert measured == [{"n": 300}]
    assert [event["n"] for event in memory.get("events:test")][-1] == 300 and len(memory.get("events:test")) == 100

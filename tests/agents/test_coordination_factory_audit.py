"""Coordination/factory contracts: real components with isolated local probes."""
from types import SimpleNamespace

import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.orchestrator_agent import OrchestratorAgent
from src.agents.collaborative.collaboration_manager import CollaborationManager
from src.agents.collaborative.reliability import ReliabilityManager, RetryPolicy
from src.agents.collaborative.registry import AgentRegistry
from src.agents.collaborative.task_router import TaskRouter


class Memory:
    def __init__(self):
        self.data = {}
    def get(self, key, default=None):
        return self.data.get(key, default)
    def set(self, key, value, **kwargs):
        self.data[key] = value
    def append(self, key, value, **kwargs):
        self.data.setdefault(key, []).append(value)


def factory(**options):
    return AgentFactory(config={"auto_register_default_agents": False,
        "probe_torch_runtime": False, "discovery_enabled": False,
        "publish_observability_events": False, **options})


def test_signature_cache_tracks_class_identity():
    owner = factory()
    def first(self, old_argument): pass
    def second(self, new_argument): pass
    a = type("Reloaded", (), {"__init__": first})
    b = type("Reloaded", (), {"__init__": second})
    try:
        owner._get_constructor_signature(a)
        assert "new_argument" in owner._get_constructor_signature(b)["params"]
    finally:
        owner.shutdown()


def test_disabling_signature_cache_reinspects_changed_constructor():
    owner = factory(cache_constructor_signatures=False)
    class Dynamic:
        def __init__(self, before): pass
    try:
        owner._get_constructor_signature(Dynamic)
        def replacement(self, after): pass
        Dynamic.__init__ = replacement
        assert "after" in owner._get_constructor_signature(Dynamic)["params"]
    finally:
        owner.shutdown()


def test_telemetry_callback_cannot_turn_completed_operation_into_failure():
    reliability = ReliabilityManager(retry_policy=RetryPolicy(max_attempts=3, sleep_enabled=False))
    calls = []
    def operation():
        calls.append("executed")
        return {"status": "success", "value": 7}
    def callback(record):
        raise OSError("audit sink unavailable")
    result = reliability.execute("worker", operation, on_attempt=callback, sleep=False)
    assert result["value"] == 7
    assert calls == ["executed"]
    assert reliability.last_execution("worker")["status"] == "success"


def test_non_idempotent_operation_is_not_replayed_after_ambiguous_failure():
    reliability = ReliabilityManager(retry_policy=RetryPolicy(max_attempts=3, sleep_enabled=False))
    calls = []
    def operation():
        calls.append("side_effect")
        raise RuntimeError("response lost after mutation")
    with pytest.raises(RuntimeError):
        reliability.execute("worker", operation, sleep=False)
    assert calls == ["side_effect"]


def test_explicit_idempotent_operation_retains_bounded_retry():
    reliability = ReliabilityManager(retry_policy=RetryPolicy(max_attempts=3, sleep_enabled=False))
    calls = []
    def operation():
        calls.append("attempt")
        if len(calls) < 3:
            raise RuntimeError("transient")
        return {"status": "success"}
    operation.execution_is_idempotent = True
    assert reliability.execute("worker", operation, sleep=False)["status"] == "success"
    assert len(calls) == 3


@pytest.mark.parametrize("result", [None, False, {"status": "failed"},
    {"status": "blocked"}, {"success": False}, {"error": "denied"}])
def test_returned_failure_is_not_reliability_success(result):
    reliability = ReliabilityManager(retry_policy=RetryPolicy(max_attempts=3, sleep_enabled=False))
    with pytest.raises(Exception):
        reliability.execute("worker", lambda: result, sleep=False)
    assert reliability.last_execution("worker")["status"] != "success"


def manager_with_router(router):
    memory = Memory()
    registry = AgentRegistry(shared_memory=memory, auto_discover=False)
    return CollaborationManager(shared_memory=memory, registry=registry, router=router,
        config={"auto_discover_agents": False, "enable_contract_validation": False,
                "enable_policy_engine": False})


def test_manager_does_not_repeat_route_when_post_success_accounting_fails(monkeypatch):
    class Router:
        calls = 0
        def route(self, *args):
            self.calls += 1
            return {"status": "success", "value": 9}
        def last_route(self): return None
    router = Router()
    manager = manager_with_router(router)
    def fail(*args, **kwargs): raise OSError("history unavailable")
    monkeypatch.setattr(manager, "_store_task_record", fail)
    try:
        assert manager.run_task("compute", {"value": 1}, retries=3)["value"] == 9
        assert router.calls == 1
    finally:
        manager.shutdown()


def test_manager_does_not_claim_failed_router_output_succeeded():
    class Router:
        def route(self, *args): return {"status": "blocked", "reason": "policy"}
        def last_route(self): return None
    manager = manager_with_router(Router())
    try:
        result = manager.run_task("compute", {"value": 1})
        assert result["status"] == "blocked"
        assert manager.get_last_task()["status"] == "failed"
    finally:
        manager.shutdown()


def test_cancellation_is_propagated_without_trying_another_agent():
    memory = Memory()
    registry = AgentRegistry(shared_memory=memory, auto_discover=False)
    class Cancel:
        def execute(self, payload): raise KeyboardInterrupt("cancelled")
    class Other:
        calls = 0
        def execute(self, payload):
            self.calls += 1
            return {"status": "success"}
    other = Other()
    registry.register_instance("a", Cancel(), ["compute"])
    registry.register_instance("b", other, ["compute"])
    router = TaskRouter(registry=registry, shared_memory=memory,
        reliability_manager=ReliabilityManager(retry_policy=RetryPolicy(max_attempts=1)),
        config={"execution_method": "execute", "policy_evaluation_enabled": False,
                "contract_validation_enabled": False})
    with pytest.raises(KeyboardInterrupt):
        router.route("compute", {"value": 1})
    assert other.calls == 0


def test_orchestrator_rejects_private_action_before_instance_acquisition():
    calls = []
    class Factory:
        DEFAULT_AGENT_SPECS = {"worker": ()}
        def normalize_agent_type(self, name): return name
        def create(self, *args, **kwargs):
            calls.append("created")
            return SimpleNamespace(_erase=lambda: "erased")
    owner = OrchestratorAgent.__new__(OrchestratorAgent)
    owner.agent_factory = Factory()
    owner.shared_memory = Memory()
    owner.ttl_recycling = False
    with pytest.raises((ValueError, PermissionError)):
        owner._delegate_once("worker", "_erase", {})
    assert calls == []


def micro_owner():
    from src.agents.factory.factory_cache import FactoryCache
    owner = OrchestratorAgent.__new__(OrchestratorAgent)
    owner.cache = FactoryCache(max_size=32, default_ttl_seconds=60, name="micro_audit")
    return owner


def test_micro_results_cannot_poison_subsequent_requests():
    owner = micro_owner()
    first = owner._execute_micro_task("normalize_payload", {"payload": {" Key ": "value"}})
    first["normalized_data"]["key"] = "poisoned"
    assert owner._execute_micro_task("normalize_payload", {"payload": {" Key ": "value"}})["normalized_data"] == {"key": "value"}


def test_micro_cache_does_not_conflate_custom_mapping_representations():
    class Hidden(dict):
        def __repr__(self): return "<payload>"
    owner = micro_owner()
    owner._execute_micro_task("normalize_payload", {"payload": Hidden(x=1)})
    assert owner._execute_micro_task("normalize_payload", {"payload": Hidden(x=2)})["normalized_data"]["x"] == 2


def test_sanitization_cache_returns_detached_results():
    owner = micro_owner()
    first = owner._execute_micro_task("sanitize_payload", {"payload": {"key": " value "}})
    first["sanitized_data"]["key"] = "poisoned"
    assert owner._execute_micro_task("sanitize_payload", {"payload": {"key": " value "}})["sanitized_data"] == {"key": "value"}


def collaborative_owner():
    from src.agents.collaborative_agent import CollaborativeAgent
    return CollaborativeAgent(shared_memory=Memory(), config={
        "use_collaboration_manager": False, "initialize_local_policy_engine": False,
        "initialize_local_contract_registry": False, "shared_memory_enabled": False,
        "audit_enabled": False, "publish_status": False})


def test_facade_does_not_convert_manager_denial_into_local_assignment():
    owner = collaborative_owner()
    owner.collaboration_manager = SimpleNamespace(run_task=lambda *a, **k: {"status": "blocked"})
    try:
        result = owner.coordinate_tasks([{"id": "x", "type": "compute"}],
            {"worker": {"capabilities": ["compute"]}})
        assert result["status"] == "failed"
        assert result["delegated_count"] == 0
        assert result["assignments"]["x"]["status"] == "delegation_failed"
        assert owner.get_metrics()["delegated_tasks"] == 0
    finally:
        owner.collaboration_manager = None
        owner.shutdown()


def test_facade_does_not_fallback_after_ambiguous_dispatch_failure():
    owner = collaborative_owner()
    def failed(*a, **k): raise TimeoutError("completion unknown")
    owner.collaboration_manager = SimpleNamespace(run_task=failed)
    try:
        result = owner.coordinate_tasks([{"id": "x", "type": "compute"}],
            {"worker": {"capabilities": ["compute"]}})
        assert result["status"] != "success"
        assert result["assigned_count"] == 0
    finally:
        owner.collaboration_manager = None
        owner.shutdown()


def test_unassigned_coordination_cannot_claim_success():
    owner = collaborative_owner()
    try:
        result = owner.coordinate_tasks([{"id": "x", "type": "compute", "requirements": ["missing"]}],
            {"worker": {"capabilities": ["compute"]}})
        assert result["status"] == "failed"
        assert result["unassigned_count"] == 1
    finally:
        owner.shutdown()


def test_explicit_contract_denial_survives_evaluator_fail_open_setting():
    memory = Memory()
    registry = AgentRegistry(shared_memory=memory, auto_discover=False)
    calls = []
    class Worker:
        def execute(self, payload): calls.append(payload); return {"status": "success"}
    registry.register_instance("worker", Worker(), ["compute"])
    contract = SimpleNamespace(validate=lambda *a: {"valid": False, "errors": ["rejected"]})
    router = TaskRouter(registry=registry, shared_memory=memory, contract_registry=contract,
        config={"contract_validation_enabled": True, "fail_closed_on_contract_error": False})
    with pytest.raises(Exception):
        router.route("compute", {"value": 1})
    assert calls == []


@pytest.mark.parametrize("predictions", [[], [{}], [None],
    [{"success_probability": float("nan"), "latency_ms": None, "uncertainty_proxy": 0}],
    [{"success_probability": 1.2, "latency_ms": -1, "uncertainty_proxy": 0}]])
def test_invalid_learned_ranking_retains_baseline(tmp_path, predictions):
    from src.agents.collaborative.delegation_ranker import DelegationRankerStrategy
    baseline = [("worker", {"instance": object(), "capabilities": ["compute"]}, 0.75)]
    strategy = DelegationRankerStrategy(SimpleNamespace(name="probe", rank_agents=lambda *a: baseline),
        {"mode": "disabled", "event_db": tmp_path/"events.sqlite3"})
    strategy.mode = "active"
    strategy.model = SimpleNamespace(version="invalid-probe", predict=lambda rows: predictions)
    assert strategy.rank_agents({"worker": baseline[0][1]}, {}, {"task_type": "compute"}) == baseline


def register_probe(owner, monkeypatch, **classes):
    import sys
    from types import ModuleType
    from src.agents.factory.agent_meta_data import AgentMetaData
    module = ModuleType("src.agents._coordination_audit_probe")
    for name, cls in classes.items():
        setattr(module, cls.__name__, cls)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for name, cls in classes.items():
        owner.register_agent(AgentMetaData(name=name, class_name=cls.__name__, module_path=module.__name__, version="1.0.0"))


def test_factory_constructor_can_wait_for_independent_child_creation(monkeypatch):
    import threading
    owner = factory()
    children = []
    errors = []
    class Child:
        def execute(self, payload): return payload
    class Parent:
        def __init__(self):
            done = threading.Event()
            def create_child():
                try: owner.create("child")
                except Exception as exc: errors.append(exc)
                finally: done.set()
            worker = threading.Thread(target=create_child, daemon=True)
            children.append(worker)
            worker.start()
            if not done.wait(1):
                raise TimeoutError("factory lock blocked child construction")
        def execute(self, payload): return payload
    register_probe(owner, monkeypatch, child=Child, parent=Parent)
    try:
        assert isinstance(owner.create("parent"), Parent)
        assert errors == []
    finally:
        for worker in children: worker.join(2)
        owner.shutdown()


def test_factory_reuses_scope_and_releases_only_exact_ephemeral_instance(monkeypatch):
    owner = factory()
    closed = []
    class Probe:
        def __init__(self, shared_memory=None, config=None): self.shared_memory = shared_memory
        def execute(self, payload): return {"status": "success", "value": payload}
        def shutdown(self): closed.append(self)
    register_probe(owner, monkeypatch, worker=Probe)
    a, b = Memory(), Memory()
    try:
        shared = owner.create("worker", a)
        assert owner.create("worker", a) is shared
        other = owner.create("worker", b)
        assert other is not shared
        ephemeral = owner.create("worker", a, _ephemeral=True)
        assert ephemeral is not shared
        assert not owner.release_instance(shared, ephemeral_only=True)
        assert owner.release_instance(ephemeral, ephemeral_only=True)
        assert closed == [ephemeral]
        assert owner.create("worker", a) is shared
    finally:
        owner.shutdown()
    assert len(closed) == 3


def test_retry_limit_is_enforced_once_across_manager_router_and_reliability():
    memory = Memory()
    registry = AgentRegistry(shared_memory=memory, auto_discover=False)
    class Worker:
        execution_is_idempotent = True
        calls = 0
        def execute(self, payload): self.calls += 1; raise TimeoutError("transient")
    worker = Worker()
    registry.register_instance("worker", worker, ["compute"])
    reliability = ReliabilityManager(retry_policy=RetryPolicy(max_attempts=5, sleep_enabled=False))
    router = TaskRouter(registry=registry, shared_memory=memory, reliability_manager=reliability,
        config={"contract_validation_enabled": False, "policy_evaluation_enabled": False})
    manager = manager_with_router(router)
    try:
        with pytest.raises(Exception): manager.run_task("compute", {"value": 1}, retries=2)
        assert worker.calls == 2
    finally:
        manager.shutdown()


def test_duplicate_task_ids_are_rejected_before_delegation():
    owner = collaborative_owner()
    calls = []
    owner.collaboration_manager = SimpleNamespace(run_task=lambda *a, **k: calls.append(a) or {"status": "success"})
    try:
        result = owner.coordinate_tasks([{"id": "x", "type": "compute"}, {"id": "x", "type": "compute"}],
            {"worker": {"capabilities": ["compute"]}})
        assert result["status"] == "error"
        assert calls == []
    finally:
        owner.collaboration_manager = None
        owner.shutdown()


def test_cancelled_half_open_probe_releases_capacity():
    from src.agents.collaborative.reliability import CircuitBreakerConfig
    reliability = ReliabilityManager(retry_policy=RetryPolicy(max_attempts=1),
        breaker_config=CircuitBreakerConfig(failure_threshold=1, recovery_timeout_seconds=0))
    def failed(): raise RuntimeError("initial failure")
    with pytest.raises(RuntimeError): reliability.execute("worker", failed)
    def cancelled(): raise KeyboardInterrupt("cancelled")
    with pytest.raises(KeyboardInterrupt): reliability.execute("worker", cancelled)
    assert reliability.execute("worker", lambda: {"status": "success"}) == {"status": "success"}


def test_concurrent_shared_stats_updates_are_not_lost(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from src.agents.collaborative.shared_memory import SharedMemory
    from src.agents.collaborative.utils import collaborative_helpers as helpers
    memory = SharedMemory()
    key = "audit:concurrent_agent_stats"
    memory.set(key, {})
    original = helpers.update_agent_stats
    barrier = threading.Barrier(2)
    seen = threading.local()
    def synchronized(*a, **kw):
        if not getattr(seen, "used", False):
            seen.used = True
            barrier.wait(timeout=2)
        return original(*a, **kw)
    monkeypatch.setattr(helpers, "update_agent_stats", synchronized)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda _: helpers.record_agent_success(memory, "worker", stats_key=key), range(2)))
        assert memory.get(key)["worker"]["successes"] == 2
    finally:
        memory.delete(key)
        memory.close()


@pytest.fixture
def ranker_bundle(tmp_path, monkeypatch):
    import hashlib
    import json
    import torch
    from src.agents.collaborative.delegation_ranker import INPUT_DIM, SCHEMA
    monkeypatch.setenv("SLAI_MODEL_SOURCE", "local")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261204)
        net = torch.nn.Sequential(torch.nn.Linear(INPUT_DIM, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    checkpoint = tmp_path/"model.pt"
    torch.save(net.state_dict(), checkpoint)
    (tmp_path/"manifest.json").write_text(json.dumps({"sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "schema": SCHEMA, "input_dim": INPUT_DIM, "width": 4, "version": "untrained-test-fixture"}), encoding="utf-8")
    (tmp_path/"features.json").write_text(json.dumps({"mean": [0.0]*INPUT_DIM, "scale": [1.0]*INPUT_DIM}), encoding="utf-8")
    return tmp_path


def test_loading_real_ranker_artifact_preserves_rng_and_repeatable_cpu_predictions(ranker_bundle):
    import torch
    from src.agents.collaborative.delegation_ranker import DelegationRanker, INPUT_DIM
    state = torch.get_rng_state()
    ranker = DelegationRanker(ranker_bundle)
    assert torch.equal(torch.get_rng_state(), state)
    assert ranker.predict([[0.5]*INPUT_DIM]) == ranker.predict([[0.5]*INPUT_DIM])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0])
def test_ranker_rejects_invalid_preprocessing_scale(ranker_bundle, bad):
    import json
    from src.agents.collaborative.delegation_ranker import DelegationRanker
    path = ranker_bundle/"features.json"
    features = json.loads(path.read_text(encoding="utf-8"))
    features["scale"][0] = bad
    path.write_text(json.dumps(features), encoding="utf-8")
    with pytest.raises(ValueError): DelegationRanker(ranker_bundle)


def test_taxonomy_extraction_preserves_base_extension_hooks():
    from src.agents.base_agent import BaseAgent
    from src.agents.base.failure_taxonomy import DEFAULT_FAILURE_TAXONOMY
    values = [None, False, True, 0, [], "error: failed", {"status": "blocked"},
        {"result": {"status": "failed"}}, {"ok": True, "result": {"status": "failed"}},
        {"status_code": 404}, {"error": " "}, {"success": False}, {"status": "success"}]
    for value in values:
        assert BaseAgent._is_failure_result(value) == DEFAULT_FAILURE_TAXONOMY.is_failure_result(value)
    class Extended(BaseAgent):
        FAILURE_TAXONOMY = DEFAULT_FAILURE_TAXONOMY.with_statuses("custom_failure")
        @classmethod
        def _is_truthy_error_value(cls, value): return False if value == "ignored" else super()._is_truthy_error_value(value)
    assert Extended._is_failure_result({"result": {"status": "custom_failure"}})
    assert not Extended._is_failure_result({"error": "ignored"})


def test_real_factory_orchestrator_retries_same_idempotent_instance_and_releases_once(monkeypatch):
    owner = factory()
    created, closed = [], []
    class Probe:
        execution_is_idempotent = True
        def __init__(self): self.calls = 0; created.append(self)
        def perform_task(self, task_data):
            self.calls += 1
            if self.calls < 3: raise TimeoutError("transient")
            return {"status": "success", "value": task_data["value"]}
        def shutdown(self): closed.append(self)
    register_probe(owner, monkeypatch, worker=Probe)
    orchestrator = OrchestratorAgent.__new__(OrchestratorAgent)
    orchestrator.agent_factory, orchestrator.shared_memory = owner, Memory()
    orchestrator.ttl_recycling, orchestrator.max_delegation_retries = True, 2
    orchestrator.retry_backoff_seconds, orchestrator.name = 0, "audit"
    try:
        assert orchestrator._delegate_once("worker", "perform_task", {"task_data": {"value": 7}})["value"] == 7
        assert len(created) == 1 and created[0].calls == 3
        assert closed == created
    finally:
        owner.shutdown()


def test_request_claim_cannot_enable_retry_of_mutating_specialist(monkeypatch):
    owner = factory()
    calls = []
    class Probe:
        def perform_task(self, task_data):
            calls.append(task_data)
            raise TimeoutError("mutation completed, response lost")
    register_probe(owner, monkeypatch, worker=Probe)
    orchestrator = OrchestratorAgent.__new__(OrchestratorAgent)
    orchestrator.agent_factory, orchestrator.shared_memory = owner, Memory()
    orchestrator.ttl_recycling, orchestrator.max_delegation_retries = False, 3
    orchestrator.retry_backoff_seconds, orchestrator.name = 0, "audit"
    try:
        with pytest.raises(Exception):
            orchestrator._delegate_once("worker", "perform_task", {"task_data": {
                "idempotency_key": "untrusted-claim", "execution_is_idempotent": True}})
        assert len(calls) == 1
    finally:
        owner.shutdown()


def test_parallel_factory_create_has_one_owner_for_same_scope(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    owner = factory()
    created = []
    class Probe:
        def __init__(self, shared_memory=None): created.append(self)
        def execute(self, payload): return payload
    register_probe(owner, monkeypatch, worker=Probe)
    memory = Memory()
    barrier = threading.Barrier(8)
    def create(_):
        barrier.wait(timeout=2)
        return owner.create("worker", memory)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            instances = list(pool.map(create, range(8)))
        assert len(created) == 1
        assert all(instance is created[0] for instance in instances)
        assert owner._creation_flights.size() == 0
    finally:
        owner.shutdown()


def test_singleflight_reentrant_key_is_rejected_and_reclaimed():
    from src.agents.factory.runtime_ownership import KeyedSingleFlight
    flights = KeyedSingleFlight()
    with flights.acquire("worker"):
        with pytest.raises(RuntimeError, match="Recursive"):
            with flights.acquire("worker"): pass
    assert flights.size() == 0


def test_disabling_import_cache_uses_current_python_module(monkeypatch):
    import sys
    from types import ModuleType
    from src.agents.factory.agent_meta_data import AgentMetaData
    owner = factory(cache_imports=False)
    module = ModuleType("src.agents._coordination_import_probe")
    first, second = type("Probe", (), {}), type("Probe", (), {})
    module.Probe = first
    monkeypatch.setitem(sys.modules, module.__name__, module)
    metadata = AgentMetaData(name="worker", module_path=module.__name__, class_name="Probe", version="1.0.0")
    try:
        assert owner._resolve_agent_class(metadata) is first
        replacement = ModuleType(module.__name__)
        replacement.Probe = second
        monkeypatch.setitem(sys.modules, module.__name__, replacement)
        assert owner._resolve_agent_class(metadata) is second
    finally:
        owner.shutdown()


def test_shutdown_during_construction_cannot_publish_or_leak_instance(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    owner = factory()
    entered, finish = threading.Event(), threading.Event()
    closed = []
    class Probe:
        def __init__(self):
            entered.set()
            assert finish.wait(3)
        def execute(self, payload): return payload
        def shutdown(self): closed.append(self)
    register_probe(owner, monkeypatch, worker=Probe)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(owner.create, "worker")
        try:
            assert entered.wait(2)
            owner.shutdown()
        finally:
            finish.set()
        with pytest.raises(Exception): future.result(timeout=3)
    assert len(closed) == 1
    assert owner.active_agents == {}
    assert owner._runtime_records == {}


def test_retired_constructor_failure_cannot_poison_replacement_definition(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from src.agents.factory.agent_meta_data import AgentMetaData
    from src.agents.factory.utils.factory_errors import AgentConstructionError
    owner = factory()
    entered, finish = threading.Event(), threading.Event()
    class Old:
        def __init__(self):
            entered.set()
            assert finish.wait(3)
            raise AgentConstructionError("retired constructor failed", retryable=False)
        def execute(self, payload): return payload
    class New:
        def execute(self, payload): return payload
    register_probe(owner, monkeypatch, worker=Old, replacement=New)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(owner.create, "worker")
        try:
            assert entered.wait(2)
            owner.register_agent(AgentMetaData(name="worker", class_name="New",
                module_path="src.agents._coordination_audit_probe", version="1.0.0"))
        finally:
            finish.set()
        with pytest.raises(AgentConstructionError): future.result(timeout=3)
    try:
        assert isinstance(owner.create("worker"), New)
    finally:
        owner.shutdown()


def test_manager_and_real_router_preserve_task_correlation_by_default():
    memory = Memory()
    registry = AgentRegistry(shared_memory=memory, auto_discover=False)
    class Worker:
        def execute(self, payload): return {"status": "success"}
    registry.register_instance("worker", Worker(), ["compute"])
    router = TaskRouter(registry=registry, shared_memory=memory,
        config={"contract_validation_enabled": False, "policy_evaluation_enabled": False})
    manager = manager_with_router(router)
    try:
        manager.run_task("compute", {"value": 1})
        record = manager.get_last_task()
        assert record["route"]["task_id"] == record["task_id"]
        assert record["selected_agent"] == "worker"
        assert record["route"]["correlation_id"] == record["correlation_id"]
    finally:
        manager.shutdown()

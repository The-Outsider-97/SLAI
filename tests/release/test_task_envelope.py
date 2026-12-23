"""Checklist pillar 3: one envelope that is enforced, no double execution, no endless delegation, honest end states."""
from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from src.agents.base.modules import task_envelope as te
from src.agents.base_agent import BaseAgent
from src.agents.collaborative.shared_memory import SharedMemory

ROOT = Path(__file__).resolve().parents[2]


class WorkerAgent(BaseAgent):
    def __init__(self, work=None):
        super().__init__(shared_memory=SharedMemory(), agent_factory=None)
        self.seen, self.work = [], work or (lambda task: {"status": "success"})

    def perform_task(self, task_data):
        self.seen.append(task_data)
        return self.work(task_data)


@pytest.fixture(autouse=True)
def fresh_register():
    before = te._register_factory
    te.configure(register=te.TaskRegister)
    yield
    te.configure(register=before, limits=te.Limits())


def envelope(recipient="worker", capability="execute", caller="tester", **fields):
    return te.new_envelope(recipient, capability, caller=caller, **fields)


# ------------------------------------------------------------------ the envelope
def test_a_valid_envelope_is_checked_removed_and_traced():
    agent, sent = WorkerAgent(), envelope(correlation_id="job-1", sensitivity="confidential")
    assert agent.execute({"n": 1, "task_envelope": sent})["status"] == "success"
    assert agent.seen == [{"n": 1}]
    (record,) = te.task_trace("job-1")
    assert (record["task_id"], record["agent"], record["caller"], record["caller_verified"], record["state"]) == (
        sent["task_id"], "worker", "tester", False, "completed")


@pytest.mark.parametrize("change", [
    {"schema": "slai.task/2"}, {"schema": None}, {"task_id": None}, {"correlation_id": ""}, {"caller": None}, {"recipient": "reader"},
    {"capability": None}, {"capability": "delete"}, {"extra": 1}, {"deadline_at": "soon"}, {"deadline_at": float("nan")},
    {"sensitivity": "secret"}, {"budget": {"money": 3}}, {"budget": {"max_calls": -1}}, {"task_id": "a b"}, {"idempotency_key": 5},
])
def test_an_incomplete_unknown_or_misaddressed_envelope_does_no_work(change):
    agent = WorkerAgent()
    with pytest.raises(te.InvalidEnvelope):
        agent.execute({"operation": "read", "task_envelope": {**envelope(capability="read"), **change}})
    assert agent.seen == []


def test_every_registered_agent_checks_the_envelope(monkeypatch):
    from src.agents.agent_factory import AgentFactory

    monkeypatch.setenv("SLAI_MODEL_SOURCE", "local")
    monkeypatch.setenv("SLAI_MODEL_OFFLINE", "1")
    factory, checked = AgentFactory(), 0
    try:
        for name, entry in factory.capability_matrix().items():
            if entry["availability"].startswith("unavailable"):
                continue
            agent = factory.create(name)
            monkeypatch.setattr(agent, "perform_task", lambda task: pytest.fail("a misaddressed task must not run"), raising=False)
            with pytest.raises(te.InvalidEnvelope):
                agent.execute({"task_envelope": envelope(recipient="somebody_else")})
            checked += 1
    finally:
        factory.shutdown()
    assert checked >= 20


# ------------------------------------------------------------------ deadlines and cancelling
def test_an_expired_task_is_refused_and_a_late_result_is_marked():
    agent = WorkerAgent(lambda task: time.sleep(0.15) or {"status": "success"})
    with pytest.raises(te.TaskTimedOut):
        agent.execute({"task_envelope": envelope(correlation_id="old", deadline_at=time.time() - 1)})
    assert agent.seen == [] and te.task_trace("old")[0]["state"] == "timed_out"
    assert agent.execute({"task_envelope": envelope(correlation_id="slow", deadline_at=time.time() + 0.05)})["status"] == "success"
    assert te.task_trace("slow")[0]["state"] == "completed" and te.task_trace("slow")[0]["late"] is True


def test_a_sub_task_inherits_the_deadline_and_cannot_extend_it():
    seen = []
    inner = WorkerAgent(lambda task: seen.append(te.current_task().deadline_at) or {"status": "success"})
    outer = WorkerAgent(lambda task: inner.execute(
        {"task_envelope": te.current_task().envelope_for("worker", "execute", deadline_at=time.time() + 999), "inner": True}))
    until = time.time() + 5
    outer.execute({"task_envelope": envelope(deadline_at=until)})
    assert seen == [until]


def test_cancelling_the_root_stops_sub_tasks_and_retries():
    started, inner = threading.Event(), WorkerAgent()

    def work(task):
        started.set()
        for _ in range(500):
            time.sleep(0.01)
            inner.execute({"step": _})
        return {"status": "success"}

    outer = WorkerAgent(work)
    outer.execution_is_idempotent, outer.max_task_retries = True, 5
    sent, errors = envelope(correlation_id="stop"), []

    def run():
        try:
            outer.execute({"task_envelope": sent})
        except te.TaskCancelled as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    started.wait(5)
    assert te.cancel_task(sent["task_id"], "not needed any more")
    thread.join(5)
    assert errors and len(outer.seen) == 1 and len(inner.seen) < 400
    assert te.task_trace("stop")[-1]["state"] == "cancelled"
    assert not te.cancel_task(sent["task_id"], "again")


# ------------------------------------------------------------------ doing things once
def paying(delay=0.0):
    return WorkerAgent(lambda task: time.sleep(delay) or {"status": "success", "payment": object.__hash__(object())})


def test_the_same_request_runs_once_also_when_sent_at_the_same_moment():
    agent, request = paying(0.05), {"task": "pay", "amount": 5, "idempotency_key": "invoice-1"}
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: agent.execute(dict(request)), range(24)))
    assert len(agent.seen) == 1 and all(result == results[0] for result in results)


def test_a_result_that_was_changed_by_one_receiver_is_intact_for_the_next():
    agent = paying()
    first = agent.execute({"task": "pay", "idempotency_key": "k"})
    kept = dict(first)
    first["payment"] = "changed"
    assert agent.execute({"task": "pay", "idempotency_key": "k"}) == kept


def test_a_key_cannot_be_reused_for_something_else_and_belongs_to_its_caller_and_tenant():
    agent = paying()
    agent.execute({"task": "pay", "amount": 5, "idempotency_key": "k"})
    with pytest.raises(te.IdempotencyConflict):
        agent.execute({"task": "pay", "amount": 6, "idempotency_key": "k"})
    agent.execute({"amount": 6, "task_envelope": envelope(caller="someone_else", idempotency_key="k")})
    assert len(agent.seen) == 2


def test_a_failed_request_is_not_tried_again_under_the_same_key():
    agent = WorkerAgent(lambda task: {"status": "failed", "error": "half done"})
    first = agent.execute({"idempotency_key": "k"})
    assert agent.execute({"idempotency_key": "k"}) == first and len(agent.seen) == 1


def test_requests_that_cannot_be_compared_are_refused_and_arrays_can():
    agent = paying()
    with pytest.raises(te.InvalidEnvelope):
        agent.execute({"callback": lambda: None, "idempotency_key": "k"})
    agent.execute({"data": np.arange(3), "idempotency_key": "a"})
    agent.execute({"data": np.arange(3), "idempotency_key": "a"})
    with pytest.raises(te.IdempotencyConflict):
        agent.execute({"data": np.arange(4), "idempotency_key": "a"})
    assert len(agent.seen) == 1


def test_a_request_whose_process_was_killed_is_never_repeated(tmp_path):
    path = tmp_path / "register.sqlite3"
    child = textwrap.dedent("""
        import os
        from src.agents.base_agent import BaseAgent
        from src.agents.collaborative.shared_memory import SharedMemory
        class WorkerAgent(BaseAgent):
            def perform_task(self, task):
                if task["crash"]: os._exit(9)
                return {"status": "success"}
        agent = WorkerAgent(shared_memory=SharedMemory(), agent_factory=None)
        agent.execute({"crash": False, "idempotency_key": "done"})
        agent.execute({"crash": True, "idempotency_key": "killed"})
    """)
    import os
    done = subprocess.run([sys.executable, "-c", child], cwd=ROOT, env={**os.environ, "SLAI_TASK_REGISTER": str(path)}, capture_output=True, timeout=120)
    assert done.returncode == 9, done.stderr[-2000:]
    te.configure(register=lambda: te.TaskRegister(path))
    agent = WorkerAgent()
    for request in ({"crash": False, "idempotency_key": "done"}, {"crash": True, "idempotency_key": "killed"}):
        with pytest.raises(te.OutcomeUnknown):
            agent.execute(request)
    assert agent.seen == []
    agent.execution_is_idempotent = True  # declared harmless to repeat: only then the interrupted one runs again
    assert agent.execute({"crash": True, "idempotency_key": "killed"})["status"] == "success"
    assert b"crash" not in path.read_bytes()


# ------------------------------------------------------------------ chains
def test_a_loop_is_refused_at_once_and_the_failure_is_visible():
    agent = WorkerAgent()
    agent.work = lambda task: agent.execute(dict(task))
    result = agent.execute({"question": 1})
    assert result["status"] == "failed" and "DelegationLoop" in str(result)
    assert len(agent.seen) == 1


def test_endless_delegation_and_fan_out_stop_at_their_limits():
    agent = WorkerAgent()
    agent.work = lambda task: agent.execute({"n": task["n"] + 1})
    assert agent.execute({"n": 0})["status"] == "failed"
    assert len(agent.seen) == te.Limits().max_depth + 1
    inner, refused = WorkerAgent(), []

    def fan_out(task):
        for n in range(10):
            try:
                inner.execute({"n": n})
            except te.DelegationLimit as exc:
                refused.append(exc)
        return {"status": "success"}

    WorkerAgent(fan_out).execute({"task_envelope": envelope(budget={"max_calls": 3})})
    assert len(inner.seen) == 3 and len(refused) == 7


def test_a_sub_task_cannot_pretend_to_be_someone_else_or_be_less_sensitive():
    inner, levels = WorkerAgent(), []

    def work(task):
        with pytest.raises(te.InvalidEnvelope):
            inner.execute({"task_envelope": envelope(caller="governance", correlation_id=te.current_task().correlation_id)})
        with pytest.raises(te.InvalidEnvelope):
            inner.execute({"task_envelope": envelope(caller="worker", correlation_id="another-job")})
        inner.work = lambda t: levels.append(te.current_task().sensitivity) or {"status": "success"}
        inner.execute({"task_envelope": te.current_task().envelope_for("worker", "execute", sensitivity="public"), "x": 1})
        return {"status": "success"}

    assert WorkerAgent(work).execute({"task_envelope": envelope(sensitivity="restricted")})["status"] == "success"
    assert levels == ["restricted"]


def test_worker_threads_continue_the_chain():
    inner = WorkerAgent()

    def work(task):
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(te.in_task(lambda n: inner.execute({"n": n})), range(6)))
        return {"status": "success"}

    WorkerAgent(work).execute({"task_envelope": envelope(correlation_id="threads")})
    records = te.task_trace("threads")
    assert len(records) == 7 and {r["parent_task_id"] for r in records[:-1]} == {records[-1]["task_id"]}


# ------------------------------------------------------------------ the router and the orchestrator
def test_a_refused_task_does_not_count_against_a_healthy_agent():
    from src.agents.collaborative.reliability import ReliabilityManager

    manager = ReliabilityManager()

    def expired():
        raise te.TaskTimedOut("too late")

    for _ in range(20):
        with pytest.raises(te.TaskTimedOut):
            manager.execute("worker", expired)
    assert manager.is_available("worker")


def test_the_router_passes_deadline_and_identity_to_the_agent():
    from src.agents.collaborative_agent import CollaborativeAgent

    seen = []
    worker = WorkerAgent(lambda task: seen.append(te.current_task()) or {"status": "success"})
    router = CollaborativeAgent(shared_memory=SharedMemory())
    try:
        router.register_agent("worker", worker, ["count"])
        router.collaboration_manager.run_task("count", {"n": 1, "timeout_seconds": 60, "correlation_id": "route-1"})
        assert "task_envelope" not in worker.seen[0]
        assert seen[0].correlation_id == "route-1" and seen[0].capability == "count" and 50 < seen[0].deadline_at - time.time() <= 60
    finally:
        router.shutdown()


def test_a_keyed_task_sent_twice_through_the_router_runs_once():
    from src.agents.collaborative_agent import CollaborativeAgent

    worker, router = paying(), CollaborativeAgent(shared_memory=SharedMemory())
    try:
        router.register_agent("worker", worker, ["pay"])
        first, second = (router.collaboration_manager.run_task("pay", {"amount": 5, "idempotency_key": "inv"}) for _ in range(2))
        assert first == second and len(worker.seen) == 1
    finally:
        router.shutdown()


def test_a_refusal_through_the_orchestrator_is_not_offered_for_retry():
    from src.agents.agent_factory import AgentFactory

    factory = AgentFactory()
    try:
        result = factory.create("orchestrator").execute({
            "task_type": "delegate", "specialty": "verification", "action": "execute",
            "params": {"input_data": {"operation": "invariant", "task_envelope": envelope(recipient="reader", capability="invariant", caller="orchestrator")}}})
        assert result["status"] == "error" and result["retryable"] is False
    finally:
        factory.shutdown()

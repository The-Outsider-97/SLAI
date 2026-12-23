"""Shared Memory under real use: many threads, changing values, full memory, several processes."""
from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.agents.collaborative import shared_memory as sm
from src.agents.collaborative.shared_memory import SharedMemory, SharedMemoryManager

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def memory():
    memory = SharedMemory()
    memory.clear_all()
    limit, versions = memory.max_memory, memory._max_versions
    yield memory
    memory.max_memory = limit
    memory.configure(max_versions=versions)
    memory.clear_all()


def wait_for(condition, seconds=5.0):
    until = time.monotonic() + seconds
    while not condition() and time.monotonic() < until:
        time.sleep(0.005)
    return condition()


# ------------------------------------------------------------------ stored values are what was stored
def test_changing_a_value_after_storing_or_reading_it_changes_nothing_in_memory(memory):
    value = {"steps": [1, 2], "by": {"a": {1}}}
    memory.set("k", value)
    value["steps"].append(3)
    value["by"]["a"].add(2)
    read = memory.get("k")
    assert read == {"steps": [1, 2], "by": {"a": {1}}}
    read["steps"].clear()
    assert memory.get("k")["steps"] == [1, 2]
    memory.set("k", {"steps": [9]})
    versions = [item.value for item in memory.get_all_versions("k")]
    versions[0]["steps"].clear()
    assert [item.value["steps"] for item in memory.get_all_versions("k")] == [[1, 2], [9]]


def test_compare_and_swap_is_not_fooled_by_a_value_that_was_changed_in_place(memory):
    memory.set("inbox", ["a"])
    mine = memory.get("inbox")
    mine.append("b")                      # a forgotten copy: this is not what is stored
    assert memory.compare_and_swap("inbox", mine, []) is False
    assert memory.get("inbox") == ["a"]


def test_objects_that_are_not_plain_data_are_still_shared_by_reference(memory):
    lock = threading.Lock()
    memory.set("live", {"lock": lock, "values": (1, 2)})
    assert memory.get("live")["lock"] is lock and memory.get("live")["values"] == (1, 2)


def test_parallel_compare_and_swap_loses_nothing(memory):
    memory.set("list", [])

    def add(n):
        while True:
            current = memory.get("list")
            if memory.compare_and_swap("list", current, [*current, n]):
                return

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(add, range(200)))
        list(pool.map(lambda _: memory.increment("count"), range(200)))
    assert sorted(memory.get("list")) == list(range(200)) and memory.get("count") == 200


# ------------------------------------------------------------------ how long things live
def test_updating_a_value_does_not_shorten_its_life(memory):
    for key, change in (("a", lambda: memory.compare_and_swap("a", 1, 2)), ("b", lambda: memory.increment("b"))):
        memory.set(key, 1, ttl=86_400)
        change()
        assert memory._expiration[key] - time.time() > 80_000


def test_a_full_memory_drops_expired_items_first_and_never_a_lease(memory):
    assert memory.acquire_lease("lock", "me", 60)
    memory.set("old", "x" * 50_000, ttl=0.01)
    memory.set("kept", "y" * 50_000)
    time.sleep(0.02)
    memory.max_memory = 120_000
    memory.set("new", "z" * 50_000)
    assert "kept" in memory and "new" in memory
    for n in range(20):
        memory.set(f"fill-{n}", "f" * 50_000)
    assert memory.acquire_lease("lock", "you", 60) is False, "a held lock was dropped to make room"
    assert memory.release_lease("lock", "me") is True


def test_a_lease_can_be_extended_only_by_its_owner(memory):
    memory.acquire_lease("lock", "me", 0.2)
    assert memory.renew_lease("lock", "you", 60) is False
    assert memory.renew_lease("lock", "me", 60) is True
    time.sleep(0.25)
    assert memory.acquire_lease("lock", "you", 1) is False
    memory.release_lease("lock", "me")
    assert memory.renew_lease("lock", "me", 60) is False


# ------------------------------------------------------------------ priorities
def test_a_key_is_handed_out_once_with_its_latest_priority(memory):
    for priority in (1, 9, 5):
        memory.set("job", {"p": priority}, priority=priority)
    memory.set("other", 1, priority=7)
    assert [memory.get_next_prioritized_item() for _ in range(3)] == [(7, "other"), (5, "job"), None]
    for n in range(5_000):
        memory.set("job", n, priority=n % 7)
    assert len(memory._priority_queue) < 100


# ------------------------------------------------------------------ subscribers
def test_a_subscriber_gets_every_message_in_order_without_a_thread_per_message(memory):
    seen, before = [], threading.active_count()
    callback = memory.subscribe("news", lambda m: (time.sleep(0.0005), seen.append(m)), once=False)
    most = 0
    for n in range(400):
        memory.publish("news", n)
        most = max(most, threading.active_count() - before)
    assert wait_for(lambda: len(seen) == 400)
    memory.unsubscribe("news", callback)
    assert seen == list(range(400)) and most <= 16


def test_once_means_once(memory):
    seen = []
    memory.subscribe("alarm", seen.append)
    for n in range(50):
        memory.publish("alarm", n)
    wait_for(lambda: len(seen) > 1, 0.5)
    assert len(seen) == 1


def test_a_stuck_subscriber_does_not_hold_up_the_others(memory):
    stuck, seen = threading.Event(), []
    first = memory.subscribe("x", lambda m: stuck.wait(10), once=False)
    second = memory.subscribe("x", seen.append, once=False)
    for n in range(20):
        memory.publish("x", n)
    ok = wait_for(lambda: len(seen) == 20, 3)
    stuck.set()
    memory.unsubscribe("x", first)
    memory.unsubscribe("x", second)
    assert ok


# ------------------------------------------------------------------ health and snapshots
def test_normal_use_is_reported_as_healthy(memory):
    for n in range(50):
        memory.append_event("events", {"event_type": "execution_recorded", "payload": {"agent": "reader", "n": n}}, limit=30)
        memory.set("same", {"n": n})
    assert memory.validate_integrity()["ok"], memory.validate_integrity()["errors"]
    assert memory.health_check()["ok"]


def test_a_snapshot_restores_the_same_keys(memory):
    memory.set("plain", 1)
    memory.set(("agent", 3), {"x": 2})
    snapshot = memory.snapshot_state(redact=False)
    memory.clear_all()
    memory.restore_snapshot(snapshot)
    assert memory.get("plain") == 1 and memory.get(("agent", 3)) == {"x": 2} and len(memory) == 2


# ------------------------------------------------------------------ several processes
def test_the_manager_has_no_built_in_password_and_stays_on_this_machine():
    assert b"secret" not in (getattr(sm, "_DEFAULT_MANAGER_AUTHKEY", None),)
    for options in ({"authkey": b"secret"}, {"authkey": b"short"}, {"address": ("0.0.0.0", 0), "authkey": b"k" * 40}):
        with pytest.raises((ValueError, PermissionError)):
            SharedMemoryManager().start(**options)
    with pytest.raises((ValueError, PermissionError)):
        SharedMemoryManager().connect(address=("127.0.0.1", 1))


def test_two_processes_share_one_memory(tmp_path):
    script = textwrap.dedent("""
        import os, subprocess, sys
        from src.agents.collaborative.shared_memory import SharedMemoryManager
        if __name__ == "__main__":
            if len(sys.argv) > 1:
                memory = SharedMemoryManager().connect(address=("127.0.0.1", int(sys.argv[1])))
                memory.increment("n", 5)
                memory.append_event("events", {"from": "child"}, limit=10)
                print("CHILD", memory.get("hello"), flush=True)
            else:
                manager = SharedMemoryManager()
                memory = manager.start(address=("127.0.0.1", 0))
                memory.set("hello", "world"); memory.set("n", 1)
                done = subprocess.run([sys.executable, __file__, str(manager.address[1])], capture_output=True, text=True,
                                      env={**os.environ, "SLAI_SHARED_MEMORY_AUTHKEY": manager.authkey.hex()})
                print(done.stdout, done.stderr[-1500:])
                print("PARENT", memory.get("n"), memory.get("events"), flush=True)
                manager.shutdown()
    """)
    path = tmp_path / "two.py"
    path.write_text(script)
    import os
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("SLAI_SHARED_MEMORY_AUTHKEY", None)
    done = subprocess.run([sys.executable, str(path)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert "CHILD world" in done.stdout and "PARENT 6 [{'from': 'child'}]" in done.stdout, done.stdout[-1500:] + done.stderr[-1500:]


# ------------------------------------------------------------------ numbers, arrays and settings
def test_arrays_can_be_compared_and_swapped(memory):
    import numpy as np
    memory.set("w", {"a": np.ones(3), "n": 1})
    assert memory.compare_and_swap("w", {"a": np.zeros(3), "n": 1}, 0) is False
    assert memory.compare_and_swap("w", {"a": np.ones(4), "n": 1}, 0) is False
    assert memory.compare_and_swap("w", {"a": np.ones(3), "n": 1}, "new") is True


def test_wrong_numbers_are_refused_and_large_counters_stay_exact(memory):
    memory.set("big", 2**60)
    assert memory.increment("big") == 2**60 + 1
    for step in ("abc", None, float("nan"), True):
        with pytest.raises(Exception):
            memory.increment("big", step)
    with pytest.raises(Exception):
        memory.put("k", 1, ttl=float("nan"))
    assert memory.get("big") == 2**60 + 1


def test_changing_only_the_lifetime_keeps_the_number_of_versions(memory):
    memory.configure(max_versions=3)
    ttl = memory._default_ttl
    memory.configure(default_ttl=100)
    assert memory._max_versions == 3
    memory.configure(default_ttl=ttl)


def test_only_the_owner_can_change_or_remove_a_held_lease(memory):
    memory.acquire_lease("lock", "me", 60)
    for change in (lambda: memory.set("lock", 1), lambda: memory.delete("lock"), lambda: memory.increment("lock"),
                   lambda: memory.compare_and_swap("lock", memory.get("lock"), 1), lambda: memory.append_event("lock", 1, limit=3)):
        with pytest.raises(Exception, match="lease|numeric"):
            change()
    assert memory.acquire_lease("lock", "you", 60) is False
    assert memory.release_lease("lock", "me") is True
    memory.set("lock", 1)
    assert memory.get("lock") == 1

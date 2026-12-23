"""What the task envelope costs per call to an agent.

Run from the repository root: ``python -m benchmarks.communication.task_overhead``.  The agent does nothing, so the figures are the
fixed cost around the work.  Median and 95th percentile of 2,000 calls in microseconds, after 200 calls to warm up.
"""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

import numpy as np


def main() -> None:
    logging.disable(logging.CRITICAL)
    from src.agents.base.modules import task_envelope as te
    from src.agents.base_agent import BaseAgent
    from src.agents.collaborative.shared_memory import SharedMemory

    class IdleAgent(BaseAgent):
        def perform_task(self, task_data):
            return {"status": "success"}

    agent = IdleAgent(shared_memory=SharedMemory(), agent_factory=None)

    def scope_only(i):
        with te.task_scope("idle", {"n": i}):
            pass

    def measure(name, call, count=2200):
        spent = []
        for i in range(count):
            began = time.perf_counter()
            call(i)
            spent.append((time.perf_counter() - began) * 1e6)
        print(f"{name:<44}{np.percentile(spent[200:], 50):>9.0f}{np.percentile(spent[200:], 95):>9.0f}")

    print(f"{'call':<44}{'p50 us':>9}{'p95 us':>9}")
    measure("task scope alone", scope_only)
    measure("execute without the task scope", lambda i: agent._execute_governed({"n": i}))
    measure("execute", lambda i: agent.execute({"n": i}))
    measure("execute with an envelope", lambda i: agent.execute(
        {"n": i, "task_envelope": te.new_envelope("idle", "execute", caller="bench", deadline_at=time.time() + 60)}))
    te.configure(register=te.TaskRegister)
    measure("execute with a key, register in memory", lambda i: agent.execute({"n": i, "idempotency_key": f"k{i}"}))
    with tempfile.TemporaryDirectory() as folder:
        te.configure(register=lambda: te.TaskRegister(Path(folder) / "register.sqlite3"))
        measure("execute with a key, register on disk", lambda i: agent.execute({"n": i, "idempotency_key": f"d{i}"}), 700)
        te.configure(register=te.TaskRegister)


if __name__ == "__main__":
    main()

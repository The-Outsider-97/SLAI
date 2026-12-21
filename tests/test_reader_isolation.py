"""Reader: a parse in a worker process is stopped by its deadline or by cancel, and otherwise behaves like an in-process parse."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from src.agents.reader.isolation import _apply_memory_limit, live_workers, run_isolated_parse
from src.agents.reader.parser_engine import ParserEngine
from src.agents.reader.utils.reader_error import (
    ParseFailureError,
    ReaderCancelledError,
    ReaderError,
    ReaderTimeoutError,
    UnsupportedFormatError,
)


def _strip_volatile(payload):
    payload = json.loads(json.dumps(payload, default=str))
    for volatile in ("timing", "parsed_at"):
        payload.get("metadata", {}).pop(volatile, None)
    payload.pop("timing", None)
    return payload


@pytest.mark.parametrize("name,text", [("a.txt", "alpha beta\ngamma"), ("b.json", '{"k": [1, 2, 3]}'), ("c.csv", "a,b\n1,2\n3,4\n"),
                                       ("d.md", "# Title\n\nThe pump must run at 50 Hz.")])
def test_isolated_parse_equals_in_process_parse(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    assert _strip_volatile(run_isolated_parse(path)) == _strip_volatile(ParserEngine().parse(str(path)))
    assert live_workers() == ()


def test_reader_errors_keep_their_class_and_fields(tmp_path):
    path = tmp_path / "x.unknownext"
    path.write_text("data", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError) as caught:
        run_isolated_parse(path)
    error = caught.value
    assert isinstance(error, ReaderError) and error.error_type.name == "UNSUPPORTED_FORMAT"
    assert error.context["extension"] == ".unknownext" and error.context["isolated_worker"] is True
    with pytest.raises(UnsupportedFormatError) as in_process:
        ParserEngine().parse(str(path))
    assert error.code == in_process.value.code and error.policy == in_process.value.policy and str(error) == str(in_process.value)


def test_missing_file_error_class_is_preserved(tmp_path):
    from src.agents.reader.utils.reader_error import ReaderError as Base
    with pytest.raises(Base) as caught:
        run_isolated_parse(tmp_path / "nope.txt")
    with pytest.raises(Base) as in_process:
        ParserEngine().parse(str(tmp_path / "nope.txt"))
    assert type(caught.value) is type(in_process.value)


def test_deadline_kills_the_worker(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("x " * 1000, encoding="utf-8")
    started = time.monotonic()
    with pytest.raises(ReaderTimeoutError) as caught:
        run_isolated_parse(path, deadline=time.monotonic() + 0.05, timeout_seconds=0.05)  # a worker cannot even start in 50 ms
    assert time.monotonic() - started < 5.0
    assert caught.value.context["worker_killed"] is True and caught.value.context["timeout_seconds"] == 0.05
    assert live_workers() == ()


def test_cancel_kills_the_worker(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("x " * 1000, encoding="utf-8")
    with pytest.raises(ReaderCancelledError):
        run_isolated_parse(path, cancel=lambda: True)
    assert live_workers() == ()


def test_worker_killed_from_outside_is_a_parse_failure(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("x", encoding="utf-8")
    outcome = {}

    def run():
        try:
            run_isolated_parse(path)
        except BaseException as error:  # noqa: BLE001 - recorded and asserted below
            outcome["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    give_up = time.monotonic() + 20
    while not live_workers() and time.monotonic() < give_up:
        time.sleep(0.001)
    pid = live_workers()[0]
    os.kill(pid, signal.SIGKILL)  # as the OS out-of-memory killer would
    thread.join(30)
    assert not thread.is_alive()
    error = outcome["error"]
    assert isinstance(error, ParseFailureError) and error.context["exit_code"] == -signal.SIGKILL
    assert live_workers() == ()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS is enforced on Linux")
def test_memory_limit_is_enforced_in_the_worker_process():
    code = ("from src.agents.reader.isolation import _apply_memory_limit\n_apply_memory_limit(400)\n"
            "try:\n    bytearray(900 * 1024 * 1024)\n    print('allocated')\nexcept MemoryError:\n    print('MemoryError')\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=dict(os.environ))
    assert done.stdout.strip() == "MemoryError", done.stderr


def test_a_generous_memory_limit_still_parses(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("alpha", encoding="utf-8")
    assert run_isolated_parse(path, memory_limit_mb=8192)["status"] == "ok"


# --------------------------------------------------------------------------------------------- through the agent
@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory
    from src.agents.collaborative.shared_memory import SharedMemory
    from src.agents.reader_agent import ReaderAgent
    return ReaderAgent(SharedMemory(), AgentFactory())


def test_agent_isolated_parse_matches_default(agent, tmp_path):
    path = tmp_path / "spec.md"
    path.write_text("# Scope\n\nThe pump shall run at 50 Hz.\n", encoding="utf-8")
    base = {"mode": "analyze", "files": [str(path)], "use_cache": False, "write_checkpoints": False}
    plain = agent.perform_task(dict(base))
    isolated = agent.perform_task({**base, "isolate": True})
    assert plain["status"] == isolated["status"] == "ok"
    assert plain["payload"]["analysis"][0]["requirements"] == isolated["payload"]["analysis"][0]["requirements"]
    assert live_workers() == ()


def test_agent_deadline_kills_the_isolated_worker(agent, tmp_path):
    path = tmp_path / "spec.md"
    path.write_text("# Scope\n\nThe pump shall run at 50 Hz.\n", encoding="utf-8")
    started = time.monotonic()
    result = agent.perform_task({"mode": "analyze", "files": [str(path)], "use_cache": False, "write_checkpoints": False,
                                 "isolate": True, "timeout_seconds": 0.05})
    assert result["status"] == "error" and result["error"]["code"] == "READER_TIMEOUT"
    assert time.monotonic() - started < 10.0
    time.sleep(0.3)  # the poll thread notices the set cancel flag and reaps the worker
    assert live_workers() == ()


def test_agent_cancel_reaches_the_isolated_worker(agent, tmp_path):
    import threading
    path = tmp_path / "spec.md"
    path.write_text("# Scope\n\nThe pump shall run at 50 Hz.\n", encoding="utf-8")
    run_id = "isolated-cancel-run"
    outcome = {}

    def run():
        outcome["result"] = agent.perform_task({"mode": "analyze", "files": [str(path)], "use_cache": False, "write_checkpoints": False,
                                                "isolate": True, "run_id": run_id})

    worker = threading.Thread(target=run)
    worker.start()
    give_up = time.monotonic() + 30
    while not agent.cancel(run_id) and time.monotonic() < give_up:
        time.sleep(0.005)
    worker.join(60)
    assert not worker.is_alive()
    result = outcome["result"]
    # cancelled before the worker finished, or the (fast) parse won the race: both are legitimate; neither may leave a process
    assert result["status"] in {"ok", "error"}
    if result["status"] == "error":
        codes = [result["error"]["code"]] if "error" in result else [e["code"] for e in result["errors"]]
        assert codes and set(codes) <= {"READER_CANCELLED", "READER_TIMEOUT"}
    time.sleep(0.3)
    assert live_workers() == ()


def test_capabilities_report_isolation(agent):
    timeouts = agent.capabilities()["timeouts"]
    assert timeouts["isolation"]["task_field"] == "isolate"

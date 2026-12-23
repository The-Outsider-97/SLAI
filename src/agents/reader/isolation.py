"""Run one file parse in a killable worker process.

The in-process budget of ``ReaderAgent`` stops *waiting*; a parser already inside a library call (a malformed PDF, a
pathological archive) keeps running in its thread. A worker process can be killed, so here a deadline or a cancel request
actually stops the work and frees its memory. The price is one interpreter start per file (about the cost of importing the
parser engine), which is why the agent only uses this when asked (``isolate: true`` on a task, or
``reader_agent.isolate_parsers``).

The worker is a plain ``python -c`` child, not a ``multiprocessing`` child, so callers need no ``if __name__ == "__main__"``
guard and no fork happens in a threaded process. It builds a fresh :class:`ParserEngine` from the same configuration
files; it does not share the parent's in-memory caches or runtime overrides. Its result comes back as JSON through a file
in a private temporary directory (never pickle: the child has just read an untrusted document), so tuples arrive as
lists. Reader errors keep their class and fields, so callers' ``isinstance`` checks (for example the salvage decision)
behave as in-process.
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from ..governance.effect_boundary import guard_effect
from .utils import reader_error as _errors
from .utils.reader_error import ParseFailureError, ReaderCancelledError, ReaderError, ReaderTimeoutError

_BOOT = (
    "import sys, json, importlib; sys.path[:] = json.loads(sys.argv[1]); "
    "importlib.import_module(sys.argv[2]).worker_main(sys.argv[3:])"
)
_ERROR_FIELDS = ("code", "public_message", "resolution")
_POLICY_FIELDS = ("retryable", "recoverable", "user_correctable")
_live: Dict[int, subprocess.Popen] = {}
_live_lock = threading.Lock()


# ------------------------------------------------------------------------------------------ error transport
def _json_context(context: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in dict(context or {}).items():
        try:
            json.dumps(value)
            out[str(key)] = value
        except (TypeError, ValueError):
            out[str(key)] = repr(value)[:300]
    return out


def pack_exception(exc: BaseException) -> Dict[str, Any]:
    if isinstance(exc, ReaderError):
        packed: Dict[str, Any] = {
            "kind": "reader", "cls": type(exc).__name__, "message": str(exc), "error_type": exc.error_type.name,
            "context": _json_context(exc.context), "stage": getattr(exc.stage, "name", None),
            "severity": getattr(exc.severity, "name", None),
            "policy": {name: getattr(exc.policy, name, None) for name in _POLICY_FIELDS},
        }
        for name in _ERROR_FIELDS:
            packed[name] = getattr(exc, name, None)
        return packed
    return {"kind": "builtin", "cls": type(exc).__name__, "message": str(exc)[:1000]}


def unpack_exception(packed: Dict[str, Any], file_path: str) -> ReaderError:
    cls = getattr(_errors, str(packed.get("cls")), None) if packed.get("kind") == "reader" else None
    if isinstance(cls, type) and issubclass(cls, ReaderError):
        error = cls.__new__(cls)  # subclasses have their own constructor signatures; restore state instead of calling them
        message = str(packed.get("message", ""))
        Exception.__init__(error, message)
        error.error_type = ReaderError._coerce_error_type(packed["error_type"])
        error.context = dict(packed.get("context") or {}, isolated_worker=True)
        error.cause = None
        error.stage = ReaderError._coerce_stage(packed["stage"]) if packed.get("stage") else None
        error.severity = ReaderError._coerce_severity(packed.get("severity") or "ERROR")
        policy = {k: v for k, v in dict(packed.get("policy") or {}).items() if k in _POLICY_FIELDS and v is not None}
        error.policy = _errors.ReaderErrorPolicy(**policy)
        error.code = packed.get("code") or ReaderError._default_code(error.error_type)
        error.public_message = packed.get("public_message") or message
        error.resolution = packed.get("resolution")
        error.created_at = datetime.now(timezone.utc)
        return error
    return ParseFailureError(
        file_path, f"{packed.get('cls', 'Error')}: {packed.get('message', '')} (in isolated parser worker)",
        context={"isolated_worker": True, "worker_exception": packed.get("cls")},
    )


# ------------------------------------------------------------------------------------------ worker side
def _apply_memory_limit(megabytes: int) -> None:
    if megabytes <= 0:
        return
    try:
        import resource

        limit = int(megabytes) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError):
        pass  # not available on this platform; the deadline still applies


def worker_main(argv: list) -> None:
    """Entry point of the worker: ``file_path out_path memory_limit_mb``; writes ``{"ok": result}`` or ``{"error": packed}``."""
    file_path, out_path, limit = argv[0], argv[1], int(argv[2])
    try:
        _apply_memory_limit(limit)
        from .parser_engine import ParserEngine

        payload: Dict[str, Any] = {"ok": ParserEngine().parse(file_path)}
        text = json.dumps(payload, default=str)
    except BaseException as exc:  # includes MemoryError under a limit
        try:
            text = json.dumps({"error": pack_exception(exc)}, default=str)
        except BaseException:
            return  # the parent reports a worker that left no result
    temporary = out_path + ".part"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temporary, out_path)


# ------------------------------------------------------------------------------------------ parent side
def live_workers() -> Tuple[int, ...]:
    """Process ids of workers that have been started and not yet reaped."""
    with _live_lock:
        return tuple(_live)


def _kill(process: subprocess.Popen) -> None:
    if process.poll() is None:
        try:
            if os.name == "posix":
                import signal

                os.killpg(process.pid, signal.SIGKILL)  # the worker leads its own session, so helpers it spawned die too
            else:
                process.kill()
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.kill()
            except OSError:
                pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:  # pragma: no cover - SIGKILL cannot be ignored
        pass


@atexit.register
def _reap_leftovers() -> None:  # pragma: no cover - interpreter shutdown
    with _live_lock:
        leftovers = list(_live.values())
    for process in leftovers:
        _kill(process)


def run_isolated_parse(
    file_path: str | Path,
    *,
    deadline: Optional[float] = None,
    timeout_seconds: Optional[float] = None,
    cancel: Optional[Callable[[], bool]] = None,
    memory_limit_mb: int = 0,
    poll_seconds: float = 0.02,
) -> Dict[str, Any]:
    """Parse ``file_path`` in a worker process and return the parser's (JSON-safe) payload.

    ``deadline`` is an absolute ``time.monotonic()`` instant (the whole task's budget); ``timeout_seconds`` only feeds the
    error message. ``cancel`` is polled; when it returns true the worker is killed and ``ReaderCancelledError`` is raised.
    A worker that dies without reporting (crash, killed by the OS, memory cap) raises ``ParseFailureError``.
    """

    path = str(file_path)
    workdir = tempfile.mkdtemp(prefix="slai-reader-")  # mode 0700
    out_path = os.path.join(workdir, "result.json")
    kwargs: Dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "close_fds": True}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    else:  # pragma: no cover - windows
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    guard_effect("subprocess", "python:reader_isolation")
    command = [sys.executable, "-c", _BOOT, json.dumps([p for p in sys.path if isinstance(p, str)]), __name__, path, out_path, str(int(memory_limit_mb))]
    process = subprocess.Popen(command, **kwargs)
    with _live_lock:
        _live[process.pid] = process
    try:
        while True:
            try:
                process.wait(timeout=poll_seconds)
                break
            except subprocess.TimeoutExpired:
                pass
            if cancel is not None and cancel():
                _kill(process)
                raise ReaderCancelledError("parser.parse", {"file_path": path, "isolated_worker": True})
            if deadline is not None and time.monotonic() >= deadline:
                _kill(process)
                raise ReaderTimeoutError("parser.parse", float(timeout_seconds or 0.0),
                                         {"file_path": path, "isolated_worker": True, "worker_killed": True})
        message: Optional[Dict[str, Any]] = None
        if os.path.exists(out_path):
            try:
                with open(out_path, "r", encoding="utf-8") as handle:
                    message = json.load(handle)
            except (OSError, ValueError):
                message = None
    finally:
        _kill(process)
        with _live_lock:
            _live.pop(process.pid, None)
        shutil.rmtree(workdir, ignore_errors=True)
    if message is None:
        raise ParseFailureError(path, f"isolated parser worker exited without a result (exit code {process.returncode})",
                                context={"isolated_worker": True, "exit_code": process.returncode})
    if "ok" in message:
        return message["ok"]
    raise unpack_exception(message["error"], path)


__all__ = ["run_isolated_parse", "live_workers", "pack_exception", "unpack_exception", "worker_main"]

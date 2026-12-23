"""One task envelope for every call between agents, and the rules that make it mean something.

``BaseAgent.execute`` opens a :func:`task_scope` for every task.  A caller may add ``"task_envelope"`` to the request; it is
checked before any work, removed, and the agent only sees its own request.  Without an envelope the task still gets an
identity, a place in the chain of calls and the limits of the task it is part of.

What holds for a task also holds for everything it causes: a sub-task cannot outlive its parent's deadline, cannot be less
sensitive, shares one budget of calls, and stops when the root task is cancelled.  Calling the same agent with the same
request inside its own chain is a loop and is refused at once.

An ``idempotency_key`` makes a request safe to send again: the first call runs, later ones get its outcome.  When the outcome
is not known (the process died, or another process is still working) the request is refused, never repeated.  The register
stores digests and states, not requests or results, so it can be kept on disk.

Refusals are ``PermissionError``s because every retry mechanism in SLAI already treats those as final.
"""
from __future__ import annotations

import base64
import contextvars
import dataclasses
import enum
import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Any, Deque, Optional

SCHEMA = "slai.task/1"
FIELD = "task_envelope"
SENSITIVITY = ("public", "internal", "confidential", "restricted")
STATES = ("running", "completed", "failed", "refused", "cancelled", "timed_out")
REQUIRED = ("schema", "task_id", "correlation_id", "caller", "recipient", "capability")
OPTIONAL = ("deadline_at", "budget", "sensitivity", "idempotency_key", "parent_task_id")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/\-]{0,159}\Z")
#: Bookkeeping that differs each time the same request is sent; it does not make it another request.
_IDENTITY_FIELDS = frozenset({"idempotency_key", "task_id", "correlation_id", "_manager_attempt", "_manager_execution_id"})
_CAPABILITY_FIELDS = ("operation", "action", "task_type", "mode", "task", "capability")


class TaskRefused(PermissionError):
    """The task was not started, or was stopped; ``code`` says why."""

    code = "task_refused"


class InvalidEnvelope(TaskRefused):
    code = "invalid_envelope"


class TaskTimedOut(TaskRefused):
    code = "deadline_exceeded"


class TaskCancelled(TaskRefused):
    code = "cancelled"


class DelegationLimit(TaskRefused):
    code = "delegation_limit"


class DelegationLoop(DelegationLimit):
    code = "delegation_loop"


class IdempotencyConflict(TaskRefused):
    code = "idempotency_conflict"


class TaskInProgress(TaskRefused):
    code = "task_in_progress"


class OutcomeUnknown(TaskRefused):
    code = "outcome_unknown"


def agent_key(name: Any) -> str:
    """``ReaderAgent``, ``reader_agent`` and ``reader`` are the same agent."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", str(name)).lower().strip("_")
    text = re.sub(r"[\s\-]+", "_", text)
    return text[: -len("_agent")] if text.endswith("_agent") and text != "_agent" else text


# ---------------------------------------------------------------------------------------------- request digests
def _plain(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return ["enum", type(value).__qualname__, value.name]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return ["dataclass", type(value).__qualname__, {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}]
    if isinstance(value, (datetime, date)):
        return ["time", value.isoformat()]
    if isinstance(value, Path):
        return ["path", str(value)]
    if isinstance(value, (bytes, bytearray)):
        return ["bytes", base64.b64encode(bytes(value)).decode()]
    if isinstance(value, (set, frozenset)):
        return ["set", sorted(request_digest(item) for item in value)]
    if hasattr(value, "tobytes") and hasattr(value, "dtype") and hasattr(value, "shape"):
        if getattr(value.dtype, "hasobject", False):
            raise TypeError("arrays of objects cannot be compared")
        return ["array", str(value.dtype), list(value.shape), hashlib.sha256(value.tobytes()).hexdigest()]
    raise TypeError(f"{type(value).__name__} cannot be compared")


def request_digest(value: Any) -> str:
    """Digest of a request's content.  Raises ``TypeError`` for content whose equality cannot be decided."""
    if isinstance(value, Mapping) and not isinstance(value, dict):
        value = dict(value)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=_plain).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------------- register of keyed requests
class TaskRegister:
    """Which keyed requests were taken on, and how they ended."""

    def __init__(self, path: str | Path | None = None, *, retention_seconds: float = 7 * 86400.0, keep_results: int = 512,
                 clock: Callable[[], float] = time.time) -> None:
        self._clock, self._retention = clock, float(retention_seconds)
        self._owner = uuid.uuid4().hex
        self._results: OrderedDict[str, Any] = OrderedDict()
        self._keep = int(keep_results)
        self._changed = threading.Condition(threading.RLock())
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = None if path is None else Path(path)
        self._db = sqlite3.connect(":memory:" if path is None else str(path), timeout=10.0, isolation_level=None, check_same_thread=False)
        if path is not None:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("CREATE TABLE IF NOT EXISTS requests (scope TEXT PRIMARY KEY, request TEXT NOT NULL, state TEXT NOT NULL, "
                         "owner TEXT NOT NULL, started_at REAL NOT NULL, finished_at REAL)")
        self._purge_at = 0.0

    def _row(self, scope: str) -> Optional[tuple[str, str, str]]:
        return self._db.execute("SELECT request, state, owner FROM requests WHERE scope=?", (scope,)).fetchone()

    def claim(self, scope: str, request: str, *, repeatable: bool, wait_seconds: float) -> tuple[bool, Any]:
        """``(True, None)`` when the caller must do the work now, ``(False, result)`` when it was already done."""
        until = time.monotonic() + max(0.0, wait_seconds)
        with self._changed:
            self._purge()
            while True:
                try:
                    self._db.execute("INSERT INTO requests VALUES (?,?,?,?,?,NULL)", (scope, request, "running", self._owner, self._clock()))
                    return True, None
                except sqlite3.IntegrityError:
                    row = self._row(scope)
                if row is None:
                    continue  # released or expired in between
                known, state, owner = row
                if known != request:
                    raise IdempotencyConflict("This idempotency key was already used for a different request")
                if state == "running" and owner == self._owner:
                    remaining = until - time.monotonic()
                    if remaining <= 0:
                        raise TaskInProgress("The same request is still being carried out")
                    self._changed.wait(remaining)
                    continue
                if scope in self._results and state in ("completed", "failed"):
                    return False, deepcopy(self._results[scope])
                if state == "completed":
                    raise OutcomeUnknown("This request was already carried out; its result is no longer held and it was not repeated")
                if not repeatable:
                    raise OutcomeUnknown("This request was taken on earlier and may have had effects; it was not repeated")
                changed = self._db.execute("UPDATE requests SET state='running', owner=?, started_at=?, finished_at=NULL "
                                           "WHERE scope=? AND state=? AND owner=?", (self._owner, self._clock(), scope, state, owner)).rowcount
                if changed:
                    return True, None

    def finish(self, scope: str, state: str, result: Any = None, *, keep: bool = False) -> None:
        with self._changed:
            self._db.execute("UPDATE requests SET state=?, finished_at=? WHERE scope=? AND owner=?", (state, self._clock(), scope, self._owner))
            if keep:
                try:
                    self._results[scope] = deepcopy(result)
                    while len(self._results) > self._keep:
                        self._results.popitem(last=False)
                except Exception:  # a result that cannot be copied is simply not held
                    self._results.pop(scope, None)
            self._changed.notify_all()

    def release(self, scope: str) -> None:
        """The request was refused before any work, so it may be sent again."""
        with self._changed:
            self._db.execute("DELETE FROM requests WHERE scope=? AND owner=? AND state='running'", (scope, self._owner))
            self._changed.notify_all()

    def _purge(self) -> None:
        now = self._clock()
        if now >= self._purge_at:
            self._purge_at = now + 3600.0
            self._db.execute("DELETE FROM requests WHERE started_at < ? AND state != 'running'", (now - self._retention,))
            live = {scope for (scope,) in self._db.execute("SELECT scope FROM requests")}
            for scope in [s for s in self._results if s not in live]:
                del self._results[scope]

    def close(self) -> None:
        with self._changed:
            self._db.close()


# ---------------------------------------------------------------------------------------------- the running task
class _Root:
    """What all tasks of one tree share."""

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.cancelled: Optional[str] = None
        self.calls = 0
        self.lock = threading.Lock()


@dataclasses.dataclass(frozen=True)
class Limits:
    max_depth: int = 12
    max_calls: int = 10_000
    duplicate_wait_seconds: float = 30.0


@dataclasses.dataclass
class Task:
    task_id: str
    correlation_id: str
    agent: str
    caller: str
    caller_verified: bool
    capability: Optional[str]
    deadline_at: Optional[float]
    sensitivity: str
    depth: int
    max_depth: int
    max_calls: int
    idempotency_key: Optional[str]
    request: Any
    parent: Optional["Task"]
    root: _Root
    started_at: float
    state: str = "running"
    error: Optional[str] = None
    replayed: bool = False
    late: bool = False
    duration_ms: Optional[float] = None

    @property
    def remaining_seconds(self) -> Optional[float]:
        return None if self.deadline_at is None else self.deadline_at - time.time()

    def check(self) -> None:
        """Stop here if the task was cancelled or its time is up.  Call it between steps that have effects."""
        if self.root.cancelled is not None:
            raise TaskCancelled(f"Task {self.root.task_id} was cancelled: {self.root.cancelled}")
        remaining = self.remaining_seconds
        if remaining is not None and remaining <= 0:
            raise TaskTimedOut(f"The deadline of task {self.task_id} has passed")

    def envelope_for(self, recipient: str, capability: str, **fields: Any) -> dict[str, Any]:
        """The envelope for a sub-task that this task sends."""
        return new_envelope(recipient, capability, caller=self.agent, correlation_id=self.correlation_id, parent_task_id=self.task_id,
                            **{"deadline_at": self.deadline_at, "sensitivity": self.sensitivity, **fields})

    def record(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "parent_task_id": None if self.parent is None else self.parent.task_id,
                "root_task_id": self.root.task_id, "correlation_id": self.correlation_id, "agent": self.agent, "caller": self.caller,
                "caller_verified": self.caller_verified, "capability": self.capability, "depth": self.depth, "state": self.state,
                "error": self.error, "replayed": self.replayed, "late": self.late, "started_at": self.started_at,
                "duration_ms": self.duration_ms}


_current: contextvars.ContextVar[Optional[Task]] = contextvars.ContextVar("slai_current_task", default=None)
_lock = threading.Lock()
_limits = Limits()
_register: Optional[TaskRegister] = None
_register_factory: Callable[[], TaskRegister] = TaskRegister
_trace: Deque[dict[str, Any]] = deque(maxlen=5000)
_running: dict[str, list[_Root]] = {}  # a repeated request may carry the same task id


def configure(*, limits: Limits | None = None, register: Callable[[], TaskRegister] | None = None) -> None:
    """Set process-wide limits and where keyed requests are registered (opened when the first key is used)."""
    global _limits, _register, _register_factory
    with _lock:
        _limits = limits or _limits
        if register is not None:
            if _register is not None:
                _register.close()
            _register, _register_factory = None, register


def _open_register() -> TaskRegister:
    global _register
    with _lock:
        if _register is None:
            _register = _register_factory()
        return _register


def current_task() -> Optional[Task]:
    """The task this code is working for, or ``None`` outside one."""
    return _current.get()


def check_task() -> None:
    """Stop if the current task was cancelled or ran out of time; does nothing outside a task."""
    task = _current.get()
    if task is not None:
        task.check()


def in_task(function: Callable[..., Any]) -> Callable[..., Any]:
    """Bind the current task to ``function`` so that a worker thread continues the same chain."""
    context = contextvars.copy_context()
    return lambda *args, **kwargs: context.copy().run(function, *args, **kwargs)


def cancel_task(task_id: str, reason: str) -> bool:
    """Cancel a running root task and everything under it.  Work stops at its next step, not in the middle of one."""
    with _lock:
        roots = _running.get(task_id, ())
        for root in roots:
            root.cancelled = str(reason)[:200] or "requested"
        return bool(roots)


def task_trace(correlation_id: str | None = None) -> list[dict[str, Any]]:
    """Finished tasks in the order they ended; identities and states only, never content."""
    with _lock:
        return [dict(record) for record in _trace if correlation_id is None or record["correlation_id"] == correlation_id]


# ---------------------------------------------------------------------------------------------- envelopes
def new_envelope(recipient: str, capability: str, *, caller: str, task_id: str | None = None, correlation_id: str | None = None,
                 **optional: Any) -> dict[str, Any]:
    unknown = set(optional) - set(OPTIONAL)
    if unknown:
        raise InvalidEnvelope(f"Unknown envelope fields: {', '.join(sorted(unknown))}")
    task_id = task_id or f"task-{uuid.uuid4().hex}"
    envelope = {"schema": SCHEMA, "task_id": task_id, "correlation_id": correlation_id or task_id, "caller": caller, "recipient": recipient,
                "capability": capability, **{key: value for key, value in optional.items() if value is not None}}
    return parse_envelope(envelope)


def parse_envelope(value: Any) -> dict[str, Any]:
    """A checked copy of an envelope.  Anything missing, unknown or malformed is refused."""
    if not isinstance(value, Mapping):
        raise InvalidEnvelope("The task envelope must be a mapping")
    if value.get("schema") != SCHEMA:
        raise InvalidEnvelope(f"Unsupported envelope schema {str(value.get('schema'))[:40]!r}; this version reads {SCHEMA}")
    missing = [key for key in REQUIRED if value.get(key) in (None, "")]
    unknown = [str(key)[:40] for key in value if key not in REQUIRED + OPTIONAL]
    if missing or unknown:
        raise InvalidEnvelope(f"Envelope fields missing: {missing}; unknown: {unknown}")
    out = {key: item for key, item in value.items() if item is not None}
    for key in (*REQUIRED[1:], "idempotency_key", "parent_task_id"):
        if key in out and not (isinstance(out[key], str) and _IDENTIFIER.match(out[key])):
            raise InvalidEnvelope(f"'{key}' is not a valid identifier")
    if "deadline_at" in out:
        deadline = out["deadline_at"]
        if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline) or deadline <= 0:
            raise InvalidEnvelope("'deadline_at' must be a time in seconds since 1970")
        out["deadline_at"] = float(deadline)
    if out.get("sensitivity", "internal") not in SENSITIVITY:
        raise InvalidEnvelope(f"'sensitivity' must be one of {', '.join(SENSITIVITY)}")
    if "budget" in out:
        budget = out["budget"]
        if (not isinstance(budget, Mapping) or not budget or set(budget) - {"max_calls", "max_depth"}
                or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in budget.values())):
            raise InvalidEnvelope("'budget' holds max_calls and/or max_depth, whole numbers of zero or more")
        out["budget"] = dict(budget)
    return out


def split_envelope(request: Any) -> tuple[Any, Optional[dict[str, Any]]]:
    """The agent's own request and the checked envelope, if there is one."""
    if not isinstance(request, Mapping) or FIELD not in request:
        return request, None
    return {key: value for key, value in request.items() if key != FIELD}, parse_envelope(request[FIELD])


def _bind(agent: str, request: Any, envelope: Optional[dict[str, Any]], caller: Optional[str], key: Optional[str]) -> Task:
    parent, name = _current.get(), agent_key(agent)
    given = envelope or {}
    if envelope is not None:
        if agent_key(envelope["recipient"]) != name:
            raise InvalidEnvelope(f"The envelope is addressed to '{envelope['recipient']}', not to '{name}'")
        named = {str(request[key]) for key in _CAPABILITY_FIELDS if isinstance(request, Mapping) and isinstance(request.get(key), str)}
        if named and envelope["capability"] not in named | {"execute"}:
            raise InvalidEnvelope(f"The envelope allows '{envelope['capability']}', the request asks for something else")
    verified = None if caller is None else agent_key(caller)
    if parent is not None:
        verified = parent.agent
        if given.get("parent_task_id") not in (None, parent.task_id):
            raise InvalidEnvelope("The envelope names a parent task that is not the one running")
        if given.get("correlation_id") not in (None, parent.correlation_id):
            raise InvalidEnvelope("A sub-task must keep the correlation id of its parent")
    if verified is not None and envelope is not None and agent_key(envelope["caller"]) != verified:
        raise InvalidEnvelope(f"The envelope says it comes from '{envelope['caller']}', but '{verified}' sent it")
    budget = given.get("budget", {})
    depth = 0 if parent is None else parent.depth + 1
    task_id = given.get("task_id") or f"task-{uuid.uuid4().hex}"
    deadlines = [d for d in (given.get("deadline_at"), None if parent is None else parent.deadline_at) if d is not None]
    levels = [given.get("sensitivity", "internal"), "public" if parent is None else parent.sensitivity]
    calls_left = _limits.max_calls if parent is None else parent.max_calls
    if "max_calls" in budget:
        used = 0 if parent is None else parent.root.calls
        calls_left = min(calls_left, used + budget["max_calls"] + 1)
    return Task(
        task_id=task_id, correlation_id=given.get("correlation_id") or (task_id if parent is None else parent.correlation_id), agent=name,
        caller=verified or given.get("caller") or "external", caller_verified=verified is not None, capability=given.get("capability"),
        deadline_at=min(deadlines) if deadlines else None, sensitivity=max(levels, key=SENSITIVITY.index), depth=depth,
        max_depth=min(depth + budget.get("max_depth", _limits.max_depth), _limits.max_depth if parent is None else parent.max_depth),
        max_calls=calls_left, idempotency_key=given.get("idempotency_key") or key,
        request=request, parent=parent, root=_Root(task_id) if parent is None else parent.root, started_at=time.time())


def _same_request(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        return request_digest(a) == request_digest(b)
    except (TypeError, ValueError, RecursionError):
        return False


def _admit(task: Task) -> None:
    task.check()
    with task.root.lock:
        if task.root.calls >= task.max_calls:
            raise DelegationLimit(f"The budget of {task.max_calls} calls of task {task.root.task_id} is used up")
        task.root.calls += 1
    if task.depth > task.max_depth:
        raise DelegationLimit(f"Tasks may be {task.max_depth} levels deep; '{task.agent}' would be level {task.depth}")
    ancestor = task.parent
    while ancestor is not None:
        if ancestor.agent == task.agent and _same_request(ancestor.request, task.request):
            raise DelegationLoop(f"'{task.agent}' is already working on this request in the same chain")
        ancestor = ancestor.parent


@contextmanager
def task_scope(agent: str, request: Any, envelope: Optional[dict[str, Any]] = None, *, caller: str | None = None,
               idempotency_key: str | None = None) -> Iterator[Task]:
    """Run one agent's task inside the chain of tasks it belongs to."""
    task = _bind(agent, request, envelope, caller, idempotency_key)
    began, token = time.monotonic(), None
    try:
        _admit(task)
        if task.parent is None:
            with _lock:
                _running.setdefault(task.task_id, []).append(task.root)
        token = _current.set(task)
        yield task
        if task.state == "running":
            task.state = "completed"
    except TaskCancelled as exc:
        task.state, task.error = "cancelled", exc.code
        raise
    except TaskTimedOut as exc:
        task.state, task.error = "timed_out", exc.code
        raise
    except PermissionError as exc:
        task.state, task.error = "refused", getattr(exc, "code", type(exc).__name__)
        raise
    except BaseException as exc:
        task.state, task.error = "failed", type(exc).__name__
        raise
    finally:
        if token is not None:
            _current.reset(token)
        remaining = task.remaining_seconds
        task.late = task.state == "completed" and remaining is not None and remaining < 0
        task.duration_ms = (time.monotonic() - began) * 1000.0
        task.request = None  # the trace and children that outlive the call must not hold content
        with _lock:
            if token is not None and task.parent is None:
                _running[task.task_id].remove(task.root)
                if not _running[task.task_id]:
                    del _running[task.task_id]
            _trace.append(task.record())


def once(task: Task, request: Any, work: Callable[[], Any], *, tenant: str = "", repeatable: bool = False,
         is_failure: Callable[[Any], bool] = lambda result: False) -> Any:
    """Do ``work`` unless this keyed request was already taken on; then return, or refuse because of, its earlier outcome.

    The key belongs to one caller, tenant and agent.  A failed outcome is returned again as well: the earlier attempt may have
    had effects, so trying again is a decision that needs a new key.
    """
    if task.idempotency_key is None:
        return work()
    content = {k: v for k, v in request.items() if k not in _IDENTITY_FIELDS} if isinstance(request, Mapping) else request
    try:
        digest = request_digest(content)
    except (TypeError, ValueError, RecursionError) as exc:
        raise InvalidEnvelope(f"An idempotency key needs a request that can be compared: {exc}") from exc
    scope = request_digest([task.agent, task.caller, tenant, task.idempotency_key])
    register = _open_register()
    remaining = task.remaining_seconds
    wait = _limits.duplicate_wait_seconds if remaining is None else min(_limits.duplicate_wait_seconds, remaining)
    mine, result = register.claim(scope, digest, repeatable=repeatable, wait_seconds=wait)
    if not mine:
        task.replayed = True
        return result
    try:
        task.check()  # the wait may have used up the time
    except TaskRefused:
        register.release(scope)
        raise
    try:
        result = work()
    except BaseException:
        register.finish(scope, "interrupted")
        raise
    register.finish(scope, "failed" if is_failure(result) else "completed", result, keep=True)
    return result


__all__ = [
    "DelegationLimit", "DelegationLoop", "FIELD", "IdempotencyConflict", "InvalidEnvelope", "Limits", "OutcomeUnknown", "SCHEMA",
    "Task", "TaskCancelled", "TaskInProgress", "TaskRefused", "TaskRegister", "TaskTimedOut", "agent_key", "cancel_task", "check_task",
    "configure", "current_task", "in_task", "new_envelope", "once", "parse_envelope", "request_digest", "split_envelope", "task_scope",
    "task_trace",
]

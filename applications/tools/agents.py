"""Loading and calling SLAI agents, once, for every application.

An application never copies agent code and never stands in for an agent that is missing. It declares the agents it uses as
:class:`AgentSpec` rows; :class:`AgentHub` imports each one lazily from the SLAI checkout (``src.agents.<module>``), builds it with the SLAI
``SharedMemory`` (or with a factory the application registers), and records every call so a status view reports only calls that were made.

* :meth:`AgentHub.require` raises :class:`~applications.tools.errors.DependencyMissing` (with the real import error as its reason) when an
  agent cannot be loaded. There is no second code path that computes the answer another way.
* :meth:`AgentHub.call` is ``agent.perform_task(payload)`` with timing, a recorded outcome and the agent's own errors turned into
  :class:`~applications.tools.errors.BadRequest` (the request was refused by the agent), not into a server fault.

Tests give the hub their own ``importer`` so they can exercise the hub without the SLAI checkout; the application never does.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, ContextManager, Iterable, Iterator, Mapping

from .errors import BadRequest, DependencyMissing

AGENTS_PACKAGE = "src.agents"
MEMORY_MODULE = "src.agents.collaborative.shared_memory"
KEEP_CALLS = 200


@dataclass(frozen=True)
class AgentSpec:
    key: str            # the name used in the API and in factory registrations
    label: str          # what a person sees ("Spatial Agent")
    module: str         # module under src.agents
    cls: str            # class in that module
    purpose: str = ""   # what the application uses it for


def _observed(agent: str, payload: Mapping[str, Any]) -> ContextManager[Any]:
    """SLAI Communication's execution record, when a host has installed a runtime. Never imports ``src`` by itself."""
    manager = sys.modules.get("src.communication.communication_manager")
    if manager is None or manager.installed_communication() is None:
        return nullcontext()
    from src.communication.communication_integration import APPLICATION_PRINCIPAL, observe_execution
    return observe_execution(agent, payload, caller=APPLICATION_PRINCIPAL)


_observing: ContextVar[str | None] = ContextVar("agent_hub_observing", default=None)


@contextmanager
def observed_execution(agent: str, payload: Mapping[str, Any]) -> Iterator[Any]:
    """Record one execution of ``agent`` once, however many hub layers it passes through.

    Yields the outcome to mark as failed, or ``None`` when nothing is recorded here: no runtime, or an enclosing block already records this agent.
    """
    name = "".join(str(agent).split())
    if _observing.get() == name:
        yield None
        return
    token = _observing.set(name)
    try:
        with _observed(agent, payload) as outcome:
            yield outcome
    finally:
        _observing.reset(token)


class AgentHub:
    def __init__(self, specs: Iterable[AgentSpec], *, importer: Callable[[str], Any] = importlib.import_module,
                 package: str = AGENTS_PACKAGE, memory_module: str = MEMORY_MODULE) -> None:
        self.specs = {s.key: s for s in specs}
        self._importer, self._package, self._memory_module = importer, package, memory_module
        self._lock = threading.RLock()
        self._agents: dict[str, Any] = {}
        self._reasons: dict[str, str] = {}
        self._memory: Any = None
        self._factories: dict[str, Callable[[Any], Any]] = {}
        self._probes: dict[str, dict[str, Any]] = {}
        self.calls: list[dict[str, Any]] = []

    # ------------------------------------------------------------------------------------------------------------- loading
    def register_factory(self, key: str, factory: Callable[[Any], Any]) -> None:
        """How to build one agent when its default constructor is not enough. ``factory(module)`` returns the instance."""
        self._factories[key] = factory

    def shared_memory(self) -> Any:
        if self._memory is None:
            self._memory = self._importer(self._memory_module).SharedMemory()
        return self._memory

    def load(self, key: str) -> Any | None:
        spec = self.specs[key]
        with self._lock:
            if key in self._agents:
                return self._agents[key]
            if key in self._reasons:
                return None
            try:
                module = self._importer(f"{self._package}.{spec.module}")
                factory = self._factories.get(key)
                self._agents[key] = factory(module) if factory else getattr(module, spec.cls)(self.shared_memory(), None)
            except Exception as exc:                          # noqa: BLE001 - whatever stops an agent loading is reported as its reason
                self._reasons[key] = f"{type(exc).__name__}: {exc}"
                return None
            return self._agents[key]

    def reset(self, key: str) -> None:
        """Forget a cached load failure so the next :meth:`load` tries again. A working agent is left in place."""
        with self._lock:
            self._reasons.pop(key, None)

    def available(self, key: str) -> bool:
        return self.load(key) is not None

    def reason(self, key: str) -> str | None:
        self.load(key)
        return self._reasons.get(key)

    def require(self, key: str) -> Any:
        agent = self.load(key)
        if agent is None:
            raise DependencyMissing(f"The SLAI {self.specs[key].label} is not available", details={"reason": self._reasons.get(key)},
                                    hint="Start the application with the Python environment SLAI itself runs in, then check it with --check.")
        return agent

    def present(self, key: str) -> bool:
        """Whether this SLAI checkout contains the agent's module at all (without importing it)."""
        try:
            return importlib.util.find_spec(f"{self._package}.{self.specs[key].module}") is not None
        except (ImportError, ValueError):
            return False

    def probe(self, key: str) -> dict[str, Any]:
        """Whether the agent's module imports on this computer, without building the agent (so nothing is started). What was observed, once:
        ``{"importable": True, "error": None}`` or ``{"importable": False, "error": "<ExceptionType>: <message>"}``."""
        spec = self.specs[key]
        with self._lock:
            if key in self._probes:
                return dict(self._probes[key])
            try:
                self._importer(f"{self._package}.{spec.module}")
                result: dict[str, Any] = {"importable": True, "error": None}
            except Exception as exc:                          # noqa: BLE001 - whatever stops the import is the answer
                result = {"importable": False, "error": f"{type(exc).__name__}: {exc}"}
            self._probes[key] = result
            return dict(result)

    # ------------------------------------------------------------------------------------------------------------- calling
    def record(self, agent: str, operation: str, request_id: Any = None, ms: float | None = None, ok: bool = True) -> None:
        with self._lock:
            row: dict[str, Any] = {"agent": agent, "operation": operation, "request_id": request_id, "ok": bool(ok)}
            if ms is not None:
                row["ms"] = round(float(ms), 3)
            self.calls.append(row)
            del self.calls[:-KEEP_CALLS]

    @contextmanager
    def timed(self, agent: str, operation: str, request_id: Any = None) -> Iterator[dict[str, Any]]:
        """Time one call to an agent and record it exactly once, whatever happens. Inside the block the caller may set ``call["request_id"]`` and
        ``call["ok"]``; an exception records a failed call and propagates unchanged."""
        call: dict[str, Any] = {"request_id": request_id, "ok": True}
        started = time.perf_counter()
        try:
            # Direct component calls are recorded like AgentHub.call; "Reader Agent" is the agent ReaderAgent.
            with observed_execution("".join(agent.split()), {}) as observed:
                yield call
                if not call["ok"] and observed is not None:
                    observed.failed()
        except BaseException:
            call["ok"] = False
            raise
        finally:
            self.record(agent, operation, call["request_id"], (time.perf_counter() - started) * 1000, ok=bool(call["ok"]))

    def call(self, key: str, payload: Mapping[str, Any]) -> Any:
        """``perform_task`` on the agent, returning its ``result``. A refusal by the agent is a :class:`BadRequest`; a missing agent is not hidden."""
        agent, label, operation = self.require(key), self.specs[key].label, str(payload.get("operation", payload.get("op", "")))
        started = time.perf_counter()
        try:
            # Applications call agents directly, so Communication records the exchange here (no-op without a runtime).
            with observed_execution(getattr(agent, "name", None) or label, payload) as observed:
                answer = agent.perform_task(dict(payload))
                if not (isinstance(answer, Mapping) and answer.get("status") == "ok"):
                    if observed is not None:
                        observed.failed()
        except Exception as exc:                              # noqa: BLE001
            self.record(label, operation, None, (time.perf_counter() - started) * 1000, ok=False)
            if type(exc).__module__.startswith(self._package.split(".")[0] + "."):
                raise BadRequest(str(exc) or type(exc).__name__, details={"agent": label, "error": type(exc).__name__}) from exc
            raise
        good = isinstance(answer, Mapping) and answer.get("status") == "ok"
        self.record(label, operation, answer.get("request_id") if isinstance(answer, Mapping) else None, (time.perf_counter() - started) * 1000, ok=good)
        if not good:
            raise BadRequest(f"The {label} did not return a result", details={"agent": label, "answer": str(answer)[:400]})
        return answer["result"]

    def health(self) -> dict[str, Any]:
        """Per agent and operation: calls, failures and latency (mean, 95th percentile, maximum), computed from the recorded calls."""
        with self._lock:
            calls = list(self.calls)
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for c in calls:
            groups.setdefault((c["agent"], c["operation"]), []).append(c)
        rows = []
        for (agent, op), cs in sorted(groups.items()):
            ms = sorted(float(c["ms"]) for c in cs if "ms" in c)
            row: dict[str, Any] = {"agent": agent, "operation": op, "calls": len(cs), "failures": sum(1 for c in cs if not c.get("ok", True)), "timed": len(ms)}
            if ms:
                row.update({"mean_ms": round(sum(ms) / len(ms), 3), "p95_ms": round(ms[min(len(ms) - 1, math.ceil(0.95 * len(ms)) - 1)], 3), "max_ms": round(ms[-1], 3)})
            rows.append(row)
        return {"operations": rows, "calls": len(calls), "basis": f"the last {KEEP_CALLS} agent calls made in this session"}

    def status(self) -> list[dict[str, Any]]:
        out = []
        for key, spec in self.specs.items():
            ok = self.available(key)
            row: dict[str, Any] = {"key": key, "label": spec.label, "purpose": spec.purpose, "present": self.present(key), "available": ok}
            if not ok:
                row["reason"] = self._reasons.get(key)
            out.append(row)
        return out

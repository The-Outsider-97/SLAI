"""SLAI PedagogyAgent: thin BaseAgent façade over the Pedagogy subsystem.

Role: human learning: competency graphs, assessment evidence, mastery estimates and bounded tutoring decisions.

The agent owns SLAI integration only: validation of the request envelope, BaseAgent lifecycle, governed dispatch, agent-level
caps, scoped shared-memory summaries, metrics and failure normalisation.  Domain logic, configuration and memory belong to
:mod:`src.agents.pedagogy`.

* Settings come only from the ``pedagogy_agent`` section of ``agents_config.yaml``.  The agent neither imports the subsystem's
  configuration loader nor reads its file; it passes down typed caps that can narrow, never widen, the subsystem's limits.
* Every public capability goes through :meth:`BaseAgent.execute`, so Governance sees direct and delegated calls alike.
* Trusted services are installed with the module-level :func:`bind_trusted_runtime`.  It is not a method, because public
  methods are registered as delegable capabilities.
* Answers, scores, estimates and learner references are never published, logged or previewed; shared memory receives identifiers, status and counts.
"""
from __future__ import annotations

__version__ = "2.5.0"

import threading
import time

from collections import Counter
from collections.abc import Mapping
from typing import Any, Dict, Optional

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from .base.utils.config_contract import ConfigContractError, assert_valid_config_contract
from .base.utils.main_config_loader import get_config_section, load_global_config
from .base_agent import BaseAgent
from .pedagogy.pedagogy_engine import PedagogyEngine
from .pedagogy.pedagogy_types import RuntimeLimits
from .pedagogy.utils.pedagogy_errors import PedagogyConfigurationError, PedagogyError, PedagogyValidationError
from .runtime_contracts import RuntimeLifecycle

logger = get_logger("Pedagogy Agent")
printer = PrettyPrinter()

#: Supported operations; each is a method of this agent and of the engine.
_OPERATIONS = (
    "build_curriculum", "create_session", "get_status", "design_exercise", "assess_learner", "next_intervention", "submit_response",
    "request_hint", "get_progress", "get_due_reviews", "pause_session", "resume_session", "close_session", "delete_learner_data",
)
#: operations that touch no tenant data and therefore take no tenant
_STATELESS_OPERATIONS = frozenset({"build_curriculum", "design_exercise"})
_TASK_KEYS = {"operation", "payload", "governance_context"}


class PedagogyAgent(BaseAgent):
    """Instructional decisions for human learners; one bounded step per call, never a high-stakes judgement."""

    AGENT_KEY = "pedagogy_agent"
    CHECKPOINTING_SUPPORTED = False  # state is recovered from the subsystem's protected memory
    alternative_execute_is_safe_after_failure = False

    _ALLOWED_CONFIG_KEYS = {
        "enabled", "strict_validation", "allowed_operations", "default_tenant_id", "shared_memory_enabled", "publish_shared_summaries",
        "shared_summary_key_prefix", "shared_latest_key", "shared_event_topic", "shared_memory_ttl_seconds", "metrics_enabled",
        "max_request_bytes", "max_sessions", "max_competencies", "timeout_seconds",
    }

    def __init__(self, shared_memory: Any, agent_factory: Any, config: Optional[Mapping[str, Any]] = None, *, checkpoint_manager: Any = None) -> None:
        super().__init__(shared_memory=shared_memory, agent_factory=agent_factory, checkpoint_manager=checkpoint_manager)
        self._metrics_lock = threading.RLock()
        self.config = load_global_config()
        self.pedagogy_config = dict(get_config_section(self.AGENT_KEY) or {})
        if config is not None:
            if not isinstance(config, Mapping):
                raise PedagogyConfigurationError("PedagogyAgent config override must be a mapping")
            self.pedagogy_config.update(dict(config))
        try:
            assert_valid_config_contract(global_config=self.config, agent_key=self.AGENT_KEY, agent_config=self.pedagogy_config, agent_allowed_keys=self._ALLOWED_CONFIG_KEYS,
                                         required_agent_keys={"enabled"}, require_global_keys=False, require_agent_section=True, warn_unknown_global_keys=False, logger=logger)
        except ConfigContractError as exc:
            raise PedagogyConfigurationError("PedagogyAgent configuration violates the SLAI agent contract", context={"agent_key": self.AGENT_KEY}, cause=exc) from exc
        self._load_agent_config()
        self._engine: Optional[PedagogyEngine] = PedagogyEngine(limits=self._limits) if self.enabled else None
        self._requests_total = self._requests_success = self._requests_failed = 0
        self._runtime_total_ms = 0.0
        self._operation_counts: Counter[str] = Counter()
        self._failure_types: Counter[str] = Counter()
        self._shared_publication_failures = 0
        logger.info("PedagogyAgent initialized | enabled=%s | publish=%s", self.enabled, self.publish_shared_summaries)

    # ------------------------------------------------------------------ agent-level configuration
    def _setting(self, key: str, default: Any, kind: type, message: str) -> Any:
        value = self.pedagogy_config.get(key, default)
        if not isinstance(value, kind) or (kind is str and not value.strip()):
            raise PedagogyConfigurationError(f"pedagogy_agent.{key} must be {message}")
        return value

    def _cap(self, key: str, *, whole: bool = True) -> Any:
        value = self.pedagogy_config.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or value <= 0:
            raise PedagogyConfigurationError(f"pedagogy_agent.{key} must be null or positive")
        return value

    def _load_agent_config(self) -> None:
        self.enabled = self._setting("enabled", True, bool, "boolean")
        self.strict_validation = self._setting("strict_validation", True, bool, "boolean")
        self.metrics_enabled = self._setting("metrics_enabled", True, bool, "boolean")
        self.shared_memory_enabled = self._setting("shared_memory_enabled", True, bool, "boolean")
        self.publish_shared_summaries = self._setting("publish_shared_summaries", True, bool, "boolean")
        self.shared_summary_key_prefix = self._setting("shared_summary_key_prefix", "pedagogy_agent.item", str, "non-empty text")
        self.shared_latest_key = self._setting("shared_latest_key", "pedagogy_agent.latest", str, "non-empty text")
        self.shared_event_topic = self._setting("shared_event_topic", "pedagogy.events", str, "non-empty text")
        self.default_tenant_id = self._setting("default_tenant_id", "default", str, "non-empty text")
        self.shared_memory_ttl_seconds = self._cap("shared_memory_ttl_seconds", whole=False)
        allowed = self.pedagogy_config.get("allowed_operations", list(_OPERATIONS))
        if not isinstance(allowed, (list, tuple)) or not allowed or not set(allowed) <= set(_OPERATIONS):
            raise PedagogyConfigurationError("pedagogy_agent.allowed_operations must list supported operations")
        self.allowed_operations = frozenset(allowed)
        self._limits = RuntimeLimits(max_request_bytes=self._cap("max_request_bytes"), max_sessions=self._cap("max_sessions"), max_competencies=self._cap("max_competencies"), timeout_seconds=self._cap("timeout_seconds", whole=False))

    # ------------------------------------------------------------------ capabilities (each is governed through execute)
    def _call(self, operation: str, request: Dict[str, Any]) -> Any:
        context = request.pop("governance_context", None)
        task: Dict[str, Any] = {"operation": operation, "payload": request}
        if context is not None:
            task["governance_context"] = context
        return self.execute(task)

    def build_curriculum(self, **request: Any) -> Any:
        """Validate a competency graph and order it towards the goals."""
        return self._call("build_curriculum", request)

    def create_session(self, **request: Any) -> Any:
        """Start a session for a learner; nothing is kept beyond it unless asked and authorised."""
        return self._call("create_session", request)

    def get_status(self, **request: Any) -> Any:
        """State of a session."""
        return self._call("get_status", request)

    def design_exercise(self, **request: Any) -> Any:
        """An exercise with a computed and verified answer."""
        return self._call("design_exercise", request)

    def assess_learner(self, **request: Any) -> Any:
        """A diagnostic selection of exercises for unknown competencies."""
        return self._call("assess_learner", request)

    def next_intervention(self, **request: Any) -> Any:
        """The next bounded teaching step and the reason for it."""
        return self._call("next_intervention", request)

    def submit_response(self, **request: Any) -> Any:
        """Evaluate one response, give feedback and update the evidence once."""
        return self._call("submit_response", request)

    def request_hint(self, **request: Any) -> Any:
        """The next hint; it marks the attempt as assisted."""
        return self._call("request_hint", request)

    def get_progress(self, **request: Any) -> Any:
        """Mastery, uncertainty, assistance, retention and transfer per competency."""
        return self._call("get_progress", request)

    def get_due_reviews(self, **request: Any) -> Any:
        """Proposed review dates; nothing is scheduled."""
        return self._call("get_due_reviews", request)

    def pause_session(self, **request: Any) -> Any:
        """Pause a session."""
        return self._call("pause_session", request)

    def resume_session(self, **request: Any) -> Any:
        """Resume a paused session."""
        return self._call("resume_session", request)

    def close_session(self, **request: Any) -> Any:
        """End a session."""
        return self._call("close_session", request)

    def delete_learner_data(self, **request: Any) -> Any:
        """Erase the stored records of the verified learner."""
        return self._call("delete_learner_data", request)


    # ------------------------------------------------------------------ BaseAgent hooks
    def perform_task(self, task_data: Any) -> Dict[str, Any]:
        started = time.perf_counter()
        operation = task_data.get("operation") if isinstance(task_data, Mapping) else None
        label = operation if isinstance(operation, str) and operation in _OPERATIONS else "invalid"
        try:
            operation, request = self._validated(task_data)
            data = getattr(self._engine, operation)(request)
        except BaseException as exc:
            self._record(label, started, exc)
            raise
        self._record(operation, started, None)
        self._publish_summary(operation, data)
        return {"ok": True, "status": "success", "operation": operation, "disposition": data.get("disposition", "complete"), "data": data}

    def _validated(self, task_data: Any) -> tuple[str, Dict[str, Any]]:
        if not self.enabled or self._engine is None:
            raise PedagogyConfigurationError("PedagogyAgent is disabled")
        if not isinstance(task_data, Mapping):
            raise PedagogyValidationError("PedagogyAgent request must be a mapping")
        unknown = set(task_data) - _TASK_KEYS
        if unknown and self.strict_validation:
            raise PedagogyValidationError("Unknown PedagogyAgent request fields", context={"unknown": ",".join(sorted(map(str, unknown)))[:60]})
        operation, payload = task_data.get("operation"), task_data.get("payload")
        if not isinstance(operation, str) or operation not in self.allowed_operations:
            raise PedagogyValidationError("Unsupported or disabled pedagogy operation", context={"operation": str(operation)[:40]})
        if not isinstance(payload, Mapping):
            raise PedagogyValidationError("payload must be a mapping")
        request = dict(payload)
        if operation not in _STATELESS_OPERATIONS:
            request.setdefault("tenant_id", self.default_tenant_id)
        return operation, request

    def alternative_execute(self, task_data: Any, original_error: Optional[BaseException] = None) -> Dict[str, Any]:
        """A refused request is never processed another way: that could repeat it or spread private content."""
        return {"status": "failed", "reason": "Pedagogy operation rejected", "error_type": type(original_error).__name__ if original_error else None}

    @staticmethod
    def _preview(value: Any, limit: int = 300) -> str:
        operation = value.get("operation") if isinstance(value, Mapping) else None
        return f"[pedagogy data redacted{': ' + str(operation)[:40] if operation else ''}]"

    # ------------------------------------------------------------------ publication, metrics, lifecycle
    def _publish_summary(self, operation: str, data: Mapping[str, Any]) -> None:
        """Identifiers, status and counts of one stored item; never content."""
        summary = data.get("summary")
        if not (self.shared_memory_enabled and self.publish_shared_summaries) or not isinstance(summary, Mapping):
            return
        record = {**summary, "operation": operation, "timestamp": time.time()}
        key = f"{self.shared_summary_key_prefix}:{summary['session_id']}"
        try:
            self.shared_memory.set(key, record, ttl=self.shared_memory_ttl_seconds)
            self.shared_memory.set(self.shared_latest_key, {"session_id": summary["session_id"], "key": key, "timestamp": record["timestamp"]}, ttl=self.shared_memory_ttl_seconds)
            publisher = getattr(self.shared_memory, "publish", None)
            if callable(publisher):
                publisher(self.shared_event_topic, {"event": f"pedagogy.{operation}", **record})
        except Exception as exc:
            with self._metrics_lock:
                self._shared_publication_failures += 1
            logger.warning("Shared summary publication failed | type=%s", type(exc).__name__)

    def _record(self, operation: str, started: float, error: Optional[BaseException]) -> None:
        if not self.metrics_enabled:
            return
        with self._metrics_lock:
            self._requests_total += 1
            self._operation_counts[operation] += 1
            self._runtime_total_ms += (time.perf_counter() - started) * 1000.0
            if error is None:
                self._requests_success += 1
            else:
                self._requests_failed += 1
                self._failure_types[str(getattr(error, "code", "")) if isinstance(error, PedagogyError) else type(error).__name__] += 1

    def metrics_snapshot(self) -> Dict[str, Any]:
        with self._metrics_lock:
            total = self._requests_total
            return {
                "requests_total": total, "requests_success": self._requests_success, "requests_failed": self._requests_failed,
                "success_rate": self._requests_success / total if total else 0.0, "average_runtime_ms": self._runtime_total_ms / total if total else 0.0,
                "operations": dict(self._operation_counts), "failure_types": dict(self._failure_types), "shared_publication_failures": self._shared_publication_failures,
            }

    def diagnostics(self) -> Dict[str, Any]:
        return {"agent": self.name, "enabled": self.enabled, "engine": None if self._engine is None else self._engine.stats(),
                "shared_memory": {"enabled": self.shared_memory_enabled, "publish_summaries": self.publish_shared_summaries}, "metrics": self.metrics_snapshot(), "runtime": self.runtime_status()}

    def shutdown(self) -> None:
        if not self._begin_shutdown():
            return
        self.transition_runtime_lifecycle(RuntimeLifecycle.STOPPED)
        self.operational_state = "stopped"
        logger.info("PedagogyAgent stopped | agent_id=%s", self.agent_id)


def bind_trusted_runtime(agent: PedagogyAgent, *, memory_store: Any = None, domain: Any = None, items: Any = None, grader: Any = None, explainer: Any = None, access: Any = None) -> None:
    """Composition-root hook that installs trusted services into the agent's subsystem.

    * ``memory_store``: protected store (SecureMemory)
    * ``domain``: verified domain computation, for example StemDomainPort
    * ``items``: registry of reviewed exercises
    * ``grader``: rubric evaluator for open answers
    * ``explainer``: source of explanations, for example a Language or Knowledge adapter
    * ``access``: resolver of verified identities
    """
    if not isinstance(agent, PedagogyAgent) or agent._engine is None:
        raise PedagogyConfigurationError("A running PedagogyAgent is required")
    agent._engine.bind_trusted_runtime(memory_store=memory_store, domain=domain, items=items, grader=grader, explainer=explainer, access=access)


__all__ = ["PedagogyAgent", "bind_trusted_runtime"]

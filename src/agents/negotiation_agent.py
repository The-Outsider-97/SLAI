"""SLAI NegotiationAgent: thin BaseAgent façade over the Negotiation subsystem.

The agent owns SLAI integration only: request validation against its own contract, BaseAgent
lifecycle participation, governed dispatch, agent-level caps, scoped shared-memory summaries,
metrics and failure normalisation.  Negotiation intelligence, configuration, memory and protocol
rules belong to :mod:`src.agents.negotiation`.

Boundaries enforced here
------------------------
* Settings come only from the ``negotiation_agent`` section of ``agents_config.yaml``.  The agent
  neither imports the subsystem configuration loader nor reads or forwards its file or keys; the
  subsystem validates and pins its own configuration.  The only things passed down are typed runtime
  limits (they can narrow, never widen, the subsystem's settings).
* Every public capability method routes through :meth:`BaseAgent.execute`, so the Governance gate and
  effect boundary see every call -- including delegated calls that invoke a method directly.
* Trusted runtime bindings (communication, approval authority, execution boundary, mandates, identity
  resolver, protected memory) are installed by the composition root through the *module-level*
  :func:`bind_trusted_runtime`, not a public method: a public method would be registered as a
  delegable capability.
* Shared memory receives only scoped summaries (ids, status, revision, counts).  Terms, preferences,
  beliefs and counterpart data are never published, logged or previewed.
"""
from __future__ import annotations

__version__ = "2.4.0"

import threading
import time

from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any, Dict, Optional

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from .base.utils.config_contract import ConfigContractError, assert_valid_config_contract
from .base.utils.main_config_loader import get_config_section, load_global_config
from .base_agent import BaseAgent
from .negotiation.negotiation_engine import NegotiationEngine
from .negotiation.negotiation_types import RuntimeLimits
from .negotiation.utils.negotiation_errors import (
    NegotiationConfigurationError,
    NegotiationError,
    NegotiationValidationError,
)
from .runtime_contracts import RuntimeLifecycle

logger = get_logger("Negotiation Agent")
printer = PrettyPrinter()

#: operation name -> NegotiationEngine method
_OPERATIONS: Dict[str, str] = {
    "create_session": "create_session",
    "get_status": "get_status",
    "set_preferences": "set_preferences",
    "evaluate_offer": "evaluate_offer",
    "step": "step",
    "mediate": "mediate",
    "evaluate_coalition": "evaluate_coalition",
    "analyze_bargaining": "analyze_bargaining",
    "propose_agreement": "propose_agreement",
    "request_authorization": "request_authorization",
    "authorize_agreement": "authorize_agreement",
    "commit_agreement": "commit_agreement",
    "reconcile_agreement": "reconcile_agreement",
    "satisfy_condition": "satisfy_condition",
    "close_session": "close_session",
    "analyze_outcome": "analyze_outcome",
    "delete_session": "delete_session",
}
#: analytical operations that touch no session and therefore take no tenant
_STATELESS_OPERATIONS = frozenset({"mediate", "evaluate_coalition", "analyze_bargaining"})
_TASK_KEYS = {"operation", "payload", "governance_context"}


class NegotiationAgent(BaseAgent):
    """Advisory-by-default negotiation capability; binding commitments only through Governance and Execution."""

    AGENT_KEY = "negotiation_agent"
    CHECKPOINTING_SUPPORTED = False  # session state is recovered from the subsystem's protected memory
    alternative_execute_is_safe_after_failure = False

    _ALLOWED_CONFIG_KEYS = {
        "enabled",
        "strict_validation",
        "allowed_operations",
        "default_tenant_id",
        "shared_memory_enabled",
        "publish_shared_summaries",
        "shared_summary_key_prefix",
        "shared_latest_key",
        "shared_event_topic",
        "shared_memory_ttl_seconds",
        "max_sessions",
        "max_candidates",
        "max_rounds",
        "max_lifetime_seconds",
        "max_message_bytes",
        "timeout_seconds",
        "metrics_enabled",
    }

    def __init__(
        self,
        shared_memory: Any,
        agent_factory: Any,
        config: Optional[Mapping[str, Any]] = None,
        *,
        checkpoint_manager: Any = None,
    ) -> None:
        super().__init__(shared_memory=shared_memory, agent_factory=agent_factory, checkpoint_manager=checkpoint_manager)
        self._metrics_lock = threading.RLock()
        self.config = load_global_config()
        self.negotiation_config = dict(get_config_section(self.AGENT_KEY) or {})
        if config is not None:
            if not isinstance(config, Mapping):
                raise NegotiationConfigurationError("NegotiationAgent config override must be a mapping")
            self.negotiation_config.update(dict(config))
        try:
            assert_valid_config_contract(
                global_config=self.config,
                agent_key=self.AGENT_KEY,
                agent_config=self.negotiation_config,
                agent_allowed_keys=self._ALLOWED_CONFIG_KEYS,
                required_agent_keys={"enabled"},
                require_global_keys=False,
                require_agent_section=True,
                warn_unknown_global_keys=False,
                logger=logger,
            )
        except ConfigContractError as exc:
            raise NegotiationConfigurationError("NegotiationAgent configuration violates the SLAI agent contract", context={"agent_key": self.AGENT_KEY}, cause=exc) from exc
        self._load_agent_config()
        self._engine: Optional[NegotiationEngine] = None
        if self.enabled:
            self._engine = NegotiationEngine(limits=self._limits)
        self._requests_total = self._requests_success = self._requests_failed = 0
        self._runtime_total_ms = 0.0
        self._operation_counts: Counter[str] = Counter()
        self._failure_types: Counter[str] = Counter()
        self._shared_publication_failures = 0
        logger.info("NegotiationAgent initialized | enabled=%s | publish=%s", self.enabled, self.publish_shared_summaries)

    # ------------------------------------------------------------------ agent-level configuration
    @staticmethod
    def _bool(cfg: Mapping[str, Any], key: str, default: bool) -> bool:
        value = cfg.get(key, default)
        if not isinstance(value, bool):
            raise NegotiationConfigurationError(f"negotiation_agent.{key} must be boolean")
        return value

    @staticmethod
    def _optional_int(cfg: Mapping[str, Any], key: str) -> Optional[int]:
        value = cfg.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise NegotiationConfigurationError(f"negotiation_agent.{key} must be null or a positive integer")
        return value

    @staticmethod
    def _text(cfg: Mapping[str, Any], key: str, default: str) -> str:
        value = str(cfg.get(key, default)).strip()
        if not value:
            raise NegotiationConfigurationError(f"negotiation_agent.{key} must be non-empty")
        return value

    def _load_agent_config(self) -> None:
        cfg = self.negotiation_config
        self.enabled = self._bool(cfg, "enabled", True)
        self.strict_validation = self._bool(cfg, "strict_validation", True)
        self.metrics_enabled = self._bool(cfg, "metrics_enabled", True)
        self.shared_memory_enabled = self._bool(cfg, "shared_memory_enabled", True)
        self.publish_shared_summaries = self._bool(cfg, "publish_shared_summaries", True)
        self.shared_summary_key_prefix = self._text(cfg, "shared_summary_key_prefix", "negotiation_agent.session")
        self.shared_latest_key = self._text(cfg, "shared_latest_key", "negotiation_agent.latest")
        self.shared_event_topic = self._text(cfg, "shared_event_topic", "negotiation.events")
        self.default_tenant_id = self._text(cfg, "default_tenant_id", "default")
        ttl = cfg.get("shared_memory_ttl_seconds", 86400)
        if ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0):
            raise NegotiationConfigurationError("negotiation_agent.shared_memory_ttl_seconds must be null or > 0")
        self.shared_memory_ttl_seconds = None if ttl is None else float(ttl)
        allowed = cfg.get("allowed_operations", sorted(_OPERATIONS))
        if not isinstance(allowed, (list, tuple)) or not allowed or not set(allowed) <= set(_OPERATIONS):
            raise NegotiationConfigurationError("negotiation_agent.allowed_operations must list supported operations")
        self.allowed_operations = frozenset(allowed)
        timeout = cfg.get("timeout_seconds")
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0):
            raise NegotiationConfigurationError("negotiation_agent.timeout_seconds must be null or > 0")
        self._limits = RuntimeLimits(
            max_candidates=self._optional_int(cfg, "max_candidates"), max_rounds=self._optional_int(cfg, "max_rounds"),
            max_sessions=self._optional_int(cfg, "max_sessions"), max_lifetime_seconds=self._optional_int(cfg, "max_lifetime_seconds"),
            max_message_bytes=self._optional_int(cfg, "max_message_bytes"), timeout_seconds=None if timeout is None else float(timeout),
        )

    # ------------------------------------------------------------------ typed capabilities (each is governed through execute)
    def _call(self, operation: str, request: Dict[str, Any]) -> Any:
        task: Dict[str, Any] = {"operation": operation, "payload": request}
        context = request.pop("governance_context", None)
        if context is not None:
            task["governance_context"] = context
        return self.execute(task)

    def create_session(self, **request: Any) -> Any:
        """Open a negotiation session (advisory by default)."""
        return self._call("create_session", request)

    def get_status(self, **request: Any) -> Any:
        """Public status of one session."""
        return self._call("get_status", request)

    def set_preferences(self, **request: Any) -> Any:
        """Provide or update the principal's own preference profile."""
        return self._call("set_preferences", request)

    def evaluate_offer(self, **request: Any) -> Any:
        """Recommend accept / counter / reject / clarify / review for a received offer (never an acceptance)."""
        return self._call("evaluate_offer", request)

    def step(self, **request: Any) -> Any:
        """Process exactly one protocol event."""
        return self._call("step", request)

    def mediate(self, **request: Any) -> Any:
        """Neutral multi-party proposal from consented profiles."""
        return self._call("mediate", request)

    def evaluate_coalition(self, **request: Any) -> Any:
        """Coalition structure and allocation under a declared value model."""
        return self._call("evaluate_coalition", request)

    def analyze_bargaining(self, **request: Any) -> Any:
        """Nash, Pareto-front or Rubinstein analytical reference."""
        return self._call("analyze_bargaining", request)

    def propose_agreement(self, **request: Any) -> Any:
        """Create the agreement record for the exact accepted offer."""
        return self._call("propose_agreement", request)

    def request_authorization(self, **request: Any) -> Any:
        """Request Governance approval bound to the exact agreement."""
        return self._call("request_authorization", request)

    def authorize_agreement(self, **request: Any) -> Any:
        """Re-check the approval for the exact agreement."""
        return self._call("authorize_agreement", request)

    def commit_agreement(self, **request: Any) -> Any:
        """Reassess authority and commit through the bound execution boundary."""
        return self._call("commit_agreement", request)

    def reconcile_agreement(self, **request: Any) -> Any:
        """Resolve an unknown commitment outcome from the execution journal."""
        return self._call("reconcile_agreement", request)

    def satisfy_condition(self, **request: Any) -> Any:
        """Record that an agreement condition has been met."""
        return self._call("satisfy_condition", request)

    def close_session(self, **request: Any) -> Any:
        """Cancel a session and return its outcome analysis."""
        return self._call("close_session", request)

    def analyze_outcome(self, **request: Any) -> Any:
        """Outcome metrics for a session."""
        return self._call("analyze_outcome", request)

    def delete_session(self, **request: Any) -> Any:
        """Delete a closed session from protected memory."""
        return self._call("delete_session", request)

    # ------------------------------------------------------------------ BaseAgent hooks
    def perform_task(self, task_data: Any) -> Dict[str, Any]:
        started = time.perf_counter()
        operation = task_data.get("operation") if isinstance(task_data, Mapping) else None
        label = operation if operation in _OPERATIONS else "invalid"
        try:
            operation, request = self._validated(task_data)
            data = getattr(self._engine, _OPERATIONS[operation])(request)
        except BaseException as exc:
            self._record(label, started, exc)
            raise
        self._record(operation, started, None)
        self._publish_summary(operation, data)
        mode = data.get("session", {}).get("mode") if isinstance(data, Mapping) else None
        return {"ok": True, "status": "success", "operation": operation, "mode": mode, "data": data}

    def _validated(self, task_data: Any) -> tuple[str, Dict[str, Any]]:
        if not self.enabled or self._engine is None:
            raise NegotiationConfigurationError("NegotiationAgent is disabled")
        if not isinstance(task_data, Mapping):
            raise NegotiationValidationError("NegotiationAgent request must be a mapping")
        unknown = set(task_data) - _TASK_KEYS
        if unknown and self.strict_validation:
            raise NegotiationValidationError("Unknown NegotiationAgent request fields", context={"unknown": ",".join(sorted(map(str, unknown)))[:60]})
        operation = task_data.get("operation")
        if operation not in self.allowed_operations:
            raise NegotiationValidationError("Unsupported or disabled negotiation operation", context={"operation": str(operation)[:40]})
        payload = task_data.get("payload")
        if not isinstance(payload, Mapping):
            raise NegotiationValidationError("payload must be a mapping")
        request = dict(payload)
        if operation not in _STATELESS_OPERATIONS:
            request.setdefault("tenant_id", self.default_tenant_id)
        return operation, request

    def alternative_execute(self, task_data: Any, original_error: Optional[BaseException] = None) -> Dict[str, Any]:
        """Never re-process a rejected negotiation task: generic recovery could repeat a private or non-idempotent request."""
        return {"status": "failed", "reason": "Negotiation operation rejected", "error_type": type(original_error).__name__ if original_error else None}

    @staticmethod
    def _preview(value: Any, limit: int = 300) -> str:
        operation = value.get("operation") if isinstance(value, Mapping) else None
        return f"[negotiation data redacted{': ' + str(operation)[:40] if operation else ''}]"

    # ------------------------------------------------------------------ publication, metrics, lifecycle
    def _publish_summary(self, operation: str, data: Any) -> None:
        """Scoped session reference to SharedMemory: ids, status, revision and counts only."""
        if not (self.shared_memory_enabled and self.publish_shared_summaries) or not isinstance(data, Mapping):
            return
        summary = data.get("summary")
        if not isinstance(summary, Mapping):
            return
        record = {**summary, "operation": operation, "timestamp": time.time()}
        key = f"{self.shared_summary_key_prefix}:{summary['session_id']}"
        try:
            self.shared_memory.set(key, record, ttl=self.shared_memory_ttl_seconds)
            self.shared_memory.set(self.shared_latest_key, {"session_id": summary["session_id"], "key": key, "status": summary["status"], "timestamp": record["timestamp"]}, ttl=self.shared_memory_ttl_seconds)
            publisher = getattr(self.shared_memory, "publish", None)
            if callable(publisher):
                publisher(self.shared_event_topic, {"event": f"negotiation.{operation}", **record})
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
                self._failure_types[getattr(error, "code", None) if isinstance(error, NegotiationError) else type(error).__name__] += 1

    def metrics_snapshot(self) -> Dict[str, Any]:
        with self._metrics_lock:
            total = self._requests_total
            return {
                "requests_total": total, "requests_success": self._requests_success, "requests_failed": self._requests_failed,
                "success_rate": self._requests_success / total if total else 0.0,
                "average_runtime_ms": self._runtime_total_ms / total if total else 0.0,
                "operations": dict(self._operation_counts), "failure_types": dict(self._failure_types),
                "shared_publication_failures": self._shared_publication_failures,
            }

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "agent": self.name, "enabled": self.enabled,
            "engine": None if self._engine is None else self._engine.stats(),
            "shared_memory": {"enabled": self.shared_memory_enabled, "publish_summaries": self.publish_shared_summaries},
            "metrics": self.metrics_snapshot(), "runtime": self.runtime_status(),
        }

    def shutdown(self) -> None:
        lifecycle = self._runtime_status.lifecycle
        if lifecycle in {RuntimeLifecycle.STOPPING, RuntimeLifecycle.STOPPED}:
            return
        self.transition_runtime_lifecycle(RuntimeLifecycle.STOPPING)
        self.operational_state = "stopping"
        self.transition_runtime_lifecycle(RuntimeLifecycle.STOPPED)
        self.operational_state = "stopped"
        logger.info("NegotiationAgent stopped | agent_id=%s", self.agent_id)


def bind_trusted_runtime(
    agent: NegotiationAgent,
    *,
    memory_store: Any = None,
    communication: Any = None,
    approvals: Any = None,
    committer: Any = None,
    mandates: Any = None,
    identity_resolver: Optional[Callable[[str, str], Optional[str]]] = None,
) -> None:
    """Composition-root hook that installs trusted ports into the agent's subsystem.

    Module-level on purpose: public agent methods are registered as delegable Governance capabilities,
    and installing an approval authority or an execution boundary must never be one of them.
    """
    if not isinstance(agent, NegotiationAgent) or agent._engine is None:
        raise NegotiationConfigurationError("A running NegotiationAgent is required")
    agent._engine.bind_trusted_runtime(
        memory_store=memory_store, communication=communication, approvals=approvals, committer=committer,
        mandates=mandates, identity_resolver=identity_resolver,
    )


__all__ = ["NegotiationAgent", "bind_trusted_runtime"]

"""SLAI ControlAgent: thin BaseAgent facade over the Control subsystem.

The agent owns SLAI integration only: request validation against its own contract, BaseAgent
lifecycle participation, governed dispatch, agent-level caps, scoped shared-memory summaries,
metrics and failure normalisation.  Control laws, estimation, constraints, sessions and subsystem
configuration belong to :mod:`src.agents.control`.

Control regulates a dynamic plant inside the existing autonomy stack.  It schedules nothing, plans
nothing and is not an autonomy owner: ``autonomous_control_loop`` remains the only outer loop, and a
computed input is a proposal, never an actuator side effect.

Boundaries enforced here
------------------------
* Settings come only from the ``control_agent`` section of ``agents_config.yaml``.  The agent neither
  imports the subsystem configuration loader nor reads or forwards its file or keys.  The only things
  passed down are typed runtime limits, which can narrow but never widen the subsystem's settings.
* Every public capability method routes through :meth:`BaseAgent.execute`, so the Governance gate and
  effect boundary see every call, including delegated calls that invoke a method directly.
* Dispatch operations are absent from ``allowed_operations`` by default, and live operation is also
  disabled in the subsystem configuration.
* Trusted runtime bindings are installed by the composition root through the *module-level*
  :func:`bind_trusted_runtime`; a public method would be registered as a delegable capability.
* Shared memory receives only ids, status, revision and mode.  Measurements, states, inputs and models
  are never published, logged or previewed.
"""
from __future__ import annotations

__version__ = "2.4.0"

import threading
import time

from collections import Counter
from collections.abc import Mapping
from typing import Any, Dict, Optional

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from .base.utils.config_contract import ConfigContractError, assert_valid_config_contract
from .base.utils.main_config_loader import get_config_section, load_global_config
from .base_agent import BaseAgent
from .control.control_engine import ControlEngine
from .control.control_types import RuntimeLimits
from .control.utils.control_errors import ControlConfigurationError, ControlError, ControlValidationError
from .runtime_contracts import RuntimeLifecycle

logger = get_logger("Control Agent")
printer = PrettyPrinter()

#: operation name -> ControlEngine method.  Explicit: there is no dynamic lookup of request strings.
_OPERATIONS: Dict[str, str] = {
    "register_system": "register_system",
    "initialize_controller": "initialize_controller",
    "get_status": "get_status",
    "estimate_state": "estimate_state",
    "compute_input": "compute_input",
    "track_trajectory": "track_trajectory",
    "confirm_applied": "confirm_applied",
    "analyze_stability": "analyze_stability",
    "identify_system": "identify_system",
    "evaluate_constraints": "evaluate_constraints",
    "evaluate_controller": "evaluate_controller",
    "pause_session": "pause_session",
    "reset_session": "reset_session",
    "close_session": "close_session",
    "request_dispatch_authorization": "request_dispatch_authorization",
    "dispatch_proposal": "dispatch_proposal",
    "reconcile_dispatch": "reconcile_dispatch",
}
_DISPATCH_OPERATIONS = frozenset({"request_dispatch_authorization", "dispatch_proposal", "reconcile_dispatch"})
_DEFAULT_OPERATIONS = tuple(sorted(set(_OPERATIONS) - _DISPATCH_OPERATIONS))
_TASK_KEYS = {"operation", "payload", "governance_context"}


class ControlAgent(BaseAgent):
    """Advisory and simulation feedback control for dynamic systems."""

    AGENT_KEY = "control_agent"
    CHECKPOINTING_SUPPORTED = False  # session metadata is recovered from the subsystem's protected memory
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
        "max_horizon",
        "max_rollout_steps",
        "max_payload_items",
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
        self.control_config = dict(get_config_section(self.AGENT_KEY) or {})
        if config is not None:
            if not isinstance(config, Mapping):
                raise ControlConfigurationError("ControlAgent config override must be a mapping")
            self.control_config.update(dict(config))
        try:
            assert_valid_config_contract(
                global_config=self.config,
                agent_key=self.AGENT_KEY,
                agent_config=self.control_config,
                agent_allowed_keys=self._ALLOWED_CONFIG_KEYS,
                required_agent_keys={"enabled"},
                require_global_keys=False,
                require_agent_section=True,
                warn_unknown_global_keys=False,
                logger=logger,
            )
        except ConfigContractError as exc:
            raise ControlConfigurationError("ControlAgent configuration violates the SLAI agent contract", context={"agent_key": self.AGENT_KEY}, cause=exc) from exc
        self._load_agent_config()
        self._engine: Optional[ControlEngine] = None
        if self.enabled:
            self._engine = ControlEngine.from_runtime_limits(self._limits)
        self._requests_total = self._requests_success = self._requests_failed = 0
        self._runtime_total_ms = 0.0
        self._operation_counts: Counter[str] = Counter()
        self._failure_types: Counter[str] = Counter()
        self._shared_publication_failures = 0
        logger.info("ControlAgent initialized | enabled=%s | publish=%s", self.enabled, self.publish_shared_summaries)

    # ------------------------------------------------------------------ agent-level configuration
    @staticmethod
    def _bool(cfg: Mapping[str, Any], key: str, default: bool) -> bool:
        value = cfg.get(key, default)
        if not isinstance(value, bool):
            raise ControlConfigurationError(f"control_agent.{key} must be boolean")
        return value

    @staticmethod
    def _optional_int(cfg: Mapping[str, Any], key: str) -> Optional[int]:
        value = cfg.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ControlConfigurationError(f"control_agent.{key} must be null or a positive integer")
        return value

    @staticmethod
    def _text(cfg: Mapping[str, Any], key: str, default: str) -> str:
        value = str(cfg.get(key, default)).strip()
        if not value:
            raise ControlConfigurationError(f"control_agent.{key} must be non-empty")
        return value

    def _load_agent_config(self) -> None:
        cfg = self.control_config
        self.enabled = self._bool(cfg, "enabled", True)
        self.strict_validation = self._bool(cfg, "strict_validation", True)
        self.metrics_enabled = self._bool(cfg, "metrics_enabled", True)
        self.shared_memory_enabled = self._bool(cfg, "shared_memory_enabled", True)
        self.publish_shared_summaries = self._bool(cfg, "publish_shared_summaries", True)
        self.shared_summary_key_prefix = self._text(cfg, "shared_summary_key_prefix", "control_agent.session")
        self.shared_latest_key = self._text(cfg, "shared_latest_key", "control_agent.latest")
        self.shared_event_topic = self._text(cfg, "shared_event_topic", "control.events")
        self.default_tenant_id = self._text(cfg, "default_tenant_id", "default")
        ttl = cfg.get("shared_memory_ttl_seconds", 86400)
        if ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0):
            raise ControlConfigurationError("control_agent.shared_memory_ttl_seconds must be null or > 0")
        self.shared_memory_ttl_seconds = None if ttl is None else float(ttl)
        allowed = cfg.get("allowed_operations", list(_DEFAULT_OPERATIONS))
        if not isinstance(allowed, (list, tuple)) or not allowed or not set(allowed) <= set(_OPERATIONS):
            raise ControlConfigurationError("control_agent.allowed_operations must list supported operations")
        self.allowed_operations = frozenset(allowed)
        timeout = cfg.get("timeout_seconds")
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0):
            raise ControlConfigurationError("control_agent.timeout_seconds must be null or > 0")
        self._limits = RuntimeLimits(
            max_sessions=self._optional_int(cfg, "max_sessions"), max_horizon=self._optional_int(cfg, "max_horizon"),
            max_rollout_steps=self._optional_int(cfg, "max_rollout_steps"),
            max_payload_items=self._optional_int(cfg, "max_payload_items"),
            timeout_seconds=None if timeout is None else float(timeout),
        )

    # ------------------------------------------------------------------ typed capabilities (each is governed through execute)
    def _call(self, operation: str, request: Dict[str, Any]) -> Any:
        task: Dict[str, Any] = {"operation": operation, "payload": request}
        context = request.pop("governance_context", None)
        if context is not None:
            task["governance_context"] = context
        return self.execute(task)

    def register_system(self, **request: Any) -> Any:
        """Register a versioned linear plant with units, timing and constraints."""
        return self._call("register_system", request)

    def initialize_controller(self, **request: Any) -> Any:
        """Open a control session (advisory by default) for a registered plant and profile."""
        return self._call("initialize_controller", request)

    def get_status(self, **request: Any) -> Any:
        """Status and diagnostics of one control session."""
        return self._call("get_status", request)

    def estimate_state(self, **request: Any) -> Any:
        """Preview a state estimate without advancing the session."""
        return self._call("estimate_state", request)

    def compute_input(self, **request: Any) -> Any:
        """Propose one input from an observation and a reference; nothing is actuated."""
        return self._call("compute_input", request)

    def track_trajectory(self, **request: Any) -> Any:
        """Propose one input that tracks a timestamped trajectory."""
        return self._call("track_trajectory", request)

    def confirm_applied(self, **request: Any) -> Any:
        """Record what was actually applied after a proposal."""
        return self._call("confirm_applied", request)

    def analyze_stability(self, **request: Any) -> Any:
        """Controllability, observability and closed-loop linear stability evidence."""
        return self._call("analyze_stability", request)

    def identify_system(self, **request: Any) -> Any:
        """Least-squares identification with held-out validation; returns a candidate only."""
        return self._call("identify_system", request)

    def evaluate_constraints(self, **request: Any) -> Any:
        """Check a state or input against the envelope, optionally with a safety filter."""
        return self._call("evaluate_constraints", request)

    def evaluate_controller(self, **request: Any) -> Any:
        """Closed-loop rollout of a controller profile in Simulation."""
        return self._call("evaluate_controller", request)

    def pause_session(self, **request: Any) -> Any:
        """Stop a session from producing proposals."""
        return self._call("pause_session", request)

    def reset_session(self, **request: Any) -> Any:
        """Reset controller and estimator state, optionally migrating profile or plant version."""
        return self._call("reset_session", request)

    def close_session(self, **request: Any) -> Any:
        """Close a session."""
        return self._call("close_session", request)

    def request_dispatch_authorization(self, **request: Any) -> Any:
        """Request Governance approval for live actuation (disabled by default)."""
        return self._call("request_dispatch_authorization", request)

    def dispatch_proposal(self, **request: Any) -> Any:
        """Send one approved, current proposal to the execution boundary (disabled by default)."""
        return self._call("dispatch_proposal", request)

    def reconcile_dispatch(self, **request: Any) -> Any:
        """Resolve an unknown dispatch outcome without sending it again (disabled by default)."""
        return self._call("reconcile_dispatch", request)

    # ------------------------------------------------------------------ BaseAgent hooks
    def perform_task(self, task_data: Any) -> Dict[str, Any]:
        started = time.perf_counter()
        operation = task_data.get("operation") if isinstance(task_data, Mapping) else None
        label = operation if isinstance(operation, str) and operation in _OPERATIONS else "invalid"
        try:
            operation, tenant_id, request = self._validated(task_data)
            data = getattr(self._engine, _OPERATIONS[operation])(tenant_id, request)
        except BaseException as exc:
            self._record(label, started, exc)
            raise
        self._record(operation, started, None)
        self._publish_summary(operation, data)
        return {"ok": True, "status": "success", "operation": operation, "data": data}

    def _validated(self, task_data: Any) -> tuple[str, str, Dict[str, Any]]:
        if not self.enabled or self._engine is None:
            raise ControlConfigurationError("ControlAgent is disabled")
        if not isinstance(task_data, Mapping):
            raise ControlValidationError("ControlAgent request must be a mapping")
        unknown = set(task_data) - _TASK_KEYS
        if unknown and self.strict_validation:
            raise ControlValidationError("Unknown ControlAgent request fields", context={"count": len(unknown)})
        operation = task_data.get("operation")
        if not isinstance(operation, str) or operation not in self.allowed_operations:
            raise ControlValidationError("Unsupported or disabled control operation", context={"operation": str(operation)[:40]})
        payload = task_data.get("payload")
        if not isinstance(payload, Mapping):
            raise ControlValidationError("payload must be a mapping")
        request = dict(payload)
        tenant_id = request.pop("tenant_id", self.default_tenant_id)
        return operation, tenant_id, request

    def alternative_execute(self, task_data: Any, original_error: Optional[BaseException] = None) -> Dict[str, Any]:
        """Never re-process a rejected control task: generic recovery could repeat a non-idempotent computation."""
        return {"status": "failed", "reason": "Control operation rejected", "error_type": type(original_error).__name__ if original_error else None}

    @staticmethod
    def _preview(value: Any, limit: int = 300) -> str:
        operation = value.get("operation") if isinstance(value, Mapping) else None
        return f"[control data redacted{': ' + str(operation)[:40] if operation else ''}]"

    # ------------------------------------------------------------------ publication, metrics, lifecycle
    def _publish_summary(self, operation: str, data: Any) -> None:
        """Scoped session reference to SharedMemory: ids, status, revision and mode only."""
        if not (self.shared_memory_enabled and self.publish_shared_summaries) or not isinstance(data, Mapping):
            return
        session_id = data.get("session_id")
        if not session_id:
            return
        record = {
            "session_id": session_id, "operation": operation, "status": data.get("status"), "mode": data.get("mode"),
            "revision": data.get("revision", data.get("session_revision")), "timestamp": time.time(),
        }
        key = f"{self.shared_summary_key_prefix}:{session_id}"
        try:
            self.shared_memory.set(key, record, ttl=self.shared_memory_ttl_seconds)
            self.shared_memory.set(self.shared_latest_key, {"session_id": session_id, "key": key, "status": record["status"], "timestamp": record["timestamp"]}, ttl=self.shared_memory_ttl_seconds)
            publisher = getattr(self.shared_memory, "publish", None)
            if callable(publisher):
                publisher(self.shared_event_topic, {"event": f"control.{operation}", **record})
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
                self._failure_types[getattr(error, "code", None) if isinstance(error, ControlError) else type(error).__name__] += 1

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
        logger.info("ControlAgent stopped | agent_id=%s", self.agent_id)


def bind_trusted_runtime(
    agent: ControlAgent,
    *,
    memory_store: Any = None,
    approvals: Any = None,
    effects: Any = None,
    protection: Any = None,
    safety: Any = None,
    provenance: Any = None,
    fallbacks: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
) -> None:
    """Composition-root hook that installs trusted ports into the agent's subsystem.

    Module-level on purpose: public agent methods are registered as delegable Governance capabilities,
    and installing an approval authority or an execution boundary must never be one of them.
    """
    if not isinstance(agent, ControlAgent) or agent._engine is None:
        raise ControlConfigurationError("A running ControlAgent is required")
    agent._engine.bind_trusted_runtime(
        memory_store=memory_store, approvals=approvals, effects=effects, protection=protection,
        safety=safety, provenance=provenance, fallbacks=fallbacks,
    )


__all__ = ["ControlAgent", "bind_trusted_runtime"]

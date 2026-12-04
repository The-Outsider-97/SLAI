"""SLAI ExperimentationAgent: thin BaseAgent façade over the Experimentation subsystem.

The agent owns SLAI integration only: request validation against its own contract, BaseAgent
lifecycle participation, governed dispatch, agent-level caps, scoped shared-memory summaries,
metrics and failure normalisation.  Experimental design, statistics, validity analysis, evidence
manifests, configuration and memory belong to :mod:`src.agents.experimentation`.

Boundaries enforced here
------------------------
* Settings come only from the ``experimentation_agent`` section of ``agents_config.yaml`` (via
  ``src.agents.base.utils.main_config_loader``).  The agent neither imports the subsystem
  configuration loader nor reads or forwards its file or keys; the subsystem validates and pins its
  own configuration.  The only things passed down are typed runtime limits, which can narrow, never
  widen, the subsystem's settings (the engine enforces the stricter of the two).
* Every public capability method routes through :meth:`BaseAgent.execute`, so the Governance gate and
  effect boundary see every call -- including delegated calls that invoke a method directly.
* Trusted runtime bindings (approval authority, runner adapters, provenance recorder, communication,
  protected memory) are installed by the composition root through the *module-level*
  :func:`bind_trusted_runtime`, not a public method: a public method would be registered as a
  delegable capability.  A request can name a runner; it can never carry code.
* Shared memory receives only scoped summaries (ids, status, revision, counts).  Observations, unit
  identifiers, seeds and covariates are never published, logged or previewed.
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
from .experimentation.experimentation_engine import ExperimentationEngine
from .experimentation.experimentation_types import RuntimeLimits
from .experimentation.utils.experimentation_errors import (
    ExperimentationConfigurationError,
    ExperimentationError,
    ExperimentationValidationError,
)
from .runtime_contracts import RuntimeLifecycle, RuntimeStatus

logger = get_logger("Experimentation Agent")
printer = PrettyPrinter()

#: operation name -> ExperimentationEngine method
_OPERATIONS: Dict[str, str] = {
    "formulate_hypothesis": "formulate_hypothesis",
    "design_experiment": "design_experiment",
    "estimate_sample_size": "estimate_sample_size",
    "plan_information_gain": "plan_information_gain",
    "register_protocol": "register_protocol",
    "amend_protocol": "amend_protocol",
    "authorize": "authorize",
    "randomize": "randomize",
    "execute_run": "execute_run",
    "submit_observations": "submit_observations",
    "check_validity": "check_validity",
    "assess_causal": "assess_causal",
    "evaluate_stopping": "evaluate_stopping",
    "analyze": "analyze",
    "reproduce": "reproduce",
    "compare_replication": "compare_replication",
    "synthesize_evidence": "synthesize_evidence",
    "get_report": "get_report",
    "get_status": "get_status",
    "list_experiments": "list_experiments",
    "cancel": "cancel",
    "delete_experiment": "delete_experiment",
    "handoff": "handoff",
}
#: analytical operations that touch no experiment and therefore take no tenant
_STATELESS_OPERATIONS = frozenset({"formulate_hypothesis", "design_experiment", "estimate_sample_size", "plan_information_gain"})
_TASK_KEYS = {"operation", "payload", "governance_context"}


class ExperimentationAgent(BaseAgent):
    """Advisory-by-default experimentation capability; binding commitments only through Governance and Execution."""

    AGENT_KEY = "experimentation_agent"
    CHECKPOINTING_SUPPORTED = False  # experiment state is recovered from the subsystem's protected memory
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
        "max_units",
        "max_runs",
        "max_concurrency",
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
        self.experimentation_config = dict(get_config_section(self.AGENT_KEY) or {})
        if config is not None:
            if not isinstance(config, Mapping):
                raise ExperimentationConfigurationError("ExperimentationAgent config override must be a mapping")
            self.experimentation_config.update(dict(config))
        try:
            assert_valid_config_contract(
                global_config=self.config,
                agent_key=self.AGENT_KEY,
                agent_config=self.experimentation_config,
                agent_allowed_keys=self._ALLOWED_CONFIG_KEYS,
                required_agent_keys={"enabled"},
                require_global_keys=False,
                require_agent_section=True,
                warn_unknown_global_keys=False,
                logger=logger,
            )
        except ConfigContractError as exc:
            raise ExperimentationConfigurationError("ExperimentationAgent configuration violates the SLAI agent contract", context={"agent_key": self.AGENT_KEY}, cause=exc) from exc
        self._load_agent_config()
        self._engine: Optional[ExperimentationEngine] = None
        if self.enabled:
            self._engine = ExperimentationEngine(limits=self._limits)
        self._requests_total = self._requests_success = self._requests_failed = 0
        self._runtime_total_ms = 0.0
        self._operation_counts: Counter[str] = Counter()
        self._failure_types: Counter[str] = Counter()
        self._shared_publication_failures = 0
        logger.info("ExperimentationAgent initialized | enabled=%s | publish=%s", self.enabled, self.publish_shared_summaries)

    # ------------------------------------------------------------------ agent-level configuration
    @staticmethod
    def _bool(cfg: Mapping[str, Any], key: str, default: bool) -> bool:
        value = cfg.get(key, default)
        if not isinstance(value, bool):
            raise ExperimentationConfigurationError(f"experimentation_agent.{key} must be boolean")
        return value

    @staticmethod
    def _optional_int(cfg: Mapping[str, Any], key: str) -> Optional[int]:
        value = cfg.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ExperimentationConfigurationError(f"experimentation_agent.{key} must be null or a positive integer")
        return value

    @staticmethod
    def _text(cfg: Mapping[str, Any], key: str, default: str) -> str:
        value = str(cfg.get(key, default)).strip()
        if not value:
            raise ExperimentationConfigurationError(f"experimentation_agent.{key} must be non-empty")
        return value

    def _load_agent_config(self) -> None:
        cfg = self.experimentation_config
        self.enabled = self._bool(cfg, "enabled", True)
        self.strict_validation = self._bool(cfg, "strict_validation", True)
        self.metrics_enabled = self._bool(cfg, "metrics_enabled", True)
        self.shared_memory_enabled = self._bool(cfg, "shared_memory_enabled", True)
        self.publish_shared_summaries = self._bool(cfg, "publish_shared_summaries", True)
        self.shared_summary_key_prefix = self._text(cfg, "shared_summary_key_prefix", "experimentation_agent.experiment")
        self.shared_latest_key = self._text(cfg, "shared_latest_key", "experimentation_agent.latest")
        self.shared_event_topic = self._text(cfg, "shared_event_topic", "experimentation.events")
        self.default_tenant_id = self._text(cfg, "default_tenant_id", "default")
        ttl = cfg.get("shared_memory_ttl_seconds", 86400)
        if ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0):
            raise ExperimentationConfigurationError("experimentation_agent.shared_memory_ttl_seconds must be null or > 0")
        self.shared_memory_ttl_seconds = None if ttl is None else float(ttl)
        allowed = cfg.get("allowed_operations", sorted(_OPERATIONS))
        if not isinstance(allowed, (list, tuple)) or not allowed or not set(allowed) <= set(_OPERATIONS):
            raise ExperimentationConfigurationError("experimentation_agent.allowed_operations must list supported operations")
        self.allowed_operations = frozenset(allowed)
        timeout = cfg.get("timeout_seconds")
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0):
            raise ExperimentationConfigurationError("experimentation_agent.timeout_seconds must be null or > 0")
        self._limits = RuntimeLimits(
            max_units=self._optional_int(cfg, "max_units"), max_runs=self._optional_int(cfg, "max_runs"), max_concurrency=self._optional_int(cfg, "max_concurrency"),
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

    def formulate_hypothesis(self, **request: Any) -> Any:
        """Validate a hypothesis and report whether it is confirmatory-ready (otherwise exploratory)."""
        return self._call("formulate_hypothesis", request)

    def design_experiment(self, **request: Any) -> Any:
        """Validate a design; allocation, aliasing/resolution and balance diagnostics."""
        return self._call("design_experiment", request)

    def estimate_sample_size(self, **request: Any) -> Any:
        """Power, sample size, minimal detectable effect or precision with the stated model."""
        return self._call("estimate_sample_size", request)

    def plan_information_gain(self, **request: Any) -> Any:
        """Expected information gain of an experiment or budget-constrained selection among candidates."""
        return self._call("plan_information_gain", request)

    def register_protocol(self, **request: Any) -> Any:
        """Preregister a protocol; creates the experiment and binds its canonical digest."""
        return self._call("register_protocol", request)

    def amend_protocol(self, **request: Any) -> Any:
        """Create a new immutable protocol revision; post-outcome amendments void confirmatory status."""
        return self._call("amend_protocol", request)

    def authorize(self, **request: Any) -> Any:
        """Request or verify Governance approval bound to the exact protocol digest and effect class."""
        return self._call("authorize", request)

    def randomize(self, **request: Any) -> Any:
        """Create a run with a deterministic, re-verified assignment (also independent replications)."""
        return self._call("randomize", request)

    def execute_run(self, **request: Any) -> Any:
        """Execute a run through the trusted, bounded runner bound for the protocol (never request-supplied code)."""
        return self._call("execute_run", request)

    def submit_observations(self, **request: Any) -> Any:
        """Import or simulation path: submit observations for a run of a non-real-randomized evidence kind."""
        return self._call("submit_observations", request)

    def check_validity(self, **request: Any) -> Any:
        """Threats to validity for one run (SRM, attrition, pseudoreplication, leakage, integrity)."""
        return self._call("check_validity", request)

    def assess_causal(self, **request: Any) -> Any:
        """Causal assumption checks and optional non-compliance (ITT / per-protocol / CACE) analysis."""
        return self._call("assess_causal", request)

    def evaluate_stopping(self, **request: Any) -> Any:
        """Replay the preregistered sequential stopping rule on the data so far."""
        return self._call("evaluate_stopping", request)

    def analyze(self, **request: Any) -> Any:
        """Analyse a run with the preregistered plan; typed decision, multiplicity control and a structured report."""
        return self._call("analyze", request)

    def reproduce(self, **request: Any) -> Any:
        """Re-derive a stored analysis from sealed data and compare (computational reproduction only)."""
        return self._call("reproduce", request)

    def compare_replication(self, **request: Any) -> Any:
        """Compare an independent replication with the original analysis."""
        return self._call("compare_replication", request)

    def synthesize_evidence(self, **request: Any) -> Any:
        """Pool comparable independent analyses with heterogeneity diagnostics."""
        return self._call("synthesize_evidence", request)

    def get_report(self, **request: Any) -> Any:
        """Structured and Markdown report with the reproduction package."""
        return self._call("get_report", request)

    def get_status(self, **request: Any) -> Any:
        """Public status of one experiment."""
        return self._call("get_status", request)

    def list_experiments(self, **request: Any) -> Any:
        """Summaries of the tenant's experiments."""
        return self._call("list_experiments", request)

    def cancel(self, **request: Any) -> Any:
        """Cooperatively cancel an experiment's runs."""
        return self._call("cancel", request)

    def delete_experiment(self, **request: Any) -> Any:
        """Delete a finished experiment and its stored observations."""
        return self._call("delete_experiment", request)

    def handoff(self, **request: Any) -> Any:
        """Send an evidence reference (never a promotion) to Knowledge, Learning, Reasoning or Evaluation."""
        return self._call("handoff", request)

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
        summary = data.get("summary") if isinstance(data, Mapping) else None
        mode = summary.get("mode") if isinstance(summary, Mapping) else None
        return {"ok": True, "status": "success", "operation": operation, "mode": mode, "data": data}

    def _validated(self, task_data: Any) -> tuple[str, Dict[str, Any]]:
        if not self.enabled or self._engine is None:
            raise ExperimentationConfigurationError("ExperimentationAgent is disabled")
        if not isinstance(task_data, Mapping):
            raise ExperimentationValidationError("ExperimentationAgent request must be a mapping")
        unknown = set(task_data) - _TASK_KEYS
        if unknown and self.strict_validation:
            raise ExperimentationValidationError("Unknown ExperimentationAgent request fields", context={"unknown": ",".join(sorted(map(str, unknown)))[:60]})
        operation = task_data.get("operation")
        if operation not in self.allowed_operations:
            raise ExperimentationValidationError("Unsupported or disabled experimentation operation", context={"operation": str(operation)[:40]})
        payload = task_data.get("payload")
        if not isinstance(payload, Mapping):
            raise ExperimentationValidationError("payload must be a mapping")
        request = dict(payload)
        if operation not in _STATELESS_OPERATIONS:
            request.setdefault("tenant_id", self.default_tenant_id)
        return operation, request # type: ignore

    def alternative_execute(self, task_data: Any, original_error: Optional[BaseException] = None) -> Dict[str, Any]:
        """Never re-process a rejected experimentation task: generic recovery could repeat a private or non-idempotent request."""
        return {"status": "failed", "reason": "Experimentation operation rejected", "error_type": type(original_error).__name__ if original_error else None}

    @staticmethod
    def _preview(value: Any, limit: int = 300) -> str:
        operation = value.get("operation") if isinstance(value, Mapping) else None
        return f"[experimentation data redacted{': ' + str(operation)[:40] if operation else ''}]"

    # ------------------------------------------------------------------ publication, metrics, lifecycle
    def _publish_summary(self, operation: str, data: Any) -> None:
        """Scoped experiment reference to SharedMemory: ids, status, revision and counts only."""
        if not (self.shared_memory_enabled and self.publish_shared_summaries) or not isinstance(data, Mapping):
            return
        summary = data.get("summary")
        if not isinstance(summary, Mapping):
            return
        record = {**summary, "operation": operation, "timestamp": time.time()}
        key = f"{self.shared_summary_key_prefix}:{summary['experiment_id']}"
        try:
            self.shared_memory.set(key, record, ttl=self.shared_memory_ttl_seconds)
            self.shared_memory.set(self.shared_latest_key, {"experiment_id": summary["experiment_id"], "key": key, "status": summary["status"], "timestamp": record["timestamp"]}, ttl=self.shared_memory_ttl_seconds)
            publisher = getattr(self.shared_memory, "publish", None)
            if callable(publisher):
                publisher(self.shared_event_topic, {"event": f"experimentation.{operation}", **record})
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
                self._failure_types[getattr(error, "code", None) if isinstance(error, ExperimentationError) else type(error).__name__] += 1 # type: ignore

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
        logger.info("ExperimentationAgent stopped | agent_id=%s", self.agent_id)


def bind_trusted_runtime(
    agent: ExperimentationAgent,
    *,
    memory_store: Any = None,
    approvals: Any = None,
    runners: Optional[Mapping[str, Any]] = None,
    provenance: Any = None,
    communication: Any = None,
) -> None:
    """Composition-root hook that installs trusted ports into the agent's subsystem.

    Module-level on purpose: public agent methods are registered as delegable Governance capabilities,
    and installing an approval authority or a runner must never be one of them.  ``runners`` maps a
    ``runner_id`` named in a protocol to a trusted adapter (``run_unit``) or callable.
    """
    if not isinstance(agent, ExperimentationAgent) or agent._engine is None:
        raise ExperimentationConfigurationError("A running ExperimentationAgent is required")
    agent._engine.bind_trusted_runtime(memory_store=memory_store, approvals=approvals, runners=runners, provenance=provenance, communication=communication)


def get_agent_class() -> type[ExperimentationAgent]:
    """Composition-root hook for dynamic agent class discovery."""
    if not issubclass(ExperimentationAgent, BaseAgent):
        raise ExperimentationConfigurationError("ExperimentationAgent must be a subclass of BaseAgent")
    return ExperimentationAgent
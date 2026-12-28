"""SLAI SpecificationAgent: thin BaseAgent façade over the Specification subsystem.

Role: requirements lifecycle: grounded elicitation, quality checks, baselines, change control and traceability.

The agent owns SLAI integration only: validation of the request envelope, BaseAgent lifecycle, governed dispatch, agent-level
caps, scoped shared-memory summaries, metrics and failure normalisation.  Domain logic, configuration and memory belong to
:mod:`src.agents.specification`.

* Settings come only from the ``specification_agent`` section of ``agents_config.yaml``.  The agent neither imports the subsystem's
  configuration loader nor reads its file; it passes down typed caps that can narrow, never widen, the subsystem's limits.
* Every public capability goes through :meth:`BaseAgent.execute`, so Governance sees direct and delegated calls alike.
* Trusted services are installed with the module-level :func:`bind_trusted_runtime`.  It is not a method, because public
  methods are registered as delegable capabilities.
* Requirement text, sources and decisions are never published, logged or previewed; shared memory receives identifiers, status and counts.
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
from .specification.specification_engine import SpecificationEngine
from .specification.specification_types import RuntimeLimits
from .specification.utils.specification_errors import SpecificationConfigurationError, SpecificationError, SpecificationValidationError
from .runtime_contracts import RuntimeLifecycle

logger = get_logger("Specification Agent")
printer = PrettyPrinter()

#: Supported operations; each is a method of this agent and of the engine.
_OPERATIONS = (
    "extract_requirements", "analyze_specification", "create_draft", "revise_draft", "record_decision", "submit_for_review", "withdraw_review",
    "approve_baseline", "propose_change", "analyze_impact", "apply_change", "reject_change", "link_evidence", "trace_item", "assess_coverage",
    "get_specification", "list_specifications", "export_specification", "handoff", "delete_specification",
)
#: operations that touch no tenant data and therefore take no tenant
_STATELESS_OPERATIONS = frozenset({"extract_requirements"})
_TASK_KEYS = {"operation", "payload", "governance_context"}


class SpecificationAgent(BaseAgent):
    """Requirements lifecycle capability; approval always comes from Governance's oversight authority."""

    AGENT_KEY = "specification_agent"
    CHECKPOINTING_SUPPORTED = False  # state is recovered from the subsystem's protected memory
    alternative_execute_is_safe_after_failure = False

    _ALLOWED_CONFIG_KEYS = {
        "enabled", "strict_validation", "allowed_operations", "default_tenant_id", "shared_memory_enabled", "publish_shared_summaries",
        "shared_summary_key_prefix", "shared_latest_key", "shared_event_topic", "shared_memory_ttl_seconds", "metrics_enabled",
        "max_request_bytes", "max_requirements", "max_specifications", "timeout_seconds",
    }

    def __init__(self, shared_memory: Any, agent_factory: Any, config: Optional[Mapping[str, Any]] = None, *, checkpoint_manager: Any = None) -> None:
        super().__init__(shared_memory=shared_memory, agent_factory=agent_factory, checkpoint_manager=checkpoint_manager)
        self._metrics_lock = threading.RLock()
        self.config = load_global_config()
        self.specification_config = dict(get_config_section(self.AGENT_KEY) or {})
        if config is not None:
            if not isinstance(config, Mapping):
                raise SpecificationConfigurationError("SpecificationAgent config override must be a mapping")
            self.specification_config.update(dict(config))
        try:
            assert_valid_config_contract(global_config=self.config, agent_key=self.AGENT_KEY, agent_config=self.specification_config, agent_allowed_keys=self._ALLOWED_CONFIG_KEYS,
                                         required_agent_keys={"enabled"}, require_global_keys=False, require_agent_section=True, warn_unknown_global_keys=False, logger=logger)
        except ConfigContractError as exc:
            raise SpecificationConfigurationError("SpecificationAgent configuration violates the SLAI agent contract", context={"agent_key": self.AGENT_KEY}, cause=exc) from exc
        self._load_agent_config()
        self._engine: Optional[SpecificationEngine] = SpecificationEngine(limits=self._limits) if self.enabled else None
        self._requests_total = self._requests_success = self._requests_failed = 0
        self._runtime_total_ms = 0.0
        self._operation_counts: Counter[str] = Counter()
        self._failure_types: Counter[str] = Counter()
        self._shared_publication_failures = 0
        logger.info("SpecificationAgent initialized | enabled=%s | publish=%s", self.enabled, self.publish_shared_summaries)

    # ------------------------------------------------------------------ agent-level configuration
    def _setting(self, key: str, default: Any, kind: type, message: str) -> Any:
        value = self.specification_config.get(key, default)
        if not isinstance(value, kind) or (kind is str and not value.strip()):
            raise SpecificationConfigurationError(f"specification_agent.{key} must be {message}")
        return value

    def _cap(self, key: str, *, whole: bool = True) -> Any:
        value = self.specification_config.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or value <= 0:
            raise SpecificationConfigurationError(f"specification_agent.{key} must be null or positive")
        return value

    def _load_agent_config(self) -> None:
        self.enabled = self._setting("enabled", True, bool, "boolean")
        self.strict_validation = self._setting("strict_validation", True, bool, "boolean")
        self.metrics_enabled = self._setting("metrics_enabled", True, bool, "boolean")
        self.shared_memory_enabled = self._setting("shared_memory_enabled", True, bool, "boolean")
        self.publish_shared_summaries = self._setting("publish_shared_summaries", True, bool, "boolean")
        self.shared_summary_key_prefix = self._setting("shared_summary_key_prefix", "specification_agent.item", str, "non-empty text")
        self.shared_latest_key = self._setting("shared_latest_key", "specification_agent.latest", str, "non-empty text")
        self.shared_event_topic = self._setting("shared_event_topic", "specification.events", str, "non-empty text")
        self.default_tenant_id = self._setting("default_tenant_id", "default", str, "non-empty text")
        self.shared_memory_ttl_seconds = self._cap("shared_memory_ttl_seconds", whole=False)
        allowed = self.specification_config.get("allowed_operations", list(_OPERATIONS))
        if not isinstance(allowed, (list, tuple)) or not allowed or not set(allowed) <= set(_OPERATIONS):
            raise SpecificationConfigurationError("specification_agent.allowed_operations must list supported operations")
        self.allowed_operations = frozenset(allowed)
        self._limits = RuntimeLimits(max_request_bytes=self._cap("max_request_bytes"), max_requirements=self._cap("max_requirements"), max_specifications=self._cap("max_specifications"), timeout_seconds=self._cap("timeout_seconds", whole=False))

    # ------------------------------------------------------------------ capabilities (each is governed through execute)
    def _call(self, operation: str, request: Dict[str, Any]) -> Any:
        context = request.pop("governance_context", None)
        task: Dict[str, Any] = {"operation": operation, "payload": request}
        if context is not None:
            task["governance_context"] = context
        return self.execute(task)

    def extract_requirements(self, **request: Any) -> Any:
        """Requirement candidates with exact source anchors; stores nothing."""
        return self._call("extract_requirements", request)

    def analyze_specification(self, **request: Any) -> Any:
        """Findings on wording, consistency, goals, feasibility and traceability."""
        return self._call("analyze_specification", request)

    def create_draft(self, **request: Any) -> Any:
        """A new specification from documents, items or content, with derived criteria."""
        return self._call("create_draft", request)

    def revise_draft(self, **request: Any) -> Any:
        """Edit a draft and analyse the result."""
        return self._call("revise_draft", request)

    def record_decision(self, **request: Any) -> Any:
        """Close an open finding with a decision."""
        return self._call("record_decision", request)

    def submit_for_review(self, **request: Any) -> Any:
        """Freeze a draft for review and request approval."""
        return self._call("submit_for_review", request)

    def withdraw_review(self, **request: Any) -> Any:
        """Return a draft under review to editing."""
        return self._call("withdraw_review", request)

    def approve_baseline(self, **request: Any) -> Any:
        """Create the first baseline with an approval granted for exactly this content."""
        return self._call("approve_baseline", request)

    def propose_change(self, **request: Any) -> Any:
        """Propose edits to, or restoration of, a baseline, with their impact."""
        return self._call("propose_change", request)

    def analyze_impact(self, **request: Any) -> Any:
        """Impact of a proposed or considered change."""
        return self._call("analyze_impact", request)

    def apply_change(self, **request: Any) -> Any:
        """Apply an approved change as a new baseline."""
        return self._call("apply_change", request)

    def reject_change(self, **request: Any) -> Any:
        """Close a proposed change without applying it."""
        return self._call("reject_change", request)

    def link_evidence(self, **request: Any) -> Any:
        """Point a criterion to an artifact in the evidence store."""
        return self._call("link_evidence", request)

    def trace_item(self, **request: Any) -> Any:
        """Follow relations from one item to sources or to evidence."""
        return self._call("trace_item", request)

    def assess_coverage(self, **request: Any) -> Any:
        """Coverage per kind, each with its own denominator."""
        return self._call("assess_coverage", request)

    def get_specification(self, **request: Any) -> Any:
        """Content, baselines, changes and decisions of a specification."""
        return self._call("get_specification", request)

    def list_specifications(self, **request: Any) -> Any:
        """Specifications of one project."""
        return self._call("list_specifications", request)

    def export_specification(self, **request: Any) -> Any:
        """Deterministic export as contract, Markdown, tasks or formal properties."""
        return self._call("export_specification", request)

    def handoff(self, **request: Any) -> Any:
        """Send a reference to an approved baseline to another agent."""
        return self._call("handoff", request)

    def delete_specification(self, **request: Any) -> Any:
        """Remove a specification with its baselines."""
        return self._call("delete_specification", request)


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
            raise SpecificationConfigurationError("SpecificationAgent is disabled")
        if not isinstance(task_data, Mapping):
            raise SpecificationValidationError("SpecificationAgent request must be a mapping")
        unknown = set(task_data) - _TASK_KEYS
        if unknown and self.strict_validation:
            raise SpecificationValidationError("Unknown SpecificationAgent request fields", context={"unknown": ",".join(sorted(map(str, unknown)))[:60]})
        operation, payload = task_data.get("operation"), task_data.get("payload")
        if not isinstance(operation, str) or operation not in self.allowed_operations:
            raise SpecificationValidationError("Unsupported or disabled specification operation", context={"operation": str(operation)[:40]})
        if not isinstance(payload, Mapping):
            raise SpecificationValidationError("payload must be a mapping")
        request = dict(payload)
        if operation not in _STATELESS_OPERATIONS:
            request.setdefault("tenant_id", self.default_tenant_id)
        return operation, request

    def alternative_execute(self, task_data: Any, original_error: Optional[BaseException] = None) -> Dict[str, Any]:
        """A refused request is never processed another way: that could repeat it or spread private content."""
        return {"status": "failed", "reason": "Specification operation rejected", "error_type": type(original_error).__name__ if original_error else None}

    @staticmethod
    def _preview(value: Any, limit: int = 300) -> str:
        operation = value.get("operation") if isinstance(value, Mapping) else None
        return f"[specification data redacted{': ' + str(operation)[:40] if operation else ''}]"

    # ------------------------------------------------------------------ publication, metrics, lifecycle
    def _publish_summary(self, operation: str, data: Mapping[str, Any]) -> None:
        """Identifiers, status and counts of one stored item; never content."""
        summary = data.get("summary")
        if not (self.shared_memory_enabled and self.publish_shared_summaries) or not isinstance(summary, Mapping):
            return
        record = {**summary, "operation": operation, "timestamp": time.time()}
        key = f"{self.shared_summary_key_prefix}:{summary['spec_id']}"
        try:
            self.shared_memory.set(key, record, ttl=self.shared_memory_ttl_seconds)
            self.shared_memory.set(self.shared_latest_key, {"spec_id": summary["spec_id"], "key": key, "timestamp": record["timestamp"]}, ttl=self.shared_memory_ttl_seconds)
            publisher = getattr(self.shared_memory, "publish", None)
            if callable(publisher):
                publisher(self.shared_event_topic, {"event": f"specification.{operation}", **record})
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
                self._failure_types[str(getattr(error, "code", "")) if isinstance(error, SpecificationError) else type(error).__name__] += 1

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
        logger.info("SpecificationAgent stopped | agent_id=%s", self.agent_id)


def bind_trusted_runtime(agent: SpecificationAgent, *, memory_store: Any = None, approvals: Any = None, evidence: Any = None, language: Any = None, negotiation: Any = None, communication: Any = None, access: Any = None) -> None:
    """Composition-root hook that installs trusted services into the agent's subsystem.

    * ``memory_store``: protected store (SecureMemory)
    * ``approvals``: approval authority, for example OversightApprovalPort
    * ``evidence``: evidence store, for example ProvenanceEvidencePort
    * ``language``: text analysis service with analyze_text
    * ``negotiation``: negotiation outcomes, for example NegotiationAgentPort
    * ``communication``: sender-bound communication endpoint
    * ``access``: resolver of verified identities
    """
    if not isinstance(agent, SpecificationAgent) or agent._engine is None:
        raise SpecificationConfigurationError("A running SpecificationAgent is required")
    agent._engine.bind_trusted_runtime(memory_store=memory_store, approvals=approvals, evidence=evidence, language=language, negotiation=negotiation, communication=communication, access=access)


__all__ = ["SpecificationAgent", "bind_trusted_runtime"]

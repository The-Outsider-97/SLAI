"""SLAI LegalAgent: thin BaseAgent façade over the Legal subsystem.

Role: advisory legal and contractual analysis with explicit sources, applicability and open questions.

The agent owns SLAI integration only: validation of the request envelope, BaseAgent lifecycle, governed dispatch, agent-level
caps, scoped shared-memory summaries, metrics and failure normalisation.  Domain logic, configuration and memory belong to
:mod:`src.agents.legal`.

* Settings come only from the ``legal_agent`` section of ``agents_config.yaml``.  The agent neither imports the subsystem's
  configuration loader nor reads its file; it passes down typed caps that can narrow, never widen, the subsystem's limits.
* Every public capability goes through :meth:`BaseAgent.execute`, so Governance sees direct and delegated calls alike.
* Trusted services are installed with the module-level :func:`bind_trusted_runtime`.  It is not a method, because public
  methods are registered as delegable capabilities.
* Facts, contracts, parties and source text are never published, logged or previewed; shared memory receives identifiers, status and counts.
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
from .legal.legal_engine import LegalEngine
from .legal.legal_types import RuntimeLimits
from .legal.utils.legal_errors import LegalConfigurationError, LegalError, LegalValidationError
from .runtime_contracts import RuntimeLifecycle

logger = get_logger("Legal Agent")
printer = PrettyPrinter()

#: Supported operations; each is a method of this agent and of the engine.
_OPERATIONS = (
    "analyze_legal_issue", "determine_applicability", "analyze_regulation", "analyze_contract", "compare_contracts", "extract_obligations",
    "analyze_legal_conflicts", "analyze_case", "validate_claims", "generate_legal_assessment", "get_assessment", "delete_assessment",
)
#: operations that touch no tenant data and therefore take no tenant
_STATELESS_OPERATIONS = frozenset()
_TASK_KEYS = {"operation", "payload", "governance_context"}


class LegalAgent(BaseAgent):
    """Advisory legal analysis; it decides nothing, certifies nothing and never replaces a lawyer."""

    AGENT_KEY = "legal_agent"
    CHECKPOINTING_SUPPORTED = False  # state is recovered from the subsystem's protected memory
    alternative_execute_is_safe_after_failure = False

    _ALLOWED_CONFIG_KEYS = {
        "enabled", "strict_validation", "allowed_operations", "default_tenant_id", "shared_memory_enabled", "publish_shared_summaries",
        "shared_summary_key_prefix", "shared_latest_key", "shared_event_topic", "shared_memory_ttl_seconds", "metrics_enabled",
        "max_request_bytes", "max_facts", "max_norms", "timeout_seconds",
    }

    def __init__(self, shared_memory: Any, agent_factory: Any, config: Optional[Mapping[str, Any]] = None, *, checkpoint_manager: Any = None) -> None:
        super().__init__(shared_memory=shared_memory, agent_factory=agent_factory, checkpoint_manager=checkpoint_manager)
        self._metrics_lock = threading.RLock()
        self.config = load_global_config()
        self.legal_config = dict(get_config_section(self.AGENT_KEY) or {})
        if config is not None:
            if not isinstance(config, Mapping):
                raise LegalConfigurationError("LegalAgent config override must be a mapping")
            self.legal_config.update(dict(config))
        try:
            assert_valid_config_contract(global_config=self.config, agent_key=self.AGENT_KEY, agent_config=self.legal_config, agent_allowed_keys=self._ALLOWED_CONFIG_KEYS,
                                         required_agent_keys={"enabled"}, require_global_keys=False, require_agent_section=True, warn_unknown_global_keys=False, logger=logger)
        except ConfigContractError as exc:
            raise LegalConfigurationError("LegalAgent configuration violates the SLAI agent contract", context={"agent_key": self.AGENT_KEY}, cause=exc) from exc
        self._load_agent_config()
        self._engine: Optional[LegalEngine] = LegalEngine(limits=self._limits) if self.enabled else None
        self._requests_total = self._requests_success = self._requests_failed = 0
        self._runtime_total_ms = 0.0
        self._operation_counts: Counter[str] = Counter()
        self._failure_types: Counter[str] = Counter()
        self._shared_publication_failures = 0
        logger.info("LegalAgent initialized | enabled=%s | publish=%s", self.enabled, self.publish_shared_summaries)

    # ------------------------------------------------------------------ agent-level configuration
    def _setting(self, key: str, default: Any, kind: type, message: str) -> Any:
        value = self.legal_config.get(key, default)
        if not isinstance(value, kind) or (kind is str and not value.strip()):
            raise LegalConfigurationError(f"legal_agent.{key} must be {message}")
        return value

    def _cap(self, key: str, *, whole: bool = True) -> Any:
        value = self.legal_config.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or value <= 0:
            raise LegalConfigurationError(f"legal_agent.{key} must be null or positive")
        return value

    def _load_agent_config(self) -> None:
        self.enabled = self._setting("enabled", True, bool, "boolean")
        self.strict_validation = self._setting("strict_validation", True, bool, "boolean")
        self.metrics_enabled = self._setting("metrics_enabled", True, bool, "boolean")
        self.shared_memory_enabled = self._setting("shared_memory_enabled", True, bool, "boolean")
        self.publish_shared_summaries = self._setting("publish_shared_summaries", True, bool, "boolean")
        self.shared_summary_key_prefix = self._setting("shared_summary_key_prefix", "legal_agent.item", str, "non-empty text")
        self.shared_latest_key = self._setting("shared_latest_key", "legal_agent.latest", str, "non-empty text")
        self.shared_event_topic = self._setting("shared_event_topic", "legal.events", str, "non-empty text")
        self.default_tenant_id = self._setting("default_tenant_id", "default", str, "non-empty text")
        self.shared_memory_ttl_seconds = self._cap("shared_memory_ttl_seconds", whole=False)
        allowed = self.legal_config.get("allowed_operations", list(_OPERATIONS))
        if not isinstance(allowed, (list, tuple)) or not allowed or not set(allowed) <= set(_OPERATIONS):
            raise LegalConfigurationError("legal_agent.allowed_operations must list supported operations")
        self.allowed_operations = frozenset(allowed)
        self._limits = RuntimeLimits(max_request_bytes=self._cap("max_request_bytes"), max_facts=self._cap("max_facts"), max_norms=self._cap("max_norms"), timeout_seconds=self._cap("timeout_seconds", whole=False))

    # ------------------------------------------------------------------ capabilities (each is governed through execute)
    def _call(self, operation: str, request: Dict[str, Any]) -> Any:
        context = request.pop("governance_context", None)
        task: Dict[str, Any] = {"operation": operation, "payload": request}
        if context is not None:
            task["governance_context"] = context
        return self.execute(task)

    def analyze_legal_issue(self, **request: Any) -> Any:
        """Apply norms to facts for one issue; conclusions, open facts and competing readings."""
        return self._call("analyze_legal_issue", request)

    def determine_applicability(self, **request: Any) -> Any:
        """Which provisions apply, by place, date, status and transition."""
        return self._call("determine_applicability", request)

    def analyze_regulation(self, **request: Any) -> Any:
        """Structure of a regulation text and unreviewed norm candidates with anchors."""
        return self._call("analyze_regulation", request)

    def analyze_contract(self, **request: Any) -> Any:
        """Clauses, duties, conditions, dates, references and unclear terms of a contract."""
        return self._call("analyze_contract", request)

    def compare_contracts(self, **request: Any) -> Any:
        """Differences in meaning between two versions of a contract."""
        return self._call("compare_contracts", request)

    def extract_obligations(self, **request: Any) -> Any:
        """Obligations, permissions and prohibitions stated in a text."""
        return self._call("extract_obligations", request)

    def analyze_legal_conflicts(self, **request: Any) -> Any:
        """Conflicts between norms and what, if anything, settles them."""
        return self._call("analyze_legal_conflicts", request)

    def analyze_case(self, **request: Any) -> Any:
        """Analogy and distinction between a situation and precedents."""
        return self._call("analyze_case", request)

    def validate_claims(self, **request: Any) -> Any:
        """Check legal claims against the sources they cite."""
        return self._call("validate_claims", request)

    def generate_legal_assessment(self, **request: Any) -> Any:
        """A complete advisory report; stored only on request and with a verified identity."""
        return self._call("generate_legal_assessment", request)

    def get_assessment(self, **request: Any) -> Any:
        """Read a stored assessment and whether it is still current."""
        return self._call("get_assessment", request)

    def delete_assessment(self, **request: Any) -> Any:
        """Remove a stored assessment."""
        return self._call("delete_assessment", request)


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
            raise LegalConfigurationError("LegalAgent is disabled")
        if not isinstance(task_data, Mapping):
            raise LegalValidationError("LegalAgent request must be a mapping")
        unknown = set(task_data) - _TASK_KEYS
        if unknown and self.strict_validation:
            raise LegalValidationError("Unknown LegalAgent request fields", context={"unknown": ",".join(sorted(map(str, unknown)))[:60]})
        operation, payload = task_data.get("operation"), task_data.get("payload")
        if not isinstance(operation, str) or operation not in self.allowed_operations:
            raise LegalValidationError("Unsupported or disabled legal operation", context={"operation": str(operation)[:40]})
        if not isinstance(payload, Mapping):
            raise LegalValidationError("payload must be a mapping")
        request = dict(payload)
        if operation not in _STATELESS_OPERATIONS:
            request.setdefault("tenant_id", self.default_tenant_id)
        return operation, request

    def alternative_execute(self, task_data: Any, original_error: Optional[BaseException] = None) -> Dict[str, Any]:
        """A refused request is never processed another way: that could repeat it or spread private content."""
        return {"status": "failed", "reason": "Legal operation rejected", "error_type": type(original_error).__name__ if original_error else None}

    @staticmethod
    def _preview(value: Any, limit: int = 300) -> str:
        operation = value.get("operation") if isinstance(value, Mapping) else None
        return f"[legal data redacted{': ' + str(operation)[:40] if operation else ''}]"

    # ------------------------------------------------------------------ publication, metrics, lifecycle
    def _publish_summary(self, operation: str, data: Mapping[str, Any]) -> None:
        """Identifiers, status and counts of one stored item; never content."""
        summary = data.get("summary")
        if not (self.shared_memory_enabled and self.publish_shared_summaries) or not isinstance(summary, Mapping):
            return
        record = {**summary, "operation": operation, "timestamp": time.time()}
        key = f"{self.shared_summary_key_prefix}:{summary['assessment_id']}"
        try:
            self.shared_memory.set(key, record, ttl=self.shared_memory_ttl_seconds)
            self.shared_memory.set(self.shared_latest_key, {"assessment_id": summary["assessment_id"], "key": key, "timestamp": record["timestamp"]}, ttl=self.shared_memory_ttl_seconds)
            publisher = getattr(self.shared_memory, "publish", None)
            if callable(publisher):
                publisher(self.shared_event_topic, {"event": f"legal.{operation}", **record})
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
                self._failure_types[str(getattr(error, "code", "")) if isinstance(error, LegalError) else type(error).__name__] += 1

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
        logger.info("LegalAgent stopped | agent_id=%s", self.agent_id)


def bind_trusted_runtime(agent: LegalAgent, *, memory_store: Any = None, norms: Any = None, sources: Any = None, provenance: Any = None, access: Any = None) -> None:
    """Composition-root hook that installs trusted services into the agent's subsystem.

    * ``memory_store``: protected store (SecureMemory)
    * ``norms``: registry that confirms reviewed norm sets
    * ``sources``: authorised source retrieval, for example KnowledgeSourcePort
    * ``provenance``: Provenance agent for assessment records
    * ``access``: resolver of verified identities
    """
    if not isinstance(agent, LegalAgent) or agent._engine is None:
        raise LegalConfigurationError("A running LegalAgent is required")
    agent._engine.bind_trusted_runtime(memory_store=memory_store, norms=norms, sources=sources, provenance=provenance, access=access)


__all__ = ["LegalAgent", "bind_trusted_runtime"]

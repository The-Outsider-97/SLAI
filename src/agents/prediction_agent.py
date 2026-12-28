"""SLAI PredictionAgent: thin BaseAgent facade over the Prediction subsystem.

The agent owns SLAI integration only: request validation against its own contract, BaseAgent
lifecycle participation, governed dispatch, agent-level caps, scoped shared-memory summaries,
metrics and failure normalisation.  Models, uncertainty, backtesting, reconciliation and subsystem
configuration belong to :mod:`src.agents.prediction`.

Prediction is an advisory intelligence service, not an action authority: it issues forecasts with
their evidence and never executes, schedules or authorises anything because of one.

Boundaries enforced here
------------------------
* Settings come only from the ``prediction_agent`` section of ``agents_config.yaml``.  The agent neither
  imports the subsystem configuration loader nor reads or forwards its file or keys.  The only things
  passed down are typed runtime limits, which can narrow but never widen the subsystem's settings.
* Every public capability method routes through :meth:`BaseAgent.execute`, so the Governance gate and
  effect boundary see every call, including delegated calls that invoke a method directly.
* Trusted runtime bindings (protected storage, provenance, preloaded models, specialist adapters) and
  calibration approval are *module-level* functions for the composition root: a public method would be
  registered as a delegable capability.
* By default shared memory receives only ids, status and configuration revision.  Inputs, targets'
  values, forecasts and outcomes are never logged or previewed.
* Two connections to other agents are off unless the host enables them: a per-target advisory
  (freshness and reliability, optionally the first forecast step) that Adaptive may read, and
  aggregate forecast error sent to Learning's signal inbox as evaluation evidence, never as a reward.
"""
from __future__ import annotations

__version__ = "2.5.0"

import os
import threading
import time

from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Dict, Optional

from .base.modules.forecast_journal import ForecastJournal
from .base.utils.base_errors import BaseStateError
from .base.utils.config_contract import ConfigContractError, assert_valid_config_contract
from .base.utils.main_config_loader import get_config_section, load_global_config
from .base_agent import BaseAgent
from .prediction.prediction_engine import PredictionEngine
from .prediction.prediction_types import RuntimeLimits
from .prediction.utils.prediction_errors import (PredictionAuthorizationError, PredictionConfigurationError,
                                                PredictionDependencyError, PredictionError, PredictionValidationError)
from .runtime_contracts import RuntimeContractViolation, RuntimeLifecycle
from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]


logger = get_logger("Prediction Agent")
printer = PrettyPrinter()

#: operation name -> PredictionEngine method.  Explicit: there is no dynamic lookup of request strings.
_OPERATIONS: Dict[str, str] = {
    "predict": "predict",
    "backtest": "backtest",
    "evaluate_predictions": "evaluate_predictions",
    "submit_outcome": "submit_outcome",
    "get_prediction": "get_prediction",
    "get_model_status": "get_model_status",
    "get_predictive_health": "get_predictive_health",
    "calibrate": "calibrate",
    "delete_prediction": "delete_prediction",
}
_DEFAULT_OPERATIONS = tuple(sorted(set(_OPERATIONS) - {"delete_prediction"}))
_TASK_KEYS = {"operation", "payload", "governance_context"}


class PredictionAgent(BaseAgent):
    """Forecasts with horizon, uncertainty, provenance and abstention; advisory only."""

    RECEIVES_GOVERNANCE_CONTEXT = True  # passed on to the governed calls this agent makes itself

    AGENT_KEY = "prediction_agent"
    CHECKPOINTING_SUPPORTED = False  # forecast records live in the subsystem's protected memory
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
        "publish_advisory",
        "advisory_include_distribution",
        "advisory_key_prefix",
        "publish_learning_evidence",
        "learning_inbox_key",
        "journal_path",
        "max_history",
        "max_horizon",
        "max_concurrency",
        "max_payload_items",
        "max_forecasts_indexed",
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
        self.prediction_config = dict(get_config_section(self.AGENT_KEY) or {})
        if config is not None:
            if not isinstance(config, Mapping):
                raise PredictionConfigurationError("PredictionAgent config override must be a mapping")
            self.prediction_config.update(dict(config))
        try:
            assert_valid_config_contract(
                global_config=self.config,
                agent_key=self.AGENT_KEY,
                agent_config=self.prediction_config,
                agent_allowed_keys=self._ALLOWED_CONFIG_KEYS,
                required_agent_keys={"enabled"},
                require_global_keys=False,
                require_agent_section=True,
                warn_unknown_global_keys=False,
                logger=logger,
            )
        except ConfigContractError as exc:
            raise PredictionConfigurationError("PredictionAgent configuration violates the SLAI agent contract", context={"agent_key": self.AGENT_KEY}, cause=exc) from exc
        self._load_agent_config()
        self._engine: Optional[PredictionEngine] = None
        if self.enabled:
            self._engine = PredictionEngine.from_runtime_limits(self._limits, journal=self._open_journal())
        self._requests_total = self._requests_success = self._requests_failed = 0
        self._runtime_total_ms = 0.0
        self._operation_counts: Counter[str] = Counter()
        self._failure_types: Counter[str] = Counter()
        self._shared_publication_failures = 0
        logger.info("PredictionAgent initialized | enabled=%s | publish=%s", self.enabled, self.publish_shared_summaries)

    # ------------------------------------------------------------------ agent-level configuration
    @staticmethod
    def _bool(cfg: Mapping[str, Any], key: str, default: bool) -> bool:
        value = cfg.get(key, default)
        if not isinstance(value, bool):
            raise PredictionConfigurationError(f"prediction_agent.{key} must be boolean")
        return value

    @staticmethod
    def _optional_int(cfg: Mapping[str, Any], key: str) -> Optional[int]:
        value = cfg.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise PredictionConfigurationError(f"prediction_agent.{key} must be null or a positive integer")
        return value

    @staticmethod
    def _text(cfg: Mapping[str, Any], key: str, default: str) -> str:
        value = str(cfg.get(key, default)).strip()
        if not value:
            raise PredictionConfigurationError(f"prediction_agent.{key} must be non-empty")
        return value

    def _open_journal(self) -> Optional[ForecastJournal]:
        """Where forecasts survive a restart; ``SLAI_PREDICTION_JOURNAL`` overrides it and ``off`` keeps them in memory."""
        value = os.environ.get("SLAI_PREDICTION_JOURNAL") or self.prediction_config.get("journal_path")
        if value is None or str(value).strip().lower() == "off":
            return None
        path = Path(str(value)).expanduser()
        return ForecastJournal(path if path.is_absolute() else Path(__file__).resolve().parents[2] / path)

    def _load_agent_config(self) -> None:
        cfg = self.prediction_config
        self.enabled = self._bool(cfg, "enabled", True)
        self.strict_validation = self._bool(cfg, "strict_validation", True)
        self.metrics_enabled = self._bool(cfg, "metrics_enabled", True)
        self.shared_memory_enabled = self._bool(cfg, "shared_memory_enabled", True)
        self.publish_shared_summaries = self._bool(cfg, "publish_shared_summaries", True)
        self.shared_summary_key_prefix = self._text(cfg, "shared_summary_key_prefix", "prediction_agent.forecast")
        self.shared_latest_key = self._text(cfg, "shared_latest_key", "prediction_agent.latest")
        self.shared_event_topic = self._text(cfg, "shared_event_topic", "prediction.events")
        self.default_tenant_id = self._text(cfg, "default_tenant_id", "default")
        self.publish_advisory = self._bool(cfg, "publish_advisory", False)
        self.advisory_include_distribution = self._bool(cfg, "advisory_include_distribution", False)
        self.advisory_key_prefix = self._text(cfg, "advisory_key_prefix", "prediction:advisory")
        self.publish_learning_evidence = self._bool(cfg, "publish_learning_evidence", False)
        self.learning_inbox_key = self._text(cfg, "learning_inbox_key", "learning:signals:inbox")
        ttl = cfg.get("shared_memory_ttl_seconds", 86400)
        if ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0):
            raise PredictionConfigurationError("prediction_agent.shared_memory_ttl_seconds must be null or > 0")
        self.shared_memory_ttl_seconds = None if ttl is None else float(ttl)
        allowed = cfg.get("allowed_operations", list(_DEFAULT_OPERATIONS))
        if not isinstance(allowed, (list, tuple)) or not allowed or not set(allowed) <= set(_OPERATIONS):
            raise PredictionConfigurationError("prediction_agent.allowed_operations must list supported operations")
        self.allowed_operations = frozenset(allowed)
        timeout = cfg.get("timeout_seconds")
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0):
            raise PredictionConfigurationError("prediction_agent.timeout_seconds must be null or > 0")
        self._limits = RuntimeLimits(
            max_history=self._optional_int(cfg, "max_history"), max_horizon=self._optional_int(cfg, "max_horizon"),
            max_concurrency=self._optional_int(cfg, "max_concurrency"),
            max_payload_items=self._optional_int(cfg, "max_payload_items"),
            max_forecasts_indexed=self._optional_int(cfg, "max_forecasts_indexed"),
            timeout_seconds=None if timeout is None else float(timeout),
        )

    # ------------------------------------------------------------------ typed capabilities (each is governed through execute)
    def _call(self, operation: str, request: Dict[str, Any]) -> Any:
        task: Dict[str, Any] = {"operation": operation, "payload": request}
        context = request.pop("governance_context", None)
        if context is not None:
            task["governance_context"] = context
        return self.execute(task)

    def predict(self, **request: Any) -> Any:
        """Forecast one target over a horizon, or abstain and say why."""
        return self._call("predict", request)

    def backtest(self, **request: Any) -> Any:
        """Rolling-origin comparison of series models against the naive baseline."""
        return self._call("backtest", request)

    def evaluate_predictions(self, **request: Any) -> Any:
        """Score supplied forecasts and outcomes, or this tenant's reconciled forecasts."""
        return self._call("evaluate_predictions", request)

    def submit_outcome(self, **request: Any) -> Any:
        """Bind an observed outcome to the forecast that predicted it."""
        return self._call("submit_outcome", request)

    def get_prediction(self, **request: Any) -> Any:
        """Read an issued forecast, its state and outcomes."""
        return self._call("get_prediction", request)

    def get_model_status(self, **request: Any) -> Any:
        """Available, allowlisted and bound models."""
        return self._call("get_model_status", request)

    def get_predictive_health(self, **request: Any) -> Any:
        """Error, coverage and drift by target; advice only."""
        return self._call("get_predictive_health", request)

    def calibrate(self, **request: Any) -> Any:
        """Create a candidate calibration artifact; it has no effect until approved."""
        return self._call("calibrate", request)

    def delete_prediction(self, **request: Any) -> Any:
        """Delete a forecast record (not an allowed operation by default)."""
        return self._call("delete_prediction", request)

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
        self._publish_connections(operation, tenant_id, data)
        return {"ok": True, "status": "success", "operation": operation, "data": data}

    def _validated(self, task_data: Any) -> tuple[str, str, Dict[str, Any]]:
        if not self.enabled or self._engine is None:
            raise PredictionConfigurationError("PredictionAgent is disabled")
        if not isinstance(task_data, Mapping):
            raise PredictionValidationError("PredictionAgent request must be a mapping")
        unknown = set(task_data) - _TASK_KEYS
        if unknown and self.strict_validation:
            raise PredictionValidationError("Unknown PredictionAgent request fields", context={"count": len(unknown)})
        operation = task_data.get("operation")
        if not isinstance(operation, str) or operation not in self.allowed_operations:
            raise PredictionValidationError("Unsupported or disabled prediction operation", context={"operation": str(operation)[:40]})
        payload = task_data.get("payload")
        if not isinstance(payload, Mapping):
            raise PredictionValidationError("payload must be a mapping")
        request = dict(payload)
        context = task_data.get("governance_context")
        governed = context.get("tenant_id") if isinstance(context, Mapping) else None
        tenant_id = request.pop("tenant_id", None)
        if governed is not None and tenant_id is not None and tenant_id != governed:
            raise PredictionAuthorizationError("The request names a different tenant than its governance context")
        return operation, governed or tenant_id or self.default_tenant_id, request

    def alternative_execute(self, task_data: Any, original_error: Optional[BaseException] = None) -> Dict[str, Any]:
        """Never re-process a rejected prediction task: generic recovery could repeat a non-idempotent computation."""
        return {"status": "failed", "reason": "Prediction operation rejected", "error_type": type(original_error).__name__ if original_error else None}

    @staticmethod
    def _preview(value: Any, limit: int = 300) -> str:
        operation = value.get("operation") if isinstance(value, Mapping) else None
        return f"[prediction data redacted{': ' + str(operation)[:40] if operation else ''}]"

    # ------------------------------------------------------------------ publication, metrics, lifecycle
    def _publish_summary(self, operation: str, data: Any) -> None:
        """Scoped forecast reference to SharedMemory: ids, status and configuration revision only."""
        if not (self.shared_memory_enabled and self.publish_shared_summaries) or not isinstance(data, Mapping):
            return
        forecast_id = data.get("forecast_id")
        if not forecast_id:
            return
        record = {
            "forecast_id": forecast_id, "operation": operation, "status": data.get("status", data.get("state")),
            "config_revision": data.get("config_revision"), "timestamp": time.time(),
        }
        key = f"{self.shared_summary_key_prefix}:{forecast_id}"
        try:
            self.shared_memory.set(key, record, ttl=self.shared_memory_ttl_seconds)
            self.shared_memory.set(self.shared_latest_key, {"forecast_id": forecast_id, "key": key, "status": record["status"], "timestamp": record["timestamp"]}, ttl=self.shared_memory_ttl_seconds)
            publisher = getattr(self.shared_memory, "publish", None)
            if callable(publisher):
                publisher(self.shared_event_topic, {"event": f"prediction.{operation}", **record})
        except Exception as exc:
            with self._metrics_lock:
                self._shared_publication_failures += 1
            logger.warning("Shared summary publication failed | type=%s", type(exc).__name__)

    def _publish_connections(self, operation: str, tenant_id: str, data: Any) -> None:
        """Opt-in advisory for Adaptive and forecast-error evidence for Learning; failures never fail the request."""
        if not (self.shared_memory_enabled and isinstance(data, Mapping) and data.get("forecast_id")):
            return
        if operation not in ("predict", "submit_outcome"):
            return
        if self.publish_advisory:
            self._isolated("advisory", lambda: self._publish_advisory(tenant_id, str(data["forecast_id"])))
        if (self.publish_learning_evidence and operation == "submit_outcome" and data.get("state") == "reconciled"
                and data.get("result") != "duplicate"):
            self._isolated("learning evidence", lambda: self._publish_evidence(tenant_id, str(data["forecast_id"])))

    def _isolated(self, what: str, publish: Callable[[], None]) -> None:
        try:
            publish()
        except Exception as exc:
            with self._metrics_lock:
                self._shared_publication_failures += 1
            logger.warning("Publication failed | what=%s | type=%s", what, type(exc).__name__)

    def _publish_advisory(self, tenant_id: str, forecast_id: str) -> None:
        include = self.advisory_include_distribution
        assert self._engine is not None
        advisory = self._engine.advisory(tenant_id, forecast_id, include_distribution=include)
        if advisory is None:
            return
        key = f"{self.advisory_key_prefix}:{advisory['tenant_id']}:{advisory['target_id']}"
        current = self.shared_memory.get(key)
        # An outcome for an older forecast refreshes reliability but must not replace a newer forecast.
        if isinstance(current, Mapping) and str(current.get("data_cutoff", "")) > advisory["data_cutoff"]:
            advisory = self._engine.advisory(tenant_id, str(current["forecast_id"]), include_distribution=include) or advisory
        self.shared_memory.set(key, advisory, ttl=self.shared_memory_ttl_seconds)

    def _publish_evidence(self, tenant_id: str, forecast_id: str) -> None:
        assert self._engine is not None
        evidence = self._engine.error_evidence(tenant_id, forecast_id)
        if evidence is None:
            return
        signal = {
            "signal_id": f"prediction:{forecast_id}:{evidence['outcome_digest'][:16]}",
            "source_agent": "PredictionAgent", "kind": "evaluation", "metric": evidence["metric"],
            "value": evidence["value"], "direction": "lower_better", "confidence": 1.0,
            "validated": False, "provenance": "agent",
            "context": {"task_type": "forecasting", "tenant_id": tenant_id, "target_id": evidence["target_id"],
                        "model_id": evidence["model_id"]},
            "metadata": {key: evidence[key] for key in ("forecast_id", "steps", "coverage", "model_version", "unit", "target_type")},
        }
        # The inbox is a list that Learning claims atomically; SharedMemory.append would replace it.
        for _ in range(16):
            current = self.shared_memory.get(self.learning_inbox_key)
            if current is not None and not isinstance(current, list):
                raise PredictionConfigurationError("The learning signal inbox does not hold a list")
            if self.shared_memory.compare_and_swap(self.learning_inbox_key, current, [*(current or []), signal]):
                return
        raise PredictionDependencyError("The learning signal inbox stayed busy")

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
                failure_type = getattr(error, "code", None) if isinstance(error, PredictionError) else type(error).__name__
                if not isinstance(failure_type, str):
                    failure_type = type(error).__name__
                self._failure_types[failure_type] += 1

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
        if not self._begin_shutdown():
            return
        if self._engine is not None:
            self._engine.close()
        self.transition_runtime_lifecycle(RuntimeLifecycle.STOPPED)
        self.operational_state = "stopped"
        logger.info("PredictionAgent stopped | agent_id=%s", self.agent_id)

    def process_heartbeat(self, heartbeat: Dict[str, Any]) -> None:
        """Heartbeat from the host; may report this agent active or degraded, never stop or fail it."""
        if not isinstance(heartbeat, Mapping):
            logger.warning("PredictionAgent heartbeat is not a mapping | type=%s", type(heartbeat).__name__)
            return
        lifecycle = heartbeat.get("lifecycle")
        if isinstance(lifecycle, str):
            try:
                requested = RuntimeLifecycle(lifecycle)
                if requested not in (RuntimeLifecycle.ACTIVE, RuntimeLifecycle.DEGRADED):
                    raise ValueError("stopping an agent belongs to its owner")
                self.transition_runtime_lifecycle(requested)
            except (ValueError, RuntimeContractViolation, BaseStateError) as exc:
                logger.warning("PredictionAgent ignored heartbeat lifecycle | value=%.40s | type=%s", lifecycle, type(exc).__name__)


def _engine_of(agent: PredictionAgent) -> PredictionEngine:
    if not isinstance(agent, PredictionAgent) or agent._engine is None:
        raise PredictionConfigurationError("A running PredictionAgent is required")
    return agent._engine


def bind_trusted_runtime(
    agent: PredictionAgent,
    *,
    memory_store: Any = None,
    provenance: Any = None,
    predictors: Any = None,
    adapters: Optional[Mapping[str, Any]] = None,
) -> None:
    """Composition-root hook that installs trusted ports into the agent's subsystem.

    ``predictors`` is an iterable of ``(ModelManifest, preloaded predictor)``; ``adapters`` may name
    ``plan_success`` (Planning's predictor), ``financial`` (Financial Intelligence) and ``simulation``
    (the Simulation Agent, for scenario-conditioned trajectories).  Module-level on
    purpose: public agent methods are registered as delegable Governance capabilities, and installing a
    model or a store must never be one of them.
    """
    _engine_of(agent).bind_trusted_runtime(memory_store=memory_store, provenance=provenance, predictors=predictors, adapters=adapters)


def approve_calibration(agent: PredictionAgent, tenant_id: str, artifact_id: str, approver: str) -> Dict[str, Any]:
    """Host-side approval of a candidate calibration artifact; never a delegable agent operation."""
    return _engine_of(agent).approve_calibration(tenant_id, artifact_id, approver)


def _prediction_agent_factory(shared_memory: Any, agent_factory: Any, config: Optional[Mapping[str, Any]] = None) -> PredictionAgent:
    return PredictionAgent(shared_memory=shared_memory, agent_factory=agent_factory, config=config)


__all__ = [
    "PredictionAgent", 
    "approve_calibration", 
    "bind_trusted_runtime",
    "_prediction_agent_factory"
    ]

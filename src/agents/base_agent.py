"""
SLAI Base Agent

Production-ready common runtime for all SLAI agents.

Responsibilities
----------------
- provide one stable execution envelope for every role-specific agent
- centralize config loading from agents_config.yaml through main_config_loader
- standardize shared-memory, metrics, lifecycle, retry, fallback, and recovery behavior
- keep domain logic in subclasses while offering reusable primitives
- integrate with the Base Agent issue handling and error taxonomy

This module intentionally keeps local project imports direct. Optional heavyweight
third-party imports such as torch are lazy-loaded only when their optional helper
methods are used.
"""
from __future__ import annotations

__version__ = "2.3.0"

import abc
import contextlib
import difflib
import inspect
import json
import os
import re
import time
import traceback
import uuid

from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, ClassVar, Deque, Dict, Iterator, List, Optional, Tuple

from .base.utils.main_config_loader import load_global_config, get_config_section
from .base.utils.base_errors import *
from .base.issue_handler import *
from .base.lazy_agent import LazyAgent
from .base.modules import task_envelope as tasks
from .base.light_metric_store import LightMetricStore
from .base.failure_taxonomy import DEFAULT_FAILURE_TAXONOMY, FailureTaxonomy
from .base.success_taxonomy import DEFAULT_SUCCESS_TAXONOMY, SuccessTaxonomy
from .collaborative.shared_memory import SharedMemory
from .governance.agent_gate import gate_after, governed_execution, task_for_agent
from .governance.delegation_guard import check_delegable
from .runtime_contracts import *
from checkpointing.checkpoint_manager import CheckpointManager # pyright: ignore[reportMissingImports]
from logs.logger import get_logger, PrettyPrinter # pyright: ignore[reportMissingImports]
from src.communication.communication_integration import observe_execution, safe_identifier
from src.communication.communication_manager import installed_communication

logger = get_logger("SLAI Base Agent")


def _open_task_register() -> tasks.TaskRegister:
    """Where keyed requests are remembered: ``base_agent.task_register_path``, or memory only when that is null or ``off``."""
    section = get_config_section("base_agent") or {}
    value = os.environ.get("SLAI_TASK_REGISTER") or section.get("task_register_path")
    if value is None or str(value).strip().lower() == "off":
        return tasks.TaskRegister()
    path = Path(str(value)).expanduser()
    return tasks.TaskRegister(path if path.is_absolute() else Path(__file__).resolve().parents[2] / path)


tasks.configure(register=_open_task_register)

printer = PrettyPrinter()

torch = None
nn = None
TORCH_AVAILABLE: Optional[bool] = None
TORCH_IMPORT_ERROR: Optional[BaseException] = None


class _DegradedMetricStore:
    """No-op telemetry fallback retained after metric-store initialization fails."""

    def start_tracking(self, *_: Any, **__: Any) -> None:
        return None

    def stop_tracking(self, *_: Any, **__: Any) -> None:
        return None

    def record_value(self, *_: Any, **__: Any) -> None:
        return None


def _ensure_torch_imported() -> bool:
    """Lazy-load torch for optional lightweight-network helpers only."""
    global torch, nn, TORCH_AVAILABLE, TORCH_IMPORT_ERROR
    if TORCH_AVAILABLE is True:
        return True
    if TORCH_AVAILABLE is False:
        return False
    try:
        import torch as torch_module # type: ignore
        import torch.nn as torch_nn # type: ignore
    except Exception as exc:  # third-party optional dependency, not a local import
        TORCH_AVAILABLE = False
        TORCH_IMPORT_ERROR = exc
        return False
    torch = torch_module
    nn = torch_nn
    TORCH_AVAILABLE = True
    TORCH_IMPORT_ERROR = None
    return True


@dataclass(frozen=True)
class ExecutionRecord:
    """Compact audit record for one BaseAgent execution."""

    execution_id: str
    agent_name: str
    started_at: float
    finished_at: float
    duration_ms: int
    status: str
    attempts: int
    recovered_by: Optional[str] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    result_preview: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "agent_name": self.agent_name,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attempts": self.attempts,
            "recovered_by": self.recovered_by,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "result_preview": self.result_preview,
            "metadata": self.metadata,
        }


class BaseAgent(abc.ABC):
    """Common production runtime inherited by all SLAI agents.

    Subclasses may override ``perform_task`` for domain-specific execution. If
    they do not, the default dispatcher calls compatible ``predict``,
    ``get_action``, or ``act`` methods. This preserves compatibility with the
    existing agents while avoiding redundant execution wrappers in every role.
    """

    DEFAULT_CAPABILITY_ORDER: Tuple[str, ...] = ("predict", "get_action", "act")
    DEFAULT_CONTENT_KEYS: Tuple[str, ...] = ("text", "query", "input", "message", "data", "payload")
    checkpoint_owner: str | None = None
    CHECKPOINTING_SUPPORTED: bool = False
    FAILURE_TAXONOMY: ClassVar[FailureTaxonomy] = DEFAULT_FAILURE_TAXONOMY
    SUCCESS_TAXONOMY: ClassVar[SuccessTaxonomy] = DEFAULT_SUCCESS_TAXONOMY
    STRICT_SUCCESS_REQUIRED: ClassVar[bool] = False

    def __init__(
            self,
            shared_memory: Any,
            agent_factory: Any,
            config: Optional[Mapping[str, Any]] = None,
            *,
            checkpoint_manager: Any = None,
            ) -> None:
        self.logger = get_logger(self.__class__.__name__)
        self.name = self.__class__.__name__
        self.agent_id = f"{self.name}:{uuid.uuid4().hex[:12]}"
        self._lock = RLock()
        self.runtime_identity = AgentRuntimeIdentity(
            agent_type=self.name,
            version=__version__,
            instance_id=self.agent_id,
            scope_id=build_runtime_scope_id(shared_memory=shared_memory, config=config),
        )
        self._runtime_status = RuntimeStatus()

        self.agent_factory = agent_factory
        self.shared_memory = shared_memory if shared_memory is not None else SharedMemory()
        self._checkpoint_manager = checkpoint_manager
        self._validate_checkpoint_manager_contract()
        self._checkpoint_enabled = False

        self.config = load_global_config()
        self.global_config = self.config
        self.base_config: Dict[str, Any] = dict(get_config_section("base_agent") or {})
        if config:
            ensure_mapping(config, "config", component=self.name)
            self.base_config.update(dict(config))

        self._load_base_config()
        self._validate_base_config()

        self.current_plan: List[Any] = []
        self.current_goal: Any = None
        self.operational_state = "initialized"
        self.last_execution: Optional[Dict[str, Any]] = None
        self.execution_history: Deque[Dict[str, Any]] = deque(maxlen=self.execution_history_limit)
        self._known_issue_handlers: Dict[str, Callable[..., Any]] = {}
        self._component_initializers: Dict[str, Callable[[], Any]] = {
            "performance_metrics": lambda: defaultdict(lambda: deque(maxlen=self._get_metric_buffer_size()))
        }
        self._lazy_components: OrderedDict[str, Any] = OrderedDict()
        self._performance_metrics: Optional[MutableMapping[str, Deque[Any]]] = None
        self.retraining_thresholds: Dict[str, Any] = {}

        self.evaluation_log_dir = str(self.base_config.get("evaluation_log_dir", "evaluation_logs"))
        try:
            Path(self.evaluation_log_dir).mkdir(parents=True, exist_ok=True)
            self._mark_runtime_recovered("persistence", "evaluation_log.initialize")
        except Exception as exc:
            self._mark_runtime_degraded("persistence", "evaluation_log.initialize", exc)
            self.logger.warning("[%s] Evaluation-log persistence is degraded: %s", self.name, exc)

        try:
            self.metric_store = LightMetricStore()
            self._mark_runtime_recovered("telemetry", "metric_store.initialize")
        except Exception as exc:
            self.metric_store = _DegradedMetricStore()
            self._mark_runtime_degraded("telemetry", "metric_store.initialize", exc)
            self.logger.warning("[%s] Metric-store telemetry is degraded: %s", self.name, exc)
        self.issue_handler = IssueHandler()
        self.register_default_known_issue_handlers()
        self._init_core_components()
        self._publish_lifecycle_event("initialized", {"agent_id": self.agent_id})
        self._transition_runtime_lifecycle(RuntimeLifecycle.ACTIVE)

    # ==========================================================
    # Durable checkpoint integration
    #
    # BaseAgent owns:
    #   - the common agent-facing checkpoint API
    #   - manager contract validation
    #   - common metadata / health reporting
    #   - generic agent-state save/load/restore orchestration
    #
    # Concrete agents own:
    #   - which state is checkpointable
    #   - component extraction
    #   - codec declarations
    #   - state application
    #   - specialized restore ordering when required
    #
    # CheckpointManager owns:
    #   - serialization
    #   - integrity verification
    #   - manifests
    #   - storage / atomic commit
    #   - selection / compatibility
    #   - policy / retention
    # ==========================================================

    @property
    def supports_checkpointing(self) -> bool:
        """Whether this agent declares durable checkpoint participation."""
        return bool(self.CHECKPOINTING_SUPPORTED)

    @property
    def checkpointing_enabled(self) -> bool:
        """Whether checkpointing is both supported and currently available."""
        return (self.supports_checkpointing and self._checkpoint_manager is not None)

    @property
    def checkpoint_manager(self) -> Any:
        """Return the injected checkpoint service without transferring ownership."""
        return self._checkpoint_manager

    def _validate_checkpoint_manager_contract(self) -> None:
        """Validate an injected checkpoint manager structurally.

        BaseAgent intentionally depends only on the canonical component-oriented
        checkpoint boundary rather than the concrete CheckpointManager class.
        """
        manager = self._checkpoint_manager
        if manager is None:
            return

        missing = tuple(
            method_name
            for method_name in ("save_components", "load_components")
            if not callable(getattr(manager, method_name, None))
        )

        if missing:
            raise BaseConfigurationError(
                "checkpoint_manager does not satisfy the required checkpoint contract.",
                component=self.name,
                details={
                    "manager_type": type(manager).__name__,
                    "missing_methods": list(missing),
                    "required_methods": [
                        "save_components",
                        "load_components",
                    ],
                },
            )

    def _require_checkpoint_manager(self) -> Any:
        """Return the injected checkpoint manager or fail explicitly."""
        if not self.supports_checkpointing:
            raise BaseStateError(
                f"{self.name} does not declare durable checkpoint support.",
                component=self.name,
                details={"checkpointing_supported": False,},
            )

        manager = self._checkpoint_manager
        if manager is None:
            raise BaseStateError(
                f"Checkpointing is unavailable for {self.name}: "
                "no checkpoint manager was injected.",
                component=self.name,
                details={
                    "checkpointing_supported": True,
                    "checkpoint_manager_available": False,
                },
            )

        return manager

    # ----------------------------------------------------------
    # Checkpoint declaration hooks
    # ----------------------------------------------------------

    def checkpoint_components(self) -> Mapping[str, Any]:
        """Return named components owned by this agent for durable persistence.

        The default BaseAgent implementation persists only the agent-specific
        state exported by ``_export_checkpoint_state``.

        Agents with models, optimizers, schedulers, RNG state, tokenizers, or
        other independently serialized components should override this method.
        """
        state = self._export_checkpoint_state()

        if not isinstance(state, Mapping):
            raise BaseStateError(
                "_export_checkpoint_state() must return a mapping.",
                component=self.name,
                details={
                    "actual_type": type(state).__name__,
                },
            )

        return {
            "agent_state": dict(state),
        }

    def checkpoint_codec_ids(self) -> Mapping[str, str]:
        """Declare the codec expected for each checkpoint component.

        Override together with ``checkpoint_components`` when an agent saves
        components other than generic agent state.
        """
        return {
            "agent_state": "agent-state",
        }

    def checkpoint_restore_components(self) -> Tuple[str, ...]:
        """Return the components required for a normal agent restore."""
        return tuple(self.checkpoint_codec_ids().keys())

    def checkpoint_step(self) -> Optional[int]:
        """Return an agent-defined monotonically meaningful step, if any."""
        return None

    def checkpoint_metrics(self) -> Mapping[str, Any]:
        """Return checkpoint-associated metrics, if meaningful for the agent."""
        return {}

    def _checkpoint_metadata(
        self,
        *,
        reason: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build common checkpoint metadata without overriding caller metadata."""
        if metadata is not None and not isinstance(metadata, Mapping):
            raise BaseValidationError(
                "checkpoint metadata must be a mapping.",
                component=self.name,
                details={
                    "actual_type": type(metadata).__name__,
                },
            )

        payload = dict(metadata or {})

        if reason is not None:
            if not isinstance(reason, str) or not reason.strip():
                raise BaseValidationError(
                    "checkpoint reason must be a non-empty string when provided.",
                    component=self.name,
                )
            payload["reason"] = reason.strip()

        # Reserved identity fields are written last so caller metadata cannot
        # silently impersonate another agent/runtime.
        payload.update(
            {
                "agent": self.name,
                "agent_id": self.agent_id,
                "agent_version": __version__,
                "runtime_scope_id": self.runtime_identity.scope_id,
            }
        )

        return payload

    # ----------------------------------------------------------
    # Public checkpoint API
    # ----------------------------------------------------------

    def save_checkpoint(
        self,
        version: Optional[str] = None,
        *,
        reason: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        overwrite: Optional[bool] = None,
    ) -> Any:
        """Persist this agent through the injected checkpoint manager."""
        manager = self._require_checkpoint_manager()

        components = self.checkpoint_components()
        codec_ids = self.checkpoint_codec_ids()

        if not isinstance(components, Mapping) or not components:
            raise BaseStateError(
                "checkpoint_components() must return a non-empty mapping.",
                component=self.name,
            )

        if not isinstance(codec_ids, Mapping):
            raise BaseStateError(
                "checkpoint_codec_ids() must return a mapping.",
                component=self.name,
            )

        component_names = set(components)
        codec_names = set(codec_ids)

        if component_names != codec_names:
            raise BaseStateError(
                "Checkpoint components and codec declarations must match exactly.",
                component=self.name,
                details={
                    "components": sorted(component_names),
                    "codec_components": sorted(codec_names),
                    "missing_codec_ids": sorted(component_names - codec_names),
                    "orphan_codec_ids": sorted(codec_names - component_names),
                },
            )

        step = self.checkpoint_step()
        if step is not None and (
            isinstance(step, bool)
            or not isinstance(step, int)
            or step < 0
        ):
            raise BaseStateError(
                "checkpoint_step() must return None or a non-negative integer.",
                component=self.name,
                details={"checkpoint_step": step},
            )

        metrics = self.checkpoint_metrics()
        if not isinstance(metrics, Mapping):
            raise BaseStateError(
                "checkpoint_metrics() must return a mapping.",
                component=self.name,
                details={
                    "actual_type": type(metrics).__name__,
                },
            )

        try:
            options = {}
            if self.checkpoint_owner is not None:
                from checkpointing.checkpoint_types import CheckpointProvenance
                options["provenance"] = CheckpointProvenance(agent_id=self.checkpoint_owner)
            result = manager.save_components(
                components,
                version=version,
                codec_ids=codec_ids,
                step=step,
                metrics=dict(metrics),
                metadata=self._checkpoint_metadata(
                    reason=reason,
                    metadata=metadata,
                ),
                overwrite=overwrite,
                **options,
            )
        except Exception as exc:
            self._mark_runtime_degraded(
                "persistence",
                "checkpoint.save",
                exc,
            )
            raise

        self._mark_runtime_recovered(
            "persistence",
            "checkpoint.save",
        )

        return result

    def load_checkpoint(
        self,
        version: Optional[str] = None,
        *,
        verify_integrity: bool = True,
    ) -> Any:
        """Decode a checkpoint without mutating the live agent.

        ``version=None`` deliberately delegates checkpoint selection to
        CheckpointManager.  This method is therefore distinct from
        ``restore_checkpoint``: load performs durable selection/verification/
        decoding; restore additionally applies the decoded state.
        """
        manager = self._require_checkpoint_manager()

        codec_ids = self.checkpoint_codec_ids()
        components = self.checkpoint_restore_components()

        if not isinstance(components, tuple):
            components = tuple(components)

        if not components:
            raise BaseStateError(
                "checkpoint_restore_components() must not be empty.",
                component=self.name,
            )

        unknown = set(components) - set(codec_ids)
        if unknown:
            raise BaseStateError(
                "Restore components have no declared checkpoint codec.",
                component=self.name,
                details={
                    "unknown_components": sorted(unknown),
                },
            )

        try:
            options = {}
            if self.checkpoint_owner is not None:
                from checkpointing.checkpoint_policy import SelectionCriteria
                options["criteria"] = SelectionCriteria.for_load(verify=verify_integrity, agent_id=self.checkpoint_owner)
            result = manager.load_components(
                version,
                components=components,
                expected_codecs={
                    name: codec_ids[name]
                    for name in components
                },
                strict=True,
                **options,
                verify_integrity=verify_integrity,
            )
        except Exception as exc:
            self._mark_runtime_degraded(
                "persistence",
                "checkpoint.load",
                exc,
            )
            raise

        self._mark_runtime_recovered(
            "persistence",
            "checkpoint.load",
        )

        return result

    def restore_checkpoint(
        self,
        version: Optional[str] = None,
        *,
        verify_integrity: bool = True,
    ) -> Any:
        """Load and apply a checkpoint to the live agent.

        The BaseAgent implementation provides rollback for the generic
        agent-state boundary. Agents with multi-component or topology-sensitive
        restoration should override the relevant restore hooks rather than
        reimplementing checkpoint storage or selection.
        """
        result = self.load_checkpoint(
            version,
            verify_integrity=verify_integrity,
        )

        components = getattr(result, "components", None)
        if not isinstance(components, Mapping):
            raise BaseStateError(
                "Checkpoint load result does not expose a component mapping.",
                component=self.name,
                details={
                    "result_type": type(result).__name__,
                },
            )

        baseline = self._capture_checkpoint_restore_state()
        try:
            self._apply_checkpoint_components(components)

        except Exception as exc:
            try:
                self._rollback_checkpoint_restore_state(baseline)
            except Exception as rollback_exc:
                self._mark_runtime_degraded(
                    "persistence",
                    "checkpoint.restore.rollback",
                    rollback_exc,
                    retryable=False,
                )
                raise BaseStateError(
                    "Checkpoint restore failed and the live-state rollback also failed.",
                    component=self.name,
                    details={
                        "restore_error_type": type(exc).__name__,
                        "restore_error": str(exc),
                        "rollback_error_type": type(rollback_exc).__name__,
                        "rollback_error": str(rollback_exc),
                    },
                    cause=exc,
                ) from exc

            self._mark_runtime_degraded(
                "persistence",
                "checkpoint.restore",
                exc,
            )
            raise

        self._mark_runtime_recovered(
            "persistence",
            "checkpoint.restore",
        )

        return result

    # ----------------------------------------------------------
    # Agent-specific state hooks
    # ----------------------------------------------------------

    def _export_checkpoint_state(self) -> Mapping[str, Any]:
        """Return a self-contained snapshot of BaseAgent-owned durable state.

        Concrete checkpoint-capable agents must override this method unless
        they override ``checkpoint_components`` completely.
        """
        raise NotImplementedError(
            f"{self.name} declares checkpoint support but does not implement "
            "_export_checkpoint_state()."
        )

    def _import_checkpoint_state(
        self,
        state: Mapping[str, Any],
    ) -> None:
        """Apply a previously exported agent-state payload."""
        raise NotImplementedError(
            f"{self.name} declares checkpoint support but does not implement "
            "_import_checkpoint_state()."
        )

    def _apply_checkpoint_components(
        self,
        components: Mapping[str, Any],
    ) -> None:
        """Apply decoded components for the default agent-state-only contract."""
        required = set(self.checkpoint_restore_components())
        missing = required - set(components)

        if missing:
            raise BaseStateError(
                "Checkpoint is missing required agent components.",
                component=self.name,
                details={
                    "missing_components": sorted(missing),
                    "available_components": sorted(components),
                },
            )

        # BaseAgent can safely define only the generic agent_state application.
        # Model/optimizer/topology-specific semantics belong to the concrete
        # agent.
        if required != {"agent_state"}:
            raise BaseStateError(
                "This agent declares specialized checkpoint components but "
                "does not implement specialized checkpoint application.",
                component=self.name,
                details={
                    "restore_components": sorted(required),
                    "required_override": "_apply_checkpoint_components",
                },
            )

        state = components["agent_state"]
        if not isinstance(state, Mapping):
            raise BaseStateError(
                "Decoded agent_state checkpoint component must be a mapping.",
                component=self.name,
                details={
                    "actual_type": type(state).__name__,
                },
            )

        self._import_checkpoint_state(state)

    def _capture_checkpoint_restore_state(self) -> Mapping[str, Any]:
        """Capture the live state required to roll back a failed restore.

        The exported state must be self-contained rather than a collection of
        references into mutable live state.
        """
        state = self._export_checkpoint_state()

        if not isinstance(state, Mapping):
            raise BaseStateError(
                "_export_checkpoint_state() must return a mapping.",
                component=self.name,
            )

        return dict(state)

    def _rollback_checkpoint_restore_state(
        self,
        baseline: Mapping[str, Any],
    ) -> None:
        """Restore the pre-load state after failed checkpoint application."""
        self._import_checkpoint_state(baseline)
    # ===============================================

    def bind_runtime_identity(self, identity: AgentRuntimeIdentity) -> None:
        """Bind the exact factory definition/scope identity after construction."""
        if not isinstance(identity, AgentRuntimeIdentity):
            raise BaseStateError(
                "runtime identity must be an AgentRuntimeIdentity instance.",
                component=self.name,
                details={"actual_type": type(identity).__name__},
            )
        if identity.instance_id != self.agent_id:
            raise BaseStateError(
                "Factory runtime identity does not match the constructed agent identity.",
                component=self.name,
                details={"agent_id": self.agent_id, "instance_id": identity.instance_id},
            )
        self.runtime_identity = identity

    def transition_runtime_lifecycle(self, lifecycle: RuntimeLifecycle | str) -> str:
        """Apply a validated lifecycle transition and return the resulting state."""
        return self._transition_runtime_lifecycle(lifecycle).value

    def _transition_runtime_lifecycle(self, lifecycle: RuntimeLifecycle | str) -> RuntimeLifecycle:
        try:
            return self._runtime_status.transition(lifecycle)
        except (ValueError, RuntimeContractViolation) as exc:
            raise BaseStateError(
                "Invalid agent runtime lifecycle transition.",
                component=self.name,
                details={"current": self._runtime_status.lifecycle.value, "requested": str(lifecycle)},
                cause=exc,
            ) from exc

    def _mark_runtime_degraded(
        self,
        channel: str,
        operation: str,
        error: BaseException | str,
        *,
        retryable: bool = True,
    ) -> None:
        self._runtime_status.mark_degraded(channel, operation, error, retryable=retryable)

    #: Set by the first :meth:`_begin_shutdown`; the lifecycle state cannot answer this (see there).
    _shutdown_begun: bool = False

    def _begin_shutdown(self) -> bool:
        """Return True exactly once, for the call that has to release this agent's resources.

        ``AgentFactory`` moves an instance to STOPPING before it calls ``shutdown()``. An agent that treated STOPPING as "already
        shut down" therefore never closed its databases, threads or sessions when it was released.
        """
        with self._lock:
            if self._shutdown_begun:
                return False
            self._shutdown_begun = True
        if self._runtime_status.lifecycle not in {RuntimeLifecycle.STOPPING, RuntimeLifecycle.STOPPED}:
            self._transition_runtime_lifecycle(RuntimeLifecycle.STOPPING)
        self.operational_state = "stopping"
        return True

    def _mark_runtime_recovered(self, channel: str, operation: str) -> None:
        self._runtime_status.mark_recovered(channel, operation)

    def runtime_status(self) -> Dict[str, Any]:
        """Return lifecycle, identity, and active degraded-channel state."""
        payload = self._runtime_status.snapshot(self.runtime_identity)
        payload["operational_state"] = self.operational_state
        return payload

    def _run_optional_runtime_operation(
        self,
        channel: str,
        operation: str,
        callback: Callable[[], Any],
        *,
        default: Any = None,
    ) -> Any:
        """Run a best-effort sink operation while preserving visible health state."""
        try:
            result = callback()
        except Exception as exc:
            self._mark_runtime_degraded(channel, operation, exc)
            self.logger.warning("[%s] %s operation '%s' is degraded: %s", self.name, channel, operation, exc)
            return default
        self._mark_runtime_recovered(channel, operation)
        return result

    def _load_base_config(self) -> None:
        self.defer_initialization = bool(self.base_config.get("defer_initialization", True))
        self.memory_profile = str(self.base_config.get("memory_profile", "medium")).lower()
        self.network_compression = bool(self.base_config.get("network_compression", True))
        self.max_error_log_size = int(self.base_config.get("max_error_log_size", 50))
        self.error_similarity_threshold = float(self.base_config.get("error_similarity_threshold", 0.75))
        self.max_task_retries = int(self.base_config.get("max_task_retries", 0))
        self.retry_backoff_seconds = float(self.base_config.get("retry_backoff_seconds", 0.5))
        self.retry_backoff_cap_seconds = float(self.base_config.get("retry_backoff_cap_seconds", 5.0))
        self.task_timeout_seconds = self._none_or_float(self.base_config.get("task_timeout_seconds"))
        self.enable_known_issue_recovery = bool(self.base_config.get("enable_known_issue_recovery", True))
        self.enable_alternative_execute = bool(self.base_config.get("enable_alternative_execute", True))
        self.enable_shared_memory_audit = bool(self.base_config.get("enable_shared_memory_audit", True))
        self.execution_history_limit = int(self.base_config.get("execution_history_limit", 200))
        self.metric_buffer_size_low = int(self.base_config.get("metric_buffer_size_low", 100))
        self.metric_buffer_size_medium = int(self.base_config.get("metric_buffer_size_medium", 500))
        self.metric_buffer_size_high = int(self.base_config.get("metric_buffer_size_high", 1000))
        self.task_similarity_str_threshold = float(self.base_config.get("task_similarity_str_threshold", 0.90))
        self.jaccard_threshold = float(self.base_config.get("jaccard_threshold", 0.50))
        self.jaccard_min_for_no_shared = float(self.base_config.get("jaccard_min_for_no_shared", 0.70))
        self.final_key_threshold = float(self.base_config.get("final_key_threshold", 0.70))
        self.final_value_threshold = float(self.base_config.get("final_value_threshold", 0.70))
        self.task_similarity_seq_elem_threshold = float(self.base_config.get("task_similarity_seq_elem_threshold", 0.80))
        self.plan_resource_warning_threshold = float(self.base_config.get("plan_resource_warning_threshold", 0.70))
        self.plan_resource_critical_threshold = float(self.base_config.get("plan_resource_critical_threshold", 0.90))
        self.shared_memory_error_key_prefix = str(self.base_config.get("shared_memory_error_key_prefix", "errors"))
        self.shared_memory_stats_key_prefix = str(self.base_config.get("shared_memory_stats_key_prefix", "agent_stats"))
        self.shared_memory_event_key_prefix = str(self.base_config.get("shared_memory_event_key_prefix", "agent_events"))
        self.warm_start_key_prefix = str(self.base_config.get("warm_start_key_prefix", "warm_state"))
        self.retraining_flag_key_prefix = str(self.base_config.get("retraining_flag_key_prefix", "retraining_flag"))

    def _validate_base_config(self) -> None:
        ensure_numeric_range(self.error_similarity_threshold, "error_similarity_threshold", minimum=0.0, maximum=1.0, component=self.name)
        ensure_numeric_range(self.task_similarity_str_threshold, "task_similarity_str_threshold", minimum=0.0, maximum=1.0, component=self.name)
        ensure_numeric_range(self.jaccard_threshold, "jaccard_threshold", minimum=0.0, maximum=1.0, component=self.name)
        ensure_numeric_range(self.final_key_threshold, "final_key_threshold", minimum=0.0, maximum=1.0, component=self.name)
        ensure_numeric_range(self.final_value_threshold, "final_value_threshold", minimum=0.0, maximum=1.0, component=self.name)
        ensure_numeric_range(self.task_similarity_seq_elem_threshold, "task_similarity_seq_elem_threshold", minimum=0.0, maximum=1.0, component=self.name)
        if self.max_error_log_size < 1:
            raise BaseConfigurationError("max_error_log_size must be positive.", component=self.name, details={"value": self.max_error_log_size})
        if self.max_task_retries < 0:
            raise BaseConfigurationError("max_task_retries cannot be negative.", component=self.name, details={"value": self.max_task_retries})
        if self.memory_profile not in {"low", "medium", "high"}:
            raise BaseConfigurationError("memory_profile must be low, medium, or high.", component=self.name, details={"value": self.memory_profile})

    @staticmethod
    def _none_or_float(value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() in {"none", "null", ""}:
            return None
        return float(value)

    def _get_metric_buffer_size(self) -> int:
        if self.memory_profile == "low":
            return self.metric_buffer_size_low
        if self.memory_profile == "high":
            return self.metric_buffer_size_high
        return self.metric_buffer_size_medium

    def _init_core_components(self) -> None:
        self.lazy_agent = LazyAgent(lambda: self._create_expensive_components(self.network_compression))

    def _create_expensive_components(self, compression_enabled: bool = False) -> Dict[str, Any]:
        return {
            "performance_metrics": defaultdict(lambda: deque(maxlen=self._get_metric_buffer_size())),
            "compression_enabled": bool(compression_enabled),
        }

    @property
    def performance_metrics(self) -> MutableMapping[str, Deque[Any]]:
        if self._performance_metrics is None:
            self._performance_metrics = defaultdict(lambda: deque(maxlen=self._get_metric_buffer_size()))
        return self._performance_metrics

    @performance_metrics.setter
    def performance_metrics(self, value: MutableMapping[str, Deque[Any]]) -> None:
        self._performance_metrics = value

    def lazy_property(self, name: str) -> Any:
        ensure_non_empty_string(name, "name", component=self.name)
        with self._lock:
            if name not in self._lazy_components:
                initializer = self._component_initializers.get(name)
                if initializer is None:
                    raise BaseStateError(f"No initializer registered for lazy component: {name}", component=self.name)
                self._lazy_components[name] = initializer()
            return self._lazy_components[name]

    def register_lazy_component(self, name: str, initializer: Callable[[], Any], *, replace: bool = False) -> None:
        ensure_non_empty_string(name, "name", component=self.name)
        ensure_callable(initializer, "initializer", component=self.name)
        with self._lock:
            if name in self._component_initializers and not replace:
                raise BaseStateError(f"Lazy component already registered: {name}", component=self.name)
            self._component_initializers[name] = initializer
            if replace:
                self._lazy_components.pop(name, None)

    def register_default_known_issue_handlers(self) -> None:
        for pattern, handler in DEFAULT_ISSUE_HANDLERS.items():
            self.register_known_issue_handler(pattern, handler, replace=True)

    def register_known_issue_handler(self, issue_pattern_or_id: str, handler_func: Callable[..., Any], *, replace: bool = False) -> None:
        ensure_non_empty_string(issue_pattern_or_id, "issue_pattern_or_id", component=self.name)
        ensure_callable(handler_func, "handler_func", component=self.name)
        with self._lock:
            if issue_pattern_or_id in self._known_issue_handlers and not replace:
                raise BaseStateError(f"Known issue handler already registered: {issue_pattern_or_id}", component=self.name)
            self._known_issue_handlers[issue_pattern_or_id] = handler_func


    def execute(self, input_data: Any) -> Any:
        """Governed entry point: gate -> execute with accurate outcomes and side-effect-safe retries -> Art. 50 marking.

        The gate (audit 4.6) runs before any work. It is a no-op until the Governance Agent installs it; in enforce mode, or when
        ``input_data`` carries an explicit ``governance_context``, a non-permitting decision raises ``GovernanceDenied`` here.
        Marking runs after, outside the retry/recovery machinery, so a marking failure can never cause re-execution.
        """
        if self._runtime_status.lifecycle not in {RuntimeLifecycle.ACTIVE, RuntimeLifecycle.DEGRADED}:
            return self._execute_governed(input_data)  # raises the lifecycle error; nothing is authorised for an inactive agent
        # The authorisation scope stays open for the whole execution: side effects (subprocess, network, file, export) inherit
        # it at the effect boundary instead of being evaluated again, and a revocation mid-run is seen at the next effect.
        # Communication records the request and its outcome (metadata only) when a runtime is installed; otherwise a no-op.
        # The task envelope is checked first and removed; the agent sees only its own request (base/modules/task_envelope.py).
        input_data, envelope = tasks.split_envelope(input_data)
        key = input_data.get("idempotency_key") if isinstance(input_data, Mapping) else None
        with tasks.task_scope(self.name, input_data, envelope, idempotency_key=str(key) if key not in (None, "") else None) as task:
            with observe_execution(self.name, input_data, task=task) as observed:
                with governed_execution(self.name, input_data) as decision:
                    # Every call is authorised; only then may a repeated request receive the earlier outcome.
                    context = input_data.get("governance_context") if isinstance(input_data, Mapping) else None
                    tenant = context.get("tenant_id") if isinstance(context, Mapping) else getattr(context, "tenant_id", None)
                    result = tasks.once(task, input_data, lambda: self._execute_governed(input_data), tenant=str(tenant or ""),
                                        repeatable=bool(getattr(self, "execution_is_idempotent", False)), is_failure=self._is_failure_result)
                    if self._is_failure_result(result):
                        task.state = "failed"
                        observed.failed()
                        return result
                    # Marking and release conditions are enforced inside the scope: the authorisation is still live for them.
                    return gate_after(self.name, input_data, result, decision)

    def _execute_governed(self, input_data: Any) -> Any:
        """Execute with accurate outcomes and side-effect-safe retries."""
        if self._runtime_status.lifecycle not in {
            RuntimeLifecycle.ACTIVE,
            RuntimeLifecycle.DEGRADED,
        }:
            raise BaseStateError(
                "Agent cannot execute outside an active runtime lifecycle.",
                component=self.name,
                details={"lifecycle": self._runtime_status.lifecycle.value},
            )

        execution_id = uuid.uuid4().hex
        started_at = time.time()
        attempts = 0
        last_exception: Optional[BaseException] = None

        # Retry is only safe when the capability itself guarantees
        # idempotency, or guarantees deduplication by idempotency key.
        retry_safe = bool(getattr(self, "execution_is_idempotent", False))

        if (
            isinstance(input_data, Mapping)
            and input_data.get("idempotency_key")
            and getattr(self, "supports_idempotency_keys", False)
        ):
            retry_safe = True

        self.operational_state = "running"
        self._run_optional_runtime_operation(
            "telemetry",
            "metric_store.start_tracking",
            lambda: self.metric_store.start_tracking(
                "execute",
                "performance",
                metadata={
                    "agent": self.name,
                    "execution_id": execution_id,
                },
            ),
        )

        def complete_success(result: Any, *, recovered_by: Optional[str] = None) -> Any:
            # Accounting is outside the capability retry boundary.
            # A telemetry failure must never repeat the operation.
            try:
                self._after_successful_execution(
                    result,
                    attempts,
                    execution_id,
                    recovered_by=recovered_by,
                )
            except Exception as exc:
                self._mark_runtime_degraded(
                    "telemetry",
                    "execute.success_accounting",
                    exc,
                    retryable=False,
                )
                self.logger.warning("[%s] Execution succeeded but accounting failed: %s", self.name, exc)

            self._record_execution(
                started_at,
                "recovered" if recovered_by else "success",
                attempts,
                result=result,
                recovered_by=recovered_by,
                execution_id=execution_id,
            )
            return result

        try:
            for attempt_index in range(self.max_task_retries + 1):
                attempts = attempt_index + 1

                try:
                    tasks.check_task()
                    result = self._execute_once(input_data)

                except Exception as exc:
                    last_exception = exc
                    tasks.check_task()  # cancelled or out of time: no retry, no recovery, no failure of the agent's own

                    if (retry_safe and attempt_index < self.max_task_retries):
                        self._publish_lifecycle_event("retry", {"attempt": attempts, "error": str(exc)})

                        time.sleep(min(self.retry_backoff_seconds * (attempt_index + 1), self.retry_backoff_cap_seconds))
                        continue

                    break

                # A returned failure is not successful execution.
                # When STRICT_SUCCESS_REQUIRED is set, unmarked results
                # ("unknown") are also treated as failures so they trigger
                # the same recovery path.
                classification = self._classify_result(result)
                if classification == "failure" or (classification == "unknown" and self.STRICT_SUCCESS_REQUIRED):
                    if isinstance(result, Mapping):
                        error_message = str(result.get("error", result.get("reason", "Task returned a failure result.")))
                    else:
                        error_message = "Task returned an unsuccessful result."

                    error_info = {
                        "error_type": "ReturnedTaskFailure",
                        "error_message": error_message,
                        "execution_id": execution_id,
                        "attempts": attempts,
                    }

                    self._record_execution(
                        started_at,
                        "failed",
                        attempts,
                        result=result,
                        error_info=error_info,
                        execution_id=execution_id,
                    )
                    self._publish_stats(success=False, attempts=attempts, error=error_info)

                    if isinstance(result, Mapping):
                        return result

                    return {
                        "status": "failed",
                        "reason": error_message,
                        "execution_id": execution_id,
                        "attempts": attempts,
                    }

                return complete_success(result)

            error_info = self._build_error_info(
                last_exception,
                input_data,
                execution_id,
                attempts,
            )

            self._log_error_to_shared_memory(error_info)
            self._check_and_log_similar_errors(error_info)

            # General recovery handlers may retry the original action.
            # Only invoke them if repeated execution is safe.
            if self.enable_known_issue_recovery and retry_safe:
                try:
                    recovered = self.handle_known_issue(input_data, error_info, error=last_exception)
                    if not self._is_failure_result(recovered):
                        return complete_success(recovered, recovered_by="handle_known_issue")
                except Exception as exc:
                    self._mark_runtime_degraded(
                        "recovery",
                        "execute.handle_known_issue",
                        exc,
                        retryable=False,
                    )

            alternative_safe = (retry_safe or bool(getattr(self, "alternative_execute_is_safe_after_failure", False))
                or (type(self).alternative_execute is BaseAgent.alternative_execute))
            # Explicitly overridden domain alternatives remain valid.
            # The default BaseAgent alternative is diagnostic only.
            if self.enable_alternative_execute and alternative_safe:
                try:
                    alternative_result = self.alternative_execute(input_data, original_error=last_exception)
                    if not self._is_failure_result(alternative_result):
                        return complete_success(alternative_result, recovered_by="alternative_execute")

                except Exception as exc:
                    self._mark_runtime_degraded(
                        "recovery",
                        "execute.alternative_execute",
                        exc,
                        retryable=False,
                    )

            failure = {
                "status": "failed",
                "error": error_info["error_message"],
                "error_type": error_info["error_type"],
                "reason": "Execution failed and no valid recovery completed the task.",
                "execution_id": execution_id,
                "attempts": attempts,
            }

            self._record_execution(
                started_at,
                "failed",
                attempts,
                result=failure,
                error_info=error_info,
                execution_id=execution_id,
            )
            self._publish_stats(success=False, attempts=attempts, error=error_info)

            return failure

        finally:
            self._run_optional_runtime_operation(
                "telemetry",
                "metric_store.stop_tracking",
                lambda: self.metric_store.stop_tracking("execute", "performance"),
            )
            self.operational_state = "idle"

    def _execute_once(self, input_data: Any) -> Any:
        return self.perform_task(task_for_agent(self, input_data))

    def _after_successful_execution(self, result: Any, attempts: int, execution_id: str, *, recovered_by: Optional[str] = None) -> None:
        metrics = self.extract_performance_metrics(result)
        if metrics:
            self.evaluate_performance(metrics)
        self._publish_stats(success=True, attempts=attempts, result=result, recovered_by=recovered_by, execution_id=execution_id)

    def _record_execution(
        self,
        started_at: float,
        status: str,
        attempts: int,
        *,
        result: Any = None,
        error_info: Optional[Mapping[str, Any]] = None,
        recovered_by: Optional[str] = None,
        execution_id: str,
    ) -> None:
        finished_at = time.time()
        record = ExecutionRecord(
            execution_id=execution_id,
            agent_name=self.name,
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=int((finished_at - started_at) * 1000),
            status=status,
            attempts=attempts,
            recovered_by=recovered_by,
            error_type=str(error_info.get("error_type")) if error_info else None,
            error_message=str(error_info.get("error_message")) if error_info else None,
            result_preview=self._preview(result) if result is not None else None,
        ).to_dict()
        self.last_execution = record
        self.execution_history.append(record)
        self._publish_lifecycle_event("execution_recorded", record)

    def _build_error_info(self, error: Optional[BaseException], task_data: Any, execution_id: str, attempts: int) -> Dict[str, Any]:
        if error is None:
            error = BaseRuntimeError("Task failed without an exception object.", component=self.name)
        return {
            "timestamp": time.time(),
            "agent_name": self.name,
            "execution_id": execution_id,
            "attempts": attempts,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": "".join(traceback.format_exception(type(error), error, error.__traceback__)),
            "task_preview": self._preview(task_data),
        }

    def _log_error_to_shared_memory(self, error_entry: Mapping[str, Any]) -> None:
        if not self.enable_shared_memory_audit:
            return
        error_key = f"{self.shared_memory_error_key_prefix}:{self.name}"

        def persist_error() -> None:
            errors = self.shared_memory.get(error_key) or []
            errors.append(dict(error_entry))
            self.shared_memory.set(error_key, errors[-self.max_error_log_size:])

        self._run_optional_runtime_operation("persistence", "shared_memory.error_audit", persist_error)

    def _check_and_log_similar_errors(self, new_error_info: Mapping[str, Any]) -> bool:
        if not self.enable_shared_memory_audit:
            return False
        error_key = f"{self.shared_memory_error_key_prefix}:{self.name}"
        marker = object()
        history = self._run_optional_runtime_operation(
            "persistence",
            "shared_memory.error_history",
            lambda: self.shared_memory.get(error_key) or [],
            default=marker,
        )
        if history is marker:
            return False
        new_type = str(new_error_info.get("error_type", ""))
        new_message = str(new_error_info.get("error_message", ""))
        new_timestamp = float(new_error_info.get("timestamp", 0.0) or 0.0)
        for previous in reversed(history):
            if float(previous.get("timestamp", 0.0) or 0.0) >= new_timestamp:
                continue
            if str(previous.get("error_type", "")) != new_type:
                continue
            similarity = difflib.SequenceMatcher(None, new_message, str(previous.get("error_message", ""))).ratio()
            if similarity >= self.error_similarity_threshold:
                self.logger.warning("[%s] Similar %s detected with %.2f similarity.", self.name, new_type, similarity)
                return True
        return False

    def handle_known_issue(self, task_data: Any, error_info: Mapping[str, Any], *, error: Optional[BaseException] = None) -> Any:
        """Recover through the production IssueHandler first, then local handlers."""
        try:
            outcome = self.issue_handler.handle_issue(self, task_data, error=error, error_info=error_info)
            if isinstance(outcome, Mapping) and outcome.get("recovered"):
                return outcome.get("result", outcome)
        except Exception as exc:
            self.logger.warning("[%s] IssueHandler failed; checking local handlers: %s", self.name, exc)

        error_message_lower = str(error_info.get("error_message", "")).lower()
        error_type_lower = str(error_info.get("error_type", "")).lower()
        for pattern, handler_func in self._known_issue_handlers.items():
            pattern_lower = pattern.lower()
            if pattern_lower in error_message_lower or pattern_lower == error_type_lower:
                try:
                    return handler_func(self, task_data, dict(error_info), self.issue_handler)
                except TypeError:
                    return handler_func(self, task_data, dict(error_info))
                except Exception as exc:
                    return {"status": "failed", "reason": f"Handler for {pattern} failed: {exc}", "error": str(exc)}
        return {"status": "failed", "reason": "No applicable known issue handler recovered the task."}


    @classmethod
    def _is_truthy_error_value(cls, value: Any) -> bool:
        return cls.FAILURE_TAXONOMY.is_truthy_error_value(value)

    @classmethod
    def _is_failure_result(cls, value: Any) -> bool:
        return cls.FAILURE_TAXONOMY.is_failure_result(
            value, error_predicate=cls._is_truthy_error_value, nested_predicate=cls._is_failure_result
        )

    @classmethod
    def _is_success_result(cls, value: Any) -> bool:
        """Positive success detection driven by ``cls.SUCCESS_TAXONOMY``.

        Success requires an affirmative signal that is not suppressed by any
        failure signal. Failure precedence is enforced here, not inside the
        taxonomy, so the taxonomy stays a pure vocabulary.

        Relationship to ``_is_failure_result``:
        - Returns ``False`` for anything ``_is_failure_result`` returns ``True`` for.
        - Returns ``False`` for anything that carries no affirmative marker
          (raw strings without a success prefix, empty mappings, ``None``).
        - Returns ``True`` only when at least one affirmative signal fires and
          no blocking signal fires.
        """
        taxonomy = cls.SUCCESS_TAXONOMY
        failure_taxonomy = cls.FAILURE_TAXONOMY

        # 1. None is never success.
        if value is None:
            return False

        # 2. Explicit boolean.
        if isinstance(value, bool):
            return value is True

        # 3. String result.
        if isinstance(value, str):
            text = value.strip().lower()
            if not text:
                return False
            if any(text.startswith(p) for p in failure_taxonomy.failure_string_prefixes):
                return False
            return any(text.startswith(p) for p in taxonomy.success_string_prefixes)

        # 4. Mapping result.
        if isinstance(value, Mapping):
            # ---- Blockers: any failure signal defeats success.
            if failure_taxonomy.is_failure_status(value.get("status")):
                return False
            for alt_key in ("state", "result_status", "outcome", "phase"):
                if failure_taxonomy.is_failure_status(value.get(alt_key)):
                    return False
            for key in failure_taxonomy.failure_flag_keys:
                if value.get(key) is True:
                    return False
            for key in failure_taxonomy.error_carrier_keys:
                if key in value and cls._is_truthy_error_value(value.get(key)):
                    return False
            for key in failure_taxonomy.success_flag_keys:
                if key in value and value.get(key) is False:
                    return False
            for code_key in failure_taxonomy.http_status_keys:
                code = value.get(code_key)
                if isinstance(code, (int, float)) and not isinstance(code, bool) and code >= 400:
                    return False

            # ---- Positive signals.
            if taxonomy.is_success_status(value.get("status")):
                return True
            for alt_key in ("state", "result_status", "outcome", "phase"):
                if taxonomy.is_success_status(value.get(alt_key)):
                    return True
            for key in taxonomy.success_flag_keys:
                if value.get(key) is True:
                    return True
            for key in taxonomy.failure_flag_keys:
                if key in value and value.get(key) is False:
                    return True
            for code_key in taxonomy.http_status_keys:
                code = value.get(code_key)
                if isinstance(code, (int, float)) and not isinstance(code, bool) and 200 <= code < 400:
                    return True

            # ---- Recursive nested result.
            nested = value.get("result")
            if (isinstance(nested, (Mapping, str)) and nested is not value and cls._is_success_result(nested)):
                return True

            return False

        # 5. Sequence result (opt-in per taxonomy).
        if (isinstance(value, (list, tuple)) and taxonomy.treat_sequence_successes_as_success):
            return bool(value) and all(cls._is_success_result(item) for item in value)

        return False

    @classmethod
    def _classify_result(cls, value: Any) -> str:
        """Return ``"failure"``, ``"success"``, or ``"unknown"``.

        Failure takes precedence over success when both taxonomies match,
        so mixed signals are treated conservatively. ``"unknown"`` covers
        payloads that carry no affirmative marker at all — e.g. raw strings
        without a prefix, empty mappings, or arbitrary non-string objects.
        """
        if cls._is_failure_result(value):
            return "failure"
        if cls._is_success_result(value):
            return "success"
        return "unknown"

    def alternative_execute(self, task_data: Any, original_error: Optional[BaseException] = None) -> Any:
        """Attempt a legitimate plan recovery, otherwise fail explicitly."""
        retry_safe = bool(getattr(self, "execution_is_idempotent", False))
        if (
            isinstance(task_data, Mapping)
            and task_data.get("idempotency_key")
            and getattr(self, "supports_idempotency_keys", False)
        ):
            retry_safe = True
        replan = getattr(self, "replan", None)
        if (
            retry_safe
            and callable(replan)
            and self.current_goal
        ):
            try:
                new_plan = replan(self.current_goal)
                if isinstance(new_plan, Iterable) and new_plan:
                    result = self.execute_plan(new_plan, goal=self.current_goal)
                    if not self._is_failure_result(result):
                        return result

            except Exception as exc:
                self.logger.warning("[%s] Plan-based recovery failed: %s", self.name, exc)

        sanitized_input = self.sanitize_input(task_data)
        guidance = self.apply_rule_based_processing(sanitized_input)

        return {
            "status": "failed",
            "reason": (
                "No verified alternative execution "
                "completed the requested operation."
            ),
            "guidance": guidance,
            "original_error": (
                str(original_error)
                if original_error is not None
                else None
            ),
        }

    def sanitize_input(self, task_data: Any) -> str:
        if isinstance(task_data, str):
            return task_data.strip().replace("\n", " ").replace("\r", "")[:500]
        if isinstance(task_data, Mapping):
            for key in self.DEFAULT_CONTENT_KEYS:
                value = task_data.get(key)
                if isinstance(value, str):
                    return value.strip()[:500]
            simple_payload = {str(k): v for k, v in task_data.items() if isinstance(v, (str, int, float, bool))}
            return json.dumps(simple_payload, default=str)[:500]
        return str(task_data)[:500]

    def apply_rule_based_processing(self, sanitized_input: str) -> Optional[str]:
        patterns = {
            r"connection (timeout|refused)|network": "Network unavailable or unstable. Retry later or switch to an offline-safe path.",
            r"invalid (format|input)|validation": "Input validation failed. Check required fields and value types.",
            r"out of memory|resource exhausted|memory": "Resource constraints detected. Reduce batch size, payload size, or model footprint.",
            r"authentication failed|unauthorized|forbidden": "Authentication or authorization failed. Refresh credentials and permissions.",
        }
        for pattern, response in patterns.items():
            if re.search(pattern, sanitized_input, re.IGNORECASE):
                return f"[Fallback] {response}"
        grammar = getattr(self, "grammar", None)
        if callable(getattr(grammar, "compose_sentence", None)):
            with contextlib.suppress(Exception):
                assert grammar is not None
                return f"[Grammar Response] {grammar.compose_sentence({'input': sanitized_input[:100], 'error': 'unknown'})}"
        return None

    def echo_strategy(self, sanitized_input: str, *, original_error: Optional[BaseException] = None) -> str:
        if sanitized_input:
            return f"[Fallback] Processed input: {sanitized_input}"
        reason = str(original_error) if original_error else "no processable input"
        return f"[Fallback failure] Unable to process request through alternative methods: {reason}"


    @staticmethod
    def _capability_call_arguments(fn: Callable[..., Any], task_data: Any, context: Any = None) -> tuple[tuple[Any, ...], Dict[str, Any]]:
        """Resolve and validate arguments without invoking the capability."""
        signature = inspect.signature(fn)
        params = list(signature.parameters.values())

        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
            args = (task_data, context)
            signature.bind(*args)
            return args, {}

        positional: List[Any] = []
        kwargs: Dict[str, Any] = {}
        accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        payload_names = {
            "task_data", "data", "input_data",
            "state", "task", "query", "payload",
        }
        context_names = {"context", "ctx"}

        for param in params:
            if param.kind in {
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            }:
                if param.name in payload_names:
                    positional.append(task_data)
                elif param.name in context_names:
                    positional.append(context)

            elif param.kind == inspect.Parameter.KEYWORD_ONLY:
                if param.name in payload_names:
                    kwargs[param.name] = task_data
                elif param.name in context_names:
                    kwargs[param.name] = context

        if not positional and not kwargs:
            if accepts_varkw:
                kwargs = {
                    "task_data": task_data,
                    "context": context,
                }
            else:
                positional = [task_data]

        signature.bind(*positional, **kwargs)

        return tuple(positional), kwargs

    def _invoke_capability(self, fn: Callable[..., Any], task_data: Any, context: Any = None) -> Any:
        args, kwargs = self._capability_call_arguments(fn, task_data, context)
        return fn(*args, **kwargs)


    #: Operation names the default dispatcher understands. Agents with named operations override ``perform_task``.
    _DISPATCH_OPERATIONS: ClassVar[Mapping[str, str]] = {
        "predict": "predict",
        "inference": "predict",
        "infer": "predict",
        "get_action": "get_action",
        "action": "get_action",
        "act": "act",
    }

    def _require_request_mapping(self, task_data: Any, fields: Iterable[str], *, operation: str = "perform_task") -> Mapping[str, Any]:
        """Return ``task_data`` when it is a mapping using at least one field this agent understands, else raise.

        Costly or state-changing defaults (training, evaluation) must never be triggered by a malformed or misrouted request.
        """
        accepted = frozenset(fields)
        if not isinstance(task_data, Mapping):
            raise BaseValidationError(f"{self.name} expects a mapping request, got {type(task_data).__name__}.",
                                      component=self.name, operation=operation)
        if accepted.isdisjoint(task_data):
            raise BaseValidationError(f"{self.name} request uses none of its supported fields.", component=self.name,
                                      operation=operation, details={"supported": sorted(accepted)})
        return task_data

    def perform_task(self, task_data: Any) -> Any:
        context = None
        operation = None
        payload = task_data

        if isinstance(task_data, Mapping):
            context = task_data.get("context")
            operation = task_data.get("operation")
            payload = task_data.get(
                "task_data",
                task_data.get(
                    "input_data",
                    task_data.get(
                        "payload",
                        task_data,
                    ),
                ),
            )

        dispatch_order = list(self.DEFAULT_CAPABILITY_ORDER)

        if operation:
            preferred = self._DISPATCH_OPERATIONS.get(str(operation).strip().lower())
            if preferred is None:
                # Falling back to predict() here would answer a request the agent does not support as if it had been done.
                raise BaseValidationError(
                    f"{self.name} does not support operation {str(operation)[:80]!r}.",
                    component=self.name,
                    operation="perform_task",
                    details={"supported": sorted(self._DISPATCH_OPERATIONS)},
                )

            if preferred:
                dispatch_order = [
                    preferred,
                    *[
                        name
                        for name in dispatch_order
                        if name != preferred
                    ],
                ]

        errors: List[str] = []

        for method_name in dispatch_order:
            capability = getattr(
                self,
                method_name,
                None,
            )

            if not callable(capability):
                continue

            try:
                args, kwargs = self._capability_call_arguments(capability, payload, context)
            except (TypeError, ValueError) as exc:
                errors.append(f"{method_name}: {exc}")
                continue

            # Invocation is intentionally outside the argument
            # compatibility exception handler.
            # A TypeError raised inside the capability is not
            # interpreted as a signature mismatch.
            return capability(*args, **kwargs)

        details = ("; ".join(errors) if errors else "No compatible capability methods found.")

        raise NotImplementedError(f"{self.name} cannot execute task. {details}")

    def execute_plan(self, plan: Iterable[Any], goal: Any = None) -> Dict[str, Any]:
        if isinstance(plan, (str, bytes)) or not hasattr(plan, "__iter__"):
            return {"status": "error", "reason": "Plan must be an iterable sequence of steps."}
        steps = list(plan)
        if not steps:
            return {"status": "error", "reason": "Plan is empty."}
        if not self.validate_plan(steps):
            return {"status": "error", "reason": "Plan validation failed."}

        results: List[Any] = []
        context: Dict[str, Any] = {}
        for index, step in enumerate(steps):
            step_name = step.get("name", f"step_{index + 1}") if isinstance(step, Mapping) else f"step_{index + 1}"
            try:
                result = self.execute_step(step, context)
                results.append(result)
                if isinstance(result, Mapping):
                    context.update(dict(result.get("context", {})))
                if goal is not None and self.check_goal_achieved(context, goal):
                    return self.compile_results(results, True, reason="goal_achieved")
            except Exception as exc:
                results.append({"step": step_name, "status": "error", "error": str(exc)})
                if not self.recover_step(step, context):
                    return self.compile_results(results, False, reason=f"step_failed:{step_name}")
        return self.compile_results(results, True)

    def validate_plan(self, plan: Sequence[Any]) -> bool:
        for step in plan:
            if isinstance(step, Mapping) and "handler" in step and not str(step.get("handler", "")).strip():
                return False
        return True

    def execute_step(self, step: Any, context: MutableMapping[str, Any]) -> Any:
        if callable(step):
            return step(context)
        if isinstance(step, Mapping):
            handler_name = step.get("handler")
            if handler_name:
                handler = getattr(self, str(handler_name), None)
                if not callable(handler):
                    raise AttributeError(f"Missing step handler: {handler_name}")
                return handler(step.get("params", {}), context)
            if "module" in step and "action" in step:
                return self.call_external(str(step["module"]), str(step["action"]), dict(step.get("params", {})))
        if isinstance(step, str):
            return self.process_command(step, context)
        raise BaseValidationError(f"Unsupported step type: {type(step).__name__}", component=self.name)

    def recover_step(self, step: Any, step_context: MutableMapping[str, Any]) -> bool:
        if isinstance(step, Mapping) and step.get("recovery_handler"):
            handler = getattr(self, str(step["recovery_handler"]), None)
            if callable(handler):
                with contextlib.suppress(Exception):
                    return bool(handler(step, step_context))
        with contextlib.suppress(Exception):
            self.execute_step(step, step_context)
            return True
        return False

    def check_goal_achieved(self, step_context: Mapping[str, Any], goal: Any) -> bool:
        if isinstance(goal, Mapping):
            return all(step_context.get(key) == value for key, value in goal.items())
        return step_context.get("result") == goal

    @staticmethod
    def compile_results(results: Sequence[Any], success: bool, *, reason: Optional[str] = None) -> Dict[str, Any]:
        successful_steps = sum(1 for item in results if not (isinstance(item, Mapping) and item.get("status") == "error"))
        return {
            "status": "success" if success else "partial_success",
            "reason": reason,
            "steps_executed": len(results),
            "success_rate": successful_steps / len(results) if results else 0.0,
            "results": list(results),
            "timestamp": time.time(),
        }

    def call_external(self, module: str, action: str, params: Mapping[str, Any]) -> Any:
        factory = self.agent_factory
        if factory is None:
            raise BaseStateError("agent_factory is required for external calls.", component=self.name)
        if hasattr(factory, "create") and callable(factory.create):
            module_agent = factory.create(module, self.shared_memory)
        elif callable(factory):
            module_agent = factory(module, self.shared_memory)
        else:
            raise BaseStateError("agent_factory must be callable or expose create().", component=self.name)
        # Governed delegation (audit 4.6): only public, class-defined, authorised actions.
        action_method = check_delegable(module_agent, target_name=str(module), action=action, caller=self.name)
        if action == "execute" and isinstance(module_agent, BaseAgent):
            return action_method(**dict(params))  # execute() passes the gate itself
        # Any other action would run outside a governed scope: same gate and release conditions as the Orchestrator applies.
        name = factory.normalize_agent_type(module) if hasattr(factory, "normalize_agent_type") else str(module)
        arguments = dict(params)
        governed_input = arguments["task_data"] if len(arguments) == 1 and "task_data" in arguments else arguments
        with governed_execution(name, governed_input) as decision:
            call = {"task_data": task_for_agent(module_agent, governed_input)} if governed_input is not arguments else task_for_agent(module_agent, arguments)
            return gate_after(name, governed_input, action_method(**call), decision)

    def process_command(self, command: str, context: MutableMapping[str, Any]) -> Dict[str, Any]:
        parts = command.split(" ", 1)
        cmd_type = parts[0].lower()
        payload = parts[1] if len(parts) > 1 else ""
        if cmd_type == "log":
            self.logger.info("[Command] %s", payload)
            return {"status": "logged", "message": payload}
        if cmd_type == "set":
            key, value = payload.split(" ", 1)
            context[key] = value
            return {"status": "set", "key": key, "value": value, "context": dict(context)}
        if cmd_type == "get":
            return {"status": "retrieved", "key": payload, "value": context.get(payload, "NOT_FOUND")}
        if cmd_type == "incr":
            tokens = payload.split(" ")
            key = tokens[0]
            increment = float(tokens[1]) if len(tokens) > 1 else 1.0
            context[key] = float(context.get(key, 0.0)) + increment
            return {"status": "incremented", "key": key, "value": context[key], "context": dict(context)}
        raise BaseValidationError(f"Unknown command: {cmd_type}", component="process_command")

    def extract_performance_metrics(self, result: Any) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        if isinstance(result, Mapping):
            for key in ("accuracy", "precision", "recall", "f1_score", "latency_ms", "throughput", "loss", "risk_score"):
                value = result.get(key)
                if isinstance(value, (int, float)):
                    metrics[key] = float(value)
        return metrics

    def evaluate_performance(self, metrics: Mapping[str, Any]) -> None:
        if not metrics:
            return
        for key, value in metrics.items():
            if not isinstance(value, (int, float)):
                continue
            history = self.performance_metrics
            if str(key) not in history and not isinstance(history, defaultdict):  # an agent may keep its own plain mapping
                history[str(key)] = deque(maxlen=self._get_metric_buffer_size())
            history[str(key)].append(float(value))
            self._run_optional_runtime_operation(
                "telemetry",
                "metric_store.record_value",
                lambda metric_key=str(key), metric_value=float(value): self.metric_store.record_value(
                    metric_key,
                    metric_value,
                    category="performance",
                ),
            )
        self.log_evaluation_result(dict(metrics))
        for metric_key, current_value in metrics.items():
            threshold_info = self.retraining_thresholds.get(metric_key)
            if threshold_info is None or not isinstance(current_value, (int, float)):
                continue
            threshold_value = threshold_info.get("value") if isinstance(threshold_info, Mapping) else threshold_info
            condition = threshold_info.get("condition", "less_than") if isinstance(threshold_info, Mapping) else "less_than"
            if isinstance(threshold_value, (int, float)):
                if (condition == "less_than" and current_value < threshold_value) or (condition == "greater_than" and current_value > threshold_value):
                    self.flag_for_retraining(reason=f"{metric_key}:{current_value}:{condition}:{threshold_value}")

    def flag_for_retraining(self, *, reason: Optional[str] = None) -> None:
        key = f"{self.retraining_flag_key_prefix}:{self.name}"
        self.shared_memory.set(key, {"flagged": True, "reason": reason, "timestamp": time.time()})

    def log_evaluation_result(self, metrics: Mapping[str, Any]) -> None:
        log_entry = {"timestamp": time.time(), "agent_name": self.name, "metrics": dict(metrics)}
        path = Path(self.evaluation_log_dir) / f"{self.name}_eval.jsonl"

        def persist_evaluation() -> None:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(log_entry, default=str) + "\n")
            self._mark_runtime_recovered("persistence", "evaluation_log.initialize")

        self._run_optional_runtime_operation("persistence", "evaluation_log.write", persist_evaluation)

    def _publish_stats(self, *, success: bool, attempts: int, result: Any = None, error: Any = None, recovered_by: Optional[str] = None, execution_id: Optional[str] = None) -> None:
        if not self.enable_shared_memory_audit:
            return
        payload = {
            "last_run": time.time(),
            "success": success,
            "attempts": attempts,
            "recovered_by": recovered_by,
            "execution_id": execution_id,
            "result_summary": self._preview(result) if result is not None else None,
            "error": error,
        }
        self._run_optional_runtime_operation(
            "telemetry",
            "shared_memory.publish_stats",
            lambda: self.shared_memory.set(f"{self.shared_memory_stats_key_prefix}:{self.name}", payload),
        )

    def _publish_lifecycle_event(self, event_type: str, payload: Mapping[str, Any]) -> None:
        if not self.enable_shared_memory_audit:
            return
        key = f"{self.shared_memory_event_key_prefix}:{self.name}"
        event = {"event_type": event_type, "timestamp": time.time(), "payload": dict(payload)}

        def publish_event() -> None:
            if callable(getattr(type(self.shared_memory), "append_event", None)):
                self.shared_memory.append_event(key, event, limit=self.execution_history_limit)
                return
            events = self.shared_memory.get(key) or []
            events.append(event)
            self.shared_memory.set(key, events[-self.execution_history_limit:])

        self._run_optional_runtime_operation("telemetry", "shared_memory.publish_lifecycle", publish_event)

    def _warm_start_if_available(self) -> bool:
        warm_start_key = f"{self.warm_start_key_prefix}:{self.name}"
        cached_state = self.shared_memory.get(warm_start_key)
        if not isinstance(cached_state, Mapping):
            return False
        expected = set(getattr(self, "warm_start_attributes", []))
        loaded = 0
        for attr_name, attr_value in cached_state.items():
            if attr_name in expected and hasattr(self, attr_name) and not callable(getattr(self, attr_name)):
                setattr(self, attr_name, attr_value)
                loaded += 1
        return loaded > 0

    def broadcast(self, key: str, value: Any) -> None:
        self.shared_memory.set(key, value)

    @property
    def communication(self) -> Any:
        """This agent's protected endpoint, or None until a CommunicationRuntime is installed."""
        runtime = installed_communication()
        if runtime is None:
            return None
        return runtime.endpoint(safe_identifier(self.name))

    def send_message(self, recipient: str, kind: str, payload: Dict[str, Any], **fields: Any) -> str:
        """Send through the protected channel. Fails closed when no channel is installed."""
        endpoint = self.communication
        if endpoint is None:
            raise BaseStateError("No communication runtime is installed.", component=self.name)
        return endpoint.send(recipient, kind, payload, **fields)

    def is_similar(self, task_data_1: Any, task_data_2: Any) -> bool:
        if type(task_data_1) is not type(task_data_2):
            return False
        if isinstance(task_data_1, str):
            s1, s2 = task_data_1.strip().lower(), task_data_2.strip().lower()
            return difflib.SequenceMatcher(None, s1, s2).ratio() >= self.task_similarity_str_threshold
        if isinstance(task_data_1, Mapping):
            keys1, keys2 = set(task_data_1.keys()), set(task_data_2.keys())
            if not keys1 and not keys2:
                return True
            key_union = len(keys1 | keys2)
            key_similarity = len(keys1 & keys2) / key_union if key_union else 0.0
            if key_similarity < self.jaccard_threshold:
                return False
            shared_keys = keys1 & keys2
            if not shared_keys:
                return key_similarity >= self.jaccard_min_for_no_shared
            value_similarity = sum(1.0 if self.is_similar(task_data_1[key], task_data_2[key]) else 0.0 for key in shared_keys) / len(shared_keys)
            return key_similarity >= self.final_key_threshold and value_similarity >= self.final_value_threshold
        if isinstance(task_data_1, (list, tuple)):
            if len(task_data_1) != len(task_data_2):
                return False
            if not task_data_1:
                return True
            score = sum(1.0 if self.is_similar(a, b) else 0.0 for a, b in zip(task_data_1, task_data_2)) / len(task_data_1)
            return score >= self.task_similarity_seq_elem_threshold
        return task_data_1 == task_data_2

    def create_lightweight_network(self, input_dim: int = 10, output_dim: int = 2) -> Any:
        if not _ensure_torch_imported():
            raise BaseInitializationError("torch is unavailable for create_lightweight_network.", component=self.name, cause=TORCH_IMPORT_ERROR)

        class PolicyNet(nn.Module):  # type: ignore[union-attr]
            def __init__(self, input_dim: int, output_dim: int) -> None:
                super().__init__()
                self.input_dim = input_dim
                self.output_dim = output_dim
                assert nn is not None
                assert torch is not None
                self.weights = nn.Parameter(torch.randn(input_dim, output_dim) * torch.sqrt(torch.tensor(1.0 / input_dim)))
                self.bias = nn.Parameter(torch.zeros(output_dim))

            def predict(self, state: Any) -> int:
                assert torch is not None
                state_vec = torch.tensor(state, dtype=torch.float32).flatten()
                if state_vec.shape[0] != self.input_dim:
                    raise ValueError(f"Input dimension {state_vec.shape[0]} does not match {self.input_dim}.")
                logits = torch.matmul(state_vec, self.weights) + self.bias
                return int(torch.argmax(logits).item())

        return PolicyNet(input_dim, output_dim)

    def update_projection(self, reward_scores: Sequence[float], lr: float) -> Optional[Dict[str, Any]]:
        if not _ensure_torch_imported():
            return {"status": "skipped", "reason": "torch_unavailable", "error": str(TORCH_IMPORT_ERROR)}
        projection = getattr(self, "projection", None)
        assert torch is not None
        if projection is None or not isinstance(projection, torch.Tensor):
            return {"status": "skipped", "reason": "projection_tensor_missing"}
        rewards = torch.tensor(list(reward_scores), dtype=torch.float32, device=projection.device)
        mean_reward = rewards.mean() if rewards.numel() else torch.tensor(0.0, device=projection.device)
        with torch.no_grad():
            projection.data += float(lr) * torch.sign(projection.data) * mean_reward
        return {"status": "updated", "mean_reward": float(mean_reward.item())}

    @staticmethod
    def _preview(value: Any, limit: int = 300) -> str:
        try:
            text = json.dumps(value, default=str)
        except Exception:
            text = repr(value)
        return text[:limit]


class RetrainingManager:
    """Checks shared-memory retraining flags and invokes an agent retrain hook."""

    def __init__(self, agent: BaseAgent, shared_memory: Any) -> None:
        self.agent = agent
        self.shared_memory = shared_memory
        self.logger = get_logger(f"RetrainingManager[{agent.name}]")

    def check_and_trigger_retraining(self) -> bool:
        key = f"{self.agent.retraining_flag_key_prefix}:{self.agent.name}"
        flag = self.shared_memory.get(key)
        is_flagged = bool(flag.get("flagged")) if isinstance(flag, Mapping) else bool(flag)
        if not is_flagged:
            return False
        retrain = getattr(self.agent, "retrain", None)
        if callable(retrain):
            retrain()
            self.shared_memory.set(key, {"flagged": False, "timestamp": time.time(), "reason": "completed"})
            return True
        self.shared_memory.set(key, {"flagged": False, "timestamp": time.time(), "reason": "missing_retrain_hook"})
        return False


class ResourceMonitor:
    """Small resource monitor used by generic plan execution."""

    def __init__(self, warning_threshold: float = 0.70, critical_threshold: float = 0.90) -> None:
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

    def is_critical(self) -> bool:
        return False


if __name__ == "__main__":
    print("\n=== Running Base agent ===\n")
    printer.status("TEST", " Base agent initialized", "info")
    from .agent_factory import AgentFactory

    class SmokeAgent(BaseAgent):
        def predict(self, state: Any, context: Any = None) -> Dict[str, Any]:
            return {"status": "success", "prediction": state, "accuracy": 1.0, "context": {"seen": True}}

        def custom_step(self, params: Mapping[str, Any], context: MutableMapping[str, Any]) -> Dict[str, Any]:
            context["custom"] = params.get("value", "done")
            return {"status": "success", "context": dict(context)}

    shared_memory = SharedMemory()
    agent_factory = AgentFactory()
    agent = SmokeAgent(shared_memory=shared_memory, agent_factory=agent_factory, config={"max_task_retries": 0})

    result = agent.execute({"operation": "predict", "input_data": {"hello": "world"}, "context": {"source": "smoke"}})
    assert result["status"] == "success", result

    plan_result = agent.execute_plan([
        "set counter 1",
        "incr counter 2",
        {"name": "custom", "handler": "custom_step", "params": {"value": "ok"}},
    ])
    assert plan_result["status"] == "success", plan_result

    similarity = agent.is_similar({"a": "hello world"}, {"a": "hello world!"})
    assert similarity is True

    stats = shared_memory.get("agent_stats:SmokeAgent")
    assert stats and stats["success"] is True

    printer.status("TEST", " Base agent execute/plan/similarity/shared-memory checks passed", "success")
    print("\n=== Test ran successfully ===\n")

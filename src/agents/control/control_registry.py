"""Known controller strategies and versioned, tenant-scoped plant definitions.

Storage and locking reuse ``optimization.registries.base_registry.RegistryStore``.  Strategies are a
fixed code table: configuration and requests select a name, never a module, class or callable.
"""
from __future__ import annotations

__version__ = "2.4.0"

from dataclasses import replace
from threading import RLock
from typing import Any

from .control_types import ControlSettings, SystemDefinition
from .modules.pid_controller import PIDController
from .modules.predictive_controller import MPCController
from .modules.robust_controller import RobustMPCController
from .modules.state_space_controller import LQRController
from .utils.control_errors import ControlBudgetError, ControlValidationError
from .utils.control_helpers import identifier, integer, one_of

_STRATEGIES = {cls.kind: cls for cls in (PIDController, LQRController, MPCController, RobustMPCController)}


class ControlRegistry:
    def __init__(self, settings: ControlSettings) -> None:
        from ..optimization.registries.base_registry import RegistryStore

        self.settings = settings
        self._strategies = RegistryStore()
        for name, strategy in _STRATEGIES.items():
            self._strategies.register(name, strategy)
        self._systems = RegistryStore()                     # "tenant/system" -> tuple of definitions, oldest first
        self._lock = RLock()

    @property
    def strategies(self) -> tuple[str, ...]:
        return self._strategies.names()

    def build_controller(self, system: SystemDefinition, spec: Any, envelope: Any) -> Any:
        if not isinstance(spec, dict) or "type" not in spec:
            raise ControlValidationError("controller must be an object naming a type", context={"field": "controller.type"})
        kind = one_of(spec["type"], self.strategies, "controller.type")
        params = {key: value for key, value in spec.items() if key != "type"}
        return self._strategies.get(kind)(system, params, self.settings, envelope=envelope)

    @staticmethod
    def _key(tenant_id: str, system_id: str) -> str:
        return f"{identifier(tenant_id, 'tenant_id')}/{identifier(system_id, 'system_id')}"

    def register_system(self, tenant_id: str, definition: SystemDefinition) -> SystemDefinition:
        """Identical content returns the existing version; changed content creates the next one."""
        key = self._key(tenant_id, definition.system_id)
        with self._lock:
            versions = self._systems.get(key) if self._systems.contains(key) else ()
            for existing in versions:
                if existing.content_digest == definition.content_digest:
                    return existing
            if not versions and len(self._systems) >= self.settings.limits["max_systems"]:
                raise ControlBudgetError("System registry is full")
            stored = replace(definition, version=(versions[-1].version + 1) if versions else 1)
            kept = (versions + (stored,))[-self.settings.limits["max_system_versions"]:]
            self._systems.register(key, kept, replace=True)
            return stored

    def get_system(self, tenant_id: str, system_id: str, version: int | None = None) -> SystemDefinition:
        key = self._key(tenant_id, system_id)
        with self._lock:
            if not self._systems.contains(key):
                raise ControlValidationError("Unknown system", context={"system_id": system_id})
            versions = self._systems.get(key)
        if version is None:
            return versions[-1]
        wanted = integer(version, "system_version", 1, 2**31 - 1)
        for definition in versions:
            if definition.version == wanted:
                return definition
        raise ControlValidationError("Unknown system version", context={"system_id": system_id, "version": wanted})


__all__ = ["ControlRegistry"]

"""One deployment posture for every governance enforcement point (GOV-030).

Three settings used to decide independently whether a refusal had any effect: ``agent_gate.mode``,
``enforce_capability_registry`` and ``require_for_agent_creation``. A deployment could enforce one and merely record the
others. ``enforcement_profile`` is the single switch above them:

``observation``  The explicit, audited recording posture. Decisions are recorded and only severe, established violations are
                 blocked (see ``agent_gate.SEVERE``); the individual settings keep their meaning.
``production``   Every enforcement point fails closed. Weaker individual settings are overridden and reported. An agent is only
                 created while governance is running and ready, and a call, delegation or side effect in a process where no
                 enforcement point is installed is refused instead of passing through.

The environment variable ``SLAI_GOVERNANCE_PROFILE`` can only make the posture stricter: ``production`` there wins over the
configuration, ``observation`` there never relaxes it. A value that is not recognised (a typing error such as ``prod``) means
``production``, because an operator who set it did not ask for recording only. The first resolution to ``production`` holds for the
rest of the process.

Trust model: this protects against omission, misconfiguration and unavailable components. Code that already runs inside the
process with the rights to replace module state is outside what an in-process control can contain.

Stdlib only; the configuration loader is imported lazily.
"""
from __future__ import annotations

import dataclasses
import logging
import os

from threading import RLock
from typing import Any, Dict, Mapping, Optional, Tuple, Union

__all__ = ["OBSERVATION", "PRODUCTION", "PROFILE_ENV", "Posture", "activate", "active_posture", "production_active", "resolve_posture"]

logger = logging.getLogger(__name__)

OBSERVATION = "observation"
PRODUCTION = "production"
PROFILE_ENV = "SLAI_GOVERNANCE_PROFILE"


@dataclasses.dataclass(frozen=True)
class Posture:
    profile: str
    gate_mode: str
    enforce_capability_registry: Union[bool, str]
    require_for_agent_creation: bool
    auto_start: bool
    source: str  # configuration | environment | default | configuration_unreadable
    overridden: Tuple[str, ...] = ()  # weaker settings that the production profile replaced, or a value it could not read

    @property
    def production(self) -> bool:
        return self.profile == PRODUCTION

    def report(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _profile_of(value: Any) -> Tuple[Optional[str], Optional[str]]:
    """(profile, problem). An unrecognised value is ``production`` with the problem named; an absent one is ``None``."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, None
    name = value.strip().lower() if isinstance(value, str) else None
    if name in (OBSERVATION, PRODUCTION):
        return name, None
    return PRODUCTION, "unrecognised_profile_value"


def resolve_posture(config: Optional[Mapping[str, Any]], env: Optional[Mapping[str, str]] = None) -> Posture:
    """Posture for a ``governance_agent`` configuration section."""
    cfg = dict(config or {})
    gate = cfg.get("agent_gate") if isinstance(cfg.get("agent_gate"), Mapping) else {}
    configured, bad_config = _profile_of(cfg.get("enforcement_profile"))
    requested, bad_env = _profile_of((os.environ if env is None else env).get(PROFILE_ENV))
    gate_mode = str(gate.get("mode", "observe"))
    registry = cfg.get("enforce_capability_registry", "audit")
    require = bool(cfg.get("require_for_agent_creation", False))
    auto_start = cfg.get("auto_start", True) is not False
    if PRODUCTION not in (configured, requested):
        return Posture(OBSERVATION, gate_mode, registry, require, auto_start, "configuration" if configured else "default")
    overridden = [name for name, weaker in (
        ("agent_gate.mode", gate_mode != "enforce"), ("enforce_capability_registry", registry is not True),
        ("require_for_agent_creation", not require), ("auto_start", not auto_start)) if weaker]
    overridden += [f"{name}:{problem}" for name, problem in (("enforcement_profile", bad_config), (PROFILE_ENV, bad_env)) if problem]
    return Posture(PRODUCTION, "enforce", True, True, True, "configuration" if configured == PRODUCTION else "environment", tuple(overridden))


_lock = RLock()
_active: Optional[Posture] = None


def activate(posture: Posture) -> Posture:
    """Make ``posture`` the process posture. A process that is in production stays in production."""
    global _active
    with _lock:
        if _active is None or posture.production or not _active.production:
            _active = posture
        return _active


def active_posture() -> Posture:
    """The posture of this process, resolved from the shared configuration on first use."""
    with _lock:
        if _active is not None:
            return _active
    try:
        from ..base.utils.main_config_loader import get_config_section, load_global_config
    except ImportError:
        # Without the configuration loader (PyYAML) no agent can be imported either; only an explicit request counts.
        return activate(resolve_posture(None))
    try:
        section: Optional[Mapping[str, Any]] = get_config_section("governance_agent", config=load_global_config())
        if not section:
            raise ValueError("no governance_agent section")
    except Exception as exc:  # unknown is not the same as "recording only was chosen"
        logger.critical("Governance configuration could not be read (%s): the production profile applies", type(exc).__name__)
        return activate(dataclasses.replace(resolve_posture({"enforcement_profile": PRODUCTION}), source="configuration_unreadable"))
    return activate(resolve_posture(section))


def production_active() -> bool:
    return active_posture().production

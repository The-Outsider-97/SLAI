"""Host composition: the one supported way a SLAI process turns protected communication on.

This module composes components that already exist (it adds no identity authority, policy engine, event bus or
journal): the pinned SLDC journal, Governance (identity authority, Privacy classifier, processing activities,
effect boundary) and the Privacy sanitizer, into one installed ``CommunicationRuntime``. Launchers call
``start_communication`` before any covered agent, loop or application does work.

Modes (``communication.mode``):
  off         nothing is installed; integrations change nothing. The default.
  diagnostic  best effort: a missing prerequisite is logged and communication stays off; records that cannot be
              written are logged and the work continues. Never relaxes a refusal by Governance.
  required    production: every prerequisite is checked at start and a missing one refuses to start. Work whose
              required record cannot be persisted is withheld.

Nothing here invents a lawful basis, identity, approval or credential: the processing activity must already be
registered in Governance, the identity key and master key come from the environment, and the journal's
credentials belong to the operator.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping

from logs.logger import get_logger
from .communication_integration import (SHARED_MEMORY_BUS, SHARED_MEMORY_PRINCIPAL, GovernanceCommunication,
                                        PrivacySanitizer, safe_identifier)
from .communication_manager import CommunicationRuntime, install_communication, installed_communication
from .communication_storage import CommunicationJournal

logger = get_logger('SLAI Communication Host')

MODES = ('off', 'diagnostic', 'required')
_ENV = {'mode': 'SLAI_COMMUNICATION_MODE', 'service_dir': 'SLAI_COMM_SERVICE_DIR',
        'trusted_root': 'SLAI_COMM_TRUSTED_ROOT', 'credentials': 'SLAI_COMM_CREDENTIALS',
        'anchor_dir': 'SLAI_COMM_ANCHOR_DIR', 'governance_state': 'SLAI_GOVERNANCE_STATE',
        'tenant_id': 'SLAI_COMM_TENANT', 'activity_id': 'SLAI_COMM_ACTIVITY',
        'destination_country': 'SLAI_COMM_DESTINATION'}


class CommunicationStartupError(RuntimeError):
    """Required communication could not be composed. ``reason`` names the missing prerequisite."""

    def __init__(self, reason: str):
        super().__init__(f'Protected communication cannot start: {reason}')
        self.reason = reason


@dataclass(frozen=True)
class HostSettings:
    mode: str = 'off'
    service_dir: str | None = None
    trusted_root: str | None = None          # pinned root fingerprint: never read from the service directory
    credentials: str | None = None
    anchor_dir: str | None = None
    governance_state: str = 'data/governance'
    tenant_id: str | None = None
    activity_id: str | None = None           # an activity registered in Governance by the controller
    destination_country: str | None = None
    agents: tuple[str, ...] = ()             # extra approved endpoint names (applications, runtimes)
    captured_channels: tuple[str, ...] = ()    # Shared Memory channels whose publications carry agent messages
    identity_ttl: int = 300
    lease_seconds: int = 60

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f'communication.mode must be one of {MODES}')
        if type(self.identity_ttl) is not int or not 30 <= self.identity_ttl <= 3600:
            raise ValueError('identity_ttl must be between 30 and 3600 seconds')

    @classmethod
    def from_mapping(cls, section: Mapping[str, Any] | None = None, env: Mapping[str, str] | None = None) -> 'HostSettings':
        """Config section first, the environment overriding it. Secrets are never read from the section."""
        env = os.environ if env is None else env
        values = dict(section or {})
        values.pop('password', None)
        for key, variable in _ENV.items():
            if env.get(variable):
                values[key] = env[variable]
        known = {key: values[key] for key in cls.__dataclass_fields__ if key in values and values[key] is not None}
        if 'captured_channels' in known:
            known['captured_channels'] = tuple(str(name) for name in known['captured_channels'])
        if 'agents' in known:
            known['agents'] = tuple(safe_identifier(name) for name in known['agents'])
        return cls(**known)


@dataclass
class _Parts:
    journal: CommunicationJournal
    runtime: CommunicationRuntime | None   # None for an operator surface (Center, CLI): policy without endpoints
    core: Any
    policy: GovernanceCommunication | None


class CommunicationHost:
    """Owns the lifecycle of one installed runtime: start, health, stop, restart and recovery."""

    def __init__(self, settings: HostSettings, *, core: Any = None, agent_names: Callable[[], set[str]] | None = None,
                 sanitizer: Callable[[dict], dict] | None = None):
        self.settings = settings
        self._core = core
        self._agent_names = agent_names or _no_agents
        self._sanitizer = sanitizer
        self._lock = threading.RLock()
        self._parts: _Parts | None = None
        self._revoked: set[str] = set()
        self.last_recovery: dict[str, list[str]] = {}
        self.state = 'stopped'
        self.problem: str | None = None

    # -- lifecycle ---------------------------------------------------------------------------------------
    def start(self, *, operator: bool = False) -> CommunicationRuntime | None:
        """Compose and install. ``operator=True`` composes only Governance and the journal for an operator
        surface (the Communication Center, the CLI): no endpoints exist and nothing is installed."""
        with self._lock:
            if self._parts is not None:
                raise CommunicationStartupError('already started')      # no duplicate installs, no parallel journals
            if self.settings.mode == 'off':
                self.state = 'off'
                return None
            if not operator and installed_communication() is not None:
                raise CommunicationStartupError('another runtime is already installed in this process')
            try:
                parts = self._compose(operator)
            except Exception as exc:
                reason = exc.reason if isinstance(exc, CommunicationStartupError) else f'{type(exc).__name__}'
                self.problem = reason
                if self.settings.mode == 'required':
                    self.state = 'failed'
                    if isinstance(exc, CommunicationStartupError):
                        raise
                    raise CommunicationStartupError(reason) from exc
                logger.warning(f'Protected communication is off (diagnostic mode): {reason}')
                self.state = 'degraded'
                return None
            self._parts = parts
            self.state, self.problem = 'running', None
            if parts.runtime is None:
                return None
            install_communication(parts.runtime)
            self.last_recovery = parts.runtime.recover()
            return parts.runtime

    def stop(self) -> None:
        with self._lock:
            parts, self._parts = self._parts, None
            if parts is not None and parts.runtime is not None and installed_communication() is parts.runtime:
                install_communication(None)          # no stale endpoints survive a stop
            self.state = 'stopped' if self.settings.mode != 'off' else 'off'

    def restart(self) -> CommunicationRuntime | None:
        with self._lock:
            operator = self._parts is not None and self._parts.runtime is None
            self.stop()
            return self.start(operator=operator)

    @property
    def runtime(self) -> CommunicationRuntime | None:
        with self._lock:
            return None if self._parts is None else self._parts.runtime

    @property
    def journal(self) -> CommunicationJournal | None:
        with self._lock:
            return None if self._parts is None else self._parts.journal

    @property
    def governance(self) -> Any:
        with self._lock:
            return None if self._parts is None else self._parts.core

    def revoke(self, agent: str) -> None:
        """Stop vouching for one agent: its identity can no longer be minted; queued messages are re-checked."""
        with self._lock:
            self._revoked.add(safe_identifier(agent))

    def reinstate(self, agent: str) -> None:
        with self._lock:
            self._revoked.discard(safe_identifier(agent))

    def health(self) -> dict[str, Any]:
        with self._lock:
            report: dict[str, Any] = {'mode': self.settings.mode, 'state': self.state, 'problem': self.problem,
                                      'installed': self._parts is not None
                                      and self._parts.runtime is not None
                                      and installed_communication() is self._parts.runtime}
            if self._parts is not None:
                try:
                    report['journal'] = self._parts.journal.status()
                    report['undelivered'] = len(self._parts.journal.undelivered(limit=1000))
                except Exception as exc:
                    report['journal'] = f'unavailable ({type(exc).__name__})'
                    report['state'] = 'degraded'
                report['last_recovery'] = {key: len(value) for key, value in self.last_recovery.items()}
            return report

    # -- composition -------------------------------------------------------------------------------------
    def _compose(self, operator: bool = False) -> _Parts:
        settings = self.settings
        if not settings.service_dir or not settings.trusted_root:
            raise CommunicationStartupError('service_dir and trusted_root are required')
        if not settings.tenant_id:
            raise CommunicationStartupError('tenant_id is required')
        core = self._core or _shared_core(settings.governance_state)
        if not core.identity.available:
            raise CommunicationStartupError('Governance identity key is not configured')
        _ensure_classifier(core)
        if not core.classification.classifier_attached:
            raise CommunicationStartupError('Privacy classifier is not attached to Governance')
        if not settings.activity_id:
            raise CommunicationStartupError('a registered processing activity (activity_id) is required')
        activity = core.activities.get(settings.activity_id)
        if activity is None or not activity.is_active(time.time()):
            raise CommunicationStartupError('the processing activity is not registered and active in Governance')
        journal = CommunicationJournal(
            Path(settings.service_dir), settings.trusted_root,
            identity_verifier=core.identity.verify,
            credentials_path=Path(settings.credentials) if settings.credentials else None,
            anchor_dir=Path(settings.anchor_dir) if settings.anchor_dir else None)
        journal.status()
        if operator:
            return _Parts(journal, None, core, None)
        policy = GovernanceCommunication(core, tenant_id=settings.tenant_id, identity_for=self._identity_for,
                                         activity_id=settings.activity_id,
                                         destination_country=settings.destination_country)
        runtime = CommunicationRuntime(
            journal, authorize=policy.authorize, sanitize=self._sanitizer or PrivacySanitizer(),
            authorization_scope=policy.scope, lease_seconds=settings.lease_seconds,
            execution_records='required' if settings.mode == 'required' else 'best_effort',
            registration_policy=self._may_register, captured_channels=settings.captured_channels,
            revoked=self._is_revoked)
        return _Parts(journal, runtime, core, policy)

    def _approved(self, agent: str) -> bool:
        if agent in self._revoked:
            return False
        if agent in (SHARED_MEMORY_PRINCIPAL, SHARED_MEMORY_BUS):
            return bool(self.settings.captured_channels)       # approved exactly when channels are designated
        return agent in self.settings.agents or agent in self._agent_names()

    def _is_revoked(self, agent: str) -> bool:
        with self._lock:
            return agent in self._revoked

    def _may_register(self, agent: str) -> bool:
        with self._lock:
            return self._approved(agent)

    def _identity_for(self, sender: str) -> Any:
        """A short-lived verified identity, minted only for an approved agent that holds a live endpoint."""
        with self._lock:
            parts = self._parts
            if parts is None or parts.runtime is None or not parts.runtime.is_registered(sender) or not self._approved(sender):
                return None
            core = parts.core
        token = core.identity.issue(f'agent:{sender}', self.settings.tenant_id, actor_type='agent',
                                    ttl_seconds=self.settings.identity_ttl)
        return core.identity.verify(token, expected_tenant=self.settings.tenant_id)

    # -- policy adapters for operator surfaces -----------------------------------------------------------
    def read_policy(self, service_principal: str = 'communication_center') -> Callable[[str, dict], bool]:
        """Governance decision for disclosing one stored record to an authenticated human account.

        Human authentication proves who is asking; it never authorizes disclosure. Governance decides, with the
        service's own verified identity as the acting principal and the record's exact data digest.
        """
        return _read_policy(self, safe_identifier(service_principal))

    def admin_policy(self, service_principal: str = 'communication_center') -> Callable[[str, str, str], bool]:
        return _admin_policy(self, safe_identifier(service_principal))


def _read_policy(host: CommunicationHost, principal: str) -> Callable[[str, dict], bool]:
    def authorize_read(account: str, record: dict) -> bool:
        return host._decide('retrieve', principal, {'record': record['payload'], 'sender': record['sender'],
                                                    'recipient': record['recipient']},
                            recipients=(principal,), data=record['payload'])
    return authorize_read


def _admin_policy(host: CommunicationHost, principal: str) -> Callable[[str, str, str], bool]:
    def governance(user: str, action: str, target: str) -> bool:
        return host._decide('process', principal, {'administrator': user, 'action': action, 'target': target},
                            recipients=(principal,), data={'action': action, 'target': target})
    return governance


def _decide(self: CommunicationHost, operation: str, principal: str, subject: dict, *, recipients: tuple[str, ...],
            data: Any) -> bool:
    """One tracked Governance authorization for an operator-surface action. Fails closed."""
    from src.agents.governance.processing_context import DataClass, Operation, ProcessingContext
    with self._lock:
        parts = self._parts
    if parts is None:
        return False
    core, settings = parts.core, self.settings
    try:
        token = core.identity.issue(f'service:{principal}', settings.tenant_id, actor_type='service',
                                    ttl_seconds=settings.identity_ttl)
        identity = core.identity.verify(token, expected_tenant=settings.tenant_id)
        authority = core.classification
        evidence = authority.classify(data, purpose='communication_access', tenant_id=settings.tenant_id,
                                      identity=identity, single_use=False, ttl=60)
        verdict = authority.verify(evidence).data_class
        context = ProcessingContext(
            Operation(operation), 'communication_access',
            data_class=verdict if verdict is DataClass.NON_PERSONAL else DataClass.PERSONAL,
            activity_id=settings.activity_id, agent_id=principal, tenant_id=settings.tenant_id,
            recipients=recipients, destination_country=settings.destination_country, identity=identity,
            classification_evidence=evidence, data_digest=authority.digest(data))
        decision = core.authorize(context)
        self.last_decision = decision
        try:
            return bool(decision.allowed)
        finally:
            if decision.authorization_id:
                core.reassessment.complete(decision.authorization_id)
    except Exception as exc:
        logger.warning(f'Governance could not evaluate a communication access ({type(exc).__name__})')
        return False


CommunicationHost._decide = _decide  # type: ignore[attr-defined]


def _shared_core(state_dir: str) -> Any:
    from src.agents.governance.core import GovernanceCore
    return GovernanceCore.shared(state_dir)


def _ensure_classifier(core: Any) -> None:
    if core.classification.classifier_attached:
        return
    try:
        from src.agents.governance.classification_evidence import PrivacyClassifierAdapter
        from src.agents.privacy.data_id import DataID
        core.classification.attach_classifier(PrivacyClassifierAdapter(DataID()))
    except Exception as exc:
        logger.warning(f'Privacy classifier could not be attached ({type(exc).__name__})')


def _no_agents() -> set[str]:
    return set()


def factory_agent_names(factory: Any) -> Callable[[], set[str]]:
    """Approve the agent types an AgentFactory has registered (its registry is the approved-agent list)."""
    def names() -> set[str]:
        return {safe_identifier(key) for key in getattr(getattr(factory, 'registry', None), 'agents', {}) or {}}
    return names


# The global SLAI configuration: the file src.agents.adaptive.utils.config_loader serves.
GLOBAL_CONFIG = Path(__file__).resolve().parents[1] / 'agents' / 'adaptive' / 'configs' / 'adaptive_config.yaml'


def settings_from_config(config: Mapping[str, Any] | None = None, env: Mapping[str, str] | None = None) -> HostSettings:
    """``communication`` section of the global SLAI config (None reads it), overridden by the environment.

    The file is read directly: importing the agent package that owns it loads the whole agent stack, torch included,
    which a launcher must not pay, or fail on, merely to learn that communication is off."""
    if config is None:
        # Without this file nobody knows whether communication is required, so not reading it is never taken for "off".
        try:
            import yaml
        except ImportError as exc:
            raise CommunicationStartupError('PyYAML is not installed, so the communication settings cannot be read') from exc
        try:
            with open(GLOBAL_CONFIG, encoding='utf-8') as handle:
                document = yaml.safe_load(handle) or {}
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise CommunicationStartupError(f'{GLOBAL_CONFIG.name} cannot be read ({type(exc).__name__})') from exc
        if not isinstance(document, Mapping):
            raise TypeError(f'{GLOBAL_CONFIG.name} must contain a YAML mapping')
        section = document.get('communication')
        config = section if isinstance(section, Mapping) else {}
    return HostSettings.from_mapping(config, env)


_host: CommunicationHost | None = None
_host_lock = threading.Lock()


def operator_policies(settings: HostSettings | None = None, **host_arguments: Any) -> CommunicationHost | None:
    """For an operator surface. Governance read/admin policy and the journal, or None when communication is off.

    Required mode raises CommunicationStartupError instead of falling back to scope-only access; diagnostic mode
    logs and returns None.
    """
    host = CommunicationHost(settings or settings_from_config(), **host_arguments)
    host.start(operator=True)
    return host if host.journal is not None else None


def start_communication(settings: HostSettings | None = None, **host_arguments: Any) -> CommunicationHost:
    """Compose and install protected communication for this process; call before agents or loops run."""
    global _host
    with _host_lock:
        if _host is not None and _host.state in ('running', 'degraded'):
            raise CommunicationStartupError('already started')
        host = CommunicationHost(settings or settings_from_config(), **host_arguments)
        host.start()
        _host = host
        return host


def communication_host() -> CommunicationHost | None:
    with _host_lock:
        return _host


def stop_communication() -> None:
    global _host
    with _host_lock:
        host, _host = _host, None
    if host is not None:
        host.stop()

"""Sender-bound sending and the in-process runtime that routes, acknowledges and recovers.

Identity binding, policy and classification remain SLAI responsibilities that the
composition root supplies; this module enforces the order in which they apply:
sanitize, authorize, record durably, re-authorize, deliver, record the outcome.
"""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext
from copy import deepcopy
from typing import Any, Callable, ContextManager, TYPE_CHECKING
from uuid import NAMESPACE_URL, uuid4, uuid5

if TYPE_CHECKING:
    from .communication_storage import CommunicationJournal
from logs.logger import get_logger
from src.agents.governance.effect_boundary import EffectBoundary, current_scope, installed_effect_boundary
from .communication_types import DeliveryConflict, identifier, new_message, validate_message

logger = get_logger('SLAI Communication')

Record = dict[str, Any]
_COMPARED = ('sender', 'recipient', 'kind', 'payload', 'session_id', 'task_id', 'correlation_id', 'classification')
_OUTCOMES = ('queued', 'acknowledged')
_COMPLETED = ('returned', 'acknowledged')


class DeliveryError(RuntimeError):
    """The message was durably recorded, but delivery did not complete successfully."""
    def __init__(self, message_id: str):
        super().__init__(f'Delivery failed or is uncertain for recorded message {message_id}')
        self.message_id = message_id


class DeliveryUncertain(DeliveryError):
    """The recipient may have acted, but the outcome could not be established or recorded.

    The message is held in the 'uncertain' state (or under a claim that lapses into it). It is repeated only for
    recipients registered as idempotent; otherwise a trusted operator settles it with CommunicationRuntime.reconcile().
    """
    uncertain = True


class RetryableDelivery(RuntimeError):
    """A handler raises this when it certainly did not process the message and may be retried."""


def idempotent_message_id(sender: str, key: str) -> str:
    identifier(sender)
    if not isinstance(key, str) or not 1 <= len(key) <= 200:
        raise ValueError('Idempotency key must be 1–200 characters')
    return uuid5(NAMESPACE_URL, f'slai.communication:{sender}\n{key}').hex


class AgentCommunication:
    """Sender-bound interface issued by a trusted runtime composition root."""
    def __init__(self, sender: str, journal: CommunicationJournal,
                 authorize: Callable[[Record], bool], sanitize: Callable[[Record], Record],
                 deliver: Callable[[str, Record], Any], *,
                 authorization_scope: Callable[[Record], ContextManager] | None = None,
                 idempotent_recipient: Callable[[str], bool] = lambda recipient: False,
                 lease_seconds: int = 60, max_total_attempts: int = 5):
        self._bound_governance = installed_effect_boundary()
        self._idempotent_recipient = idempotent_recipient
        self._lease_seconds = lease_seconds
        self._max_total_attempts = max_total_attempts
        self._holder = f'{identifier(sender)}.{os.getpid()}'[:96]
        self._sender = identifier(sender)
        self._journal = journal
        self._authorize = authorize
        self._sanitize = sanitize
        self._deliver = deliver
        self._authorization_scope = authorization_scope

    @property
    def sender(self) -> str:
        return self._sender

    def _check_policy(self, record: Record, effect: str, boundary: EffectBoundary | None) -> None:
        if self._authorize(deepcopy(record)) is not True:
            raise PermissionError('Communication denied by runtime policy')
        if installed_effect_boundary() is not boundary:
            raise PermissionError('Governance boundary changed during communication')
        if boundary is not None:
            scope = current_scope()
            if scope is None or scope.agent != self._sender or scope.ctx is None:
                raise PermissionError('Communication requires a matching governed sender context')
            boundary.guard(effect, 'communication', recipients=(record['recipient'],), require_tracked=True)

    def _boundary(self) -> EffectBoundary | None:
        boundary = installed_effect_boundary()
        if self._bound_governance is not None and self._bound_governance is not boundary:
            raise PermissionError('Sender must be rebound to the current governance authority')
        return boundary

    def _scope_for(self, record: Record) -> ContextManager:
        return nullcontext() if self._authorization_scope is None else self._authorization_scope(deepcopy(record))

    def send(self, recipient: str, kind: str, payload: dict[str, Any], *, session_id: str,
             task_id: str | None = None, correlation_id: str | None = None,
             classification: str = 'internal', idempotency_key: str | None = None) -> str:
        """Authorize the exact sanitized record, commit, then invoke existing runtime delivery.

        The host must bind identity, classify/redact data and route to an authenticated recipient.
        No permissive policy or direct SharedMemory broadcast is supplied here. With an
        idempotency key a repeated call returns the same ID and never records twice.
        """
        boundary = self._boundary()
        original = new_message(self._sender, recipient, kind, payload, session_id=session_id,
                               task_id=task_id, correlation_id=correlation_id,
                               classification=classification)
        if idempotency_key is not None:
            original['id'] = idempotent_message_id(self._sender, idempotency_key)
        sanitized = validate_message(self._sanitize(deepcopy(original)))
        immutable = set(original) - {'payload', 'classification'}
        if any(sanitized[key] != original[key] for key in immutable):
            raise PermissionError('Sanitizer changed communication identity or routing')
        with self._scope_for(sanitized):
            scope = current_scope()
            self._check_policy(sanitized, 'file_write', boundary)
            if idempotency_key is not None:
                repeated = self._previous(sanitized, boundary, scope)      # a repeat is authorized like the original
                if repeated is not None:
                    return repeated
            combined = getattr(type(self._journal), 'records_dispatch_intent', False) is True
            lease = self._new_lease()
            try:
                if combined:
                    self._journal.append(sanitized, dispatch=True, lease=lease)
                else:
                    self._journal.append(sanitized)
            except FileExistsError:
                if idempotency_key is None:
                    raise
                sanitized, combined = self._adopt(sanitized), False
            self._dispatch(sanitized, boundary, scope, claim='recorded' if combined else 'new', lease=lease)
        return sanitized['id']

    def record(self, recipient: str, kind: str, payload: dict[str, Any], *, session_id: str,
               task_id: str | None = None, correlation_id: str | None = None,
               classification: str = 'internal', dedupe_key: str | None = None) -> Record:
        """Protect and persist an exchange made by another route, without delivering it again.

        Returns the sanitized record so that the other route can carry exactly the protected content.
        With ``dedupe_key`` a repeated call returns without adding a second record.
        """
        boundary = self._boundary()
        original = new_message(self._sender, recipient, kind, payload, session_id=session_id,
                               task_id=task_id, correlation_id=correlation_id, classification=classification)
        if dedupe_key is not None:
            original['id'] = idempotent_message_id(self._sender, dedupe_key)
        sanitized = validate_message(self._sanitize(deepcopy(original)))
        if any(sanitized[key] != original[key] for key in set(original) - {'payload', 'classification'}):
            raise PermissionError('Sanitizer changed communication identity or routing')
        with self._scope_for(sanitized):
            self._check_policy(sanitized, 'file_write', boundary)
            try:
                self._journal.append(sanitized)
            except FileExistsError:
                if dedupe_key is None:
                    raise
                committed = self._journal.read_committed(sanitized['id'], purpose='dedupe')
                if committed is None:
                    return self._adopt(sanitized)
                if any(committed[key] != sanitized[key] for key in _COMPARED):
                    raise ValueError('Deduplication key was already used for different content') from None
                return committed
        return sanitized

    def _adopt(self, record: Record) -> Record:
        """Finish this sender's own append that was interrupted between the record file and the ledger."""
        adopted = self._journal.adopt_interrupted(
            record['id'], lambda stored: all(stored[key] == record[key] for key in _COMPARED))
        if adopted is None:
            raise FileExistsError('Communication ID is already used')
        return adopted

    def _new_lease(self) -> dict:
        return {'id': uuid4().hex, 'holder': self._holder, 'seconds': self._lease_seconds}

    def _previous(self, record: Record, boundary: EffectBoundary | None, scope: Any) -> str | None:
        """Resolve a repeated idempotent send against what is already committed (under current policy)."""
        state = self._journal.delivery_state(record['id'])
        if state is None:
            return None
        committed = self._journal.read_committed(record['id'], purpose='idempotency')
        if any(committed[key] != record[key] for key in _COMPARED):
            raise ValueError('Idempotency key was already used for a different message')
        delivery = state['delivery']
        if delivery in _COMPLETED or delivery == 'queued' or (delivery == 'intent' and state.get('lease_live')):
            return record['id']                  # done, waiting for its recipient, or in flight under a live claim
        if delivery in ('failed', 'quarantined'):
            raise DeliveryError(record['id'])
        self._retry(committed, boundary, scope)
        return record['id']

    def redeliver(self, record: Record) -> str:
        """Deliver an already recorded message again, under the policy that applies now.

        'delivered', or 'held' when another worker's claim is live or the message is already complete.
        Raises DeliveryUncertain when an earlier attempt may have had its effect and the recipient is not
        idempotent, and DeliveryError when the attempts are exhausted.
        """
        record = validate_message(record)
        if record['sender'] != self._sender:
            raise PermissionError('Only the bound sender may redeliver its message')
        boundary = self._boundary()
        with self._scope_for(record):
            return self._retry(record, boundary, current_scope())

    def _retry(self, record: Record, boundary: EffectBoundary | None, scope: Any) -> str:
        lease = self._new_lease()
        try:
            self._journal.claim_delivery(record['id'], lease, idempotent=self._idempotent_recipient(record['recipient']),
                                         max_attempts=self._max_total_attempts)
        except DeliveryConflict as conflict:
            if conflict.reason == 'uncertain':
                raise DeliveryUncertain(record['id']) from conflict
            if conflict.reason == 'exhausted':
                raise DeliveryError(record['id']) from conflict
            return 'held'
        self._dispatch(record, boundary, scope, claim='claimed', lease=lease)
        return 'delivered'

    def _dispatch(self, record: Record, boundary: EffectBoundary | None, scope: Any, *,
                  claim: str, lease: dict) -> None:
        """Run one claimed delivery attempt. ``claim``: 'recorded' (append already holds it), 'new' or 'claimed'."""
        failure_status = 'not_dispatched'
        try:
            if claim == 'new':
                self._journal.audit_delivery(record, 'intent', lease=lease)
            if current_scope() is not scope:
                raise PermissionError('Governance scope changed during communication')
            self._check_policy(record, 'export', boundary)
            failure_status = 'uncertain'
            outcome = self._deliver(record['recipient'], deepcopy(record))
        except Exception as exc:
            if isinstance(exc, RetryableDelivery):
                failure_status = 'not_dispatched'
            try:
                self._journal.audit_delivery(record, failure_status, lease_id=lease['id'])
            except Exception:
                pass  # Preserve the original failure. The claim lapses into 'uncertain' and is reconciled.
            raise DeliveryError(record['id']) from exc
        try:
            self._journal.audit_delivery(record, outcome if outcome in _OUTCOMES else 'returned', lease_id=lease['id'])
        except Exception as exc:
            # The recipient has acted. Not an ordinary failure: nothing may repeat it blindly.
            try:
                self._journal.audit_delivery(record, 'uncertain', lease_id=lease['id'])
            except Exception:
                pass  # The claim lapses into 'uncertain'.
            raise DeliveryUncertain(record['id']) from exc


class _Registration:
    def __init__(self, handler: Callable[[Record], Any] | None, idempotent: bool):
        self.handler = handler
        self.idempotent = idempotent
        self.inbox: OrderedDict[str, Record] = OrderedDict()


class AgentEndpoint:
    """The capability an agent holds: it can only send as itself and read its own inbox."""

    def __init__(self, runtime: CommunicationRuntime, client: AgentCommunication):
        self._runtime = runtime
        self._client = client
        self.agent_id = client.sender

    def send(self, recipient: str, kind: str, payload: dict[str, Any], **fields: Any) -> str:
        if not self._runtime.is_registered(recipient):
            raise PermissionError('Unknown communication recipient')
        self._runtime.refuse_revoked(recipient)
        return self._client.send(recipient, kind, payload, **fields)

    def record(self, recipient: str, kind: str, payload: dict[str, Any], **fields: Any) -> Record:
        """Persist an exchange made by another route (see AgentCommunication.record)."""
        if not self._runtime.is_registered(recipient):
            raise PermissionError('Unknown communication recipient')
        self._runtime.refuse_revoked(recipient)
        return self._client.record(recipient, kind, payload, **fields)

    def respond(self, request: Record, payload: dict[str, Any], *, kind: str = 'response', **fields: Any) -> str:
        """Reply within the request's session and task, correlated to it."""
        request = validate_message(request)
        if request['recipient'] != self.agent_id:
            raise PermissionError('Only the addressed agent may respond')
        fields.setdefault('classification', request['classification'])
        return self.send(request['sender'], kind, payload, session_id=request['session_id'],
                         task_id=request['task_id'],
                         correlation_id=request['correlation_id'] or request['id'], **fields)

    def receive(self, limit: int = 100) -> list[Record]:
        """Queued messages, oldest first. They stay queued until acknowledged."""
        return self._runtime._peek(self.agent_id, limit)

    def acknowledge(self, message_id: str) -> None:
        self._runtime._acknowledge(self.agent_id, message_id)


class CommunicationRuntime:
    """One per process, created by the trusted composition root.

    Handlers run synchronously in the sender's thread. Agents without a handler
    get a bounded in-memory inbox; the durable copy is the SLDC journal, and
    recover() refills inboxes after a restart.
    """

    def __init__(self, journal: CommunicationJournal, *, authorize: Callable[[Record], bool],
                 sanitize: Callable[[Record], Record],
                 authorization_scope: Callable[[Record], ContextManager] | None = None,
                 max_attempts: int = 3, retry_delay: float = 0.05, inbox_limit: int = 1000,
                 execution_records: str = 'required', lease_seconds: int = 60, max_total_attempts: int = 5,
                 registration_policy: Callable[[str], bool] | None = None, captured_channels: tuple[str, ...] = (),
                 revoked: Callable[[str], bool] = lambda agent: False):
        if not callable(authorize) or not callable(sanitize):
            raise TypeError('A trusted policy and sanitizer are required')
        if (not 1 <= max_attempts <= 10 or not 0 <= retry_delay <= 5 or inbox_limit < 1
                or type(lease_seconds) is not int or not 1 <= lease_seconds <= 3600
                or type(max_total_attempts) is not int or not 1 <= max_total_attempts <= 100):
            raise ValueError('Retry and inbox limits out of range')
        if execution_records not in ('required', 'best_effort', 'off'):
            raise ValueError("execution_records must be 'required', 'best_effort' or 'off'")
        self.execution_records = execution_records  # how agent execution hooks treat their records
        self.journal = journal
        self._authorize = authorize
        self._sanitize = sanitize
        self._authorization_scope = authorization_scope
        self._max_attempts = max_attempts
        self._retry_delay = retry_delay
        self._inbox_limit = inbox_limit
        if any(not isinstance(pattern, str) or not 0 < len(pattern) <= 128 for pattern in captured_channels):
            raise ValueError('Invalid captured channel pattern')
        self.captured_channels = tuple(captured_channels)   # Shared Memory channels that carry agent messages
        self._registration_policy = registration_policy   # who may hold an address at all (composition root)
        self._revoked = revoked                       # who must be handed nothing more, even with a live address
        self._lease_seconds = lease_seconds           # must outlast one handler run, retries included
        self._max_total_attempts = max_total_attempts  # across restarts, enforced by the journal's claims
        self._agents: dict[str, _Registration] = {}
        self._endpoints: dict[str, AgentEndpoint] = {}
        self._lock = threading.RLock()

    def refuse_revoked(self, agent_id: str) -> None:
        """Raise before anything is recorded for, or handed to, an agent the operator has revoked."""
        if self._revoked(agent_id):
            raise PermissionError('Communication recipient has been revoked')

    # -- registration -------------------------------------------------------------------------------
    def register(self, agent_id: str, handler: Callable[[Record], Any] | None = None, *,
                 idempotent: bool = False) -> AgentEndpoint:
        """Admit one agent. A second registration of a live name is refused (impersonation)."""
        identifier(agent_id)
        if self._registration_policy is not None and self._registration_policy(agent_id) is not True:
            raise PermissionError('Agent is not approved to communicate')
        with self._lock:
            if agent_id in self._agents:
                raise PermissionError('Agent identifier is already registered')
            self._agents[agent_id] = _Registration(handler, idempotent)
            client = AgentCommunication(agent_id, self.journal, self._authorize, self._sanitize, self._deliver,
                                        authorization_scope=self._authorization_scope,
                                        idempotent_recipient=self._is_idempotent,
                                        lease_seconds=self._lease_seconds,
                                        max_total_attempts=self._max_total_attempts)
            endpoint = self._endpoints[agent_id] = AgentEndpoint(self, client)
            return endpoint

    def endpoint(self, agent_id: str, **registration: Any) -> AgentEndpoint:
        """The existing endpoint for a name, registering it on first use. For composition roots only."""
        with self._lock:
            return self._endpoints.get(agent_id) or self.register(agent_id, **registration)

    def unregister(self, agent_id: str) -> None:
        with self._lock:
            self._agents.pop(agent_id, None)
            self._endpoints.pop(agent_id, None)

    def _is_idempotent(self, agent_id: str) -> bool:
        with self._lock:
            registration = self._agents.get(agent_id)
            return registration is not None and registration.idempotent

    def is_registered(self, agent_id: str) -> bool:
        with self._lock:
            return agent_id in self._agents

    def agents(self) -> list[str]:
        with self._lock:
            return sorted(self._agents)

    # -- delivery -----------------------------------------------------------------------------------
    def _deliver(self, recipient: str, record: Record) -> str:
        with self._lock:
            registration = self._agents.get(recipient)
        if registration is None:
            raise RetryableDelivery('Recipient is not registered')
        if registration.handler is None:
            with self._lock:
                if record['id'] not in registration.inbox and len(registration.inbox) >= self._inbox_limit:
                    raise RetryableDelivery('Recipient inbox is full')
                registration.inbox[record['id']] = record
            return 'queued'
        for attempt in range(1, self._max_attempts + 1):
            try:
                registration.handler(deepcopy(record))
                return 'acknowledged'
            except RetryableDelivery:
                if attempt == self._max_attempts:
                    raise
                time.sleep(self._retry_delay * 2 ** (attempt - 1))
        raise AssertionError('unreachable')

    def _consumable(self, record: Record) -> bool:
        """Policy as it stands when the recipient takes the message, not as it stood when it was queued."""
        try:
            scope = nullcontext() if self._authorization_scope is None else self._authorization_scope(deepcopy(record))
            with scope:
                return self._authorize(deepcopy(record)) is True
        except Exception:
            return False          # fail closed

    def _peek(self, agent_id: str, limit: int) -> list[Record]:
        if type(limit) is not int or limit < 1:
            raise ValueError('Invalid limit')
        with self._lock:
            candidates = [deepcopy(record) for record in self._agents[agent_id].inbox.values()]
        allowed: list[Record] = []
        for record in candidates:
            if len(allowed) == limit:
                break
            if self._consumable(record):
                allowed.append(record)
                continue
            with self._lock:                       # no longer permitted: out of the inbox, held for an operator
                self._agents[agent_id].inbox.pop(record['id'], None)
            try:
                self.journal.audit_delivery(record, 'quarantined')
            except Exception as exc:
                logger.error(f'Could not record the quarantine of a queued message ({type(exc).__name__})')
        return allowed

    def _acknowledge(self, agent_id: str, message_id: str) -> None:
        with self._lock:
            record = self._agents[agent_id].inbox.get(message_id)
        if record is None:
            raise KeyError('Message is not queued for this agent')
        self.journal.audit_delivery(record, 'acknowledged')
        with self._lock:
            self._agents[agent_id].inbox.pop(message_id, None)

    def reconcile(self, message_id: str, resolution: str, *, resolver: str, note: str = '') -> None:
        """A trusted operator settles a delivery that cannot be established automatically (audited).

        'acknowledged' (the recipient did act), 'not_dispatched' (it did not; recover() may deliver it),
        'failed' (give up) or 'quarantined' (hold it).
        """
        self.journal.resolve_delivery(message_id, resolution, resolver=resolver, note=note)
        if resolution != 'not_dispatched':
            with self._lock:
                for registration in self._agents.values():
                    registration.inbox.pop(message_id, None)

    def recover(self, *, limit: int = 100) -> dict[str, list[str]]:
        """Deliver recorded-but-undelivered messages between registered agents.

        Each attempt is a claim on the journal, so several workers (or processes) never dispatch the same
        message at once and attempts are bounded across restarts. 'uncertain' outcomes are repeated only for
        recipients registered as idempotent. Policy is evaluated again; nothing is delivered on an old approval.
        """
        report: dict[str, list[str]] = {'delivered': [], 'failed': [], 'skipped': []}
        for item in self.journal.undelivered(limit=limit):
            with self._lock:
                sender = self._endpoints.get(item['sender'])
                target = self._agents.get(item['recipient'])
            if sender is None or target is None or (item['delivery'] == 'uncertain' and not target.idempotent):
                report['skipped'].append(item['id'])
                continue
            if item['id'] in target.inbox:
                continue
            try:
                record = self.journal.read_committed(item['id'], purpose='redelivery')
                outcome = sender._client.redeliver(record)
            except DeliveryUncertain:
                report['skipped'].append(item['id'])
            except Exception as exc:
                logger.warning(f"Redelivery of {item['id']} failed ({type(exc).__name__})")
                report['failed'].append(item['id'])
            else:
                report['delivered' if outcome == 'delivered' else 'skipped'].append(item['id'])
        return report

    @staticmethod
    def new_session() -> str:
        return uuid4().hex


# -- process-wide installation (like the governance agent gate) ---------------------------------------
_installed_lock = threading.RLock()
_installed: CommunicationRuntime | None = None


def install_communication(runtime: CommunicationRuntime | None) -> None:
    global _installed
    with _installed_lock:
        _installed = runtime


def installed_communication() -> CommunicationRuntime | None:
    """None until a composition root installs a runtime; integrations then change nothing."""
    with _installed_lock:
        return _installed

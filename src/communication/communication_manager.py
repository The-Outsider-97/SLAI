"""Small facade. Runtime policy, identity binding and delivery remain SLAI responsibilities."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .communication_storage import CommunicationJournal
from src.agents.governance.effect_boundary import EffectBoundary, current_scope, installed_effect_boundary
from .communication_types import identifier, new_message, validate_message

Record = dict[str, Any]


class DeliveryError(RuntimeError):
    """The message was durably recorded, but delivery did not complete successfully."""
    def __init__(self, message_id: str):
        super().__init__(f'Delivery failed or is uncertain for recorded message {message_id}')
        self.message_id = message_id


class AgentCommunication:
    """Sender-bound interface issued by a trusted runtime composition root."""
    def __init__(self, sender: str, journal: CommunicationJournal,
                 authorize: Callable[[Record], bool], sanitize: Callable[[Record], Record],
                 deliver: Callable[[str, Record], None]):
        self._bound_governance = installed_effect_boundary()
        self._sender = identifier(sender)
        self._journal = journal
        self._authorize = authorize
        self._sanitize = sanitize
        self._deliver = deliver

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

    def send(self, recipient: str, kind: str, payload: dict[str, Any], *, session_id: str,
             task_id: str | None = None, correlation_id: str | None = None,
             classification: str = 'internal') -> str:
        """Authorize the exact sanitized record, commit, then invoke existing runtime delivery.

        The host must bind identity, classify/redact data and route to an authenticated recipient.
        No permissive policy or direct SharedMemory broadcast is supplied here.
        """
        boundary = installed_effect_boundary()
        if self._bound_governance is not None and self._bound_governance is not boundary:
            raise PermissionError('Sender must be rebound to the current governance authority')
        scope = current_scope()
        original = new_message(self._sender, recipient, kind, payload, session_id=session_id,
                               task_id=task_id, correlation_id=correlation_id,
                               classification=classification)
        sanitized = validate_message(self._sanitize(deepcopy(original)))
        immutable = set(original) - {'payload', 'classification'}
        if any(sanitized[key] != original[key] for key in immutable):
            raise PermissionError('Sanitizer changed communication identity or routing')
        self._check_policy(sanitized, 'file_write', boundary)
        self._journal.append(sanitized)
        failure_status = 'not_dispatched'
        try:
            self._journal.audit_delivery(sanitized, 'intent')
            if current_scope() is not scope:
                raise PermissionError('Governance scope changed during communication')
            self._check_policy(sanitized, 'export', boundary)
            failure_status = 'uncertain'
            self._deliver(recipient, deepcopy(sanitized))
            self._journal.audit_delivery(sanitized, 'returned')
        except Exception as exc:
            try:
                self._journal.audit_delivery(sanitized, failure_status)
            except Exception:
                pass  # Preserve the original failure. A durable intent may need reconciliation.
            raise DeliveryError(sanitized['id']) from exc
        return sanitized['id']

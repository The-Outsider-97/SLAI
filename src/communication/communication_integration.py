"""Adapters between Communication and the SLAI subsystems that stay authoritative.

Privacy detects, Governance decides, the identity authority authenticates and
LSTP defines packet semantics. Nothing here re-implements any of them. All
heavy imports are lazy so that the communication core stays importable alone.
"""
from __future__ import annotations

import hashlib
from fnmatch import fnmatchcase
import json
import re
import time
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, ContextManager, Iterator
from uuid import uuid4

from logs.logger import get_logger
from .communication_manager import CommunicationRuntime, installed_communication
from .communication_types import CLASSIFICATIONS, MAX_PAYLOAD_BYTES, identifier

logger = get_logger('SLAI Communication Integration')

Record = dict
RUNTIME_PRINCIPAL = 'runtime'        # caller of an execution that no agent started
APPLICATION_PRINCIPAL = 'application'
_RANK = {'internal': 0, 'confidential': 1, 'restricted': 2}
_executing: ContextVar[tuple[str, str] | None] = ContextVar('slai_communication_execution', default=None)
_recording: ContextVar[bool] = ContextVar('slai_communication_recording', default=False)


def safe_identifier(value: Any, *, fallback: str = 'unknown') -> str:
    """Keep valid identifiers; map anything else to a stable digest instead of failing or truncating."""
    if value is None or value == '':
        return fallback
    text = str(value)
    try:
        return identifier(text)
    except ValueError:
        return 'id-' + hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()[:40]


# -- Privacy ----------------------------------------------------------------------------------------
class PrivacySanitizer:
    """Redact what Privacy's DataID detects and raise (never lower) the classification.

    DataID is heuristic: absence of a finding does not prove that content is not
    personal. Callers must still declare restricted content as restricted.
    """
    RESTRICTED_ATTRIBUTES = frozenset({'health', 'biometric', 'genetic', 'religion', 'ethnicity', 'political',
                                       'sexual_orientation', 'union', 'criminal', 'criminal_offence',
                                       'convictions', 'government_id', 'financial'})

    def __init__(self, data_id: Any = None, *, redact: bool = True, purpose: str = 'agent_coordination'):
        if data_id is None:
            from src.agents.privacy.data_id import DataID
            data_id = DataID()
        self._data_id = data_id
        self._redact = redact
        self._purpose = purpose

    def _findings(self, payload: dict) -> tuple[dict[str, str], str]:
        try:
            result = self._data_id.identify_entities(payload, purpose=self._purpose)
            entities = list(result.get('detected_entities') or ())
            attributes = list(result.get('sensitive_attributes') or ())
        except Exception as exc:
            raise PermissionError('Privacy classification is unavailable') from exc
        flagged: dict[str, str] = {}
        level = 'internal'
        for item in entities:
            flagged[str(item['path'])] = str(item['entity_type'])
            level = max(level, 'restricted' if item.get('severity') == 'critical' else 'confidential',
                        key=_RANK.__getitem__)
        for item in attributes:
            flagged.setdefault(str(item['path']), str(item['attribute']))
            level = max(level, 'restricted' if item['attribute'] in self.RESTRICTED_ATTRIBUTES else 'confidential',
                        key=_RANK.__getitem__)
        return flagged, level

    @staticmethod
    def _replace(value: Any, path: str, flagged: dict[str, str], done: set[str]) -> Any:
        if path in flagged:
            done.add(path)
            return f'[redacted:{flagged[path]}]'
        if isinstance(value, dict):
            return {key: PrivacySanitizer._replace(child, f'{path}.{key}', flagged, done) for key, child in value.items()}
        if isinstance(value, list):
            return [PrivacySanitizer._replace(child, f'{path}[{i}]', flagged, done) for i, child in enumerate(value)]
        return value

    def __call__(self, record: Record) -> Record:
        record = deepcopy(record)
        flagged, level = self._findings(record['payload'])
        if not flagged:
            return record
        record['classification'] = max(record['classification'], level, key=_RANK.__getitem__)
        if self._redact:
            done: set[str] = set()
            record['payload'] = self._replace(record['payload'], 'root', flagged, done)
            if done != set(flagged) or set(self._findings(record['payload'])[0]) - done:
                raise PermissionError('Detected sensitive data could not be redacted reliably')
        return record


# -- Governance -------------------------------------------------------------------------------------
class GovernanceCommunication:
    """One tracked Governance authorization per message, bound to sender, recipient and exact data.

    Non-personal status must be established by Governance's classifier; otherwise
    content is declared personal, which requires a registered processing activity.
    """

    def __init__(self, core: Any, *, tenant_id: str, identity_for: Callable[[str], Any],
                 activity_id: str | None = None, destination_country: str | None = None,
                 purpose: str = 'agent_coordination', declared_data_class: Any = None,
                 principal_for: Callable[[str], str] = lambda agent: f'agent:{agent}'):
        from src.agents.governance.processing_context import DataClass
        if not core.classification.classifier_attached:
            raise PermissionError('Attach the Privacy classifier to Governance before enabling communication')
        self._core = core
        self._tenant = tenant_id
        self._identity_for = identity_for
        self._activity = activity_id
        self._country = destination_country
        self._purpose = purpose
        self._declared = declared_data_class or DataClass.PERSONAL
        self._principal_for = principal_for

    def _identity(self, sender: str) -> Any:
        identity = self._identity_for(sender)
        if (identity is None or not getattr(identity, 'verified', False)
                or identity.principal_id != self._principal_for(sender)
                or (identity.expires_at is not None and identity.expires_at <= time.time())):
            raise PermissionError('Sender identity could not be verified')
        return identity

    def _context(self, record: Record) -> Any:
        from src.agents.governance.processing_context import DataClass, Operation, ProcessingContext
        identity = self._identity(record['sender'])
        authority = self._core.classification
        token = authority.classify(record['payload'], purpose=self._purpose, tenant_id=self._tenant,
                                   identity=identity, single_use=False, ttl=60)
        verdict = authority.verify(token).data_class
        return ProcessingContext(
            Operation.SHARE, self._purpose,
            data_class=verdict if verdict is DataClass.NON_PERSONAL else self._declared,
            activity_id=self._activity, agent_id=record['sender'], tenant_id=self._tenant,
            recipients=(record['recipient'],), destination_country=self._country, identity=identity,
            classification_evidence=token, data_digest=authority.digest(record['payload']))

    @contextmanager
    def scope(self, record: Record) -> Iterator[None]:
        from src.agents.governance.effect_boundary import governed_scope
        context = self._context(record)
        decision = self._core.authorize(context)
        if not decision.allowed:
            rules = ', '.join(result.rule_id for result in decision.blocking_rules)
            raise PermissionError(f'Governance refused the communication: {decision.decision.value} ({rules})')
        try:
            with governed_scope(record['sender'], decision, context):
                yield
        finally:
            if decision.authorization_id:
                self._core.reassessment.complete(decision.authorization_id)

    def authorize(self, record: Record) -> bool:
        """Re-checked before recording and again before delivery: stale approvals fail."""
        from src.agents.governance.effect_boundary import current_scope
        scope = current_scope()
        if (scope is None or scope.ctx is None or scope.agent != record['sender']
                or record['recipient'] not in scope.ctx.recipients
                or scope.ctx.data_digest != self._core.classification.digest(record['payload'])):
            return False
        self._core.reassessment.check(scope.auth_id)
        return True


def governed_runtime(journal: Any, core: Any, *, tenant_id: str, identity_for: Callable[[str], Any],
                     activity_id: str | None = None, destination_country: str | None = None,
                     sanitizer: Callable[[Record], Record] | None = None,
                     execution_records: str = 'required', **governance: Any) -> CommunicationRuntime:
    """The supported composition: Privacy sanitizes, Governance authorizes every message."""
    policy = GovernanceCommunication(core, tenant_id=tenant_id, identity_for=identity_for,
                                     activity_id=activity_id, destination_country=destination_country, **governance)
    return CommunicationRuntime(journal, authorize=policy.authorize, sanitize=sanitizer or PrivacySanitizer(),
                                authorization_scope=policy.scope, execution_records=execution_records)


# -- Agent and application integration ----------------------------------------------------------------
class RecordingFailed(PermissionError):
    """The work ran, but its required record could not be persisted: the result is withheld.

    A PermissionError so that retry machinery treats it as terminal instead of repeating the work.
    """


class ExecutionOutcome:
    """Outcome holder yielded by observe_execution()."""
    def __init__(self) -> None:
        self.status = 'completed'
        self.error_type: str | None = None

    def failed(self, error_type: str = 'ReturnedTaskFailure') -> None:
        self.status, self.error_type = 'failed', error_type


def _context_value(data: Any, key: str) -> str | None:
    value = data.get(key) if isinstance(data, Mapping) else None
    return safe_identifier(value) if isinstance(value, (str, int)) and value != '' else None


def _record(runtime: CommunicationRuntime, sender: str, recipient: str, kind: str, payload: dict,
            **fields: Any) -> None:
    token = _recording.set(True)
    try:
        runtime.endpoint(recipient)
        runtime.endpoint(sender).record(recipient, kind, payload, **fields)
    except Exception as exc:
        if runtime.execution_records == 'required':
            raise
        logger.warning(f'Communication record skipped ({type(exc).__name__})')
    finally:
        _recording.reset(token)


@contextmanager
def observe_execution(agent: str, input_data: Any, *, caller: str | None = None, task: Any = None) -> Iterator[ExecutionOutcome]:
    """Record a task and its response around one agent execution (metadata only, never content).

    A no-op until a runtime is installed. With execution_records='required' a
    failure to authorize or persist the task record prevents the execution.
    """
    outcome = ExecutionOutcome()
    runtime = installed_communication()
    if runtime is None or runtime.execution_records == 'off' or _recording.get():
        yield outcome
        return
    agent = safe_identifier(agent)
    runtime.refuse_revoked(agent)       # before the call, in every mode: withholding only the answer still discloses the input
    parent = _executing.get()
    caller = safe_identifier(caller or (parent[0] if parent else RUNTIME_PRINCIPAL))
    session = _context_value(input_data, 'session_id') or (parent[1] if parent else uuid4().hex)
    execution = uuid4().hex
    # With a task (base/modules/task_envelope.py) the record carries its identity, so nested work shares one correlation id.
    fields = dict(session_id=session, task_id=_context_value(input_data, 'task_id') or (safe_identifier(task.task_id) if task else execution),
                  correlation_id=_context_value(input_data, 'correlation_id') or (safe_identifier(task.correlation_id) if task else execution))
    if task is not None:
        fields['classification'] = task.sensitivity
    _record(runtime, caller, agent, 'task', {'event': 'execution_requested', 'execution': execution}, **fields)
    token = _executing.set((agent, session))
    started = time.monotonic()
    try:
        yield outcome
    except PermissionError as exc:
        outcome.status, outcome.error_type = 'denied', type(exc).__name__
        raise
    except BaseException as exc:
        outcome.failed(type(exc).__name__)
        raise
    finally:
        _executing.reset(token)
        payload = {'event': 'execution_finished', 'execution': execution, 'status': outcome.status,
                   'error_type': outcome.error_type, 'duration_ms': int((time.monotonic() - started) * 1000)}
        try:
            _record(runtime, agent, caller, 'response', payload, **fields)
        except Exception as exc:
            if outcome.status == 'completed':
                raise RecordingFailed(f'Execution of {agent} could not be recorded; its result is withheld') from exc
            logger.error('Could not record the outcome of a failed execution')


_PROJECT_KINDS = {'RESPONSE': 'response', 'RESULT': 'response', 'REQUEST': 'request', 'HANDOFF': 'task'}


def protect_message(sender: Any, recipient: Any, message_type: str, content: dict, *, session_id: Any,
                    task_id: Any = None, correlation_id: Any = None, dedupe_key: Any = None) -> dict:
    """Record a message before an existing domain store (project coordination) delivers it.

    Returns the content that store may carry: the Privacy-sanitized content. A
    refusal (PermissionError) always stops the send. Other failures stop it when
    records are required. Without an installed runtime the content is unchanged.
    """
    runtime = installed_communication()
    if runtime is None or runtime.execution_records == 'off' or not isinstance(content, dict):
        return content
    sender, recipient = safe_identifier(sender), safe_identifier(recipient)
    kind = _PROJECT_KINDS.get(str(message_type).upper(), 'event')
    key = None if dedupe_key is None else 'store:' + safe_identifier(session_id) + ':' + safe_identifier(dedupe_key)
    token = _recording.set(True)
    try:
        runtime.endpoint(recipient)
        record = runtime.endpoint(sender).record(
            recipient, kind, {'message_type': safe_identifier(message_type), 'content': content},
            session_id=safe_identifier(session_id), dedupe_key=key,
            task_id=None if task_id is None else safe_identifier(task_id),
            correlation_id=None if correlation_id is None else safe_identifier(correlation_id))
        return record['payload']['content']
    except PermissionError:
        raise
    except Exception as exc:
        if runtime.execution_records == 'required':
            raise
        logger.warning(f'Communication record skipped ({type(exc).__name__})')
        return content
    finally:
        _recording.reset(token)


# -- Shared Memory channels -------------------------------------------------------------------------------
SHARED_MEMORY_PRINCIPAL, SHARED_MEMORY_BUS = 'shared_memory', 'shared_memory.bus'


def capture_publication(channel: Any, message: Any) -> Any:
    """Record a Shared Memory publication on a channel the host designated as carrying agent messages.

    Returns the message to deliver to subscribers (the Privacy-sanitized copy): a publication is recorded once,
    then delivered once, by Shared Memory itself. Other channels are telemetry and are left alone (see the path
    inventory). Re-entrant publications made while recording (a handler that publishes) are not recorded again.
    """
    runtime = installed_communication()
    if (runtime is None or not runtime.captured_channels or runtime.execution_records == 'off'
            or _recording.get() or not isinstance(message, dict) or not isinstance(channel, str)
            or not any(fnmatchcase(channel, pattern) for pattern in runtime.captured_channels)):
        return message
    token = _recording.set(True)
    try:
        runtime.endpoint(SHARED_MEMORY_BUS)
        record = runtime.endpoint(SHARED_MEMORY_PRINCIPAL).record(
            SHARED_MEMORY_BUS, 'event', {'channel': channel, 'message': message}, session_id='shared_memory')
        return record['payload']['message']
    except PermissionError:
        raise
    except Exception as exc:
        if runtime.execution_records == 'required':
            raise
        logger.warning(f'Shared Memory publication was not recorded ({type(exc).__name__})')
        return message
    finally:
        _recording.reset(token)


# -- Large assets and LSTP ----------------------------------------------------------------------------
_ASSET_FORMAT = re.compile(r'[a-z0-9]{1,12}\Z')


def asset_reference(path: Path, *, media: str | None = None) -> dict:
    """Reference an SGEO, SDRW or other large file by digest instead of copying it into a message."""
    path = Path(path)
    media = media or path.suffix.lstrip('.').lower()
    if not _ASSET_FORMAT.fullmatch(media):
        raise ValueError('Unknown asset format')
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return {'asset_ref': {'sha256': digest.hexdigest(), 'bytes': size, 'format': media}}


def verify_asset(reference: dict, path: Path) -> bool:
    expected = reference['asset_ref']
    return asset_reference(path, media=expected['format']) == reference


def lstp_payload(packet: Any) -> dict:
    """Carry an LSTP packet as message content. LSTP supplies the semantics, not a second transport."""
    from src.integrations.lstp_adapter import packet_to_mapping
    payload = {'lstp': packet_to_mapping(packet)}
    if len(json.dumps(payload, ensure_ascii=False).encode('utf-8')) > MAX_PAYLOAD_BYTES:
        raise ValueError('LSTP packet exceeds the message limit')
    return payload


def lstp_packet(payload: dict) -> Any:
    """Validate and return the packet from a received message."""
    from src.integrations.lstp_adapter import validate_json_packet
    return validate_json_packet(json.dumps(payload['lstp'], ensure_ascii=False))

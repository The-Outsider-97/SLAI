"""Trusted communication service: native encrypted journal, scoped reads and access audit.

SLDC records are authoritative. The hash-chained ledger (communication_ledger)
is the only source of what has been committed, and the index derived from it
(communication_index) is what queries are evaluated against.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Iterator
from uuid import uuid4

from logs.logger import get_logger
from src.utils import sldc
from .communication_index import CommunicationIndex
from .communication_ledger import Ledger, file_digest, is_segment
from .communication_lifecycle import LifecycleOperations
from .communication_security import (AuthenticationThrottled, KeyStore, _private_directory, _read_private,
                                     account_active, check_new_password, decode_key, open_encrypted,
                                     operator_principal, publish_locked, require_trusted, scope_allows,
                                     sync_directory, username, utc, validate_permissions, validate_scope,
                                     write_signed)
from .communication_types import (CLASSIFICATIONS, EXTENSION, INDEX_FIELDS, KINDS, CommunicationIntegrityError,
                                  DeliveryConflict, identifier, message_id, timestamp_us, validate_message)

logger = get_logger('SLAI Communication Journal')

AUDIT_EXTENSION = 'slai.communication-audit'      # per-event files written by state v2
EPOCH_EXTENSION = 'slai.communication-epoch'
EXPORT_EXTENSION = 'slai.communication-export'
EXPORT_SCHEMA = 'slai.communication-export.v1'
MAX_RESULTS = 1000
DELIVERY_STATUSES = ('intent', 'queued', 'returned', 'not_dispatched', 'uncertain', 'acknowledged',
                     'failed', 'quarantined')
# 'queued' counts: an in-memory inbox is lost on restart, so the message is not yet processed.
UNDELIVERED = ('intent', 'queued', 'not_dispatched', 'uncertain')
# One durable state machine. None is committed and never dispatched. 'intent' is an open claim (a lease);
# the others are what the claim's holder recorded. 'failed' (attempts exhausted) and 'acknowledged' are final;
# 'quarantined' leaves only by an operator's reconcile().
DELIVERY_TRANSITIONS = {
    None: frozenset({'intent', 'quarantined'}),
    'intent': frozenset({'queued', 'returned', 'acknowledged', 'not_dispatched', 'uncertain', 'quarantined'}),
    'not_dispatched': frozenset({'intent', 'failed', 'quarantined'}),
    'uncertain': frozenset({'intent', 'acknowledged', 'not_dispatched', 'failed', 'quarantined'}),
    'queued': frozenset({'intent', 'acknowledged', 'failed', 'quarantined'}),
    'returned': frozenset({'acknowledged', 'quarantined'}),
    'acknowledged': frozenset(),
    'failed': frozenset(),
    'quarantined': frozenset({'not_dispatched', 'acknowledged', 'failed'}),
}
RESOLUTIONS = ('acknowledged', 'not_dispatched', 'failed', 'quarantined')
MAX_LEASE_SECONDS = 3600
_CURSOR = re.compile(r'c1\.(\d{1,15})\.(-?\d{1,19})\.([0-9a-f]{32})\Z')


class CommunicationJournal(LifecycleOperations):
    """Trusted-process facade. Never give this object or filesystem access to untrusted users.

    All operations share the KeyStore lock. Human clients reach only view()/login()
    and session methods through an authenticated adapter; the remaining methods
    require a trusted OS/operator identity or a named administrator session
    (communication_admin).
    """

    records_dispatch_intent = True  # append(..., dispatch=True) commits record and intent in one entry

    def __init__(self, directory: Path, trusted_root: str, *, operator_id: str | None = None,
                 credentials_path: Path | None = None, anchor_dir: Path | None = None,
                 identity_verifier: Callable[[str], Any] | None = None):
        self._operator_id = operator_principal()
        if operator_id is not None and operator_id != self._operator_id:
            raise PermissionError('Operator must match the effective OS identity')
        self.store = KeyStore(directory, trusted_root, credentials_path=credentials_path)
        self.directory = self.store.directory
        self.ledger = Ledger(self.store, anchor_dir=anchor_dir)
        self.index = CommunicationIndex()
        self._identity_verifier = identity_verifier
        self._invalid_sessions = (0.0, 0)
        self._prewarm()

    def _prewarm(self) -> None:
        """Do a new process's replay before it ever holds the lock, so writers are not stalled.

        Only an optimisation: whatever goes wrong here (a concurrent rotation, damage)
        is discarded, and the first locked operation verifies again and decides.
        """
        try:
            if self.ledger.stored_tail() < 0:
                return
            state = self.store.load()
            self.index.load(state, self.ledger)
            self.ledger.catch_up(state, self.index.apply)
        except Exception as exc:
            logger.debug(f'Start-up catch-up deferred ({type(exc).__name__})')
            self.ledger.reset(); self.index.clear()

    @classmethod
    def initialize(cls, directory: Path, *, credentials_path: Path | None = None) -> str:
        pin = KeyStore.initialize(directory, credentials_path=credentials_path)
        journal = cls(directory, pin, credentials_path=credentials_path)
        with journal.store.locked():
            state = journal._state()
            journal._audit(state, journal._operator_id, 'initialize', 'committed')
        return pin

    # -- synchronisation and audit ------------------------------------------------------------------
    def _state(self) -> dict:
        """Verified state with ledger and index caught up. Call under store.locked()."""
        state = self.store.load()
        self._sync(state)
        return state

    def _sync(self, state: dict) -> None:
        try:
            if self.ledger.seq < 0:
                self.index.load(state, self.ledger)
            self.ledger.refresh(state, self.index.apply)
        except CommunicationIntegrityError as exc:
            # Never keep a partially verified view; every later call re-verifies and fails closed.
            self.ledger.reset(); self.index.clear()
            logger.error(f'Communication integrity failure: {exc}')
            raise

    def _audit(self, state: dict, actor: str, action: str, status: str, *,
               reason: str = '', details: dict | None = None, operation_id: str | None = None) -> None:
        """Mandatory durable append before disclosure. No passwords, payloads or raw queries."""
        event = self.ledger.append(state, actor, action, status, reason=reason, details=details,
                                   operation_id=operation_id)
        self.index.apply(event)
        if self.index.due(self.ledger):
            try:
                self.index.save(state, self.ledger)
            except OSError as exc:  # derived data: the ledger entry above is already durable
                logger.warning(f'Index snapshot skipped ({type(exc).__name__})')

    # -- administrative changes ---------------------------------------------------------------------
    def _change(self, action: str, target: str, mutate: Callable[[dict], Any], *, actor: str | None = None,
                precheck: Callable[[dict], None] | None = None, details: dict | None = None) -> Any:
        with self.store.locked():
            state = self._state(); op = uuid4().hex
            actor = actor or self._operator_id
            info = {'target': target, **(details or {})}
            if precheck is not None:
                try:
                    precheck(state)
                except PermissionError:
                    self._audit(state, actor, action, 'denied', reason='authorization', details=info,
                                operation_id=op)
                    raise
            self._audit(state, actor, action, 'intent', details=info, operation_id=op)
            try:
                result = mutate(state)
            except Exception:
                # Reload committed state rather than recording with uncommitted keys.
                self._audit(self.store.load(), actor, action, 'failed',
                            reason='change_rejected', details=info, operation_id=op)
                raise
            state['revision'] += 1
            # If save or final audit raises, intent remains. Inspect committed status before retrying.
            try:
                self.store.save(state)
            except Exception:
                # Native atomic replacement may have succeeded before an I/O error was reported.
                # Record uncertainty using whichever state is actually readable; never retry implicitly.
                try:
                    self._audit(self.store.load(), actor, action, 'uncertain',
                                reason='state_commit_failed_or_uncertain', details=info, operation_id=op)
                except Exception:
                    pass  # The durable intent remains; host must investigate.
                raise
            self._audit(state, actor, action, 'committed', details=info, operation_id=op)
            self.ledger.write_anchor(state)
            return result

    def add_user(self, user: str, password: str, scope: dict, *, permissions: Any = ('read',),
                 expires_at: str | None = None, principal_id: str | None = None, **authority: Any) -> None:
        user = username(user); scope = validate_scope(scope); permissions = validate_permissions(permissions)
        check_new_password(password)
        def mutate(state: dict) -> None:
            if user in state['accounts']:
                raise ValueError('Account exists; explicitly rotate credentials to reactivate')
            self.store.issue(state, user, password, scope, permissions=permissions, expires_at=expires_at,
                             principal_id=principal_id, must_change=authority.get('actor') is not None)
        self._change('add_user', user, mutate,
                     details={'scope': scope, 'permissions': permissions}, **authority)

    def rotate_password(self, user: str, password: str, *, reactivate: bool = False, **authority: Any) -> None:
        user = username(user); check_new_password(password)
        def mutate(state: dict) -> None:
            account = state['accounts'][user]
            if account['status'] != 'active' and not reactivate:
                raise PermissionError('Explicit reactivation required')
            self._reissue(state, user, password, must_change=authority.get('actor') not in (None, user))
        self._change('reactivate_user' if reactivate else 'rotate_password', user, mutate, **authority)

    def _reissue(self, state: dict, user: str, password: str, *, must_change: bool = False) -> None:
        account = state['accounts'][user]
        self.store.issue(state, user, password, account['scope'], permissions=account['permissions'],
                         expires_at=account['expires_at'], principal_id=account['principal_id'],
                         must_change=must_change)

    def revoke_user(self, user: str, **authority: Any) -> None:
        user = username(user)
        def mutate(state: dict) -> None:
            account = state['accounts'][user]
            if account['status'] != 'active':
                raise ValueError('Account already revoked')
            account['status'] = 'revoked'
        self._change('revoke_user', user, mutate, **authority)

    def _update_account(self, action: str, user: str, field: str, value: Any, **authority: Any) -> None:
        def mutate(state: dict) -> None:
            state['accounts'][user][field] = value
        self._change(action, username(user), mutate, details={field: value}, **authority)

    def set_scope(self, user: str, scope: dict, **authority: Any) -> None:
        self._update_account('set_scope', user, 'scope', validate_scope(scope), **authority)

    def set_permissions(self, user: str, permissions: Any, **authority: Any) -> None:
        self._update_account('set_permissions', user, 'permissions', validate_permissions(permissions), **authority)

    def set_expiry(self, user: str, expires_at: str | None, **authority: Any) -> None:
        if expires_at is not None:
            timestamp_us(expires_at)
        self._update_account('set_expiry', user, 'expires_at', expires_at, **authority)

    def rotate_keys(self, **authority: Any) -> str:
        return self._change('rotate_keys', 'current', self.store.rotate, **authority)

    def revoke_epoch(self, epoch: str, **authority: Any) -> None:
        message_id(epoch)
        self._change('revoke_epoch', epoch, lambda state: self.store.revoke_epoch(state, epoch), **authority)

    def _status(self, state: dict) -> dict:
        return dict(
            revision=state['revision'], current_epoch=state['current_epoch'],
            epochs={k: {f: v[f] for f in ('status', 'created_at', 'ended_at', 'signer_key_id')}
                    for k, v in state['epochs'].items()},
            accounts={k: {f: v[f] for f in ('status', 'scope', 'permissions', 'expires_at',
                                            'principal_id', 'must_change')}
                      for k, v in state['accounts'].items()},
            root_history=[{k: root[k] for k in ('key_id', 'from_seq')} for root in state['roots']],
            ledger=dict(sequence=self.ledger.seq, head=self.ledger.head),
            records=len(self.index.entries), retention=state['retention'],
            approvals=state['approvals'])

    def status(self) -> dict:
        """Operator-only; never returns private keys, tokens or password vaults."""
        with self.store.locked():
            state = self._state()
            result = self._status(state)
            self._audit(state, self._operator_id, 'status', 'allowed')
            return result

    # -- records ------------------------------------------------------------------------------------
    def _folder(self, area: str, epoch: str, *, create: bool = True) -> Path:
        if area not in ('journal', 'audit'):
            raise ValueError('Invalid communication storage area')
        message_id(epoch)
        parent = self.directory / area
        _private_directory(parent)
        path = parent / epoch
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
            sync_directory(parent)
        try:
            _private_directory(path)
        except FileNotFoundError:
            if create:
                raise
            # Epoch directories are lazily created; the ledger detects missing records.
        return path

    def _packages(self, area: str, epoch: str) -> list[Path]:
        folder = self._folder(area, epoch, create=False)
        try:
            return sorted(path for path in folder.iterdir() if path.suffix == '.sldc')
        except FileNotFoundError:
            return []

    def _record_path(self, epoch: str, record_id: str) -> Path:
        return self._folder('journal', epoch, create=False) / f'{record_id}.sldc'

    def _stored_copies(self, state: dict, record_id: str) -> Iterator[tuple[str, Path]]:
        for epoch in state['epochs']:
            path = self._record_path(epoch, record_id)
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            yield epoch, path

    def _append_locked(self, record: dict, epoch: str, entry: dict) -> Path:
        signer = sldc.Ed25519Signer.from_seed(decode_key(entry['signing_seed']))
        package = sldc.new_package('SLAI communication record', extensions={EXTENSION: record,
                                    EPOCH_EXTENSION: {'epoch': epoch}})
        package = sldc.sign_package(package, signer, purpose='authorship')
        path = self._folder('journal', epoch) / f"{record['id']}.sldc"
        return publish_locked(path, package, sldc.x25519_recipient(decode_key(entry['public_key'])))

    @staticmethod
    def _index_entry(record: dict, epoch: str, path: Path) -> dict:
        value = {key: record[key] for key in INDEX_FIELDS}
        value.update(id=record['id'], epoch=epoch,
                     sha256=file_digest(_read_private(path, sldc.MAX_PACKAGE_BYTES)))
        return value

    def _publish_record(self, state: dict, record: dict) -> tuple[Path, dict]:
        """Write the record, or adopt an identical copy left by an interrupted append."""
        record_id = record['id']
        if record_id in self.index.entries or record_id in self.index.removed:
            raise FileExistsError('Duplicate communication ID')
        for epoch, path in self._stored_copies(state, record_id):
            entry = state['epochs'][epoch]
            if entry['status'] in ('revoked', 'destroyed') or self._read_record(path, epoch, entry) != record:
                raise FileExistsError('Duplicate communication ID')
            return path, self._index_entry(record, epoch, path)
        epoch = state['current_epoch']
        path = self._append_locked(record, epoch, state['epochs'][epoch])
        return path, self._index_entry(record, epoch, path)

    @staticmethod
    def _lease(spec: dict | None) -> dict | None:
        """The lease a claim carries: an ID the holder must present, who holds it, and when it lapses."""
        if spec is None:
            return None
        seconds = spec.get('seconds', 60)
        if (set(spec) - {'id', 'holder', 'seconds'} or type(seconds) is not int or not 1 <= seconds <= MAX_LEASE_SECONDS):
            raise ValueError('Invalid delivery lease')
        return {'id': message_id(spec['id']), 'holder': identifier(spec['holder']),
                'expires': round(time.time() + seconds, 3)}

    def append(self, record: dict[str, Any], *, dispatch: bool = False, lease: dict | None = None) -> Path:
        """Durably commit one record. ``dispatch=True`` also records the delivery intent (the first claim)."""
        record = validate_message(record)
        with self.store.locked():
            state = self._state()
            path, indexed = self._publish_record(state, record)
            details = {'record_id': record['id'], 'correlation_id': record['correlation_id'], 'index': indexed}
            if dispatch:
                if lease is not None:
                    details['lease'] = self._lease(lease)
                self._audit(state, record['sender'], 'dispatch', 'intent', operation_id=record['id'], details=details)
            else:
                self._audit(state, record['sender'], 'record', 'committed', details=details)
            return path

    def adopt_interrupted(self, record_id: str, matches: Callable[[dict], bool]) -> dict | None:
        """Commit a record file that an interrupted append left without a ledger entry.

        Only if it verifies and the caller recognises it as the message it is repeating.
        """
        message_id(record_id)
        with self.store.locked():
            state = self._state()
            if record_id in self.index.entries or record_id in self.index.removed:
                return None
            for epoch, path in self._stored_copies(state, record_id):
                entry = state['epochs'][epoch]
                if entry['status'] in ('revoked', 'destroyed'):
                    continue
                record = self._read_record(path, epoch, entry)
                if matches(record):
                    self._audit(state, record['sender'], 'record', 'adopted', details={
                        'record_id': record_id, 'correlation_id': record['correlation_id'],
                        'index': self._index_entry(record, epoch, path)})
                    return record
        return None

    def import_signed_record(self, source: Path, *, source_key: bytes, source_signer: str,
                             approved_sha256: str, apply: bool = False) -> dict:
        """Reconcile one explicitly approved immutable native record; preserve its source."""
        raw = _read_private(source, sldc.MAX_PACKAGE_BYTES)
        if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), approved_sha256):
            raise ValueError('Source differs from the approved inventory')
        if sldc.inspect_package(raw)['container'] != 'encrypted':
            raise ValueError('Expected encrypted source')
        package = sldc.loads_package(raw, private_key=source_key)
        require_trusted(package, source_signer)
        if (package.assets or package.comments or package.document.get('blocks')
                or set(package.document) - {'schema', 'id', 'title', 'language', 'blocks', 'extensions'}):
            raise ValueError('Source contains additional document content')
        extensions = package.document['extensions']
        if set(extensions) - {EXTENSION, EPOCH_EXTENSION} or EXTENSION not in extensions:
            raise ValueError('Unsupported source record')
        record = validate_message(extensions[EXTENSION])
        with self.store.locked():
            state = self._state()
            result, adopted = 'pending', None
            if record['id'] in self.index.removed:
                raise ValueError('Conflicting record identity: it was deliberately removed')
            if record['id'] in self.index.entries:
                existing = self._read_indexed(state, self.index.entries[record['id']])
                result = 'already_present'
            else:
                existing = None
                for epoch, path in self._stored_copies(state, record['id']):
                    existing = self._read_record(path, epoch, state['epochs'][epoch])
                    adopted = (epoch, path)
            if existing is not None and json.dumps(existing, sort_keys=True) != json.dumps(record, sort_keys=True):
                raise ValueError('Conflicting record identity')
            if apply:
                details = dict(record_id=record['id'], source_signer=source_signer,
                               source_sha256=approved_sha256, source_document=package.document['id'])
                op = uuid4().hex
                self._audit(state, self._operator_id, 'import_record', 'intent',
                            operation_id=op, details=details)
                if result == 'pending':
                    if adopted is None:
                        path, indexed = self._publish_record(state, record)
                    else:
                        indexed = self._index_entry(record, *adopted)
                    result = 'imported'
                    details = dict(details, index=indexed)
                self._audit(state, self._operator_id, 'import_record', result,
                            operation_id=op, details=details)
            return {'id': record['id'], 'status': result}

    def _read_record(self, path: Path, epoch: str, entry: dict) -> dict:
        message_id(path.stem)
        return self._decode_record(_read_private(path, sldc.MAX_PACKAGE_BYTES), path.stem, epoch, entry)

    def _decode_record(self, data: bytes, record_id: str, epoch: str, entry: dict) -> dict:
        if entry['status'] in ('revoked', 'destroyed'):
            raise PermissionError('Epoch revoked')
        package = open_encrypted(data, private_key=decode_key(entry['private_key']))
        require_trusted(package, entry['signer_key_id'])
        ext = package.document['extensions']
        record = validate_message(ext[EXTENSION])
        if record['id'] != record_id or ext[EPOCH_EXTENSION] != {'epoch': epoch}:
            raise CommunicationIntegrityError('Record identity/epoch mismatch')
        return record

    def _read_indexed(self, state: dict, indexed: dict) -> dict:
        """Read a committed record; its bytes must be exactly the ones the ledger recorded."""
        path = self._record_path(indexed['epoch'], indexed['id'])
        try:
            data = _read_private(path, sldc.MAX_PACKAGE_BYTES)
        except FileNotFoundError:
            raise CommunicationIntegrityError('A committed communication record is missing') from None
        if file_digest(data) != indexed['sha256']:
            raise CommunicationIntegrityError('A committed communication record was altered')
        return self._decode_record(data, indexed['id'], indexed['epoch'], state['epochs'][indexed['epoch']])

    # -- delivery bookkeeping -----------------------------------------------------------------------
    def _delivery_entry(self, record_id: str) -> dict:
        entry = self.index.entries.get(record_id)
        if entry is None:
            raise KeyError('Communication record is not committed')
        return entry

    @staticmethod
    def _lease_expired(entry: dict) -> bool:
        lease = entry.get('lease')
        return lease is None or lease['expires'] <= time.time()

    def _delivery_event(self, state: dict, record: dict, status: str, **details: Any) -> None:
        self._audit(state, record['sender'], 'dispatch', status, operation_id=record['id'],
                    details={'record_id': record['id'], 'correlation_id': record['correlation_id'], **details})

    def audit_delivery(self, record: dict, status: str, *, lease_id: str | None = None,
                       lease: dict | None = None) -> None:
        """Record one delivery transition (never message bodies).

        A claim ('intent') may carry a new lease. An outcome of a claim must present that claim's lease
        ID: once another worker has claimed the message, the earlier holder is fenced and refused.
        """
        if status not in DELIVERY_STATUSES:
            raise ValueError('Invalid dispatch status')
        with self.store.locked():
            state = self._state()
            entry = self.index.entries.get(record['id'])
            current = entry['delivery'] if entry else None
            if entry is not None and status not in DELIVERY_TRANSITIONS.get(current, frozenset()):
                self._audit(state, record['sender'], 'dispatch_refused', 'denied', operation_id=record['id'],
                            reason='transition', details={'record_id': record['id'], 'from': current, 'to': status})
                raise DeliveryConflict('final' if not DELIVERY_TRANSITIONS.get(current) else 'transition')
            held = entry.get('lease') if entry else None
            if (status != 'intent' and current == 'intent' and held is not None and lease_id != held['id']):
                self._audit(state, record['sender'], 'dispatch_refused', 'denied', operation_id=record['id'],
                            reason='fenced', details={'record_id': record['id'], 'to': status})
                raise DeliveryConflict('held')
            extra = {'lease': self._lease(lease)} if status == 'intent' and lease is not None else {}
            self._delivery_event(state, record, status, **extra)

    def claim_delivery(self, record_id: str, lease: dict, *, idempotent: bool, max_attempts: int = 5) -> str:
        """Atomically claim a recorded message for one (further) dispatch attempt; returns the lease ID.

        Refused (DeliveryConflict) while another claim is live ('held'), after completion ('final'), when
        attempts are exhausted (recorded as 'failed') and, unless the recipient is idempotent, when an earlier
        attempt may already have had its effect ('uncertain': a claim that lapsed or an outcome never recorded).
        """
        message_id(record_id)
        with self.store.locked():
            state = self._state()
            entry = self._delivery_entry(record_id)
            record = {'id': record_id, 'sender': entry['sender'], 'correlation_id': entry.get('correlation_id')}
            current = entry['delivery']
            if current == 'intent':
                if not self._lease_expired(entry) and entry.get('lease') is not None:
                    raise DeliveryConflict('held')
                self._delivery_event(state, record, 'uncertain', reason='lease_lapsed')   # the holder may have acted
                current = 'uncertain'
            if current in ('acknowledged', 'returned', 'failed', 'quarantined'):
                raise DeliveryConflict('final')
            if entry['attempts'] >= max_attempts:
                self._delivery_event(state, record, 'failed', reason='attempts_exhausted')
                raise DeliveryConflict('exhausted')
            if current == 'uncertain' and not idempotent:
                raise DeliveryConflict('uncertain')
            self._delivery_event(state, record, 'intent', lease=self._lease(lease))
            return lease['id']

    def resolve_delivery(self, record_id: str, resolution: str, *, resolver: str, note: str = '') -> None:
        """A trusted operator's decision about a delivery nobody can establish automatically; audited."""
        message_id(record_id); identifier(resolver)
        if resolution not in RESOLUTIONS or not isinstance(note, str) or len(note) > 500:
            raise ValueError('Invalid delivery resolution')
        with self.store.locked():
            state = self._state()
            entry = self._delivery_entry(record_id)
            current = entry['delivery']
            if current == 'intent' and not self._lease_expired(entry):
                raise DeliveryConflict('held')
            if current not in ('intent', 'uncertain', 'quarantined', 'queued', 'not_dispatched'):
                raise DeliveryConflict('final')
            record = {'id': record_id, 'sender': entry['sender'], 'correlation_id': entry.get('correlation_id')}
            self._audit(state, resolver, 'dispatch_resolved', 'committed', operation_id=record_id,
                        details={'record_id': record_id, 'from': current, 'to': resolution, 'note': note})
            self._delivery_event(state, record, resolution, reason='resolved')

    def record_presence(self, record_id: str) -> str:
        """'present', 'removed' (deliberately deleted) or 'absent'. Metadata for trusted hosts."""
        message_id(record_id)
        with self.store.locked():
            self._state()
            if record_id in self.index.entries:
                return 'present'
            return 'removed' if record_id in self.index.removed else 'absent'

    def delivery_state(self, record_id: str) -> dict | None:
        """Trusted-runtime metadata: whether an ID is committed and how far delivery got."""
        message_id(record_id)
        with self.store.locked():
            self._state()
            entry = self.index.entries.get(record_id)
            if entry is None:
                return None
            return {'delivery': entry['delivery'], 'attempts': entry['attempts'],
                    'lease_live': entry['delivery'] == 'intent' and not self._lease_expired(entry)}

    def read_committed(self, record_id: str, *, purpose: str) -> dict | None:
        """Trusted-runtime read of one committed record (idempotency and redelivery); audited."""
        message_id(record_id); identifier(purpose)
        with self.store.locked():
            state = self._state()
            entry = self.index.entries.get(record_id)
            if entry is None:
                return None
            record = self._read_indexed(state, entry)
            self._audit(state, self._operator_id, 'service_read', 'allowed',
                        details={'record_id': record_id, 'purpose': purpose})
            return record

    def undelivered(self, *, sender: str | None = None, limit: int = 100) -> list[dict]:
        """IDs and metadata of recorded messages whose delivery never completed (oldest first)."""
        if type(limit) is not int or not 1 <= limit <= MAX_RESULTS:
            raise ValueError('Invalid limit')
        with self.store.locked():
            self._state()
            result = []
            for entry in self.index.select():
                if entry['delivery'] in UNDELIVERED and (sender is None or entry['sender'] == sender):
                    result.append({key: entry[key] for key in
                                   ('id', 'sender', 'recipient', 'delivery', 'attempts', 'timestamp')})
                    if len(result) == limit:
                        break
            return result

    # -- authentication and sessions ------------------------------------------------------------------
    def _authenticate(self, user: str, password: str, *, action: str, local_reader: bool = False) -> tuple[str, dict]:
        """Throttled password check with the memory-hard step outside the service lock."""
        try:
            actor = username(user)
        except ValueError:
            actor = '<invalid>'
        denied = PermissionError('Communication authentication failed')
        with self.store.locked():
            state = self._state()
            try:
                ticket = self.store.begin_authentication(state, actor, local_reader=local_reader)
            except AuthenticationThrottled as exc:
                if exc.report:
                    self._audit(state, actor, action, 'denied', reason=f'authentication_{exc.reason}')
                raise denied from None
            except (CommunicationIntegrityError, FileNotFoundError):
                self._audit(state, actor, action, 'failed', reason='credential_integrity')
                raise denied from None
        verified = self.store.verify_password(ticket, password)
        with self.store.locked():
            state = self._state()
            try:
                account = self.store.finish_authentication(state, ticket, verified)
            except PermissionError:
                self._audit(state, actor, action, 'denied', reason='authentication_failed')
                raise
        return actor, account

    def _current_account(self, state: dict, user: str, generation: str) -> dict:
        account = state['accounts'].get(user)
        if not account or not account_active(account) or account['generation'] != generation:
            raise PermissionError('Communication authentication failed')
        return account

    def login(self, user: str, password: str, *, identity_token: str | None = None,
              local_reader: bool = False) -> dict:
        """Exchange a passphrase (and, for bound accounts, a verified identity) for a session."""
        actor, account = self._authenticate(user, password, action='login', local_reader=local_reader)
        with self.store.locked():
            state = self._state()
            account = self._current_account(state, actor, account['generation'])
            self._require_identity(state, actor, account, identity_token, 'login')
            token, expires = self.store.create_session(actor, account)
            self._audit(state, actor, 'login', 'allowed')
            return self._session_summary(actor, account, token=token, expires=expires)

    def _verify_principal(self, principal_id: str, identity_token: str | None) -> None:
        if self._identity_verifier is None or not identity_token:
            raise PermissionError('This account requires a verified SLAI identity')
        identity = self._identity_verifier(identity_token)
        if (not getattr(identity, 'verified', False) or identity.principal_id != principal_id
                or identity.actor_type != 'human'):
            raise PermissionError('Verified identity does not match this account')

    @staticmethod
    def _session_summary(user: str, account: dict, **extra: Any) -> dict:
        return dict(user=user, permissions=list(account['permissions']), scope=deepcopy(account['scope']),
                    must_change=account['must_change'], **extra)

    def _require_identity(self, state: dict, actor: str, account: dict, identity_token: str | None,
                          action: str) -> None:
        """A passphrase alone never uses an account that is bound to a SLAI identity."""
        if account['principal_id'] is None:
            return
        try:
            self._verify_principal(account['principal_id'], identity_token)
        except Exception:
            self._audit(state, actor, action, 'denied', reason='identity_verification_failed')
            raise PermissionError('Communication authentication failed') from None

    def _session(self, state: dict, token: str, permission: str | None, action: str) -> tuple[str, dict]:
        """Resolve a session against current state and require one permission; audit refusals."""
        try:
            user, account = self.store.resolve_session(state, token)
        except PermissionError:
            if self._report_invalid_session():
                self._audit(state, '<session>', action, 'denied', reason='invalid_session')
            raise
        if permission is not None and (account['must_change'] or permission not in account['permissions']):
            self._audit(state, user, action, 'denied',
                        reason='password_change_required' if account['must_change'] else 'permission_missing')
            raise PermissionError('Not permitted for this account')
        return user, account

    def _report_invalid_session(self) -> bool:
        """Bound ledger growth when something replays dead or random tokens (20 per minute)."""
        now = time.monotonic()
        window, count = self._invalid_sessions
        if now - window >= 60:
            window, count = now, 0
        self._invalid_sessions = (window, count + 1)
        if count == 20:
            logger.warning('Repeated invalid communication sessions; further attempts are not audited this minute')
        return count < 20

    def session_info(self, token: str) -> dict:
        with self.store.locked():
            state = self._state()
            user, account = self._session(state, token, None, 'session')
            return self._session_summary(user, account)

    def logout(self, token: str) -> None:
        with self.store.locked():
            state = self._state()
            user, _ = self._session(state, token, None, 'logout')
            self.store.end_sessions(token=token)
            self._audit(state, user, 'logout', 'allowed')

    def end_user_sessions(self, user: str, **authority: Any) -> None:
        user = username(user)
        self._change('end_sessions', user, lambda state: self.store.end_sessions(user=user), **authority)

    def change_password(self, user: str, password: str, new_password: str, *,
                        identity_token: str | None = None) -> None:
        """Self-service change; requires the current passphrase and revokes existing sessions."""
        check_new_password(new_password)
        if new_password == password:
            raise ValueError('The new passphrase must differ')
        actor, account = self._authenticate(user, password, action='change_password')
        with self.store.locked():
            state = self._state()
            self._require_identity(state, actor, self._current_account(state, actor, account['generation']),
                                   identity_token, 'change_password')
        def current(state: dict) -> None:
            self._current_account(state, actor, account['generation'])
        self._change('change_password', actor, lambda state: self._reissue(state, actor, new_password),
                     actor=actor, precheck=current)

    # -- queries ------------------------------------------------------------------------------------
    def _query_filters(self, scope: dict, *, agent: str | None = None, session: str | None = None,
                       kind: str | None = None, sender: str | None = None, recipient: str | None = None,
                       task: str | None = None, correlation: str | None = None,
                       classification: str | None = None, record_id: str | None = None,
                       since: str | None = None, until: str | None = None, order: str = 'asc') -> dict:
        exact = dict(sender=sender, recipient=recipient, task_id=task, correlation_id=correlation,
                     classification=classification, id=record_id, session_id=session, kind=kind)
        exact = {key: value for key, value in exact.items() if value is not None}
        for value in exact.values():
            identifier(value)
        if record_id is not None:
            message_id(record_id)
        if classification is not None and classification not in CLASSIFICATIONS:
            raise ValueError('Invalid classification')
        if agent is not None:
            identifier(agent)
        if kind is not None and kind not in KINDS:
            raise ValueError('Invalid kind')
        if order not in ('asc', 'desc'):
            raise ValueError('Invalid order')
        # Disallow explicitly out-of-scope filters, even if the journal is empty.
        for field, query in [('agents', agent), ('sessions', session), ('kinds', kind),
                             ('classifications', classification), ('tasks', task)]:
            if query is not None and scope[field] != ['*'] and query not in scope[field]:
                raise PermissionError('Requested filter outside scope')
        if any(not values for values in scope.values()):
            raise PermissionError('Account has no read scope')
        return dict(exact=exact, agent=agent, descending=order == 'desc',
                    since=None if since is None else timestamp_us(since),
                    until=None if until is None else timestamp_us(until))

    def _select(self, state: dict, actor: str, scope: dict, query: dict, limit: int, after: str | None,
                authorize_read: Callable[[str, dict], bool] | None) -> dict:
        """Scope AND filters AND optional policy, decided on committed metadata before decryption."""
        if type(limit) is not int or not 1 <= limit <= MAX_RESULTS:
            raise ValueError('Invalid limit')
        position, watermark = None, self.ledger.seq
        if after is not None:
            match = _CURSOR.fullmatch(after)
            if not match:
                raise ValueError('Invalid cursor')
            watermark, position = int(match.group(1)), (int(match.group(2)), match.group(3))
        result = dict(records=[], next_cursor=None, metadata={}, scope_filtered=0, policy_filtered=0)
        if 'id' in query['exact']:
            found = self.index.entries.get(query['exact']['id'])
            candidates: Any = [found] if found and position is None else []
        else:
            candidates = self.index.select(descending=query['descending'], after=position,
                                           since=query['since'], until=query['until'])
        last = None
        for entry in candidates:
            if entry['seq'] > watermark:
                continue  # committed after the first page: keeps pagination stable
            if state['epochs'][entry['epoch']]['status'] in ('revoked', 'destroyed'):
                continue
            if not scope_allows(scope, entry):
                result['scope_filtered'] += 1
                continue
            if query['agent'] is not None and query['agent'] not in (entry['sender'], entry['recipient']):
                continue
            if any(entry[key] != value for key, value in query['exact'].items()):
                continue
            if query['since'] is not None and entry['ts'] < query['since']:
                continue
            if query['until'] is not None and entry['ts'] > query['until']:
                continue
            record = self._read_indexed(state, entry)
            if authorize_read is not None and authorize_read(actor, deepcopy(record)) is not True:
                result['policy_filtered'] += 1
                continue
            if len(result['records']) == limit:
                result['next_cursor'] = f'c1.{watermark}.{last[0]}.{last[1]}'
                break
            result['records'].append(record)
            result['metadata'][record['id']] = dict(epoch=entry['epoch'], delivery=entry['delivery'],
                                                    sha256=entry['sha256'], integrity='verified')
            last = (entry['ts'], entry['id'])
        return result

    def _disclose(self, state: dict, actor: str, action: str, operation: str,
                  select: Callable[[], dict]) -> dict:
        """Run a selection and commit its audit before anything is returned."""
        try:
            result = select()
        except PermissionError:
            self._audit(state, actor, action, 'denied', reason='scope_or_policy_denied', operation_id=operation)
            raise
        except Exception:
            self._audit(state, actor, action, 'failed', reason='query_or_integrity_failure', operation_id=operation)
            raise
        filtered = {key: result.pop(key) for key in ('scope_filtered', 'policy_filtered')}
        # Audit the exact returned record IDs, not payloads. If persistence fails, nothing returns.
        self._audit(state, actor, action, 'allowed', details={
            'count': len(result['records']), 'record_ids': [r['id'] for r in result['records']], **filtered},
            operation_id=operation)
        return result

    def view(self, user: str, password: str, *, limit: int = 100, after: str | None = None,
             local_reader: bool = False, identity_token: str | None = None,
             authorize_read: Callable[[str, dict], bool] | None = None, **filters: Any) -> dict:
        """Authenticate on every request; scope AND query AND optional governance policy.

        Returns at most ``limit`` verified records in chronological order after a
        successful audit. No denied-record counts are exposed. An adapter may
        supply a policy callback; it receives only already-scoped records.
        """
        actor, account = self._authenticate(user, password, action='view', local_reader=local_reader)
        with self.store.locked():
            state = self._state(); op = uuid4().hex
            account = self._current_account(state, actor, account['generation'])
            self._require_identity(state, actor, account, identity_token, 'view')
            if account['must_change'] or 'read' not in account['permissions']:
                self._audit(state, actor, 'view', 'denied', reason='permission_missing', operation_id=op)
                raise PermissionError('Not permitted for this account')
            self._audit(state, actor, 'view', 'authenticated', operation_id=op)
            return self._disclose(state, actor, 'view', op, lambda: self._select(
                state, actor, account['scope'], self._query_filters(account['scope'], **filters),
                limit, after, authorize_read))

    def search(self, token: str, *, limit: int = 50, after: str | None = None,
               authorize_read: Callable[[str, dict], bool] | None = None, **filters: Any) -> dict:
        """view() for an authenticated session; scope and permissions are read from current state."""
        with self.store.locked():
            state = self._state()
            actor, account = self._session(state, token, 'read', 'view')
            return self._disclose(state, actor, 'view', uuid4().hex, lambda: self._select(
                state, actor, account['scope'], self._query_filters(account['scope'], **filters),
                limit, after, authorize_read))

    def export(self, token: str, passphrase: str, *, limit: int = MAX_RESULTS,
               authorize_read: Callable[[str, dict], bool] | None = None, **filters: Any) -> dict:
        """Scoped records as a signed SLDC package encrypted to a passphrase the requester chooses.

        The passphrase key derivation runs outside the service lock; the session is
        checked again and the disclosure audited before the package is returned.
        """
        check_new_password(passphrase)
        op = uuid4().hex
        with self.store.locked():
            state = self._state()
            actor, account = self._session(state, token, 'export', 'export')
            generation, scope = account['generation'], deepcopy(account['scope'])
            try:
                result = self._select(state, actor, scope, self._query_filters(scope, **filters),
                                      limit, None, authorize_read)
                if result['next_cursor'] is not None:
                    raise ValueError('Export exceeds the record limit; narrow the filters')
            except PermissionError:
                self._audit(state, actor, 'export', 'denied', reason='scope_or_policy_denied', operation_id=op)
                raise
            except Exception:
                self._audit(state, actor, 'export', 'failed', reason='query_or_integrity_failure', operation_id=op)
                raise
            records = result['records']
            root, signer = self.store.root_pin, self.store.root_signer
        value = dict(schema=EXPORT_SCHEMA, exported_at=utc(), exported_by=actor, root=root, records=records)
        package = sldc.new_package('SLAI communication export', extensions={EXPORT_EXTENSION: value})
        package = sldc.sign_package(package, signer, purpose='authorship')
        data = sldc.dumps_package(package, recipients=[sldc.password_recipient(passphrase)])
        with self.store.locked():
            state = self._state()
            actor, account = self._session(state, token, 'export', 'export')
            self._current_account(state, actor, generation)
            if account['scope'] != scope:
                self._audit(state, actor, 'export', 'denied', reason='scope_changed', operation_id=op)
                raise PermissionError('Permissions changed during the export')
            # Records removed or revoked while the package was being sealed are not disclosed.
            for record in records:
                entry = self.index.entries.get(record['id'])
                if entry is None or state['epochs'][entry['epoch']]['status'] in ('revoked', 'destroyed'):
                    self._audit(state, actor, 'export', 'denied', reason='records_withdrawn', operation_id=op)
                    raise PermissionError('Records were withdrawn during the export')
            self._audit(state, actor, 'export', 'allowed', operation_id=op, details={
                'count': len(records), 'record_ids': [r['id'] for r in records], 'sha256': file_digest(data)})
        return {'package': data, 'count': len(records), 'sha256': file_digest(data)}

    # -- audit reading ------------------------------------------------------------------------------
    def _legacy_events(self, state: dict) -> Iterator[tuple[str, dict]]:
        """Per-file audit events written before the upgrade to the chained ledger."""
        for epoch in sorted(state['epochs']):
            for path in self._packages('audit', epoch):
                message_id(path.stem)
                package = open_encrypted(_read_private(path, sldc.MAX_PACKAGE_BYTES),
                                         private_key=decode_key(state['epochs'][epoch]['audit_private_key']))
                require_trusted(package, *(root['key_id'] for root in state['roots']))
                event = package.document['extensions'][AUDIT_EXTENSION]
                if event['schema'] != 'slai.communication-audit.v2' or event['id'] != path.stem or event['epoch'] != epoch:
                    raise CommunicationIntegrityError('Audit identity mismatch')
                yield f'legacy/{epoch}/{path.stem}', event

    def _audit_page(self, state: dict, limit: int, after: str | None, newest_first: bool) -> dict:
        if type(limit) is not int or not 1 <= limit <= MAX_RESULTS:
            raise ValueError('Invalid limit')
        events: list[dict] = []
        cursor = None
        if after is not None and not (after.startswith('legacy/') or after.isdigit()):
            raise ValueError('Invalid cursor')
        if state.get('legacy_audit') and not newest_first and (after is None or after.startswith('legacy/')):
            for position, event in self._legacy_events(state):
                if after is not None and position <= after:
                    continue
                if len(events) == limit:
                    return {'events': events, 'next_cursor': cursor}
                events.append(event); cursor = position
            after = None
        if newest_first:
            first = self.ledger.seq if after is None else int(after) - 1
            sequence: range = range(min(first, self.ledger.seq), -1, -1)
        else:
            first = 0 if after is None or after.startswith('legacy/') else int(after) + 1
            sequence = range(first, self.ledger.seq + 1)
        for seq in sequence:
            if len(events) == limit:
                return {'events': events, 'next_cursor': cursor}
            events.append(self.ledger.read(state, seq)); cursor = str(seq)
        return {'events': events, 'next_cursor': None}

    def _read_audit(self, state: dict, actor: str, limit: int, after: str | None, newest_first: bool,
                    redact: bool) -> dict:
        try:
            result = self._audit_page(state, limit, after, newest_first)
        except Exception:
            self._audit(state, actor, 'read_audit', 'failed', reason='integrity_failure')
            raise
        self._audit(state, actor, 'read_audit', 'allowed', details={
            'count': len(result['events']), 'event_ids': [e['id'] for e in result['events']]})
        if redact:  # auditors see what happened to which record, not its routing metadata
            for event in result['events']:
                event['details'] = {k: v for k, v in event['details'].items() if k != 'index'}
        return result

    def read_audit(self, *, limit: int = 100, after: str | None = None, newest_first: bool = False) -> dict:
        """Operator only; audit reads are themselves audited before returning."""
        with self.store.locked():
            state = self._state()
            return self._read_audit(state, self._operator_id, limit, after, newest_first, False)

    def session_audit(self, token: str, *, limit: int = 50, after: str | None = None) -> dict:
        """Newest-first audit for a session holding audit.read."""
        with self.store.locked():
            state = self._state()
            actor, _ = self._session(state, token, 'audit.read', 'read_audit')
            return self._read_audit(state, actor, limit, after, True, True)

    # -- backup fingerprint -------------------------------------------------------------------------
    def _backup_files(self, state: dict) -> Iterator[Path]:
        """Everything a restore needs except machine credentials; derived index and sessions excluded."""
        yield self.directory / 'state.sldc'
        accounts = self.directory / 'accounts'
        for user, account in state['accounts'].items():
            if not self.store.vault_path(user, account['generation']).is_file():
                raise ValueError('Referenced credential vault missing')
        yield from sorted(accounts.glob('*.sldc'), key=lambda item: item.name)
        for area in ('audit', 'journal'):
            root = self.directory / area
            for folder in sorted(root.iterdir(), key=lambda item: item.name):
                chain = area == 'audit' and is_segment(folder.name)
                if not chain and folder.name not in state['epochs']:
                    raise ValueError('Unexpected archive epoch directory')
                _private_directory(folder)
                for path in sorted(folder.iterdir(), key=lambda item: item.name):
                    if path.suffix == '.sldc':
                        yield path

    def backup_checkpoint(self, expected: str | None = None) -> str:
        """Fingerprint an exact, quiescent service backup under the journal lock; writes nothing.

        The operator retains the expected digest in independently protected storage.
        Never return file names, encrypted contents, account names or key material.
        """
        with self.store.locked():
            state = self.store.load()
            digest = hashlib.sha256(b'SLAI communication backup v2\0')
            def include(name: str, data: bytes) -> None:
                encoded = name.encode('utf-8')
                digest.update(len(encoded).to_bytes(8, 'big'))
                digest.update(encoded)
                digest.update(hashlib.sha256(data).digest())

            include('service.env', _read_private(self.store.credentials_path, 4096))
            for path in self._backup_files(state):
                include(path.relative_to(self.directory).as_posix(),
                        _read_private(path, sldc.MAX_PACKAGE_BYTES))
            actual = digest.hexdigest()
            if expected is not None and not hmac.compare_digest(expected, actual):
                raise ValueError('Service backup differs from the independent checkpoint')
            return actual

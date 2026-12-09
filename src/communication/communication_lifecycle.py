"""Upgrade, integrity verification, recovery, retention, deletion, key migration and backup.

Mixed into CommunicationJournal: these operations share its lock, ledger and
index so that no second writer of the service directory exists.
"""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from logs.logger import get_logger
from src.utils import sldc
from .communication_index import CommunicationIndex
from .communication_ledger import Ledger, file_digest, is_segment
from .communication_security import (STATE_SCHEMA, LEGACY_STATE_SCHEMA, _private_directory, _read_private,
                                     check_new_password, decode_key, open_encrypted, require_trusted,
                                     sync_directory, utc, validate_scope, write_private_bytes, write_signed)
from .communication_types import (CLASSIFICATIONS, EXTENSION, KINDS, CommunicationIntegrityError, identifier,
                                  message_id, timestamp_us, validate_message)

logger = get_logger('SLAI Communication Lifecycle')

TOMBSTONE_EXTENSION = 'slai.communication-tombstones'
HOLD_TYPES = ('agent', 'session', 'task', 'record', 'all')
REMOVAL_BATCH = 500
_DAY_US = 86_400_000_000


def validate_rule(rule: dict) -> dict:
    if type(rule) is not dict or set(rule) != {'classification', 'kind', 'max_age_days'}:
        raise ValueError('A retention rule needs classification, kind and max_age_days')
    if rule['classification'] != '*' and rule['classification'] not in CLASSIFICATIONS:
        raise ValueError('Unknown classification')
    if rule['kind'] != '*' and rule['kind'] not in KINDS:
        raise ValueError('Unknown message kind')
    if type(rule['max_age_days']) is not int or not 1 <= rule['max_age_days'] <= 36_500:
        raise ValueError('max_age_days must be 1–36500')
    return dict(rule)


def retention_days(rules: list[dict], entry: dict) -> int | None:
    """The most specific matching rule applies; among equally specific ones the shortest."""
    matches = [((rule['classification'] != '*') + (rule['kind'] != '*'), -rule['max_age_days'])
               for rule in rules
               if rule['classification'] in ('*', entry['classification'])
               and rule['kind'] in ('*', entry['kind'])]
    return -max(matches)[1] if matches else None


def holds_on(holds: dict, entry: dict) -> list[str]:
    values = {'agent': (entry['sender'], entry['recipient']), 'session': (entry['session_id'],),
              'task': (entry['task_id'],), 'record': (entry['id'],)}
    return sorted(key for key, hold in holds.items()
                  if hold['type'] == 'all' or hold['value'] in values[hold['type']])


class LifecycleOperations:
    """Requires the attributes and helpers of CommunicationJournal."""

    def _authorized(self, state: dict, actor: str, action: str, precheck: Any) -> None:
        if precheck is None:
            return
        try:
            precheck(state)
        except PermissionError:
            self._audit(state, actor, action, 'denied', reason='authorization')
            raise

    # -- retention rules and legal holds ------------------------------------------------------------
    def set_retention(self, rules: list[dict], **authority: Any) -> None:
        rules = [validate_rule(rule) for rule in rules]
        if len(rules) > 128:
            raise ValueError('Too many retention rules')
        def mutate(state: dict) -> None:
            state['retention']['rules'] = rules
        self._change('set_retention', 'retention', mutate, details={'rules': rules}, **authority)

    def place_hold(self, hold_type: str, value: str, reason: str, **authority: Any) -> str:
        if hold_type not in HOLD_TYPES:
            raise ValueError('Unknown hold type')
        if hold_type == 'record':
            message_id(value)
        elif hold_type != 'all':
            identifier(value)
        else:
            value = '*'
        if not isinstance(reason, str) or not 1 <= len(reason) <= 500:
            raise ValueError('A hold needs a reason of 1–500 characters')
        hold_id = uuid4().hex
        def mutate(state: dict) -> str:
            state['retention']['holds'][hold_id] = dict(type=hold_type, value=value, reason=reason,
                                                        placed_by=authority.get('actor') or self._operator_id,
                                                        placed_at=utc())
            return hold_id
        return self._change('place_hold', hold_id, mutate, details={'type': hold_type, 'value': value},
                            **authority)

    def release_hold(self, hold_id: str, **authority: Any) -> None:
        message_id(hold_id)
        def mutate(state: dict) -> None:
            del state['retention']['holds'][hold_id]
        self._change('release_hold', hold_id, mutate, **authority)

    # -- deletion -----------------------------------------------------------------------------------
    def _unlink_records(self, state: dict, record_ids: list[str]) -> None:
        folders: set[Path] = set()
        for record_id in record_ids:
            for _, path in list(self._stored_copies(state, record_id)):
                path.unlink(missing_ok=True)
                folders.add(path.parent)
        for folder in folders:
            sync_directory(folder)

    def _remove(self, state: dict, action: str, record_ids: list[str], actor: str, reason: str) -> None:
        """Decide in the ledger first (hides the records at once), delete, then confirm."""
        for start in range(0, len(record_ids), REMOVAL_BATCH):
            batch = record_ids[start:start + REMOVAL_BATCH]
            op = uuid4().hex
            self._audit(state, actor, action, 'intent', operation_id=op,
                        details={'record_ids': batch, 'reason': reason})
            self._unlink_records(state, batch)
            self._audit(state, actor, action, 'committed', operation_id=op, details={'record_ids': batch})
        if record_ids:
            # Superseded snapshots still carry the removed records' routing metadata.
            self.index.drop_snapshots(self.directory)
            self.index.save(state, self.ledger)
            self.ledger.write_anchor(state)

    def _removal(self, action: str, choose: Any, *, apply: bool, reason: str, actor: str | None = None,
                 precheck: Any = None) -> dict:
        with self.store.locked():
            state = self._state()
            actor = actor or self._operator_id
            self._authorized(state, actor, action, precheck)
            selected, held = [], []
            for entry in choose(state):
                (held if holds_on(state['retention']['holds'], entry) else selected).append(entry['id'])
            if apply:
                self._remove(state, action, selected, actor, reason)
            else:
                self._audit(state, actor, action, 'preview',
                            details={'candidates': len(selected), 'held': len(held)})
            return {'candidates': selected, 'held': held, 'applied': apply}

    def purge(self, *, apply: bool = False, now: str | None = None, **authority: Any) -> dict:
        """Apply retention rules. Without apply=True this only reports what would be removed."""
        reference = timestamp_us(now or utc())
        if reference > timestamp_us(utc()) and apply:
            raise ValueError('Retention cannot be applied using a future reference time')
        def choose(state: dict) -> Iterator[dict]:
            rules = state['retention']['rules']
            for entry in list(self.index.select()):
                days = retention_days(rules, entry)
                if days is not None and entry['ts'] < reference - days * _DAY_US:
                    yield entry
        return self._removal('purge', choose, apply=apply, reason='retention_expired', **authority)

    def erase(self, record_ids: list[str], reason: str, *, apply: bool = False, **authority: Any) -> dict:
        """Deliberate deletion (for example a data-subject request). Legal holds still apply."""
        wanted = [message_id(value) for value in dict.fromkeys(record_ids)]
        identifier(reason)  # a ticket or request reference, never free text about a person
        def choose(state: dict) -> Iterator[dict]:
            for record_id in wanted:
                if record_id in self.index.entries:
                    yield self.index.entries[record_id]
        return self._removal('erase', choose, apply=apply, reason=reason, **authority)

    def find_subject_records(self, term: str, **authority: Any) -> list[str]:
        """IDs of readable records whose content mentions ``term`` (data-subject requests).

        The term itself is never written to the audit ledger.
        """
        if not isinstance(term, str) or not 3 <= len(term) <= 200:
            raise ValueError('Search term must be 3–200 characters')
        needle = term.casefold()
        with self.store.locked():
            state = self._state()
            actor = authority.get('actor') or self._operator_id
            self._authorized(state, actor, 'subject_search', authority.get('precheck'))
            found = []
            for entry in list(self.index.select()):
                if state['epochs'][entry['epoch']]['status'] in ('revoked', 'destroyed'):
                    continue
                record = self._read_indexed(state, entry)
                if needle in json.dumps(record, ensure_ascii=False).casefold():
                    found.append(record['id'])
            self._audit(state, actor, 'subject_search', 'allowed',
                        details={'count': len(found), 'record_ids': found[:REMOVAL_BATCH]})
            return found

    def export_tombstones(self, destination: Path) -> int:
        """Keep outside backups: after any restore, reconcile so deleted records stay deleted."""
        with self.store.locked():
            state = self._state()
            value = dict(schema='slai.communication-tombstones.v1', created_at=utc(),
                         record_ids=sorted(self.index.removed))
            write_signed(Path(destination).absolute(), 'SLAI communication tombstones', TOMBSTONE_EXTENSION,
                         value, self.store.root_signer, self.store.state_recipient)
            self._audit(state, self._operator_id, 'export_tombstones', 'committed',
                        details={'count': len(value['record_ids'])})
            return len(value['record_ids'])

    def reconcile_tombstones(self, source: Path, *, apply: bool = False) -> dict:
        package = open_encrypted(_read_private(Path(source).absolute(), sldc.MAX_PACKAGE_BYTES),
                                 private_key=self.store._state_private)
        require_trusted(package, self.store.root_pin)
        ids = [message_id(v) for v in package.document['extensions'][TOMBSTONE_EXTENSION]['record_ids']]
        return self.erase(ids, 'restore-reconciliation', apply=apply)

    # -- historical key migration -------------------------------------------------------------------
    def rewrap_epoch(self, epoch: str, *, actor: str | None = None, precheck: Any = None) -> int:
        """Move an old epoch's records to the current keys, keeping identity and content.

        Each source must still match the digest committed when it was written, so
        material forged with a compromised epoch key is refused, not laundered.
        """
        message_id(epoch)
        with self.store.locked():
            state = self._state()
            actor = actor or self._operator_id
            self._authorized(state, actor, 'rewrap_epoch', precheck)
            entry = state['epochs'][epoch]
            if epoch == state['current_epoch'] or entry['status'] == 'destroyed':
                raise ValueError('Only a readable, inactive epoch can be migrated')
            if entry['status'] == 'revoked' and actor != self._operator_id:
                # Revocation quarantines records and needs two people; one person must not undo it.
                self._audit(state, actor, 'rewrap_epoch', 'denied', reason='revoked_epoch', details={'epoch': epoch})
                raise PermissionError('Only a service operator can bring back records of a revoked epoch')
            targets = [item for item in self.index.entries.values() if item['epoch'] == epoch]
            op = uuid4().hex
            self._audit(state, actor, 'rewrap_epoch', 'intent', operation_id=op,
                        details={'epoch': epoch, 'count': len(targets)})
            current = state['current_epoch']
            readable = dict(entry, status='retired')  # operator-authorised read of a revoked epoch
            for item in targets:
                old = self._record_path(epoch, item['id'])
                data = _read_private(old, sldc.MAX_PACKAGE_BYTES)
                if file_digest(data) != item['sha256']:
                    raise CommunicationIntegrityError('A committed communication record was altered')
                record = self._decode_record(data, item['id'], epoch, readable)
                new = self._record_path(current, item['id'])
                if not new.exists():
                    new = self._append_locked(record, current, state['epochs'][current])
                elif self._read_record(new, current, state['epochs'][current]) != record:
                    raise CommunicationIntegrityError('Conflicting migrated record')
                self._audit(state, actor, 'rewrap_record', 'committed', operation_id=op,
                            details={'record_id': item['id'], 'index': self._index_entry(record, current, new)})
                old.unlink()
                sync_directory(old.parent)
            self._audit(state, actor, 'rewrap_epoch', 'committed', operation_id=op,
                        details={'epoch': epoch, 'count': len(targets)})
            self.ledger.write_anchor(state)
            return len(targets)

    def destroy_epoch(self, epoch: str, **authority: Any) -> None:
        """Crypto-erase an inactive epoch's record key once no committed record depends on it."""
        message_id(epoch)
        def mutate(state: dict) -> None:
            if any(item['epoch'] == epoch for item in self.index.entries.values()):
                raise ValueError('Epoch still holds committed records; migrate or delete them first')
            self.store.destroy_epoch(state, epoch)
        self._change('destroy_epoch', epoch, mutate, **authority)

    def rotate_root(self, *, actor: str | None = None, precheck: Any = None) -> str:
        """New root signing and state-encryption keys. All sessions end; re-pin the returned value."""
        with self.store.locked():
            state = self._state()
            actor = actor or self._operator_id
            self._authorized(state, actor, 'rotate_root', precheck)
            op = uuid4().hex
            self._audit(state, actor, 'rotate_root', 'intent', operation_id=op,
                        details={'previous': self.store.root_pin})
            state['revision'] += 1
            pin = self.store.rotate_root(state, from_seq=self.ledger.seq + 1)
            self.index.drop_snapshots(self.directory)  # signed by the previous root
            self._audit(state, actor, 'rotate_root', 'committed', operation_id=op, details={'root': pin})
            self.ledger.write_anchor(state)
            return pin

    def root_successions(self) -> list[bytes]:
        """Signed statements that let a holder of an older pin authenticate the newer one."""
        with self.store.locked():
            state = self.store.load()
            return [base64.b64decode(root['succession']) for root in state['roots'] if root['succession']]

    # -- verification and recovery ------------------------------------------------------------------
    def _journal_files(self, state: dict) -> Iterator[tuple[str, Path]]:
        for folder in (self.directory / 'journal').iterdir():
            if folder.name not in state['epochs']:
                raise CommunicationIntegrityError('Unexpected archive epoch directory')
            for path in self._packages('journal', folder.name):
                yield folder.name, path

    def _legacy_digest(self, state: dict) -> dict:
        digest = hashlib.sha256()
        count = 0
        for epoch in sorted(state['epochs']):
            for path in self._packages('audit', epoch):
                digest.update(f'{epoch}/{path.name}'.encode('ascii'))
                digest.update(hashlib.sha256(_read_private(path, sldc.MAX_PACKAGE_BYTES)).digest())
                count += 1
        return {'count': count, 'sha256': digest.hexdigest()}

    def verify(self, *, deep: bool = True, anchor: dict | None = None, **authority: Any) -> dict:
        """Re-verify everything from the first ledger entry, ignoring caches and snapshots."""
        with self.store.locked():
            state = self.store.load()
            if authority.get('precheck') is not None:
                self._sync(state)
                self._authorized(state, authority.get('actor') or self._operator_id, 'verify',
                                 authority['precheck'])
            problems: list[str] = []
            ledger = Ledger(self.store, anchor_dir=self.ledger.anchor_dir)
            index = CommunicationIndex()
            chain_ok = True
            try:
                ledger.refresh(state, index.apply)
                for path in ledger.anchor_files():
                    ledger.match_anchor(state, ledger.read_anchor(state, path))
                if anchor is not None:
                    ledger.match_anchor(state, anchor)
            except CommunicationIntegrityError as exc:
                problems.append(str(exc)); chain_ok = False
            orphans: list[str] = []
            if chain_ok:
                for entry in index.entries.values():
                    try:
                        path = self._record_path(entry['epoch'], entry['id'])
                        data = _read_private(path, sldc.MAX_PACKAGE_BYTES)
                        if file_digest(data) != entry['sha256']:
                            problems.append(f"record {entry['id']} was altered")
                        elif deep and state['epochs'][entry['epoch']]['status'] not in ('revoked', 'destroyed'):
                            self._decode_record(data, entry['id'], entry['epoch'], state['epochs'][entry['epoch']])
                    except FileNotFoundError:
                        problems.append(f"record {entry['id']} is missing")
                    except (ValueError, PermissionError) as exc:
                        problems.append(f"record {entry['id']} is unreadable ({type(exc).__name__})")
                for epoch, path in self._journal_files(state):
                    entry = index.entries.get(path.stem)
                    if entry is None or entry['epoch'] != epoch:
                        orphans.append(f'{epoch}/{path.stem}')
                problems.extend(f'removal of {record_id} is unfinished' for record_id in index.pending_removal)
            for user, account in state['accounts'].items():
                if account['status'] == 'active':
                    try:
                        self.store._read_vault(user, account)
                    except (ValueError, OSError):
                        problems.append(f'credential vault of {user} is missing or altered')
            if state['legacy_audit'] and self._legacy_digest(state) != state['legacy_audit']:
                problems.append('pre-upgrade audit events were altered or removed')
            report = dict(ok=not problems, problems=problems, orphans=orphans, records=len(index.entries),
                          events=ledger.seq + 1, head=ledger.head, anchors=len(ledger.anchor_files()))
            if chain_ok:
                self._sync(state)
                self._audit(state, authority.get('actor') or self._operator_id, 'verify',
                            'allowed' if report['ok'] else 'failed',
                            details={'problems': len(problems), 'orphans': len(orphans)})
            else:
                logger.error(f'Verification failed; the ledger cannot be extended: {problems[0]}')
            return report

    def anchor(self) -> dict:
        """A checkpoint to retain independently; pass it back to verify(anchor=...)."""
        with self.store.locked():
            state = self._state()
            self.ledger.write_anchor(state)
            return self.ledger.anchor_value(state)

    def recover(self, *, apply: bool = False) -> dict:
        """Finish interrupted removals and reconcile record files the ledger does not reference."""
        with self.store.locked():
            state = self._state()
            report = dict(unfinished_removals=sorted(self.index.pending_removal), adopted=[],
                          discarded=[], refused=[], applied=apply)
            if apply and self.index.pending_removal:
                pending = sorted(self.index.pending_removal)
                self._unlink_records(state, pending)
                self._audit(state, self._operator_id, 'purge', 'committed', details={'record_ids': pending})
            for epoch, path in list(self._journal_files(state)):
                record_id = path.stem
                current = self.index.entries.get(record_id)
                if current is not None and current['epoch'] == epoch:
                    continue
                if current is not None or record_id in self.index.removed:
                    if current is not None:
                        self._read_indexed(state, current)  # keep the old copy unless the new one is sound
                    report['discarded'].append(record_id)
                    if apply and path.exists():
                        path.unlink()
                        sync_directory(path.parent)
                    continue
                try:
                    record = self._read_record(path, epoch, state['epochs'][epoch])
                except (ValueError, PermissionError, OSError):
                    report['refused'].append(record_id)
                    continue
                report['adopted'].append(record_id)
                if apply:
                    self._audit(state, self._operator_id, 'record', 'adopted', details={
                        'record_id': record_id, 'index': self._index_entry(record, epoch, path)})
            self._audit(state, self._operator_id, 'recover', 'committed' if apply else 'preview',
                        details={key: len(report[key]) for key in ('adopted', 'discarded', 'refused')})
            return report

    def rebuild_index(self) -> int:
        """Discard snapshots and derive the index again from the whole ledger."""
        with self.store.locked():
            state = self.store.load()
            self.index.drop_snapshots(self.directory)
            self.index.clear(); self.ledger.reset()
            self._sync(state)
            self.index.save(state, self.ledger)
            self._audit(state, self._operator_id, 'rebuild_index', 'committed',
                        details={'records': len(self.index.entries)})
            return len(self.index.entries)

    # -- backup -------------------------------------------------------------------------------------
    def _copy_service(self, destination: Path, files: Iterator[Path]) -> int:
        destination.mkdir(mode=0o700, parents=False, exist_ok=False)
        for name in ('accounts', 'journal', 'audit'):
            (destination / name).mkdir(mode=0o700)
        count = 0
        for path in files:
            target = destination / path.relative_to(self.directory)
            if not target.parent.is_dir():
                target.parent.mkdir(mode=0o700)
            write_private_bytes(target, _read_private(path, sldc.MAX_PACKAGE_BYTES))
            count += 1
        for folder in [destination, *(item for item in destination.rglob('*') if item.is_dir())]:
            sync_directory(folder)
        return count

    def _outside_service(self, destination: Path) -> Path:
        destination = Path(destination).absolute()
        if destination == self.directory or self.directory in destination.parents:
            raise ValueError('The backup must be outside the service directory')
        return destination

    def backup(self, destination: Path) -> dict:
        """Consistent copy WITHOUT machine credentials; store those separately.

        Restore: copy into place, supply the credential file, then run verify and
        verify-backup with the returned checkpoint.
        """
        destination = self._outside_service(destination)
        with self.store.locked():
            state = self._state(); op = uuid4().hex
            self._audit(state, self._operator_id, 'backup', 'intent', operation_id=op)
            count = self._copy_service(destination, self._backup_files(state))
            digest = hashlib.sha256(b'SLAI communication backup v2\0')
            for name, path in [('service.env', self.store.credentials_path)] + [
                    (item.relative_to(self.directory).as_posix(), item) for item in self._backup_files(state)]:
                encoded = name.encode('utf-8')
                digest.update(len(encoded).to_bytes(8, 'big')); digest.update(encoded)
                digest.update(hashlib.sha256(_read_private(path, sldc.MAX_PACKAGE_BYTES)).digest())
            self._audit(state, self._operator_id, 'backup', 'committed', operation_id=op,
                        details={'files': count})
            return {'files': count, 'checkpoint': digest.hexdigest()}

    # -- upgrade from state v2 ----------------------------------------------------------------------
    def upgrade(self, *, apply: bool = False, backup_to: Path | None = None) -> dict:
        """Explicit, repeatable upgrade of a v2 service. Record files are never rewritten.

        The state replacement is the commit point. An interrupted attempt leaves a
        v2 service and is simply run again. Roll back by restoring ``backup_to``
        with the unchanged credential file.
        """
        with self.store.locked():
            state = self.store.load(allow_legacy=True)
            if state['schema'] == STATE_SCHEMA:
                return {'status': 'current', 'applied': False}
            assert state['schema'] == LEGACY_STATE_SCHEMA
            records = []
            for epoch, path in self._journal_files(state):
                entry = state['epochs'][epoch]
                data = _read_private(path, sldc.MAX_PACKAGE_BYTES)
                package = open_encrypted(data, private_key=decode_key(entry['private_key']))
                require_trusted(package, entry['signer_key_id'])
                record = validate_message(package.document['extensions'][EXTENSION])
                if record['id'] != path.stem:
                    raise CommunicationIntegrityError('Record identity mismatch')
                records.append((record, epoch, path))
            legacy = self._legacy_digest(state)
            plan = {'status': 'upgrade_required', 'applied': False, 'records': len(records),
                    'audit_events': legacy['count'], 'accounts': len(state['accounts'])}
            if not apply:
                return plan
            if backup_to is None:
                raise ValueError('An upgrade requires a backup destination')
            backup_to = self._outside_service(backup_to)
            self._copy_service(backup_to, (path for path in sorted(self.directory.rglob('*.sldc'))))
            # Anything chained under a v2 state can only come from an interrupted upgrade.
            for folder in (self.directory / 'audit').iterdir():
                if is_segment(folder.name):
                    shutil.rmtree(folder)
            self.index.drop_snapshots(self.directory)
            self.index.clear(); self.ledger.reset()
            for user, account in state['accounts'].items():
                account.pop('local_reader_throttle', None)
                vault = _read_private(self.store.vault_path(user, account['generation']), sldc.MAX_PACKAGE_BYTES)
                account.update(scope=validate_scope(account['scope']), permissions=['read'], expires_at=None,
                               principal_id=None, must_change=False,
                               vault_sha256=hashlib.sha256(vault).hexdigest())
            state.update(schema=STATE_SCHEMA, approvals={}, retention=dict(rules=[], holds={}),
                         roots=[dict(key_id=self.store.root_pin, from_seq=0, succession=None)],
                         legacy_audit=legacy)
            op = uuid4().hex
            self._audit(state, self._operator_id, 'upgrade', 'intent', operation_id=op,
                        details={'legacy_audit': legacy, 'records': len(records)})
            for record, epoch, path in sorted(records, key=lambda item: item[0]['timestamp']):
                self._audit(state, self._operator_id, 'record', 'adopted', operation_id=op, details={
                    'record_id': record['id'], 'index': self._index_entry(record, epoch, path)})
            state['revision'] += 1
            self.store.save(state)
            self._audit(state, self._operator_id, 'upgrade', 'committed', operation_id=op)
            self.index.save(state, self.ledger)
            self.ledger.write_anchor(state)
            return dict(plan, status='upgraded', applied=True)

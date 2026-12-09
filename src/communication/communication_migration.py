"""Versioned, repeatable migration of older JSON/SQLite communication records into the SLDC journal.

Originals are only read. A dry run is the default. Applying first writes an
encrypted, verified backup of the source and a manifest; rollback removes only
the records that manifest imported. Records deleted later (retention, erasure)
are never imported again, unless their own rollback removed them.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

from logs.logger import get_logger
from src.utils import sldc
from .communication_integration import _PROJECT_KINDS, safe_identifier
from .communication_security import (_private_directory, check_new_password, require_trusted,
                                     restrict_windows_acl, utc, write_private_bytes)
from .communication_types import (_SECRET_FIELDS, CLASSIFICATIONS, SCHEMA, validate_message)

logger = get_logger('SLAI Communication Migration')

MANIFEST_SCHEMA = 'slai.communication-migration.v1'
BACKUP_EXTENSION = 'slai.communication-migration-backup'
BACKUP_CHUNK = 4 * 1024 * 1024
MAX_SOURCE_BYTES = 256 * 1024 * 1024
ROLLBACK_REASON = 'migration_rollback'
_RANK = {'internal': 0, 'confidential': 1, 'restricted': 2}


@dataclass(frozen=True)
class Item:
    """One historical record before it becomes a protected message."""
    native_id: str
    timestamp: str
    timestamp_basis: str
    sender: str
    recipient: str
    kind: str
    session_id: str
    task_id: str | None
    correlation_id: str | None
    original: dict


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8', 'surrogatepass')


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stamp(value: Any, fallback: str) -> tuple[str, str]:
    """(UTC ISO 8601 timestamp, how it was obtained)."""
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return datetime.fromtimestamp(value, timezone.utc).isoformat(), 'source'
        if isinstance(value, str) and value:
            parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc).isoformat(), 'source_assumed_utc'
            return parsed.astimezone(timezone.utc).isoformat(), 'source'
    except (ValueError, OverflowError, OSError):
        pass
    return fallback, 'source_file_modified'


def _optional(value: Any) -> str | None:
    return None if value in (None, '') else safe_identifier(value)


def _read_source(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError('Migration source must be a regular file')
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError('Migration source exceeds the size limit')
    return path.read_bytes()


# -- sources ------------------------------------------------------------------------------------------
def _snapshot_sqlite(path: Path, scratch: Path) -> bytes:
    """A consistent copy (including any write-ahead log) without modifying the source."""
    handle, name = tempfile.mkstemp(prefix='.migration-', suffix='.db', dir=scratch)
    os.close(handle)
    try:
        source = sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True)
        try:
            target = sqlite3.connect(name)
            try:
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()
        return Path(name).read_bytes()
    finally:
        os.unlink(name)


def _project_coordination(path: Path, data: bytes, modified: str) -> Iterator[Item]:
    handle, name = tempfile.mkstemp(prefix='.migration-', suffix='.db')
    os.close(handle)
    try:
        Path(name).write_bytes(data)
        database = sqlite3.connect(name)
        database.row_factory = sqlite3.Row
        try:
            tables = {row[0] for row in database.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {'inter_agent_messages', 'inter_agent_handoffs', 'project_coordination_events'} <= tables:
                raise ValueError('Not a project coordination database')
            seen: dict[str, tuple[str, str]] = {}
            for row in database.execute('SELECT * FROM inter_agent_messages ORDER BY created_at, message_id'):
                row = dict(row)
                stamp, basis = _stamp(row['created_at'], modified)
                seen[row['message_id']] = (stamp, basis)
                for column in ('payload', 'context_refs'):
                    row[column] = json.loads(row[column])
                yield Item('message:' + row['message_id'], stamp, basis, safe_identifier(row['sender_id']),
                           safe_identifier(row['recipient_id']),
                           _PROJECT_KINDS.get(row['message_type'], 'event'), safe_identifier(row['project_id']),
                           _optional(row['task_id']),
                           safe_identifier(row['correlation_id'] or row['message_id']), row)
            for row in database.execute('SELECT * FROM inter_agent_handoffs ORDER BY created_at, handoff_id'):
                row = dict(row)
                stamp, basis = _stamp(row['created_at'], modified)
                seen[row['handoff_id']] = (stamp, basis)
                for column in ('details', 'context_refs', 'result_refs'):
                    if row[column] is not None:
                        row[column] = json.loads(row[column])
                yield Item('handoff:' + row['handoff_id'], stamp, basis, safe_identifier(row['sender_id']),
                           safe_identifier(row['recipient_id']), 'task', safe_identifier(row['project_id']),
                           _optional(row['task_id']), safe_identifier(row['handoff_id']), row)
            for row in database.execute('SELECT * FROM project_coordination_events ORDER BY sequence'):
                row = dict(row)
                row['payload'] = json.loads(row['payload'])
                related = row['payload'].get('message_id') or row['payload'].get('handoff_id')
                if related in seen:
                    stamp, basis = seen[related][0], 'related_record'
                else:
                    stamp, basis = modified, 'source_file_modified'   # the store kept no event time
                yield Item(f"event:{row['sequence']}", stamp, basis, 'project-store',
                           safe_identifier(row['project_id']), 'audit', safe_identifier(row['project_id']), None,
                           _optional(related), row)
        finally:
            database.close()
    finally:
        os.unlink(name)


def _json_lines(data: bytes) -> Iterator[tuple[int, dict | None]]:
    for number, line in enumerate(data.decode('utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except ValueError:
            value = None
        yield number, value if isinstance(value, dict) else None


def _event_log(sender: str, kind: str, session: str, time_fields: tuple[str, ...]) -> Callable:
    def read(path: Path, data: bytes, modified: str) -> Iterator[Item | str]:
        for number, event in _json_lines(data):
            if event is None:
                yield f'line:{number}'   # reported as unreadable, never guessed
                continue
            stamp, basis = _stamp(next((event[f] for f in time_fields if f in event), None), modified)
            native = str(event.get('event_id') or _sha256(_canonical(event))[:32])
            yield Item(native, stamp, basis, sender, sender, kind, session, None, safe_identifier(native), event)
    return read


def _dialogue_context(path: Path, data: bytes, modified: str) -> Iterator[Item | str]:
    document = json.loads(data.decode('utf-8'))
    if not isinstance(document, dict) or not isinstance(document.get('history'), list):
        raise ValueError('Not a dialogue context document')
    session = safe_identifier(document.get('context_id'), fallback='dialogue')
    for number, message in enumerate(document['history']):
        if not isinstance(message, dict):
            yield f'history:{number}'
            continue
        role = safe_identifier(message.get('role'), fallback='unknown')
        stamp, basis = _stamp(message.get('timestamp'), modified)
        native = str(message.get('message_id') or f'{number}:{_sha256(_canonical(message))[:32]}')
        from_agent = role in ('agent', 'assistant', 'system')
        yield Item(f'{session}:{native}', stamp, basis, 'LanguageAgent' if from_agent else role,
                   role if from_agent else 'LanguageAgent', 'response' if from_agent else 'request',
                   session, None, safe_identifier(native), message)


SOURCES: dict[str, Callable[[Path, bytes, str], Iterator[Item | str]]] = {
    'project-coordination': _project_coordination,
    'quality-journal': _event_log('QualityAgent', 'audit', 'quality-journal', ('created_at', 'timestamp')),
    'safety-audit': _event_log('SafetyAgent', 'security', 'safety-audit', ('timestamp', 'created_at')),
    'dialogue-context': _dialogue_context,
}


# -- conversion ---------------------------------------------------------------------------------------
def _without_secrets(value: Any, path: str, withheld: list[str]) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if str(key).lower().replace('-', '_') in _SECRET_FIELDS:
                if child is not None:
                    withheld.append(f'{path}.{key}'[:200])
                continue
            result[str(key)] = _without_secrets(child, f'{path}.{key}', withheld)
        return result
    if isinstance(value, list):
        return [_without_secrets(child, f'{path}[{i}]', withheld) for i, child in enumerate(value)]
    return value


def build_record(kind: str, item: Item, *, generation: int = 0, classification: str = 'confidential',
                 classifier: Callable[[dict], dict] | None = None) -> tuple[dict, dict]:
    """The protected record for one historical item and facts about the conversion."""
    withheld: list[str] = []
    original = _without_secrets(item.original, 'original', withheld)
    digest = _sha256(_canonical(item.original))
    origin = {'source': kind, 'native_id': item.native_id[:200], 'original_sha256': digest,
              'timestamp_basis': item.timestamp_basis}
    payload: dict[str, Any] = {'migrated_from': origin, 'original': original}
    if withheld:
        payload['withheld_fields'] = withheld[:100]
    identity = f'slai.migration|{kind}|{item.native_id}|{digest}|{generation}'
    record = dict(schema=SCHEMA, id=uuid5(NAMESPACE_URL, identity).hex, timestamp=item.timestamp,
                  sender=item.sender, recipient=item.recipient, kind=item.kind, payload=payload,
                  session_id=item.session_id, task_id=item.task_id, correlation_id=item.correlation_id,
                  classification=classification)
    by_reference = False
    try:
        record = validate_message(record)
    except (ValueError, TypeError, RecursionError):
        # Too large, too deep or not plain JSON: the full original stays in the encrypted backup.
        by_reference = True
        record['payload'] = {'migrated_from': origin, 'original_in_backup': True}
        record = validate_message(record)
    if classifier is not None:
        level = classifier(json.loads(json.dumps(record)))['classification']
        record['classification'] = max(record['classification'], level, key=_RANK.__getitem__)
        record = validate_message(record)
    return record, {'by_reference': by_reference, 'withheld': len(withheld)}


# -- backup and manifest ------------------------------------------------------------------------------
def _write_backup(journal: Any, directory: Path, batch: str, data: bytes, passphrase: str) -> list[str]:
    recipient = sldc.password_recipient(passphrase)
    count = max(1, (len(data) + BACKUP_CHUNK - 1) // BACKUP_CHUNK)
    files = []
    for index in range(count):
        value = dict(batch=batch, index=index, count=count, sha256=_sha256(data),
                     data=base64.b64encode(data[index * BACKUP_CHUNK:(index + 1) * BACKUP_CHUNK]).decode('ascii'))
        package = sldc.new_package('SLAI migration source backup', extensions={BACKUP_EXTENSION: value})
        package = sldc.sign_package(package, journal.store.root_signer, purpose='authorship')
        name = f'{batch}.{index:04d}.sldc'
        write_private_bytes(directory / name, sldc.dumps_package(package, recipients=[recipient]))
        files.append(name)
    return files


def restore_original(manifest_path: Path, passphrase: str, destination: Path, *, trusted_root: str) -> Path:
    """Recover the exact source bytes from a migration backup into a new file."""
    manifest_path = Path(manifest_path)
    manifest = _load_manifest(manifest_path)
    parts = []
    for index, name in enumerate(manifest['backup']):
        raw = (manifest_path.parent / Path(name).name).read_bytes()
        package = sldc.loads_package(raw, password=passphrase)
        require_trusted(package, trusted_root)
        value = package.document['extensions'][BACKUP_EXTENSION]
        if value['batch'] != manifest['batch'] or value['index'] != index or value['count'] != len(manifest['backup']):
            raise ValueError('Backup parts do not belong to this manifest')
        parts.append(base64.b64decode(value['data'], validate=True))
    data = b''.join(parts)
    if _sha256(data) != manifest['source_sha256']:
        raise ValueError('Restored bytes differ from the migrated source')
    write_private_bytes(Path(destination), data)
    return Path(destination)


def _load_manifest(path: Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('schema') != MANIFEST_SCHEMA:
        raise ValueError('Not a migration manifest')
    return manifest


def _save_manifest(path: Path, manifest: dict) -> None:
    write_private_bytes(path, json.dumps(manifest, indent=1, sort_keys=True).encode('utf-8'))


# -- operations ---------------------------------------------------------------------------------------
def migrate(journal: Any, kind: str, source: Path, *, backup_dir: Path | None = None,
            passphrase: str | None = None, apply: bool = False, classification: str = 'confidential',
            classifier: Callable[[dict], dict] | None = None, after_rollback: Path | None = None) -> dict:
    """Import one source. Without apply=True nothing is written and only counts are reported."""
    if kind not in SOURCES:
        raise ValueError(f'Unknown migration source; supported: {", ".join(sorted(SOURCES))}')
    if classification not in CLASSIFICATIONS:
        raise ValueError('Unsupported classification')
    if apply:
        if backup_dir is None or passphrase is None:
            raise ValueError('Applying a migration requires a backup directory and a backup passphrase')
        check_new_password(passphrase)      # the backup holds the complete original
    source = Path(source).absolute()
    modified = datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat()
    if kind == 'project-coordination':
        with tempfile.TemporaryDirectory() as scratch:
            _read_source(source)
            data = _snapshot_sqlite(source, Path(scratch))
    else:
        data = _read_source(source)
    rolled_back = set()
    if after_rollback is not None:
        rolled_back = {entry['id'] for entry in _load_manifest(after_rollback).get('rolled_back', ())}

    report: dict[str, Any] = dict(source=kind, source_sha256=_sha256(data), dry_run=not apply, total=0, pending=0,
                                  already_present=0, previously_removed=0, by_reference=0, withheld_fields=0,
                                  unreadable=[], imported=0)
    pending: list[dict] = []
    present: list[dict] = []
    seen: set[str] = set()
    for item in SOURCES[kind](source, data, modified):
        report['total'] += 1
        if isinstance(item, str):
            report['unreadable'].append(item)
            continue
        generation = 0
        while True:
            record, facts = build_record(kind, item, generation=generation, classification=classification,
                                         classifier=classifier)
            status = journal.record_presence(record['id'])
            if status == 'removed' and record['id'] in rolled_back:
                generation += 1
                continue
            break
        if record['id'] in seen:
            continue
        seen.add(record['id'])
        if status == 'present':
            report['already_present'] += 1
            present.append(record)
        elif status == 'removed':
            report['previously_removed'] += 1
        else:
            report['pending'] += 1
            report['by_reference'] += facts['by_reference']
            report['withheld_fields'] += facts['withheld']
            pending.append(record)
    if not apply:
        return report

    backup_dir = Path(backup_dir).absolute()
    if not backup_dir.exists():
        backup_dir.mkdir(mode=0o700, parents=True)
        if os.name == 'nt':
            restrict_windows_acl(backup_dir)
    _private_directory(backup_dir)
    batch = uuid4().hex
    files = _write_backup(journal, backup_dir, batch, data, passphrase)
    manifest = dict(schema=MANIFEST_SCHEMA, batch=batch, source=kind, source_name=source.name,
                    source_sha256=report['source_sha256'], created_at=utc(), backup=files,
                    records=[dict(id=r['id'], sha256=_sha256(_canonical(r['payload']))) for r in pending])
    path = backup_dir / f'{batch}.manifest.json'
    _save_manifest(path, manifest)           # written before importing, so a partial run can be rolled back
    # Prove the backup restores before anything depends on it.
    with tempfile.TemporaryDirectory() as scratch:
        restore_original(path, passphrase, Path(scratch) / 'restored', trusted_root=journal.store.root_signer.key_id)
    for record in pending:
        try:
            journal.append(record)
        except FileExistsError:
            if journal.record_presence(record['id']) != 'present':
                raise
        report['imported'] += 1
    report['manifest'] = str(path)
    report['verified'] = verify_migration(journal, path)['ok']
    return report


def verify_migration(journal: Any, manifest_path: Path) -> dict:
    """Read every record of a batch back and compare it with what was imported."""
    manifest = _load_manifest(manifest_path)
    missing, different = [], []
    removed = {entry['id'] for entry in manifest.get('rolled_back', ())}
    for entry in manifest['records']:
        if entry['id'] in removed:
            continue
        record = journal.read_committed(entry['id'], purpose='migration-verify')
        if record is None:
            missing.append(entry['id'])
        elif _sha256(_canonical(record['payload'])) != entry['sha256']:
            different.append(entry['id'])
    return {'ok': not missing and not different, 'checked': len(manifest['records']) - len(removed),
            'missing': missing, 'different': different}


def rollback_migration(journal: Any, manifest_path: Path, *, apply: bool = False) -> dict:
    """Remove the records one batch imported (legal holds still apply). The source was never changed."""
    manifest = _load_manifest(manifest_path)
    targets = []
    for entry in manifest['records']:
        record = journal.read_committed(entry['id'], purpose='migration-rollback')
        if record is None:
            continue
        origin = record['payload'].get('migrated_from')
        if not isinstance(origin, dict) or origin.get('source') != manifest['source']:
            raise ValueError('Manifest names a record that this migration did not create')
        targets.append(entry['id'])
    result = {'candidates': targets, 'held': [], 'applied': apply}
    from .communication_lifecycle import REMOVAL_BATCH
    for start in range(0, len(targets), REMOVAL_BATCH):
        part = journal.erase(targets[start:start + REMOVAL_BATCH], ROLLBACK_REASON, apply=apply)
        result['held'] += part['held']
    if apply:
        held = set(result['held'])
        gone = [dict(id=i) for i in targets if i not in held]
        manifest['rolled_back'] = manifest.get('rolled_back', []) + gone
        target = Path(manifest_path)
        temporary = target.with_name(target.name + '.new')
        _save_manifest(temporary, manifest)
        os.replace(temporary, target)
    result['candidates'] = [i for i in targets if i not in set(result['held'])]
    return result

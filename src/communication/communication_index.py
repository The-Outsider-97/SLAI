"""Rebuildable metadata index derived only from the verified audit ledger.

The index holds routing metadata and the digest of each SLDC record, never
payloads. SLDC records stay authoritative: a record is returned only after its
bytes match the digest the ledger committed. Snapshots only shorten start-up and
can be deleted at any time.
"""
from __future__ import annotations

import re
from bisect import bisect_left, bisect_right, insort
from pathlib import Path
from typing import Iterator

from logs.logger import get_logger
from src.utils import sldc
from .communication_ledger import Ledger, file_digest
from .communication_security import (_private_directory, _read_private, decode_key, open_encrypted,
                                     require_trusted, sync_directory, write_signed)
from .communication_types import timestamp_us

logger = get_logger('SLAI Communication Index')

INDEX_EXTENSION = 'slai.communication-index'
INDEX_SCHEMA = 'slai.communication-index.v1'
CHUNK_ENTRIES = 5000
DELIVERY_STATES = frozenset({'intent', 'queued', 'returned', 'not_dispatched', 'uncertain', 'acknowledged',
                             'failed', 'quarantined'})
SNAPSHOT_MINIMUM_INTERVAL = 500
_CHUNK = re.compile(r'(\d{12})-(\d{4})\.sldc\Z')


class CommunicationIndex:
    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.entries: dict[str, dict] = {}
        self.order: list[tuple[int, str]] = []
        self.removed: dict[str, int] = {}          # record id -> ledger seq of its removal
        self.pending_removal: dict[str, dict] = {}  # removal decided, files not yet confirmed gone
        self.snapshot_seq = -1

    def _insert(self, entry: dict) -> None:
        insort(self.order, (entry['ts'], entry['id']))
        self.entries[entry['id']] = entry

    def _discard(self, record_id: str) -> dict | None:
        entry = self.entries.pop(record_id, None)
        if entry is not None:
            position = bisect_left(self.order, (entry['ts'], record_id))
            del self.order[position]
        return entry

    def apply(self, event: dict) -> None:
        """Advance by one verified ledger event."""
        details = event['details']
        action, status = event['action'], event['status']
        indexed = details.get('index')
        if indexed is not None:
            previous = self._discard(indexed['id'])
            entry = dict(indexed, ts=timestamp_us(indexed['timestamp']),
                         seq=previous['seq'] if previous else event['seq'],
                         delivery=previous['delivery'] if previous else None,
                         attempts=previous['attempts'] if previous else 0,
                         lease=previous.get('lease') if previous else None)
            self._insert(entry)
        if action == 'dispatch':
            entry = self.entries.get(event['operation_id'])
            if entry is not None and status in DELIVERY_STATES:
                entry['delivery'] = status
                if status == 'intent':
                    entry['attempts'] += 1
                    entry['lease'] = details.get('lease')
                else:
                    entry['lease'] = None
        elif action in ('purge', 'erase'):
            for record_id in details.get('record_ids', ()):
                if status == 'intent':
                    entry = self._discard(record_id)
                    if entry is not None:
                        self.pending_removal[record_id] = entry
                        self.removed[record_id] = event['seq']
                elif status == 'committed':
                    self.pending_removal.pop(record_id, None)
                    self.removed.setdefault(record_id, event['seq'])

    def select(self, *, descending: bool = False, after: tuple[int, str] | None = None,
               since: int | None = None, until: int | None = None) -> Iterator[dict]:
        """Chronological candidates; authorization and field filters are the caller's job."""
        low, high = 0, len(self.order)
        if since is not None:
            low = bisect_left(self.order, (since, ''))
        if until is not None:
            high = bisect_right(self.order, (until, '￿'))
        if after is not None:
            if descending:
                high = min(high, bisect_left(self.order, after))
            else:
                low = max(low, bisect_right(self.order, after))
        positions = range(high - 1, low - 1, -1) if descending else range(low, high)
        for position in positions:
            yield self.entries[self.order[position][1]]

    # -- snapshots --------------------------------------------------------------------------------
    @staticmethod
    def _folder(ledger: Ledger) -> Path:
        folder = ledger.store.directory / 'index'
        if not folder.exists():
            folder.mkdir(mode=0o700, exist_ok=True)
            sync_directory(folder.parent)
        _private_directory(folder)
        return folder

    def due(self, ledger: Ledger) -> bool:
        return ledger.seq - self.snapshot_seq >= max(SNAPSHOT_MINIMUM_INTERVAL, len(self.entries) // 10)

    def save(self, state: dict, ledger: Ledger) -> None:
        """Write an encrypted snapshot of the index at the current ledger head."""
        folder = self._folder(ledger)
        entries = [self.entries[record_id] for _, record_id in self.order]
        chunks = max(1, (len(entries) + CHUNK_ENTRIES - 1) // CHUNK_ENTRIES)
        epoch = state['current_epoch']
        recipient = sldc.x25519_recipient(decode_key(state['epochs'][epoch]['audit_public_key']), label=epoch)
        for number in range(chunks):
            value = dict(schema=INDEX_SCHEMA, seq=ledger.seq, head=ledger.head, chunk=number, chunks=chunks,
                         max_revision=ledger.max_revision,
                         entries=entries[number * CHUNK_ENTRIES:(number + 1) * CHUNK_ENTRIES])
            if number == 0:
                value.update(removed=self.removed, pending_removal=self.pending_removal)
            write_signed(folder / f'{ledger.seq:012d}-{number:04d}.sldc', 'SLAI communication index',
                         INDEX_EXTENSION, value, ledger.store.root_signer, recipient, overwrite=True)
        for path in folder.iterdir():
            match = _CHUNK.fullmatch(path.name)
            if match and int(match.group(1)) != ledger.seq:
                path.unlink()
        sync_directory(folder)
        self.snapshot_seq = ledger.seq

    def load(self, state: dict, ledger: Ledger) -> bool:
        """Adopt the newest snapshot that matches the ledger; otherwise leave the index empty."""
        folder = ledger.store.directory / 'index'
        if not folder.is_dir():
            return False
        _private_directory(folder)
        snapshots: dict[int, list[Path]] = {}
        for path in folder.iterdir():
            if match := _CHUNK.fullmatch(path.name):
                snapshots.setdefault(int(match.group(1)), []).append(path)
        for seq in sorted(snapshots, reverse=True):
            try:
                values = []
                for path in sorted(snapshots[seq]):
                    data = _read_private(path, sldc.MAX_PACKAGE_BYTES)
                    package = open_encrypted(data, key_for=lambda label: decode_key(
                        state['epochs'][label]['audit_private_key']))
                    require_trusted(package, ledger.store.root_pin)
                    values.append(package.document['extensions'][INDEX_EXTENSION])
                first = values[0]
                if (len(values) != first['chunks'] or any(v['schema'] != INDEX_SCHEMA or v['seq'] != seq
                                                          or v['head'] != first['head'] for v in values)
                        or file_digest(ledger.read_bytes(seq)) != first['head']):
                    raise ValueError('Snapshot does not match the ledger')
                self.clear()
                for value in values:
                    for entry in value['entries']:
                        self.entries[entry['id']] = entry
                self.order = sorted((entry['ts'], record_id) for record_id, entry in self.entries.items())
                self.removed = first['removed']
                self.pending_removal = first['pending_removal']
                self.snapshot_seq = seq
                ledger.resume(seq, first['head'], first['max_revision'])
                return True
            except (ValueError, KeyError, IndexError, TypeError):
                logger.warning('Discarding an unusable index snapshot; rebuilding from the ledger')
        self.clear()
        return False

    def drop_snapshots(self, directory: Path) -> None:
        folder = directory / 'index'
        if folder.is_dir():
            _private_directory(folder)
            for path in folder.iterdir():
                if _CHUNK.fullmatch(path.name):
                    path.unlink()
            sync_directory(folder)
        self.snapshot_seq = -1

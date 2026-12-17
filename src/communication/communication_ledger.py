"""Tamper-evident, hash-chained audit ledger and independent integrity anchors.

Every service event is one immutable native SLDC package: signed by the service
root, encrypted to the epoch's audit key and linked to its predecessor by the
SHA-256 of that predecessor's file bytes. A chain stored beside the data can
only show that history is internally consistent; detecting that its newest part
was removed, or that the whole directory was rolled back, needs an anchor kept
outside the service's write authority.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from logs.logger import get_logger
from src.utils import sldc
from .communication_security import (KeyStore, _private_directory, _read_private, decode_key,
                                     open_encrypted, require_trusted, sync_directory, utc, write_signed)
from .communication_types import CommunicationIntegrityError

logger = get_logger('SLAI Communication Ledger')

LEDGER_EXTENSION = 'slai.communication-ledger'
LEDGER_SCHEMA = 'slai.communication-ledger.v1'
ANCHOR_EXTENSION = 'slai.communication-anchor'
ANCHOR_SCHEMA = 'slai.communication-anchor.v1'
SEGMENT_SIZE = 10_000
GENESIS_PREVIOUS = '0' * 64
ANCHOR_INTERVAL = 100
_SEGMENT = re.compile(r'chain-(\d{6})\Z')
_ENTRY = re.compile(r'(\d{12})\.sldc\Z')
_ANCHOR = re.compile(r'anchor-(\d{12})\.sldc\Z')


def is_segment(name: str) -> bool:
    return bool(_SEGMENT.fullmatch(name))


def file_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Ledger:
    """Service-internal. Every method must be called while the KeyStore lock is held."""

    def __init__(self, store: KeyStore, *, anchor_dir: Path | None = None):
        self.store = store
        self.anchor_dir = Path(anchor_dir).absolute() if anchor_dir else None
        if self.anchor_dir is not None:
            if self.anchor_dir == store.directory or store.directory in self.anchor_dir.parents:
                raise ValueError('Anchors must be kept outside the service directory')
            self.anchor_dir.mkdir(mode=0o700, parents=False, exist_ok=True)
        self.reset()

    def reset(self) -> None:
        self.seq = -1
        self.head = GENESIS_PREVIOUS
        self.max_revision = 0
        self._anchor_checked = False

    def resume(self, seq: int, head: str, max_revision: int) -> None:
        """Continue from a verified index snapshot instead of replaying from genesis."""
        self.seq, self.head, self.max_revision = seq, head, max_revision

    def path(self, seq: int) -> Path:
        return self.store.directory / 'audit' / f'chain-{seq // SEGMENT_SIZE:06d}' / f'{seq:012d}.sldc'

    def stored_tail(self) -> int:
        """Highest sequence number present on disk, or -1."""
        audit = self.store.directory / 'audit'
        segments = sorted((item for item in audit.iterdir() if _SEGMENT.fullmatch(item.name)), reverse=True)
        for segment in segments:
            _private_directory(segment)
            numbers = [int(match.group(1)) for item in segment.iterdir()
                       if (match := _ENTRY.fullmatch(item.name))]
            if numbers:
                return max(numbers)
        return -1

    def read_bytes(self, seq: int) -> bytes:
        path = self.path(seq)
        _private_directory(path.parent)
        try:
            return _read_private(path, sldc.MAX_PACKAGE_BYTES)
        except FileNotFoundError:
            raise CommunicationIntegrityError(f'Audit ledger entry {seq} is missing') from None

    def root_for(self, state: dict, seq: int) -> str:
        key = None
        for root in state['roots']:
            if root['from_seq'] <= seq:
                key = root['key_id']
        if key is None:
            raise CommunicationIntegrityError('No root key covers this ledger entry')
        return key

    def decode(self, state: dict, seq: int, data: bytes) -> dict:
        """Decrypt and authenticate one entry. Does not check its position in the chain."""
        try:
            opened: dict[str, str] = {}

            def audit_key(label: str) -> bytes:
                opened['epoch'] = label
                return decode_key(state['epochs'][label]['audit_private_key'])

            package = open_encrypted(data, key_for=audit_key)
            epoch = opened['epoch']
            require_trusted(package, self.root_for(state, seq))
            event = package.document['extensions'][LEDGER_EXTENSION]
            if event['schema'] != LEDGER_SCHEMA or event['seq'] != seq or event['epoch'] != epoch:
                raise CommunicationIntegrityError('Audit ledger identity mismatch')
        except CommunicationIntegrityError:
            raise
        except (ValueError, KeyError, IndexError, TypeError):
            raise CommunicationIntegrityError(f'Audit ledger entry {seq} is unreadable or altered') from None
        return event

    def read(self, state: dict, seq: int) -> dict:
        return self.decode(state, seq, self.read_bytes(seq))

    def catch_up(self, state: dict, consume: Callable[[dict], None]) -> None:
        """Verify and consume the entries that follow the current position.

        Entries are immutable once published, so this alone may run without the
        service lock; refresh() adds the checks that need it.
        """
        while self.path(self.seq + 1).exists():
            seq = self.seq + 1
            data = self.read_bytes(seq)
            event = self.decode(state, seq, data)
            if event['prev'] != self.head:
                raise CommunicationIntegrityError(f'Audit ledger chain breaks at entry {seq}')
            consume(event)
            self.seq, self.head = seq, file_digest(data)
            self.max_revision = max(self.max_revision, event['revision'])

    def refresh(self, state: dict, consume: Callable[[dict], None]) -> None:
        """Verify and consume entries committed since the last call; detect loss and rollback."""
        first = self.seq < 0
        if not first and file_digest(self.read_bytes(self.seq)) != self.head:
            raise CommunicationIntegrityError('Audit ledger head was altered')
        self.catch_up(state, consume)
        if not self._anchor_checked and self.stored_tail() > self.seq:
            raise CommunicationIntegrityError('Audit ledger has a gap')
        if state['revision'] < self.max_revision:
            raise CommunicationIntegrityError('Service state is older than its audit history (rollback)')
        if not self._anchor_checked:
            self.check_anchor(state)
            self._anchor_checked = True

    def append(self, state: dict, actor: str, action: str, status: str, *, reason: str = '',
               details: dict | None = None, operation_id: str | None = None) -> dict:
        epoch = state['current_epoch']
        seq = self.seq + 1
        event = dict(schema=LEDGER_SCHEMA, seq=seq, prev=self.head, id=uuid4().hex, timestamp=utc(),
                     actor=actor, action=action, status=status, reason=reason,
                     operation_id=operation_id or uuid4().hex, revision=state['revision'],
                     epoch=epoch, details=details or {})
        path = self.path(seq)
        if not path.parent.is_dir():
            path.parent.mkdir(mode=0o700, exist_ok=True)
            sync_directory(path.parent.parent)
        _private_directory(path.parent)
        recipient = sldc.x25519_recipient(decode_key(state['epochs'][epoch]['audit_public_key']), label=epoch)
        write_signed(path, 'SLAI communication audit', LEDGER_EXTENSION, event,
                     self.store.root_signer, recipient)
        self.seq, self.head = seq, file_digest(self.read_bytes(seq))
        self.max_revision = max(self.max_revision, event['revision'])
        if self.anchor_dir is not None and seq % ANCHOR_INTERVAL == 0:
            self.write_anchor(state)
        return event

    # -- anchors ----------------------------------------------------------------------------------
    def anchor_value(self, state: dict) -> dict:
        return dict(schema=ANCHOR_SCHEMA, seq=self.seq, head=self.head, revision=state['revision'],
                    timestamp=utc())

    def write_anchor(self, state: dict) -> Path | None:
        """Publish a signed checkpoint outside the service directory. Failure propagates."""
        if self.anchor_dir is None:
            return None
        path = self.anchor_dir / f'anchor-{self.seq:012d}.sldc'
        if path.exists():
            return path
        return write_signed(path, 'SLAI communication integrity anchor', ANCHOR_EXTENSION,
                            self.anchor_value(state), self.store.root_signer, None)

    def read_anchor(self, state: dict, path: Path) -> dict:
        try:
            package = sldc.loads_package(_read_private(path, sldc.MAX_PACKAGE_BYTES))
            value = package.document['extensions'][ANCHOR_EXTENSION]
            require_trusted(package, self.root_for(state, value['seq']),
                            *(root['key_id'] for root in state['roots']
                              if root['key_id'] != self.root_for(state, value['seq'])))
            if value['schema'] != ANCHOR_SCHEMA:
                raise CommunicationIntegrityError('Unsupported anchor')
        except CommunicationIntegrityError:
            raise
        except (ValueError, KeyError, TypeError):
            raise CommunicationIntegrityError('Integrity anchor is unreadable or altered') from None
        return value

    def anchor_files(self) -> list[Path]:
        if self.anchor_dir is None:
            return []
        return sorted(path for path in self.anchor_dir.iterdir() if _ANCHOR.fullmatch(path.name))

    def match_anchor(self, state: dict, value: dict) -> None:
        """The committed history must still contain exactly what the anchor observed."""
        if value['seq'] < 0:
            return
        if self.stored_tail() < value['seq'] or file_digest(self.read_bytes(value['seq'])) != value['head']:
            raise CommunicationIntegrityError('Audit history was truncated, replaced or rolled back')
        if state['revision'] < value['revision']:
            raise CommunicationIntegrityError('Service state is older than an integrity anchor (rollback)')

    def check_anchor(self, state: dict) -> None:
        files = self.anchor_files()
        if files:
            self.match_anchor(state, self.read_anchor(state, files[-1]))

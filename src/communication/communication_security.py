"""Trusted-service credentials, accounts, authentication, sessions and key lifecycle.

Uses native SLDC envelopes/signatures; no custom encryption. Human credentials
never contain archive decryption keys. The service directory is an OS trust boundary.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import os
import re
import secrets
import stat
import subprocess
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from uuid import uuid4

from logs.logger import get_logger
from src.utils import sldc
from .communication_types import (CLASSIFICATIONS, KINDS, PERMISSIONS, CommunicationIntegrityError,
                                  UpgradeRequired, identifier, timestamp_us)

logger = get_logger('SLAI Communication Security')

STATE_EXTENSION = 'slai.communication-state'
VAULT_EXTENSION = 'slai.communication-vault'
ACCESS_EXTENSION = 'slai.communication-access'
SUCCESSION_EXTENSION = 'slai.communication-root-succession'
STATE_SCHEMA = 'slai.communication-state.v3'
LEGACY_STATE_SCHEMA = 'slai.communication-state.v2'
EPOCH_STATES = ('active', 'retired', 'revoked', 'destroyed')

LOCK_TIMEOUT_SECONDS = 60.0
FREE_FAILURES = 5                 # consecutive failures before delays start (0 for the local reader)
LOCKOUT_FAILURES = 100            # NIST SP 800-63B-4 3.2.2: bound consecutive failed attempts
MIN_NEW_PASSWORD = 15             # 800-63B-4 3.1.1.2 for single-factor passwords; older 14-character ones still sign in
MAX_BACKOFF_EXPONENT = 6          # 64 seconds
SESSION_ABSOLUTE_SECONDS = 8 * 3600
SESSION_IDLE_SECONDS = 15 * 60
SESSION_TOUCH_SECONDS = 60
SESSIONS_PER_USER = 5
# scrypt costs ~128 MiB each; bound how many can run at once in one process.
_KDF_SLOTS = threading.BoundedSemaphore(max(1, min(4, os.cpu_count() or 1)))

_USER = re.compile(r'[a-z][a-z0-9_-]{0,47}\Z')
_HEX = re.compile(r'[0-9a-f]{64}\Z')
_EPOCH = re.compile(r'[0-9a-f]{32}\Z')
_SCOPE_FIELDS = ('agents', 'sessions', 'kinds', 'classifications')
_CREDENTIAL_KEYS = ('SLAI_COMM_ROOT_SEED', 'SLAI_COMM_STATE_PRIVATE', 'SLAI_COMM_STATE_PUBLIC')


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def username(value: str) -> str:
    if not isinstance(value, str) or not _USER.fullmatch(value):
        raise ValueError('Username must be lowercase ASCII, 1–48 characters')
    return value


def encode_key(value: bytes) -> str:
    return base64.b64encode(value).decode('ascii')


def decode_key(value: str) -> bytes:
    raw = base64.b64decode(value, validate=True)
    if len(raw) != 32:
        raise ValueError('Invalid key length')
    return raw


def require_trusted(package: Any, *key_ids: str) -> str:
    """Require exactly one signature from one of the given keys; return that key."""
    results = sldc.verify_package(package, trusted_keys=list(key_ids))
    if len(results) != 1 or results[0]['state'] != 'valid_trusted':
        raise CommunicationIntegrityError('SLDC signature is absent, invalid or untrusted')
    return results[0]['key_id']


def operator_principal() -> str:
    """Resolve the effective OS identity without consulting environment usernames."""
    if os.name == 'posix':
        return f'uid:{os.geteuid()}'
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        get_name = ctypes.WinDLL('secur32', use_last_error=True).GetUserNameExW
        get_name.argtypes = (wintypes.INT, wintypes.LPWSTR, ctypes.POINTER(wintypes.ULONG))
        get_name.restype = ctypes.c_ubyte
        size = wintypes.ULONG(0)
        get_name(2, None, ctypes.byref(size))  # NameSamCompatible (domain and user)
        if not 1 <= size.value <= 32768:
            raise PermissionError('Windows operator identity unavailable')
        buffer = ctypes.create_unicode_buffer(size.value)
        if not get_name(2, buffer, ctypes.byref(size)) or not buffer.value:
            raise PermissionError('Windows operator identity unavailable')
        return 'windows:' + buffer.value
    raise PermissionError('Operator identity unavailable')


def windows_acl_command(path: Path, account: str) -> list[str]:
    """icacls arguments: drop inheritance; grant only the service account, SYSTEM and Administrators."""
    return ['icacls.exe', str(path), '/inheritance:r', '/grant:r', f'{account}:(OI)(CI)F',
            '*S-1-5-18:(OI)(CI)F', '*S-1-5-32-544:(OI)(CI)F']


def restrict_windows_acl(path: Path, *, runner: Any = subprocess.run) -> None:
    """Apply a restrictive NTFS ACL to a new private directory; failure is fatal."""
    account = operator_principal().partition(':')[2]
    result = runner(windows_acl_command(path, account), capture_output=True, check=False, timeout=60)
    if result.returncode != 0:
        raise PermissionError('Could not restrict the NTFS permissions of the service directory')


def _private_directory(path: Path) -> None:
    """Check a managed directory without following its final component.

    This is defense in depth inside an OS-isolated service root, not a
    substitute for protecting its ancestors or verifying Windows ACLs.
    """
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or (
            getattr(info, 'st_file_attributes', 0) &
            getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
        raise PermissionError('Service directory must not be a symlink or reparse point')
    if os.name == 'posix' and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise PermissionError('Service directory must be owned by the service and OS-private')


def _private_fd(path: Path, flags: int, mode: int = 0o600) -> int:
    """Open a private regular file. POSIX checks apply to the opened inode.

    Windows reparse-point checks are best effort; deployment must enforce NTFS
    ACLs and prevent untrusted modification of the service directory.
    """
    if os.name == 'posix':
        flags |= os.O_NOFOLLOW | os.O_NONBLOCK
    else:
        try:
            info = path.lstat()
        except FileNotFoundError:
            if not flags & os.O_CREAT:
                raise
        else:
            if (not stat.S_ISREG(info.st_mode) or
                    getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise PermissionError('Service file must be a regular, non-reparse file')
    fd = os.open(path, flags | getattr(os, 'O_BINARY', 0), mode)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise PermissionError('Service file must be regular')
        if os.name == 'posix' and (info.st_uid != os.geteuid() or
                                    info.st_mode & 0o077 or info.st_nlink != 1):
            raise PermissionError('Service file must be owner-only and not hard-linked')
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read_private(path: Path, limit: int) -> bytes:
    with os.fdopen(_private_fd(path, os.O_RDONLY), 'rb') as handle:
        size = os.fstat(handle.fileno()).st_size
        if size > limit:
            raise ValueError('Service file exceeds size limit')
        data = handle.read(size + 1)
        if len(data) != size:
            raise ValueError('Service file changed during read')
        return data


def read_encrypted(path: Path, **credentials: Any) -> Any:
    return open_encrypted(_read_private(path, sldc.MAX_PACKAGE_BYTES), **credentials)


def open_encrypted(data: bytes, *, key_for: Callable[[str], bytes] | None = None, **credentials: Any) -> Any:
    """Open an encrypted package. ``key_for`` maps the first recipient label to its private key,
    so a package whose key depends on its epoch is only inspected once."""
    info = sldc.inspect_package(data)
    if info['container'] != 'encrypted':
        raise CommunicationIntegrityError('Expected encrypted SLDC envelope')
    if key_for is not None:
        credentials['private_key'] = key_for(info['encryption']['recipients'][0]['label'])
    return sldc.loads_package(data, **credentials)


def sync_directory(path: Path) -> None:
    """Propagate POSIX directory durability errors to the protected operation."""
    if os.name == 'posix':
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish_locked(path: Path, package: Any, recipient: Any, *, replace: bool = False) -> Path:
    """Publish inside a private directory under the service lock (or exclusive initialization).

    Cooperating writers cannot race the existence check. Use the native atomic
    replace path even for first publication to avoid hard-link staging aliases
    and empty reservation files after a crash. ``recipient=None`` publishes a
    signed, unencrypted package (integrity anchors only).
    """
    if not replace:
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError('Communication destination already exists')
    recipients = None if recipient is None else [recipient]
    result = sldc.write_package(path, package, recipients=recipients, overwrite=True)
    sync_directory(path.parent)
    return result


def write_signed(path: Path, title: str, extension: str, value: dict, signer: Any,
                 recipient: Any, *, overwrite: bool = False) -> Path:
    package = sldc.new_package(title, extensions={extension: value})
    package = sldc.sign_package(package, signer, purpose='authorship')
    return publish_locked(path, package, recipient, replace=overwrite)


def write_private_bytes(path: Path, data: bytes) -> None:
    """Create a new owner-only file durably; never overwrites."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o600)
    with os.fdopen(fd, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


# -- scope and permissions ------------------------------------------------------------------------
def validate_scope(scope: dict) -> dict:
    """Four dimensions required, ``tasks`` optional. [] denies; ['*'] explicitly permits all."""
    if type(scope) is not dict or set(scope) - {'tasks'} != set(_SCOPE_FIELDS):
        raise ValueError('The agents, sessions, kinds and classifications scopes must be specified')
    result = {}
    for key in (*_SCOPE_FIELDS, 'tasks'):
        values = scope.get(key, ['*'])
        if type(values) is not list or len(values) > 1024 or any(type(v) is not str for v in values):
            raise ValueError('Invalid scope values')
        if '*' in values and values != ['*']:
            raise ValueError('Wildcard must be the sole value')
        if values != ['*']:
            for value in values:
                identifier(value)
                if key == 'kinds' and value not in KINDS:
                    raise ValueError('Unknown message kind')
                if key == 'classifications' and value not in CLASSIFICATIONS:
                    raise ValueError('Unknown classification')
        result[key] = sorted(set(values))
    return result


def scope_allows(scope: dict, record: dict) -> bool:
    """Every dimension must permit the record. A task restriction excludes task-less records."""
    def match(field: str, *values: str | None) -> bool:
        allowed = scope.get(field, ['*'])
        return allowed == ['*'] or any(value in allowed for value in values)
    return (match('agents', record['sender'], record['recipient'])
            and match('sessions', record['session_id'])
            and match('kinds', record['kind'])
            and match('classifications', record['classification'])
            and match('tasks', record['task_id']))


def validate_permissions(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set)) or any(value not in PERMISSIONS for value in values):
        raise ValueError('Unknown communication permission')
    return sorted(set(values))


def account_active(account: dict, now: float | None = None) -> bool:
    if account['status'] != 'active':
        return False
    expires = account.get('expires_at')
    return expires is None or (now if now is not None else time.time()) * 1_000_000 < timestamp_us(expires)


def _token_hash(token: bytes) -> str:
    return hashlib.sha256(token).hexdigest()


BLOCKLIST_ENV = 'SLAI_COMM_PASSWORD_BLOCKLIST'
_SHA1_LINE = re.compile(rb'[0-9A-Fa-f]{40}(?::\d+)?\r?\n?\Z')
_PLAIN_LIMIT = 64 << 20


def _hash_listed(path: Path, digest: bytes) -> bool:
    """Binary search of a sorted ``SHA1[:count]`` file (the format of Pwned Passwords downloads)."""
    with path.open('rb') as handle:
        low, high = 0, path.stat().st_size            # a line starting in [low, high) may hold the digest
        while low < high:
            middle = (low + high) // 2
            if middle > low:                          # first line start at or after ``middle``
                handle.seek(middle - 1)
                handle.readline()
            else:
                handle.seek(low)
            start = handle.tell()
            if start >= high:
                high = middle
                continue
            line = handle.readline()
            current = line[:40].upper()
            if current == digest:
                return True
            if current < digest:
                low = handle.tell()
            else:
                high = middle
    return False


def password_listed(password: str, path: str | os.PathLike | None = None) -> bool:
    """Whether the passphrase is on the operator's blocklist (NIST SP 800-63B-4 §3.1.1.2).

    The list is the operator's responsibility: SLAI ships none, because a maintained, current list is required and
    this module must not invent one. Two formats: plain text (one entry per line, case-insensitive) or a sorted
    Pwned-Passwords style ``SHA1[:count]`` file, searched on disk. A configured list that cannot be read is an
    error, never a pass.
    """
    configured = os.fspath(path) if path is not None else os.environ.get(BLOCKLIST_ENV)
    if not configured:
        return False
    list_path = Path(configured)
    with list_path.open('rb') as handle:
        first = handle.readline()
    digest = hashlib.sha1(password.encode('utf-8')).hexdigest().upper().encode('ascii')   # noqa: S324 - list format only
    if _SHA1_LINE.fullmatch(first):
        return _hash_listed(list_path, digest)
    if list_path.stat().st_size > _PLAIN_LIMIT:
        raise ValueError('Plain-text blocklist is too large; use a sorted SHA-1 list')
    wanted = password.casefold()
    with list_path.open('r', encoding='utf-8', errors='replace') as handle:
        return any(line.rstrip('\r\n').casefold() == wanted for line in handle)


def check_new_password(password: str) -> None:
    if not isinstance(password, str) or len(password) < MIN_NEW_PASSWORD or len(password) > 1024:
        raise ValueError(f'Use a unique passphrase of {MIN_NEW_PASSWORD}–1024 characters')
    try:
        listed = password_listed(password)
    except OSError as exc:
        raise ValueError('The configured passphrase blocklist cannot be read') from exc
    if listed:
        raise ValueError('That passphrase is on the blocklist; choose another')
    sldc.password_recipient(password)


def new_epoch() -> tuple[str, dict]:
    """Independent keys for record encryption, record signing and audit encryption."""
    private, public = sldc.x25519_generate()
    audit_private, audit_public = sldc.x25519_generate()
    seed = os.urandom(32)
    signer = sldc.Ed25519Signer.from_seed(seed)
    return uuid4().hex, dict(status='active', created_at=utc(), private_key=encode_key(private),
                             public_key=encode_key(public), audit_private_key=encode_key(audit_private),
                             audit_public_key=encode_key(audit_public), signing_seed=encode_key(seed),
                             signer_key_id=signer.key_id, ended_at=None)


def _credential_text(seed: bytes, private: bytes, public: bytes) -> bytes:
    values = (encode_key(seed), encode_key(private), encode_key(public))
    return ''.join(f'{key}={value}\n' for key, value in zip(_CREDENTIAL_KEYS, values)).encode('ascii')


def _parse_credentials(path: Path) -> dict[str, bytes]:
    values: dict[str, bytes] = {}
    for line in _read_private(path, 4096).decode('ascii').splitlines():
        key, sep, value = line.partition('=')
        if not sep or key not in _CREDENTIAL_KEYS or key in values:
            raise ValueError('Invalid service credentials')
        values[key] = decode_key(value)
    if set(values) != set(_CREDENTIAL_KEYS):
        raise ValueError('Missing service credentials')
    return values


def verify_succession(data: bytes, old_root: str) -> str:
    """Verify a root-succession statement against the previously pinned root; return the new pin."""
    package = sldc.loads_package(data)
    value = package.document['extensions'][SUCCESSION_EXTENSION]
    if value['previous'] != old_root:
        raise CommunicationIntegrityError('Succession does not start at the pinned root')
    results = sldc.verify_package(package, trusted_keys=[old_root, value['next']])
    valid = {item['key_id'] for item in results if item['state'] == 'valid_trusted'}
    if len(results) != 2 or valid != {old_root, value['next']}:
        raise CommunicationIntegrityError('Succession must be signed by both the old and new root')
    return value['next']


def _posix_lock(fd: int, timeout: float) -> Callable[[], None]:
    """``flock`` that sleeps in the kernel, so waiters are woken on release, yet gives up after ``timeout``.

    Polling with a non-blocking lock starved some writers for seconds under load.
    The blocking call runs on a helper thread against a duplicate descriptor (the
    same open file description); a waiter that is given up on unlocks at once.
    """
    import fcntl

    def release() -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return release
    except BlockingIOError:
        pass
    waiter_fd = os.dup(fd)
    guard, done = threading.Lock(), threading.Event()
    outcome: dict[str, Any] = {'abandoned': False, 'error': None}

    def wait() -> None:
        try:
            fcntl.flock(waiter_fd, fcntl.LOCK_EX)
            with guard:
                if outcome['abandoned']:
                    fcntl.flock(waiter_fd, fcntl.LOCK_UN)
        except OSError as exc:
            outcome['error'] = exc
        finally:
            os.close(waiter_fd)
            done.set()

    threading.Thread(target=wait, name='slai-communication-lock', daemon=True).start()
    if not done.wait(timeout):
        with guard:
            if not done.is_set():
                outcome['abandoned'] = True
        if outcome['abandoned']:
            fcntl.flock(fd, fcntl.LOCK_UN)       # covers a grant that raced with giving up
            raise TimeoutError('Communication service lock unavailable')
    if outcome['error'] is not None:
        raise outcome['error']
    return release


class AuthenticationThrottled(PermissionError):
    """Refused before any password check. ``report`` is False once this window was audited."""
    def __init__(self, reason: str, report: bool):
        super().__init__('Communication authentication failed')
        self.reason = reason
        self.report = report


@dataclass(frozen=True)
class AuthTicket:
    """One throttled password attempt prepared under the lock and verified outside it."""
    user: str
    generation: str | None
    token_hash: str | None
    vault: bytes | None


class KeyStore:
    """Service-only state. Every operation must acquire locked() and reload state.

    Cross-process advisory lock (all cooperating writers/readers use this class).
    Root credentials remain in a protected machine file; deployment must isolate OS identities.
    """
    def __init__(self, directory: Path, trusted_root: str, *, credentials_path: Path | None = None):
        self.directory = Path(directory).absolute()
        self.credentials_path = (Path(credentials_path).absolute() if credentials_path
                                 else self.directory / 'service.env')
        if not isinstance(trusted_root, str) or not _HEX.fullmatch(trusted_root):
            raise ValueError('An independent root fingerprint is required')
        self._thread_lock = threading.RLock()
        self._state_cache: tuple[str, dict] | None = None
        self._access_cache: tuple[str, dict] | None = None
        self._unknown_attempts: OrderedDict[str, dict] = OrderedDict()
        self._dummy_vault: bytes | None = None
        self._validate_directories()
        self._recover_root_rotation()
        self._load_credentials(_parse_credentials(self.credentials_path))
        if not hmac.compare_digest(self.root_signer.key_id, trusted_root):
            raise PermissionError('Root fingerprint mismatch')
        self.root_pin = trusted_root

    def _load_credentials(self, values: dict[str, bytes]) -> None:
        self.root_signer = sldc.Ed25519Signer.from_seed(values['SLAI_COMM_ROOT_SEED'])
        self._state_private = values['SLAI_COMM_STATE_PRIVATE']
        self.state_recipient = sldc.x25519_recipient(values['SLAI_COMM_STATE_PUBLIC'])

    def _validate_directories(self) -> None:
        _private_directory(self.directory)
        for name in ('accounts', 'journal', 'audit'):
            _private_directory(self.directory / name)

    @classmethod
    def initialize(cls, directory: Path, *, credentials_path: Path | None = None) -> str:
        directory = Path(directory).absolute()
        credentials = Path(credentials_path).absolute() if credentials_path else directory / 'service.env'
        if credentials != directory / 'service.env' and credentials.exists():
            raise FileExistsError('Credential file already exists')
        directory.mkdir(mode=0o700, parents=False, exist_ok=False)
        if os.name == 'nt':
            restrict_windows_acl(directory)
        seed = os.urandom(32)
        private, public = sldc.x25519_generate()
        pin = sldc.Ed25519Signer.from_seed(seed).key_id
        write_private_bytes(credentials, _credential_text(seed, private, public))
        for name in ('accounts', 'journal', 'audit'):
            (directory / name).mkdir(mode=0o700)
        store = cls(directory, pin, credentials_path=credentials)
        epoch, entry = new_epoch()
        store.save(dict(schema=STATE_SCHEMA, revision=0, current_epoch=epoch, epochs={epoch: entry},
                        accounts={}, roots=[dict(key_id=pin, from_seq=0, succession=None)],
                        approvals={}, retention=dict(rules=[], holds={}), legacy_audit=None),
                   initial=True)
        sync_directory(directory)
        sync_directory(directory.parent)
        return pin

    # -- locking ------------------------------------------------------------------------------------
    @contextmanager
    def locked(self) -> Iterator[None]:
        """Exclusive cross-process lock with a bounded wait; failure raises (fail closed)."""
        self._validate_directories()
        if not self._thread_lock.acquire(timeout=LOCK_TIMEOUT_SECONDS):
            raise TimeoutError('Communication service lock unavailable')
        try:
            with self._process_lock():
                self._validate_directories()
                yield
        finally:
            self._thread_lock.release()

    @contextmanager
    def _process_lock(self) -> Iterator[None]:
        """The cross-process lock on ``.lock``."""
        fd = _private_fd(self.directory / '.lock', os.O_CREAT | os.O_RDWR)
        with os.fdopen(fd, 'r+b', buffering=0) as handle:
            release = self._acquire_file_lock(handle)
            try:
                yield
            finally:
                release()

    @staticmethod
    def _acquire_file_lock(handle: Any) -> Any:
        if os.name == 'posix':
            return _posix_lock(handle.fileno(), LOCK_TIMEOUT_SECONDS)
        if os.name != 'nt':
            raise OSError('Unsupported locking platform')
        import msvcrt

        def release() -> None:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

        # Windows has no blocking wait with a usable bound (LK_LOCK retries once a second), so poll.
        deadline, delay = time.monotonic() + LOCK_TIMEOUT_SECONDS, 0.0002
        while True:
            try:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return release
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Communication service lock unavailable') from None
                time.sleep(delay)
                delay = min(delay * 1.5, 0.002)

    # -- state --------------------------------------------------------------------------------------
    def load(self, *, allow_legacy: bool = False) -> dict:
        """Return a private copy of verified state. Unchanged ciphertext is not decrypted again."""
        data = _read_private(self.directory / 'state.sldc', sldc.MAX_PACKAGE_BYTES)
        digest = hashlib.sha256(data).hexdigest()
        if self._state_cache is None or self._state_cache[0] != digest:
            package = open_encrypted(data, private_key=self._state_private)
            require_trusted(package, self.root_pin)
            state = package.document['extensions'][STATE_EXTENSION]
            self._validate_state(state)
            self._state_cache = (digest, state)
        state = copy.deepcopy(self._state_cache[1])
        if state['schema'] == LEGACY_STATE_SCHEMA and not allow_legacy:
            raise UpgradeRequired('Run "python -m src.communication ... upgrade" before using this service')
        return state

    def _validate_state(self, state: dict) -> None:
        if (state['schema'] not in (STATE_SCHEMA, LEGACY_STATE_SCHEMA)
                or type(state['revision']) is not int or state['revision'] < 0):
            raise ValueError('Unsupported key state')
        current = state['schema'] == STATE_SCHEMA
        active = []
        for epoch, entry in state['epochs'].items():
            if not _EPOCH.fullmatch(epoch) or entry['status'] not in EPOCH_STATES:
                raise ValueError('Invalid epoch state')
            if entry['status'] != 'destroyed':
                decode_key(entry['private_key'])
            elif entry['private_key'] is not None:
                raise ValueError('Destroyed record key must not be retained')
            decode_key(entry['public_key'])
            decode_key(entry['audit_private_key']); decode_key(entry['audit_public_key'])
            if not _HEX.fullmatch(entry['signer_key_id']):
                raise ValueError('Invalid epoch signer')
            if entry['status'] == 'active':
                active.append(epoch)
                if sldc.Ed25519Signer.from_seed(decode_key(entry['signing_seed'])).key_id != entry['signer_key_id']:
                    raise ValueError('Active signer mismatch')
            elif entry['signing_seed'] is not None:
                raise ValueError('Inactive signing seed must not be retained')
        if active != [state['current_epoch']]:
            raise ValueError('Exactly one current epoch required')
        for user, account in state['accounts'].items():
            username(user)
            if (account['status'] not in ('active', 'revoked') or not _EPOCH.fullmatch(account['generation'])
                    or not _HEX.fullmatch(account['token_hash'])):
                raise ValueError('Invalid account state')
            validate_scope(account['scope'])
            if current:
                validate_permissions(account['permissions'])
                if not _HEX.fullmatch(account['vault_sha256']):
                    raise ValueError('Invalid account vault digest')
        if current and state['roots'][-1]['key_id'] != self.root_pin:
            raise CommunicationIntegrityError('State root history does not end at the pinned root')

    def save(self, state: dict, *, initial: bool = False) -> None:
        write_signed(self.directory / 'state.sldc', 'SLAI communication service state',
                     STATE_EXTENSION, state, self.root_signer, self.state_recipient,
                     overwrite=not initial)

    # -- accounts and password verification ---------------------------------------------------------
    def vault_path(self, user: str, generation: str) -> Path:
        return self.directory / 'accounts' / f'{user}-{generation}.sldc'

    def issue(self, state: dict, user: str, password: str, scope: dict, *,
              permissions: Any = ('read',), expires_at: str | None = None,
              principal_id: str | None = None, must_change: bool = False) -> None:
        """Prepare an immutable password vault before committing state. Old generations become invalid."""
        user = username(user); check_new_password(password); scope = validate_scope(scope)
        permissions = validate_permissions(permissions)
        if expires_at is not None:
            timestamp_us(expires_at)
        if principal_id is not None:
            identifier(principal_id)
        token = os.urandom(32); generation = uuid4().hex
        value = dict(schema='slai.communication-account.v2', username=user,
                     generation=generation, token=encode_key(token))
        path = self.vault_path(user, generation)
        write_signed(path, 'SLAI communication account', VAULT_EXTENSION, value, self.root_signer,
                     sldc.password_recipient(password))
        state['accounts'][user] = dict(status='active', generation=generation,
                                       token_hash=_token_hash(token), scope=scope,
                                       permissions=permissions, expires_at=expires_at,
                                       principal_id=principal_id, must_change=bool(must_change),
                                       vault_sha256=hashlib.sha256(_read_private(path, sldc.MAX_PACKAGE_BYTES)).hexdigest())

    def _read_vault(self, user: str, account: dict) -> bytes:
        data = _read_private(self.vault_path(user, account['generation']), sldc.MAX_PACKAGE_BYTES)
        if hashlib.sha256(data).hexdigest() != account['vault_sha256']:
            raise CommunicationIntegrityError('Credential vault differs from the committed account')
        return data

    def _throttle_delay(self, failures: int, free: int) -> float:
        return 0.0 if failures <= free else float(2 ** min(failures - free - 1, MAX_BACKOFF_EXPONENT))

    def begin_authentication(self, state: dict, user: str, *, local_reader: bool = False) -> AuthTicket:
        """Charge one attempt before the expensive KDF (call under locked()).

        Unknown and inactive accounts take the same path and the same KDF cost.
        """
        now = time.time()
        free = 0 if local_reader else FREE_FAILURES
        account = state['accounts'].get(user)
        known = bool(account) and account_active(account, now)
        access = self.load_access()
        if known:
            bucket = access['throttle'].get(user, {})
            if bucket.get('generation') != account['generation']:
                bucket = {}
        else:
            bucket = self._unknown_attempts.get(user, {})
        failures = bucket.get('failures', 0)
        if failures >= LOCKOUT_FAILURES or now < bucket.get('retry_at', 0):
            report = not bucket.get('reported', False)
            if report:
                bucket['reported'] = True
                if known:
                    self.save_access(access)
            raise AuthenticationThrottled('locked' if failures >= LOCKOUT_FAILURES else 'throttled', report)
        failures += 1
        bucket = dict(failures=failures, retry_at=now + self._throttle_delay(failures, free) if failures > free else 0)
        if known:
            access['throttle'][user] = dict(bucket, generation=account['generation'])
            self.save_access(access)
            return AuthTicket(user, account['generation'], account['token_hash'],
                              self._read_vault(user, account))
        self._unknown_attempts[user] = bucket
        self._unknown_attempts.move_to_end(user)
        while len(self._unknown_attempts) > 1024:
            self._unknown_attempts.popitem(last=False)
        return AuthTicket(user, None, None, None)

    def verify_password(self, ticket: AuthTicket, password: str) -> bool:
        """The memory-hard check. Call WITHOUT holding the service lock."""
        usable = isinstance(password, str) and 14 <= len(password) <= 1024
        candidate = password if usable else 'invalid-password-placeholder'
        with _KDF_SLOTS:
            data = ticket.vault
            if data is None:
                if self._dummy_vault is None:
                    self._dummy_vault = sldc.dumps_package(
                        sldc.new_package('SLAI communication account'),
                        recipients=[sldc.password_recipient(secrets.token_urlsafe(32))])
                data = self._dummy_vault
            try:
                package = open_encrypted(data, password=candidate)
            except (ValueError, OSError):
                return False
        if ticket.vault is None or not usable:
            return False
        try:
            self._check_vault(package, ticket)
        except (ValueError, KeyError, TypeError):
            return False
        return True

    def _check_vault(self, package: Any, ticket: AuthTicket) -> None:
        # The vault digest is pinned in state, which also covers vaults signed by an earlier root.
        results = sldc.verify_package(package, trusted_keys=[self.root_pin])
        if len(results) != 1 or results[0]['state'] not in ('valid_unknown_signer', 'valid_trusted'):
            raise CommunicationIntegrityError('Credential vault signature invalid')
        value = package.document['extensions'][VAULT_EXTENSION]
        if (value['schema'] != 'slai.communication-account.v2' or value['username'] != ticket.user
                or value['generation'] != ticket.generation or not hmac.compare_digest(
                    _token_hash(decode_key(value['token'])), ticket.token_hash)):
            raise CommunicationIntegrityError('Account credential mismatch')

    def finish_authentication(self, state: dict, ticket: AuthTicket, verified: bool) -> dict:
        """Re-check the committed account after the KDF (call under locked())."""
        account = state['accounts'].get(ticket.user)
        if (not verified or not account or not account_active(account)
                or account['generation'] != ticket.generation):
            raise PermissionError('Communication authentication failed')
        access = self.load_access()
        if access['throttle'].pop(ticket.user, None) is not None:
            self.save_access(access)
        return account

    # -- sessions (kept apart from key state so that routine logins never rewrite it) ---------------
    def load_access(self) -> dict:
        path = self.directory / 'access.sldc'
        try:
            data = _read_private(path, sldc.MAX_PACKAGE_BYTES)
        except FileNotFoundError:
            return dict(schema='slai.communication-access.v1', throttle={}, sessions={})
        digest = hashlib.sha256(data).hexdigest()
        if self._access_cache is None or self._access_cache[0] != digest:
            package = open_encrypted(data, private_key=self._state_private)
            require_trusted(package, self.root_pin)
            self._access_cache = (digest, package.document['extensions'][ACCESS_EXTENSION])
        return copy.deepcopy(self._access_cache[1])

    def save_access(self, access: dict) -> None:
        write_signed(self.directory / 'access.sldc', 'SLAI communication access state', ACCESS_EXTENSION,
                     access, self.root_signer, self.state_recipient, overwrite=True)

    @staticmethod
    def _live(session: dict, now: float) -> bool:
        return (now - session['created'] < SESSION_ABSOLUTE_SECONDS
                and now - session['seen'] < SESSION_IDLE_SECONDS)

    def create_session(self, user: str, account: dict) -> tuple[str, float]:
        now = time.time()
        access = self.load_access()
        sessions = {key: item for key, item in access['sessions'].items() if self._live(item, now)}
        own = sorted((key for key, item in sessions.items() if item['user'] == user),
                     key=lambda key: sessions[key]['created'])
        for key in own[:max(0, len(own) - SESSIONS_PER_USER + 1)]:
            del sessions[key]
        token = secrets.token_urlsafe(32)
        sessions[_token_hash(token.encode('ascii'))] = dict(
            user=user, generation=account['generation'], created=now, seen=now)
        access['sessions'] = sessions
        self.save_access(access)
        return token, now + SESSION_ABSOLUTE_SECONDS

    def resolve_session(self, state: dict, token: str) -> tuple[str, dict]:
        """Return (user, committed account) for a live session; scope and permissions are current."""
        denied = PermissionError('Communication session is invalid or expired')
        if not isinstance(token, str) or not 32 <= len(token) <= 128 or not token.isascii():
            raise denied
        now = time.time()
        key = _token_hash(token.encode('ascii'))
        access = self.load_access()
        session = access['sessions'].get(key)
        if not session:
            raise denied
        account = state['accounts'].get(session['user'])
        if (not self._live(session, now) or not account or not account_active(account, now)
                or account['generation'] != session['generation']):
            del access['sessions'][key]
            self.save_access(access)
            raise denied
        if now - session['seen'] >= SESSION_TOUCH_SECONDS:
            session['seen'] = now
            self.save_access(access)
        return session['user'], account

    def end_sessions(self, *, token: str | None = None, user: str | None = None) -> int:
        access = self.load_access()
        key = _token_hash(token.encode('ascii')) if token and token.isascii() else None
        doomed = [item for item, value in access['sessions'].items()
                  if item == key or (user is not None and value['user'] == user)]
        for item in doomed:
            del access['sessions'][item]
        if doomed:
            self.save_access(access)
        return len(doomed)

    # -- archive and root key lifecycle -------------------------------------------------------------
    def rotate(self, state: dict, *, revoke_current: bool = False) -> str:
        previous = state['epochs'][state['current_epoch']]
        previous.update(status='revoked' if revoke_current else 'retired', signing_seed=None, ended_at=utc())
        epoch, entry = new_epoch()
        state['epochs'][epoch] = entry
        state['current_epoch'] = epoch
        return epoch

    def revoke_epoch(self, state: dict, epoch: str) -> None:
        if epoch == state['current_epoch']:
            self.rotate(state, revoke_current=True)
        else:
            entry = state['epochs'][epoch]
            if entry['status'] in ('revoked', 'destroyed'):
                raise ValueError('Epoch already revoked')
            entry.update(status='revoked', signing_seed=None, ended_at=utc())

    def destroy_epoch(self, state: dict, epoch: str) -> None:
        """Erase an inactive epoch's record-decryption key (its audit key stays for history)."""
        entry = state['epochs'][epoch]
        if epoch == state['current_epoch'] or entry['status'] == 'destroyed':
            raise ValueError('Only an inactive epoch can be destroyed')
        entry.update(status='destroyed', private_key=None, signing_seed=None,
                     ended_at=entry['ended_at'] or utc())

    def rotate_root(self, state: dict, *, from_seq: int) -> str:
        """Replace the root signing key and the state encryption key (call under locked()).

        Crash safe: the new credentials are staged first; the state replacement is
        the commit point; an interrupted rotation is completed on the next open.
        """
        seed = os.urandom(32)
        private, public = sldc.x25519_generate()
        signer = sldc.Ed25519Signer.from_seed(seed)
        staged = self.credentials_path.with_name(self.credentials_path.name + '.next')
        staged.unlink(missing_ok=True)
        write_private_bytes(staged, _credential_text(seed, private, public))
        statement = sldc.new_package('SLAI communication root succession', extensions={
            SUCCESSION_EXTENSION: dict(previous=self.root_pin, next=signer.key_id,
                                       from_seq=from_seq, timestamp=utc())})
        statement = sldc.sign_package(statement, self.root_signer, purpose='authorship')
        statement = sldc.sign_package(statement, signer, purpose='approval')
        state['roots'].append(dict(key_id=signer.key_id, from_seq=from_seq,
                                   succession=base64.b64encode(sldc.dumps_package(statement)).decode('ascii')))
        write_signed(self.directory / 'state.sldc', 'SLAI communication service state', STATE_EXTENSION,
                     state, signer, sldc.x25519_recipient(public), overwrite=True)
        os.replace(staged, self.credentials_path)
        sync_directory(self.credentials_path.parent)
        self._load_credentials(_parse_credentials(self.credentials_path))
        self.root_pin = signer.key_id
        self._state_cache = self._access_cache = None
        (self.directory / 'access.sldc').unlink(missing_ok=True)  # revokes every session
        return signer.key_id

    def _recover_root_rotation(self) -> None:
        staged = self.credentials_path.with_name(self.credentials_path.name + '.next')
        if not staged.exists():
            return
        self._thread_lock.acquire()
        try:
            with self._process_lock():
                if not staged.exists():
                    return
                values = _parse_credentials(staged)
                data = _read_private(self.directory / 'state.sldc', sldc.MAX_PACKAGE_BYTES)
                try:
                    package = open_encrypted(data, private_key=values['SLAI_COMM_STATE_PRIVATE'])
                    require_trusted(package, sldc.Ed25519Signer.from_seed(values['SLAI_COMM_ROOT_SEED']).key_id)
                except ValueError:
                    staged.unlink()  # the new state never committed: keep the old credentials
                    logger.warning('Discarded credentials from an uncommitted root rotation')
                else:
                    os.replace(staged, self.credentials_path)
                    (self.directory / 'access.sldc').unlink(missing_ok=True)
                    sync_directory(self.credentials_path.parent)
                    logger.warning('Completed an interrupted root rotation; pin the new root fingerprint')
        finally:
            self._thread_lock.release()

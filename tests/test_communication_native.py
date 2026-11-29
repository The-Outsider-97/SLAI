"""Native SLDC release regressions; no cryptographic test doubles."""
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.communication.communication_security import _read_private, read_encrypted
from src.communication.communication_storage import CommunicationJournal
from src.communication.communication_types import new_message
from src.utils import sldc


def _append_in_child(directory, pin, record, start, results):
    """Spawn-safe worker: independent process and native SLDC journal."""
    try:
        journal = CommunicationJournal(Path(directory), pin)
        if not start.wait(60):
            raise TimeoutError('Writer start timed out')
        journal.append(record)
    except FileExistsError:
        results.put('duplicate')
    except Exception as exc:
        results.put(type(exc).__name__)
    else:
        results.put('committed')


def _interrupt_revocation(directory, pin, after_replace):
    journal = CommunicationJournal(Path(directory), pin)
    state = Path(directory) / 'state.sldc'
    replace = os.replace
    def checkpoint(source, destination):
        if destination == state:
            if after_replace:
                replace(source, destination)
            os._exit(73)
        return replace(source, destination)
    with patch.object(os, 'replace', side_effect=checkpoint):
        journal.revoke_user('reader')


class NativeCommunicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / 'service'
        self.pin = CommunicationJournal.initialize(self.directory)
        self.journal = CommunicationJournal(self.directory, self.pin)
        self.password = 'fixture-reader-passphrase-01'
        self.scope = dict(agents=['sender'], sessions=['session'],
                          kinds=['event'], classifications=['internal'])
        self.journal.add_user('reader', self.password, self.scope)

    def record(self, **kwargs):
        params = dict(session_id='session', classification='internal')
        params.update(kwargs)
        return new_message('sender', 'recipient', 'event', {'value': 'fixture'}, **params)

    def test_native_scope_rotation_restart_and_revocation(self):
        record = self.record()
        path = self.journal.append(record)
        self.assertEqual(sldc.inspect_package(path)['container'], 'encrypted')
        with self.assertRaises(sldc.SLDCDecryptionError):
            sldc.read_package(path)
        with self.assertRaises(PermissionError):
            self.journal.view('reader', 'incorrect-fixture-password')
        self.assertEqual(self.journal.view('reader', self.password)['records'], [record])
        self.journal.append(self.record(classification='restricted'))
        self.journal.append(self.record(session_id='other'))
        self.assertEqual(self.journal.view('reader', self.password)['records'], [record])
        with self.assertRaises(PermissionError):
            self.journal.view('reader', self.password, session='other')
        with self.assertRaises(FileExistsError):
            self.journal.append(record)
        old_epoch = self.journal.status()['current_epoch']
        self.journal.rotate_keys()
        restarted = CommunicationJournal(self.directory, self.pin)
        self.assertEqual(restarted.view('reader', self.password)['records'], [record])
        with self.assertRaises(FileExistsError):
            restarted.append(record)
        restarted.revoke_epoch(old_epoch)
        self.assertEqual(self.journal.view('reader', self.password)['records'], [])
        restarted.revoke_user('reader')
        with self.assertRaises(PermissionError):
            self.journal.view('reader', self.password)

    @unittest.skipUnless(hasattr(__import__('socket'), 'SO_PEERCRED'), 'requires Linux peer credentials')
    def test_peer_bound_sender_uses_native_journal_without_caller_identity(self):
        import json
        import socket
        from src.communication import AgentCommunication
        from src.communication.communication_service import CommunicationSenderService

        delivered = []
        client = AgentCommunication('sender', self.journal, lambda r: r['recipient'] == 'recipient',
                                    lambda r: r, lambda recipient, r: delivered.append(r['id']))
        service = CommunicationSenderService({os.geteuid(): client})
        def submit(body, broker=service):
            peer, server = socket.socketpair()
            with peer:
                peer.sendall(json.dumps(body).encode() + b'\n')
                broker.serve_connection(server)
                return json.loads(peer.recv(1024))
        request = dict(kind='event', payload={}, session_id='session', recipient='recipient')
        for field in ('sender', 'classification'):
            self.assertEqual(submit(dict(request, **{field: 'provided'})), {'ok': False})
        self.assertEqual(submit(request, CommunicationSenderService({})), {'ok': False})
        self.assertEqual(submit(dict(request, recipient='other')), {'ok': False})
        result = submit(request)
        self.assertTrue(result['ok'])
        self.assertEqual(delivered, [result['id']])
        row, = self.journal.view('reader', self.password, record_id=result['id'])['records']
        self.assertEqual(row['sender'], 'sender')

    def test_signed_import_dry_run_replay_conflict_and_unapproved_input(self):
        import hashlib
        record = self.record()
        signer = sldc.Ed25519Signer.from_seed(os.urandom(32))
        private, public = sldc.x25519_generate()
        source = self.directory.parent / 'legacy.sldc'
        def stage(value):
            package = sldc.new_package('legacy', extensions={'slai.communication': value})
            sldc.write_package(source, sldc.sign_package(package, signer, purpose='authorship'),
                               recipients=[sldc.x25519_recipient(public)], overwrite=True)
            return hashlib.sha256(source.read_bytes()).hexdigest()
        kwargs = dict(source_key=private, source_signer=signer.key_id, approved_sha256=stage(record))
        migrate = self.journal.import_signed_record
        self.assertEqual(migrate(source, **kwargs)['status'], 'pending')
        self.assertEqual(self.journal.view('reader', self.password)['records'], [])
        with self.assertRaises(ValueError):
            migrate(source, **dict(kwargs, approved_sha256='0' * 64), apply=True)
        with self.assertRaises(ValueError):
            migrate(source, **dict(kwargs, source_signer=self.pin), apply=True)
        self.assertEqual(migrate(source, **kwargs, apply=True)['status'], 'imported')
        self.journal.rotate_keys()
        self.assertEqual(migrate(source, **kwargs, apply=True)['status'], 'already_present')
        kwargs['approved_sha256'] = stage(dict(record, payload={'value': 'changed'}))
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            migrate(source, **kwargs, apply=True)
        self.assertEqual(self.journal.view('reader', self.password)['records'], [record])

    def test_backup_checkpoint_restores_and_detects_loss_across_rotation(self):
        import shutil
        path = self.journal.append(self.record())
        self.journal.rotate_keys()
        self.journal.revoke_user('reader')
        expected = self.journal.backup_checkpoint()
        restored = self.directory.parent / 'restore'
        shutil.copytree(self.directory, restored)
        replica = CommunicationJournal(restored, self.pin)
        self.assertEqual(replica.backup_checkpoint(expected), expected)
        (restored / path.relative_to(self.directory)).unlink()
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            replica.backup_checkpoint(expected)
        with self.assertRaises(PermissionError):
            replica.view('reader', self.password)
        self.assertEqual(self.journal.backup_checkpoint(expected), expected)

    def test_failed_first_publication_leaves_no_destination(self):
        record = self.record()
        replace = os.replace
        def reject_message(source, destination):
            if Path(destination).stem == record['id']:
                self.assertFalse(Path(destination).exists())
                raise OSError('publication interrupted')
            return replace(source, destination)
        with patch.object(os, 'replace', side_effect=reject_message), self.assertRaises(OSError):
            self.journal.append(record)
        self.assertEqual(list((self.directory / 'journal').rglob('*.sldc')), [])
        self.journal.append(record)
        self.assertEqual(self.journal.view('reader', self.password)['records'], [record])

    def test_governance_lease_reassessed_after_native_append(self):
        from dataclasses import replace
        from src.agents.governance.effect_boundary import (
            EffectBoundary, governed_scope, install_effect_boundary, installed_effect_boundary)
        from src.agents.governance.processing_context import Decision, Operation, ProcessingContext, ProcessingDecision
        from src.agents.governance.reassessment import ReassessmentEngine
        from src.communication import AgentCommunication, DeliveryError

        context = ProcessingContext(Operation.SHARE, 'coordination', agent_id='sender', recipients=('recipient',))
        decision = ProcessingDecision(context.request_id, Decision.ALLOW, (), 'policy', 'test-context')
        engine = ReassessmentEngine(lambda _: decision)
        self.addCleanup(engine.close)
        lease = engine.track(context, decision)
        boundary = EffectBoundary(engine, mode_provider=lambda: 'enforce')
        self.addCleanup(install_effect_boundary, installed_effect_boundary())
        install_effect_boundary(boundary)
        delivered = []
        calls = []
        def policy(record):
            calls.append(record['id'])
            if len(calls) == 2:
                engine.terminate(lease.auth_id, 'permission withdrawn')
            return True
        client = AgentCommunication('sender', self.journal, policy, lambda r: r,
                                    lambda recipient, record: delivered.append(record))
        with governed_scope('sender', replace(decision, authorization_id=lease.auth_id), context):
            with self.assertRaises(DeliveryError) as error:
                client.send('recipient', 'event', {}, session_id='session')
        self.assertEqual(delivered, [])
        events = self.journal.read_audit()['events']
        self.assertCountEqual([e['status'] for e in events if e['operation_id'] == error.exception.message_id],
                              ['intent', 'not_dispatched'])
        self.assertEqual(calls, [error.exception.message_id] * 2)
        self.assertEqual(self.journal.view('reader', self.password)['records'][0]['id'], calls[0])

    def test_audit_failure_prevents_disclosure(self):
        self.journal.append(self.record())
        original = self.journal._audit
        def fail_final(state, actor, action, status, **kwargs):
            if action == 'view' and status == 'allowed':
                raise OSError('injected final audit persistence failure')
            return original(state, actor, action, status, **kwargs)
        with patch.object(self.journal, '_audit', side_effect=fail_final):
            with self.assertRaises(OSError):
                self.journal.view('reader', self.password)
        events = self.journal.read_audit(limit=100)['events']
        self.assertFalse(any(e['action'] == 'view' and e['status'] == 'allowed' for e in events))

    def test_explicit_filters_only_narrow_authorized_records(self):
        record = self.record(task_id='task', correlation_id='correlation')
        self.journal.append(record)
        self.journal.append(self.record(task_id='other'))
        view = lambda **filters: self.journal.view('reader', self.password, **filters)['records']
        self.assertEqual(view(sender='sender', recipient='recipient', task='task',
                              correlation='correlation', classification='internal',
                              record_id=record['id']), [record])
        self.assertEqual(view(sender='recipient'), [])
        with self.assertRaises(PermissionError):
            view(classification='restricted')

    def test_admin_actor_bound_to_os(self):
        from src.communication.communication_security import operator_principal
        with self.assertRaises(PermissionError):
            CommunicationJournal(self.directory, self.pin, operator_id='impersonated')
        self.journal.rotate_keys()
        events = self.journal.read_audit()['events']
        self.assertEqual({e['actor'] for e in events if e['action'] == 'rotate_keys'},
                         {operator_principal()})

    @unittest.skipUnless(os.name == 'posix', 'POSIX directory sync')
    def test_directory_sync_error_prevents_disclosure(self):
        import stat
        real_sync = os.fsync
        def fail_directory(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError('directory sync failed')
            return real_sync(fd)
        self.journal.append(self.record())
        with patch('os.fsync', side_effect=fail_directory), self.assertRaises(OSError):
            self.journal.view('reader', self.password)

    @unittest.skipUnless(hasattr(__import__('socket'), 'SO_PEERCRED') and os.name == 'posix',
                         'Linux Unix peer credentials')
    def test_local_reader_policy_and_restart_backoff(self):
        import json
        import socket
        from threading import Thread
        from src.communication.communication_service import CommunicationReaderService

        def request(policy, body, accounts=None):
            journal = CommunicationJournal(self.directory, self.pin)
            service = CommunicationReaderService(journal, {os.geteuid(): 'reader'} if accounts is None
                                                 else accounts, policy)
            client, server = socket.socketpair()
            thread = Thread(target=service.serve_connection, args=(server,))
            thread.start()
            try:
                with client, client.makefile('rb') as response:
                    client.settimeout(10)
                    client.sendall(json.dumps(body).encode() + bytes([10]))
                    return json.loads(response.readline())
            finally:
                thread.join(10)
                self.assertFalse(thread.is_alive())

        record = self.record()
        self.journal.append(record)
        body = {'password': self.password}
        allow = lambda user, message: user == 'reader'
        self.assertEqual(request(allow, body)['records'], [record])
        self.assertEqual(request(lambda user, message: False, body)['records'], [])
        self.assertEqual(request(allow, body, accounts={}), {'ok': False})
        self.assertEqual(request(allow, dict(body, user='admin')), {'ok': False})
        with patch('src.communication.communication_security.time.time', return_value=2000000000):
            self.assertEqual(request(allow, {'password': 'wrong-test-password'}), {'ok': False})
            self.assertEqual(request(allow, body), {'ok': False})
        with patch('src.communication.communication_security.time.time', return_value=2000000002):
            self.assertEqual(request(allow, body)['records'], [record])
        self.journal.revoke_user('reader')
        self.assertEqual(request(allow, body), {'ok': False})

    def test_restart_at_state_publication_boundary(self):
        self.journal.append(self.record())
        ctx = multiprocessing.get_context('spawn')
        for after_replace in (False, True):
            with self.subTest(after_replace=after_replace):
                child = ctx.Process(target=_interrupt_revocation,
                                    args=(str(self.directory), self.pin, after_replace))
                child.start()
                try:
                    child.join(30)
                    self.assertEqual(child.exitcode, 73)
                finally:
                    if child.is_alive():
                        child.terminate()
                        child.join(10)
                    child.close()
                recovered = CommunicationJournal(self.directory, self.pin)
                if after_replace:
                    with self.assertRaises(PermissionError):
                        recovered.view('reader', self.password)
                else:
                    self.assertEqual(len(recovered.view('reader', self.password)['records']), 1)
                audit = recovered.read_audit()['events']
                attempts = [e for e in audit if e['action'] == 'revoke_user']
                self.assertEqual(len(attempts), 2 if after_replace else 1)
                self.assertTrue(all(e['status'] == 'intent' for e in attempts))

    @unittest.skipUnless(os.name == 'posix' and os.getenv('SLAI_TEST_SECOND_UID') == '1',
                         'requires a provisioned second POSIX identity')
    def test_separate_uid_cannot_read_or_administer_service(self):
        import subprocess
        from textwrap import dedent

        message = self.journal.append(self.record())
        parent = self.directory.parent
        # Only this disposable parent is traversable. The service keeps its own private mode.
        parent.chmod(0o711)
        control = parent / 'public-control'
        control.write_bytes(b'control')
        control.chmod(0o644)
        paths = [self.directory / name for name in ('state.sldc', 'service.env', '.lock')]
        paths.extend([message, next((self.directory / 'accounts').glob('*.sldc')),
                      next((self.directory / 'audit').glob('*/*.sldc'))])
        probe = dedent("""
            import os, sys
            from pathlib import Path
            owner, control, root, *paths = sys.argv[1:]
            if os.geteuid() in (0, int(owner)) or Path(control).read_bytes() != b'control':
                raise RuntimeError('second identity or public control failed')
            for path in paths:
                for mode in ('rb', 'r+b'):
                    try:
                        with open(path, mode):
                            raise RuntimeError('unexpected direct access')
                    except PermissionError:
                        pass
            try:
                with (Path(root) / 'unauthorized-create').open('xb'):
                    raise RuntimeError('unexpected directory write')
            except PermissionError:
                pass
        """)
        subprocess.run(['sudo', '-n', '-u', 'nobody', '--', '/usr/bin/python3', '-I', '-c', probe,
                        str(os.geteuid()), str(control), str(self.directory), *map(str, paths)],
                       check=True, timeout=30)

    def test_persistent_state_replace_denial_preserves_account_and_audit(self):
        state_path = self.directory / 'state.sldc'
        previous = state_path.read_bytes()
        real_replace = os.replace
        denied = PermissionError('injected persistent access denial')
        denied.winerror = 5
        def deny_state(source, destination):
            if destination == state_path:
                raise denied
            return real_replace(source, destination)
        with patch.object(os, 'replace', side_effect=deny_state), patch.object(sldc.time, 'sleep'):
            with self.assertRaises(PermissionError):
                self.journal.revoke_user('reader')
        self.assertEqual(state_path.read_bytes(), previous)
        recovered = CommunicationJournal(self.directory, self.pin)
        self.assertEqual(recovered.status()['accounts']['reader']['status'], 'active')
        events = [event for event in recovered.read_audit()['events']
                  if event['action'] == 'revoke_user']
        self.assertCountEqual([event['status'] for event in events], ['intent', 'uncertain'])
        self.assertEqual(len({event['operation_id'] for event in events}), 1)

    def test_wrong_root_and_corrupt_archive(self):
        record = self.record()
        path = self.journal.append(record)
        wrong_pin = '0' * 64 if self.pin != '0' * 64 else '1' * 64
        with self.assertRaises(PermissionError):
            CommunicationJournal(self.directory, wrong_pin)
        path.write_bytes(b'not an SLDC container')
        with self.assertRaises(ValueError):
            self.journal.view('reader', self.password)

    def test_unencrypted_and_wrong_key_rejected(self):
        path = self.directory / 'plain.sldc'
        sldc.write_package(path, sldc.new_package('test fixture'))
        with self.assertRaises(ValueError):
            read_encrypted(path)
        encrypted = self.journal.append(self.record())
        wrong_private, _ = sldc.x25519_generate()
        with self.assertRaises(sldc.SLDCDecryptionError):
            read_encrypted(encrypted, private_key=wrong_private)

    @unittest.skipUnless(os.name == 'posix', 'POSIX inode/mode checks; not NTFS ACL evidence')
    def test_private_file_rejects_unsafe_inode(self):
        target = self.directory / 'secret'
        target.touch(mode=0o600)
        target.write_bytes(b'fixture')
        self.assertEqual(_read_private(target, 16), b'fixture')
        with self.assertRaises(ValueError):
            _read_private(target, 2)
        alias = self.directory / 'alias'
        alias.symlink_to(target)
        with self.assertRaises(OSError):
            _read_private(alias, 16)
        alias.unlink()
        os.link(target, alias)
        with self.assertRaises(PermissionError):
            _read_private(target, 16)
        alias.unlink()
        target.chmod(0o644)
        with self.assertRaises(PermissionError):
            _read_private(target, 16)
        fifo = self.directory / 'fifo'
        os.mkfifo(fifo, 0o600)
        with self.assertRaises(PermissionError):
            _read_private(fifo, 16)

    @unittest.skipUnless(os.name == 'posix', 'POSIX symlink and mode regression')
    def test_managed_directory_substitution_rejected(self):
        alias = self.directory.parent / 'alias'
        alias.symlink_to(self.directory, target_is_directory=True)
        with self.assertRaises(PermissionError):
            CommunicationJournal(alias, self.pin)

        accounts = self.directory / 'accounts'
        moved = self.directory / 'accounts-old'
        accounts.rename(moved)
        accounts.symlink_to(moved, target_is_directory=True)
        with self.assertRaises(PermissionError):
            self.journal.view('reader', self.password)
        accounts.unlink()
        moved.rename(accounts)

        record = self.record()
        path = self.journal.append(record)
        epoch_dir = path.parent
        moved_epoch = epoch_dir.with_name('substituted')
        epoch_dir.rename(moved_epoch)
        epoch_dir.symlink_to(moved_epoch, target_is_directory=True)
        with self.assertRaises(PermissionError):
            self.journal.view('reader', self.password)
        with self.assertRaises(PermissionError):
            self.journal.append(self.record())
        epoch_dir.unlink()
        moved_epoch.rename(epoch_dir)
        epoch_dir.chmod(0o755)
        with self.assertRaises(PermissionError):
            self.journal.view('reader', self.password)
        epoch_dir.chmod(0o700)
        self.assertEqual(self.journal.view('reader', self.password)['records'], [record])

    def test_two_processes_cannot_commit_same_message(self):
        ctx = multiprocessing.get_context('spawn')
        start = ctx.Event()
        results = ctx.Queue()
        record = self.record()
        writers = [ctx.Process(target=_append_in_child,
                               args=(str(self.directory), self.pin, record, start, results))
                   for _ in range(2)]
        started = []
        try:
            for writer in writers:
                writer.start()
                started.append(writer)
            start.set()
            outcomes = [results.get(timeout=90) for _ in writers]
            self.assertCountEqual(outcomes, ['committed', 'duplicate'])
            for writer in started:
                writer.join(15)
                self.assertEqual(writer.exitcode, 0)
            self.assertEqual(self.journal.view('reader', self.password)['records'], [record])
        finally:
            for writer in started:
                if writer.is_alive():
                    writer.terminate()
                writer.join(15)
            results.close()
            results.join_thread()


if __name__ == '__main__':
    unittest.main()

"""Authentication, authorization, tamper, recovery and lifecycle tests on real SLDC cryptography."""
import multiprocessing
import os
import shutil
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from src.communication import communication_security as security
from src.communication.communication_admin import AdministratorSession
from src.communication.communication_index import CommunicationIndex
from src.communication.communication_security import verify_succession
from src.communication.communication_storage import EXPORT_EXTENSION, CommunicationJournal
from src.communication.communication_types import CommunicationIntegrityError, new_message
from src.utils import sldc

PASSWORD = 'fixture-reader-passphrase-01'
OTHER = 'fixture-second-passphrase-02'
ALL = dict(agents=['*'], sessions=['*'], kinds=['*'], classifications=['*'])


class ServiceCase(unittest.TestCase):
    anchored = False

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.directory = self.base / 'service'
        self.pin = CommunicationJournal.initialize(self.directory)
        self.anchors = self.base / 'anchors' if self.anchored else None
        self.journal = self.open()
        self.journal.add_user('reader', PASSWORD, ALL, permissions=('read', 'export'))

    def open(self, **kwargs):
        kwargs.setdefault('anchor_dir', self.anchors)
        return CommunicationJournal(self.directory, kwargs.pop('pin', self.pin), **kwargs)

    def record(self, **kwargs):
        params = dict(sender='alpha', recipient='beta', kind='event', payload={'n': 1}, session_id='s1')
        params.update(kwargs)
        sender, recipient, kind, payload = (params.pop(k) for k in ('sender', 'recipient', 'kind', 'payload'))
        return new_message(sender, recipient, kind, payload, **params)

    def add(self, **kwargs):
        record = self.record(**kwargs)
        self.journal.append(record)
        return record

    def ids(self, result):
        return [record['id'] for record in result['records']]

    def events(self, **match):
        events, after = [], None
        while True:
            page = self.journal.read_audit(limit=1000, after=after)
            events += page['events']
            after = page['next_cursor']
            if after is None:
                break
        return [e for e in events if all(e[k] == v for k, v in match.items())]


class AuthenticationTests(ServiceCase):
    def test_session_expiry_idle_logout_and_revocation_apply_immediately(self):
        record = self.add()
        token = self.journal.login('reader', PASSWORD)['token']
        self.assertEqual(self.ids(self.journal.search(token)), [record['id']])
        real = time.time()
        with patch.object(security.time, 'time', return_value=real + security.SESSION_IDLE_SECONDS + 1):
            with self.assertRaises(PermissionError):
                self.journal.search(token)
        with self.assertRaises(PermissionError):
            self.journal.search(token)  # an expired session is removed, not revived
        token = self.journal.login('reader', PASSWORD)['token']
        self.journal.logout(token)
        with self.assertRaises(PermissionError):
            self.journal.search(token)
        token = self.journal.login('reader', PASSWORD)['token']
        self.journal.set_scope('reader', dict(ALL, agents=['gamma']))
        self.assertEqual(self.journal.search(token)['records'], [])
        self.journal.set_permissions('reader', [])
        with self.assertRaises(PermissionError):
            self.journal.search(token)
        self.journal.set_permissions('reader', ['read'])
        self.journal.revoke_user('reader')
        with self.assertRaises(PermissionError):
            self.journal.search(token)

    def test_password_rotation_kills_sessions_and_old_password(self):
        token = self.journal.login('reader', PASSWORD)['token']
        self.journal.rotate_password('reader', OTHER)
        with self.assertRaises(PermissionError):
            self.journal.session_info(token)
        with self.assertRaises(PermissionError):
            self.journal.login('reader', PASSWORD)
        self.assertEqual(self.journal.login('reader', OTHER)['user'], 'reader')

    def test_token_is_not_stored_and_forged_tokens_fail(self):
        token = self.journal.login('reader', PASSWORD)['token']
        access = self.journal.store.load_access()
        self.assertNotIn(token, str(access))
        for forged in ('', 'x' * 43, token[:-1] + ('A' if token[-1] != 'A' else 'B'), token * 4, None):
            with self.subTest(forged=forged), self.assertRaises(PermissionError):
                self.journal.session_info(forged)

    def test_account_expiry(self):
        past = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
        self.journal.set_expiry('reader', future)
        token = self.journal.login('reader', PASSWORD)['token']
        self.journal.set_expiry('reader', past)
        with self.assertRaises(PermissionError):
            self.journal.search(token)
        with self.assertRaises(PermissionError):
            self.journal.login('reader', PASSWORD)

    def test_throttle_survives_restart_and_is_audited_once_per_window(self):
        base = time.time()
        with patch.object(security.time, 'time', return_value=base):
            for _ in range(security.FREE_FAILURES + 1):
                with self.assertRaises(PermissionError):
                    self.journal.login('reader', 'incorrect-passphrase-x')
            restarted = self.open()
            for _ in range(5):
                with self.assertRaises(PermissionError):
                    restarted.login('reader', PASSWORD)  # correct, but inside the backoff window
        throttled = self.events(action='login', reason='authentication_throttled')
        self.assertEqual(len(throttled), 1)
        with patch.object(security.time, 'time', return_value=base + 2):
            self.assertTrue(restarted.login('reader', PASSWORD)['token'])

    def test_lockout_after_bounded_consecutive_failures(self):
        access = self.journal.store.load_access()
        account = self.journal.status()['accounts']['reader']
        self.assertEqual(account['status'], 'active')
        generation = self.journal.store.load()['accounts']['reader']['generation']
        access['throttle']['reader'] = dict(failures=security.LOCKOUT_FAILURES, retry_at=0, generation=generation)
        with self.journal.store.locked():
            self.journal.store.save_access(access)
        with self.assertRaises(PermissionError):
            self.journal.login('reader', PASSWORD)
        self.journal.rotate_password('reader', OTHER)
        self.assertTrue(self.journal.login('reader', OTHER)['token'])

    def test_unknown_and_known_accounts_are_indistinguishable_and_pay_the_kdf(self):
        calls = []
        real = security.open_encrypted
        def spy(data, **credentials):
            if 'password' in credentials:
                calls.append(1)
            return real(data, **credentials)
        with patch.object(security, 'open_encrypted', side_effect=spy):
            for user in ('reader', 'nobody-here', 'Not A Name'):
                with self.assertRaisesRegex(PermissionError, 'authentication failed'):
                    self.journal.login(user, 'incorrect-passphrase-x')
        self.assertEqual(len(calls), 3)

    def test_password_check_does_not_hold_the_service_lock(self):
        seen = []
        real = self.journal.store.verify_password
        def while_checking(ticket, password):
            other = self.open()
            other.append(self.record())  # would deadlock/time out if the lock were held
            seen.append(True)
            return real(ticket, password)
        with patch.object(security, 'LOCK_TIMEOUT_SECONDS', 2), \
                patch.object(self.journal.store, 'verify_password', side_effect=while_checking):
            self.assertEqual(len(self.journal.view('reader', PASSWORD)['records']), 1)
        self.assertEqual(seen, [True])

    def test_lock_wait_is_bounded_and_an_abandoned_waiter_leaves_nothing_locked(self):
        holder, waiter = self.open(), self.open()
        with patch.object(security, 'LOCK_TIMEOUT_SECONDS', 0.3):
            with holder.store.locked():
                started = time.monotonic()
                with self.assertRaises(TimeoutError):
                    waiter.append(self.record())
                self.assertLess(time.monotonic() - started, 5)
        time.sleep(0.2)                      # the given-up waiter now receives and drops the lock
        with patch.object(security, 'LOCK_TIMEOUT_SECONDS', 5):
            self.add()
            waiter.append(self.record())
        self.assertTrue(self.journal.verify()['ok'])

    def test_revocation_during_password_check_is_honoured(self):
        real = self.journal.store.verify_password
        def revoke_meanwhile(ticket, password):
            result = real(ticket, password)
            self.open().revoke_user('reader')
            return result
        with patch.object(self.journal.store, 'verify_password', side_effect=revoke_meanwhile):
            with self.assertRaises(PermissionError):
                self.journal.login('reader', PASSWORD)

    def test_bound_principal_requires_matching_verified_identity(self):
        from src.agents.governance.utils.identity import IdentityAuthority
        authority = IdentityAuthority(os.urandom(32))
        self.journal.add_user('named', PASSWORD, ALL, principal_id='human:dana')
        bound = self.open(identity_verifier=authority.verify)
        good = authority.issue('human:dana', 't', actor_type='human')
        for bad in (None, authority.issue('human:eve', 't', actor_type='human'),
                    authority.issue('human:dana', 't', actor_type='agent'), good[:-2] + 'aa'):
            with self.subTest(bad=bool(bad)), self.assertRaises(PermissionError):
                bound.login('named', PASSWORD, identity_token=bad)
        self.assertTrue(bound.login('named', PASSWORD, identity_token=good)['token'])
        with self.assertRaises(PermissionError):
            self.journal.login('named', PASSWORD, identity_token=good)  # no verifier: fail closed

    def test_new_passphrases_need_fifteen_characters(self):
        with self.assertRaises(ValueError):
            self.journal.add_user('short', 'x1' * 7, ALL)
        self.journal.add_user('exact', 'x1' * 7 + 'y', ALL)
        self.assertTrue(self.journal.login('exact', 'x1' * 7 + 'y')['token'])

    def test_identity_binding_also_applies_to_password_only_reads(self):
        from src.agents.governance.utils.identity import IdentityAuthority
        authority = IdentityAuthority(os.urandom(32))
        self.journal.add_user('named', PASSWORD, ALL, principal_id='human:dana')
        record = self.add()
        bound = self.open(identity_verifier=authority.verify)
        with self.assertRaises(PermissionError):
            bound.view('named', PASSWORD)
        with self.assertRaises(PermissionError):
            bound.view('named', PASSWORD, identity_token=authority.issue('human:eve', 't', actor_type='human'))
        token = authority.issue('human:dana', 't', actor_type='human')
        self.assertEqual(bound.view('named', PASSWORD, identity_token=token)['records'], [record])
        with self.assertRaises(PermissionError):
            bound.change_password('named', PASSWORD, OTHER)
        bound.change_password('named', PASSWORD, OTHER, identity_token=token)
        last = bound.read_audit(limit=20, newest_first=True)['events']
        self.assertIn('identity_verification_failed', [event['reason'] for event in last])

    def test_replaced_credential_vault_is_refused(self):
        account = self.journal.store.load()['accounts']['reader']
        path = self.journal.store.vault_path('reader', account['generation'])
        forged = sldc.new_package('SLAI communication account')
        path.write_bytes(sldc.dumps_package(forged, recipients=[sldc.password_recipient(OTHER)]))
        with self.assertRaises(PermissionError):
            self.journal.login('reader', OTHER)
        self.assertFalse(self.journal.verify()['ok'])


class ScopeTests(ServiceCase):
    def test_every_dimension_must_permit_and_taskless_records_are_excluded(self):
        self.journal.add_user('narrow', PASSWORD, dict(
            agents=['alpha'], sessions=['s1'], kinds=['event'], classifications=['internal'], tasks=['t1']))
        wanted = self.add(task_id='t1')
        self.add(task_id='t2'); self.add(); self.add(task_id='t1', sender='x', recipient='y')
        self.add(task_id='t1', session_id='s2'); self.add(task_id='t1', kind='task')
        self.add(task_id='t1', classification='restricted')
        token = self.journal.login('narrow', PASSWORD)['token']
        self.assertEqual(self.ids(self.journal.search(token)), [wanted['id']])
        for filters in (dict(task='t2'), dict(session='s2'), dict(agent='x'), dict(kind='task'),
                        dict(classification='restricted')):
            with self.subTest(filters=filters), self.assertRaises(PermissionError):
                self.journal.search(token, **filters)
        # Out-of-scope IDs are indistinguishable from absent ones.
        other = self.add(task_id='t2')
        self.assertEqual(self.journal.search(token, record_id=other['id'])['records'], [])

    def test_chronological_pagination_is_stable_under_new_writes(self):
        written = [self.add(payload={'n': i})['id'] for i in range(7)]
        token = self.journal.login('reader', PASSWORD)['token']
        first = self.journal.search(token, limit=3)
        self.add()
        second = self.journal.search(token, limit=3, after=first['next_cursor'])
        third = self.journal.search(token, limit=3, after=second['next_cursor'])
        self.assertEqual(self.ids(first) + self.ids(second) + self.ids(third), written)
        self.assertIsNone(third['next_cursor'])
        newest = self.journal.search(token, limit=2, order='desc')
        self.assertEqual(self.ids(newest)[1], written[-1])
        with self.assertRaises(ValueError):
            self.journal.search(token, after='c1.1.1.../../etc')
        stamp = self.journal.search(token, record_id=written[3])['records'][0]['timestamp']
        self.assertEqual(self.ids(self.journal.search(token, since=stamp, until=stamp)), [written[3]])

    def test_policy_can_only_narrow(self):
        keep, drop = self.add(), self.add(recipient='gamma')
        token = self.journal.login('reader', PASSWORD)['token']
        result = self.journal.search(token, authorize_read=lambda user, r: r['recipient'] == 'beta')
        self.assertEqual(self.ids(result), [keep['id']])
        self.assertEqual(self.journal.search(token, authorize_read=lambda *_: 'yes')['records'], [])

    def test_export_is_scoped_signed_encrypted_and_audited(self):
        self.journal.set_scope('reader', dict(ALL, sessions=['s1']))
        record = self.add(); self.add(session_id='s2')
        token = self.journal.login('reader', PASSWORD)['token']
        with self.assertRaises(ValueError):
            self.journal.export(token, 'short')
        result = self.journal.export(token, OTHER)
        with self.assertRaises(sldc.SLDCDecryptionError):
            sldc.loads_package(result['package'], password=PASSWORD)
        package = sldc.loads_package(result['package'], password=OTHER)
        self.assertEqual(sldc.verify_package(package, trusted_keys=[self.pin])[0]['state'], 'valid_trusted')
        self.assertEqual(package.document['extensions'][EXPORT_EXTENSION]['records'], [record])
        event, = self.events(action='export', status='allowed')
        self.assertEqual(event['details']['record_ids'], [record['id']])
        self.journal.set_permissions('reader', ['read'])
        with self.assertRaises(PermissionError):
            self.journal.export(token, OTHER)

    def test_export_audit_failure_returns_nothing(self):
        self.add()
        token = self.journal.login('reader', PASSWORD)['token']
        original = self.journal._audit
        def fail(state, actor, action, status, **kwargs):
            if action == 'export' and status == 'allowed':
                raise OSError('audit unavailable')
            return original(state, actor, action, status, **kwargs)
        with patch.object(self.journal, '_audit', side_effect=fail), self.assertRaises(OSError):
            self.journal.export(token, OTHER)

    def test_audit_view_requires_permission_and_hides_routing_metadata(self):
        self.add()
        token = self.journal.login('reader', PASSWORD)['token']
        with self.assertRaises(PermissionError):
            self.journal.session_audit(token)
        self.journal.set_permissions('reader', ['audit.read'])
        page = self.journal.session_audit(token, limit=1000)
        self.assertTrue(any(e['action'] == 'record' for e in page['events']))
        self.assertFalse(any('index' in e['details'] for e in page['events']))
        with self.assertRaises(PermissionError):
            self.journal.search(token)


class IntegrityTests(ServiceCase):
    anchored = True

    def chain(self):
        return sorted((self.directory / 'audit').glob('chain-*/*.sldc'))

    def test_clean_service_verifies(self):
        self.add()
        report = self.journal.verify(anchor=self.journal.anchor())
        self.assertTrue(report['ok'], report['problems'])
        self.assertEqual((report['records'], report['orphans']), (1, []))

    def test_deleted_middle_entry_is_detected(self):
        self.add(); self.add()
        self.chain()[2].unlink()
        report = self.journal.verify()
        self.assertFalse(report['ok'])
        with self.assertRaises(CommunicationIntegrityError):
            self.open().append(self.record())

    def test_altered_entry_is_detected(self):
        self.add(); self.add()
        target = self.chain()[1]
        data = bytearray(target.read_bytes()); data[len(data) // 2] ^= 1
        target.write_bytes(bytes(data))
        self.assertFalse(self.journal.verify()['ok'])

    def test_reordered_entries_are_detected(self):
        self.add(); self.add()
        first, second = self.chain()[-2:]
        a, b = first.read_bytes(), second.read_bytes()
        first.write_bytes(b); second.write_bytes(a)
        with self.assertRaises(CommunicationIntegrityError):
            self.open().status()

    def test_entry_spliced_from_a_forked_history_breaks_the_chain(self):
        """Validly signed and encrypted, with the right sequence number, but not this history."""
        self.add()
        fork = self.base / 'fork'
        shutil.copytree(self.directory, fork)
        forked = CommunicationJournal(fork, self.pin)
        for journal in (self.journal, forked):
            journal.append(self.record())
            journal.append(self.record())
        tail = self.journal.ledger.seq
        self.assertEqual(forked.ledger.seq, tail)
        shutil.copyfile(forked.ledger.path(tail), self.journal.ledger.path(tail))
        with self.assertRaisesRegex(CommunicationIntegrityError, 'chain breaks'):
            self.open().status()

    def test_tail_truncation_is_detected_by_the_running_service_and_by_anchors(self):
        self.add(); self.journal.anchor()
        self.journal.view('reader', PASSWORD)
        self.journal.anchor()
        for path in self.chain()[-3:]:
            path.unlink()
        with self.assertRaises(CommunicationIntegrityError):
            self.journal.status()  # the open process remembers the head it verified
        with self.assertRaises(CommunicationIntegrityError):
            self.open().status()   # a fresh process relies on the external anchor
        # Without an anchor this loss is not detectable: the documented limit.
        self.assertTrue(self.open(anchor_dir=None).status())

    def test_full_directory_rollback_is_detected_by_anchor(self):
        snapshot = self.base / 'old'
        self.add()
        shutil.copytree(self.directory, snapshot)
        self.journal.revoke_user('reader')
        shutil.rmtree(self.directory)
        shutil.copytree(snapshot, self.directory)
        with self.assertRaises(CommunicationIntegrityError):
            self.open().view('reader', PASSWORD)

    def test_state_rollback_without_anchor_is_detected_by_ledger_revision(self):
        state = self.directory / 'state.sldc'
        previous = state.read_bytes()
        self.journal.revoke_user('reader')
        state.write_bytes(previous)
        with self.assertRaises(CommunicationIntegrityError):
            self.open(anchor_dir=None).view('reader', PASSWORD)

    def test_deleted_altered_and_replayed_records_are_detected(self):
        first, second = self.add(), self.add()
        paths = {p.stem: p for p in (self.directory / 'journal').rglob('*.sldc')}
        original = paths[first['id']].read_bytes()
        paths[first['id']].write_bytes(paths[second['id']].read_bytes())  # replay under another ID
        with self.assertRaises(CommunicationIntegrityError):
            self.journal.view('reader', PASSWORD)
        self.assertEqual(len(self.events(action='view', status='failed')), 1)
        paths[first['id']].write_bytes(original)
        paths[second['id']].unlink()
        problems = self.journal.verify()['problems']
        self.assertEqual(problems, [f"record {second['id']} is missing"])

    def test_planted_file_is_never_returned(self):
        record = self.record()
        state = self.journal.store.load()
        with self.journal.store.locked():
            self.journal._append_locked(record, state['current_epoch'], state['epochs'][state['current_epoch']])
        self.assertEqual(self.journal.view('reader', PASSWORD)['records'], [])
        self.assertEqual(len(self.journal.verify()['orphans']), 1)
        self.assertEqual(self.journal.recover()['adopted'], [record['id']])
        self.assertEqual(self.journal.view('reader', PASSWORD)['records'], [])
        self.journal.recover(apply=True)
        self.assertEqual(self.journal.view('reader', PASSWORD)['records'], [record])

    def test_interrupted_append_is_invisible_then_completed_by_identical_retry(self):
        record = self.record()
        with patch.object(self.journal.ledger, 'append', side_effect=OSError('crash before commit')):
            with self.assertRaises(OSError):
                self.journal.append(record)
        self.assertEqual(self.open().view('reader', PASSWORD)['records'], [])
        with self.assertRaises(FileExistsError):
            self.journal.append(dict(record, payload={'n': 2}))
        self.journal.append(record)
        self.assertEqual(self.journal.view('reader', PASSWORD)['records'], [record])
        self.assertTrue(self.journal.verify()['ok'])

    def test_index_snapshot_is_derived_verified_and_rebuildable(self):
        with patch('src.communication.communication_index.SNAPSHOT_MINIMUM_INTERVAL', 4):
            written = [self.add()['id'] for _ in range(12)]
            self.assertTrue(list((self.directory / 'index').glob('*.sldc')))
            fresh = self.open()
            self.assertEqual(self.ids(fresh.view('reader', PASSWORD)), written)
            self.assertGreater(fresh.index.snapshot_seq, 0)
        for path in (self.directory / 'index').glob('*.sldc'):
            path.write_bytes(b'damaged')
        self.assertEqual(self.ids(self.open().view('reader', PASSWORD)), written)
        self.assertEqual(self.journal.rebuild_index(), 12)


class LifecycleTests(ServiceCase):
    def test_retention_precedence_holds_preview_and_purge(self):
        old = self.add(classification='restricted'); kept = self.add(classification='internal')
        held = self.add(classification='restricted', session_id='legal')
        self.journal.set_retention([dict(classification='*', kind='*', max_age_days=365),
                                    dict(classification='restricted', kind='*', max_age_days=1)])
        hold = self.journal.place_hold('session', 'legal', 'case 41')
        later = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
        preview = self.journal.purge(now=later)
        self.assertEqual((preview['candidates'], preview['held']), ([old['id']], [held['id']]))
        self.assertEqual(len(self.journal.view('reader', PASSWORD)['records']), 3)
        with self.assertRaises(ValueError):
            self.journal.purge(apply=True, now=later)
        from src.communication import communication_lifecycle as lifecycle
        with patch.object(lifecycle, 'utc', return_value=later):
            self.assertEqual(self.journal.purge(apply=True)['candidates'], [old['id']])
        self.assertCountEqual(self.ids(self.journal.view('reader', PASSWORD)), [kept['id'], held['id']])
        self.assertFalse(list((self.directory / 'journal').rglob(old['id'] + '.sldc')))
        with self.assertRaises(FileExistsError):
            self.journal.append(old)  # a deleted record cannot be replayed back in
        self.assertEqual(self.journal.erase([held['id']], 'dsr-7', apply=True)['held'], [held['id']])
        self.journal.release_hold(hold)
        self.journal.erase([held['id']], 'dsr-7', apply=True)
        self.assertEqual(self.ids(self.journal.view('reader', PASSWORD)), [kept['id']])
        self.assertTrue(self.journal.verify()['ok'])

    def test_interrupted_removal_hides_records_and_recovers(self):
        record = self.add()
        with patch.object(self.journal, '_unlink_records', side_effect=OSError('disk gone')):
            with self.assertRaises(OSError):
                self.journal.erase([record['id']], 'dsr-1', apply=True)
        restarted = self.open()
        self.assertEqual(restarted.view('reader', PASSWORD)['records'], [])
        self.assertEqual(restarted.recover()['unfinished_removals'], [record['id']])
        restarted.recover(apply=True)
        self.assertFalse(list((self.directory / 'journal').rglob('*.sldc')))
        self.assertTrue(restarted.verify()['ok'])

    def test_subject_search_and_restore_reconciliation(self):
        target = self.add(payload={'note': 'contact Jane Roe tomorrow'}); self.add()
        self.assertEqual(self.journal.find_subject_records('jane roe'), [target['id']])
        self.assertNotIn('jane', str(self.events(action='subject_search')).lower())
        backup = self.base / 'backup'
        self.journal.backup(backup)
        self.journal.erase([target['id']], 'dsr-2', apply=True)
        tombstones = self.base / 'tombstones.sldc'
        self.assertEqual(self.journal.export_tombstones(tombstones), 1)
        restored = self.base / 'restored'
        shutil.copytree(backup, restored)
        shutil.copy2(self.directory / 'service.env', restored / 'service.env')
        replica = CommunicationJournal(restored, self.pin)
        self.assertEqual(len(replica.view('reader', PASSWORD)['records']), 2)
        replica.reconcile_tombstones(tombstones, apply=True)
        self.assertEqual(len(replica.view('reader', PASSWORD)['records']), 1)

    def test_backup_excludes_credentials_and_matches_checkpoint(self):
        self.add()
        backup = self.base / 'backup'
        result = self.journal.backup(backup)
        self.assertFalse((backup / 'service.env').exists())
        shutil.copy2(self.directory / 'service.env', backup / 'service.env')
        restored = CommunicationJournal(backup, self.pin)
        self.assertEqual(restored.backup_checkpoint(), result['checkpoint'])
        self.assertTrue(restored.verify()['ok'])
        with self.assertRaises(ValueError):
            self.journal.backup(self.directory / 'inside')

    def test_rewrap_then_destroy_old_epoch(self):
        record = self.add()
        old = self.journal.status()['current_epoch']
        self.journal.rotate_keys()
        with self.assertRaises(ValueError):
            self.journal.destroy_epoch(old)
        self.journal.revoke_epoch(old)
        self.assertEqual(self.journal.view('reader', PASSWORD)['records'], [])
        self.assertEqual(self.journal.rewrap_epoch(old), 1)
        self.assertEqual(self.journal.view('reader', PASSWORD)['records'], [record])
        self.journal.destroy_epoch(old)
        self.assertIsNone(self.journal.store.load()['epochs'][old]['private_key'])
        self.assertEqual(self.open().view('reader', PASSWORD)['records'], [record])
        self.assertTrue(self.journal.verify()['ok'])

    def test_only_an_operator_can_bring_back_records_of_a_revoked_epoch(self):
        self.add()
        old = self.journal.status()['current_epoch']
        self.journal.revoke_epoch(old)
        with self.assertRaises(PermissionError):
            self.journal.rewrap_epoch(old, actor='keyadmin')
        self.assertEqual(self.journal.view('reader', PASSWORD)['records'], [])

    def test_rewrap_refuses_material_forged_with_an_old_epoch_key(self):
        record = self.add()
        state = self.journal.store.load(); old = state['current_epoch']
        entry = state['epochs'][old]
        path = next((self.directory / 'journal').rglob('*.sldc'))
        path.unlink()
        with self.journal.store.locked():
            self.journal._append_locked(dict(record, payload={'n': 'forged'}), old, entry)
        self.journal.rotate_keys()
        with self.assertRaises(CommunicationIntegrityError):
            self.journal.rewrap_epoch(old)

    def test_root_rotation_preserves_history_and_invalidates_the_old_pin_and_sessions(self):
        record = self.add()
        token = self.journal.login('reader', PASSWORD)['token']
        stale = self.open()
        stale.status()
        old_credentials = (self.directory / 'service.env').read_bytes()
        pin = self.journal.rotate_root()
        self.assertNotEqual(pin, self.pin)
        self.assertNotEqual((self.directory / 'service.env').read_bytes(), old_credentials)
        statement, = self.journal.root_successions()
        self.assertEqual(verify_succession(statement, self.pin), pin)
        with self.assertRaises(PermissionError):
            self.open()
        with self.assertRaises(ValueError):
            stale.append(self.record())
        current = self.open(pin=pin)
        with self.assertRaises(PermissionError):
            current.session_info(token)
        self.assertEqual(current.view('reader', PASSWORD)['records'], [record])
        current.append(self.record())
        report = current.verify()
        self.assertTrue(report['ok'], report['problems'])

    def test_interrupted_root_rotation_before_and_after_commit(self):
        record = self.add()
        real = os.replace
        env = self.directory / 'service.env'
        state = self.directory / 'state.sldc'
        for target, committed in ((state, False), (env, True)):
            with self.subTest(committed=committed):
                def crash(source, destination, target=target):
                    if Path(destination) == target:
                        raise KeyboardInterrupt('power loss')
                    return real(source, destination)
                journal = self.open()
                with patch.object(os, 'replace', side_effect=crash), self.assertRaises(KeyboardInterrupt):
                    journal.rotate_root()
                if committed:
                    with self.assertRaises(PermissionError):
                        self.open()  # completes the rotation; the old pin no longer applies
                    self.pin = security.sldc.Ed25519Signer.from_seed(
                        security._parse_credentials(env)['SLAI_COMM_ROOT_SEED']).key_id
                self.assertEqual(self.open().view('reader', PASSWORD)['records'], [record])
                self.assertFalse(env.with_name('service.env.next').exists())

    def test_separate_credential_location(self):
        directory, credentials = self.base / 'second', self.base / 'secret.env'
        pin = CommunicationJournal.initialize(directory, credentials_path=credentials)
        self.assertFalse((directory / 'service.env').exists())
        self.assertTrue(CommunicationJournal(directory, pin, credentials_path=credentials).status())
        with self.assertRaises(FileNotFoundError):
            CommunicationJournal(directory, pin)

    def test_windows_acl_command_and_failure(self):
        from types import SimpleNamespace
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return SimpleNamespace(returncode=0 if len(calls) == 1 else 5)
        with patch.object(security, 'operator_principal', return_value='windows:HOST\\svc'):
            security.restrict_windows_acl(Path('x'), runner=run)
            with self.assertRaises(PermissionError):
                security.restrict_windows_acl(Path('x'), runner=run)
        self.assertEqual(calls[0][2:5], ['/inheritance:r', '/grant:r', 'HOST\\svc:(OI)(CI)F'])


class AdministrationTests(ServiceCase):
    def setUp(self):
        super().setUp()
        everything = ('accounts.manage', 'keys.manage', 'retention.manage', 'integrity.verify')
        self.journal.add_user('alice', PASSWORD, ALL, permissions=everything)
        self.journal.add_user('bob', PASSWORD, ALL, permissions=everything)
        self.alice = AdministratorSession(self.journal, self.journal.login('alice', PASSWORD)['token'])
        self.bob = AdministratorSession(self.journal, self.journal.login('bob', PASSWORD)['token'])

    def approved(self, action, parameters):
        approval = self.alice.request(action, parameters)
        self.bob.approve(approval)
        return approval

    def test_two_person_rule_single_use_and_exact_parameters(self):
        new = dict(user='carol', password=OTHER, scope=ALL, permissions=['read'])
        with self.assertRaises(PermissionError):
            self.alice.perform('add_user', new)
        approval = self.alice.request('add_user', new)
        self.assertNotIn(OTHER, str(self.journal.status()))
        with self.assertRaises(PermissionError):
            self.alice.approve(approval)
        with self.assertRaises(PermissionError):
            self.alice.perform('add_user', new, approval_id=approval)
        self.bob.approve(approval)
        with self.assertRaises(PermissionError):
            self.alice.perform('add_user', dict(new, permissions=['read', 'export']), approval_id=approval)
        with self.assertRaises(PermissionError):
            self.bob.perform('add_user', new, approval_id=approval)
        self.alice.perform('add_user', new, approval_id=approval)
        with self.assertRaises(PermissionError):
            self.alice.perform('add_user', new, approval_id=approval)
        # An administrator-chosen passphrase must be changed before it can read anything.
        session = self.journal.login('carol', OTHER)
        self.assertTrue(session['must_change'])
        with self.assertRaises(PermissionError):
            self.journal.search(session['token'])
        self.journal.change_password('carol', OTHER, 'carol-own-passphrase-77')
        token = self.journal.login('carol', 'carol-own-passphrase-77')['token']
        self.assertEqual(self.journal.search(token)['records'], [])

    def test_no_self_modification_and_no_self_approval_of_own_account(self):
        with self.assertRaises(PermissionError):
            self.alice.perform('revoke_user', dict(user='alice'))
        with self.assertRaises(PermissionError):
            self.alice.request('set_permissions', dict(user='alice', permissions=['read']))
        approval = self.alice.request('set_permissions', dict(user='bob', permissions=['read']))
        with self.assertRaises(PermissionError):
            self.bob.approve(approval)

    def test_permissions_are_independent_and_revocation_is_immediate(self):
        self.journal.set_permissions('alice', ['keys.manage'])
        self.alice.perform('rotate_keys')
        for action, parameters in (('revoke_user', dict(user='reader')), ('end_sessions', dict(user='reader'))):
            with self.assertRaises(PermissionError):
                self.alice.perform(action, parameters)
        with self.assertRaises(PermissionError):
            self.alice.verify()
        self.assertNotIn('accounts', self.alice.overview())
        self.assertTrue(self.events(action='verify', status='denied'))
        self.journal.revoke_user('alice')
        with self.assertRaises(PermissionError):
            self.alice.perform('rotate_keys')

    def test_approver_revoked_before_use_voids_the_approval(self):
        approval = self.approved('set_scope', dict(user='reader', scope=dict(ALL, agents=[])))
        self.journal.revoke_user('bob')
        with self.assertRaises(PermissionError):
            self.alice.perform('set_scope', dict(user='reader', scope=dict(ALL, agents=[])), approval_id=approval)

    def test_governance_hook_can_only_refuse(self):
        token = self.journal.login('alice', PASSWORD)['token']
        def broken(*_):
            raise RuntimeError('policy engine offline')
        for hook in (lambda *_: False, lambda *_: None, broken):
            with self.assertRaises(PermissionError):
                AdministratorSession(self.journal, token, governance=hook).perform('rotate_keys')
        self.journal.set_permissions('alice', [])
        with self.assertRaises(PermissionError):
            AdministratorSession(self.journal, token, governance=lambda *_: True).perform('rotate_keys')

    def test_admin_retention_erase_and_verify(self):
        record = self.add()
        preview = self.alice.perform('erase', dict(record_ids=[record['id']], reason='dsr-9'), apply=False)
        self.assertEqual(preview['candidates'], [record['id']])
        parameters = dict(record_ids=[record['id']], reason='dsr-9')
        self.alice.perform('erase', parameters, approval_id=self.approved('erase', parameters))
        self.assertEqual(self.journal.view('reader', PASSWORD)['records'], [])
        self.assertTrue(self.bob.verify()['ok'])
        actors = {e['actor'] for e in self.events(action='erase', status='committed')}
        self.assertEqual(actors, {'alice'})


def _write_records(directory, pin, session, count):
    journal = CommunicationJournal(Path(directory), pin)
    for n in range(count):
        journal.append(new_message('alpha', 'beta', 'event', {'n': n}, session_id=session))


def _rotate_keys(directory, pin, count):
    journal = CommunicationJournal(Path(directory), pin)
    for _ in range(count):
        journal.rotate_keys()
        time.sleep(0.05)


class MultiProcessTests(ServiceCase):
    def test_writers_rotation_reader_and_revocation_in_parallel(self):
        """Independent processes share one service: nothing lost, chain intact, revocation immediate."""
        context = multiprocessing.get_context('spawn')
        workers = [context.Process(target=_write_records, args=(str(self.directory), self.pin, f'w{i}', 20))
                   for i in range(3)]
        workers.append(context.Process(target=_rotate_keys, args=(str(self.directory), self.pin, 4)))
        self.journal.add_user('leaver', OTHER, ALL)
        leaver = self.journal.login('leaver', OTHER)['token']
        for worker in workers:
            worker.start()
        self.addCleanup(lambda: [w.kill() for w in workers if w.is_alive()])
        token = self.journal.login('reader', PASSWORD)['token']
        seen = 0
        while any(w.is_alive() for w in workers):
            count = len(self.journal.search(token, limit=1000)['records'])
            self.assertGreaterEqual(count, seen)       # committed records never disappear
            seen = count
        self.journal.revoke_user('leaver')
        with self.assertRaises(PermissionError):
            self.journal.search(leaver)
        for worker in workers:
            worker.join(60)
            self.assertEqual(worker.exitcode, 0)
        fresh = self.open()
        report = fresh.verify()
        self.assertEqual((report['ok'], report['records'], report['orphans']), (True, 60, []), report)
        self.assertEqual(len(fresh.view('reader', PASSWORD, limit=1000)['records']), 60)
        self.assertEqual(len(fresh.status()['epochs']), 5)


class UpgradeTests(unittest.TestCase):
    """A state-v2 service built by the previous release must upgrade without losing anything."""
    BASELINE = os.environ.get('SLAI_COMM_BASELINE', '')

    @unittest.skipUnless(BASELINE, 'set SLAI_COMM_BASELINE to a checkout of the previous release')
    def test_upgrade_previous_release_service(self):
        import json
        import subprocess
        import sys
        from src.communication.communication_types import UpgradeRequired
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            script = (
                "import json,sys\n"
                "from pathlib import Path\n"
                "from src.communication.communication_storage import CommunicationJournal as J\n"
                "from src.communication.communication_types import new_message\n"
                "d=Path(sys.argv[1]); pin=J.initialize(d); j=J(d,pin)\n"
                "j.add_user('reader', sys.argv[2], dict(agents=['*'],sessions=['*'],kinds=['*'],classifications=['*']))\n"
                "out=[]\n"
                "for n in range(3):\n"
                "    r=new_message('alpha','beta','event',{'n':n},session_id='s1'); j.append(r); out.append(r)\n"
                "    if n==1: j.rotate_keys()\n"
                "j.view('reader', sys.argv[2])\n"
                "print(json.dumps([pin,out,len(j.read_audit(limit=1000)['events'])]))\n")
            output = subprocess.run([sys.executable, '-c', script, str(base / 'service'), PASSWORD],
                                    cwd=self.BASELINE, env=dict(os.environ, PYTHONPATH=self.BASELINE),
                                    check=True, capture_output=True, text=True).stdout.splitlines()[-1]
            pin, records, events = json.loads(output)
            journal = CommunicationJournal(base / 'service', pin)
            with self.assertRaises(UpgradeRequired):
                journal.view('reader', PASSWORD)
            plan = journal.upgrade()
            self.assertEqual((plan['status'], plan['records']), ('upgrade_required', 3))
            with self.assertRaises(ValueError):
                journal.upgrade(apply=True)
            with patch.object(journal.store, 'save', side_effect=OSError('interrupted')), self.assertRaises(OSError):
                journal.upgrade(apply=True, backup_to=base / 'backup-1')
            journal = CommunicationJournal(base / 'service', pin)
            self.assertEqual(journal.upgrade(apply=True, backup_to=base / 'backup-2')['status'], 'upgraded')
            self.assertEqual(journal.upgrade()['status'], 'current')
            self.assertEqual(journal.view('reader', PASSWORD)['records'], records)
            old = journal.read_audit(limit=events)['events']
            self.assertEqual([e['schema'] for e in old], ['slai.communication-audit.v2'] * len(old))
            report = journal.verify()
            self.assertTrue(report['ok'], report['problems'])


if __name__ == '__main__':
    unittest.main()

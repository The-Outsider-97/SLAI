"""Migration of real legacy formats: dry run, backup, verification, idempotency, rollback."""
import json
import unittest
from pathlib import Path

from src.communication.communication_migration import (migrate, restore_original, rollback_migration,
                                                       verify_migration)
from tests.test_communication_integration import JournalCase

PASSPHRASE = 'fixture-backup-passphrase-0001'

try:
    from src.agents.collaborative.project_coordination import ProjectCoordinationStore
    from src.agents.planning.workflow_runtime import AuthorizationContext
    NO_STORE = None
except ImportError as exc:
    NO_STORE = f'Project coordination is not importable: {exc.name}'


class MigrationCase(JournalCase):
    def events_file(self, name='quality_memory_journal.jsonl', extra=''):
        path = self.base / name
        lines = [dict(event_id=f'event_{i}', event_type='snapshot', created_at=1_700_000_000 + i,
                      payload={'score': i}) for i in range(3)]
        path.write_text(''.join(json.dumps(line) + '\n' for line in lines) + extra, encoding='utf-8')
        return path

    def apply(self, kind, path, **kwargs):
        return migrate(self.journal, kind, path, backup_dir=self.base / 'backup', passphrase=PASSPHRASE,
                       apply=True, **kwargs)


class EventLogMigrationTests(MigrationCase):
    def test_dry_run_writes_nothing(self):
        path = self.events_file(extra='not json\n')
        report = migrate(self.journal, 'quality-journal', path)
        self.assertEqual((report['total'], report['pending'], report['imported']), (4, 3, 0))
        self.assertEqual(report['unreadable'], ['line:4'])
        self.assertEqual(self.stored(), [])
        self.assertFalse((self.base / 'backup').exists())
        with self.assertRaises(ValueError):
            migrate(self.journal, 'quality-journal', path, apply=True)

    def test_apply_preserves_identity_time_and_original_and_is_idempotent(self):
        path = self.events_file()
        before = path.read_bytes()
        report = self.apply('quality-journal', path)
        self.assertEqual((report['imported'], report['verified']), (3, True))
        records = self.stored()
        self.assertEqual([r['correlation_id'] for r in records], ['event_0', 'event_1', 'event_2'])
        self.assertEqual(records[0]['timestamp'], '2023-11-14T22:13:20+00:00')
        self.assertEqual(records[1]['payload']['original']['payload'], {'score': 1})
        self.assertEqual({r['classification'] for r in records}, {'confidential'})
        again = self.apply('quality-journal', path)
        self.assertEqual((again['imported'], again['already_present']), (0, 3))
        with path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(dict(event_id='event_9', created_at=1_700_000_100)) + '\n')
        self.assertEqual(self.apply('quality-journal', path)['imported'], 1)
        self.assertEqual(path.read_bytes()[:len(before)], before)

    def test_backup_restores_exact_bytes_and_needs_the_passphrase_and_signer(self):
        path = self.events_file()
        report = self.apply('quality-journal', path)
        manifest = Path(report['manifest'])
        self.assertNotIn('score', manifest.read_text())
        for part in manifest.parent.glob('*.sldc'):
            self.assertNotIn(b'event_0', part.read_bytes())
        restored = restore_original(manifest, PASSPHRASE, self.base / 'restored.jsonl', trusted_root=self.pin)
        self.assertEqual(restored.read_bytes(), path.read_bytes())
        with self.assertRaises(Exception):
            restore_original(manifest, 'wrong-passphrase-000000', self.base / 'x', trusted_root=self.pin)
        with self.assertRaises(ValueError):
            restore_original(manifest, PASSPHRASE, self.base / 'y', trusted_root='0' * 64)

    def test_rollback_removes_only_that_batch_and_allows_an_explicit_reimport(self):
        from src.communication.communication_types import new_message
        kept = new_message('alpha', 'beta', 'event', {'n': 1}, session_id='s')
        self.journal.append(kept)
        path = self.events_file()
        manifest = Path(self.apply('quality-journal', path)['manifest'])
        preview = rollback_migration(self.journal, manifest)
        self.assertEqual((len(preview['candidates']), preview['applied']), (3, False))
        self.assertEqual(len(self.stored()), 4)
        rollback_migration(self.journal, manifest, apply=True)
        self.assertEqual([r['id'] for r in self.stored()], [kept['id']])
        self.assertTrue(verify_migration(self.journal, manifest)['ok'])
        self.assertEqual(self.apply('quality-journal', path)['previously_removed'], 3)
        self.assertEqual(self.apply('quality-journal', path, after_rollback=manifest)['imported'], 3)

    def test_erased_records_are_never_reimported(self):
        path = self.events_file()
        manifest = Path(self.apply('quality-journal', path)['manifest'])
        victim = self.stored()[0]['id']
        self.journal.erase([victim], 'request-1', apply=True)
        rollback_migration(self.journal, manifest, apply=True)
        report = self.apply('quality-journal', path, after_rollback=manifest)
        self.assertEqual((report['imported'], report['previously_removed']), (2, 1))

    def test_forged_manifest_cannot_delete_live_records(self):
        from src.communication.communication_types import new_message
        kept = new_message('alpha', 'beta', 'event', {'n': 1}, session_id='s')
        self.journal.append(kept)
        manifest = Path(self.apply('quality-journal', self.events_file())['manifest'])
        data = json.loads(manifest.read_text())
        data['records'].append({'id': kept['id'], 'sha256': '0' * 64})
        manifest.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            rollback_migration(self.journal, manifest, apply=True)
        self.assertEqual(len(self.stored()), 4)

    def test_secret_fields_are_withheld_and_oversized_content_stays_in_the_backup(self):
        path = self.base / 'safety.jsonl'
        path.write_text(json.dumps(dict(event_id='a', timestamp=1_700_000_000, token='fixture-secret-value'))
                        + '\n' + json.dumps(dict(event_id='b', blob='x' * 70_000)) + '\n', encoding='utf-8')
        report = self.apply('safety-audit', path)
        self.assertEqual((report['imported'], report['withheld_fields'], report['by_reference']), (2, 1, 1))
        records = {r['correlation_id']: r for r in self.stored()}
        self.assertNotIn('fixture-secret-value', json.dumps(records))
        self.assertEqual(records['a']['payload']['withheld_fields'], ['original.token'])
        self.assertTrue(records['b']['payload']['original_in_backup'])
        self.assertEqual(records['b']['payload']['migrated_from']['timestamp_basis'], 'source_file_modified')

    def test_dialogue_context(self):
        path = self.base / 'dialogue_context.json'
        path.write_text(json.dumps({'context_id': 'ctx-1', 'history': [
            {'role': 'user', 'content': 'hello', 'timestamp': '2026-12-02T16:00:00+01:00', 'message_id': 'm1'},
            {'role': 'assistant', 'content': 'hi', 'timestamp': '2026-12-02T15:00:05Z', 'message_id': 'm2'}]}),
            encoding='utf-8')
        self.assertEqual(self.apply('dialogue-context', path)['imported'], 2)
        records = self.stored()
        self.assertEqual([(r['sender'], r['recipient'], r['timestamp']) for r in records],
                         [('user', 'LanguageAgent', '2026-12-02T15:00:00+00:00'),
                          ('LanguageAgent', 'assistant', '2026-12-02T15:00:05+00:00')])


@unittest.skipIf(NO_STORE, NO_STORE or '')
class ProjectCoordinationMigrationTests(MigrationCase):
    def test_messages_handoffs_events_and_relationships(self):
        database = self.base / 'coordination.db'
        store = ProjectCoordinationStore(database)
        scopes = frozenset({'collaboration:join', 'collaboration:read', 'collaboration:message',
                            'collaboration:handoff'})
        alice, bob = AuthorizationContext('alice', 'p1', scopes), AuthorizationContext('bob', 'p1', scopes)
        store.join(auth=alice, kind='agent')
        store.join(auth=bob, kind='agent')
        message = store.send_message('bob', 'REQUEST', {'step': 1}, auth=alice, task_id='t1', correlation_id='c1')
        handoff = store.prepare_handoff('bob', 't1', 'review', 'check', auth=alice)
        events = store.events(auth=alice)
        # The store stays open while migrating: the snapshot must include uncheckpointed writes.
        report = self.apply('project-coordination', database)
        store.close()
        self.assertEqual(report['imported'], 2 + len(events))
        self.assertTrue(report['verified'])
        records = self.stored()
        by_native = {r['payload']['migrated_from']['native_id']: r for r in records}
        sent = by_native['message:' + message['message_id']]
        self.assertEqual((sent['sender'], sent['recipient'], sent['session_id'], sent['task_id'],
                          sent['correlation_id']), ('alice', 'bob', 'p1', 't1', 'c1'))
        self.assertEqual(sent['payload']['original']['payload'], {'step': 1})
        self.assertEqual(by_native['handoff:' + handoff['handoff_id']]['correlation_id'], handoff['handoff_id'])
        self.assertEqual(self.apply('project-coordination', database)['imported'], 0)

    def test_a_changed_row_is_imported_as_a_new_version(self):
        database = self.base / 'coordination.db'
        store = ProjectCoordinationStore(database)
        self.addCleanup(store.close)
        scopes = frozenset({'collaboration:join', 'collaboration:read', 'collaboration:message'})
        alice, bob = AuthorizationContext('alice', 'p1', scopes), AuthorizationContext('bob', 'p1', scopes)
        store.join(auth=alice, kind='agent')
        store.join(auth=bob, kind='agent')
        message = store.send_message('bob', 'EVENT', {}, auth=alice)
        self.apply('project-coordination', database)
        store.acknowledge_message(message['message_id'], auth=bob)
        self.assertGreaterEqual(self.apply('project-coordination', database)['imported'], 1)
        versions = [r for r in self.stored()
                    if r['payload']['migrated_from']['native_id'] == 'message:' + message['message_id']]
        self.assertEqual(len(versions), 2)


if __name__ == '__main__':
    unittest.main()

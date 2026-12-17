"""The operator CLI end to end against a real service directory (hidden prompts supplied by the test)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.communication import __main__ as cli
from src.communication.communication_storage import CommunicationJournal
from src.communication.communication_types import new_message

PASSWORD = 'fixture-reader-passphrase-01'
ALL = ['--agents', '*', '--sessions', '*', '--kinds', '*', '--classifications', '*']


class OperatorCliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.directory = self.base / 'service'
        self.credentials = self.base / 'credentials.env'
        self.anchors = self.base / 'anchors'
        self.options = ['--service-dir', str(self.directory), '--credentials', str(self.credentials),
                        '--anchor-dir', str(self.anchors)]
        code, out = self.run_cli('init', pinned=False)
        self.assertEqual(code, 0, out)
        self.pin = out.split()[-1]
        self.assertFalse((self.directory / 'service.env').exists())

    def run_cli(self, *argv, answers=(), pinned=True):
        options = self.options + (['--trusted-root', self.pin] if pinned else [])
        out = io.StringIO()
        replies = list(answers)
        with patch.object(cli, '_hidden_input', lambda prompt: replies.pop(0)), contextlib.redirect_stdout(out):
            code = cli.main(options + list(argv))
        self.assertNotIn(PASSWORD, out.getvalue())
        return code, out.getvalue()

    def ok(self, *argv, **kwargs):
        code, out = self.run_cli(*argv, **kwargs)
        self.assertEqual(code, 0, out)
        return out

    def journal(self):
        return CommunicationJournal(self.directory, self.pin, credentials_path=self.credentials,
                                    anchor_dir=self.anchors)

    def test_accounts_view_export_lifecycle_and_verification(self):
        self.ok('add-user', '--user', 'reader', '--permissions', 'read', 'export', *ALL, answers=[PASSWORD, PASSWORD])
        record = new_message('alpha', 'beta', 'event', {'subject': 'case-fixture-77'}, session_id='s1')
        self.journal().append(record)
        shown = json.loads(self.ok('view', '--user', 'reader', '--session', 's1', answers=[PASSWORD]))
        self.assertEqual([r['id'] for r in shown['records']], [record['id']])
        output = self.base / 'export.sldc'
        self.ok('export', '--user', 'reader', '--output', str(output),
                answers=[PASSWORD, 'fixture-export-passphrase-1', 'fixture-export-passphrase-1'])
        self.assertNotIn(b'case-fixture-77', output.read_bytes())
        self.assertEqual(json.loads(self.ok('find-subject', answers=['case-fixture-77'])), [record['id']])
        self.ok('retention', '--rule', 'internal:event:30')
        self.assertEqual(json.loads(self.ok('retention'))['rules'][0]['max_age_days'], 30)
        hold = self.ok('hold', '--type', 'session', '--value', 's1', '--reason', 'case-1').split()[-1]
        self.assertEqual(json.loads(self.ok('erase', '--record-id', record['id'], '--reason', 'request-1',
                                            '--apply'))['held'], [record['id']])
        self.ok('release-hold', '--id', hold)
        self.assertTrue(json.loads(self.ok('verify'))['ok'])
        checkpoint = self.base / 'checkpoint.json'
        checkpoint.write_text(self.ok('anchor'))
        self.assertTrue(json.loads(self.ok('verify', '--anchor-file', str(checkpoint)))['ok'])
        backup = json.loads(self.ok('backup', '--destination', str(self.base / 'backup')))
        self.assertGreater(backup['files'], 0)
        old_pin, epoch = self.pin, self.journal().status()['current_epoch']
        self.ok('rotate-keys')
        self.ok('rewrap-epoch', '--epoch', epoch)
        self.pin = self.ok('rotate-root').split()[-1]
        self.assertNotEqual(self.pin, old_pin)
        self.assertTrue(json.loads(self.ok('verify'))['ok'])
        self.ok('erase', '--record-id', record['id'], '--reason', 'request-1', '--apply')
        self.assertEqual(json.loads(self.ok('view', '--user', 'reader', answers=[PASSWORD]))['records'], [])

    def test_tampering_gives_a_distinct_exit_code(self):
        record = new_message('alpha', 'beta', 'event', {}, session_id='s1')
        path = self.journal().append(record)
        path.write_bytes(path.read_bytes()[:-8] + b'00000000')
        code, out = self.run_cli('verify')
        self.assertEqual(code, 2, out)
        self.assertIn(record['id'], out)

    def test_migration_commands(self):
        source = self.base / 'journal.jsonl'
        source.write_text(json.dumps({'event_id': 'e1', 'created_at': 1_700_000_000}) + '\n')
        arguments = ['migrate', '--kind', 'quality-journal', '--source', str(source)]
        self.assertTrue(json.loads(self.ok(*arguments))['dry_run'])
        report = json.loads(self.ok(*arguments, '--apply', '--backup-dir', str(self.base / 'mb'),
                                    answers=['fixture-backup-passphrase-1', 'fixture-backup-passphrase-1']))
        self.assertTrue(report['verified'])
        self.ok('migrate-verify', '--manifest', report['manifest'])
        self.ok('migrate-restore', '--manifest', report['manifest'], '--destination', str(self.base / 'restored'),
                answers=['fixture-backup-passphrase-1'])
        self.assertEqual((self.base / 'restored').read_bytes(), source.read_bytes())
        self.ok('migrate-rollback', '--manifest', report['manifest'], '--apply')
        self.assertEqual(self.journal().status()['records'], 0)


if __name__ == '__main__':
    unittest.main()

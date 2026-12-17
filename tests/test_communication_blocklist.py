"""Compromised-passphrase screening uses an operator-supplied list and never passes on an unreadable one."""
import hashlib
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.communication.communication_security import BLOCKLIST_ENV, check_new_password, password_listed


def sha1(text):
    return hashlib.sha1(text.encode()).hexdigest().upper()


class BlocklistTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def sorted_hash_file(self, passwords, extra=5000):
        rng = random.Random(1)
        digests = {sha1(p) for p in passwords} | {sha1(f'filler-{rng.random()}') for _ in range(extra)}
        path = self.base / 'pwned.txt'
        path.write_text(''.join(f'{d}:{rng.randint(1, 999)}\n' for d in sorted(digests)))
        return path

    def test_sorted_hash_list_finds_every_listed_entry_and_no_other(self):
        listed = [f'listed passphrase number {i}' for i in range(40)]
        path = self.sorted_hash_file(listed)
        for password in listed:
            self.assertTrue(password_listed(password, path), password)
        for i in range(60):
            self.assertFalse(password_listed(f'unlisted passphrase {i}', path))

    def test_edges_of_the_file_are_searched(self):
        path = self.base / 'edge.txt'
        digests = sorted(sha1(x) for x in ('a', 'b', 'c'))
        path.write_text('\n'.join(digests) + '\n')
        for x in ('a', 'b', 'c'):
            self.assertTrue(password_listed(x, path))
        self.assertFalse(password_listed('d', path))

    def test_plain_text_list_is_case_insensitive(self):
        path = self.base / 'plain.txt'
        path.write_text('Correct Horse Battery Staple\nsecond entry here\n')
        self.assertTrue(password_listed('correct horse battery staple', path))
        self.assertFalse(password_listed('a different passphrase', path))

    def test_new_passphrases_are_refused_when_listed(self):
        path = self.base / 'plain.txt'
        path.write_text('this is a very common passphrase\n')
        with mock.patch.dict(os.environ, {BLOCKLIST_ENV: str(path)}):
            with self.assertRaises(ValueError):
                check_new_password('this is a very common passphrase')
            check_new_password('an uncommon passphrase 8841 xylophone')

    def test_an_unreadable_configured_list_refuses_instead_of_passing(self):
        with mock.patch.dict(os.environ, {BLOCKLIST_ENV: str(self.base / 'missing.txt')}):
            with self.assertRaises(ValueError):
                check_new_password('an uncommon passphrase 8841 xylophone')

    def test_without_a_configured_list_nothing_is_screened(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(BLOCKLIST_ENV, None)
            check_new_password('an uncommon passphrase 8841 xylophone')


if __name__ == '__main__':
    unittest.main()

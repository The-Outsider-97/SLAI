"""Saving and restoring the world through the shared SQLite wrapper."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from applications.shadow_sovereignty.store import Store
from applications.shadow_sovereignty.tests.test_world import make
from applications.tools.errors import StartupError


class Persistence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_nothing_saved_loads_nothing(self) -> None:
        s = Store(self.dir, "test")
        self.addCleanup(s.close)
        self.assertIsNone(s.load(make()))

    def test_state_and_history_survive_a_restart(self) -> None:
        s = Store(self.dir, "test")
        w = make()
        w.commit(w.merge([2, 3], "Union"))
        w.commit(w.merge([4, 5], "Other"))
        w.travel(-1)
        s.save(w)
        owners, names = w.owners.copy(), {f["id"]: f["name"] for f in w.active()}
        s.close()
        s2 = Store(self.dir, "test")
        self.addCleanup(s2.close)
        w2 = make()
        self.assertIn("2 steps", s2.load(w2) or "")
        self.assertTrue((w2.owners == owners).all())
        self.assertEqual({f["id"]: f["name"] for f in w2.active()}, names)
        self.assertEqual((w2.cursor, len(w2.history)), (1, 2))
        w2.travel(1)                                                          # redo still works after the restart
        self.assertEqual(int((w2.owners == 4).sum()), 0)
        w2.travel(-1)
        w2.travel(-1)
        self.assertTrue((w2.owners == make().owners).all())

    def test_another_map_is_refused(self) -> None:
        s = Store(self.dir, "test")
        self.addCleanup(s.close)
        s.save(make())
        w = make()
        w.dataset = "other"
        with self.assertRaises(StartupError):
            s.load(w)

    def test_backup_and_integrity(self) -> None:
        s = Store(self.dir, "test")
        self.addCleanup(s.close)
        s.save(make())
        path = s.backup("t")
        self.assertTrue(path.is_file())
        self.assertEqual([b["name"] for b in s.backups()], [path.name])
        self.assertEqual(s.integrity(), "ok")

    def test_clear(self) -> None:
        s = Store(self.dir, "test")
        self.addCleanup(s.close)
        s.save(make())
        s.clear()
        self.assertIsNone(s.load(make()))


if __name__ == "__main__":
    unittest.main()

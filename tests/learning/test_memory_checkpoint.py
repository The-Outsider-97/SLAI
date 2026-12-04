"""LearningMemory checkpoint compaction and restricted loading regressions."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_STORED

import numpy as np
import torch

from src.agents.learning.learning_memory import LearningMemory, Transition
from src.agents.learning.memory_checkpoint import compact_checkpoint, load_checkpoint_restricted
from src.agents.learning.utils.learning_error import CheckpointError


class UnsupportedObject:
    def __reduce__(self):
        return (eval, ("1 + 1",))


class MemoryCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def memory(self, *, compression=6):
        config = {"max_size": 64, "auto_save": False,
                  "checkpoint_dir": str(self.directory),
                  "checkpoint_compression_level": compression}
        with patch("src.agents.learning.learning_memory.get_config_section", return_value=config):
            return LearningMemory()

    def test_lossless_archive_and_tensor_roundtrip(self):
        source, target = self.directory / "raw.pt", self.directory / "compact.pt"
        transition = Transition(np.zeros(256, dtype=np.float32), 1, 0.125,
                                np.ones(256, dtype=np.float32), False)
        data = np.empty(32, dtype=object)
        data[:] = [transition] * 32
        torch.save({"transitions": data, "tensor": torch.arange(20)}, source)
        compact_checkpoint(source, target)
        self.assertLess(target.stat().st_size, source.stat().st_size)
        with ZipFile(source) as a, ZipFile(target) as b:
            self.assertEqual(a.namelist(), b.namelist())
            for name in a.namelist():
                self.assertEqual(a.read(name), b.read(name))
                if not name.endswith("/data.pkl"):
                    self.assertEqual(b.getinfo(name).compress_type, ZIP_STORED)
        restored = load_checkpoint_restricted(target, Transition)
        self.assertEqual(len(restored["transitions"]), 32)
        np.testing.assert_array_equal(restored["transitions"][0].state, transition.state)
        self.assertTrue(torch.equal(restored["tensor"], torch.arange(20)))

    def test_memory_save_restore_preserves_replay(self):
        memory = self.memory()
        for i in range(32):
            memory.add(Transition(np.zeros(256, dtype=np.float32), i % 2, float(i),
                                  np.ones(256, dtype=np.float32), False), priority=i + 1, tag="experience")
        memory.set("metadata", {"source": "test"})
        raw = self.directory / "raw.pt"
        torch.save(memory.snapshot(), raw, pickle_protocol=2)
        compacted = Path(memory.save_checkpoint())
        self.assertLess(compacted.stat().st_size, raw.stat().st_size)
        restored = self.memory()
        restored.load_checkpoint(compacted)
        self.assertEqual(len(restored), len(memory))
        self.assertEqual(restored.get("metadata"), memory.get("metadata"))
        self.assertEqual(restored.tag_index, memory.tag_index)
        self.assertEqual(restored.tree.write_ptr, memory.tree.write_ptr)
        np.testing.assert_array_equal(restored.tree.tree, memory.tree.tree)
        for old, new in zip(memory.get(), restored.get()):
            np.testing.assert_array_equal(old.state, new.state)
            np.testing.assert_array_equal(old.next_state, new.next_state)
            self.assertEqual((old.action, old.reward, old.done), (new.action, new.reward, new.done))
        batch, indices, weights = restored.sample_proportional(8)
        self.assertEqual((len(batch), len(indices), len(weights)), (8, 8, 8))
        restored.load_checkpoint(raw)
        self.assertEqual(len(restored), 32)

    def test_failed_compaction_preserves_existing_checkpoint(self):
        memory = self.memory()
        target = self.directory / "previous.pt"
        target.write_bytes(b"previous")
        with patch("src.agents.learning.learning_memory.compact_checkpoint", side_effect=OSError("interrupted")):
            with self.assertRaises(CheckpointError):
                memory.save_checkpoint(target)
        self.assertEqual(target.read_bytes(), b"previous")
        self.assertEqual(list(self.directory.glob(".tmp_memory_*")), [])

    def test_restricted_load_never_falls_back_to_unrestricted_pickle(self):
        source = self.directory / "unsupported.pt"
        torch.save({"object": UnsupportedObject()}, source)
        memory = self.memory()
        with patch("torch.load", wraps=torch.load) as load:
            with self.assertRaises(CheckpointError):
                memory.load_checkpoint(source)
            self.assertEqual(load.call_count, 1)
            self.assertIs(load.call_args.kwargs["weights_only"], True)
        memory.safe_checkpoint_load = False
        with patch("torch.load") as load:
            with self.assertRaises(CheckpointError):
                memory.load_checkpoint(source)
            load.assert_not_called()
        self.assertTrue(source.exists())

    def test_compression_disabled_preserves_stored_archive(self):
        memory = self.memory(compression=0)
        source = Path(memory.save_checkpoint())
        with ZipFile(source) as archive:
            self.assertTrue(all(info.compress_type == ZIP_STORED for info in archive.infolist()))


if __name__ == "__main__":
    unittest.main()

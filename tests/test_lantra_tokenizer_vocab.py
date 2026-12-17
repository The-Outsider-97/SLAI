"""Offline tests for the extended-alphabet vocab copy and the trainer's --tokenizer-vocab option."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ORIGINAL = ROOT / "data" / "bpe_200d_50k_vocab.json"
EXTENDED = ROOT / "data" / "bpe_200d_50k_chars_vocab.json"
EXTENDED_ADDED = 10_000_000


def _trainer():
    try:
        import train_lantra
        return train_lantra
    except ImportError:  # no torch / regex here: stub only the heavy model imports
        for name in ("src.agents.language.modules.language_tokenizer", "src.agents.language.modules.language_transformer"):
            module = types.ModuleType(name)
            module.LanguageTokenizer = module.LanguageTransformer = object
            sys.modules[name] = module
        import train_lantra
        return train_lantra


@unittest.skipUnless(ORIGINAL.is_file() and EXTENDED.is_file(), "BPE vocab files not present")
class ExtendedVocabFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
        self.extended = json.loads(EXTENDED.read_text(encoding="utf-8"))

    def test_every_original_token_is_kept_with_its_value(self) -> None:
        self.assertTrue(all(self.extended.get(token) == value for token, value in self.original.items()))

    def test_only_single_characters_were_added_and_sort_after_everything_else(self) -> None:
        added = {token: value for token, value in self.extended.items() if token not in self.original}
        self.assertGreater(len(added), 100)
        self.assertTrue(all(len(token) == 1 and value >= EXTENDED_ADDED for token, value in added.items()))
        self.assertGreater(min(added.values()), max(self.original.values()))
        for token in '";()?:[]=_|*':
            self.assertIn(token, self.extended)


class TokenizerVocabOptionTests(unittest.TestCase):
    def test_vocab_override_is_loaded_and_conflicts_are_rejected(self) -> None:
        trainer = _trainer()

        class FakeTokenizer:
            is_trained = True

            def __init__(self) -> None:
                self.vocab = {"old": 0}
                self.loaded_from = None

            def _load_bpe_vocab(self, path) -> None:
                self.loaded_from = Path(path)
                self.vocab = json.loads(Path(path).read_text(encoding="utf-8"))

        saved = trainer.LanguageTokenizer
        trainer.LanguageTokenizer = FakeTokenizer
        try:
            with tempfile.TemporaryDirectory() as tmp:
                vocab_file = Path(tmp) / "vocab.json"
                vocab_file.write_text(json.dumps({token: index for index, token in enumerate("ab()?:;_[]")}), encoding="utf-8")
                config = types.SimpleNamespace(tokenizer_vocab_path=str(vocab_file), retrain_tokenizer=False)
                tokenizer = trainer.initialize_tokenizer(config, None, ())
                self.assertEqual(tokenizer.loaded_from, vocab_file)
                self.assertEqual(len(tokenizer.vocab), 10)
                self.assertEqual(tokenizer.src_vocab_size, 10)
                with self.assertRaises(trainer.LantraTrainingError):
                    trainer.initialize_tokenizer(
                        types.SimpleNamespace(tokenizer_vocab_path=str(vocab_file), retrain_tokenizer=True), None, ())
                with self.assertRaises(trainer.LantraTrainingError):
                    trainer.initialize_tokenizer(
                        types.SimpleNamespace(tokenizer_vocab_path=str(Path(tmp) / "missing.json"), retrain_tokenizer=False), None, ())
        finally:
            trainer.LanguageTokenizer = saved


if __name__ == "__main__":
    unittest.main()

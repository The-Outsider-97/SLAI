"""Offline test: teacher-generated records can never sit in validation/test (train_lantra.load_examples)."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _import_trainer():
    try:
        import train_lantra
        return train_lantra
    except ImportError:  # no torch / model modules in this environment: stub only the heavy imports
        for name in ("src.agents.language.modules.language_tokenizer", "src.agents.language.modules.language_transformer"):
            module = types.ModuleType(name)
            module.LanguageTokenizer = module.LanguageTransformer = object
            sys.modules[name] = module
        import train_lantra
        return train_lantra


def _record(text: str, split: str, teacher: bool) -> dict:
    record = {"id": f"id-{text}", "task": "generation", "split": split, "input": f"question {text}", "target": f"answer {text}"}
    if teacher:
        record["metadata"] = {"teacher_generated": True, "origin": "validated_teacher_supervision"}
    return record


class HeldOutPolicyTests(unittest.TestCase):
    def test_teacher_records_are_train_only_and_conflicting_duplicates_resolve(self) -> None:
        trainer = _import_trainer()
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "v3.jsonl", Path(tmp) / "v4.jsonl"
            first.write_text(json.dumps(_record("a", "train", True)) + "\n", encoding="utf-8")
            rows = [_record("a", "validation", True), _record("b", "test", True),
                    _record("c", "validation", False), _record("d", "test", False)]
            second.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            examples, duplicates, _ = trainer.load_examples([first, second])
        by_id = {example.example_id: example.split for example in examples}
        self.assertEqual(by_id["id-a"], "train")      # was train vs validation: no conflict any more
        self.assertEqual(by_id["id-b"], "train")      # teacher test record demoted
        self.assertEqual(by_id["id-c"], "validation")  # hand-written held-out stays held out
        self.assertEqual(by_id["id-d"], "test")
        self.assertEqual(duplicates, 1)


if __name__ == "__main__":
    unittest.main()

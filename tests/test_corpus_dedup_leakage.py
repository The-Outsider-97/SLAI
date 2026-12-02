"""Offline tests for the held-out near-duplicate gate helper in src/training/corpus_dedup.py."""
from __future__ import annotations

import random
import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.corpus_dedup import exact_shingle_similarity, find_leaking_segments  # noqa: E402


def _document(rng: random.Random, words: int = 300) -> str:
    return " ".join(f"w{rng.randrange(3000)}" for _ in range(words))


class FindLeakingSegmentsTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = random.Random(1)
        self.reference = [_document(rng) for _ in range(300)]
        self.held_out = [_document(rng) for _ in range(30)]

    def test_exact_and_near_copies_are_flagged_unrelated_text_is_not(self) -> None:
        words = self.reference[5].split()
        for index in range(10, len(words), 100):
            words[index] = "changed"
        near_copy = " ".join(words)
        self.assertGreaterEqual(exact_shingle_similarity(near_copy, self.reference[5]), 0.85)
        half = " ".join(self.reference[12].split()[:150])
        self.assertLess(exact_shingle_similarity(half, self.reference[12]), 0.85)

        self.held_out[3] = near_copy
        self.held_out[7] = self.reference[9]
        self.held_out[11] = half
        leaking = find_leaking_segments(self.reference, self.held_out)
        self.assertEqual(leaking, {3, 7})

    def test_no_reference_means_nothing_leaks(self) -> None:
        self.assertEqual(find_leaking_segments([], self.held_out), set())

    def test_empty_and_short_texts_are_handled(self) -> None:
        held = ["", "short text", self.reference[0]]
        self.assertEqual(find_leaking_segments(["short text", self.reference[0]], held), {1, 2})

    def test_reference_may_be_a_generator(self) -> None:
        held = [self.reference[40]]
        self.assertEqual(find_leaking_segments((t for t in self.reference), held), {0})


if __name__ == "__main__":
    unittest.main()

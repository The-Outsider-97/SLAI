"""Which words exist, and what a damaged word probably was.

Known words come from two places: the SLAI English word list, and word frequencies counted in the
library's clean, hand-typed Project Gutenberg texts (which keeps period spellings such as "shew").
Suggestions try typical scanning confusions first, then single typing errors.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
# (seen in the scan, probably meant)
CONFUSIONS = (("rn", "m"), ("m", "rn"), ("cl", "d"), ("li", "h"), ("tb", "th"), ("b", "h"), ("h", "b"), ("u", "n"), ("n", "u"),
              ("c", "e"), ("e", "c"), ("ii", "n"), ("ii", "u"), ("vv", "w"), ("f", "s"), ("ſ", "s"), ("1", "l"), ("1", "i"),
              ("0", "o"), ("l", "i"), ("i", "l"), ("in", "m"), ("ni", "m"), ("lb", "th"), ("t", "l"), ("ri", "n"), ("o", "e"),
              ("j", "i"), ("y", "v"), ("h", "li"), ("ii", "h"), ("u", "ll"), ("di", "ch"), ("n", "h"), ("a", "s"),
              ("a", "n"), ("i", "t"))
_ARCHAIC = ("eth", "est")                   # "healeth", "preparest": correct in older English
_JUNK = re.compile(r"[\^\\|*<>•■]")


class Lexicon:
    def __init__(self, dictionary: set[str], counts: Counter, keep: set[str] | None = None):
        self.dictionary = dictionary
        self.counts = counts
        self.keep = keep or set()          # words a person said are correct

    def known(self, word: str) -> bool:
        if word in self.keep or word in self.dictionary or self.counts.get(word, 0) >= 3:
            return True
        if len(word) >= 5 and word.endswith(_ARCHAIC):
            stem = word[:-3]
            return stem in self.dictionary or stem + "e" in self.dictionary
        return False

    def strong(self, suggestion: str, word: str) -> bool:
        """Sure enough to offer for a capitalised token, which is usually a name."""
        if len(suggestion) == len(word) and all(a == b or (a == "s" and b in "fſ") for a, b in zip(suggestion, word)):
            return True                      # the old long s
        return " " not in suggestion and self.counts.get(suggestion, 0) >= 2000

    def rare_lookalike(self, word: str) -> bool:
        """A dictionary word never seen in clean text that is one scanning slip from a very common word ("aud")."""
        if word in self.keep or self.counts.get(word, 0) > 0 or not self.counts or len(word) > 5:
            return False
        return any(self.counts.get(c, 0) >= 2000 for c in self._confused(word))

    def _confused(self, word: str):
        for seen, meant in CONFUSIONS:
            at = word.find(seen)
            while at >= 0:
                yield word[:at] + meant + word[at + len(seen):]
                at = word.find(seen, at + 1)

    @staticmethod
    def _one_edit(word: str):
        for i in range(len(word) + 1):
            a, b = word[:i], word[i:]
            if b:
                yield a + b[1:]
                for ch in _LETTERS:
                    yield a + ch + b[1:]
            if len(b) > 1:
                yield a + b[1] + b[0] + b[2:]
            for ch in _LETTERS:
                yield a + ch + b

    def _best(self, candidates) -> str | None:
        scored = sorted(((self.counts.get(c, 0), c) for c in set(candidates) if self.known(c)), reverse=True)
        if not scored or scored[0][0] < 5:
            return None
        if len(scored) > 1 and scored[0][0] < 3 * scored[1][0]:
            return None                     # too close to call: a person has to type it
        return scored[0][1]

    @lru_cache(maxsize=300_000)
    def suggest(self, word: str) -> str | None:
        cleaned = _JUNK.sub("", word)
        if cleaned != word and self.known(cleaned):
            return cleaned
        word = cleaned
        if len(word) < 2 or len(word) > 25:
            return None
        first = list(self._confused(word))
        if "f" in word or "ſ" in word:       # long s: several in one word ("yourfelves", "falfe")
            first.append(word.replace("f", "s").replace("ſ", "s"))
        found = self._best(first)
        if found:
            return found
        if len(word) >= 5:                   # words run together ("ofthe")
            score, split = max((min(self.counts.get(word[:i], 0), self.counts.get(word[i:], 0)), f"{word[:i]} {word[i:]}")
                               for i in range(2, len(word) - 1))
            if score >= 2000:
                return split
        if len(word) >= 6:                   # a single typing error ("traaning"): only towards a well-used word
            found = self._best(self._one_edit(word))
            if found and self.counts.get(found, 0) >= 30:
                return found
        return None


def load_dictionary(path: Path, extra: tuple[str, ...] = ()) -> set[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    words = data.get("words", data) if isinstance(data, dict) else data
    return {w.lower() for w in words} | {w.lower() for w in extra}


def count_words(texts) -> Counter:
    counts: Counter = Counter()
    for text in texts:
        counts.update(_WORD.findall(text.lower().replace("’", "'")))
    return counts


def unknown_rate(text: str, lexicon: Lexicon) -> tuple[int, int]:
    """(unknown, total) over lower-case words, so names do not count against a document."""
    words = [w for w in re.findall(r"(?<![\w^])[^\W\d_]{2,}(?![\w^])", text) if w.islower()]
    return sum(not lexicon.known(w) for w in words), len(words)

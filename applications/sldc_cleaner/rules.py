"""Detection and repair of text problems. One code path serves both the scan and the clean-up.

``process(text, source, lexicon, decide)`` walks a text block in three stages (markup rules, broken words,
then words and stray symbols). Every problem found is offered to ``decide(hit)``, which returns the
replacement to use, or ``None`` to leave the text as it is. Nothing is changed unless ``decide`` says so.
"""
from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class Hit:
    kind: str          # rule | join | word | symbol
    key: str           # what a decision is remembered under
    old: str           # the exact text found
    suggestion: Optional[str]
    safe: bool         # safe enough to apply without asking (still shown, still reversible)
    before: str        # sentence context to the left
    after: str         # sentence context to the right
    ctx: str = ""      # stable id of this one occurrence


Decide = Callable[[Hit], Optional[str]]

# ------------------------------------------------------------------------------------------ context
_END = re.compile(r"""[.!?]["'”’)\]]*\s""")


def sentence_around(text: str, start: int, end: int, cap: int = 300) -> tuple[str, str]:
    left = text[max(0, start - cap):start]
    ends = list(_END.finditer(left))
    if ends:
        left = left[ends[-1].end():]
    elif start > cap:
        left = "…" + left[left.find(" ") + 1:]
    right = text[end:end + cap]
    m = _END.search(right)
    if m:
        right = right[:m.end()].rstrip()
    elif len(text) > end + cap:
        right = right[:right.rfind(" ")] + "…"
    return left.replace("\n", " "), right.replace("\n", " ")


def _ctx(old: str, before: str, after: str) -> str:
    squash = lambda s: re.sub(r"[^a-z]", "", s.lower())  # noqa: E731
    return hashlib.sha1(f"{squash(before)[-40:]}|{old}|{squash(after)[:40]}".encode()).hexdigest()[:16]


def _run(text: str, pattern: re.Pattern, make, decide: Decide) -> str:
    out, last = [], 0
    for m in pattern.finditer(text):
        hit = make(m)
        if hit is None:
            continue
        hit.before, hit.after = sentence_around(text, m.start(), m.end())
        hit.ctx = _ctx(hit.old, hit.before, hit.after)
        new = decide(hit)
        if new is None or new == hit.old:
            continue
        out.append(text[last:m.start()])
        out.append(new)
        last = m.end()
    if not out:
        return text
    out.append(text[last:])
    return "".join(out)


# ------------------------------------------------------------------------------------- stage 1: markup
_TAG = r"</?(?:i|b|u|em|strong|sub|sup|br|p|span)\s*/?>"
RULES: list[tuple[str, re.Pattern, Callable[[re.Match], str], Optional[tuple[str, ...]]]] = [
    ("html-tag", re.compile(rf"&lt;\s*/?(?:i|b|u|em|strong|sub|sup|br|p|span)\s*/?&gt;|{_TAG}", re.I), lambda m: "", None),
    ("html-entity", re.compile(r"&(?:amp|lt|gt|quot|apos|nbsp|#\d{2,5}|#x[0-9a-fA-F]{2,5});"),
     lambda m: html.unescape(m.group(0)).replace("\xa0", " "), None),
    ("ligature", re.compile(r"[ﬀ-ﬆ]"),
     lambda m: {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}.get(m.group(0), "st"), None),
    ("invisible-character", re.compile(r"[­​‌‍﻿�]"), lambda m: "", None),
    ("gutenberg-italics", re.compile(r"(?<![\w])_(?=[^\s_])([^_\n]{1,200}?)(?<=[^\s_])_(?![\w])"), lambda m: m.group(1), ("gutenberg",)),
    ("gutenberg-illustration", re.compile(r"\[(?:Illustration|ILLUSTRATION)(?::[^\[\]]{0,200})?\]"), lambda m: "", ("gutenberg",)),
]

# -------------------------------------------------------------------------------------- stage 2: joins
_JOIN = re.compile(r"(?<![\w-])([A-Za-z]{2,})(?:- |-\n|¬\s*)([a-z]{2,})(?![\w-])")

# ----------------------------------------------------------------------------- stage 3: words and symbols
_LETTER = r"A-Za-zÀ-ÖØ-öø-ÿſ"
_SYMBOLS = r"\^■♦•¬¦~\\|<>*"
_TOKEN = re.compile(
    rf"(?<![{_LETTER}0-9])[{_LETTER}0-9]+(?:['’\^\\|*<>•■][{_LETTER}0-9]+)*(?![{_LETTER}0-9])"
    rf"|(?<![^\s])[{_SYMBOLS}]{{1,4}}(?![^\s])"                       # isolated marks
    rf"|(?<=[{_LETTER}.,;:])[{_SYMBOLS}]{{1,3}}(?![{_LETTER}0-9])"       # trailing marks
    rf"|(?<![{_LETTER}0-9])[{_SYMBOLS}]{{1,3}}(?=[{_LETTER}])")          # leading marks
_JUNK_INSIDE = re.compile(r"[\^\\|*<>•■]")
_ROMAN = re.compile(r"^[ivxlcdm]+$|^[IVXLCDM]+$")
_SYMBOL_SOURCES = ("internet_archive", "gutenberg")


def match_case(new: str, old: str) -> str:
    letters = [c for c in old if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(letters) > 1:
        return new.upper()
    if old[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def process(text: str, source: str, lexicon, decide: Decide) -> str:
    for name, pattern, repl, sources in RULES:
        if sources and source not in sources:
            continue

        def make(m, name=name, repl=repl):
            return Hit("rule", f"rule:{name}", m.group(0), repl(m), True, "", "")
        text = _run(text, pattern, make, decide)

    def join(m):
        a, b = m.group(1), m.group(2)
        whole = a + b
        if b in ("and", "or", "to") or not lexicon.known(whole.lower()):
            return None
        safe = not (lexicon.known(a.lower()) and lexicon.known(b))
        if not safe and lexicon.counts.get(whole.lower(), 0) < 5:
            whole = f"{a}-{b}"                  # two real words and no sign they are written as one
        return Hit("join", f"join:{a.lower()}-{b}", m.group(0), whole, safe, "", "")
    text = _run(text, _JOIN, join, decide)

    def word(m):
        tok = m.group(0)
        if all(c in "^■♦•¬¦~\\|<>*" for c in tok):
            if source not in _SYMBOL_SOURCES:
                return None
            s, e = m.start(), m.end()
            left, right = s > 0 and not text[s - 1].isspace(), e < len(text) and not text[e].isspace()
            where = "attached after" if left else "attached before" if right else "on its own"
            return Hit("symbol", f"symbol:{source}:{where}:{tok}", tok, "", False, "", "")
        if len(tok) < 2 or tok.isdigit() or _ROMAN.match(tok):
            return None
        low = tok.lower().replace("’", "'")
        junk = bool(_JUNK_INSIDE.search(tok))
        digits = any(c.isdigit() for c in tok)
        if digits and (source != "internet_archive" or not low.islower() or re.match(r"^\d+(st|nd|rd|th|d|s)?$", low)
                       or sum(c.isalpha() for c in tok) < 2):
            return None
        chunk_start = max(text.rfind(" ", 0, m.start()), text.rfind("\n", 0, m.start())) + 1
        if re.match(r"\(?(?:https?:|www\.|doi:|10\.\d)", text[chunk_start:m.start() + 8]):
            return None                        # web addresses
        if not junk and not digits:
            if "'" in low:
                return None                    # "heav'n", "o'er", possessives
            if lexicon.known(low) and not lexicon.rare_lookalike(low):
                return None
        if tok.isupper() and len(tok) <= 5:
            return None                        # acronyms
        # 'title-case and unknown' is usually a name: only offer it when there is a suggestion
        suggestion = lexicon.suggest(low)
        if tok[:1].isupper() and not junk and (suggestion is None or not lexicon.strong(suggestion, low)):
            return None
        return Hit("word", f"word:{low}", tok, match_case(suggestion, tok) if suggestion else None, False, "", "")
    return _run(text, _TOKEN, word, decide)

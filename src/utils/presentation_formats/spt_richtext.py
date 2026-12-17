"""Rich text on the paragraph and run model: checks, formatting by character range, and find and replace.

A text object is a list of paragraphs. A paragraph is ``{"style": {...}, "runs": [{"text": "...", "style": {...}}]}``. Nothing
here changes that shape. It only says which style keys mean something, checks them, and edits runs so that unaffected
characters keep their formatting. Offsets are positions in the plain text, where paragraphs are joined by one line break."""
from __future__ import annotations

import re
from copy import deepcopy

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

RUN_BOOLS = ("bold", "italic", "underline", "strike")
SCRIPTS = ("baseline", "super", "sub")
ALIGNS = ("left", "center", "right", "justify")
DIRECTIONS = ("auto", "ltr", "rtl")
LIST_KINDS = ("bullet", "number")
LIST_FORMATS = ("decimal", "lower-alpha", "upper-alpha", "lower-roman", "upper-roman")
LINK = re.compile(r"^(https?://|mailto:)[^\s<>\"'\\]{1,2000}$", re.IGNORECASE)
MAX_TEXT = 2_000_000          # characters in one object, so one object cannot make every edit slow


def safe_link(value) -> str:
    """Only web and mail links. A script address or a file address is refused, not cleaned."""
    if not isinstance(value, str) or not LINK.match(value):
        raise ValidationError("A link must start with http://, https:// or mailto:")
    return value


def _text(value, name, limit=64):
    if not isinstance(value, str) or not 1 <= len(value) <= limit:
        raise ValidationError(f"{name} must be text of 1 to {limit} characters")


def check_run_style(style):
    if not isinstance(style, dict):
        raise ValidationError("a run style must be an object")
    for key, value in style.items():
        if key in RUN_BOOLS:
            if type(value) is not bool: raise ValidationError(f"{key} must be true or false")
        elif key == "font_family": _text(value, key, 80)
        elif key in ("color", "highlight"): _text(value, key)
        elif key == "font_size": finite(value, key, minimum=1, maximum=1000)
        elif key == "font_weight": finite(value, key, minimum=1, maximum=1000)
        elif key == "letter_spacing": finite(value, key, minimum=-100, maximum=500)
        elif key == "script":
            if value not in SCRIPTS: raise ValidationError("script must be baseline, super or sub")
        elif key == "link": safe_link(value)


def check_list(value):
    if not isinstance(value, dict) or set(value) - {"kind", "level", "marker", "format", "start"} or value.get("kind") not in LIST_KINDS:
        raise ValidationError("a list needs a kind of bullet or number")
    if type(value.get("level", 0)) is not int or not 0 <= value.get("level", 0) <= 8:
        raise ValidationError("a list level is 0 to 8")
    if "marker" in value: _text(value["marker"], "list marker", 4)
    if value.get("format", "decimal") not in LIST_FORMATS: raise ValidationError("unknown number format")
    if type(value.get("start", 1)) is not int or not 1 <= value.get("start", 1) <= 9999:
        raise ValidationError("a list starts at 1 to 9999")


def check_paragraph_style(style):
    if not isinstance(style, dict):
        raise ValidationError("a paragraph style must be an object")
    for key, value in style.items():
        if key == "align":
            if value not in ALIGNS: raise ValidationError("align must be left, center, right or justify")
        elif key == "direction":
            if value not in DIRECTIONS: raise ValidationError("direction must be auto, ltr or rtl")
        elif key == "line_spacing": finite(value, key, minimum=.1, maximum=10)
        elif key in ("space_before", "space_after"): finite(value, key, minimum=0, maximum=1000)
        elif key == "indent": finite(value, key, minimum=0, maximum=2000)
        elif key == "first_line": finite(value, key, minimum=-2000, maximum=2000)
        elif key == "list": check_list(value)
        elif key == "tab_stops":
            if not isinstance(value, list) or len(value) > 16: raise ValidationError("at most 16 tab stops")
            last = -1
            for stop in value:
                finite(stop, "tab stop", minimum=1, maximum=5000)
                if stop <= last: raise ValidationError("tab stops must increase")
                last = stop


def check_paragraphs(paragraphs):
    """Called for every text object. Unknown keys stay allowed so older decks open; the keys listed here must be well formed."""
    total = 0
    for paragraph in paragraphs:
        check_paragraph_style(paragraph.get("style", {}))
        for run in paragraph["runs"]:
            check_run_style(run.get("style", {}))
            total += len(run["text"])
    if total > MAX_TEXT:
        raise ValidationError("this text object is too long")


def plain(paragraphs) -> str:
    return "\n".join("".join(run["text"] for run in p["runs"]) for p in paragraphs)


def _rest(run):
    return {k: v for k, v in run.items() if k != "text"}


def normalise(paragraphs):
    """Join neighbouring runs that look the same and drop empty ones, keeping one run in an empty paragraph."""
    out = []
    for paragraph in paragraphs:
        runs = []
        for run in paragraph["runs"]:
            if run["text"] == "":
                continue
            if runs and _rest(runs[-1]) == _rest(run):
                runs[-1] = {**runs[-1], "text": runs[-1]["text"] + run["text"]}
            else:
                runs.append(dict(run))
        if not runs:
            first = paragraph["runs"][0] if paragraph["runs"] else {"style": {}}
            runs = [{**first, "text": ""}]
        out.append({**paragraph, "runs": runs})
    return out


def _merge(style, changes):
    merged = {**style}
    for key, value in changes.items():
        if value is None: merged.pop(key, None)
        else: merged[key] = value
    return merged


def format_range(paragraphs, start, end, changes):
    """Apply run style changes to the characters from ``start`` to ``end`` and leave every other run as it was.
    A value of ``None`` clears that key."""
    check_run_style({k: v for k, v in changes.items() if v is not None})
    length = len(plain(paragraphs))
    if type(start) is not int or type(end) is not int or not 0 <= start <= end <= length:
        raise ValidationError("the selection is outside the text")
    if start == end:
        return deepcopy(paragraphs)
    out, at = [], 0
    for paragraph in paragraphs:
        runs = []
        for run in paragraph["runs"]:
            text, first, last = run["text"], at, at + len(run["text"])
            lo, hi = max(start, first) - first, min(end, last) - first
            if hi <= lo:
                runs.append(dict(run)); at = last; continue
            for part, inside in ((text[:lo], False), (text[lo:hi], True), (text[hi:], False)):
                if part:
                    runs.append({**run, "text": part, "style": _merge(run.get("style", {}), changes) if inside else dict(run.get("style", {}))})
            at = last
        at += 1       # the line break after a paragraph
        out.append({**paragraph, "runs": runs or paragraph["runs"]})
    return normalise(out)


def format_paragraphs(paragraphs, indices, changes):
    check_paragraph_style({k: v for k, v in changes.items() if v is not None})
    if not isinstance(indices, list) or not indices or any(type(i) is not int or not 0 <= i < len(paragraphs) for i in indices):
        raise ValidationError("choose paragraphs that exist")
    out = deepcopy(paragraphs)
    for i in set(indices):
        out[i]["style"] = _merge(out[i].get("style", {}), changes)
    return out


def _pattern(find, case_sensitive, whole_word):
    if not isinstance(find, str) or not 1 <= len(find) <= 500 or "\n" in find:
        raise ValidationError("search for 1 to 500 characters on one line")
    body = re.escape(find)
    if whole_word:
        body = r"(?<!\w)" + body + r"(?!\w)"
    return re.compile(body, 0 if case_sensitive else re.IGNORECASE)


def matches(paragraphs, find, *, case_sensitive=False, whole_word=False):
    """(paragraph, offset, length) for each non-overlapping match. A match never spans two paragraphs."""
    pattern, found = _pattern(find, case_sensitive, whole_word), []
    for index, paragraph in enumerate(paragraphs):
        text = "".join(run["text"] for run in paragraph["runs"])
        found.extend((index, m.start(), m.end() - m.start()) for m in pattern.finditer(text))
    return found


def replace(paragraphs, find, replacement, *, case_sensitive=False, whole_word=False):
    """Replace every match. The new words take the formatting of the first character they replace. Returns (paragraphs, count)."""
    if not isinstance(replacement, str) or "\n" in replacement or "\r" in replacement or len(replacement) > 2000:
        raise ValidationError("the replacement is one line of up to 2000 characters")
    pattern, count, out = _pattern(find, case_sensitive, whole_word), 0, []
    for paragraph in paragraphs:
        text = "".join(run["text"] for run in paragraph["runs"])
        spans = [(m.start(), m.end()) for m in pattern.finditer(text)]
        if not spans:
            out.append(paragraph); continue
        count += len(spans)
        starts, at = [], 0
        for run in paragraph["runs"]:
            starts.append((at, at + len(run["text"]), run)); at += len(run["text"])

        def slices(a, b):
            return [{**run, "text": run["text"][max(a, lo) - lo:min(b, hi) - lo]} for lo, hi, run in starts if min(b, hi) > max(a, lo)]
        runs, cursor = [], 0
        for a, b in spans:
            runs += slices(cursor, a)
            owner = next((run for lo, hi, run in starts if lo <= a < hi), paragraph["runs"][-1])
            if replacement: runs.append({**owner, "text": replacement})
            cursor = b
        runs += slices(cursor, len(text))
        out.append({**paragraph, "runs": runs})
    return normalise(out), count


def _roman(n):
    out = ""
    for value, glyph in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out += glyph; n -= value
    return out


def _alpha(n):
    out = ""
    while n > 0:
        n, rest = divmod(n - 1, 26)
        out = chr(97 + rest) + out
    return out


def number_text(n, form):
    """1, a, A, i or I for the number ``n`` (1 and up)."""
    return {"decimal": str(n), "lower-alpha": _alpha(n), "upper-alpha": _alpha(n).upper(),
            "lower-roman": _roman(n), "upper-roman": _roman(n).upper()}[form]


def list_labels(paragraphs):
    """The marker shown before each paragraph: a bullet, a number such as ``2.`` or ``b.``, or ``""`` for a plain paragraph.
    A number counts up among neighbours at its level. A shallower item or a plain paragraph starts a deeper level over."""
    labels, counters = [], {}
    for paragraph in paragraphs:
        item = (paragraph.get("style") or {}).get("list")
        if not item:
            counters.clear(); labels.append(""); continue
        level = item.get("level", 0)
        for deeper in [k for k in counters if k > level]:
            del counters[deeper]
        if item["kind"] == "bullet":
            counters.pop(level, None)
            labels.append(item.get("marker", "•")); continue
        counters[level] = counters.get(level, item.get("start", 1) - 1) + 1
        labels.append(number_text(counters[level], item.get("format", "decimal")) + ".")
    return labels

"""Lay the plain text the Reader Agent returns out as slides: headings start slides, long prose moves to the speaker notes.

Nothing is summarised or rewritten. Every sentence of the document ends up on a slide or in that slide's notes.
"""

from __future__ import annotations

import re

MAX_SLIDES = 60
LINES_PER_SLIDE = 6
HEIGHT_PER_SLIDE = 10  # wrapped lines that fit under a title
LINE_WIDTH = 70  # characters
LONG = 160  # a longer paragraph is shown by its first sentence

HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*$")
BULLET = re.compile(r"^\s*(?:[-*+•●▪◦‣]|\d{1,2}[.)]|[a-z]\))\s+(.*)$")
RULE = re.compile(r"^[\s|:=_*-]+$")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
MARKS = re.compile(r"(\*\*|__|`|(?<!\w)[*_](?=\w)|(?<=\w)[*_](?!\w))")


def _plain(text):
    return MARKS.sub("", LINK.sub(r"\1", text)).strip()


def _is_heading(line, following, previous, after_heading):
    """For text without heading marks: a short line without closing punctuation that introduces something."""
    return bool(
        following
        and len(line) <= 70
        and len(line.split()) <= 10
        and (line[0].isupper() or line[0].isdigit())
        and line[-1] not in ".,;:!?"
        and (after_heading or not previous or previous[-1] in ".!?:")
        and not BULLET.match(line)
    )


def _blocks(text, suffix):
    """``(kind, text)`` in reading order, kind being heading, bullet or paragraph."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\f", "\n").split("\n")]
    marked = suffix == ".md" or any(HEADING.match(line) for line in lines)
    out, joinable = [], False
    for index, raw in enumerate(lines):
        line = raw.strip()
        if not line or line.startswith("```") or RULE.match(line):
            joinable = False
            continue
        heading, bullet = HEADING.match(line), BULLET.match(raw)
        following = next((lines[i].strip() for i in range(index + 1, len(lines)) if lines[i].strip()), "")
        previous = lines[index - 1].strip() if index else ""
        if heading:
            out.append(("heading", _plain(heading.group(1))))
            joinable = False
        elif bullet:
            out.append(("bullet", _plain(bullet.group(1))))
            joinable = suffix == ".pdf"
        elif not marked and _is_heading(line, following, previous, bool(out) and out[-1] == ("heading", _plain(previous))):
            out.append(("heading", _plain(line)))
            joinable = False
        else:
            if line.startswith("|"):
                line, joinable = " – ".join(c.strip() for c in line.strip("|").split("|") if c.strip()), False
            # A PDF breaks sentences wherever the page did; Markdown wraps them inside a paragraph.
            if joinable and out and out[-1][1] and out[-1][1][-1] not in ".!?:":
                out[-1] = (out[-1][0], f"{out[-1][1]} {_plain(line)}")
            else:
                out.append(("paragraph", _plain(line)))
            joinable = suffix in (".pdf", ".md")
    return [(kind, value) for kind, value in out if value]


def _shorten(text):
    """What goes on the slide for a long paragraph."""
    first = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
    return first if len(first) <= LONG else first[:LONG].rsplit(" ", 1)[0] + " …"


def _height(line):
    return 1 + len(line) // LINE_WIDTH


def slides_from_text(text, suffix, fallback_title):
    """``([{title, lines, notes}], truncated)``."""
    sections = [[fallback_title, []]]
    blocks = _blocks(text, suffix)
    if not blocks:
        return [], False
    for kind, value in blocks:
        if kind == "heading":
            sections.append([value, []])
        else:
            sections[-1][1].append((kind, value))
    if len(sections) > 1 and not sections[0][1]:
        del sections[0]
    slides = []
    for title, items in sections:
        pages = [{"lines": [], "notes": []}]
        for kind, value in items:
            shown = value if len(value) <= LONG else _shorten(value)
            if kind == "bullet":
                shown = "• " + shown
            page = pages[-1]
            if page["lines"] and (
                len(page["lines"]) >= LINES_PER_SLIDE
                or sum(map(_height, page["lines"])) + _height(shown) > HEIGHT_PER_SLIDE
            ):
                page = {"lines": [], "notes": []}
                pages.append(page)
            page["lines"].append(shown)
            if len(value) > LONG:
                page["notes"].append(value)
        for number, page in enumerate(pages, 1):
            suffix_ = f" ({number})" if number > 1 else ""
            if len(slides) >= MAX_SLIDES:
                return slides, True
            if len(title) > 240 and number == 1:
                page["notes"].insert(0, title)
            slides.append({"title": title[:240] + suffix_, **page})
    return slides, False

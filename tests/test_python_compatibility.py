"""The package declares ``requires-python >=3.10`` and CI compiles ``src`` on 3.10, so no source file may use syntax that only
Python 3.12 accepts (PEP 701: a backslash or the enclosing quote inside an f-string expression).

On 3.10/3.11 the interpreter itself is the judge. On 3.12 and later, where the interpreter accepts that syntax, the same rule is
checked on the syntax tree, so a regression is caught by whichever interpreter runs the suite.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKED = ("src", "applications", "deployment", "benchmarks")


def _sources():
    for top in CHECKED:
        for path in sorted((ROOT / top).rglob("*.py")):
            if "node_modules" not in path.parts and "venv" not in path.parts:
                yield path


def _delimiter(segment: str) -> str:
    body = segment.lstrip("rRfFbBuU")
    return body[:3] if body[:3] in ('"""', "'''") else body[:1]


def pep701_only_constructs(source: str, filename: str = "<source>") -> list[tuple[int, str]]:
    """``(line, reason)`` for every f-string expression a Python before 3.12 could not parse."""
    tree = ast.parse(source, filename=filename)
    found = []

    def walk(node, enclosing=None):
        if isinstance(node, ast.JoinedStr):
            text = ast.get_source_segment(source, node) or ""
            outer = enclosing or _delimiter(text)
            for part in ast.walk(node):
                if isinstance(part, ast.FormattedValue):
                    expression = ast.get_source_segment(source, part.value) or ""
                    if "\\" in expression:
                        found.append((part.value.lineno, "backslash inside an f-string expression"))
                    elif outer and outer[:1] in expression:   # the f-string's own quote, nested inside it
                        if outer in ('"""', "'''"):
                            if outer in expression:
                                found.append((part.value.lineno, "the enclosing triple quote inside an f-string expression"))
                        else:
                            found.append((part.value.lineno, "the enclosing quote inside an f-string expression"))
            return
        for child in ast.iter_child_nodes(node):
            walk(child, enclosing)

    walk(tree)
    return found


@pytest.mark.skipif(sys.version_info >= (3, 12), reason="the interpreter accepts the newer syntax; the tree check below covers it")
def test_every_source_compiles_on_this_interpreter():
    failures = []
    for path in _sources():
        try:
            compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
        except SyntaxError as error:
            failures.append(f"{path.relative_to(ROOT)}:{error.lineno}: {error.msg}")
    assert not failures, failures


def test_no_source_uses_syntax_that_only_python_3_12_accepts():
    failures = []
    for path in _sources():
        try:
            source = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line, reason in pep701_only_constructs(source, str(path)):
            failures.append(f"{path.relative_to(ROOT)}:{line}: {reason}")
    assert not failures, failures


@pytest.mark.parametrize("snippet", [
    'x = f\'{"a" if y else ""} {f" b=\\"{z}\\""}\'',
    "x = f'{f\"{y}\" + 'q'}'",
    "x = f'{y!r:{\"\\n\"}}'",
])
def test_the_checker_finds_the_constructs_that_broke_the_start_up(snippet):
    if sys.version_info < (3, 12):
        pytest.skip("this interpreter cannot even parse the snippet")
    assert pep701_only_constructs(snippet), snippet


@pytest.mark.parametrize("snippet", [
    "x = f'{a} {b:>{width}}'",
    "x = f\"{'a' if y else 'b'}\"",
    "x = f'{d[\"k\"]}'",
    "x = f'{n}\\n'",
])
def test_the_checker_accepts_what_python_3_10_accepts(snippet):
    assert pep701_only_constructs(snippet) == []


def test_the_checker_flags_the_file_that_broke_python_3_10_before_it_was_fixed():
    import subprocess
    if sys.version_info < (3, 12):
        pytest.skip("this interpreter cannot parse the old file")
    old = subprocess.run(["git", "show", "ffc6e109:src/utils/presentation_formats/spt_pptx.py"], cwd=ROOT, capture_output=True, text=True)
    if old.returncode != 0:
        pytest.skip("the reference revision is not available in this checkout")
    reasons = {reason for _, reason in pep701_only_constructs(old.stdout)}
    assert "backslash inside an f-string expression" in reasons
    assert any("quote" in reason for reason in reasons)

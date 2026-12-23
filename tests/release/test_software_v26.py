"""Software agent: a proposed patch must leave a program doing exactly what it did.  The programs here are run before and after."""
from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

from src.agents.agent_factory import AgentFactory


@pytest.fixture(scope="module")
def agent():
    factory = AgentFactory()
    yield factory.create("software")
    factory.shutdown()


def propose(agent, files, operation, **parameters):
    answer = agent.perform_task({"operation": operation, "files": files, "parameters": parameters})
    assert answer["requires_gates"], "a proposal must name the checks it still needs"
    return {item.path: item.text for item in agent._models.snapshot(patch_id=answer["patch_id"]).files()}


def output(folder: pathlib.Path, files, entry="main.py"):
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(text.encode())
    done = subprocess.run([sys.executable, "-c", f"import runpy, sys; sys.path.insert(0, {str(folder)!r}); "
                           f"runpy.run_path({str(folder / entry)!r}, run_name='__main__')"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


PROGRAM = {
    "pkg/__init__.py": "from .util import total\nfrom . import util\n__all__ = ['total', 'util']\n",
    "pkg/util.py": '''import functools
def total(items, start=0):
    """total of items"""
    return sum(items) + start
class Box:
    total = 7
    def f(self):
        return total([1]) + self.total
def shadow(total):
    return total + 1
def shadow2():
    total = 5
    return total
def outer():
    def inner():
        return total([4])
    return inner()
é = 'ünïcode'; ß = total([10]) if é else total([11])
comp = [total([i]) for i in range(3)]
lam = lambda total: total * 2
text = f"{total([2])!r:>4} {'total'}"
def deco(f):
    return functools.wraps(f)(lambda *a, **k: f(*a, **k) + 1)
@deco
def total2(x: 'total' = total([3])):
    global counter
    counter = total
    return x
''',
    "main.py": "import pkg.util as u, pkg\nfrom pkg import total as t, util\nfrom pkg.util import total\r\n"
               "print(t([1,2]), u.total([3]), pkg.total([4]), pkg.util.total([5]), total([6], start=1), util.total([7]))\n"
               "print(u.Box().f(), u.Box.total, u.shadow(1), u.shadow2(), u.outer(), u.ß, u.comp, u.lam(3), u.text, u.total2())\n",
}


def test_a_renamed_function_changes_every_use_and_nothing_else(agent, tmp_path):
    renamed = propose(agent, PROGRAM, "rename", symbol="pkg.util.total", new_name="add_up")
    assert output(tmp_path / "new", renamed) == output(tmp_path / "old", PROGRAM)
    assert "def add_up(items" in renamed["pkg/util.py"] and "def shadow(total)" in renamed["pkg/util.py"]
    assert '"""total of items"""' in renamed["pkg/util.py"] and "\r\n" in renamed["main.py"]


def test_removals_leave_what_is_used_in_unusual_ways(agent, tmp_path):
    program = {"main.py": """import json, os.path, sys as system
from typing import TYPE_CHECKING, List
if TYPE_CHECKING:
    from collections import OrderedDict
try:
    import tomllib
except ImportError:
    tomllib = None
import logging.handlers
def _used_by_name():
    return 'by name'
def _dead():
    return _dead_too()
def _dead_too():
    return 1
_table = {'x': '_used_by_name'}
def f(a: 'List[int]') -> 'OrderedDict':
    return globals()[_table['x']]()
if __name__ == '__main__':
    print(f([1]), len(system.argv) > 0, logging.getLogger('x').name)
"""}
    before = output(tmp_path / "old", program)
    imports = propose(agent, program, "remove_unused_imports")
    assert "json" not in imports["main.py"] and "tomllib" in imports["main.py"] and "OrderedDict" in imports["main.py"]
    dead = propose(agent, program, "remove_dead_code")
    assert "_dead" not in dead["main.py"] and "_used_by_name" in dead["main.py"]
    assert output(tmp_path / "imports", imports) == output(tmp_path / "dead", dead) == before


def test_code_that_cannot_be_read_is_reported_and_never_run(agent, tmp_path):
    marker = tmp_path / "ran"
    files = {"deep.py": "x=" + "(" * 5000 + "1" + ")" * 5000, "long.py": "x=" + "+".join(["1"] * 20000), "zero.py": "a\0b",
             "evil.py": f"open({str(marker)!r}, 'w').close()\n"}
    findings = agent.perform_task({"operation": "static_analysis", "files": files})["result"]["findings"]
    assert {item["path"] for item in findings if item["rule_id"] == "SW000"} == {"deep.py", "long.py", "zero.py"}
    assert not marker.exists()
    for path in ("../../etc/passwd.py", "/etc/x.py"):
        with pytest.raises(Exception, match="path must"):
            agent.perform_task({"operation": "summary", "files": {path: "x = 1"}})

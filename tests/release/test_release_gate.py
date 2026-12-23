"""The release gate must be impossible to pass by editing words: every shortcut the checklist forbids is refused."""
from __future__ import annotations

import copy
import datetime as dt

import pytest

from deployment import release_gate as gate

HEAD = "a" * 40
TODAY = dt.date(2026, 12, 23)


@pytest.fixture
def register():
    return copy.deepcopy(gate.load())


def _pass_everything(register):
    for record in register["items"].values():
        record.update(status="PASS", evidence=["README.md"], reviewer="someone else", reviewed_on="2026-12-23", commit=HEAD)


def test_the_committed_register_is_valid_and_complete(register):
    assert gate.check(register) == []
    assert len(gate.PRIORITIES) == 96
    assert sum(priority == "P0" for priority in gate.PRIORITIES.values()) == 56


def test_go_needs_every_item_reviewed_for_this_commit(register):
    everything = range(1, 9)
    assert gate.unresolved(register, everything, HEAD, TODAY)
    _pass_everything(register)
    assert gate.check(register) == []
    assert gate.unresolved(register, everything, HEAD, TODAY) == {}
    assert len(gate.unresolved(register, everything, "b" * 40, TODAY)) == 96, "evidence for another commit is stale"


@pytest.mark.parametrize("change, complaint", [
    ({"status": "PASS"}, "needs"),
    ({"status": "PASS", "evidence": ["no/such/file.py"], "reviewer": "x", "reviewed_on": "2026-12-23", "commit": HEAD}, "does not exist"),
    ({"status": "PASS", "evidence": ["README.md"], "reviewer": "x", "reviewed_on": "2026-12-23", "commit": "abc"}, "40-character"),
    ({"status": "WAIVED", "owner": "x", "reason": "x", "approved_by": "x", "expires": "2027-01-01"}, "cannot be waived"),
    ({"status": "N/A"}, "needs reason"),
    ({"priority": "P1"}, "priority must be P0"),
    ({"status": "DONE"}, "unknown status"),
])
def test_shortcuts_on_a_p0_item_are_refused(register, change, complaint):
    record = register["items"]["07.02"]
    for field in ("reason", "evidence"):
        record.pop(field, None)
    record.update(change)
    assert any("07.02" in problem and complaint in problem for problem in gate.check(register))


def test_a_dropped_item_is_noticed(register):
    del register["items"]["03.05"]
    assert "03.05: missing" in gate.check(register)


def test_a_waiver_stops_counting_when_it_expires(register):
    _pass_everything(register)
    register["items"]["06.02"] = {"title": "t", "priority": "P1", "status": "WAIVED", "owner": "x", "reason": "x", "approved_by": "y",
                                  "expires": dt.date(2027, 1, 1)}
    assert gate.check(register) == []
    assert gate.unresolved(register, (6,), HEAD, TODAY) == {}
    assert gate.unresolved(register, (6,), HEAD, dt.date(2027, 1, 2)) == {"06.02": "waiver has expired"}

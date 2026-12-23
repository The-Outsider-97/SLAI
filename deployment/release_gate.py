"""Release evidence register and go/no-go decision for the pre-release development checklist.

The register is a YAML file with one record per checklist item. Two commands read it::

    python -m deployment.release_gate check   # is the register itself valid? (runs in CI)
    python -m deployment.release_gate gate    # may HEAD be released? exit code 0 = GO, 1 = NO-GO

The rules come from the checklist, so the tool can refuse a release but never grant one by itself:

* every item starts unverified; ``PASS`` needs evidence files, a named reviewer, a date and the exact commit that was reviewed;
* a ``PASS`` for another commit than HEAD is stale and does not count;
* ``WAIVED`` exists for P1 only and needs an owner, a reason, an approval and an expiry that has not passed;
* ``N/A`` needs a rationale;
* a gate is GO only when no applicable P0 is unresolved and every P1 is passed, waived or not applicable.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "deployment" / "release" / "v2.6.yaml"
STATES = ("OPEN", "IN PROGRESS", "PASS", "FAIL", "BLOCKED", "N/A", "WAIVED")
#: Checklist structure: twelve items in each of eight pillars, and the P0 items among them. A register cannot lower a priority.
P0_ITEMS = {
    1: (1, 2, 3, 4, 7, 12), 2: (1, 2, 3, 5, 8), 3: (1, 2, 3, 4, 5, 6, 7, 9, 12), 4: (1, 2, 3, 5, 8, 9, 12), 5: (1, 2, 3, 7, 10, 12),
    6: (1, 5, 10), 7: (1, 2, 3, 4, 5, 6, 7, 8, 10, 12), 8: (1, 2, 3, 4, 5, 7, 8, 9, 11, 12),
}
PRIORITIES = {f"{pillar:02d}.{item:02d}": "P0" if item in p0 else "P1" for pillar, p0 in P0_ITEMS.items() for item in range(1, 13)}
#: Pillars each release gate decides on. G5 is the decision over everything.
GATES = {"G1": (1, 2), "G2": (2, 4, 5), "G3": (3, 7), "G4": (6, 8), "G5": tuple(range(1, 9))}
_SHA = re.compile(r"[0-9a-f]{40}")


def load(path: Path = REGISTER) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), dict):
        raise ValueError(f"{path} is not a release register")
    return data


def _missing(record: Mapping[str, Any], *fields: str) -> list[str]:
    return [field for field in fields if not record.get(field)]


def _date(value: Any) -> Optional[dt.date]:
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError:
        return None


def check(register: Mapping[str, Any], *, root: Path = ROOT) -> list[str]:
    """Return every rule the register breaks. An empty list means it is well formed, not that anything passed."""
    problems = []
    items = register["items"]
    for unknown in sorted(set(items) - set(PRIORITIES)):
        problems.append(f"{unknown}: not an item of the checklist")
    for item_id, priority in PRIORITIES.items():
        record = items.get(item_id)
        if not isinstance(record, Mapping):
            problems.append(f"{item_id}: missing")
            continue
        if record.get("priority") != priority:
            problems.append(f"{item_id}: priority must be {priority}")
        state = record.get("status")
        if state not in STATES:
            problems.append(f"{item_id}: unknown status {state!r}")
        for path in record.get("evidence") or ():
            if not (root / str(path).split("::")[0]).exists():
                problems.append(f"{item_id}: evidence does not exist: {path}")
        needs: list[str] = []
        if state == "PASS":
            needs = _missing(record, "evidence", "reviewer", "reviewed_on", "commit")
            if record.get("commit") and not _SHA.fullmatch(str(record["commit"])):
                problems.append(f"{item_id}: commit must be a full 40-character SHA")
        elif state == "WAIVED":
            needs = _missing(record, "owner", "reason", "approved_by", "expires")
            if priority == "P0":
                problems.append(f"{item_id}: a P0 item cannot be waived")
            if record.get("expires") and _date(record["expires"]) is None:
                problems.append(f"{item_id}: expires must be a date")
        elif state in ("N/A", "FAIL", "BLOCKED"):
            needs = _missing(record, "reason")
        if needs:
            problems.append(f"{item_id}: {state} needs {', '.join(needs)}")
    return problems


def unresolved(register: Mapping[str, Any], pillars: Sequence[int], head: str, today: dt.date) -> dict[str, str]:
    """Items of ``pillars`` that stop a release of ``head``, with the reason."""
    blocking = {}
    for item_id in PRIORITIES:
        if int(item_id[:2]) not in pillars:
            continue
        record = register["items"][item_id]
        state = record["status"]
        if state == "PASS":
            if str(record.get("commit")) != head:
                blocking[item_id] = f"evidence is for {str(record.get('commit'))[:8]}, not for {head[:8]}"
        elif state == "WAIVED":
            expires = _date(record.get("expires"))
            if expires is None or expires < today:
                blocking[item_id] = "waiver has expired"
        elif state != "N/A":
            blocking[item_id] = state
    return blocking


def head_commit(root: Path = ROOT) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check", "gate"))
    parser.add_argument("--register", type=Path, default=REGISTER)
    args = parser.parse_args(argv)
    register = load(args.register)
    problems = check(register)
    if problems:
        print("The register is not valid:", *problems, sep="\n  ")
        return 2
    states = Counter(record["status"] for record in register["items"].values())
    print("Register valid.", ", ".join(f"{states[state]} {state}" for state in STATES if states[state]))
    if args.command == "check":
        return 0
    head, today, decision = head_commit(), dt.date.today(), 0
    for gate, pillars in GATES.items():
        blocking = unresolved(register, pillars, head, today)
        p0 = sum(PRIORITIES[item] == "P0" for item in blocking)
        print(f"{gate}: {'GO' if not blocking else 'NO-GO'}" + (f" - {p0} P0 and {len(blocking) - p0} P1 unresolved" if blocking else ""))
        if blocking:
            decision = 1
            if gate == "G5":
                for item_id, reason in blocking.items():
                    print(f"  {item_id} {PRIORITIES[item_id]} {register['items'][item_id]['title']}: {reason}")
    return decision


if __name__ == "__main__":
    sys.exit(main())

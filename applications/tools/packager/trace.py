"""Record which SLAI files an application uses, by running every feature that reaches into SLAI and noting what Python loaded and read.

Python files that were only *read* and never imported are not listed: SLAI's governance step, for one, reads the source of every agent in the
factory to list its actions and treats a missing file as "not resolved", so agents the application does not run are not shipped for it.

A file that is loaded only in a situation the exercise does not reach is not recorded: add the situation to ``packaging/exercise.py``.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import time
from pathlib import Path

from .core import RECORD, SLAI, SLAI_TOPS, TOOLS, App, local_imports

DATA_SUFFIXES = (".yaml", ".yml", ".json", ".txt", ".csv", ".j2", ".sql", ".pt", ".pth", ".sqlite3", ".db")
WRITE_MODES = set("wax+")
O_WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def load_exercise(app: App):
    spec = importlib.util.spec_from_file_location(f"{app.slug}_exercise", app.folder / "packaging" / "exercise.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)                           # type: ignore[union-attr]
    return module


def run(app: App, phone: bool) -> tuple[list[str], int]:
    """(files used, number of Python files that were only read as text)."""
    opened: set[str] = set()

    def watch(event: str, args: tuple) -> None:
        try:
            if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
                mode, flags = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else None)
                if (isinstance(mode, str) and WRITE_MODES & set(mode)) or (mode is None and isinstance(flags, int) and flags & O_WRITE):
                    return
                opened.add(os.path.abspath(os.fsdecode(args[0])))
        except Exception:                                      # noqa: BLE001 - an audit hook must never raise
            pass

    sys.addaudithook(watch)
    sys.dont_write_bytecode = True
    if not app.mount:
        sys.path.insert(0, str(app.folder))
    drive = load_exercise(app)
    before = os.getcwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        work = Path(folder).resolve()
        os.chdir(work)                                          # the agents write their files relative to the current folder
        (work / RECORD).write_bytes(app.record(phone))
        os.environ["SLAI_PACKAGED_APP"] = str(work / RECORD)     # the application behaves as it will in the package: only the agents it carries
        try:
            port, token, close = drive.serve(work, SLAI, phone)
            try:
                drive.exercise(port, token, work, phone)
            finally:
                close()
                time.sleep(0.5)
        finally:
            os.chdir(before)

    own = {app.source(path).resolve() for path in (*app.own_code(False), *app.own_code(True))}
    used = {os.path.abspath(f) for f in (getattr(m, "__file__", None) for m in list(sys.modules.values())) if f}
    found: set[str] = set()
    only_read = 0
    for name in used | opened:
        path = Path(name)
        if not path.is_file() or path.resolve() in own:
            continue
        try:
            rel = path.resolve().relative_to(SLAI).as_posix()
        except ValueError:
            continue
        if rel.startswith(("applications/tools/packager/", "applications/tools/package_app.py")):
            continue
        wanted = rel.split("/")[0] in SLAI_TOPS or rel.startswith((TOOLS, *app.source_from))
        if not wanted or not (rel.endswith(".py") or rel.endswith(DATA_SUFFIXES)):
            continue
        if rel.endswith(".py") and name not in used:
            only_read += 1
            continue
        found.add(rel)
    return closure(app, found), only_read


def closure(app: App, found: set[str]) -> list[str]:
    """Add the parent packages Python needs and the files the shared start-up files import when they load."""
    always = {p.relative_to(SLAI).as_posix() for pattern in app.always for p in SLAI.glob(pattern)
              if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", *DATA_SUFFIXES)}
    have = found | always
    queue = [p for p in {*app.shared, *always} if p.endswith(".py")]
    while queue:
        path = queue.pop()
        for name in local_imports(app, path, (SLAI / path).read_text(encoding="utf-8-sig"), loading_only=True):
            if any(name == skip or name.startswith(skip + ".") for skip in app.never_reached):
                continue
            parts = name.split(".")
            for n in range(1, len(parts) + 1):
                stem = "/".join(parts[:n])
                candidate = f"{stem}.py" if (SLAI / f"{stem}.py").is_file() else f"{stem}/__init__.py" if (SLAI / stem / "__init__.py").is_file() else None
                if candidate and candidate not in have and candidate not in app.shared:
                    have.add(candidate)
                    queue.append(candidate)
    for path in [p for p in have if p.endswith(".py")]:
        for parent in Path(path).parents:
            init = f"{parent.as_posix()}/__init__.py"
            if parent != Path(".") and (SLAI / init).is_file():
                have.add(init)
    return sorted(have - set(app.shared))


def write(app: App, phone: bool, check: bool = False) -> int:
    path = app.list_path(phone)
    old = {line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")} if path.is_file() else set()
    found, only_read = run(app, phone)
    for sign, rows in (("+", sorted(set(found) - old)), ("-", sorted(old - set(found)))):
        for row in rows if old else []:
            print(sign, row)
    print(f"{len(found)} SLAI files used; {only_read} more were only read as text (governance lists every agent's actions) and are not packaged.")
    if check:
        return 1 if set(found) - old else 0
    path.write_text(f"# SLAI files {app.title} loads{' on a phone' if phone else ''}. Written by package_app.py trace: run it again rather than editing this list.\n"
                    + "".join(f"{row}\n" for row in found), encoding="utf-8", newline="\n")
    print(f"Wrote {path}")
    return 0

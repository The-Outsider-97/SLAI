"""What an application needs to run as an installed desktop program (a Tauri window around the local server), shared by every application.

The desktop program is two small pieces and the application itself:

* a **launcher** (a tiny frozen Python program, see ``build/freeze_launcher.py``) that finds the SLAI checkout the installer was built from and starts the
  application *inside that checkout's own Python environment* (``venv``), so the real SLAI agents are the ones that run;
* the **window** (Tauri, per application, in ``src-tauri``) that starts the launcher, waits for one machine-readable line and then shows the page;
* the application's server, started with ``--ready-line``, ``--port-fallback`` and ``--exit-on-stdin-close``.

There is no quiet fallback to a SLAI-less program. When the SLAI environment cannot be used the launcher says exactly what is missing, as a
``<SLUG>_ERROR`` line the window shows, and stops.

The protocol, per application ``slug`` (for example ``shadow_sovereignty``):

    SHADOW_SOVEREIGNTY_READY {"port": 47871, "token": "...", "url": "http://127.0.0.1:47871/?token=...", "version": "2.0.0"}
    SHADOW_SOVEREIGNTY_ERROR <one line saying what is wrong and what to do>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

NOTE = "slai_root.txt"                    # written beside the launcher by the installer build: where the SLAI checkout is
CREATE_NO_WINDOW = 0x08000000


def prefix(slug: str) -> str:
    """``shadow_sovereignty`` → ``SHADOW_SOVEREIGNTY``: the start of the protocol lines."""
    return slug.upper().replace("-", "_")


def engine_name(slug: str) -> str:
    """The launcher program's name (without ``.exe``): ``shadow_sovereignty`` → ``shadow-sovereignty-engine``."""
    return slug.replace("_", "-") + "-engine"


def announce_ready(slug: str, *, port: int, token: str, url: str, version: str) -> None:
    print(f"{prefix(slug)}_READY " + json.dumps({"port": port, "token": token, "url": url, "version": version}), flush=True)


def announce_error(slug: str, message: str) -> None:
    """One line on stdout for the window to show (the line breaks of a longer message are folded into spaces)."""
    print(f"{prefix(slug)}_ERROR " + " ".join(message.split()), flush=True)


# ---------------------------------------------------------------------------------------------------------------------- ending with the window
def _windows_ancestors(launchers: Sequence[str], limit: int = 4) -> list[int]:
    """Process ids above this one, nearest first, up to and including the first whose program name is not one of ``launchers`` (that one is the window)."""
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    snap = k.CreateToolhelp32Snapshot(2, 0)
    if not snap or snap == wintypes.HANDLE(-1).value:
        return []
    table: dict[int, tuple[int, str]] = {}
    try:
        e = Entry()
        e.dwSize = ctypes.sizeof(Entry)
        ok = k.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            table[int(e.th32ProcessID)] = (int(e.th32ParentProcessID), str(e.szExeFile).lower())
            ok = k.Process32NextW(snap, ctypes.byref(e))
    finally:
        k.CloseHandle(snap)
    out: list[int] = []
    pid = os.getpid()
    while len(out) < limit and pid in table:
        parent = table[pid][0]
        if parent in (0, pid) or parent not in table or parent in out:
            break
        out.append(parent)
        if not table[parent][1].startswith(tuple(launchers)):
            break                                           # that is the window itself; do not go on to the desktop shell
        pid = parent
    return out


def _windows_wait_any(pids: list[int]) -> None:
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.WaitForMultipleObjects.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE), wintypes.BOOL, wintypes.DWORD]
    k.WaitForMultipleObjects.restype = wintypes.DWORD
    handles = [h for h in (k.OpenProcess(0x00100000, False, p) for p in pids) if h]          # SYNCHRONIZE
    if not handles:
        raise OSError("no parent process could be opened")
    arr = (wintypes.HANDLE * len(handles))(*handles)
    while True:
        if k.WaitForMultipleObjects(len(handles), arr, False, 0xFFFFFFFF) != 0x102:          # anything but a timeout: a process ended (or the wait failed)
            return


def watch_parent(on_gone: Callable[[], None], *, title: str, slug: str | None = None, launchers: Sequence[str] = ("python",),
                 poll_seconds: float = 0.5) -> threading.Thread:
    """Call ``on_gone`` once when the process that started this one has ended. On Windows that is the window above the chain of launchers: Python's own
    stub, the application's launcher (``engine_name(slug)``) and anything else named in ``launchers``.

    It watches *processes*, never standard input: while one thread blocks reading a pipe on Windows, every child that inherits it hangs while starting,
    and the agents start such children."""
    def run() -> None:
        try:
            if os.name == "nt":
                pids = _windows_ancestors((*launchers, engine_name(slug)) if slug else launchers)
                if not pids:
                    print(f"{title}: could not find the window's process; the program will not stop on its own.", file=sys.stderr, flush=True)
                    return
                _windows_wait_any(pids)
            else:
                parent = os.getppid()
                while os.getppid() == parent:
                    time.sleep(poll_seconds)
        except Exception as exc:  # noqa: BLE001 - never take the program down because the watch failed
            print(f"{title}: the parent watch failed ({type(exc).__name__}: {exc}); the program will not stop on its own.", file=sys.stderr, flush=True)
            return
        on_gone()
    t = threading.Thread(target=run, name="parent-watch", daemon=True)
    t.start()
    return t


# ---------------------------------------------------------------------------------------------------------------------- running inside SLAI's environment
class LinkedError(Exception):
    """The SLAI environment cannot run the application; the message says what to do."""


@dataclass(frozen=True)
class Linked:
    """One application as the launcher sees it."""

    slug: str                        # "shadow_sovereignty"
    title: str                       # "Shadow Sovereignty"
    module: str                      # "applications.shadow_sovereignty": run as ``python -m <module>`` from the SLAI folder
    needs: str                       # what its Python must import for the application to start, e.g. "numpy, PIL, yaml"
    requirements: str                # the requirements file to point at, relative to the SLAI folder
    build_script: str = "build-windows.cmd"

    @property
    def folder(self) -> str:
        return self.module.split(".", 1)[1].replace(".", "/")


def is_slai_root(path: Path) -> bool:
    return (path / "src" / "utils" / "sldc.py").is_file()


def baked_root(base: Path | None = None, env: Mapping[str, str] | None = None) -> Path | None:
    """The SLAI checkout the installer was built from (or ``SLAI_ROOT``), if it still exists."""
    env = os.environ if env is None else env
    base = base or Path(sys.executable).resolve().parent
    candidates: list[str] = []
    if env.get("SLAI_ROOT"):
        candidates.append(env["SLAI_ROOT"])
    try:
        if (base / NOTE).is_file():
            candidates.append((base / NOTE).read_text(encoding="utf-8").strip())
    except OSError:
        pass
    for c in candidates:
        try:
            p = Path(c).expanduser()
            if c and is_slai_root(p):
                return p.resolve()
        except OSError:
            continue
    return None


def venv_python(root: Path) -> Path | None:
    windows = ("venv/Scripts/python.exe", ".venv/Scripts/python.exe")
    posix = ("venv/bin/python", ".venv/bin/python")
    for rel in (windows + posix) if os.name == "nt" else (posix + windows):          # this system's own layout first
        if (root / rel).is_file():
            return root / rel
    return None


def find_linked(app: Linked, base: Path | None = None, env: Mapping[str, str] | None = None) -> tuple[Path, Path]:
    """``(python, slai_root)`` for running ``app`` in the SLAI checkout's own environment. Raises :class:`LinkedError` saying what to fix."""
    env = os.environ if env is None else env
    root = baked_root(base, env)
    if root is None:
        raise LinkedError(f"{app.title} could not find your SLAI folder. It was installed from a SLAI checkout that is no longer there (or has moved). "
                          f"Rebuild the installer from the SLAI folder ({app.build_script}), or set the SLAI_ROOT environment variable to the SLAI folder.")
    if not (root / "applications" / app.folder / "__main__.py").is_file():
        raise LinkedError(f"{app.title}'s code was not found in {root / 'applications' / app.folder}. Rebuild the installer from the SLAI folder.")
    py = venv_python(root)
    if py is None:
        raise LinkedError(f"SLAI's Python environment (a 'venv' folder) was not found in {root}. {app.title} runs inside it so that the real SLAI agents work.")
    try:
        done = subprocess.run([str(py), "-c", f"import {app.needs}"], cwd=str(root), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90,
                              creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
    except (OSError, subprocess.SubprocessError) as exc:
        raise LinkedError(f"SLAI's Python ({py}) could not be started: {exc}") from exc
    if done.returncode != 0:
        last = (done.stderr or "").strip().splitlines()[-1:] or ["unknown error"]
        raise LinkedError(f"SLAI's Python environment is missing a package {app.title} needs ({last[0]}). In the SLAI folder run: "
                          f"venv\\Scripts\\python -m pip install -r {app.requirements}")
    return py, root


def log_path(app: Linked, env: Mapping[str, str] | None = None) -> Path:
    """Where what the program prints on stderr is kept, for the person to open."""
    env = os.environ if env is None else env
    if os.name == "nt":
        return Path(env.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "SLAI" / app.title / "engine.log"
    return Path(env.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "slai" / app.slug / "engine.log"


def run_linked(app: Linked, argv: Sequence[str], base: Path | None = None, env: Mapping[str, str] | None = None) -> int:
    """Start ``app`` in the SLAI environment and wait for it; returns its exit code. Its ``<SLUG>_READY`` and ``<SLUG>_ERROR`` lines are passed on, so the
    window that started us sees them. Raises :class:`LinkedError` when the environment cannot be used or the program died without saying why."""
    py, root = find_linked(app, base, env)
    try:
        log_file = log_path(app, env)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if log_file.exists() and log_file.stat().st_size > 1_000_000:
            log_file.replace(log_file.with_suffix(".old"))
        err: object = open(log_file, "a", encoding="utf-8", errors="replace")
    except OSError:
        err = subprocess.DEVNULL
    child_env = dict(os.environ if env is None else env)
    child_env.update(SLAI_ROOT=str(root), PYTHONUNBUFFERED="1", PYTHONUTF8="1",
                     PYTHONPATH=os.pathsep.join(p for p in (str(root), child_env.get("PYTHONPATH", "")) if p))
    try:
        proc = _start(py, root, app, argv, child_env, err)
    except OSError as exc:
        _close(err)
        raise LinkedError(f"SLAI's Python ({py}) could not be started: {exc}") from exc
    try:
        return _relay(proc, app, py, env)
    finally:
        _close(err)


def _close(handle: object) -> None:
    if hasattr(handle, "close"):
        handle.close()                                       # type: ignore[union-attr]


def _start(py: Path, root: Path, app: Linked, argv: Sequence[str], child_env: dict[str, str], err: object) -> "subprocess.Popen[str]":
    return subprocess.Popen([str(py), "-m", app.module, *argv], cwd=str(root), env=child_env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err,  # type: ignore[arg-type]
                            text=True, encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)


def _relay(proc: "subprocess.Popen[str]", app: Linked, py: Path, env: Mapping[str, str] | None) -> int:
    spoke = False
    assert proc.stdout is not None
    ready, error = f"{prefix(app.slug)}_READY", f"{prefix(app.slug)}_ERROR"
    with proc:
        for line in proc.stdout:
            spoke = spoke or line.startswith(ready) or line.startswith(error)
            sys.stdout.write(line)
            sys.stdout.flush()
        code = proc.wait()
    if not spoke and code != 0:
        raise LinkedError(f"{app.title} stopped while starting in the SLAI environment ({py}, exit code {code}). Details: {log_path(app, env)}")
    return code

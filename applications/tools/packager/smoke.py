"""Use the finished package the way the window does: does it really contain everything the application needs?

Runs outside the SLAI folder with a temporary data folder, without SLAI_ROOT or PYTHONPATH, then checks that nothing was written into the program's
own folder and that no Python package slipped in that the package should not have. For the phone it uses only the phone's Python packages; Android
itself (the window, Gradle, Chaquopy) can only be tested by building the app.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .build import NEVER, executable
from .core import App, PackagingError
from .page import check_page
from .stage import stage
from .trace import load_exercise

PHONE_START = """
import json, sys
sys.path.insert(0, sys.argv[1])
import slai_boot
print("URL " + slai_boot.start(sys.argv[2], sys.argv[3], "smoke-" + "t" * 40, 0), flush=True)
sys.stdin.read()
tops = {n.split(".")[0] for n in sys.modules}
outside = sorted(n for n, m in list(sys.modules.items()) if n.split(".")[0] in ("src", "applications", "logs", "checkpointing", "modules")
                 and getattr(m, "__file__", None) and not m.__file__.startswith(sys.argv[2]))
print("END " + json.dumps({"tops": sorted(tops), "outside": outside}), flush=True)
"""


def snapshot(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if "__pycache__" not in p.parts}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def clean_env(work: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("SLAI_ROOT", "PYTHONPATH", "PYTHONHOME")}
    env.update(LOCALAPPDATA=str(work / "local"), XDG_DATA_HOME=str(work / "local"))
    return env


def ok(message: str) -> None:
    print(f"  ok  {message}", flush=True)


def desktop(app: App, folder: Path) -> None:
    exe = executable(app, folder)
    if not exe.is_file():
        raise PackagingError(f"No engine at {exe}. Run: package_app.py build")
    before = snapshot(folder)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp).resolve()
        data = work / "data"
        args = [str(exe), "--no-browser", "--ready-line", "--exit-on-stdin-close", "--port-fallback", "--port", str(free_port()), "--data-dir", str(data),
                *(a.replace("{work}", str(work)) for a in app.smoke_args)]
        proc = subprocess.Popen(args, cwd=work, env=clean_env(work), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                encoding="utf-8", errors="replace")
        lines: "queue.Queue[str | None]" = queue.Queue()

        def pump() -> None:
            for line in proc.stdout:                                      # type: ignore[union-attr]
                lines.put(line)
            lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        try:
            started = time.monotonic()
            while True:
                line = lines.get(timeout=120)
                if line is None or line.startswith(f"{app.prefix}_ERROR"):
                    raise PackagingError(f"the engine did not start: {line or 'it stopped'}")
                if line.startswith(f"{app.prefix}_READY "):
                    url = urlsplit(json.loads(line.split(" ", 1)[1])["url"])
                    break
            ok(f"the engine is ready after {time.monotonic() - started:.1f} s")
            ok(check_page(url.port, parse_qs(url.query)["token"][0]))
            load_exercise(app).exercise(url.port, parse_qs(url.query)["token"][0], work, False)
            if not (data / "engine.log").is_file():
                raise PackagingError("the engine kept no log in the data folder")
            proc.stdin.close()                                            # type: ignore[union-attr]
        except Exception as exc:
            log = data / "engine.log"
            tail = log.read_text(encoding="utf-8", errors="replace")[-5000:] if log.is_file() else ""
            raise PackagingError(f"{type(exc).__name__}: {exc}\n--- engine.log ---\n{tail}") from exc
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        written = snapshot(folder) - before
        if written:
            raise PackagingError(f"the engine wrote into its own folder: {sorted(written)[:8]}")
        ok("nothing was written into the program's own folder")


def phone(app: App) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp).resolve()
        ok(f"{stage(app, work / 'assets')} files packed for the phone")
        root, boot = work / "app", work / "boot"
        with zipfile.ZipFile(work / "assets" / "app.zip") as archive:
            archive.extractall(root)
        boot.mkdir()
        shutil.copy(Path(__file__).with_name("entry.py"), boot / "slai_boot.py")
        before = snapshot(root)
        log_path = work / "app.log"                          # a pipe nobody reads fills up and then the app stops mid-request
        with open(log_path, "wb") as log:
            proc = subprocess.Popen([sys.executable, "-I", "-B", "-X", "utf8", "-c", PHONE_START, str(boot), str(root), str(work / "data")], cwd=work,
                                    env=clean_env(work), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", errors="replace")
            try:
                url = next((line[4:].strip() for line in proc.stdout if line.startswith("URL ")), "")     # type: ignore[union-attr]
                if not url:
                    raise PackagingError("it did not start")
                ok("it starts from the unpacked files")
                parts = urlsplit(url)
                ok(check_page(parts.port, parse_qs(parts.query)["token"][0]))
                load_exercise(app).exercise(parts.port, parse_qs(parts.query)["token"][0], work, True)
                out, _ = proc.communicate("", timeout=60)
                end = json.loads(next(line[4:] for line in out.splitlines() if line.startswith("END ")))
                heavy = sorted(set(end["tops"]) & set(NEVER))
                if heavy or end["outside"]:
                    raise PackagingError(f"desktop packages loaded: {heavy}; modules from outside the app: {end['outside'][:5]}")
                ok("only the phone's packages and the packed files were used")
            except Exception as exc:
                log.flush()
                tail = log_path.read_bytes()[-6000:].decode("utf-8", "replace")
                raise PackagingError(f"{type(exc).__name__}: {exc}\n--- the app's own output ---\n{tail}") from exc
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        written = snapshot(root) - before
        if written:
            raise PackagingError(f"the app wrote into its unpacked files: {sorted(written)[:8]}")
        ok("nothing was written into the app's own files")

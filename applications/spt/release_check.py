"""One command for the release gates: ``python -m applications.spt.release_check`` (``--quick`` leaves out the browser suites).

It runs what the documentation says a release needs and reports what actually happened, including skipped tests, and exits
with 1 if any gate failed. Nothing here is a substitute for running the suites on the platforms that matter: the report says
which platform and which zlib built it, so a green result from one machine is not read as a green result for every machine.

Gates, in order:
  1. environment: revisions, platform, Python, zlib, Node, TypeScript, Chromium (recorded, not judged)
  2. types: ``tsc --noEmit`` for SPT
  3. build: the committed ``dist/`` equals a fresh compile of the sources (not just a matching source record)
  4. python: format, application, shared-server and browser tests (``-rs`` so skips are listed with their reasons)
  5. node: the Node browser suite (unless --quick)
"""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent.parent
PYTEST = [
    "tests/presentation_formats", "applications/spt/tests", "applications/tools/tests/test_server.py",
]
IGNORED_NOISE = re.compile(r"accounts\.google\.com|agent-proxy|If a host that you know|Allowed domains are set|Use the Read tool")


def run(command, *, cwd=ROOT, env=None, timeout=1800):
    started = time.time()
    done = subprocess.run(command, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True, timeout=timeout)
    text = "\n".join(line for line in (done.stdout + done.stderr).splitlines() if not IGNORED_NOISE.search(line))
    return done.returncode, text, round(time.time() - started, 1)


def tool(*names):
    return next((found for found in (shutil.which(n) for n in names) if found), None)


def environment():
    def version(command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    npx = tool("npx", "npx.cmd")
    return {
        "platform": platform.platform(), "python": platform.python_version(), "zlib": f"{zlib.ZLIB_VERSION} (runtime {zlib.ZLIB_RUNTIME_VERSION})",
        "node": version(["node", "--version"]), "typescript": version([npx, "tsc", "--version"]) if npx else None,
        "git_head": version(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_changed_files": len((version(["git", "-C", str(ROOT), "status", "--short"]) or "").splitlines()),
    }


def gate_types():
    npx = tool("npx", "npx.cmd")
    if not npx:
        return "skipped", "npx is not installed"
    code, text, seconds = run([npx, "tsc", "-p", "tsconfig.json", "--noEmit"], cwd=APP)
    return ("passed" if code == 0 else "failed"), text.strip() or f"no type errors ({seconds} s)"


def gate_build():
    """The compiled client in dist/ must be exactly what the sources compile to now."""
    npx = tool("npx", "npx.cmd")
    if not npx:
        return "skipped", "npx is not installed"
    with tempfile.TemporaryDirectory() as out:
        code, text, _ = run([npx, "tsc", "-p", "tsconfig.build.json", "--outDir", out], cwd=APP)
        if code:
            return "failed", text.strip()
        stale = []
        for built in sorted(Path(out).rglob("*.js")):
            shipped = APP / "dist" / "js" / built.relative_to(out)
            if not shipped.is_file():
                stale.append(f"missing {shipped.relative_to(APP).as_posix()}")
            elif not filecmp.cmp(built, shipped, shallow=False) and built.read_bytes().replace(b"\r\n", b"\n") != shipped.read_bytes().replace(b"\r\n", b"\n"):
                stale.append(f"differs {shipped.relative_to(APP).as_posix()}")
        extra = [p.relative_to(APP).as_posix() for p in (APP / "dist" / "js").rglob("*.js") if not (Path(out) / p.relative_to(APP / "dist" / "js")).is_file()]
        stale += [f"not produced by the sources: {p}" for p in extra]
    sys.path.insert(0, str(ROOT))
    from applications.tools import startup
    changed = startup.client_changes(APP, APP / "dist")
    problems = stale + ([f"source changed since the build record: {c}" for c in changed] if changed else (["dist/build.json is missing"] if changed is None else []))
    for name in ("index.html", "present.html", "styles.css"):
        if (APP / "src" / "client" / name).read_bytes().replace(b"\r\n", b"\n") != (APP / "dist" / name).read_bytes().replace(b"\r\n", b"\n"):
            problems.append(f"differs dist/{name}")
    return ("failed" if problems else "passed"), "\n".join(problems[:20]) or "dist/ matches a fresh compile of the sources"


def gate_python(quick):
    args = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", os.devnull, "--rootdir=tests/presentation_formats",
            "--confcutdir=tests/presentation_formats", "-rs", *PYTEST]
    if quick:
        args += ["-k", "not browser and not Browser"]
    code, text, seconds = run(args, env={"PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests" / "presentation_formats")])})
    summary = next((line for line in reversed(text.splitlines()) if re.search(r"\d+ (passed|failed)", line)), "no summary line")
    skips = [line for line in text.splitlines() if line.startswith("SKIPPED")]
    detail = f"{summary} ({seconds} s)" + ("\n" + "\n".join(skips) if skips else "")
    failures = [line for line in text.splitlines() if line.startswith("FAILED")]
    return ("passed" if code == 0 else "failed"), detail + ("\n" + "\n".join(failures) if failures else "")


def gate_node():
    code, text, seconds = run([sys.executable, "applications/spt/tests/browser.py"], env={"PYTHONPATH": str(ROOT)})
    return ("passed" if code == 0 else "failed"), "\n".join(text.splitlines()[-6:]) + f"\n({seconds} s)"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="leave out the browser suites")
    parser.add_argument("--json", metavar="FILE", help="also write the report as JSON")
    args = parser.parse_args(argv)
    report = {"environment": environment(), "gates": []}
    gates = [("types", gate_types), ("build", gate_build), ("python", lambda: gate_python(args.quick))]
    if not args.quick:
        gates.append(("node", gate_node))
    print(json.dumps(report["environment"], indent=2))
    for name, gate in gates:
        status, detail = gate()
        report["gates"].append({"gate": name, "status": status, "detail": detail})
        print(f"\n[{status.upper():7}] {name}\n{detail}")
    failed = [g["gate"] for g in report["gates"] if g["status"] == "failed"]
    print("\n" + (f"NOT READY: {', '.join(failed)} failed." if failed else "All gates that ran passed.") + (" Browser suites were left out (--quick)." if args.quick else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""Starting an SLAI application: the environment check behind ``--check``, the client build behind ``--build`` / ``--dev``, and the comparison
of a built client with the sources it was built from.

One implementation for every application. What it never does is change the interpreter: the application runs on the Python that started it.
If that Python is outside the range SLAI declares, or lacks a package, the check says so and names the command that fixes it; it does not look
for another Python, create a virtual environment or install anything. Every finding reports what was *observed* (a version read from the
installed distribution, an import that was really attempted), not what a requirements file says should be there.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Literal, Sequence

from .agents import AgentHub
from .errors import StartupError

Status = Literal["ok", "warn", "error"]
BUILD_RECORD = "build.json"
Requirement = tuple[str, str, str, str]          # (distribution, import name, minimum version, why the application needs it)


@dataclass(frozen=True)
class Finding:
    name: str
    status: Status
    detail: str
    fix: str = ""


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text)[:3])


def declared_python(root: Path | None) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """``(minimum, exclusive maximum)`` from ``requires-python`` in the SLAI checkout's ``pyproject.toml``, when it states both."""
    if root is None or not (root / "pyproject.toml").is_file():
        return None
    found = re.search(r'requires-python\s*=\s*"([^"]+)"', (root / "pyproject.toml").read_text(encoding="utf-8"))
    if not found:
        return None
    low, high = re.search(r">=\s*([\d.]+)", found.group(1)), re.search(r"<\s*([\d.]+)", found.group(1))
    return (_version_tuple(low.group(1)), _version_tuple(high.group(1))) if low and high else None


def check_python(root: Path | None, title: str, version: tuple[int, ...] | None = None) -> Finding:
    v = version or tuple(sys.version_info[:3])
    here = ".".join(map(str, v))
    declared = declared_python(root)
    if declared is None:
        good = v >= (3, 10)
        return Finding("Python", "ok" if good else "error", f"{here} ({sys.executable}); SLAI declares no range here, {title} needs 3.10 or newer",
                       "" if good else f"Start {title} with Python 3.10 or newer.")
    low, high = declared
    span = f">={'.'.join(map(str, low))},<{'.'.join(map(str, high))}"
    if v[: len(low)] < low:
        return Finding("Python", "error", f"{here} ({sys.executable}) is older than SLAI's {span}",
                       f"Run {title} with the SLAI environment's Python instead of {sys.executable}.")
    if v[: len(high)] >= high:
        return Finding("Python", "warn", f"{here} ({sys.executable}) is newer than SLAI's declared {span}; SLAI's own packages were not qualified on it",
                       "Use the SLAI environment's Python if anything misbehaves.")
    return Finding("Python", "ok", f"{here} ({sys.executable}), inside SLAI's {span}")


def check_environment_marker(root: Path | None, title: str) -> Finding:
    """Whether the interpreter is a virtual environment, and where SLAI's own is. Reported, never acted on."""
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    own = [root / name for name in ("venv", ".venv") if root and (root / name).is_dir()] if root else []
    if in_venv:
        inside = bool(own) and any(Path(sys.prefix).resolve() == p.resolve() for p in own)
        return Finding("Environment", "ok", f"virtual environment {sys.prefix}" + (" (SLAI's own)" if inside else ""))
    if own:
        scripts = "Scripts" if sys.platform == "win32" else "bin"
        return Finding("Environment", "warn", f"not running in a virtual environment, but SLAI has one at {own[0]}",
                       f"Activate it first ({own[0] / scripts / 'activate'}), then start {title} again.")
    return Finding("Environment", "ok", f"{sys.prefix} (no virtual environment; SLAI has none in {root or 'an unknown place'})")


def installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_dependency(requirement: Requirement, title: str, *, required: bool, requirements_file: Path | None = None,
                     installed: Callable[[str], str | None] = installed_version, importable: Callable[[str], bool] | None = None) -> Finding:
    distribution, module, minimum, why = requirement
    can_import = importable or (lambda name: importlib.util.find_spec(name) is not None)
    version = installed(distribution)
    install = f"{Path(sys.executable).name} -m pip install " + (f"-r {requirements_file}" if requirements_file else f"\"{distribution}>={minimum}\"")
    if version is None or not can_import(module):
        return Finding(distribution, "error" if required else "warn", f"not installed; needed for {why}",
                       install if required else f"{install}   (without it {title} still starts; {why} is unavailable)")
    if _version_tuple(version) < _version_tuple(minimum):
        return Finding(distribution, "error" if required else "warn", f"{version} is older than the {minimum} {title} was tested from; needed for {why}",
                       f"{Path(sys.executable).name} -m pip install --upgrade \"{distribution}>={minimum}\"")
    return Finding(distribution, "ok", f"{version}")


def check_slai(root: Path | None, title: str, *, required: bool = False) -> Finding:
    if root is None:
        return Finding("SLAI checkout", "error" if required else "warn", f"not found, so the SLAI agents and the shared assets are unavailable",
                       f"Start from the SLAI root (`python -m applications.<app>`) or pass --slai-root. {title} does not run without SLAI." if required
                       else "Start from the SLAI root or pass --slai-root.")
    return Finding("SLAI checkout", "ok", str(root))


def check_agents(hub: AgentHub, keys: Iterable[str], *, required: Iterable[str] = ()) -> list[Finding]:
    """Each named agent is imported, not assumed. An agent in ``required`` that does not import is an error; any other is a warning."""
    must, out = set(required), []
    for key in keys:
        spec, loaded = hub.specs[key], hub.load(key) is not None
        status: Status = "ok" if loaded else ("error" if key in must else "warn")
        out.append(Finding(f"Agent: {spec.label}", status, "imports" if loaded else (hub.reason(key) or "does not import"),
                           "" if loaded else ("This application does not run without it; there is no substitute." if key in must
                                              else "The features that use it report why they are unavailable.")))
    return out


# ------------------------------------------------------------------------------------------------------------- the built client
def input_files(app_dir: Path) -> list[Path]:
    """Every file the client build reads: the application's ``src``, the shared UI kit's ``src`` and the two TypeScript configurations."""
    tools = app_dir.parent / "tools"
    files: list[Path] = []
    for place in (app_dir / "src", tools / "web" / "src"):
        if place.is_dir():
            files += [f for f in place.rglob("*") if f.is_file() and "node_modules" not in f.parts]
    if app_dir.name == "spt" and (tools / "web" / "shell").is_dir():
        files += [f for f in (tools / "web" / "shell").rglob("*") if f.is_file() and "node_modules" not in f.parts]
    files += [f for f in (app_dir / "tsconfig.build.json", tools / "tsconfig.json") if f.is_file()]
    return sorted(files, key=lambda f: f.relative_to(app_dir.parent).as_posix())


def client_inputs(app_dir: Path) -> dict[str, str]:
    """Path (relative to ``applications/``, with ``/``) -> SHA-256 of its bytes. ``build/record-build.mjs`` writes the same map to ``dist/build.json``;
    comparing by content means file times (clock differences, unpacked archives) cannot make a fresh build look stale."""
    return {f.relative_to(app_dir.parent).as_posix(): hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in input_files(app_dir)}


def client_changes(app_dir: Path, client_dir: Path) -> list[str] | None:
    """The source files whose content differs from what the build was made from; ``None`` when the build has no record."""
    try:
        built = json.loads((client_dir / BUILD_RECORD).read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError):
        return None
    now = client_inputs(app_dir)
    return sorted({k for k in now if built.get(k) != now[k]} | {k for k in built if k not in now})


def client_missing_outputs(app_dir: Path, client_dir: Path) -> list[str]:
    """Compiled modules that should exist in ``dist/js`` for the sources there are (a build that stopped half way)."""
    out = []
    for place, target in ((app_dir / "src" / "client", client_dir / "js" / app_dir.name / "src" / "client"),
                          (app_dir.parent / "tools" / "web" / "src", client_dir / "js" / "tools" / "web" / "src")):
        if place.is_dir():
            out += [(target / (ts.stem + ".js")).relative_to(client_dir).as_posix() for ts in place.glob("*.ts")
                    if not ts.name.endswith(".d.ts") and not (target / (ts.stem + ".js")).is_file()]
    return sorted(out)


def check_client(app_dir: Path, client_dir: Path) -> Finding:
    fix = f"In {app_dir}: npm install, then npm run build (or start with --dev)."
    if not (client_dir / "index.html").is_file() or not (client_dir / "js").is_dir():
        return Finding("Web client", "error", f"not built ({client_dir / 'index.html'} is missing)", fix)
    if not (app_dir / "src").is_dir():
        return Finding("Web client", "ok", str(client_dir))
    changed = client_changes(app_dir, client_dir)
    if changed is None:
        return Finding("Web client", "warn", "built, but the build has no record of its sources, so it cannot be checked against them", fix)
    missing = client_missing_outputs(app_dir, client_dir)
    if missing:
        return Finding("Web client", "error", f"the build is incomplete: {len(missing)} compiled file(s) are missing, for example {missing[0]}", fix)
    if changed:
        shown = ", ".join(changed[:3]) + (f" and {len(changed) - 3} more" if len(changed) > 3 else "")
        return Finding("Web client", "warn", f"built, but {len(changed)} source file(s) changed since the build: {shown}", fix)
    return Finding("Web client", "ok", str(client_dir))


def blocking(findings: Sequence[Finding]) -> list[Finding]:
    return [f for f in findings if f.status == "error"]


def render(findings: Sequence[Finding]) -> str:
    mark = {"ok": "ok   ", "warn": "WARN ", "error": "ERROR"}
    lines = []
    for f in findings:
        lines.append(f"  [{mark[f.status]}] {f.name}: {f.detail}")
        if f.fix and f.status != "ok":
            lines.append(f"          -> {f.fix}")
    bad, warn = len(blocking(findings)), sum(f.status == "warn" for f in findings)
    lines.append(f"{'Cannot start' if bad else 'Ready'}: {bad} blocking problem(s), {warn} warning(s).")
    return "\n".join(lines)


def npm_command() -> str | None:
    """``npm.cmd`` on Windows (a bare ``npm`` is a script there), ``npm`` elsewhere. ``None`` when Node is not installed."""
    return shutil.which("npm.cmd" if sys.platform == "win32" else "npm")


def build_client(app_dir: Path, *, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> None:
    """``npm run build`` in the application folder: the shared static build (``applications/tools/build/build-static.mjs``)."""
    npm = npm_command()
    if npm is None:
        raise StartupError("The web client has to be built, but Node.js (npm) was not found.",
                           hint=f"Install Node.js 20 or newer, then run `npm install` and `npm run build` in {app_dir}")
    if not (app_dir / "node_modules").is_dir():
        raise StartupError(f"The web client has to be built, but its tools are not installed ({app_dir / 'node_modules'} is missing).",
                           hint=f"Run `npm install` in {app_dir} first.")
    done = run([npm, "run", "build"], cwd=app_dir, capture_output=True, text=True)
    if done.returncode != 0:
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-25:])
        raise StartupError("`npm run build` failed, so the web client was not rebuilt.", hint=f"Fix the errors below, then run `npm run build` in {app_dir}.",
                           details={"output": tail, "exit": done.returncode})

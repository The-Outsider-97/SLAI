"""Freeze an application into ``src-tauri/engine``: its own code, the listed SLAI files, its web client, its Python packages, and nothing else.

The listed files are copied into ``build/engine/stage`` first and PyInstaller sees only that copy, so it cannot pick up other SLAI code. Packages
that SLAI names but the application does not need (``packages`` in app.json is the full list of what it needs) are kept out even when installed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .core import RECORD, App, FileList, PackagingError

NEVER = ("tkinter", "pandas", "IPython", "pytest", "matplotlib", "torch", "torchvision", "transformers", "sklearn", "PyQt5", "cv2", "selenium", "flask", "fastapi")


def copy_into(folder: Path, files: dict[str, Path]) -> None:
    for rel, source in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def executable(app: App, folder: Path) -> Path:
    return folder / (app.engine + (".exe" if os.name == "nt" else ""))


def plain_files(app: App) -> dict[str, Path]:
    """The packages carried as ordinary files, so that anyone can replace them, without the parts the application never uses."""
    found: dict[str, Path] = {}
    for name, skipped in app.plain_packages.items():
        root = Path(__import__(name).__file__).resolve().parent
        for path in root.rglob("*"):
            rel = path.relative_to(root).as_posix()
            if path.is_file() and "__pycache__" not in path.parts and not any(rel == s or rel.startswith(s + "/") for s in skipped):
                found[f"{name}/{rel}"] = path
    return found


def check_bundle(app: App, files: FileList, folder: Path, data: set[str]) -> None:
    """Read the finished program: its SLAI and application modules, its files and its packages must be exactly the listed ones."""
    from PyInstaller.archive.readers import CArchiveReader
    archive = CArchiveReader(str(executable(app, folder)))
    pyz = archive.open_embedded_archive(next(name for name in archive.toc if name.lower().endswith(".pyz")))
    wanted = files.modules
    folders = {name.rsplit(".", n)[0] for name in wanted for n in range(1, name.count(".") + 1)}      # a folder without __init__.py
    modules = {name for name in pyz.toc if name.split(".")[0] in app.local_tops} - (folders - wanted)
    if modules != wanted:
        raise PackagingError(f"The program's modules differ from the list. Extra: {sorted(modules - wanted)}; missing: {sorted(wanted - modules)}")
    internal = folder / "_internal"
    tops = {rel.split("/")[0] for rel in data}
    shipped = {p.relative_to(internal).as_posix() for top in tops for p in ((internal / top).rglob("*") if (internal / top).is_dir() else [internal / top]) if p.is_file()}
    if shipped != data:
        raise PackagingError(f"The program's files differ from the list. Extra: {sorted(shipped - data)}; missing: {sorted(data - shipped)}")
    unwanted = {name.split(".")[0] for name in pyz.toc} & (files.third_party() - set(app.packages) - set(app.plain_packages) | set(NEVER))
    if unwanted:
        raise PackagingError(f"Python packages that {app.title} does not use ended up in the program: {sorted(unwanted)}")


def build(app: App, out: Path) -> None:
    files = app.files(False)
    files.check()
    data = files.data()
    try:
        for name in ("PyInstaller", *app.packages, *app.plain_packages):
            __import__(name)
    except ImportError as exc:
        raise PackagingError(f"{exc.name} is missing. Run: python -m pip install -r packaging/requirements-windows.txt pyinstaller") from exc

    work = app.folder / "build" / "engine"
    shutil.rmtree(work, ignore_errors=True)
    stage, extra = work / "stage", work / "data"
    copy_into(stage, {path: app.source(path) for path in files.code})
    copy_into(extra, data)
    (extra / RECORD).write_bytes(app.record(False))
    shutil.copy2(Path(__file__).with_name("entry.py"), stage / "engine_entry.py")

    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--name", app.engine, "--log-level", "WARN",
               "--distpath", str(work / "out"), "--workpath", str(work / "work"), "--specpath", str(work), "--paths", str(stage)]
    plain = plain_files(app)
    source_only = [app.source(path) for path in files.carried] + [path for rel, path in plain.items() if rel.endswith(".py")]
    for name in (*sorted(files.modules), *app.packages, *sorted(files.standard_library(source_only))):
        command += ["--hidden-import", name]
    for name in sorted({*NEVER, *files.third_party(), *app.never_reached, *app.package_parts_left_out} - set(app.packages) | set(app.plain_packages)):
        command += ["--exclude-module", name]
    if (app.folder / "packaging" / "hooks").is_dir():
        command += ["--additional-hooks-dir", str(app.folder / "packaging" / "hooks")]
    for name in app.collect_data:
        command += ["--collect-data", name]
    for top in sorted({rel.split("/")[0] for rel in (*data, RECORD)}):
        command += ["--add-data", f"{extra / top}{os.pathsep}{top if (extra / top).is_dir() else '.'}"]
    if os.name == "nt":
        command += ["--collect-all", "tzdata"]                 # Windows has no time zone database of its own
    command.append(str(stage / "engine_entry.py"))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run(command, cwd=stage, env=env, check=True)

    built = work / "out" / app.engine
    if "docx" in app.packages:
        # python-docx opens its templates as docx/parts/../templates/...; the folder must exist for that path to resolve everywhere
        (built / "_internal" / "docx" / "parts").mkdir(parents=True, exist_ok=True)
    copy_into(built / "_internal", plain)                     # after PyInstaller, which would copy the libraries inside them a second time
    check_bundle(app, files, built, {*data, RECORD})
    shutil.rmtree(out, ignore_errors=True)
    if out.exists():
        raise PackagingError(f"{out} could not be replaced: a program is still using it. Close {app.title} and try again.")
    shutil.copytree(built, out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nThe engine is in {out} ({size / 1_048_576:.0f} MB): {len(files.own)} application and shared files, {len(files.slai_code)} SLAI modules, "
          f"{len(files.slai_data)} SLAI data files, {len(files.carried)} files carried as source.")

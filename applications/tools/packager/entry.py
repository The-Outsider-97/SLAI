"""Start of a packaged SLAI application (Windows engine and Android). It uses only the files in the package, whatever the computer has.

The SLAI agents write logs, governance records and checkpoints relative to the current folder, and some code changes into the SLAI folder first.
In a package that folder is the program itself, so a change into it goes to ``agent-work`` in the person's data folder instead.
"""
import importlib
import json
import multiprocessing
import os
import sys
import traceback
from pathlib import Path

RECORD = "packaged-app.json"
_REAL_CHDIR = os.chdir


def resolve(name: str):
    module, _, attribute = name.partition(":")
    return getattr(importlib.import_module(module), attribute)


def keep_agents_out_of(bundle: Path, work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    target = os.path.normcase(os.path.abspath(bundle))

    def chdir(path) -> None:
        try:
            if os.path.normcase(os.path.abspath(os.fspath(path))) == target:
                path = work
        except TypeError:
            pass
        _REAL_CHDIR(path)

    os.chdir = chdir
    _REAL_CHDIR(work)


def option(arguments: list, name: str):
    for at, argument in enumerate(arguments):
        if argument == name and at + 1 < len(arguments):
            return arguments[at + 1]
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return None


def without(arguments: list, name: str) -> list:
    out, skip = [], False
    for argument in arguments:
        if skip:
            skip = False
        elif argument == name:
            skip = True
        elif not argument.startswith(name + "="):
            out.append(argument)
    return out


def keep_log(folder: Path) -> None:
    """What the program prints on stderr is kept in the data folder: the window discards that stream."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / "engine.log"
        if log.exists() and log.stat().st_size > 1_000_000:
            os.replace(log, folder / "engine.old.log")
        sys.stderr = open(log, "a", encoding="utf-8", errors="replace", buffering=1)
    except OSError:
        pass                                      # no log is not a reason to refuse to start


def run_desktop(bundle: Path) -> int:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    record = json.loads((bundle / RECORD).read_text(encoding="utf-8"))
    arguments = sys.argv[1:]
    ready = "--ready-line" in arguments
    prefix, title = record["slug"].upper(), record["title"]
    try:
        given = option(arguments, "--data-dir")
        data = Path(given).expanduser().resolve() if given else resolve(record["dataDir"])()
        if ready:
            keep_log(data)
        os.environ["SLAI_ROOT"] = str(bundle)                  # the packaged files are the only SLAI there is
        os.environ["SLAI_PACKAGED_APP"] = str(bundle / RECORD)
        for name in record["startArgs"]:
            if name.startswith("--"):
                arguments = without(arguments, name)
        client = bundle / record["client"]
        arguments += [a.replace("{bundle}", str(bundle)).replace("{client}", str(client)).replace("{data}", str(data)) for a in record["startArgs"]]
        keep_agents_out_of(bundle, data / "agent-work")
        return resolve(record["module"] + ".__main__:main")(arguments) or 0
    except SystemExit:
        raise
    except BaseException as exc:                      # noqa: BLE001 - the window must be told why, not left waiting
        traceback.print_exc()
        if ready:
            text = " ".join(f"{title} could not start: {type(exc).__name__}: {exc}".split())
            print(f"{prefix}_ERROR {text}", flush=True)
        return 1


def start(root: str, data_dir: str, token: str, port: int) -> str:
    """Android (Chaquopy) calls this once, with the folder the app unpacked. Returns the address to show."""
    bundle, data = Path(root), Path(data_dir)
    if root not in sys.path:
        sys.path.insert(0, root)
    record = json.loads((bundle / RECORD).read_text(encoding="utf-8"))
    os.environ["SLAI_ROOT"] = root
    os.environ["SLAI_PACKAGED_APP"] = str(bundle / RECORD)
    keep_agents_out_of(bundle, data / "agent-work")
    # Load the compiled packages here, in the starting thread: a first import inside a request thread has been seen to stall.
    for name in ("numpy", "yaml", "psutil"):
        try:
            importlib.import_module(name)
        except Exception:                              # noqa: BLE001 - whoever needs it says so later
            pass
    return resolve(record["phoneStart"])(str(bundle), str(data), token, int(port))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(run_desktop(Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))))

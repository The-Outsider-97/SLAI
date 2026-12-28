from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __doc__ as ABOUT
from .core import App, PackagingError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="package_app.py", description=ABOUT, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("trace", "list", "build", "smoke", "android"))
    parser.add_argument("--app", default=".", help="the application's folder (default: this one)")
    parser.add_argument("--phone", action="store_true", help="the Android app instead of the Windows one")
    parser.add_argument("--check", action="store_true", help="with trace: report differences and change nothing")
    parser.add_argument("--out", help="with build and smoke: another engine folder than src-tauri/engine")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        app = App.load(Path(args.app))
        out = Path(args.out).resolve() if args.out else app.folder / "src-tauri" / "engine"
        if args.command == "trace":
            from .trace import write
            return write(app, args.phone, args.check)
        if args.command == "list":
            files = app.files(args.phone)
            files.check()
            print("\n".join(sorted({*files.code, *files.data()})))
        elif args.command == "build":
            from .build import build
            build(app, out)
        elif args.command == "smoke":
            from . import smoke
            smoke.phone(app) if args.phone else smoke.desktop(app, out)
            print(f"{app.title}: the {'Android files work' if args.phone else 'packaged engine works'}.")
        else:
            from .android import patch
            print(f"Android project prepared: {patch(app)} files packed.")
    except PackagingError as exc:
        print(f"\n[x] {exc}", file=sys.stderr)
        return 1
    return 0

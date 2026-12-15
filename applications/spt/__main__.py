"""Run from the SLAI checkout with python -m applications.spt [deck.spt]."""

import argparse
import sys
from pathlib import Path
from secrets import token_urlsafe

from applications.tools import startup
from applications.tools.server import add_server_arguments, listen, refuse_remote_host, serve
from applications.tools.slai import find_slai_root
from applications.tools.storage import default_data_dir
from src.utils.spt import FORMAT_VERSION, SPTDocument

from . import design_review
from .assistant import SPECS, make_hub, writer_present
from .server import make_server

ROOT = Path(__file__).parent
TITLE = "SLAI Presentation"
DEFAULT_PORT = 8772
PILLOW = ("Pillow", "PIL", "9.0", "validating pictures and making thumbnails")
JSONSCHEMA = ("jsonschema", "jsonschema", "4.0", "reading and writing .spt files")


def findings(client_dir, slai_root):
    root = find_slai_root(slai_root)
    return [
        startup.check_python(root, TITLE),
        startup.check_dependency(JSONSCHEMA, TITLE, required=True),
        startup.check_dependency(PILLOW, TITLE, required=False),
        startup.check_slai(root, TITLE, required=True),
        startup.check_client(ROOT, client_dir),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Edit and present native SLAI .spt files locally.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("file", nargs="?", type=Path, help="open an existing presentation")
    source.add_argument(
        "--demo", action="store_true", help="open an editable branching design review"
    )
    parser.add_argument("--autosave-file", action="store_true", help="Allow autosave to update the named .spt file")
    parser.add_argument("--check", action="store_true", help="check what SPT needs, then stop")
    parser.add_argument("--build", action="store_true", help="rebuild the web client first")
    add_server_arguments(parser, title=TITLE, default_port=DEFAULT_PORT)
    args = parser.parse_args(argv)

    if args.autosave_file and not args.file:
        parser.error("--autosave-file requires an existing .spt file")
    client_dir = Path(args.client_dir) if args.client_dir else ROOT / "dist"
    if args.build:
        startup.build_client(ROOT)
    found = findings(client_dir, args.slai_root)
    if args.check:  # loads every agent, so it is only done when asked
        found += startup.check_agents(make_hub(), [spec.key for spec in SPECS])
        if not writer_present():
            found.append(startup.Finding("SLAI Writer", "warn", "Optional proofreading layer absent",
                                         "English uses SLAI directly. Install Writer for Dutch and additional checks."))
    if args.check or startup.blocking(found):
        print(startup.render(found))
        return 1 if startup.blocking(found) else 0
    if refuse_remote_host(args.host, TITLE, "your presentation"):
        return 2

    if args.demo:
        document = design_review()
    else:
        document = SPTDocument.open(args.file, mode="write") if args.file else SPTDocument.new()
    token = args.token or token_urlsafe(32)
    data_dir = Path(args.data_dir) if args.data_dir else default_data_dir("spt", "Presentation")
    server = listen(
        lambda port: make_server(
            document, token=token, port=port, data_dir=data_dir, client_dir=client_dir, write_file=args.autosave_file
        ),
        DEFAULT_PORT if args.port is None else args.port,
        fallback=args.port is None or args.port_fallback,
    )
    return serve(
        server,
        title=TITLE,
        version=FORMAT_VERSION,
        url=f"{server.base_url}/?token={token}",
        open_browser=not args.no_browser,
        slug="spt",
        token=token,
        ready_line=args.ready_line,
        exit_with_parent=args.exit_on_stdin_close,
    )


if __name__ == "__main__":
    # SLAI log markers must also work in a redirected Windows console with a legacy code page.
    if hasattr(sys.stdout, "reconfigure") and sys.stdout.errors in {"strict", "surrogateescape"}:
        sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())

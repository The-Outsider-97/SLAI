"""Run from the SLAI checkout with python -m applications.spt [deck.spt]."""

import argparse
from pathlib import Path
from secrets import token_urlsafe

from applications.tools.server import serve
from src.utils.spt import FORMAT_VERSION, SPTDocument

from . import design_review
from .server import make_server


def main():
    parser = argparse.ArgumentParser(description="Edit and present native SLAI .spt files locally.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("file", nargs="?", type=Path, help="open an existing presentation")
    source.add_argument(
        "--demo", action="store_true", help="open an editable branching design review"
    )
    parser.add_argument(
        "--port", type=int, default=0, help="loopback port (default: automatically chosen)"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="print the access link without opening it"
    )
    args = parser.parse_args()
    if args.demo:
        document = design_review()
    else:
        document = SPTDocument.open(args.file, mode="write") if args.file else SPTDocument.new()
    token = token_urlsafe(32)
    server = make_server(document, token=token, port=args.port)
    return serve(
        server,
        title="SLAI Presentation",
        version=FORMAT_VERSION,
        url=f"{server.base_url}/?token={token}",
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    raise SystemExit(main())

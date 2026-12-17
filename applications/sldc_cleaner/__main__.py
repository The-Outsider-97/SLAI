"""Run from the SLAI folder.

    python -m applications.sldc_cleaner scan --limit 100     look at the next 100 documents, oldest first
    python -m applications.sldc_cleaner                      open the review page
    python -m applications.sldc_cleaner apply                write cleaned copies (the page has a button for this too)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from secrets import token_urlsafe

from applications.tools.server import add_server_arguments, listen, refuse_remote_host, serve
from applications.tools.slai import activate, find_slai_root

from . import __version__

TITLE = "SLDC Cleaner"
DEFAULT_PORT = 8776


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Review and repair scraped .sldc documents. Originals are never changed.")
    parser.add_argument("command", nargs="?", default="serve", choices=("serve", "scan", "apply"))
    parser.add_argument("--limit", type=int, default=100, help="scan: how many new documents (0 = all)")
    parser.add_argument("--source", action="append", default=[], choices=("gutenberg", "internet_archive", "pmc"),
                        help="scan: only this source (may be repeated)")
    parser.add_argument("--max-unknown", type=float, default=5.0, help="quarantine documents with more than this percentage of unknown words")
    parser.add_argument("--ledger", help="scraper database (default: the one in data/processed/lantra/state)")
    add_server_arguments(parser, title=TITLE, default_port=DEFAULT_PORT)
    args = parser.parse_args(argv)

    root = activate(find_slai_root(args.slai_root))
    if root is None:
        print("The SLAI folder was not found. Run this inside it or pass --slai-root.", file=sys.stderr)
        return 1
    from .engine import Cleaner  # needs src.* on the path
    from .server import make_server

    cleaner = Cleaner(root, data_dir=Path(args.data_dir) if args.data_dir else None,
                      ledger=Path(args.ledger) if args.ledger else None, max_unknown=args.max_unknown / 100)
    if args.command == "scan":
        print(cleaner.scan(sources=tuple(args.source), limit=args.limit, progress=lambda m: print(m, flush=True)))
        return 0
    if args.command == "apply":
        print(cleaner.apply(lambda m: print(m, flush=True)))
        return 0
    if refuse_remote_host(args.host, TITLE, "your library"):
        return 2
    token = args.token or token_urlsafe(32)
    client = Path(args.client_dir) if args.client_dir else None
    server = listen(lambda port: make_server(cleaner, token=token, port=port, client_dir=client),
                    DEFAULT_PORT if args.port is None else args.port, fallback=args.port is None or args.port_fallback)
    return serve(server, title=TITLE, version=__version__, url=f"{server.base_url}/?token={token}",
                 details=(("Data", str(cleaner.data)),), open_browser=not args.no_browser)


if __name__ == "__main__":
    sys.exit(main())

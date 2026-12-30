"""The Communication Center application object and start-up.

The trusted backend is SLAI Communication itself: this process holds the
service identity, the browser only ever holds a session cookie. Every request
is authorised by the journal, which audits before it discloses. Loopback only;
the shared SLAI server supplies the launch token, host and origin checks and CSP.
"""
from __future__ import annotations

import argparse
import os
import secrets
import sys
from pathlib import Path
from typing import Any, Callable

from src.communication.communication_admin import AdministratorSession
from src.communication.communication_storage import CommunicationJournal
from src.communication.communication_types import UpgradeRequired

from ..tools.server import Identity, LocalServer, ServerOptions, add_server_arguments, listen, refuse_remote_host, serve
from . import __version__
from .routes import ROUTER

SLUG, TITLE, DEFAULT_PORT = "communication_center", "Communication Center", 8772
HERE = Path(__file__).resolve().parent
APPLICATIONS = HERE.parent


class CommunicationCenter:
    """What request handlers receive. It keeps no sessions, records or credentials of its own."""

    def __init__(self, journal: CommunicationJournal, *, authorize_read: Callable[[str, dict], bool] | None = None,
                 governance: Callable[[str, str, str], bool] | None = None):
        self.journal = journal
        self.authorize_read = authorize_read      # may only narrow what an account's scope already allows
        self.governance = governance              # may only refuse administrative actions
        self.proof_key = secrets.token_bytes(32)  # per start: a restart ends every browser session

    def admin(self, token: str) -> AdministratorSession:
        return AdministratorSession(self.journal, token, governance=self.governance)


def build_server(center: CommunicationCenter, token: str, *, client_dir: Path | None = None, host: str = "127.0.0.1",
                 port: int = 0) -> LocalServer:
    options = ServerOptions(token=token, client_dir=client_dir or HERE / "dist", host=host, port=port,
                            tools_web_dir=APPLICATIONS / "tools" / "web", asset_dirs=(APPLICATIONS / "assets",),
                            max_body_bytes=256 * 1024)
    return LocalServer(center, Identity(SLUG, TITLE), ROUTER, options)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m applications.communication_center",
                                     description=f"{TITLE}: authorised access to SLAI's protected agent communication.")
    add_server_arguments(parser, title=TITLE, default_port=DEFAULT_PORT)
    parser.add_argument("--service-dir", default=os.getenv("SLAI_COMM_SERVICE_DIR"), help="communication service directory")
    parser.add_argument("--trusted-root", default=os.getenv("SLAI_COMM_TRUSTED_ROOT"), help="pinned root fingerprint")
    parser.add_argument("--credentials", default=os.getenv("SLAI_COMM_CREDENTIALS"))
    parser.add_argument("--anchor-dir", default=os.getenv("SLAI_COMM_ANCHOR_DIR"))
    parser.add_argument("--governance-state", default=os.getenv("SLAI_GOVERNANCE_STATE"),
                        help="Governance state directory; required to sign in to accounts bound to a SLAI identity")
    parser.add_argument("--build", action="store_true", help="build the web client and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.build:
        import subprocess
        return subprocess.call(["node", str(APPLICATIONS / "tools" / "build" / "build-static.mjs"), str(HERE)])
    if refuse_remote_host(args.host, TITLE, "protected communication"):
        return 2
    client_dir = Path(args.client_dir) if args.client_dir else HERE / "dist"
    if not (client_dir / "index.html").is_file():
        print("The web client is not built. Run: python -m applications.communication_center --build", file=sys.stderr)
        return 1
    if not args.service_dir or not args.trusted_root:
        print("--service-dir and --trusted-root are required (create a service with: python -m src.communication ... init).",
              file=sys.stderr)
        return 2
    try:
        from src.communication.communication_host import (CommunicationStartupError, HostSettings, operator_policies,
                                                          settings_from_config)
        try:
            settings = settings_from_config()
        except CommunicationStartupError as exc:
            print(f"{TITLE} will not start: {exc}", file=sys.stderr)
            return 1
        overrides = {key: value for key, value in dict(
            service_dir=args.service_dir, trusted_root=args.trusted_root, credentials=args.credentials,
            anchor_dir=args.anchor_dir, governance_state=args.governance_state).items() if value}
        settings = HostSettings(**{**settings.__dict__, **overrides})
        host = None
        if settings.mode != "off":
            try:
                host = operator_policies(settings)
            except CommunicationStartupError as exc:
                print(f"{TITLE} will not start: {exc}", file=sys.stderr)
                return 1
        if host is not None:
            journal, read_policy, admin_policy = host.journal, host.read_policy(), host.admin_policy()
        else:
            verifier = None
            if args.governance_state:
                from src.agents.governance.core import GovernanceCore
                verifier = GovernanceCore.shared(args.governance_state).identity.verify
            journal = CommunicationJournal(Path(args.service_dir), args.trusted_root, identity_verifier=verifier,
                                           credentials_path=Path(args.credentials) if args.credentials else None,
                                           anchor_dir=Path(args.anchor_dir) if args.anchor_dir else None)
            read_policy = admin_policy = None
        journal.status()                                   # fail at start-up, not at the first sign-in
        token = args.token or secrets.token_urlsafe(32)
        port = DEFAULT_PORT if args.port is None else args.port
        server = listen(lambda chosen: build_server(CommunicationCenter(journal, authorize_read=read_policy, governance=admin_policy), token, client_dir=client_dir,
                                                    host=args.host, port=chosen), port, fallback=args.port_fallback)
    except UpgradeRequired:
        print("This service uses an older format; run the upgrade command first.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"{TITLE} could not start ({type(exc).__name__}). Check the service directory, root pin, credentials and port.",
              file=sys.stderr)
        return 1
    notes = [] if args.anchor_dir else ["No --anchor-dir: removal of the newest ledger entries cannot be detected."]
    if host is None:
        notes.append("Governance policy is off (communication.mode): reading is limited by each account's scope only.")
    return serve(server, title=TITLE, version=__version__, url=f"http://127.0.0.1:{server.port}/?token={token}",
                 details=[("Service", args.service_dir)], notes=notes, open_browser=not args.no_browser,
                 slug=SLUG, token=token, ready_line=args.ready_line, exit_with_parent=args.exit_on_stdin_close)

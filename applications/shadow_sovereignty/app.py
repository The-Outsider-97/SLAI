"""The atlas application object, settings and start-up. The loopback server, token handshake, configuration, storage and SLAI lookup come from
``applications.tools``; the Spatial Agent comes from SLAI through ``slai_bridge``. What is specific to the atlas is the world (``world.py``,
``atlas.py``) and the operations offered on it (``routes.py``)."""
from __future__ import annotations

import argparse
import secrets
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..tools import slai
from ..tools.config import Field, load_section
from ..tools.desktop import announce_error
from ..tools.errors import AppError, BadRequest, Conflict, StartupError
from ..tools.server import Identity, LocalServer, Router, ServerOptions, add_server_arguments, listen, refuse_remote_host, serve
from ..tools.storage import Prefs, default_data_dir
from . import __version__
from . import geometry as G
from . import startup as ST
from .atlas import Atlas, build_world, load_atlas
from .preferences import DEFAULTS, PREF_SCHEMA
from .slai_bridge import BRIDGE, SpatialBridge
from .store import Store
from .world import Proposal, World

SLUG, TITLE, DEFAULT_PORT = "shadow_sovereignty", "Shadow Sovereignty", 8771
HERE = Path(__file__).resolve().parent
FIELDS = {"port": Field(DEFAULT_PORT, 1024, 65535), "max_request_bytes": Field(8 * 1024 * 1024, 65536, 8 * 1024 * 1024),
          "undo_depth": Field(500, 10, 5000), "max_polygon_vertices": Field(400, 8, 4096), "proposals_kept": Field(8, 1, 64),
          "backups_kept": Field(8, 1, 100), "backup_every_commits": Field(25, 0, 10000)}


@dataclass
class Settings:
    port: int
    max_request_bytes: int
    undo_depth: int
    max_polygon_vertices: int
    proposals_kept: int
    backups_kept: int
    backup_every_commits: int
    data_dir: Path
    map_dir: Path
    config_path: Path
    note: str | None = None


def load_settings(config: str | None = None, data_dir: str | None = None, port: int | None = None, *, map_dir: Path | None = None) -> Settings:
    path = Path(config) if config else HERE / "configs" / "config.yaml"
    values, note = load_section(path, "app", FIELDS, label="Shadow Sovereignty configuration", overrides={"port": port})
    return Settings(data_dir=Path(data_dir) if data_dir else default_data_dir(SLUG, TITLE), map_dir=map_dir or HERE / "data", config_path=path, note=note, **values)


class AtlasApp:
    """What every request handler needs. One world; ``lock`` serialises every read and change of it (and of the Spatial Agent's index)."""

    def __init__(self, settings: Settings, root: Path | None, *, bridge: SpatialBridge = BRIDGE, atlas: Atlas | None = None) -> None:
        self.settings, self.root, self.bridge = settings, root, bridge
        self.lock = threading.RLock()
        self.atlas = atlas or load_atlas(settings.map_dir)
        self.world: World = build_world(self.atlas, geometry_check=self.check_geometry, max_vertices=settings.max_polygon_vertices, history_limit=settings.undo_depth)
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(settings.data_dir, self.atlas.dataset)
        self.prefs = Prefs(settings.data_dir / "preferences.json", PREF_SCHEMA)
        self.restored = self.store.load(self.world)
        self.proposals: OrderedDict[str, Proposal] = OrderedDict()
        self.commits_since_backup = 0
        self._stats: tuple[int, dict[int, dict[str, Any]]] | None = None
        self._landmass_rle: bytes | None = None

    # ------------------------------------------------------------------------------------------------------------------ geometry and the agent
    def check_geometry(self, kind: str, points: list[list[float]]) -> None:
        self.bridge.validate(kind, points)

    def close(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------------------------------------------------------ operations
    def preview(self, op: str, body: dict[str, Any]) -> Proposal:
        """Compute an operation's effect without applying it, and keep it for :meth:`commit`."""
        w = self.world
        ints = lambda key: self._ints(body.get(key), key)
        if op == "merge":
            p = w.merge(ints("ids"), self._text(body.get("name")), self._opt_int(body.get("keep"), "keep"))
        elif op == "assign":
            p = w.assign(ints("landmasses"), target=self._opt_int(body.get("target"), "target"), name=self._text(body.get("name")))
        elif op == "detach":
            p = w.detach(self._int(body.get("id"), "id"), ints("cells"), name=self._text(body.get("name")), target=self._opt_int(body.get("target"), "target"))
        elif op == "split":
            p = w.split(self._int(body.get("id"), "id"), self._points(body), self._text(body.get("name")))
        elif op == "transfer":
            p = w.transfer(ints("ids"), self._points(body))
        elif op == "ocean":
            p = w.ocean_polygon(self._int(body.get("id"), "id"), self._points(body), self._text(body.get("name")))
        elif op == "vector":
            meta = body.get("meta", {})
            if not isinstance(meta, dict):
                raise BadRequest("'meta' must be an object.")
            p = w.vector(self._text(body.get("type")), self._points(body), meta, self._opt_int(body.get("id"), "id"))
        elif op == "properties":
            meta = body.get("meta")
            if not isinstance(meta, dict) or not meta:
                raise BadRequest("Give at least one property to change.")
            p = w.properties(self._int(body.get("id"), "id"), meta)
        elif op == "remove":
            p = w.remove(self._int(body.get("id"), "id"), restore=bool(body.get("restore", False)))
        elif op == "reset":
            p = w.reset(self._opt_int(body.get("id"), "id"))
        elif op == "import":
            if isinstance(body.get("names"), dict):
                p = w.rename_all(body["names"])
            else:
                p = w.import_project(body.get("project"))
        else:
            raise BadRequest(f"Unknown operation '{op}'.")
        self.proposals[p.token] = p
        while len(self.proposals) > self.settings.proposals_kept:
            self.proposals.popitem(last=False)
        return p

    def commit(self, token: str) -> tuple[Proposal, dict[str, Any]]:
        p = self.proposals.pop(token, None)
        if p is None:
            raise Conflict("That preview is no longer available.", hint="Preview the operation again.")
        entry = self.world.commit(p)
        self._after_change()
        return p, entry

    def travel(self, direction: int) -> dict[str, Any]:
        entry = self.world.travel(direction)
        self._after_change(count=False)
        return entry

    def _after_change(self, count: bool = True) -> None:
        self.proposals.clear()                                                  # every preview was made for a revision that is gone
        self.store.save(self.world)
        if count and self.settings.backup_every_commits:
            self.commits_since_backup += 1
            if self.commits_since_backup >= self.settings.backup_every_commits:
                self.store.backup("auto")
                self.commits_since_backup = 0
                self._prune_backups()

    def _prune_backups(self) -> None:
        folder = self.store.db.backups_dir
        auto = sorted(folder.glob("auto-*.sqlite3")) if folder else []
        for old in auto[:-self.settings.backups_kept]:
            try:
                old.unlink()
            except OSError:
                pass                                                          # a backup that cannot be removed now is removed next time

    # ------------------------------------------------------------------------------------------------------------------ views
    def stats(self) -> dict[int, dict[str, Any]]:
        """Cells, area, centroid and parts of every territory, cached for the current revision."""
        if self._stats is None or self._stats[0] != self.world.revision:
            self._stats = (self.world.revision, self.world.stats())
        return self._stats[1]

    def landmass_rle(self) -> bytes:
        if self._landmass_rle is None:
            self._landmass_rle = G.rle_encode(self.world.landmass).astype("<u4").tobytes()
        return self._landmass_rle

    def summary(self) -> dict[str, Any]:
        w = self.world
        return {"dataset": w.dataset, "width": w.w, "height": w.h, "revision": w.revision, "next": w.next_id, "cursor": w.cursor, "historyLength": len(w.history),
                "canUndo": w.cursor > 0, "canRedo": w.cursor < len(w.history), "undoLabel": w.history[w.cursor - 1]["label"] if w.cursor > 0 else None,
                "redoLabel": w.history[w.cursor]["label"] if w.cursor < len(w.history) else None}

    def bootstrap(self) -> dict[str, Any]:
        return {"app": {"name": TITLE, "version": __version__, "slai": slai.status(self.root)}, "world": self.summary(), "agent": self.bridge.status(),
                "prefs": {**DEFAULTS, **self.prefs.snapshot()}, "restored": self.restored, "recovered": self.prefs.recovered,
                "limits": {"maxPolygonVertices": self.settings.max_polygon_vertices, "undoDepth": self.settings.undo_depth},
                "storage": {"dataDir": str(self.settings.data_dir)}, "operations": ["merge", "assign", "detach", "split", "transfer", "ocean", "vector", "properties", "remove", "reset", "import"]}

    # ------------------------------------------------------------------------------------------------------------------ argument checks
    @staticmethod
    def _int(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise BadRequest(f"'{name}' must be a whole number.")
        return value

    @classmethod
    def _opt_int(cls, value: Any, name: str) -> int | None:
        return None if value is None else cls._int(value, name)

    @classmethod
    def _ints(cls, value: Any, name: str) -> list[int]:
        if not isinstance(value, list) or len(value) > 5000:
            raise BadRequest(f"'{name}' must be a list of whole numbers.")
        return [cls._int(v, name) for v in value]

    @staticmethod
    def _text(value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str) or len(value) > 100:
            raise BadRequest("Text values are at most 100 characters.")
        return value

    @staticmethod
    def _points(body: dict[str, Any]) -> list[list[float]]:
        pts = body.get("points")
        if not isinstance(pts, list):
            raise BadRequest("'points' must be a list of [longitude, latitude] pairs.")
        return pts


def build_server(settings: Settings, token: str, *, root: Path | None, client_dir: Path | None = None, host: str = "127.0.0.1",
                 port_fallback: bool = False, bridge: SpatialBridge = BRIDGE, atlas: Atlas | None = None) -> tuple[LocalServer, AtlasApp]:
    """The server and the application. ``bridge`` and ``atlas`` are seams for tests; the application itself always uses the real ones."""
    from .routes import router

    app = AtlasApp(settings, root, bridge=bridge, atlas=atlas)
    options = ServerOptions(token=token, client_dir=client_dir or HERE / "dist", host=host, port=settings.port, tools_web_dir=slai.applications_dir() / "tools" / "web",
                            asset_dirs=(HERE / "assets", slai.shared_assets_dir()), max_body_bytes=settings.max_request_bytes)
    try:
        server = listen(lambda port: LocalServer(app, Identity(SLUG, TITLE), router, replace(options, port=settings.port if port is None else port)),
                        settings.port, fallback=port_fallback)
    except OSError:
        app.close()
        raise
    return server, app


def _fail(message: str, code: int, args: argparse.Namespace) -> int:
    """Say why the start failed: on stderr, and (for the desktop window, which only reads standard output) as the ``<SLUG>_ERROR`` line."""
    print(message, file=sys.stderr)
    if args.ready_line:
        announce_error(SLUG, message)
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m applications.shadow_sovereignty", description=f"{TITLE}: the explorable, editable political atlas, on SLAI.")
    add_server_arguments(parser, title=TITLE, default_port=DEFAULT_PORT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="report whether this installation can run the atlas (Python, packages, map data, web client, the Spatial Agent) and exit; 0 when it can")
    modes.add_argument("--build", action="store_true", help="build the web client (npm run build) and exit")
    modes.add_argument("--dev", action="store_true", help="development start: rebuild the web client first when it is missing or older than its sources")
    args = parser.parse_args(argv)
    if refuse_remote_host(args.host, TITLE, "your edited world"):
        return 2
    root = slai.activate(slai.find_slai_root(args.slai_root))
    client_dir = Path(args.client_dir) if args.client_dir else HERE / "dist"
    try:
        if args.check:
            findings = ST.check_environment(root, client_dir)
            print(f"{TITLE} {__version__} on this installation:\n{ST.render(findings)}")
            return 1 if ST.blocking(findings) else 0
        if args.build or (args.dev and ST.check_client(HERE, client_dir).status != "ok"):
            print(f"Building the web client in {HERE} ...", flush=True)
            ST.build_client(HERE)
            print("Built.", flush=True)
            if args.build:
                return 0
        problems = ST.blocking(ST.check_environment(root, client_dir))
        if problems:
            raise StartupError("; ".join(f"{p.name}: {p.detail}" for p in problems), hint=" ".join(p.fix for p in problems if p.fix) or None,
                               details={"check": "python -m applications.shadow_sovereignty --check"})
        settings = load_settings(args.config, args.data_dir, args.port)
        token = args.token or secrets.token_urlsafe(32)
        print("Loading the map ...", flush=True)
        server, app = build_server(settings, token, root=root, client_dir=client_dir, host=args.host, port_fallback=args.port_fallback)
    except ValueError as exc:
        return _fail(str(exc), 2, args)
    except AppError as exc:
        return _fail(f"{exc.message} {exc.hint or ''}".strip(), 1, args)
    except OSError as exc:
        return _fail(f"{TITLE} could not start: {exc.strerror or exc}. Is another copy already running? Try --port.", 1, args)
    notes = [n for n in (settings.note, app.restored, app.prefs.recovered) if n]
    host, notice = None, None
    try:
        from ..tools.communication import start_for_application
        from .slai_bridge import HUB
        host, notice = start_for_application(HUB)
    except ImportError:
        pass                                      # SLAI's communication package is not importable: nothing to start
    except Exception as exc:                      # CommunicationStartupError in required mode: do not serve without it
        if type(exc).__name__ == "CommunicationStartupError":
            app.close()
            return _fail(str(exc), 1, args)
        raise
    if notice:
        notes.append(notice)
    close = app.close if host is None else (lambda: (host.stop(), app.close()))
    stale = ST.check_client(HERE, client_dir)
    if stale.status == "warn":
        notes.append(f"{stale.detail}. {stale.fix}")
    details = [("Data", str(settings.data_dir)), ("SLAI", str(root) if root else "not found"), ("Config", str(settings.config_path)), ("Agent", "SLAI Spatial Agent")]
    return serve(server, title=TITLE, version=__version__, url=f"http://127.0.0.1:{server.port}/?token={token}", details=details, notes=notes,
                 open_browser=not args.no_browser, on_close=close, slug=SLUG, token=token, ready_line=args.ready_line,
                 exit_with_parent=args.exit_on_stdin_close)

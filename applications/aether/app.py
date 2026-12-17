"""The Aether application object, settings and start-up. The loopback server, token handshake, configuration, storage and SLAI lookup come from
``applications.tools``; the SLAI player comes from SLAI through ``bridge``, ``learner`` and ``knowledge``. What is specific to Aether is the game
(``rules.py``, ``match.py``), its players (``npc.py``, ``brain.py``) and the operations offered on them (``routes.py``)."""
from __future__ import annotations

import argparse
import os
import random
import secrets
import sys
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..tools import slai
from ..tools.config import Field, load_section
from ..tools.desktop import announce_error
from ..tools.errors import AppError, BadRequest, Conflict, DependencyMissing, NotFound, StartupError
from ..tools.server import Identity, LocalServer, ServerOptions, add_server_arguments, listen, refuse_remote_host, serve
from ..tools.storage import Prefs, default_data_dir
from . import __version__
from . import npc as NPC
from . import rules as R
from . import startup as ST
from . import weights as W
from .brain import THINK, BrainConfig, ModelBook, SlaiBrain
from .bridge import SlaiBridge
from .heur import STYLE_LABELS
from .knowledge import TacticStore, load_library
from .learner import AetherLearner
from .match import MODE_LABELS, MODES, Match, MatchError
from .preferences import DEFAULTS, PREF_SCHEMA
from .store import Store

SLUG, TITLE, DEFAULT_PORT = "aether", "Aether", 8773
HERE = Path(__file__).resolve().parent
FIELDS = {"port": Field(DEFAULT_PORT, 1024, 65535), "max_request_bytes": Field(256 * 1024, 4096, 8 * 1024 * 1024), "matches_kept": Field(40, 4, 400),
          "max_auto_turns": Field(60, 1, 60), "seed": Field(0, 0, 2**31 - 1)}
SLAI_FIELDS = {"per_style": Field(6, 1, 20), "beam": Field(8, 1, 60), "horizon": Field(6, 1, 30), "override_margin": Field(5.0, 0.0, 100.0, float),
               "endgame": Field(6.0, 0.0, 40.0, float),
               "learning_min_episodes": Field(4, 1, 100), "learning_max_episodes": Field(8, 1, 400)}


@dataclass
class Settings:
    port: int
    max_request_bytes: int
    matches_kept: int
    max_auto_turns: int
    seed: int
    slai: dict[str, Any]
    data_dir: Path
    config_path: Path
    note: str | None = None


def load_settings(config: str | None = None, data_dir: str | None = None, port: int | None = None) -> Settings:
    path = Path(config) if config else HERE / "configs" / "config.yaml"
    values, note = load_section(path, "app", FIELDS, label="Aether configuration", overrides={"port": port})
    slai_values, _ = load_section(path, "slai", SLAI_FIELDS, label="Aether SLAI configuration")
    return Settings(slai=slai_values, data_dir=(Path(data_dir) if data_dir else default_data_dir(SLUG, TITLE)).resolve(), config_path=path, note=note, **values)


def match_error(exc: MatchError) -> AppError:
    if exc.code == "over":
        return Conflict(exc.message)
    return BadRequest(exc.message, details={"rule": exc.code})


def build_player(settings: Settings, store: Store, bridge: SlaiBridge, *, learning: str, think: str, data_dir: Path | None = None,
                 opponent_learning: str = "persist", seed: int | None = None) -> tuple[AetherLearner, SlaiBrain, str]:
    """The SLAI player as the application uses it: learner, governed tactics, opponent models, tuned weights. The application and ``training.py`` build it
    here, so what is trained and measured is what is played. ``data_dir`` is where it keeps what it learns (the application's data folder by default)."""
    data = data_dir or settings.data_dir
    seed = seed if seed is not None else settings.seed or secrets.randbelow(2**31)
    learner = AetherLearner(learning, data / "learning", seed=seed, min_episodes=settings.slai["learning_min_episodes"], max_episodes=settings.slai["learning_max_episodes"])
    tactics = TacticStore(data / "knowledge.sqlite3", load_library(HERE / "data" / "tactics.json"))
    try:
        tactics.open()
    except Exception:                                                          # noqa: BLE001 - the brain falls back to reading the library, and says so
        pass
    weights, source = W.load(data)
    config = BrainConfig(per_style=settings.slai["per_style"], beam=settings.slai["beam"], horizon=settings.slai["horizon"],
                         override_margin=settings.slai["override_margin"], endgame=settings.slai["endgame"], opponent_learning=opponent_learning)
    brain = SlaiBrain(bridge, learner, tactics, ModelBook(store.load_model, store.save_model, store.quarantine_model), config, seed=seed, weights=weights, data_dir=data)
    brain.set_think(think)
    return learner, brain, source


class AetherApp:
    """What every request handler needs. One lock serialises every change of a match (and the SLAI player's thinking, which is brief)."""

    def __init__(self, settings: Settings, root: Path | None, *, bridge: SlaiBridge | None = None, start_agents: bool = True) -> None:
        self.settings, self.root = settings, root
        self.lock = threading.RLock()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(settings.data_dir)
        self.prefs = Prefs(settings.data_dir / "preferences.json", PREF_SCHEMA)
        p = self.preferences()
        self.bridge = bridge or SlaiBridge(data_dir=settings.data_dir)
        if bridge is None and start_agents and root is not None:
            self.bridge.start()
            self.bridge.restore_signals(settings.data_dir / "learning" / "learning_agent.pt")
        self.learner = AetherLearner("off", None)
        self.brain: SlaiBrain | None = None
        self.weights_source = "built in"
        if root is not None:
            self.learner, self.brain, self.weights_source = build_player(settings, self.store, self.bridge, learning=p["learning"], think=p["think"])
        self.matches: OrderedDict[str, Match] = OrderedDict()
        self.plans: dict[str, dict[str, Any]] = {}                       # the rest of a computer turn already decided
        self.thoughts: dict[str, dict[str, Any]] = {}                    # why the SLAI player is doing what it is doing
        self.quarantined: list[dict[str, str]] = []
        self.current: str | None = self._restore_unfinished()
        notes = ["Restored your unfinished match."] if self.current else []
        if self.quarantined:
            notes.append(f"{len(self.quarantined)} saved match(es) could not be restored and were moved aside, not deleted: "
                         + "; ".join(f"{q['id']}: {q['reason'][:90]}" for q in self.quarantined[:3]))
        self.restored = " ".join(notes) or None

    def preferences(self) -> dict[str, Any]:
        return {**DEFAULTS, **self.prefs.snapshot()}

    # ------------------------------------------------------------------------------------------------------------------ matches
    def _remember(self, match: Match) -> None:
        self.matches[match.id] = match
        self.matches.move_to_end(match.id)
        while len(self.matches) > self.settings.matches_kept:
            old, _ = self.matches.popitem(last=False)
            self.plans.pop(old, None)
            self.thoughts.pop(old, None)

    def _restore_unfinished(self) -> str | None:
        """The newest unfinished match that can really be restored. A damaged one is quarantined (kept, with the reason) and the next one tried."""
        skipped: list[str] = []
        for _ in range(50):
            candidate = self.store.latest_unfinished(tuple(skipped))
            if candidate is None:
                return None
            try:
                match = self.store.load_match(candidate)
            except MatchError as exc:
                self._quarantine(candidate, exc.message)
                continue
            if match is not None and not match.over:
                self._remember(match)
                return candidate
            skipped.append(candidate)
        return None

    def _quarantine(self, match_id: str, reason: str) -> None:
        if self.store.quarantine_match(match_id, reason):
            self.quarantined.append({"id": match_id, "reason": reason})
        self.matches.pop(match_id, None)

    def get(self, match_id: str) -> Match:
        match = self.matches.get(match_id)
        if match is None:
            try:
                match = self.store.load_match(match_id)
            except MatchError as exc:
                self._quarantine(match_id, exc.message)
                raise BadRequest(f"{exc.message} It was moved aside (not deleted).", details={"rule": exc.code}) from exc
            if match is None:
                raise NotFound("That match does not exist.", hint="Start a new match.")
            self._remember(match)
        return match

    def current_match(self) -> Match | None:
        if self.current is None:
            return None
        try:
            return self.get(self.current)
        except (NotFound, BadRequest):
            self.current = None
            return None

    def _require_brain(self) -> SlaiBrain:
        if self.brain is None:
            raise DependencyMissing("The SLAI player is not available.", hint="Start Aether from inside the SLAI folder (see --check).")
        return self.brain

    def _leave(self, match_id: str | None) -> None:
        """The match being left is closed for learning (not counted); one in which nothing happened is not kept."""
        match = self.matches.get(match_id) if match_id else None
        if match is None or match.over:
            return
        if self.brain is not None:
            self.brain.abandon(match.id, match.seats)
        self.plans.pop(match.id, None)
        if match.count == 0:
            self.store.delete_unplayed(match.id)
            self.matches.pop(match.id, None)

    def new_match(self, body: dict[str, Any]) -> Match:
        p = self.preferences()
        mode = body.get("mode", p["mode"])
        side = body.get("side", p["side"])
        first = body.get("first", p["first"])
        level = body.get("npcLevel", p["npc_level"])
        for name, value in (("side", side), ("first", first)):
            if isinstance(value, bool) or value not in R.PLAYERS:
                raise BadRequest(f"'{name}' is 1 (Red) or 2 (Blue).")
        if mode not in MODES:
            raise BadRequest(f"'mode' is one of {', '.join(MODES)}.")
        if level not in NPC.LEVELS:
            raise BadRequest(f"'npcLevel' is one of {', '.join(NPC.LEVELS)}.")
        if mode.endswith("slai"):
            self._require_brain()
        with self.lock:
            self._leave(self.current)
            seed = self.settings.seed or secrets.randbelow(2**31)
            match = Match.new(uuid.uuid4().hex[:12], mode, side, level, first, seed)
            self.prefs.update({"mode": mode, "side": side, "first": first, "npc_level": level})
            self._remember(match)
            self.current = match.id
            self.store.save_match(match)
            return match

    # ------------------------------------------------------------------------------------------------------------------ playing
    def _apply(self, match: Match, action: tuple[str, int]) -> None:
        try:
            done = match.apply(action)
        except MatchError as exc:
            raise match_error(exc) from exc
        if done is not None and self.brain is not None:
            self.brain.observe(match.seats, done.before, tuple(done.actions))

    def _after(self, match: Match) -> None:
        if match.over and match.learning is None and self.brain is not None and any(match.kind(s) == "slai" for s in R.PLAYERS):
            self.plans.pop(match.id, None)
            match.learning = self.brain.finish(match.id, match.state, match.seats)
        self.store.save_match(match)

    def person_action(self, match: Match, kind: Any, arg: Any) -> None:
        with self.lock:
            if match.over:
                raise Conflict("The match is over.")
            if match.to_move != "player":
                raise Conflict("It is not a person's turn.")
            if not isinstance(kind, str) or isinstance(arg, bool) or not isinstance(arg, int):
                raise BadRequest("An action is 'kind' (PLACE, SHIFT, ROTATE, ADVANCE or ATTUNE) and a whole number 'arg'.")
            self._apply(match, (kind, arg))
            self._after(match)

    def _decide(self, match: Match) -> dict[str, Any]:
        state = match.state
        side = state.active
        if match.kind(side) == "npc":
            rng = random.Random(f"aether-npc:{match.seed}:{state.turn}:{side}:{state.left}")
            actions = NPC.choose(R.public_view(state, rng), match.seats[side].get("level", "regular"), rng)
            explanation = None
        else:
            actions, explanation = self._require_brain().decide_turn(match.id, state, match.seats)
            self.thoughts[match.id] = explanation
            match.decisions.append({"turn": state.turn, "side": side, "style": explanation["style"], "ms": explanation["ms"], "stages": explanation["stages"]})
            del match.decisions[:-200]
        return {"turn": state.turn, "side": side, "actions": list(actions), "fresh": True}

    def step(self, match: Match) -> dict[str, Any]:
        """One action of the computer side to move. The turn is decided once and then played action by action."""
        with self.lock:
            if match.over:
                raise Conflict("The match is over.")
            if match.to_move not in ("npc", "slai"):
                raise Conflict("It is a person's turn.")
            state = match.state
            plan = self.plans.get(match.id)
            if (plan is None or plan["turn"] != state.turn or plan["side"] != state.active or not plan["actions"]
                    or R.action_error(state, plan["actions"][0]) is not None):
                plan = self.plans[match.id] = self._decide(match)
            fresh = plan.pop("fresh", False)
            action = plan["actions"].pop(0)
            self._apply(match, action)
            self._after(match)
            return {"kind": action[0], "arg": action[1], "side": plan["side"], "decided": fresh}

    def auto(self, match: Match, turns: int) -> int:
        """Play a match between two computer seats forward by at most ``turns`` turns."""
        with self.lock:
            if match.person_sides():
                raise Conflict("This match has a person at the table.")
            start = match.state.turn
            while not match.over and match.state.turn < start + turns:
                self.step(match)
            return match.state.turn - start

    def resign(self, match: Match, side: Any) -> None:
        with self.lock:
            persons = match.person_sides()
            if side is None and len(persons) == 1:
                side = persons[0]
            if side not in persons:
                raise Conflict("Only a person can resign.")
            try:
                match.resign(side)
            except MatchError as exc:
                raise match_error(exc) from exc
            self.plans.pop(match.id, None)
            self._after(match)

    def advice(self, match: Match) -> dict[str, Any]:
        """What the SLAI player would do in a person's place. Public information only; nothing is learned from it."""
        brain = self._require_brain()
        with self.lock:
            if match.over or match.to_move != "player":
                raise Conflict("Advice is for a person's turn.")
            state = match.state
            rng_state = brain.rng.getstate()
            try:
                actions, explanation = brain.decide_turn(match.id, state, match.seats, advice=True)
            finally:
                brain.rng.setstate(rng_state)
            words = []
            preview = state
            for action in actions:
                words.append(R.describe(preview, action).replace(R.NAMES[state.active] + " ", ""))
                preview = R.apply(preview, action)
                if preview.winner or preview.turn != state.turn:
                    break
            return {"actions": [{"kind": k, "arg": a} for k, a in actions], "text": words, "explanation": explanation}

    def remove(self, match_id: str) -> None:
        with self.lock:
            match = self.get(match_id)
            if not match.over and self.brain is not None:
                self.brain.abandon(match.id, match.seats)
            self.matches.pop(match_id, None)
            self.plans.pop(match_id, None)
            self.thoughts.pop(match_id, None)
            self.store.db.execute("DELETE FROM matches WHERE id = ?", (match_id,))
            if self.current == match_id:
                self.current = None

    # ------------------------------------------------------------------------------------------------------------------ views
    def view(self, match: Match, since: int = 0) -> dict[str, Any]:
        out = match.view(since=since)
        out["thought"] = self.thoughts.get(match.id)
        out["current"] = self.current == match.id
        return out

    def scoreboard(self, limit: int = 12) -> dict[str, Any]:
        return {"history": self.store.history(limit), "tally": self.store.tally()}

    def apply_prefs(self) -> None:
        p = self.preferences()
        if self.brain is not None:
            self.brain.set_think(p["think"])
            if p["learning"] != self.learner.mode:
                self.learner.set_mode(p["learning"])

    def slai_summary(self) -> dict[str, Any]:
        if self.brain is None:
            return {"available": False, "learning": self.learner.status(), "agents": None}
        agents = self.bridge.status()
        down = {k: v["error"] for k, v in agents["agents"].items() if v["state"] != "ready"}
        return {"available": True, "learning": self.learner.status(), "ready": agents["ready"], "total": agents["total"], "unavailable": down, "weights": self.weights_source}

    def bootstrap(self) -> dict[str, Any]:
        current = self.current_match()
        return {"app": {"name": TITLE, "version": __version__, "slai": slai.status(self.root)}, "prefs": self.preferences(),
                "recovered": self.prefs.recovered, "restored": self.restored,
                "modes": [{"key": k, "label": MODE_LABELS[k]} for k in MODES], "npcLevels": [{"key": k, "label": NPC.LEVEL_LABELS[k]} for k in NPC.LEVELS],
                "thinkLevels": list(THINK), "styles": [{"key": k, "label": v} for k, v in STYLE_LABELS.items()],
                "rules": {"version": R.RULES_VERSION, "size": R.SIZE, "resonators": R.RESONATORS, "wellsToWin": R.WELLS_TO_WIN, "actionsPerTurn": R.ACTIONS_PER_TURN,
                          "maxTurns": R.MAX_TURNS, "actions": list(R.ACTION_KINDS)},
                "slai": self.slai_summary(), "current": None if current is None else self.view(current), "scoreboard": self.scoreboard(),
                "limits": {"maxAutoTurns": self.settings.max_auto_turns}, "storage": {"dataDir": str(self.settings.data_dir)}}

    def close(self) -> None:
        try:
            if self.brain is not None and self.learner.active():
                for match in list(self.matches.values()):
                    if not match.over:
                        self.brain.abandon(match.id, match.seats)
                self.learner.flush()
            self.bridge.close()
        finally:
            self.learner.close()
            self.store.close()


def build_server(settings: Settings, token: str, *, root: Path | None, client_dir: Path | None = None, host: str = "127.0.0.1", port_fallback: bool = False,
                 bridge: SlaiBridge | None = None, start_agents: bool = True) -> tuple[LocalServer, AetherApp]:
    """The server and the application. ``bridge`` is a seam for tests; the application itself always uses the real one."""
    from .routes import router

    app = AetherApp(settings, root, bridge=bridge, start_agents=start_agents)
    options = ServerOptions(token=token, client_dir=client_dir or HERE / "dist", host=host, port=settings.port, tools_web_dir=slai.applications_dir() / "tools" / "web",
                            asset_dirs=(HERE / "assets", slai.shared_assets_dir()), max_body_bytes=settings.max_request_bytes)
    try:
        server = listen(lambda port: LocalServer(app, Identity(SLUG, TITLE), router, replace(options, port=settings.port if port is None else port)), settings.port, fallback=port_fallback)
    except OSError:
        app.close()
        raise
    return server, app


def _fail(message: str, code: int, args: argparse.Namespace) -> int:
    print(message, file=sys.stderr)
    if args.ready_line:
        announce_error(SLUG, message)
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m applications.aether", description=f"{TITLE} Shift: tactical spatial warfare, on SLAI.")
    add_server_arguments(parser, title=TITLE, default_port=DEFAULT_PORT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="report whether this installation can run Aether (Python, packages, SLAI services, agents, web client) and exit; 0 when it can")
    modes.add_argument("--build", action="store_true", help="build the web client (npm run build) and exit")
    modes.add_argument("--dev", action="store_true", help="development start: rebuild the web client first when it is missing or older than its sources")
    args = parser.parse_args(argv)
    if refuse_remote_host(args.host, TITLE, "your matches"):
        return 2
    root = slai.activate(slai.find_slai_root(args.slai_root))
    # Paths given on the command line are relative to where the command was typed ...
    for name in ("config", "data_dir", "client_dir"):
        value = getattr(args, name, None)
        if value:
            setattr(args, name, str(Path(value).resolve()))
    # ... but several SLAI agents open their configuration and models relative to the SLAI folder, so Aether runs from there.
    if root is not None:
        os.chdir(root)
    client_dir = Path(args.client_dir) if args.client_dir else HERE / "dist"
    try:
        if args.check:
            try:
                check_dir: Path | None = load_settings(args.config, args.data_dir, args.port).data_dir
            except (ValueError, OSError):
                check_dir = None                                                   # an unreadable configuration is its own problem; the other checks still run
            findings = ST.check_environment(root, client_dir, data_dir=check_dir)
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
                               details={"check": "python -m applications.aether --check"})
        settings = load_settings(args.config, args.data_dir, args.port)
        token = args.token or secrets.token_urlsafe(32)
        print("Starting the SLAI agents ...", flush=True)
        server, app = build_server(settings, token, root=root, client_dir=client_dir, host=args.host, port_fallback=args.port_fallback)
    except ValueError as exc:
        return _fail(str(exc), 2, args)
    except AppError as exc:
        return _fail(f"{exc.message} {exc.hint or ''}".strip(), 1, args)
    except OSError as exc:
        return _fail(f"{TITLE} could not start: {exc.strerror or exc}. Is another copy already running? Try --port.", 1, args)
    notes = [n for n in (settings.note, app.restored, app.prefs.recovered) if n]
    stale = ST.check_client(HERE, client_dir)
    if stale.status == "warn":
        notes.append(f"{stale.detail}. {stale.fix}")
    down = [f"{k}: {v['error']}" for k, v in app.bridge.status()["agents"].items() if v["state"] == "unavailable"]
    if down:
        notes.append("SLAI agents that did not load (their stages use the fallback and say so): " + "; ".join(x[:110] for x in down))
    details = [("Data", str(settings.data_dir)), ("SLAI", str(root) if root else "not found"), ("Config", str(settings.config_path)),
               ("Learning", app.learner.mode + ("" if app.learner.active() or app.learner.mode == "off" else f" (unavailable: {app.learner.error})"))]
    return serve(server, title=TITLE, version=__version__, url=f"http://127.0.0.1:{server.port}/?token={token}", details=details, notes=notes, open_browser=not args.no_browser,
                 on_close=app.close, slug=SLUG, token=token, ready_line=args.ready_line, exit_with_parent=args.exit_on_stdin_close)

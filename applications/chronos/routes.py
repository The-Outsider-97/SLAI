"""Chronos's HTTP API. Handlers are thin: they check arguments, take the application lock and call the match, the store or the SLAI player."""
from __future__ import annotations

import json
from typing import Any

from ..tools.errors import BadRequest, Conflict, DependencyMissing
from ..tools.server import Request, Response, Router, file_response, ok
from . import model3d as M3
from . import rules as R
from .app import ChronosApp, rule_error
from .match import Match
from .preferences import DEFAULTS

router = Router()


def side_of(body: dict[str, Any], match: Match) -> int:
    side = body.get("side")
    if isinstance(side, bool) or not isinstance(side, int) or side not in (0, 1):
        persons = match.person_sides()
        if len(persons) == 1 and side is None:
            return persons[0]
        raise BadRequest("'side' is 0 (Player 1) or 1 (Player 2).")
    return side


def played(app: ChronosApp, m: Match, records: list[dict[str, Any]], viewer: int | None) -> dict[str, Any]:
    first = records[0]["turn"] if records else m.turn
    start = next((i for i, r in enumerate(m.history) if r["turn"] >= first), len(m.history)) if records else len(m.history)
    return {"match": app.view(m, viewer, history_from=max(0, start)), "turnsPlayed": len(records)}


# ---------------------------------------------------------------------------------------------------------------------- state
@router.route("GET", "/api/bootstrap")
def bootstrap(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        return app.bootstrap()


@router.route("GET", "/api/matches")
def matches(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        return {"matches": app.store.recent(req.int_query("limit", 40, 1, 200)), "scoreboard": app.store.scoreboard()}


@router.route("POST", "/api/matches")
def new_match(app: ChronosApp, req: Request) -> Any:
    body = req.json()
    with app.lock:
        m = app.new_match(body)
        persons = m.person_sides()
        viewer = persons[0] if persons else None
        return {"match": app.view(m, viewer)}


@router.route("GET", "/api/matches/current")
def current(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        m = app.current_match()
        if m is None:
            return {"match": None}
        persons = m.person_sides()
        return {"match": app.view(m, persons[0] if persons else None)}


@router.route("GET", "/api/matches/{id}")
def one(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        m = app.get(req.params["id"])
        persons = m.person_sides()
        return {"match": app.view(m, persons[0] if persons else None, history_from=req.int_query("from", 0, 0, 100000))}


@router.route("DELETE", "/api/matches/{id}")
def remove(app: ChronosApp, req: Request) -> Any:
    app.remove(req.params["id"])
    return {"removed": req.params["id"]}


@router.route("POST", "/api/matches/{id}/select")
def select(app: ChronosApp, req: Request) -> Any:
    """Make an earlier game the current one again (to carry on playing it, or to replay it)."""
    with app.lock:
        m = app.get(req.params["id"])
        app.current = m.id
        persons = m.person_sides()
        return {"match": app.view(m, persons[0] if persons else None)}


# ---------------------------------------------------------------------------------------------------------------------- playing
@router.route("GET", "/api/matches/{id}/formations")
def formations(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        m = app.get(req.params["id"])
        persons = m.person_sides()
        if len(persons) != 1:
            raise Conflict("The formation editor is for a person's seat.")
        side = persons[0]
        return {"armies": [{"scouts": s, "cavalry": c, "wardens": m.rules.capacity - 1 - s - c, "label": R.army_label(m.rules.capacity, (s, c)),
                            "kinds": [R.KIND_NAMES[k] for k in R.army_kinds(m.rules.capacity, s, c)],
                            "predefined": [{"key": key, "label": label, "pieces": R.formation_view(m.rules, side, R.formation_tiles(m.rules, side, key, (s, c)))}
                                           for key, label in zip(R.FORMATION_NAMES[:-1], R.FORMATION_LABELS[:-1])]} for s, c in R.army_options(m.rules)],
                "saved": app.store.formations(m.rules, side), "zone": list(R.deployment_zone(m.rules, side)), "capacity": m.rules.capacity, "rows": m.rules.rows,
                "cavalry": m.rules.cavalry}


@router.route("PUT", "/api/matches/{id}/formations")
def save_formation(app: ChronosApp, req: Request) -> Any:
    body = req.json()
    with app.lock:
        m = app.get(req.params["id"])
        side = side_of(body, m)
        if m.phase != "deployment" or m.kind(side) != "player":
            raise Conflict("Custom formations can be edited before deployment.")
        try:
            tiles = R.parse_formation(m.rules, side, body.get("pieces"))
            app.store.save_formation(body.get("name"), m.rules, side, tiles, army=(body.get("scouts", R.CLASSIC_SCOUTS), body.get("cavalry", 0)), previous=body.get("previous"))
        except R.RuleError as exc:
            raise rule_error(exc) from exc
        return {"saved": app.store.formations(m.rules, side)}


@router.route("POST", "/api/matches/{id}/deployment")
def deployment(app: ChronosApp, req: Request) -> Any:
    body = req.json()
    with app.lock:
        m = app.get(req.params["id"])
        side = side_of(body, m)
        app.human_deployment(m, side, body)
        return {"match": app.view(m, side)}


@router.route("POST", "/api/matches/{id}/plan")
def plan(app: ChronosApp, req: Request) -> Any:
    body = req.json()
    with app.lock:
        m = app.get(req.params["id"])
        side = side_of(body, m)
        records = app.human_plan(m, side, body.get("plan"))
        return played(app, m, records, side)


@router.route("POST", "/api/matches/{id}/choice")
def choice(app: ChronosApp, req: Request) -> Any:
    body = req.json()
    with app.lock:
        m = app.get(req.params["id"])
        side = side_of(body, m)
        text = body.get("choice")
        if not isinstance(text, str):
            raise BadRequest("'choice' is 'continue' or 'stop'.")
        records = app.human_choice(m, side, text)
        return played(app, m, records, side)


@router.route("POST", "/api/matches/{id}/step")
def step(app: ChronosApp, req: Request) -> Any:
    """Play one turn between two computer seats (NPC v. SLAI). With a person at the table the person's plan is what the turn waits for."""
    with app.lock:
        m = app.get(req.params["id"])
        if m.person_sides():
            raise Conflict("This game has a person at the table: plan your turn instead.")
        return played(app, m, app.advance(m, turns=1), None)


@router.route("POST", "/api/matches/{id}/auto")
def auto(app: ChronosApp, req: Request) -> Any:
    body = req.json()
    n = body.get("turns", 1)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise BadRequest("'turns' is a whole number of at least 1.")
    with app.lock:
        m = app.get(req.params["id"])
        if m.person_sides():
            raise Conflict("This game has a person at the table.")
        return played(app, m, app.advance(m, turns=min(n, app.settings.max_auto_turns)), None)


@router.route("POST", "/api/matches/{id}/resign")
def resign(app: ChronosApp, req: Request) -> Any:
    body = req.json()
    with app.lock:
        m = app.get(req.params["id"])
        side = side_of(body, m)
        if m.kind(side) != "player":
            raise Conflict("Only a person can resign.")
        app.resign(m, side)
        return {"match": app.view(m, side, history_from=max(0, len(m.history) - 1))}


@router.route("POST", "/api/matches/{id}/advice")
def advice(app: ChronosApp, req: Request) -> Any:
    """What the SLAI player would play in a person's seat (public information only; it does not train on this)."""
    body = req.json()
    with app.lock:
        m = app.get(req.params["id"])
        return app.advice(m, side_of(body, m))


@router.route("GET", "/api/matches/{id}/export")
def export(app: ChronosApp, req: Request) -> Response:
    with app.lock:
        m = app.get(req.params["id"])
        if not m.over:
            raise Conflict("A completed match can be exported. In-progress matches are saved privately; their random seed must stay secret.")
        body = json.dumps({"format": "chronos.game.v1", "game": m.to_json()}, indent=1).encode("utf-8")
    return file_response(body, f"chronos-{m.id}.json", "application/json")


# ---------------------------------------------------------------------------------------------------------------------- SLAI
@router.route("GET", "/api/slai")
def slai_status(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        if app.brain is None:
            return {"available": False}
        return {"available": True, **app.brain.status()}


@router.route("PUT", "/api/learning")
def learning(app: ChronosApp, req: Request) -> Any:
    body = req.json()
    mode = body.get("mode")
    if mode not in ("off", "evaluate", "train"):
        raise BadRequest("'mode' is off, evaluate or train.")
    with app.lock:
        app.prefs.update({"learning": mode})
        app.apply_prefs()
        return app.learner.status()


@router.route("POST", "/api/learning/flush")
def flush(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        return {"flushed": app.learner.flush(), "status": app.learner.status()}


@router.route("GET", "/api/opponents")
def opponents(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        if app.brain is None:
            return {"models": {}}
        stored = app.store.models()
        live = {k: m.view() for k, m in app.brain.book.models.items()}
        return {"models": {**{k: {"key": k, "stored": True} for k in stored}, **live}}


@router.route("DELETE", "/api/opponents")
def forget(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        app.store.reset_models()
        if app.brain is not None:
            app.brain.book.models.clear()
        return {"reset": True}


# ---------------------------------------------------------------------------------------------------------------------- settings and storage
@router.route("GET", "/api/prefs")
def prefs(app: ChronosApp, req: Request) -> Any:
    return {**DEFAULTS, **app.prefs.snapshot()}


@router.route("PUT", "/api/prefs")
def save_prefs(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        app.prefs.update(req.json())
        app.apply_prefs()
        return {**DEFAULTS, **app.prefs.snapshot()}


@router.route("GET", "/api/backups")
def backups(app: ChronosApp, req: Request) -> Any:
    folder = app.store.db.backups_dir
    return [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(folder.glob("*.sqlite3"))] if folder and folder.is_dir() else []


@router.route("POST", "/api/backups")
def backup(app: ChronosApp, req: Request) -> Any:
    with app.lock:
        path = app.store.backup("manual")
    return {"name": path.name}


# ---------------------------------------------------------------------------------------------------------------------- 3D models
_packs: dict[tuple[str, int], dict[str, Any]] = {}


def _pack(kind: str, style: str, size: int = 0) -> dict[str, Any]:
    """The board or piece pack for the 3D view, built once from the .sgeo files (see ``model3d.py``) and kept."""
    key = (f"{kind}:{style}", size)
    if key not in _packs:
        try:
            _packs[key] = M3.board_pack(style, size) if kind == "board" else M3.pieces_pack(style)
        except M3.ModelError as exc:
            raise BadRequest(str(exc)) from exc
        except ImportError as exc:
            raise DependencyMissing("The 3D view needs SLAI's SGEO reader (src/utils/sgeo.py), which could not be imported. Chronos can still be played in 2D.") from exc
    return _packs[key]


def _cached(data: dict[str, Any]) -> Response:
    response = ok(data)
    response.headers["Cache-Control"] = "private, max-age=600"
    return response


@router.route("GET", "/api/models")
def models(app: ChronosApp, req: Request) -> Any:
    return {"styles": M3.styles(), "sizes": list(R.SIZES), "available": M3.available(), "directory": str(M3.M.default_dir())}


@router.route("GET", "/api/models/{style}/board/{size}")
def model_board(app: ChronosApp, req: Request) -> Response:
    try:
        size = int(req.params["size"])
    except ValueError as exc:
        raise BadRequest("The board size is a whole number.") from exc
    return _cached(_pack("board", req.params["style"], size))


@router.route("GET", "/api/models/{style}/pieces")
def model_pieces(app: ChronosApp, req: Request) -> Response:
    return _cached(_pack("pieces", req.params["style"]))

"""Aether's HTTP API. Handlers are thin: they check arguments, take the application lock and call the match, the store or the SLAI player."""
from __future__ import annotations

import json
from typing import Any

from ..tools.errors import BadRequest
from ..tools.server import Request, Response, Router, file_response
from .app import AetherApp
from .learner import MODES as LEARNING_MODES

router = Router()


def _since(req: Request, body: dict[str, Any]) -> int:
    value = body.get("since", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BadRequest("'since' is the number of the last log line already shown.")
    return value


# ---------------------------------------------------------------------------------------------------------------------- state
@router.route("GET", "/api/bootstrap")
def bootstrap(app: AetherApp, req: Request) -> Any:
    with app.lock:
        return app.bootstrap()


@router.route("GET", "/api/matches")
def matches(app: AetherApp, req: Request) -> Any:
    with app.lock:
        return app.scoreboard(req.int_query("limit", 12, 1, 200))


@router.route("POST", "/api/matches")
def new_match(app: AetherApp, req: Request) -> Any:
    body = req.json()
    with app.lock:
        match = app.new_match(body)
        return {"match": app.view(match)}


@router.route("GET", "/api/matches/current")
def current(app: AetherApp, req: Request) -> Any:
    with app.lock:
        match = app.current_match()
        return {"match": None if match is None else app.view(match)}


@router.route("GET", "/api/matches/{id}")
def one(app: AetherApp, req: Request) -> Any:
    with app.lock:
        return {"match": app.view(app.get(req.params["id"]), req.int_query("since", 0, 0, 10**9))}


@router.route("DELETE", "/api/matches/{id}")
def remove(app: AetherApp, req: Request) -> Any:
    app.remove(req.params["id"])
    return {"removed": req.params["id"]}


@router.route("POST", "/api/matches/{id}/select")
def select(app: AetherApp, req: Request) -> Any:
    """Make an earlier match the current one again."""
    with app.lock:
        match = app.get(req.params["id"])
        app.current = match.id
        return {"match": app.view(match)}


# ---------------------------------------------------------------------------------------------------------------------- playing
@router.route("POST", "/api/matches/{id}/action")
def action(app: AetherApp, req: Request) -> Any:
    body = req.json()
    with app.lock:
        match = app.get(req.params["id"])
        since = _since(req, body)
        app.person_action(match, body.get("kind"), body.get("arg"))
        return {"match": app.view(match, since)}


@router.route("POST", "/api/matches/{id}/step")
def step(app: AetherApp, req: Request) -> Any:
    """One action of the computer side to move."""
    body = req.json()
    with app.lock:
        match = app.get(req.params["id"])
        since = _since(req, body)
        played = app.step(match)
        return {"match": app.view(match, since), "played": played}


@router.route("POST", "/api/matches/{id}/auto")
def auto(app: AetherApp, req: Request) -> Any:
    body = req.json()
    turns = body.get("turns", 1)
    if isinstance(turns, bool) or not isinstance(turns, int) or turns < 1:
        raise BadRequest("'turns' is a whole number of at least 1.")
    with app.lock:
        match = app.get(req.params["id"])
        since = _since(req, body)
        count = app.auto(match, min(turns, app.settings.max_auto_turns))
        return {"match": app.view(match, since), "turnsPlayed": count}


@router.route("POST", "/api/matches/{id}/resign")
def resign(app: AetherApp, req: Request) -> Any:
    body = req.json()
    with app.lock:
        match = app.get(req.params["id"])
        since = _since(req, body)
        app.resign(match, body.get("side"))
        return {"match": app.view(match, since)}


@router.route("POST", "/api/matches/{id}/advice")
def advice(app: AetherApp, req: Request) -> Any:
    with app.lock:
        return app.advice(app.get(req.params["id"]))


@router.route("GET", "/api/matches/{id}/export")
def export(app: AetherApp, req: Request) -> Response:
    with app.lock:
        match = app.get(req.params["id"])
        body = json.dumps({"format": "aether.match.v1", "match": match.to_json()}, indent=1).encode("utf-8")
    return file_response(body, f"aether-{match.id}.json", "application/json")


# ---------------------------------------------------------------------------------------------------------------------- SLAI
@router.route("GET", "/api/slai")
def slai_status(app: AetherApp, req: Request) -> Any:
    with app.lock:
        if app.brain is None:
            return {"available": False}
        return {"available": True, "weights": app.weights_source, **app.brain.status()}


@router.route("PUT", "/api/learning")
def learning(app: AetherApp, req: Request) -> Any:
    mode = req.json().get("mode")
    if mode not in LEARNING_MODES:
        raise BadRequest("'mode' is off, evaluate or train.")
    with app.lock:
        app.prefs.update({"learning": mode})
        app.apply_prefs()
        return app.learner.status()


@router.route("POST", "/api/learning/flush")
def flush(app: AetherApp, req: Request) -> Any:
    with app.lock:
        return {"flushed": app.learner.flush(), "status": app.learner.status()}


@router.route("GET", "/api/learning/audit")
def audit(app: AetherApp, req: Request) -> Any:
    """Verify the tamper-evident record of what changed the SLAI player."""
    path = app.settings.data_dir / "learning" / "audit.jsonl"
    with app.lock:
        if app.brain is None or not path.is_file():
            return {"present": False}
        return {"present": True, **app.bridge.verify_audit(path)}


@router.route("GET", "/api/opponents")
def opponents(app: AetherApp, req: Request) -> Any:
    with app.lock:
        if app.brain is None:
            return {"models": {}}
        for key in app.store.models():
            app.brain.book.get(key)
        return {"models": {k: m.view() for k, m in app.brain.book.models.items()}}


@router.route("DELETE", "/api/opponents")
def forget(app: AetherApp, req: Request) -> Any:
    with app.lock:
        app.store.reset_models()
        if app.brain is not None:
            app.brain.book.forget()
        return {"reset": True}


# ---------------------------------------------------------------------------------------------------------------------- settings and storage
@router.route("GET", "/api/prefs")
def prefs(app: AetherApp, req: Request) -> Any:
    return app.preferences()


@router.route("PUT", "/api/prefs")
def save_prefs(app: AetherApp, req: Request) -> Any:
    with app.lock:
        app.prefs.update(req.json())
        app.apply_prefs()
        return app.preferences()


@router.route("POST", "/api/backups")
def backup(app: AetherApp, req: Request) -> Any:
    with app.lock:
        path = app.store.backup("manual")
    return {"name": path.name}

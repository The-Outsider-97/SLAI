"""One tutoring session: lifecycle, current exercise, help used, revision and expiry.

A session is JSON data.  It keeps outcomes and exercise references, never the learner's answers.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any, Optional

from .pedagogy_types import MODES, PedagogySettings
from .utils.pedagogy_errors import PedagogyLimitError, PedagogyStateError, ReplayError, StaleRevisionError
from .utils.pedagogy_helpers import iso, new_id


def new_session(settings: PedagogySettings, tenant: str, principal: Optional[str], mode: str, curriculum: Mapping[str, Any], exercises: Mapping[str, Any], *, now: float, persist: bool,
                retention_goal_days: Optional[float], accommodations: list[str], states: Mapping[str, Any]) -> dict[str, Any]:
    if mode not in MODES:
        raise PedagogyStateError("Unknown session mode")
    return {"schema": "slai.pedagogy.session.v1", "session_id": new_id("ped"), "tenant_id": tenant, "principal": principal, "persist": persist, "status": "active", "revision": 1, "mode": mode,
            "created_at": now, "expires_at": now + settings.limits.session_lifetime_seconds, "settings": settings.values.as_dict(), "curriculum": dict(curriculum), "exercises": dict(exercises), "states": dict(states),
            "retention_goal_days": retention_goal_days, "accommodations": accommodations, "current": None, "queue": [], "attempts": 0, "history": [], "replies": {}}


def require(session: Mapping[str, Any], now: float, *, status: str = "active") -> None:
    if now >= session["expires_at"]:
        raise PedagogyStateError("The session has expired")
    if session["status"] != status:
        raise PedagogyStateError("The session is in another state", context={"status": session["status"], "required": status})


def check_revision(session: Mapping[str, Any], expected: int) -> None:
    if expected != session["revision"]:
        raise StaleRevisionError("The session has changed since it was read", context={"expected": expected, "current": session["revision"]})


def replayed(session: Mapping[str, Any], key: Optional[str], request_digest: str) -> Optional[dict[str, Any]]:
    held = session["replies"].get(key) if key is not None else None
    if held is None:
        return None
    if held["request"] != request_digest:
        raise ReplayError("This attempt or idempotency key was used for something else")
    return {**held["result"], "idempotent_replay": True}


def remember(session: dict[str, Any], key: Optional[str], request_digest: str, result: Mapping[str, Any], maximum: int) -> None:
    if key is not None:
        session["replies"] = dict([*session["replies"].items(), (key, {"request": request_digest, "result": dict(result)})][-maximum:])


def present(session: dict[str, Any], ref: str, action: str, now: float) -> None:
    """Make one exercise current. Its help and tries start at zero."""
    session["current"] = {"ref": ref, "action": action, "hints": 0, "tries": 0, "counted": False, "since": now}


def current(session: Mapping[str, Any], item_id: Optional[str] = None) -> dict[str, Any]:
    held = session["current"]
    if held is None or (item_id is not None and held["ref"].split("@")[0] != item_id):
        raise PedagogyStateError("This exercise is not the current one")
    return dict(held)


def count_attempt(session: dict[str, Any], settings: PedagogySettings) -> None:
    if session["attempts"] >= settings.limits.max_attempts:
        raise PedagogyLimitError("The session has reached its number of attempts")
    session["attempts"] += 1


def log(session: dict[str, Any], event: str, now: float, maximum: int, **details: Any) -> None:
    session["history"] = [*session["history"], {"at": now, "event": event, **details}][-maximum:]


def view(session: Mapping[str, Any]) -> dict[str, Any]:
    """Status without estimates, keys or learner reference."""
    held = session["current"]
    return {"session_id": session["session_id"], "status": session["status"], "revision": session["revision"], "mode": session["mode"], "created_at": iso(session["created_at"]), "expires_at": iso(session["expires_at"]),
            "attempts": session["attempts"], "stored": session["persist"], "current": None if held is None else {"item_id": held["ref"].split("@")[0], "hints_used": held["hints"], "tries": held["tries"]}}


__all__ = ["check_revision", "count_attempt", "current", "log", "new_session", "present", "remember", "replayed", "require", "view"]

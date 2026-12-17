"""HTTP operations. Handlers only translate: every decision is made by SLAI Communication."""
from __future__ import annotations

import functools
import hashlib
import hmac
import http.cookies
from typing import Any, Callable

from src.communication.communication_types import CommunicationIntegrityError

from ..tools.errors import AppError, BadRequest, Conflict, Forbidden, Unauthorized
from ..tools.server import Request, Response, Router, file_response, ok

ROUTER = Router()
SESSION_COOKIE = "slai_cc_session"
PROOF_HEADER = "x-slai-cc-proof"
FILTERS = ("agent", "sender", "recipient", "session", "task", "correlation", "kind", "classification", "record_id",
           "since", "until", "order")


class IntegrityFailure(AppError):
    status, code = 500, "integrity_failure"


class SessionExpired(Unauthorized):
    code = "session_expired"


def _session_cookie(request: Request) -> str | None:
    jar = http.cookies.SimpleCookie()
    try:
        jar.load(request.headers.get("cookie", ""))
    except http.cookies.CookieError:
        return None
    morsel = jar.get(SESSION_COOKIE)
    return morsel.value if morsel and morsel.value else None


def _proof(app: Any, token: str) -> str:
    return hmac.new(app.proof_key, token.encode("utf-8"), hashlib.sha256).hexdigest()


def _token(app: Any, request: Request) -> str | None:
    """The session token, only when cookie and page proof agree.

    Cookies are shared by every port of 127.0.0.1, so another local server the
    browser visits receives them. The proof header lives only in this page's
    origin-scoped storage; neither half is usable alone.
    """
    token = _session_cookie(request)
    offered = request.headers.get(PROOF_HEADER, "")
    if token is None or not hmac.compare_digest(_proof(app, token).encode(), offered.encode("utf-8")):
        return None
    return token


def _require(app: Any, request: Request) -> str:
    token = _token(app, request)
    if token is None:
        raise SessionExpired("Sign in to continue.")
    return token


def _cookie(value: str, *, max_age: int) -> str:
    return f"{SESSION_COOKIE}={value}; Path=/api; HttpOnly; SameSite=Strict; Max-Age={max_age}"


def _text(body: dict, key: str, *, limit: int = 1024, optional: bool = False) -> Any:
    value = body.get(key)
    if value is None and optional:
        return None
    if not isinstance(value, str) or not 1 <= len(value) <= limit:
        raise BadRequest(f"'{key}' is required")
    return value


def route(method: str, pattern: str) -> Callable:
    """Register a handler and map Communication's refusals to stable client errors (never to storage errors)."""
    def decorate(handler: Callable) -> Callable:
        @functools.wraps(handler)
        def guarded(app: Any, request: Request) -> Any:
            try:
                return handler(app, request)
            except AppError:
                raise
            except CommunicationIntegrityError as exc:
                raise IntegrityFailure("Protected data failed verification. Stop and ask the operator to run verify.") from exc
            except PermissionError as exc:
                token = _token(app, request)
                if token is not None:
                    try:
                        app.journal.session_info(token)
                    except PermissionError:
                        raise SessionExpired("Your session has ended. Sign in again.") from exc
                raise Forbidden(str(exc) or "Not permitted.") from exc
            except FileExistsError as exc:
                raise Conflict("That already exists.") from exc
            except KeyError as exc:
                raise BadRequest("Unknown item or missing parameter.") from exc
            except (ValueError, TypeError) as exc:
                raise BadRequest(str(exc) if isinstance(exc, ValueError) else "Invalid parameters.") from exc
        ROUTER.add(method, pattern, guarded)
        return guarded
    return decorate


# -- session ------------------------------------------------------------------------------------------
@route("GET", "/api/state")
def state(app: Any, request: Request) -> Any:
    token = _token(app, request)
    if token is None:
        return {"signed_in": False}
    try:
        return {"signed_in": True, **app.journal.session_info(token)}
    except PermissionError:
        return Response(200, ok({"signed_in": False}).body, cookies=[_cookie("", max_age=0)])


@route("POST", "/api/login")
def login(app: Any, request: Request) -> Any:
    body = request.json(limit=16 * 1024)
    user, password = _text(body, "user", limit=48), _text(body, "password")
    identity = _text(body, "identity_token", limit=8192, optional=True)
    previous = _session_cookie(request)
    try:
        session = app.journal.login(user, password, identity_token=identity)
    except PermissionError as exc:
        # One message for unknown user, wrong passphrase, throttling and revocation: nothing to enumerate.
        raise Unauthorized("Sign-in was not accepted. After repeated failures, wait before trying again.") from exc
    if previous:
        try:
            app.journal.logout(previous)
        except PermissionError:
            pass
    token = session.pop("token")
    session.pop("expires", None)
    return Response(200, ok({"signed_in": True, "proof": _proof(app, token), **session}).body,
                    cookies=[_cookie(token, max_age=8 * 3600)])


@route("POST", "/api/logout")
def logout(app: Any, request: Request) -> Any:
    request.json()
    token = _token(app, request)
    if token:
        try:
            app.journal.logout(token)
        except PermissionError:
            pass
    return Response(200, ok({"signed_in": False}).body, cookies=[_cookie("", max_age=0)])


@route("POST", "/api/password")
def password(app: Any, request: Request) -> Any:
    body = request.json(limit=16 * 1024)
    try:
        app.journal.change_password(_text(body, "user", limit=48), _text(body, "password"), _text(body, "new_password"),
                                    identity_token=_text(body, "identity_token", limit=8192, optional=True))
    except PermissionError as exc:
        raise Unauthorized("The current passphrase was not accepted.") from exc
    return Response(200, ok({"signed_in": False}).body, cookies=[_cookie("", max_age=0)])


# -- records ------------------------------------------------------------------------------------------
def _filters(values: dict) -> dict:
    result = {}
    for key in FILTERS:
        value = values.get(key)
        if value not in (None, ""):
            if not isinstance(value, str) or len(value) > 128:
                raise BadRequest(f"'{key}' is not valid")
            result[key] = value
    return result


@route("GET", "/api/records")
def records(app: Any, request: Request) -> Any:
    token = _require(app, request)
    return app.journal.search(token, limit=request.int_query("limit", 50, 1, 200),
                              after=request.str_query("after") or None, authorize_read=app.authorize_read,
                              **_filters(request.query))


@route("POST", "/api/export")
def export(app: Any, request: Request) -> Any:
    token = _require(app, request)
    body = request.json(limit=16 * 1024)
    filters = body.get("filters", {})
    if not isinstance(filters, dict):
        raise BadRequest("'filters' must be an object")
    result = app.journal.export(token, _text(body, "passphrase"), authorize_read=app.authorize_read,
                                **_filters(filters))
    response = file_response(result["package"], "slai-communication-export.sldc", "application/octet-stream")
    response.headers["X-SLAI-Records"] = str(result["count"])
    return response


@route("GET", "/api/audit")
def audit(app: Any, request: Request) -> Any:
    token = _require(app, request)
    return app.journal.session_audit(token, limit=request.int_query("limit", 50, 1, 200),
                                     after=request.str_query("after") or None)


# -- administration -----------------------------------------------------------------------------------
@route("GET", "/api/admin/overview")
def overview(app: Any, request: Request) -> Any:
    return app.admin(_require(app, request)).overview()


@route("POST", "/api/admin/request")
def admin_request(app: Any, request: Request) -> Any:
    token = _require(app, request)
    body = request.json(limit=64 * 1024)
    parameters = body.get("parameters", {})
    if not isinstance(parameters, dict) or "password" in parameters:
        raise BadRequest("Approval requests carry parameters without passwords")
    return {"approval_id": app.admin(token).request(_text(body, "action", limit=64), parameters)}


@route("POST", "/api/admin/{decision}")
def admin_action(app: Any, request: Request) -> Any:
    token = _require(app, request)
    body = request.json(limit=64 * 1024)
    admin = app.admin(token)
    decision = request.params["decision"]
    if decision == "approve":
        admin.approve(_text(body, "approval_id", limit=32))
        return {}
    if decision == "cancel":
        admin.cancel(_text(body, "approval_id", limit=32))
        return {}
    if decision == "verify":
        return admin.verify()
    if decision == "perform":
        parameters = body.get("parameters", {})
        if not isinstance(parameters, dict) or {"actor", "precheck", "apply"} & set(parameters):
            raise BadRequest("Invalid parameters")
        apply = body.get("apply", True)
        if not isinstance(apply, bool):
            raise BadRequest("'apply' must be true or false")
        return {"result": admin.perform(_text(body, "action", limit=64), parameters,
                                        approval_id=_text(body, "approval_id", limit=32, optional=True), apply=apply)}
    raise BadRequest("Unknown administrative operation")

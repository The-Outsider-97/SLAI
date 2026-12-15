"""The review page's API, served by the shared SLAI application server (loopback only, token protected)."""
from __future__ import annotations

import threading
from pathlib import Path

from applications.tools.errors import BadRequest, Conflict, NotFound
from applications.tools.server import Identity, LocalServer, Router, ServerOptions

ROOT = Path(__file__).parent
IDENTITY = Identity("sldccleaner", "SLDC Cleaner")
ROUTES = Router()

# the decision that applies everywhere decides an item's status
_STATUS = ("CASE WHEN d.action='approve' THEN 'approved' WHEN d.action='reject' THEN 'rejected' "
           "WHEN i.safe=1 THEN 'automatic' ELSE 'pending' END")
_FROM = " FROM items i LEFT JOIN decisions d ON d.item=i.id AND d.doc=0 AND d.ctx=''"


class App:
    def __init__(self, cleaner):
        self.cleaner = cleaner
        self.job = {"running": False, "message": "", "result": None}


@ROUTES.route("GET", "/api/summary")
def summary(app, req):
    db = app.cleaner.db
    return {"docs": db.scalar("SELECT COUNT(*) FROM docs"),
            "status": {r["s"]: r["n"] for r in db.rows(f"SELECT {_STATUS} AS s, COUNT(*) AS n{_FROM} GROUP BY s")},
            "limit": app.cleaner.max_unknown, "job": app.job}


@ROUTES.route("GET", "/api/items")
def items(app, req):
    where, args = [f"{_STATUS}=?"], [req.str_query("status", "pending")]
    kind, find = req.str_query("kind"), req.str_query("find", max_len=60)
    if kind:
        where.append("i.kind=?")
        args.append(kind)
    if find:
        where.append("instr(lower(i.old), lower(?))>0")
        args.append(find)
    if req.str_query("suggested") == "1":
        where.append("(i.suggestion IS NOT NULL OR d.replacement IS NOT NULL)")
    clause = " WHERE " + " AND ".join(where)
    offset = req.int_query("offset", 0, 0, 10_000_000)
    rows = app.cleaner.db.rows(
        f"SELECT i.id,i.kind,i.key,i.old,i.suggestion,i.total,i.docs,d.replacement,{_STATUS} AS status{_FROM}{clause} "
        "ORDER BY i.total DESC, i.id LIMIT 50 OFFSET ?", (*args, offset))
    return {"items": rows, "count": app.cleaner.db.scalar(f"SELECT COUNT(*){_FROM}{clause}", tuple(args)), "offset": offset}


def _int(value: str) -> int:
    if not value.isdigit():
        raise BadRequest("Not a valid number")
    return int(value)


@ROUTES.route("GET", "/api/items/{id}")
def item(app, req):
    db, ident = app.cleaner.db, _int(req.params["id"])
    rows = db.rows(
        "SELECT e.doc,e.ctx,e.old,e.before,e.after,docs.title,docs.source,d.action,d.replacement FROM examples e "
        "JOIN docs ON docs.id=e.doc LEFT JOIN decisions d ON d.item=e.item AND d.doc=e.doc AND d.ctx=e.ctx WHERE e.item=? ORDER BY e.id",
        (ident,))
    return {"examples": rows}


@ROUTES.route("POST", "/api/items/{id}/decide")
def decide(app, req):
    body = req.json()
    replacement = body.get("replacement")
    if replacement is not None and (not isinstance(replacement, str) or len(replacement) > 200):
        raise BadRequest("The replacement must be text of at most 200 characters")
    doc, ctx = body.get("doc", 0), body.get("ctx", "")
    if not isinstance(doc, int) or not isinstance(ctx, str):
        raise BadRequest("Bad scope")
    try:
        app.cleaner.decide(_int(req.params["id"]), str(body.get("action")), replacement, doc, ctx)
    except KeyError:
        raise NotFound("That item no longer exists") from None
    except ValueError as exc:
        raise BadRequest(str(exc)) from None
    return {}


@ROUTES.route("POST", "/api/apply")
def apply(app, req):
    if app.job["running"]:
        raise Conflict("The cleaned copies are already being written")
    app.job = {"running": True, "message": "starting", "result": None}

    def work():
        try:
            app.job["result"] = app.cleaner.apply(lambda m: app.job.update(message=m.strip()))
        except Exception as exc:  # noqa: BLE001 - shown to the person
            app.job["result"] = {"error": str(exc)}
        finally:
            app.job["running"] = False

    threading.Thread(target=work, daemon=True).start()
    return app.job


@ROUTES.route("GET", "/api/documents")
def documents(app, req):
    return {"documents": app.cleaner.db.rows(
        "SELECT id,title,source,words,unknown_before,unknown_after,state FROM docs ORDER BY id LIMIT 2000")}


@ROUTES.route("GET", "/api/documents/{id}/changes")
def changes(app, req):
    offset = req.int_query("offset", 0, 0, 10_000_000)
    return {"changes": app.cleaner.db.rows(
        "SELECT c.item,c.ctx,c.doc,c.old,c.new,c.before,c.after,i.kind FROM changes c JOIN items i ON i.id=c.item "
        "WHERE c.doc=? ORDER BY c.id LIMIT 100 OFFSET ?", (_int(req.params["id"]), offset))}


def make_server(cleaner, *, token: str, port: int, client_dir: Path | None = None) -> LocalServer:
    options = ServerOptions(token=token, port=port, client_dir=client_dir or ROOT / "dist",
                            tools_web_dir=ROOT.parent / "tools" / "web")
    return LocalServer(App(cleaner), IDENTITY, ROUTES, options)

"""Single-user editor adapter. Native validation, history and playback live in SPT."""

from functools import wraps
from pathlib import Path
from secrets import token_hex
from threading import RLock
from zipfile import BadZipFile

from applications.tools.errors import BadRequest, Conflict
from applications.tools.server import (
    Identity,
    LocalServer,
    Response,
    Router,
    ServerOptions,
    file_response,
)
from src.utils.spt import MIME_TYPE, ConflictError, SPTDocument, SPTError

ROOT = Path(__file__).parent
UPLOAD_LIMIT = 64 * 1024 * 1024
ROUTES = Router()


class Studio:
    def __init__(self, document):
        self.lock = RLock()
        self.replace(document)

    def replace(self, document):
        self.document = document
        self.generation = token_hex(12)
        self.show = None
        self.show_id = None

    def state(self, selected=None):
        doc = self.document
        slides = doc.query_slides(limit=None)
        if selected not in {s["id"] for s in slides}:
            selected = slides[0]["id"]
        return {
            "generation": self.generation,
            "revision": doc.revision,
            "title": doc.title,
            "slides": slides,
            "history": doc.history_state(),
            "slide": doc.slide_details(selected),
            "scene": doc.compile_slide(selected, authored=True),
        }

    def check(self, data):
        if data.get("generation") != self.generation or str(data.get("revision")) != str(
            self.document.revision
        ):
            raise Conflict("The deck changed in another window. Refresh before editing.")


def route(method, path):
    def decorate(fn):
        @wraps(fn)
        def guarded(app, req):
            with app.lock:
                try:
                    return fn(app, req)
                except ConflictError as exc:
                    raise Conflict(str(exc)) from exc
                except (
                    SPTError,
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    IndexError,
                    BadZipFile,
                ) as exc:
                    raise BadRequest(str(exc)) from exc

        return ROUTES.route(method, "/api/" + path)(guarded)

    return decorate


@route("GET", "client.js")
def client_module(app, req):
    path = ROOT.parent / "tools/web/src/api.js"
    return Response(200, path.read_bytes(), "text/javascript; charset=utf-8")


@route("GET", "document")
def state(app, req):
    return app.state(req.query.get("slide"))


@route("GET", "previews/{slide_id}")
def preview(app, req):
    app.check(req.query)
    return app.document.compile_slide(req.params["slide_id"], authored=True)


@route("POST", "open")
def open_file(app, req):
    app.check(req.query)
    document = SPTDocument.from_bytes(req.bytes(UPLOAD_LIMIT))
    # Compile before replacing the current deck so a failed preview preserves work.
    document.compile_slide(document.query_slides(limit=1)[0]["id"], authored=True)
    app.replace(document)
    return app.state()


@route("POST", "new")
def new_file(app, req):
    data = req.json()
    app.check(data)
    app.replace(SPTDocument.new(data.get("title", "Untitled")))
    return app.state()


@route("GET", "download")
def download(app, req):
    app.check(req.query)
    return file_response(app.document.dumps(), app.document.title[:96] + ".spt", MIME_TYPE)


@route("GET", "images/{asset_id}")
def image(app, req):
    mime, raw = app.document.raster_asset(req.params["asset_id"])
    return Response(200, raw, mime)


@route("POST", "image")
def add_image(app, req):
    app.check(req.query)
    slide = req.query["slide"]
    alt = req.str_query("alt", max_len=2000).strip()
    if not alt:
        raise BadRequest("Describe the image before inserting it.")
    mime = req.headers.get("content-type", "").split(";")[0]
    if mime not in {"image/png", "image/jpeg", "image/gif"}:
        raise BadRequest("Choose a PNG, JPEG or GIF image.")
    canvas = app.document.compile_slide(slide, authored=True)["canvas"]
    bounds = {
        "x": canvas["width"] * 0.1,
        "y": canvas["height"] * 0.15,
        "width": canvas["width"] * 0.4,
        "height": canvas["height"] * 0.4,
    }
    eid = app.document.add_image(
        slide, req.bytes(UPLOAD_LIMIT), bounds, alt_text=alt, media_type=mime
    )
    app.show = None
    return {**app.state(slide), "selected_object": eid}


@route("POST", "edit")
def edit(app, req):
    data = req.json()
    app.check(data)
    doc = app.document
    slide = data.get("slide")
    action = data.get("action", "apply")
    if action == "undo":
        doc.undo()
    elif action == "redo":
        doc.redo()
    elif action == "apply":
        result = doc.apply(data["operations"], expected_revision=doc.revision)
        if data.get("select_added_slide"):
            added = set(result.changed_ids)
            slide = next((s["id"] for s in doc.query_slides(limit=None) if s["id"] in added), slide)
    else:
        raise BadRequest("Unknown edit command.")
    app.show = None
    return app.state(slide)


@route("POST", "show/start")
def start_show(app, req):
    data = req.json()
    app.check(data)
    app.show = app.document.start_show(
        slide_id=data.get("slide"), reduced_motion=data.get("reduced_motion")
    )
    app.show_id = token_hex(12)
    return {**app.show.frame(presenter=True), "show_id": app.show_id}


@route("GET", "show/frame")
def frame(app, req):
    if app.show is None:
        return {"idle": True}
    since = (
        int(req.query["since"])
        if req.query.get("show_id") == app.show_id and "since" in req.query
        else None
    )
    presenter = req.query.get("view") == "presenter"
    result = app.show.frame(presenter=presenter, since=since)
    if presenter and req.query.get("show_id") != app.show_id:
        result["slides"] = app.document.query_slides(limit=None)
    return {**result, "show_id": app.show_id}


@route("POST", "show/control")
def control(app, req):
    data = req.json()
    if app.show is None or app.show_id != data.get("show_id"):
        raise Conflict("The show has changed.")
    if type(data.get("sequence")) is not int:
        raise BadRequest("Show position is required.")
    if data["action"] == "stop":
        if data["sequence"] != app.show.sequence:
            raise Conflict("Show position changed.")
        app.show = None
        return {"idle": True}
    app.show.control(data["action"], target=data.get("target"), expected_sequence=data["sequence"])
    return {**app.show.frame(presenter=data.get("view") == "presenter"), "show_id": app.show_id}


def make_server(document, *, token, port=0):
    options = ServerOptions(
        token=token, client_dir=ROOT / "web", port=port, max_body_bytes=8 * 1024 * 1024
    )
    return LocalServer(Studio(document), Identity("spt", "SLAI Presentation"), ROUTES, options)

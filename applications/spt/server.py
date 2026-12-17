"""Single-user editor adapter. Native validation, history and playback live in SPT."""

import json
import os
import re
from hashlib import sha256
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from secrets import token_hex
from threading import RLock
from uuid import uuid4
from zipfile import BadZipFile

from applications.tools.errors import BadRequest, Conflict, NotFound
from applications.tools.server import (
    Identity,
    LocalServer,
    Response,
    Router,
    ServerOptions,
    file_response,
)
from applications.tools.slai import find_slai_root, shared_assets_dir
from applications.tools.storage import Pref, Prefs
from src.utils.presentation_formats import spt_shapes as shapes
from src.utils.presentation_formats import spt_charts, spt_diagrams, spt_draw, spt_import, spt_tables
from src.utils.presentation_formats.utils.spt_errors import ValidationError as DataError
from src.utils.presentation_formats.spt_embeds import audio_type
from src.utils.presentation_formats.spt_effects import catalog
from src.utils.presentation_formats.spt_paths import path_status
from src.utils.presentation_formats.spt_timeline import preview_plan
from src.utils.presentation_formats.spt_types import DEFAULT_LIMITS
from math import ceil, isfinite
from src.utils.spt import MIME_TYPE, ConflictError, SPTDocument, SPTError

from . import share, sounds
from .workspace import AutoSave, DEFAULTS, Sessions, Workspace, label
from src.utils.presentation_formats.spt_visual import LIMIT, MIMES
from .assistant import Assistant
from .review import Scope, corrections, deck_texts, slide_checks
from .templates import CATEGORIES, Library, card, identity

ROOT = Path(__file__).parent
TOOLS_WEB = ROOT.parent / "tools" / "web"
# SLAI Writer's design pictures are served from Writer's own folder when it is installed, never copied here.
WRITER_ASSETS = ROOT.parent / "slai_writer" / "assets"
APPEARANCE = {
    "theme": Pref(str, allowed=("system", "light", "dark", "contrast")),
    "scale": Pref(float, low=0.85, high=1.4),
    "motion": Pref(str, allowed=("system", "reduce")),
}
UPLOAD_LIMIT = 64 * 1024 * 1024
MOTION_FRAMES = 1800  # longer previews use fewer samples per second
MOTION_LAYER = frozenset({"shift_x", "shift_y", "zoom", "spin", "path_x", "path_y", "path_turn"})
ROUTES = Router()


class Studio(Sessions):
    def __init__(self, document, prefs=None, assistant=None, client_dir=None, data_dir=None, write_file=False):
        super().__init__(Workspace(data_dir))
        self.library = Library(self.store)
        self.client_dir = Path(client_dir) if client_dir else ROOT / "dist"
        self.assistant = assistant or Assistant()
        self.prefs = prefs
        self.appearance = prefs.snapshot() if prefs else {}
        self.clip = None
        explicit = bool(document.path or document.revision != 1 or document.title != "Untitled")
        launched = self.restore(document if explicit else None, write_file)
        self.launched = explicit          # a file was named at launch: open it at once, not Home
        if not self.sessions or (explicit and not launched):
            self.create(document, write_file=write_file)
        self.persist()

    def create(self, document, *, name=None, write_file=False, recovered=False, remember=True):
        deck = Deck(self, document, name, write_file)
        if recovered:
            deck.autosave.portable = 0
            deck.autosave.saved = 0
            deck.autosave.original = deck.autosave.expected = None
        self.register(deck, remember=remember)
        if recovered:
            deck.autosave.changed(True)
        return deck

    def __getattr__(self, key):
        # The original single-deck Python API remains available to embedded callers.
        if key.startswith("_") or "sessions" not in self.__dict__:
            raise AttributeError(key)
        return getattr(self.resolve(), key)


class Deck:
    def __init__(self, desk, document, name, write_file):
        self.desk = desk
        self.lock = RLock()
        self.assistant = desk.assistant
        self.client_dir = desk.client_dir
        self.closed = False
        self.replace(document)
        if name:
            self.filename = label(name)
        self.autosave = AutoSave(self, desk.store, write_file)
        self.autosave.settings = desk.settings

    @property
    def dirty(self):
        return self.autosave.portable != self.document.revision

    def summary(self):
        return {"generation": self.generation, "revision": self.document.revision, "name": self.filename,
                "title": self.document.title, "dirty": self.dirty, "save": self.autosave.status(),
                "view": self.view, "presenting": self.show is not None,
                "canReveal": bool(self.location and hasattr(os, "startfile"))}

    def replace(self, document):
        old = getattr(self, "generation", None)
        self.document = document
        self.location = document.path
        self.pending_save = None
        self.filename = document.path.name if document.path else document.title[:96] + ".spt"
        self.generation = token_hex(12)
        self.view = {}
        self.proposals = {}
        self.show = None
        self.show_id = None
        if old:
            self.autosave.reset()
            with self.desk.guard:
                self.desk.sessions.pop(old, None)
                self.desk.store.protected.discard(old)
                self.desk.register(self)

    def state(self, selected=None):
        doc = self.document
        self.autosave.changed()
        self.proposals = {k: v for k, v in self.proposals.items() if v["revision"] == doc.revision}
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
            "scene": doc.compile_slide(selected, authored=True, prompts=True),
            "layouts": doc.layouts,
            "templates": doc.templates,
            "templateEdit": doc.template_edit,
            "clipboard": self.clipboard(),
            "music": doc.music,
            "margins": doc.margins,
            "guides": doc.guides,
            "tab": self.summary(),
            "sounds": doc.sounds(),
            "shapeHandles": shape_handles(doc, selected),
        }

    def clipboard(self):
        clip = self.desk.clip
        if not clip:
            return None
        if clip["kind"] == "slides":
            return {"kind": "slides", "label": f"{len(clip['items'])} slides"}
        count = sum(e["kind"] != "group" for e in clip["elements"])
        label = (
            clip["slide"]["title"]
            if clip["kind"] == "slide"
            else f"{count} object{'' if count == 1 else 's'}"
        )
        return {"kind": clip["kind"], "label": label}

    def remember(self, version, kind, value):
        """Publish only against the exact deck snapshot used by an agent. Called under the studio lock."""
        self.check(version)
        self.proposals[kind, value["id"]] = {**value, "revision": self.document.revision}
        while len(self.proposals) > 4:
            del self.proposals[next(iter(self.proposals))]

    def proposal(self, data, kind, key):
        self.check(data)
        value = self.proposals.get((kind, data.get(key)))
        if not value or value["revision"] != self.document.revision:
            raise Conflict("This proposal is no longer current. Run the check or read the document again.")
        return value

    def check(self, data):
        if self.closed or data.get("generation") != self.generation or str(data.get("revision")) != str(
            self.document.revision
        ):
            raise Conflict("The deck changed in another window. Refresh before editing.")


@contextmanager
def _refusals():
    """What the format refuses is the request's fault, not the server's."""
    try:
        yield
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


def route(method, path, *, locked=True):
    """``locked=False`` is for agent work, which takes the editor's lock only while it reads or changes the deck."""

    def decorate(fn):
        @wraps(fn)
        def guarded(app, req):
            sid = getattr(req, "params", {}).get("sid")
            if isinstance(app, Studio):
                if sid is None and len(app.sessions) > 1 and path.partition("/")[0] not in {"document", "config", "uploads", "recovery", "templates", "home", "find"}:
                    raise Conflict("Choose a presentation session.")
                app = app.resolve(sid)
            with app.lock if locked else nullcontext(), _refusals():
                if app.closed:
                    raise Conflict("This presentation is closed.")
                return fn(app, req)

        ROUTES.route(method, "/api/docs/{sid}/" + path)(guarded)
        return ROUTES.route(method, "/api/" + path)(guarded)

    return decorate


@route("GET", "config")
def config(app, req):
    return {
        "appearance": app.desk.appearance,
        "pictures": (WRITER_ASSETS / "ico-save.png").is_file(),
        "effects": catalog(),
        "sounds": sounds.catalog(),
        "formats": share.formats(),
        "save": app.autosave.status(),
    }


@route("POST", "appearance")
def set_appearance(app, req):
    changes = req.json()
    if app.desk.prefs:
        app.desk.appearance = app.desk.prefs.update(changes)
    else:
        unknown = set(changes) - set(APPEARANCE)
        if unknown:
            raise BadRequest(f"Unknown preference '{sorted(unknown)[0]}'")
        app.desk.appearance.update({key: APPEARANCE[key].check(value) for key, value in changes.items()})
    return app.desk.appearance


@route("GET", "document")
def state(app, req):
    return app.state(req.query.get("slide"))


@route("GET", "previews/{slide_id}")
def preview(app, req):
    app.check(req.query)
    # Pictures, PDF copies and thumbnails come from here: an unfilled placeholder is left out, as in a show.
    return app.document.compile_slide(req.params["slide_id"], authored=True, prompts=req.query.get("prompts") == "1")


@route("GET", "previews/{slide_id}/motion")
def motion(app, req):
    """The slide's animation sampled over time, clicking by itself whenever it would otherwise wait."""
    app.check(req.query)
    slide_id = req.params["slide_id"]
    timeline = app.document.slide_details(slide_id, include_elements=False)["timeline"]
    only = req.query.get("track")
    reduced = req.query.get("reduce")=="true"
    if only:
        # One track, or the comma-separated tracks of one motion path: they are previewed together, each from time zero.
        wanted = only.split(",")
        tracks = [t for t in timeline["tracks"] if t["id"] in wanted]
        if not tracks or len(tracks) != len(set(wanted)): raise BadRequest("Select an existing animation track.")
        timeline = {"tracks":[{**t,"trigger":"absolute","delay":0} for t in tracks],"events":[]}
    starts, clicks, length = preview_plan(timeline,reduced)
    def frame(t):
        scene = app.document.compile_slide(slide_id, time_seconds=t, event_history=clicks,
                                           reduced_motion=reduced, only_track=only)
        return share.frame_parts(scene)
    if "at" in req.query:
        at = float(req.query["at"])
        if not isfinite(at) or not 0 <= at <= 1e9: raise BadRequest("Invalid playhead.")
        real = app.document.slide_details(slide_id, include_elements=False)["timeline"]["tracks"]
        canvas = app.document.compile_slide(slide_id, authored=True)["canvas"]
        result = {"starts": starts, "duration": length, "frame": frame(at),
                  "paths": {t["target_id"]: path_status(real, t["target_id"], canvas) for t in real if t.get("effect") == "path"}}
        if any(t.get("property") in MOTION_LAYER for t in timeline["tracks"]):
            # What the property keys alone give: a key is recorded in this space, so a path or effect is never counted twice.
            result["core"] = share.frame_parts(app.document.compile_slide(slide_id, time_seconds=at, event_history=clicks,
                                                                          reduced_motion=reduced, only_track=only, motion=False))
        return result
    # Cap both command count and sample count. Long effects retain their full duration.
    objects = len(app.document.slide_details(slide_id, include_elements=False)["object_ids"])
    count = max(1,min(ceil(length*60),MOTION_FRAMES-1,60000//max(objects,1)))
    step = length/count if length else 1/60
    frames, budget = [], [120000, 32 << 20]
    for i in range(count+1):
        part = frame(i*step if i<count else length)
        share._charge(budget, part)
        frames.append(part)
    return {"step":step,"duration":length,"starts":starts,"frames":frames}


@route("POST", "previews/morph")
def preview_morph(app, req):
    """Version-bound trial. No temporary edit or undo entry is made in the open document."""
    from src.utils.presentation_formats.spt_morph import evaluate_pair, handles, signature
    from src.utils.presentation_formats.spt_morph_spec import validate_options
    from src.utils.presentation_formats.spt_animations import _ease
    from src.utils.presentation_formats.utils.spt_helpers import finite
    data = req.json()
    app.check(data)
    doc = app.document
    source, dest = data["source"], data["destination"]
    options = data.get("options", {})
    duration = finite(data.get("duration", 1), minimum=.01, maximum=600)
    if data.get("route"):
        validate_options(options, route=True)
        return share.route_samples(doc, source, dest, options, duration)
    validate_options(options, pair=True)
    a, b = [next((c for c in doc.compile_slide(sid, authored=True)["commands"] if c["id"] == eid), None)
            for sid, eid in ((source, data["from"]), (dest, data["to"]))]
    if not a or not b or a["id"] == b["id"]:
        raise BadRequest("Choose two different visible objects.")
    n = options.get("fidelity", 48)
    result = {"handles": [handles(a, n), handles(b, n)], "signature": [signature(a), signature(b)]}
    if data.get("handlesOnly"):
        return result
    ease = data.get("easing", "linear")
    if ease not in ("linear", "ease-in-out", "ease-in", "ease-out", "ease"):
        raise BadRequest("Select a supported preview easing.")
    count = min(180, max(12, round(duration*60)))
    frames, budget, messages = [], [20000, 16 << 20], set()
    for i in range(count+1):
        commands = evaluate_pair(a, b, _ease(i/count, ease), options)
        parts = share.frame_parts({"commands": commands})
        share._charge(budget, parts)
        messages.update(c["morph"]["reason"] for c in commands if c.get("morph", {}).get("reason"))
        frames.append({"commands": parts})
    return {**result, "frames": frames, "messages": sorted(messages)}


@route("POST", "open", locked=False)
def open_file(app, req):
    with app.lock:
        app.check(req.query)
    document = SPTDocument.from_bytes(req.bytes(DEFAULT_LIMITS.max_archive_bytes))
    document.compile_slide(document.query_slides(limit=1)[0]["id"], authored=True)
    with app.lock:
        app.check(req.query)
        if "sid" not in req.params:
            app.replace(document)
            return app.state()
        desk, name = app.desk, req.query.get("name")
        with desk.guard:
            # Matching a filename alone would hijack equal names from different folders.
            target = next((d for d in desk.sessions.values() if name == d.filename
                           and document.source_digest == d.autosave.expected), None)
            if target is None:
                target = desk.create(document, name=name)
            else:
                desk.active = target.generation
                desk.persist()
    with target.lock:
        if target.closed:
            raise Conflict("The selected presentation was closed.")
        return target.state(target.view.get("slide"))


@route("POST", "reveal")
def reveal(app, req):
    app.check(req.json())
    # Only open a directory derived from the native launch argument. No request path is accepted.
    path = app.location
    if not hasattr(os, "startfile") or not path or path.is_symlink() or not path.is_file():
        raise BadRequest("This presentation has no available file location.")
    try:
        os.startfile(str(path.parent))
    except OSError as exc:
        raise BadRequest("Could not open the presentation folder.") from exc
    return {"ok": True}


@route("POST", "new")
def new_file(app, req):
    data = req.json()
    app.check(data)
    doc = app.document.duplicate() if data.get("duplicate") else SPTDocument.new(label(data.get("title", "Untitled")))
    if "sid" in req.params:
        return app.desk.create(doc, recovered=bool(data.get("duplicate"))).state()
    app.replace(doc)
    return app.state()


@route("GET", "download")
def download(app, req):
    app.check(req.query)
    return file_response(app.document.dumps(), app.document.title[:96] + ".spt", MIME_TYPE)


@route("GET", "images/{asset_id}")
def image(app, req):
    mime, raw = app.document.visual_asset(req.params["asset_id"])
    # The address is the hash of the bytes, so the browser may keep it: a playing slide does not fetch it again.
    return Response(200, raw, mime, {"Cache-Control": "private, max-age=31536000, immutable", "Content-Security-Policy": "default-src 'none'; sandbox"})


@route("POST", "image")
def add_image(app, req):
    app.check(req.query)
    slide = req.query["slide"]
    alt = req.str_query("alt", max_len=2000).strip()
    if not alt:
        raise BadRequest("Describe the image before inserting it.")
    mime = req.headers.get("content-type", "").split(";")[0]
    suffix = next((ext for ext, value in MIMES.items() if value == mime), None)
    if not suffix:
        raise BadRequest("Unsupported image format.")
    store = app.autosave.store
    key = store.register(req.str_query("name", max_len=255) or "Image"+suffix, req.bytes(LIMIT), alt)
    ids = store.insert(app.document, slide, [key], alt=alt, into=req.query.get("placeholder") or None)
    app.show = None
    return {**app.state(slide), "selected_object": ids[0]}


@route("GET", "uploads", locked=False)
def uploads(app, req):
    return app.autosave.store.entries()


@route("POST", "uploads", locked=False)
def upload(app, req):
    key = app.autosave.store.register(req.str_query("name", max_len=255), req.bytes(LIMIT),
                                      req.str_query("alt", max_len=2000))
    return {"id": key}


@route("GET", "uploads/{asset_id}", locked=False)
def thumbnail(app, req):
    mime, raw = app.autosave.store.thumbnail(req.params["asset_id"])
    return Response(200, raw, mime, {"Cache-Control": "private, max-age=1800",
                                    "Content-Security-Policy": "default-src 'none'; sandbox"})


@route("POST", "uploads/manage", locked=False)
def manage_upload(app, req):
    app.autosave.store.manage(req.json())
    return {"ok": True}


@route("POST", "uploads/insert")
def insert_uploads(app, req):
    data = req.json()
    app.check(data)
    alt = data.get("alt")
    if alt is not None and (not isinstance(alt, str) or not alt.strip() or len(alt) > 2000):
        raise BadRequest("Describe the selected picture in at most 2,000 characters.")
    ids = app.autosave.store.insert(app.document, data["slide"], data["ids"], data.get("x"), data.get("y"), alt, data.get("placeholder"))
    app.show = None
    return {**app.state(data["slide"]), "selected_objects": ids}


@route("GET", "save")
def save_status(app, req):
    return app.autosave.status()


@route("POST", "save", locked=False)
def checkpoint(app, req):
    data = req.json()
    with app.lock:
        app.check(data)
        name = app.document.title[:96] + ".spt"
    raw = app.autosave.flush(data["generation"], True, data["revision"], detached=data.get("detached") is True)
    if not raw:
        raise Conflict("The deck changed during saving.")
    with app.lock:
        app.check(data)
        app.pending_save = (app.document.revision, sha256(raw).hexdigest(), data.get("detached") is True)
    return file_response(raw, name, MIME_TYPE)


@route("POST", "saved")
def saved(app, req):
    """The client acknowledges a successful write, or the start of a browser download."""
    data = req.json()
    app.check(data)
    pending = app.pending_save
    if not pending or pending[0] != app.document.revision or pending[2] != (data.get("detached") is True):
        raise Conflict("Save the current version first.")
    if data.get("name"):
        app.filename = label(data["name"])
    if data.get("detached") is True:
        app.location = app.autosave.path = None
    app.autosave.expected = pending[1]
    app.autosave.portable = app.document.revision
    app.pending_save = None
    with app.desk.guard:
        app.desk.persist()
    return app.summary()


@ROUTES.route("GET", "/api/workspace")
def workspace(app, req):
    return app.listing()


@ROUTES.route("POST", "/api/workspace")
def layout(app, req):
    with _refusals():
        data = req.json()
        action = data.get("action", "view")
        if action == "close":
            return app.close_tabs(data["tabs"], data.get("discard") is True)
        if action == "reopen":
            with app.guard:
                if not app.recent:
                    raise BadRequest("No recently closed presentation.")
                sid, title = app.recent[0]
                doc = app.store.recover(sid, True)
                deck = app.create(doc, name=title)
                app.recent.pop(0)
            return deck.state()
        if action == "view":
            return app.update_layout(data)
        raise BadRequest("Unknown workspace command.")


@route("POST", "autosave")
def preferences(app, req):
    saver = app.autosave
    desk = app.desk
    with desk.guard:
        enable = not desk.settings["restore"]
        desk.settings.update({**DEFAULTS, **saver.store.prefs.update(req.json())})
        for deck in desk.sessions.values():
            if enable and desk.settings["restore"]:
                desk.pin(deck)
            deck.autosave.changed(True)
        if desk.settings["restore"]:
            desk.persist()
        else:
            desk.store.layout({})
    return saver.status()


@route("GET", "recovery")
def recovery_list(app, req):
    return [row for row in app.autosave.store.history() if row["session"] not in app.desk.sessions]


@route("POST", "recovery")
def recovery(app, req):
    data = req.json()
    app.check(data)
    session = data["session"]
    if session in app.desk.sessions:
        raise BadRequest("The current session is still active.")
    if data["action"] == "discard":
        app.autosave.store.discard(session)
        return {"ok": True}
    if data["action"] not in {"manual", "recover"}:
        raise BadRequest("Unknown recovery command.")
    doc = app.autosave.store.recover(session, data["action"] == "manual", data.get("snapshot"))
    doc.compile_slide(doc.query_slides(limit=1)[0]["id"], authored=True)
    if "sid" in req.params:
        deck = app.desk.create(doc, recovered=True)
        app.autosave.store.draft_transfer(session, deck.generation)
        return deck.state()
    app.replace(doc)
    return app.state()


def _draft_body(data):
    """What the editor may keep as a draft: the operations that would finish the work, what the document held when it began,
    and words for the person. Operations are checked again, like any other edit, when a draft is restored."""
    body = data.get("body")
    if not isinstance(body, dict) or set(body) - {"slide", "ops", "expect", "summary", "preview", "targets"}:
        raise BadRequest("Invalid draft.")
    if not isinstance(body.get("slide"), str) or not isinstance(body.get("ops"), list) or len(body["ops"]) > 200 \
            or not all(isinstance(op, dict) for op in body["ops"]):
        raise BadRequest("Invalid draft.")
    if not isinstance(body.get("summary", ""), str) or len(body.get("summary", "")) > 400:
        raise BadRequest("Invalid draft.")
    return body


@route("POST", "drafts")
def draft_put(app, req):
    """Keep the work in progress. The answer is sent after the write is on disk, so the editor knows what is safe."""
    data = req.json()
    if not app.autosave.settings["enabled"]:
        return {"accepted": False, "reason": "disabled"}
    base = data.get("base")
    return app.autosave.store.draft_put(app.generation, app.document.document_id, base, data.get("kind"), data.get("key"),
                                        data.get("seq"), _draft_body(data))


@route("POST", "drafts/close")
def draft_close(app, req):
    data = req.json()
    app.autosave.store.draft_close(app.generation, data.get("key"), data.get("state"), data.get("seq"))
    return {"ok": True}


@route("POST", "drafts/discard")
def draft_discard(app, req):
    data = req.json()
    session = data.get("session") or app.generation
    if not isinstance(session, str): raise BadRequest("Choose a draft.")
    app.autosave.store.draft_discard(session, data.get("key"))
    return {"ok": True}


def _draft_row(app, row):
    deck = app.desk.sessions.get(row["session"])
    item = {k: row[k] for k in ("session", "key", "seq", "document", "base", "kind", "state", "saved")}
    if row.get("damaged"):
        return {**item, "damaged": True}
    body = row["body"]
    item.update(summary=body.get("summary", ""), preview=body.get("preview"), slide=body["slide"], expect=body.get("expect"), ops=len(body["ops"]))
    if deck:
        item.update(open=True, title=deck.document.title, current=deck.document.revision, changed=row["base"] < deck.document.revision)
    else:
        item.update(open=False)
    return item


@route("GET", "drafts")
def drafts_list(app, req):
    """Unfinished edits of this presentation, as the editor offers them when it opens."""
    return [_draft_row(app, r) for r in app.autosave.store.drafts(app.generation)]


@route("POST", "drafts/restore")
def draft_restore(app, req):
    """Finish a draft: its operations are applied as one edit, so one Undo takes it back. Safe to repeat: a draft that is already
    closed does nothing. The editor decides about conflicts before it calls this (see drafts.ts)."""
    data = req.json()
    app.check(data)
    rows = [r for r in app.autosave.store.drafts(app.generation) if r["key"] == data.get("key")]
    if not rows:
        return {"applied": False, "reason": "closed"}
    row = rows[0]
    if row.get("damaged"):
        raise BadRequest("This draft was damaged and cannot be restored.")
    body = row["body"]
    if row["base"] != app.document.revision and data.get("force") is not True:
        # The presentation is not the one this edit began on. Never apply it over newer work without being told to.
        raise Conflict("The presentation changed after this edit began. Review it before restoring.")
    app.document.apply(body["ops"], expected_revision=app.document.revision)
    app.autosave.store.draft_close(app.generation, row["key"], "committed")
    return {"applied": True, "state": app.state(body["slide"])}


@route("GET", "home")
def home(app, req):
    """Everything Home lists: unfinished work, latest and favourite presentations, with what can be done with each."""
    desk, store = app.desk, app.autosave.store
    open_by_document = {}
    for sid, deck in desk.sessions.items():
        open_by_document.setdefault(deck.document.document_id, sid)
    groups = {}
    for row in store.history():
        if row["session"] not in desk.sessions:
            groups.setdefault(row["session"], []).append(row)
    recovered = []
    for session, rows in groups.items():
        latest = next((r for r in rows if not r["manual"]), None)
        manual = next((r for r in rows if r["manual"]), None)
        if latest and (not manual or manual["revision"] < latest["revision"]):
            recovered.append({"kind": "snapshot", "session": session, "title": latest["title"], "saved": latest["saved"],
                              "revision": latest["revision"], "size": latest["size"], "document": latest["document"],
                              "manual": bool(manual)})
    for row in store.drafts():
        if row["session"] in desk.sessions and row["session"] == app.generation and req.query.get("live") == "1":
            continue
        item = _draft_row(app, row)
        item["kind_of"] = row["kind"]
        item["kind"] = "draft"
        item["title"] = item.get("title") or next((r["title"] for r in groups.get(row["session"], [])), "Unsaved presentation")
        recovered.append(item)

    def availability(document):
        if document in open_by_document:
            return {"availability": "open", "session": open_by_document[document]}
        found = store.snapshot_for(document)
        if found:
            return {"availability": "recovery", "session": found[0], "revision": found[1]}
        return {"availability": "missing"}

    latest = [{**r, **availability(r["document"])} for r in store.recents()]
    favorites = [{**r, **availability(r["document"])} for r in store.favorites(req.query.get("sort", "manual"))]
    pinned = {f["document"] for f in favorites}
    for item in latest:
        item["favorite"] = item["document"] in pinned
    return {"recovered": recovered, "latest": latest, "favorites": favorites, "open": list(desk.sessions),
            "settings": {"home": desk.settings["home"], "enabled": desk.settings["enabled"], "restore": desk.settings["restore"]}}


@route("POST", "home/favorite")
def home_favorite(app, req):
    data = req.json()
    desk, store = app.desk, app.autosave.store
    document = data.get("document")
    deck = next((d for d in desk.sessions.values() if d.document.document_id == document), None)
    entry = next((r for r in store.recents() if r["document"] == document), None)
    if deck:
        title, name = deck.document.title, deck.filename
    elif entry:
        title, name = entry["title"], entry["name"]
    elif data.get("pin") is False:
        title = name = ""
    else:
        raise BadRequest("Open this presentation before pinning it.")
    store.favorite(document, title, name, data.get("pin") is True, data.get("position"))
    return {"ok": True}


@route("POST", "home/clear")
def home_clear(app, req):
    app.autosave.store.clear_recents()
    return {"ok": True}


@route("POST", "home/open")
def home_open(app, req):
    """Open a Latest or Favourite entry again: its tab if it is open, else its newest recovery copy."""
    data = req.json()
    desk, store = app.desk, app.autosave.store
    document = data.get("document")
    for sid, deck in desk.sessions.items():
        if deck.document.document_id == document:
            return {"select": sid}
    found = store.snapshot_for(document)
    if not found:
        raise NotFound("No copy of this presentation is kept here any more. Open its file again.")
    session, revision, manual = found
    doc = store.recover(session, manual, revision)
    entry = next((r for r in store.recents() if r["document"] == document), None)
    deck = desk.create(doc, name=entry["name"] if entry else None, recovered=not manual)
    return {"state": deck.state()}


@route("GET", "find")
def find_text(app, req):
    """Preview for Find and Replace: every place the words occur, in this slide or the whole deck. Nothing is changed."""
    q = req.query
    return app.document.find_text(req.str_query("find", max_len=500), scope=q.get("scope", "slide"), slide_id=q.get("slide"),
                                  case_sensitive=q.get("case") == "1", whole_word=q.get("whole") == "1")


@route("GET", "recovery/preview")
def recovery_preview(app, req):
    """The first slide of a recovery copy, drawn without opening it."""
    store = app.autosave.store
    doc = store.recover(req.str_query("session", max_len=100), req.query.get("manual") == "1",
                        int(req.query["revision"]) if req.query.get("revision") else None)
    first = doc.query_slides(limit=1)[0]["id"]
    svg, _ = doc.to_svg(first)
    return {"title": doc.title, "slides": len(doc.query_slides(limit=None)), "revision": doc.revision, "svg": svg.decode("utf-8")}


def _digests(doc):
    out = {}
    for slide in doc.query_slides(limit=None):
        out[slide["id"]] = (slide["title"], sha256(json.dumps(doc.slide_details(slide["id"]), sort_keys=True, default=str).encode()).hexdigest())
    return out


@route("GET", "recovery/compare")
def recovery_compare(app, req):
    """A recovery copy against the same presentation as it is open now, or against its last manual save."""
    desk, store = app.desk, app.autosave.store
    session = req.str_query("session", max_len=100)
    revision = int(req.query["revision"]) if req.query.get("revision") else None
    copy = store.recover(session, False, revision)
    other, against = None, None
    for deck in desk.sessions.values():
        if deck.document.document_id == copy.document_id:
            other, against = deck.document, "the open presentation"
            break
    if other is None:
        try:
            other, against = store.recover(session, True), "the last file save"
        except BadRequest:
            pass
    result = {"title": copy.title, "revision": copy.revision, "slides": len(copy.query_slides(limit=None)), "against": against}
    if other is None:
        return {**result, "changes": None}
    a, b = _digests(copy), _digests(other)
    result.update(other_slides=len(b), changes={
        "added": [a[k][0] for k in a if k not in b], "removed": [b[k][0] for k in b if k not in a],
        "changed": [a[k][0] for k in a if k in b and a[k][1] != b[k][1]]})
    return result


@route("GET", "sounds/{name}")
def builtin_sound(app, req):
    try:
        _, raw = sounds.builtin(req.params["name"])
    except KeyError as exc:
        raise BadRequest("SPT has no sound of that name.") from exc
    return Response(200, raw, "audio/wav", {"Cache-Control": "private, max-age=3600"})


@route("GET", "media/{asset_id}")
def media(app, req):
    """A sound in the deck. Media elements ask for byte ranges, so single ranges are answered."""
    mime, raw = app.document.audio_asset(req.params["asset_id"])
    headers = {"Cache-Control": "private, max-age=31536000, immutable", "Accept-Ranges": "bytes"}
    wanted = re.fullmatch(r"bytes=(\d*)-(\d*)", req.headers.get("range", ""))
    if not wanted or wanted.groups() == ("", ""):
        return Response(200, raw, mime, headers)
    first, last = wanted.groups()
    start = int(first) if first else max(0, len(raw) - int(last))
    end = min(int(last), len(raw) - 1) if first and last else len(raw) - 1
    if start > end:
        return Response(416, b"", "text/plain", {**headers, "Content-Range": f"bytes */{len(raw)}"})
    headers["Content-Range"] = f"bytes {start}-{end}/{len(raw)}"
    return Response(206, raw[start : end + 1], mime, headers)


@route("POST", "sound")
def add_sound(app, req):
    """A built-in or uploaded sound for the deck's music, a slide's arrival or one effect, as one undo step."""
    app.check(req.query)
    doc, slide, target = app.document, req.query.get("slide"), req.query.get("target")
    if name := req.query.get("builtin"):
        try:
            filename, raw = sounds.builtin(name)
        except KeyError as exc:
            raise BadRequest("SPT has no sound of that name.") from exc
        media_type = "audio/wav"
    else:
        filename = req.str_query("name", max_len=260)
        raw = req.bytes(UPLOAD_LIMIT)
        media_type = audio_type(raw, filename)
        if not media_type:
            raise BadRequest("Choose an MP3, WAV, OGG or M4A sound file.")
    if target == "music":
        volume = (doc.music or {}).get("volume", 0.6)
        loop = (doc.music or {}).get("loop", True)

        def operations(asset):
            return [{"op": "set_music", "music": {"asset_id": asset, "volume": volume, "loop": loop}}]

    elif target == "transition":
        transition = doc.slide_details(slide, include_elements=False)["transition"]

        def operations(asset):
            spec = {**transition, "sound": {"asset_id": asset, "volume": 1.0}}
            return [{"op": "set_transition", "slide_id": slide, "transition": spec}]

    elif target == "effect":

        def operations(asset):
            sound = {"asset_id": asset, "volume": 1.0}
            return [{"op": "set_effect_sound", "slide_id": slide, "track_id": req.query.get("track"), "sound": sound}]

    else:
        raise BadRequest("Say what the sound is for.")
    doc.apply_with_asset(raw, operations, media_type=media_type, filename=filename)
    app.show = None
    return app.state(slide)


@route("POST", "share")
def make_copy(app, req):
    """The body is a line of options followed by the slide pictures the editor drew, when the format needs them."""
    app.check(req.query)
    options, pictures = share.split_pictures(req.bytes(share.PICTURE_LIMIT))
    raw, mime, name = share.build(
        app.document, req.query.get("format"), options=options, pictures=pictures, client_dir=app.client_dir
    )
    return file_response(raw, name, mime)


# ---------------------------------------------------------------- shapes

def shape_handles(doc, slide_id):
    """Where the on-canvas handles of each parametric shape on this slide go. Derived, never stored."""
    out = {}
    for element in doc.slide_details(slide_id)["elements"]:
        if element["kind"] == "shape" and "params" in element["payload"]:
            found = shapes.handles(element)
            if found:
                out[element["id"]] = found
    return out


@route("POST", "data/import", locked=False)
def data_import(app, req):
    """Read a CSV, TSV, JSON, YAML or spreadsheet file the person chose into a grid. Nothing is stored: the editor sends the grid back with
    the edit. When `slide` and `element` name a chart, what a refresh would change is counted so the person can confirm it."""
    name = req.str_query("name", max_len=255) or "data"
    try:
        out = spt_import.read(name, req.bytes(8 * 1024 * 1024))
        element = req.query.get("element")
        if element and req.query.get("slide"):
            item = next((e for e in app.document.slide_details(req.query["slide"])["elements"] if e["id"] == element), None)
            if item is not None and item["kind"] == "chart":
                out["compare"] = spt_import.compare(spt_import.chart_to_grid(item["payload"]), out["rows"])
                out["same"] = (item["payload"].get("data_source") or {}).get("digest") == out["source"]["digest"]
    except DataError as exc:
        raise BadRequest(str(exc)) from exc
    return out


@route("POST", "data/preview", locked=False)
def data_preview(app, req):
    """The drawing a chart or diagram would have, for the live preview in its dialog. The same layout the slide, a show and the exports use."""
    body = req.json()
    width, height = float(body.get("width") or 480), float(body.get("height") or 300)
    kind, payload = body.get("kind"), body.get("payload")
    try:
        with spt_draw.using(app.document.theme):           # the deck's own series colours, as on the slide
            if kind == "chart":
                if body.get("grid") is not None:
                    payload = {**payload, **spt_import.grid_to_chart(body["grid"], payload.get("chart_type", "column"))}
                return spt_charts.layout(payload, width, height)
            if kind == "diagram":
                nodes, edges = spt_diagrams.from_outline(body.get("outline", ""), body.get("links", ""), payload.get("layout", "hierarchy"), payload)
                return spt_diagrams.layout({**payload, "nodes": nodes, "edges": edges}, width, height)
    except DataError as exc:
        raise BadRequest(str(exc)) from exc
    raise BadRequest("Preview a chart or a diagram.")


@route("GET", "data/tables", locked=False)
def data_describe(app, req):
    """What the Data tab offers: chart families, table styles, diagram arrangements and connector routes, so the screen never hard-codes them."""
    from src.utils.presentation_formats import spt_connectors
    return {"charts": list(spt_charts.TYPES), "table_styles": list(spt_tables.STYLES), "diagrams": list(spt_diagrams.LAYOUTS),
            "routes": list(spt_connectors.ROUTES), "anchors": list(spt_connectors.ANCHORS)}


@route("GET", "shapes", locked=False)
def shape_gallery(app, req):
    """The gallery: built-in presets with their parameters and a thumbnail outline, then the person's own saved shapes."""
    return {**shapes.listing(), "mine": app.desk.store.shapes()}


@route("POST", "shapes/save")
def shape_keep(app, req):
    """Keep one shape's outline (not its text) to insert again in any presentation."""
    body = req.json()
    item = next((e for e in app.document.slide_details(body.get("slide"))["elements"] if e["id"] == body.get("element_id")), None) \
        if body.get("slide") else None
    if item is None or item["kind"] != "shape" or "geometry" not in item["payload"]:
        raise BadRequest("Choose one shape that has an outline.")
    name = str(body.get("name") or item["name"]).strip()[:60] or "My shape"
    b = item["bounds"]
    keep = {"id": str(uuid4()), "name": name, "aspect": round(b["width"] / b["height"], 4) if b["height"] else 1,
            "geometry": item["payload"]["geometry"], "contours": item["payload"].get("contours", []),
            "style": {k: v for k, v in item["style"].items() if k in {"fill", "stroke", "stroke_width"}}}
    app.desk.store.keep_shape(keep)
    return {**shapes.listing(), "mine": app.desk.store.shapes(), "saved": keep["id"]}


@route("POST", "shapes/delete", locked=False)
def shape_drop(app, req):
    app.desk.store.drop_shape(str(req.json().get("id", "")))
    return {**shapes.listing(), "mine": app.desk.store.shapes()}


# ---------------------------------------------------------------- templates

@route("GET", "templates", locked=False)
def template_list(app, req):
    lib = app.desk.library
    limit, offset = req.query.get("limit"), req.query.get("offset", "0")
    if (limit and not str(limit).isdigit()) or not str(offset).isdigit():
        raise BadRequest("limit and offset are whole numbers.")
    return {"templates": lib.cards(req.query.get("q", ""), req.query.get("category", ""), int(limit) if limit else None, int(offset)),
            "categories": list(CATEGORIES)}


@route("GET", "templates/{template_id}/layouts/{layout}", locked=False)
def template_scene(app, req):
    return app.desk.library.scene(req.params["template_id"], req.params["layout"])


@route("GET", "templates/{template_id}/export", locked=False)
def template_export(app, req):
    template = app.desk.library.get(req.params["template_id"])
    return file_response(SPTDocument.template_deck(template).dumps(), label(template["name"])[:96] + " template.spt", MIME_TYPE)


@route("POST", "templates/import", locked=False)
def template_import(app, req):
    return card(app.desk.library.imported(req.bytes(DEFAULT_LIMITS.max_archive_bytes)))


@route("POST", "templates/manage", locked=False)
def template_manage(app, req):
    result = app.desk.library.manage(req.json())
    return card(result) if "layouts" in result else result


@route("POST", "templates/new")
def template_new(app, req):
    data = req.json()
    app.check(data)
    doc = SPTDocument.from_template(app.desk.library.get(data["template"]), label(data.get("title", "Untitled")))
    return app.desk.create(doc).state()


@route("POST", "templates/edit")
def template_open(app, req):
    data = req.json()
    app.check(data)
    template = app.desk.library.get(data["template"])
    return app.desk.create(SPTDocument.template_deck(template)).state()


@route("POST", "templates/save")
def template_save(app, req):
    """Keep this presentation as a template: the one being edited, or a new one made from its master and chosen slides."""
    data = req.json()
    app.check(data)
    doc, lib = app.document, app.desk.library
    name = str(data.get("name", "")).strip()[:120]
    if doc.template_edit:
        template, warnings = doc.to_template(name=name or None, description=data.get("description"), category=data.get("category"))
        # The version this deck was opened from is what the save must still find; another window's save or delete is a conflict.
        opened = (doc.template_edit or {}).get("version")
        saved = lib.save(template, as_new=data.get("as_new") is True, name=name or None,
                         expected_version=opened if isinstance(opened, int) else None)
        # Saving a new version replaces the layouts the deck shows, so it keeps editing the saved one.
        doc.set_template_identity(saved)
    else:
        if not name:
            raise BadRequest("Give the template a name.")
        template = doc.extract_template(template_id=lib._fresh_id(name), name=name, description=str(data.get("description", ""))[:600],
                                        category=data.get("category") if data.get("category") in CATEGORIES else "Custom",
                                        slide_ids=data.get("slide_ids"))
        saved, warnings = lib.save(template, as_new=True), []
    return {"template": card(saved), "warnings": warnings, "tab": app.summary()}


@route("POST", "templates/apply")
def template_apply(app, req):
    data = req.json()
    app.check(data)
    doc, lib = app.document, app.desk.library
    template = lib.get(data["template"])
    scope = data.get("scope", "all")
    slide = data.get("slide")
    kwargs = {"scope": scope, "slide_ids": data.get("slide_ids") or None, "layout": data.get("layout") or None}
    if data.get("preview"):
        trial = doc.snapshot()
        result = trial.apply_template(template, **kwargs)
        changed = [s for s in trial.query_slides(limit=None) if s["id"] in set(result.changed_ids)]
        before = {s["id"]: s for s in doc.query_slides(limit=None)}
        shown = [s["id"] for s in changed if s["id"] in before][:6]
        if slide in before and slide not in shown:
            shown = [slide] + shown[:5]
        return {"template": identity(template), "revision": doc.revision,
                "warnings": list(result.warnings), "slides": len(changed),
                "scenes": [{"id": i, "scene": trial.compile_slide(i, authored=True)} for i in shown],
                "kept": sum(1 for w in result.warnings if "kept" in w)}
    # A preview was made from one version of the template; apply only what was shown.
    seen = data.get("template_digest")
    if seen is not None and seen != identity(template)["digest"]:
        raise Conflict("The template changed after the preview. Look at the preview again before applying.",
                       details={"template": identity(template)})
    order = [s["id"] for s in doc.query_slides(limit=None)]
    result = doc.apply_template(template, expected_revision=doc.revision, **kwargs)
    app.show = None
    out = app.state(_nearest(doc, order, slide))
    out["warnings"] = list(result.warnings)
    return out


@route("POST", "edit")
def edit(app, req):
    data = req.json()
    app.check(data)
    doc = app.document
    slide = data.get("slide")
    action = data.get("action", "apply")
    warnings = ()
    prior_title = doc.title
    if action == "undo":
        doc.undo()
    elif action == "redo":
        doc.redo()
    elif action == "apply":
        order = [s["id"] for s in doc.query_slides(limit=None)]
        result = doc.apply(data["operations"], expected_revision=doc.revision, amend=data.get("amend") is True)
        if data.get("select_added_slide"):
            added = set(result.changed_ids)
            slide = next((s["id"] for s in doc.query_slides(limit=None) if s["id"] in added), slide)
        slide = _nearest(doc, order, slide)
        warnings = result.warnings
    else:
        raise BadRequest("Unknown edit command.")
    if doc.title != prior_title and not app.autosave.path:
        app.filename = doc.title[:196] + ".spt"
    app.show = None
    out = app.state(slide)
    if warnings:
        out["warnings"] = list(warnings)
    return out


def _nearest(doc, order, slide):
    """`slide`, or if it has just been removed, the one now in its place."""
    now = [s["id"] for s in doc.query_slides(limit=None)]
    if slide in now or slide not in order:
        return slide
    return now[min(order.index(slide), len(now) - 1)]


@route("POST", "copy")
def copy(app, req):
    """Copy a slide, or some of its objects; with `cut`, remove them in the same step."""
    data = req.json()
    app.check(data)
    doc, slide, ids = app.document, data.get("slide"), data.get("element_ids")
    view = data.get("view", slide)  # the slide on screen, which a menu on another thumbnail leaves alone
    if ids == "all":
        ids = doc.slide_details(slide, include_elements=False)["object_ids"]
        if not ids:
            raise BadRequest("That slide has nothing on it to copy.")
    if "slides" in data and (ids is not None or data.get("cut") or not isinstance(data["slides"], list)):
        raise BadRequest("Choose slides to copy together.")
    clip = doc.copy(data.get("slides", slide), ids)
    if data.get("cut"):
        if ids is None:
            operations = [{"op": "remove_slide", "slide_id": slide, "unlink": True}]
        else:
            chosen = {e["id"] for e in clip["elements"]}
            operations = [
                {"op": "remove_element", "element_id": e["id"], "cascade": True}
                for e in clip["elements"]
                if e["parent_id"] not in chosen
            ]
        order = [s["id"] for s in doc.query_slides(limit=None)]
        doc.apply(operations, expected_revision=doc.revision)
        view = _nearest(doc, order, view)
        app.show = None
    app.desk.clip = clip
    return app.state(view)


@route("POST", "paste")
def paste(app, req):
    """A copied slide goes after `slide`; copied objects go onto it."""
    data = req.json()
    app.check(data)
    doc, slide = app.document, data.get("slide")
    # Duplicating is a copy and paste that leaves what is on the clipboard alone.
    clip = doc.copy(slide, data["duplicate"]) if data.get("duplicate") else app.desk.clip
    if not clip:
        raise BadRequest("Copy a slide or an object first.")
    order = [s["id"] for s in doc.query_slides(limit=None)]
    if slide not in order:
        raise BadRequest("That slide no longer exists.")
    result = doc.paste(clip, slide_id=slide, index=order.index(slide) + 1, expected_revision=doc.revision)
    app.show = None
    if clip["kind"] in ("slide", "slides"):
        added = set(result.changed_ids)
        return app.state(next(s["id"] for s in doc.query_slides(limit=None) if s["id"] in added))
    state = app.state(slide)
    state["selected_objects"] = [i for i in state["slide"]["object_ids"] if i in set(result.changed_ids)]
    return state


# ------------------------------------------------------------------------------------------------------------- agents
@route("GET", "assistant", locked=False)
def assistant_status(app, req):
    return app.assistant.status()


@route("POST", "assistant/outline", locked=False)
def read_document(app, req):
    with app.lock:
        if "generation" in req.query or "revision" in req.query:
            app.check(req.query)
        version = {"generation": app.generation, "revision": app.document.revision}
    outline = app.assistant.read_document(req.str_query("name", max_len=260), req.bytes(UPLOAD_LIMIT))
    with app.lock:
        app.remember(version, "reader", outline)
    return outline


@route("POST", "assistant/outline/apply", locked=False)
def add_outline(app, req):
    """The chosen slides of the document just read go after the current slide, as one undoable step."""
    data = req.json()
    with app.lock:
        outline = app.proposal(data, "reader", "outline_id")
        picks = data.get("picks")
        if (not isinstance(picks, list) or not picks or len(picks) > len(outline["slides"])
                or any(type(i) is not int or not 0 <= i < len(outline["slides"]) for i in picks)
                or len(set(picks)) != len(picks)):
            raise BadRequest("Choose at least one slide and select each slide once.")
        doc = app.document
        before = doc.revision
        operations, added = _outline_operations(doc, outline, picks, data.get("slide"))
        doc.apply(operations, expected_revision=before)
        app.show = None
        state, deck, after = app.state(added[0]), doc.document_id, doc.revision
    state["audit"] = app.assistant.record(
        "slides.imported",
        "slai.reader_agent",
        deck,
        before,
        after,
        {"source": outline["name"], "sha256": outline["sha256"], "slides": len(added),
         "pages": [i + 1 for i in picks], "partial": bool(outline.get("partial") or outline.get("truncated"))},
    )
    return state


def _outline_operations(doc, outline, picks, current):
    slides = doc.query_slides(limit=None)
    order = [s["id"] for s in slides]
    if current not in order:
        raise BadRequest("That slide no longer exists.")
    index = order.index(current) + 1
    canvas = doc.compile_slide(current, authored=True)["canvas"]
    width, height = canvas["width"], canvas["height"]
    scale = height / 540
    source = {"kind": "document", "name": outline["name"], "sha256": outline["sha256"]}
    operations, added = [], []

    def text(slide_id, name, value, top, tall, size):
        element = str(uuid4())
        bounds = {
            "x": round(width * 0.06, 3),
            "y": round(height * top, 3),
            "width": round(width * 0.88, 3),
            "height": round(height * tall, 3),
        }
        operations.append(
            {
                "op": "insert_object",
                "slide_id": slide_id,
                "element_id": element,
                "kind": "text",
                "name": name,
                "bounds": bounds,
                "text": value.split("\n")[0],
                "style": {"font_size": round(size * scale, 2), "text_fit": "auto"},
            }
        )
        if "\n" in value:  # one paragraph per line, as when it is typed
            operations.append({"op": "set_text", "element_id": element, "text": value})

    # In a template deck the new slides use its "Title and content" layout and fill its placeholders, so they look like the rest.
    now = next((l for l in doc.layouts if l["id"] == doc.slide_details(current, include_elements=False)["layout_id"]), None)
    content = now and now.get("template") and next(
        (l for l in doc.layouts if l["template"] == now["template"] and l["role"] == "content"), None)
    for offset, pick in enumerate(picks):
        planned, slide_id = outline["slides"][pick], str(uuid4())
        added.append(slide_id)
        operations.append(
            {"op": "add_slide", "slide_id": slide_id, "title": planned["title"], "index": index + offset,
             **({"layout_id": content["id"]} if content else {})}
        )
        if content:
            fills = {"title": planned["title"], **({"body": "\n".join(planned["lines"])} if planned["lines"] else {})}
            operations.append({"op": "fill_placeholders", "slide_id": slide_id, "fills": fills})
        else:
            text(slide_id, "Heading", planned["title"], 0.07, 0.17, 36)
            if planned["lines"]:
                text(slide_id, "Body", "\n".join(planned["lines"]), 0.28, 0.66, 22)
        operations.append(
            {
                "op": "update_slide",
                "slide_id": slide_id,
                "updates": {"notes": planned["notes"], "source_refs": [source]},
            }
        )
    # Only replace the pristine placeholder. An empty slide may still contain private notes or comments.
    original = doc.slide_details(current, include_elements=False)
    if (len(order) == 1 and doc.revision == 1 and original["title"] == "Title slide"
            and not any(original[k] for k in ("object_ids", "notes", "comments", "source_refs", "background", "hidden"))
            and original["transition"] == {"kind": "cut", "duration": 0.0}
            and not any(original["timeline"].values())):
        operations.append({"op": "remove_slide", "slide_id": current, "unlink": True})
    return operations, added


@route("POST", "assistant/slides")
def review_slides(app, req):
    data = req.json()
    app.check(data)
    return slide_checks(app.document, Scope.parse(data))


@route("POST", "assistant/proofread", locked=False)
def proofread(app, req):
    data = req.json()
    ignore = data.get("ignore", [])
    if not isinstance(ignore, list):
        raise BadRequest("Expected a list of words to ignore.")
    ignore = [w for w in ignore if isinstance(w, str)][:2000]
    scope = Scope.parse(data)
    with app.lock:
        app.check(data)
        texts = deck_texts(app.document, alt_text=True, scope=scope)
        revision = app.document.revision
    proposal = {"scope": scope.kind}
    result = app.assistant.proofread(
        texts, revision, root=find_slai_root(), language=data.get("language", "en"), ignore=ignore, proposal=proposal
    )
    with app.lock:
        app.remember(data, "language", proposal)
    return result


@route("POST", "assistant/proofread/apply", locked=False)
def correct(app, req):
    data = req.json()
    with app.lock:
        report = app.proposal(data, "language", "report_id")
        doc = app.document
        before = doc.revision
        operations, count = corrections(doc, report, data.get("fixes"))
        doc.apply(operations, expected_revision=before)
        app.show = None
        state, deck, after = app.state(data.get("slide")), doc.document_id, doc.revision
    state["corrected"] = count
    actor = "slai.language_agent" if any(p.startswith("SLAI ") for p in report["providers"]) else "slai.writer"
    state["audit"] = app.assistant.record(
        "text.corrected", actor, deck, before, after,
        {"corrections": count, "scope": report["scope"], "language": report["language"], "providers": report["providers"]},
    )
    return state


@route("POST", "assistant/privacy", locked=False)
def privacy(app, req):
    data = req.json()
    with app.lock:
        app.check(data)
        texts = deck_texts(app.document, privacy=True, scope=Scope.parse(data))
    result = app.assistant.privacy(texts)
    with app.lock:
        app.check(data)
    return result


@route("GET", "assistant/history", locked=False)
def history(app, req):
    with app.lock:
        deck = app.document.document_id
    return app.assistant.history(deck)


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


class StudioServer(LocalServer):
    def server_close(self):
        super().server_close()
        with self.app.guard:
            decks = list(self.app.sessions.values())
            self.app.persist()
        for deck in decks:
            saver = deck.autosave
            if saver.timer:
                saver.timer.cancel()
            saver.flush(deck.generation)


def make_server(document, *, token, port=0, data_dir=None, client_dir=None, assistant=None, write_file=False):
    """``data_dir`` keeps the appearance settings between runs; without it they last as long as the process."""
    options = ServerOptions(
        token=token,
        client_dir=Path(client_dir) if client_dir else ROOT / "dist",
        port=port,
        tools_web_dir=TOOLS_WEB,
        asset_dirs=(shared_assets_dir(), WRITER_ASSETS),
        max_body_bytes=8 * 1024 * 1024,
    )
    prefs = Prefs(Path(data_dir) / "preferences.json", APPEARANCE) if data_dir else None
    studio = Studio(document, prefs, assistant or Assistant(data_dir), options.client_dir, data_dir, write_file)
    return StudioServer(studio, Identity("spt", "SLAI Presentation"), ROUTES, options)

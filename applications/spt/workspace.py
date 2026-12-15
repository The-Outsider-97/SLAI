"""Local-only asset catalog and revision journal. Nothing here is needed to play a deck."""
from __future__ import annotations

import json
import math
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path

from applications.tools.errors import BadRequest, Conflict
from applications.tools.storage import Pref, Prefs
from src.utils.presentation_formats.spt_elements import new_element
from src.utils.presentation_formats.spt_visual import SDRW, SVG, inspect_visual
from src.utils.presentation_formats.utils.spt_helpers import finite
from src.utils.spatial_formats.common.atomic import file_sha256
from src.utils.spt import SPTDocument, SPTError

DEFAULTS = {"enabled": True, "interval": 60, "retention": 5, "startup": True, "restore": False}
SETTINGS = {"enabled": Pref(bool), "interval": Pref(int, allowed=(30, 60, 300, 600, 900, 1800, 3600)),
            "retention": Pref(int, low=1, high=20), "startup": Pref(bool), "restore": Pref(bool)}


def label(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 255 or any(ord(c) < 32 for c in value):
        raise BadRequest("Enter a name between 1 and 255 characters.")
    return value.strip()


class Workspace:
    """One local SQLite transaction per catalog update or recovery checkpoint."""

    def __init__(self, directory):
        self.temp = None if directory else tempfile.TemporaryDirectory(prefix="spt-")
        root = Path(directory or self.temp.name)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = root / "studio.sqlite"
        self.path.touch(mode=0o600, exist_ok=True)
        self.protected = set()
        self.prefs = Prefs(root / "autosave.json", SETTINGS)
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS workspace(
                  id INTEGER PRIMARY KEY CHECK(id=1), layout TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS uploads(
                  id TEXT PRIMARY KEY, name TEXT, original TEXT, alt TEXT, created REAL, used REAL,
                  metadata TEXT, source BLOB, thumbnail BLOB);
                CREATE TABLE IF NOT EXISTS snapshots(
                  session TEXT, revision INTEGER, title TEXT, saved REAL, manual INTEGER,
                  digest TEXT, source BLOB, PRIMARY KEY(session,revision,manual));
                CREATE INDEX IF NOT EXISTS recent ON snapshots(saved);
                CREATE TABLE IF NOT EXISTS templates(
                  id TEXT PRIMARY KEY, name TEXT NOT NULL, updated REAL, body TEXT NOT NULL);
            """)

    # My Templates: stored whole as JSON next to the other local data, so they survive restarts.
    def templates(self):
        with self.db() as db:
            return [json.loads(r["body"]) for r in db.execute("SELECT body FROM templates ORDER BY updated DESC")]

    def template(self, key):
        with self.db() as db:
            row = db.execute("SELECT body FROM templates WHERE id=?", (key,)).fetchone()
        return json.loads(row["body"]) if row else None

    def keep_template(self, template):
        with self.db() as db:
            db.execute("INSERT INTO templates(id,name,updated,body) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name,"
                       "updated=excluded.updated,body=excluded.body", (template["id"], template["name"], time.time(), json.dumps(template)))

    def drop_template(self, key):
        with self.db() as db:
            db.execute("DELETE FROM templates WHERE id=?", (key,))

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db
        finally:
            db.close()

    def layout(self, value=None, transfers=()):
        with self.db() as db:
            if value is not None:
                # Publish fresh session IDs together with their histories, or roll back both.
                for old, new in transfers:
                    db.execute("UPDATE snapshots SET session=? WHERE session=?", (new, old))
                db.execute("INSERT OR REPLACE INTO workspace VALUES(1,?)", (json.dumps(value, allow_nan=False),))
                return
            row = db.execute("SELECT layout FROM workspace WHERE id=1").fetchone()
            try:
                layout = json.loads(row[0]) if row else {}
                return layout if isinstance(layout, dict) else {}
            except ValueError:
                return {}

    def register(self, name, raw, alt=""):
        name = label(name)
        meta, thumb = inspect_visual(name, raw)
        key = "sha256-" + sha256(raw).hexdigest()
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM uploads WHERE id=?", (key,)).fetchone():
                count, total = db.execute("SELECT count(*),coalesce(sum(length(source)),0) FROM uploads").fetchone()
                if count >= 5000 or total+len(raw) > 2**31:
                    raise BadRequest("Uploads is full. Remove unused files before adding more.")
                db.execute("INSERT INTO uploads VALUES(?,?,?,?,?,?,?,?,?)",
                           (key, name, name, alt or Path(name).stem, time.time(), 0, json.dumps(meta), raw, thumb))
        return key

    def entries(self):
        with self.db() as db:
            rows = db.execute("SELECT id,name,original,alt,created,used,metadata FROM uploads ORDER BY created DESC")
            return [{**{k: row[k] for k in row.keys() if k != "metadata"},
                     **{k: v for k, v in json.loads(row["metadata"]).items() if k not in ("outline", "paint")}}
                    for row in rows]

    def thumbnail(self, key):
        with self.db() as db:
            row = db.execute("SELECT metadata,thumbnail FROM uploads WHERE id=?", (key,)).fetchone()
            if not row:
                raise BadRequest("This upload has been removed.")
            mime = json.loads(row["metadata"])["media_type"]
            return (SVG if mime in (SDRW, SVG) else "image/png"), row["thumbnail"]

    def manage(self, data):
        with self.db() as db:
            if data["action"] == "remove":
                db.execute("DELETE FROM uploads WHERE id=?", (data["id"],))
            elif data["action"] == "rename":
                db.execute("UPDATE uploads SET name=? WHERE id=?", (label(data["name"]), data["id"]))
            else:
                raise BadRequest("Unknown Uploads command.")

    def insert(self, doc, slide, keys, x=None, y=None, alt=None, into=None):
        if not isinstance(keys, list) or not 1 <= len(keys) <= 32 or not all(isinstance(k, str) for k in keys):
            raise BadRequest("Insert between 1 and 32 assets at a time.")
        canvas = doc.compile_slide(slide, authored=True)["canvas"]
        w, h = canvas["width"], canvas["height"]
        frame = self._frame(doc, slide, into, x, y) if len(keys) == 1 else None   # a picture dropped on an empty picture frame fills it
        x = w/2 if x is None else finite(x, "drop x")
        y = h/2 if y is None else finite(y, "drop y")
        cols = math.ceil(math.sqrt(len(keys)))
        rows = math.ceil(len(keys)/cols)
        cw, ch = min(w*.5, w/cols), min(h*.60, h/rows)
        left = max(0, min(w-cw*cols, x-cw/2))
        top = max(0, min(h-ch*rows, y-ch/2))
        items, ops, files, total = [], [], {}, 0
        with self.db() as db:
            for i, key in enumerate(keys):
                row = db.execute("SELECT name,original,alt,metadata,source FROM uploads WHERE id=?", (key,)).fetchone()
                if not row or key != "sha256-"+sha256(row["source"]).hexdigest():
                    raise BadRequest("A file was removed or damaged. Upload it again.")
                meta = json.loads(row["metadata"])
                mime = meta["media_type"]
                if key not in files:
                    total += len(row["source"])
                    if total > 128*1024*1024:
                        raise BadRequest("Insert at most 128 MiB at once.")
                    files[key] = (row["source"], mime, row["original"], None)
                ratio = meta["width"]/meta["height"]
                width = min(cw, ch*ratio) * (.92 if len(keys) > 1 else 1)
                height = width/ratio
                cx = left + (i % cols + .5)*cw if len(keys)>1 else x
                cy = top + (i // cols + .5)*ch if len(keys)>1 else y
                bounds = {"x": max(0, min(w-width, cx-width/2)), "y": max(0, min(h-height, cy-height/2)),
                          "width": width, "height": height}
                drawing = mime == SDRW
                payload = {"asset_id": key, "visual": True}
                if drawing:
                    payload["view"] = {k: meta[k] for k in ("unit", "bounds", "outline", "paint") if k in meta}
                else:
                    payload["fit"] = "contain"
                item = new_element("sdrw" if drawing else "image", bounds, payload=payload,
                                   name=row["name"], role="image", alt_text=alt or row["alt"] or row["name"])
                items.append(item["id"])
                ops.append({"op": "add_element", "slide_id": slide, "element": item})
                if frame:
                    ops.append({"op": "use_placeholder", "placeholder_id": frame, "element_id": item["id"]})
            db.executemany("UPDATE uploads SET used=? WHERE id=?", [(time.time(), k) for k in files])
            doc.apply_with_assets(files.values(), ops, expected_revision=doc.revision)
        return items

    @staticmethod
    def _frame(doc, slide, into, x, y):
        """The empty picture placeholder named by `into`, or the one under the drop point."""
        from src.utils.presentation_formats.spt_templates import is_empty_placeholder
        for element in doc.slide_details(slide)["elements"]:
            link = element.get("placeholder")
            if not link or link["role"] != "image" or not is_empty_placeholder(element):
                continue
            box = element["bounds"]
            if element["id"] == into or (into is None and x is not None and y is not None
                                         and box["x"] <= x <= box["x"] + box["width"] and box["y"] <= y <= box["y"] + box["height"]):
                return element["id"]
        return None

    def history(self, exclude=""):
        with self.db() as db:
            return [dict(row) for row in db.execute(
                """SELECT session,revision,title,saved,manual,length(source) AS size FROM snapshots
                   WHERE session<>? ORDER BY saved DESC""", (exclude,))]

    def record(self, session, doc, raw, manual, retention):
        now = time.time()
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT max(revision) FROM snapshots WHERE session=? AND manual=?",
                                  (session, manual)).fetchone()[0]
            if previous and previous > doc.revision:
                raise Conflict("A newer snapshot already exists.")
            db.execute("INSERT OR REPLACE INTO snapshots VALUES(?,?,?,?,?,?,?)",
                       (session, doc.revision, doc.title, now, manual, sha256(raw).hexdigest(), raw))
            db.execute("""DELETE FROM snapshots WHERE rowid IN (SELECT rowid FROM snapshots
                          WHERE session=? AND manual=? ORDER BY revision DESC LIMIT -1 OFFSET ?)""",
                       (session, manual, 1 if manual else retention))
            # Ten closed histories in addition to every open tab, even during concurrent writes.
            ids = [row[0] for row in db.execute("SELECT session FROM snapshots GROUP BY session ORDER BY max(saved) DESC")
                   if row[0] not in self.protected]
            db.executemany("DELETE FROM snapshots WHERE session=?", [(sid,) for sid in ids[10:]])
        return now

    def recover(self, session, manual=False, revision=None, *, with_time=False):
        with self.db() as db:
            with closing(db.execute("""SELECT digest,source,revision,saved FROM snapshots
                                 WHERE session=? AND (? IS NULL OR manual=?) ORDER BY revision DESC, manual DESC""",
                              (session, manual, manual))) as rows:
                for digest, raw, number, stamp in rows:
                    if revision is not None and number != revision:
                        continue
                    if digest != sha256(raw).hexdigest():
                        continue
                    try:
                        doc = SPTDocument.from_bytes(raw)
                        doc.validate().raise_for_errors()
                        if doc.revision == number:
                            return (doc, stamp) if with_time else doc
                    except SPTError:
                        continue
        raise BadRequest("No valid snapshot remains for this selection.")

    def discard(self, session):
        with self.db() as db:
            db.execute("DELETE FROM snapshots WHERE session=?", (session,))


def replace_file(path, expected, raw):
    """Only for a launch-authorized destination. Abort on changed, missing or redirected source."""
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".spt-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if path.is_symlink() or not path.is_file() or file_sha256(path) != expected:
            raise Conflict("File changed on disk. Save As to keep both versions.")
        os.replace(temp, path)
        if os.name == "posix":
            handle = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(handle)
            finally:
                os.close(handle)
    finally:
        Path(temp).unlink(missing_ok=True)


class AutoSave:
    """Debounce native revisions in the server so a browser crash does not cancel pending saves."""

    def __init__(self, app, directory, write_file):
        self.app, self.store = app, directory if isinstance(directory, Workspace) else Workspace(directory)
        self.settings = {**DEFAULTS, **self.store.prefs.snapshot()}
        self.writer = threading.Lock()
        self.timer = None
        self.reset(write_file)

    def reset(self, write_file=False):
        if self.timer:
            self.timer.cancel()
        doc = self.app.document
        if write_file and (doc.read_only or not doc.path or doc.path.suffix.lower() != ".spt" or not doc.source_digest):
            raise BadRequest("Choose a writable .spt file at launch to enable file autosave.")
        self.path = doc.path if write_file else None
        self.expected = doc.source_digest
        self.original = doc.snapshot() if doc.source_digest else None
        self.seen = self.saved = self.portable = doc.revision
        self.since = self.stamp = 0
        self.error, self.saving = "", False

    def status(self):
        return {"settings": self.settings, "generation": self.app.generation, "revision": self.saved,
                "portable": self.portable, "time": self.stamp, "error": self.error, "saving": self.saving,
                "destination": self.path.name if self.path else None}

    def changed(self, force=False):
        revision = self.app.document.revision
        if not force and revision == self.seen:
            return
        self.seen = revision
        now = time.monotonic()
        if self.timer:
            if (self.timer.is_alive() and self.settings["enabled"] and self.since
                    and now >= self.since + self.settings["interval"]):
                return  # Keep the due writer scheduled through a burst of edits.
            self.timer.cancel()
        if self.saved == revision or not self.settings["enabled"]:
            return
        self.since = self.since or now
        wait = max(0, min(2, self.since + self.settings["interval"] - now))
        self.timer = threading.Timer(wait, self.flush, args=(self.app.generation,))
        self.timer.daemon = True
        self.timer.start()

    def flush(self, session, manual=False, expected=None, *, detached=False):
        # Never wait for the writer while holding the editor lock.
        with self.writer:
            with self.app.lock:
                if self.app.closed or session != self.app.generation or (expected is not None and expected != self.app.document.revision):
                    if expected is not None:
                        raise Conflict("The presentation changed before saving.")
                    return
                if not manual and (not self.settings["enabled"] or self.saved == self.app.document.revision):
                    return
                doc = self.app.document.snapshot()
                path, original, digest = None if detached else self.path, self.original, self.expected
                self.saving = True
                self.since = 0
            try:
                raw = doc.dumps()
                SPTDocument.from_bytes(raw).validate().raise_for_errors()
                if original and not manual:
                    self.store.record(session, original, original.dumps(), True, 1)
                stamp = self.store.record(session, doc, raw, manual, self.settings["retention"])
                with self.app.lock:
                    if self.app.closed or session != self.app.generation:
                        return
                    self.original = None
                    if path and path == self.path and self.app.document.revision == doc.revision:
                        replace_file(path, digest, raw)
                        self.expected = sha256(raw).hexdigest()
                        self.portable = doc.revision
                    self.saved, self.stamp, self.error = doc.revision, stamp, ""
                return raw
            except Exception as exc:
                with self.app.lock:
                    if session == self.app.generation:
                        self.error = str(exc) or "Could not write the presentation."
                if manual:
                    raise
            finally:
                with self.app.lock:
                    if session == self.app.generation:
                        self.saving = False
                        if not self.app.closed and doc.revision != self.app.document.revision:
                            self.changed(True)


def view_state(raw):
    """Only keep bounded viewport values. No paths, handles or authority in the layout."""
    if not isinstance(raw, dict):
        raise BadRequest("Invalid view.")
    slide = raw.get("slide", "")
    ids = raw.get("selection", [])
    if not isinstance(slide, str) or not isinstance(ids, list):
        raise BadRequest("Invalid view selection.")
    view = {"slide": slide[:128], "selection": [s for s in ids[:2048] if isinstance(s, str) and len(s) <= 128],
            "timeline": raw.get("timeline") is True}
    for key, default, low, high in (("zoom", 100, 25, 200), ("left", 0, 0, 1e8), ("top", 0, 0, 1e8),
                                    ("time", 0, 0, 1e9), ("timeZoom", 1, 1, 8)):
        view[key] = finite(raw.get(key, default), key, minimum=low, maximum=high)
    return view


class Sessions:
    """Ordered, addressable document sessions. Content stays in SPTDocument and its existing journal."""
    limit = 32

    def __init__(self, store):
        self.store = store
        self.guard = threading.RLock()
        self.sessions = {}
        self.active = None
        self.recent = []
        self.warnings = []
        self.settings = {**DEFAULTS, **store.prefs.snapshot()}

    def resolve(self, sid=None):
        with self.guard:
            deck = self.sessions.get(sid if sid is not None else self.active)
            if not deck or deck.closed:
                raise Conflict("This presentation is no longer open.")
            return deck

    def register(self, deck, *, remember=True):
        with self.guard:
            if len(self.sessions) >= self.limit:
                raise BadRequest(f"Close a presentation before opening more than {self.limit}.")
            sid = deck.generation
            self.store.protected.add(sid)
            if self.settings["restore"] and remember:
                try:
                    self.pin(deck)
                except Exception:
                    self.store.protected.discard(sid)
                    raise
            self.sessions[sid] = deck
            self.active = sid
            if remember:
                self.persist()
            return deck

    def pin(self, deck):
        # Even a clean, never-edited file needs a checkpoint for a restart without file access.
        doc = deck.document.snapshot()
        self.store.record(deck.generation, doc, doc.dumps(), deck.autosave.portable == doc.revision,
                          self.settings["retention"])

    def restore(self, launch=None, write_file=False):
        if not self.settings["restore"]:
            return
        layout = self.store.layout()
        rows = layout.get("tabs")
        if not isinstance(rows, list):
            return
        seen = set()
        transfers = []
        selected = launched = None
        for row in rows[:self.limit]:
            try:
                sid = row["generation"]
                if isinstance(sid, str) and sid not in seen:
                    self.store.protected.add(sid)
                    seen.add(sid)
            except (TypeError, KeyError):
                continue
        for row in rows[:self.limit]:
            try:
                sid = row["generation"]
                if sid not in seen:
                    continue
                seen.remove(sid)
                doc, stamp = self.store.recover(sid, None, with_time=True)
                if row.get("document", doc.document_id) != doc.document_id:
                    raise BadRequest("Snapshot belongs to another presentation.")
                stale = doc.revision < row["revision"]
                if stale:
                    self.warnings.append("A tab was restored from an earlier valid recovery copy.")
                view = view_state(row["view"])
                name = label(row["name"])
                slides = doc.query_slides(limit=None)
                if view["slide"] not in {s["id"] for s in slides}:
                    view["slide"] = slides[0]["id"]
                    view["selection"] = []
                scene = doc.compile_slide(view["slide"], authored=True)
                visible = {item["id"] for item in scene["commands"]}
                view["selection"] = [s for s in view["selection"] if s in visible]
                portable = row.get("portable")
                if stale or type(portable) is not int or not 0 <= portable <= doc.revision:
                    portable = 0
                # Only a new explicit launch can supply a file destination. Never obtain a path from SQLite.
                same = (launch is not None and not launched and launch.path and launch.path.name == name
                        and launch.document_id == doc.document_id)
                use_file = bool(same and launch.source_digest == doc.source_digest)
                if use_file:
                    doc = launch
                    portable = doc.revision
                elif same and launch.source_digest != row.get("source"):
                    name = name.removesuffix(".spt")[:235] + " (recovered).spt"
                    self.warnings.append("The source changed. Its recovery copy was kept separate.")
                    same = False
                if launch is not None and not launched and not same and len(self.sessions) == self.limit - 1:
                    self.warnings.append("Tab limit reached. The last session remains in Recovery.")
                    continue
                deck = self.create(doc, name=name, remember=False, write_file=use_file and write_file)
                if not use_file:
                    deck.autosave.original = None
                    deck.autosave.expected = row.get("source")
                deck.autosave.portable = portable
                deck.autosave.stamp = stamp
                transfers.append((sid, deck.generation))
                deck.view = view
                if same:
                    launched = deck.generation
                    if not use_file:
                        self.warnings.append("Recovered unsaved changes. Use Save As to choose a destination.")
                if sid == layout.get("active"):
                    selected = deck.generation
            except (SPTError, BadRequest, ValueError, TypeError, KeyError, IndexError):
                self.warnings.append("A missing or invalid workspace entry was skipped. Check Recovery.")
        self.store.protected = set(self.sessions)
        self.active = launched or selected or self.active
        if transfers:
            self.persist(transfers)
        return bool(launched)

    def persist(self, transfers=()):
        if self.settings["restore"]:
            self.store.layout({"active": self.active, "tabs": [
                {"generation": d.generation, "revision": d.document.revision, "name": d.filename, "view": d.view,
                 "document": d.document.document_id, "portable": d.autosave.portable, "source": d.autosave.expected}
                for d in self.sessions.values()]}, transfers)

    def listing(self):
        with self.guard:
            return {"active": self.active, "tabs": [deck.summary() for deck in self.sessions.values()],
                    "recent": [title for _, title in self.recent], "warnings": self.warnings}

    def update_layout(self, data):
        with self.guard:
            sid = data["generation"]
            deck = self.resolve(sid)
            view = view_state(data["view"]) if "view" in data else None
            if "order" in data:
                order = data["order"]
                if not isinstance(order, list) or set(order) != set(self.sessions) or len(order) != len(self.sessions):
                    raise Conflict("The open presentations changed. Refresh the workspace.")
                self.sessions = {key: self.sessions[key] for key in order}
            if view is not None:
                deck.view = view
            if "active" in data:
                self.active = self.resolve(data["active"]).generation
            self.persist()
            return self.listing()

    def close_tabs(self, rows, discard=False):
        from contextlib import ExitStack
        if not isinstance(rows, list) or not rows or len(rows) > self.limit:
            raise BadRequest("Choose presentations to close.")
        targets = {row["generation"]: (self.resolve(row["generation"]), row) for row in rows}
        # Always acquire writer -> session -> registry, like AutoSave.flush. Check the entire batch first.
        with ExitStack() as locks:
            for sid in sorted(targets):
                locks.enter_context(targets[sid][0].autosave.writer)
            for sid in sorted(targets):
                locks.enter_context(targets[sid][0].lock)
            locks.enter_context(self.guard)
            for deck, version in targets.values():
                deck.check(version)
                if deck.show is not None:
                    raise Conflict("End the running slide show before closing this tab.")
                if deck.dirty and not discard:
                    raise Conflict("Save or explicitly discard unsaved changes before closing.")
            for sid, (deck, _) in targets.items():
                if not deck.dirty:
                    self.pin(deck)
                elif deck.autosave.original and deck.autosave.original.revision == deck.autosave.portable:
                    original = deck.autosave.original
                    self.store.record(sid, original, original.dumps(), True, 1)
            for sid, (deck, _) in targets.items():
                if deck.dirty:
                    with self.store.db() as db:
                        db.execute("DELETE FROM snapshots WHERE session=? AND (manual=0 OR revision<>?)",
                                   (sid, deck.autosave.portable))
                if not deck.dirty or any(row["session"] == sid for row in self.store.history()):
                    self.recent.insert(0, (sid, deck.filename))
                deck.closed = True
                if deck.autosave.timer:
                    deck.autosave.timer.cancel()
                deck.proposals.clear()
                del self.sessions[sid]
                self.store.protected.discard(sid)
            del self.recent[10:]
            if not self.sessions:
                self.create(SPTDocument.new())
            elif self.active not in self.sessions:
                self.active = next(reversed(self.sessions))
            self.persist()
            return self.listing()

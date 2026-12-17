"""SPT document lifecycle, revisions, persistence, history and service boundary."""
from __future__ import annotations

import threading
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from src.utils.spatial_formats.common.atomic import file_sha256, write_bytes_atomic
from src.utils.spatial_formats.common.errors import ConflictError as SpatialConflictError

from .spt_paths import guard_paths
from .spt_clipboard import make_clip
from .spt_container import dumps_package, loads_package
from .spt_elements import new_element, shape_payload, text_payload
from .spt_embeds import asset_record, validate_native_bytes
from .spt_interchange import slide_to_svg
from .spt_operations import apply_operations
from .spt_playback import SlideShow
from .spt_pptx import to_pptx
from .spt_rendering import compile_slide
from .spt_slides import new_layout, new_master, new_slide
from .spt_styles import DEFAULT_THEME
from .spt_types import ApplyResult, SaveResult
from .spt_validation import validate_document
from .utils.spt_errors import ConflictError, ReadOnlyDocumentError, SecurityError, ValidationError
from .utils.spt_helpers import new_id


def _new_data(title, *, locale="en", width=960.0, height=540.0, document_id=None):
    master = new_master(); layout = new_layout(master["id"]); slide = new_slide(layout["id"], title="Title slide")
    return {"format_id": "slai.spt", "version": "1.0.0", "profile": "slai.spt/1.0",
            "document_id": document_id or new_id(), "revision": 1, "title": str(title), "locale": str(locale),
            "canvas": {"width": float(width), "height": float(height), "unit": "pt", "origin": "top-left"},
            "theme": deepcopy(DEFAULT_THEME), "masters": [master], "layouts": [layout], "sections": [],
            "slide_order": [slide["id"]], "slides": [slide], "elements": {}, "assets": {},
            "playback": {"mode": "manual", "loop": False, "reduced_motion": False},
            "metadata": {}, "extensions": {}}


class SPTDocument:
    """Editable native presentation. Read-only open is the safe default."""
    def __init__(self, data, assets=None, *, path=None, source_sha256=None, read_only=False, history_limit=100):
        self._data = deepcopy(data); self._assets = dict(assets or {}); self._path = Path(path) if path else None
        self._source_sha256 = source_sha256; self._saved_revision = data["revision"] if source_sha256 else None
        self._read_only = read_only; self._closed = False; self._lock = threading.RLock()
        self._undo = []; self._redo = []; self._history_limit = history_limit; self._idempotency = {}

    @classmethod
    def new(cls, title="Untitled", *, locale="en", width=960.0, height=540.0, document_id=None):
        data = _new_data(title, locale=locale, width=width, height=height, document_id=document_id)
        validate_document(data).raise_for_errors(); return cls(data)

    @classmethod
    def from_template(cls, template, title="Untitled", *, role="title"):
        """A new presentation in a template: the first slide takes the template's title layout."""
        from .spt_templates import start_deck
        data, raws = start_deck(template, title, role=role)
        validate_document(data).raise_for_errors()
        return cls(data, raws)

    @classmethod
    def sample(cls, template):
        """One slide per layout, filled with sample words: what a template looks like. Not meant to be saved."""
        from .spt_templates import sample_deck
        data, raws = sample_deck(template)
        return cls(data, raws)

    @classmethod
    def template_deck(cls, template):
        """A template as an editable presentation (also its export format): a Master slide and one slide per layout."""
        from .spt_templates import editing_deck
        data, raws = editing_deck(template)
        validate_document(data).raise_for_errors()
        return cls(data, raws)

    def to_template(self, *, name=None, description=None, category=None, template_id=None):
        """Read a template deck back into a template. Returns (template, warnings)."""
        from .spt_templates import template_of_editing
        return template_of_editing(self._data, self._assets, name=name, description=description, category=category, template_id=template_id)

    def set_template_identity(self, template):
        """After a template deck is saved to the library it carries on as that template (and version)."""
        with self._lock:
            meta = self._data["metadata"].get("template_edit")
            if meta:
                meta.update(id=template["id"], name=template["name"], description=template["description"],
                            category=template["category"], version=template["version"], builtin=False)

    def extract_template(self, *, template_id, name, description="", category="Custom", slide_ids=None):
        """A template made from this presentation's master art and the chosen slides."""
        from .spt_templates import extract_template
        return extract_template(self._data, self._assets, template_id=template_id, name=name, description=description,
                                category=category, slide_ids=slide_ids)

    @classmethod
    def open(cls, path, *, mode="read"):
        if mode not in {"read", "write"}: raise ValidationError("mode must be read or write")
        raw = Path(path).read_bytes(); package = loads_package(raw)
        validate_document(package.document).raise_for_errors()
        return cls(package.document, package.assets, path=Path(path).absolute(), source_sha256=sha256(raw).hexdigest(),
                   read_only=(mode == "read"))

    @classmethod
    def from_bytes(cls, raw, *, mode="write"):
        if mode not in {"read", "write"}: raise ValidationError("mode must be read or write")
        package = loads_package(bytes(raw)); validate_document(package.document).raise_for_errors()
        return cls(package.document, package.assets, source_sha256=sha256(bytes(raw)).hexdigest(),
                   read_only=(mode == "read"))

    @property
    def document_id(self): return self._data["document_id"]
    @property
    def revision(self): return self._data["revision"]
    @property
    def title(self): return self._data["title"]
    @property
    def theme(self): return deepcopy(self._data["theme"])
    @property
    def read_only(self): return self._read_only
    @property
    def dirty(self): return self._saved_revision is None or self.revision != self._saved_revision
    @property
    def path(self): return self._path

    def _writable(self):
        if self._closed: raise ReadOnlyDocumentError("presentation is closed")
        if self._read_only: raise ReadOnlyDocumentError("presentation is read-only")

    def close(self): self._closed = True
    def __enter__(self): return self
    def __exit__(self, *args): self.close(); return False

    def inspect(self):
        return {"format_id": "slai.spt", "version": "1.0.0", "document_id": self.document_id,
                "revision": self.revision, "title": self.title, "slides": len(self._data["slides"]),
                "objects": len(self._data["elements"]), "assets": len(self._assets), "read_only": self._read_only,
                "dirty": self.dirty}

    def validate(self, mode="strict", *, max_issues=200): return validate_document(self._data, mode=mode, max_issues=max_issues)
    def dumps(self): self.validate().raise_for_errors(); return dumps_package(self._data, self._assets)
    def content_digest(self): return sha256(self.dumps()).hexdigest()

    def apply(self, operations, *, expected_revision=None, operation_id=None, amend=False):
        """Apply `operations` as one revision. `amend` folds them into the last undo step instead of adding one, for a
        correction that belongs to the edit just made (a text box growing to fit its words)."""
        self._writable()
        with self._lock:
            if operation_id and operation_id in self._idempotency: return self._idempotency[operation_id]
            work, result = apply_operations(self._data, operations, expected_revision=expected_revision,
                                            operation_id=operation_id)
            self._guard_motion(work)
            validate_document(work).raise_for_errors()
            from .spt_models import validate_new_assets
            validate_new_assets(self._data, work, self._assets)
            if amend:
                if not self._undo or self._redo or expected_revision != self.revision:
                    raise ConflictError("No current edit to amend.")
                for op in operations:
                    item = self._data["elements"].get(op.get("element_id"))
                    bounds = op.get("updates", {}).get("bounds", {})
                    if (not item or item["kind"] != "text" or item["style"].get("text_fit") != "grow"
                            or op.get("op") != "update_element" or set(op["updates"]) != {"bounds"}
                            or set(op) != {"op", "element_id", "updates"}
                            or any(bounds.get(k) != item["bounds"][k] for k in ("x", "y", "width"))):
                        raise ValidationError("Only measured text height can amend the previous edit.")
            else:
                # The replaced data and assets go on the undo stack as they are: nothing holds them for writing once `work` is current,
                # and an undo that makes them current again takes them off the stack first.
                self._undo.append((self._data, self._assets))
                self._undo = self._undo[-self._history_limit:]
            self._data = work; self._assets = {k: self._assets[k] for k in work["assets"]}; self._redo.clear()
            if operation_id: self._idempotency[operation_id] = result
            return result

    def _guard_motion(self, work):
        """A motion path's tracks only ever change together (see spt_paths)."""
        before = {s["id"]: s["timeline"]["tracks"] for s in self._data["slides"]}
        for slide in work["slides"]:
            tracks = slide["timeline"]["tracks"]
            if slide["id"] in before and tracks != before[slide["id"]]:
                guard_paths(before[slide["id"]], tracks, work["canvas"])

    def undo(self):
        self._writable()
        with self._lock:
            if not self._undo: raise ConflictError("nothing to undo")
            self._redo.append((self._data, self._assets))             # replaced just below, so the stack may keep it without a copy
            data, assets = self._undo.pop(); data["revision"] = self.revision + 1
            self._data, self._assets = data, assets
            return ApplyResult(self.revision, (self.document_id,), warnings=("undo created a new semantic revision",))

    def redo(self):
        self._writable()
        with self._lock:
            if not self._redo: raise ConflictError("nothing to redo")
            self._undo.append((self._data, self._assets))
            data, assets = self._redo.pop(); data["revision"] = self.revision + 1
            self._data, self._assets = data, assets
            return ApplyResult(self.revision, (self.document_id,), warnings=("redo created a new semantic revision",))

    def save(self, path=None, *, overwrite=False, expected_revision=None, expected_sha256=None):
        self._writable(); destination = Path(path or self._path or "")
        if not str(destination): raise ValidationError("save path is required")
        if destination.suffix.lower() != ".spt": raise ValidationError("SPT files require the .spt extension")
        if expected_revision is not None and expected_revision != self.revision: raise ConflictError("unexpected presentation revision")
        if destination.exists():
            current = file_sha256(destination)
            pinned = expected_sha256 or (self._source_sha256 if self._path and destination.absolute() == self._path.absolute() else None)
            if pinned is not None and current != pinned: raise ConflictError("presentation changed on disk")
        raw = self.dumps(); loads_package(raw)
        replaced = destination.exists()
        try: digest = write_bytes_atomic(destination, raw, overwrite=overwrite)
        except SpatialConflictError as exc: raise ConflictError(str(exc), path=str(destination)) from exc
        self._path = destination.absolute(); self._source_sha256 = digest; self._saved_revision = self.revision
        return SaveResult(str(self._path), digest, len(raw), self.document_id, self.revision, replaced)

    def apply_template(self, template, *, scope="all", slide_ids=None, layout=None, expected_revision=None):
        """Put a template into this presentation as one undoable revision. Pictures the template carries are added with it."""
        import base64
        files = [(base64.b64decode(a["data"]), a["media_type"], a.get("filename"), None) for a in (template.get("assets") or {}).values()]
        op = {"op": "apply_template", "template": {k: v for k, v in template.items() if k != "assets"}, "scope": scope,
              **({"slide_ids": list(slide_ids)} if slide_ids else {}), **({"layout": layout} if layout else {})}
        return self.apply_with_assets(files, [op], expected_revision=expected_revision)

    @property
    def layouts(self):
        """Each layout of the deck with the template it came from, for pickers."""
        masters = {m["id"]: m.get("template") for m in self._data["masters"]}
        return [{"id": l["id"], "name": l["name"], "key": l.get("key"), "role": l.get("role"),
                 "template": (masters.get(l["master_id"]) or {}).get("id"), "template_name": (masters.get(l["master_id"]) or {}).get("name"),
                 "placeholders": [{"id": p["id"], "role": p["role"]} for p in l.get("placeholders", [])]} for l in self._data["layouts"]]

    @property
    def templates(self):
        from .spt_templates import templates_in
        return templates_in(self._data)

    @property
    def template_edit(self):
        return deepcopy(self._data["metadata"].get("template_edit"))

    def add_asset(self, raw, *, media_type=None, filename=None, rights=None):
        self._writable(); record = asset_record(bytes(raw), media_type=media_type, filename=filename, rights=rights)
        with self._lock:
            if record["id"] in self._data["assets"]: return record["id"]
            self._undo.append((deepcopy(self._data), deepcopy(self._assets)))
            self._undo = self._undo[-self._history_limit:]
            self._redo.clear()
            self._data["assets"][record["id"]] = record; self._assets[record["id"]] = bytes(raw); self._data["revision"] += 1
        return record["id"]

    def _add_asset_element(self, slide_id, raw, make_element, *, media_type=None, filename=None, rights=None):
        """Publish an asset and its first referencing object as one semantic revision."""
        def insert(ids):
            nonlocal element
            element = make_element(ids[0])
            return [{"op": "add_element", "slide_id": slide_id, "element": element}]

        element = None
        self.apply_with_assets([(raw, media_type, filename, rights)], insert)
        return element["id"]

    def apply_with_asset(self, raw, make_operations, *, media_type, filename=None):
        """Add a file and the operations that use it as one revision."""
        return self.apply_with_assets([(raw, media_type, filename, None)], lambda ids: make_operations(ids[0]))

    def apply_with_assets(self, files, operations, *, expected_revision=None):
        """Stage a batch of immutable assets, validate the entire edit, then publish once."""
        self._writable()
        with self._lock:
            work, staged_assets, ids = deepcopy(self._data), dict(self._assets), []
            for raw, mime, filename, rights in files:
                record = asset_record(bytes(raw), media_type=mime, filename=filename, rights=rights)
                ids.append(record["id"])
                work["assets"].setdefault(record["id"], record)
                staged_assets.setdefault(record["id"], bytes(raw))
            if len(staged_assets) > len(self._assets):
                from .spt_types import DEFAULT_LIMITS
                if sum(map(len, staged_assets.values())) > DEFAULT_LIMITS.max_archive_bytes:
                    raise ValidationError("The combined assets exceed the native presentation size limit.")
            ops = operations(ids) if callable(operations) else operations
            work, result = apply_operations(work, ops, expected_revision=expected_revision)
            validate_document(work).raise_for_errors()
            from .spt_models import validate_new_assets
            validate_new_assets(self._data, work, staged_assets)
            self._undo.append((self._data, self._assets))
            self._undo = self._undo[-self._history_limit:]
            self._data, self._assets = work, staged_assets
            self._redo.clear()
            return result

    def snapshot(self):
        """Independent copy for background serialization. Immutable asset bytes are shared."""
        with self._lock:
            return type(self)(self._data, self._assets, path=self.path, source_sha256=self._source_sha256)

    @property
    def source_digest(self):
        return self._source_sha256

    def visual_asset(self, asset_id):
        from .spt_visual import preview_bytes
        if asset_id not in self._assets:
            raise ValidationError("Visual asset does not exist.")
        return preview_bytes(self._assets[asset_id], self._data["assets"][asset_id]["media_type"])

    def model_render_data(self, asset_id):
        """Read an embedded SGEO asset through the bounded shared view adapter."""
        from .spt_models import MIME, render_data
        with self._lock:
            record = self._data["assets"].get(asset_id)
            if not record or record["media_type"] != MIME or asset_id not in self._assets:
                raise ValidationError("This presentation has no such 3D model.")
            raw = self._assets[asset_id]
        return deepcopy(render_data(raw))

    def audio_asset(self, asset_id):
        """The media type and bytes of a sound in the presentation."""
        with self._lock:
            record = self._data["assets"].get(asset_id)
            if not record or not record["media_type"].startswith("audio/"):
                raise ValidationError("this presentation has no such sound")
            return record["media_type"], self._assets[asset_id]

    def sounds(self):
        """The audio assets by id, with the names they were added under."""
        with self._lock:
            return {i: r.get("filename") or "Sound" for i, r in self._data["assets"].items()
                    if r["media_type"].startswith("audio/")}

    @property
    def music(self):
        with self._lock:
            return deepcopy(self._data["playback"].get("music"))

    @property
    def sections(self):
        """Native section records, detached from the authoritative document."""
        with self._lock:
            return deepcopy(self._data["sections"])

    @property
    def guides(self):
        with self._lock:
            return deepcopy(self._data["extensions"].get("guides", []))

    @property
    def superimposed_layers(self):
        with self._lock:
            from .spt_layers import superimposed
            return deepcopy(superimposed(self._data))

    def duplicate(self, title=None):
        """Independent identity for a presentation copy. Never inherit a write destination."""
        with self._lock:
            data = {**self._data, "document_id": new_id(), "revision": 1,
                    "title": title or (self.title[:507] + " copy")}
            validate_document(data).raise_for_errors()
            return type(self)(data, self._assets)

    def interaction_summary(self):
        from .spt_interactions import describe
        with self._lock:
            return describe(self._data)

    @property
    def session_variables(self):
        from .spt_interactions import variables
        with self._lock:
            return deepcopy(variables(self._data))

    @property
    def session_runtime_variables(self):
        from .spt_interactions import resolve_records
        with self._lock:
            return deepcopy(resolve_records(self._data))

    @property
    def datasets(self):
        """The presentation's shared datasets with the objects that show each one (see spt_datasets)."""
        from .spt_datasets import usage
        with self._lock:
            return usage(self._data)

    def dataset(self, dataset_id):
        """One dataset with its schema and rows."""
        from .spt_datasets import state
        from .utils.spt_errors import ReferenceError
        with self._lock:
            item = state(self._data)["items"].get(dataset_id)
            if item is None:
                raise ReferenceError("dataset does not exist")
            return deepcopy(item)

    @property
    def margins(self):
        with self._lock:
            return deepcopy(self._data["extensions"].get("margins"))

    def to_pptx(self):
        """The deck as PowerPoint bytes, with a report of what PowerPoint cannot hold."""
        with self._lock:
            return to_pptx(self._data, self._assets)

    def copy(self, slide_id, element_ids=None):
        """A self-contained clip of a slide, a list of slide IDs or selected objects for `paste` here or in another presentation."""
        with self._lock:
            return make_clip(self._data, self._assets, slide_id, element_ids)

    def paste(self, clip, *, slide_id=None, index=None, also=(), expected_revision=None):
        """Insert a clip as one revision: slides at `index`, or objects onto `slide_id`. `also` runs first."""
        self._writable()
        operation = {k: v for k, v in clip.items() if k != "assets"}
        if clip["kind"] in ("slide", "slides"):
            operation.update(op="paste_" + clip["kind"])
            if index is not None: operation["index"] = index
        else:
            operation.update(op="paste_elements", slide_id=slide_id, source_slide_id=clip["source_slide_id"])
        with self._lock:
            work = deepcopy(self._data); staged_assets = dict(self._assets)
            for asset_id, (record, raw) in clip["assets"].items():
                work["assets"].setdefault(asset_id, deepcopy(record)); staged_assets.setdefault(asset_id, raw)
            work, result = apply_operations(work, [*also, operation], expected_revision=expected_revision)
            validate_document(work).raise_for_errors()
            from .spt_models import validate_new_assets
            validate_new_assets(self._data, work, staged_assets)
            self._undo.append((self._data, self._assets)); self._undo = self._undo[-self._history_limit:]
            self._data, self._assets = work, staged_assets; self._redo.clear()
            return result

    def add_slide(self, title="Untitled slide", *, index=None, expected_revision=None):
        op = {"op": "add_slide", "title": title}
        if index is not None: op["index"] = index
        result = self.apply([op], expected_revision=expected_revision)
        # A slide made from a layout also changes its placeholder objects, so pick the id that is a slide.
        known = {slide["id"] for slide in self._data["slides"]}
        return next(i for i in result.changed_ids if i in known)

    def add_text(self, slide_id, text, bounds, *, style=None, alt_text=None):
        element = new_element("text", bounds, payload=text_payload(text), style=style,
                              role="paragraph", alt_text=alt_text)
        self.apply([{"op": "add_element", "slide_id": slide_id, "element": element}])
        return element["id"]

    def add_shape(self, slide_id, bounds, *, shape="rectangle", style=None, alt_text=None, text=None):
        element = new_element("shape", bounds, payload=shape_payload(shape, text), style=style,
                              role="paragraph" if text else ("decorative" if alt_text is None else "image"), alt_text=alt_text)
        self.apply([{"op": "add_element", "slide_id": slide_id, "element": element}]); return element["id"]

    def add_image(self, slide_id, raw, bounds, *, media_type=None, filename=None, alt_text, fit="contain", style=None):
        return self._add_asset_element(slide_id, raw,
            lambda asset_id: new_element("image", bounds, payload={"asset_id": asset_id, "fit": fit},
                                         style=style, role="image", alt_text=alt_text),
            media_type=media_type, filename=filename)

    def add_table(self, slide_id, rows, bounds, *, style=None, alt_text=None):
        element = new_element("table", bounds, payload={"rows": rows}, style=style,
                              role="table", alt_text=alt_text)
        self.apply([{"op": "add_element", "slide_id": slide_id, "element": element}]); return element["id"]

    def add_chart(self, slide_id, series, bounds, *, chart_type="column", categories=None, style=None, alt_text):
        element = new_element("chart", bounds, payload={"chart_type": chart_type, "categories": categories or [],
                              "series": series}, style=style, role="chart", alt_text=alt_text)
        self.apply([{"op": "add_element", "slide_id": slide_id, "element": element}]); return element["id"]

    def add_equation(self, slide_id, source, bounds, *, syntax="latex", style=None, alt_text=None):
        element = new_element("equation", bounds, payload={"source": source, "syntax": syntax}, style=style,
                              role="equation", alt_text=alt_text)
        self.apply([{"op": "add_element", "slide_id": slide_id, "element": element}]); return element["id"]

    def add_native_embed(self, slide_id, kind, raw, bounds, *, alt_text, view=None, filename=None):
        options = {"view": view or {}}
        if kind == "sdrw":
            from .spt_visual import drawing_preview
            _, _, _, metadata = drawing_preview(bytes(raw))
            options = {"view": {**(view or {}), **metadata}, "visual": True}
        else:
            validate_native_bytes(kind, bytes(raw))
            if kind == "sgeo" and isinstance(view, dict) and "dynamic3d" in view:
                from .spt_models import render_data, validate_view
                validate_view(view["dynamic3d"])
                render_data(bytes(raw))
        return self._add_asset_element(slide_id, raw,
            lambda asset_id: new_element(kind, bounds, payload={"asset_id": asset_id, **options},
                                         role="image", alt_text=alt_text),
            filename=filename, media_type={"sldc": "application/vnd.slai.sldc+zip",
                "sdrw": "application/vnd.slai.sdrw+zip", "sgeo": "application/vnd.slai.sgeo+zip"}[kind])

    @property
    def playback_options(self):
        return deepcopy(self._data["playback"])

    def history_state(self):
        return {"undo": bool(self._undo), "redo": bool(self._redo)}

    def slide_details(self, slide_id, *, include_elements=True):
        from .utils.spt_errors import ReferenceError
        slide = next((s for s in self._data["slides"] if s["id"] == slide_id), None)
        if slide is None:
            raise ReferenceError("slide does not exist")
        result = deepcopy(slide)
        if include_elements:
            result["elements"] = [deepcopy(self._data["elements"][i]) for i in slide["object_ids"]]
        return result

    def raster_asset(self, asset_id):
        """Only recognized inert bitmap formats may be displayed by the local web client."""
        from .spt_embeds import _detect_type
        from .utils.spt_errors import ReferenceError
        if asset_id not in self._assets:
            raise ReferenceError("image does not exist")
        raw = self._assets[asset_id]
        mime = _detect_type(raw)
        if mime not in {"image/png", "image/jpeg", "image/gif"}:
            raise ValidationError("preview requires a PNG, JPEG or GIF image")
        return mime, raw

    def start_show(self, **kwargs):
        with self._lock:
            return SlideShow(self, **kwargs)

    def query_slides(self, *, text=None, include_hidden=True, limit=100):
        rows = []
        for slide in self._data["slides"]:
            if text is not None:
                haystack = slide["title"] + " " + " ".join(str(self._data["elements"][i]["payload"]) for i in slide["object_ids"])
                if text.casefold() not in haystack.casefold(): continue
            if include_hidden or not slide["hidden"]:
                layout = next((l for l in self._data["layouts"] if l["id"] == slide["layout_id"]), {})
                rows.append({"id": slide["id"], "title": slide["title"], "hidden": slide["hidden"],
                             "object_count": len(slide["object_ids"]), "layout_id": slide["layout_id"], "role": layout.get("role")})
            if limit is not None and len(rows) >= limit: break
        return rows

    def add_morph(self, slide_id, source, destination, *, options=None, duration=1., delay=0.,
                  trigger="after-previous", easing="ease-in-out", repeat=1, expected_revision=None):
        """Add one directed edge to the native timeline, retaining both editable elements."""
        tracks = self.slide_details(slide_id, include_elements=False)["timeline"]["tracks"]
        track = {"id": new_id(), "effect": "morph", "property": "morph", "target_id": source,
                 "order": 1+max((t.get("order", 0) for t in tracks), default=-1),
                 "morph": {**(options or {}), "to": destination}, "trigger": trigger, "easing": easing,
                 "delay": delay, "duration": duration, "repeat": repeat,
                 "keyframes": [{"offset": 0, "value": 0}, {"offset": 1, "value": 1}]}
        self.apply([{"op": "add_animation", "slide_id": slide_id, "track": track}], expected_revision=expected_revision)
        return track["id"]

    def compile_transition(self, source, destination, progress, *, options=None, source_state=None, destination_state=None):
        from .spt_morph_routes import morph_scene
        from .spt_morph_spec import validate_options
        from .utils.spt_helpers import finite
        if options is None:
            options = self.slide_details(destination, include_elements=False)["transition"].get("morph", {})
        validate_options(options, route=True)
        return morph_scene(self.compile_slide(source, **(source_state or {})),
                           self.compile_slide(destination, **(destination_state or {})),
                           options, finite(progress, "progress", minimum=0, maximum=1))

    def compile_slide(self, slide_id, **kwargs): return compile_slide(self._data, slide_id, **kwargs)
    def find_text(self, find, *, scope="slide", slide_id=None, case_sensitive=False, whole_word=False, limit=500):
        """Where words occur, for the Find and Replace preview. Read only. Offsets count Unicode code points in the paragraph."""
        from .spt_richtext import matches
        if scope not in {"slide", "deck"}: raise ValidationError("scope is slide or deck")
        with self._lock:
            slides = [s for s in self._data["slides"] if scope == "deck" or s["id"] == slide_id]
            if scope == "slide" and not slides:
                from .utils.spt_errors import ReferenceError
                raise ReferenceError("slide does not exist")
            found, total = [], 0
            for slide in slides:
                for eid in slide["object_ids"]:
                    element = self._data["elements"][eid]
                    if element["kind"] not in {"text", "shape"} or "paragraphs" not in element["payload"]: continue
                    paragraphs = element["payload"]["paragraphs"]
                    for index, offset, length in matches(paragraphs, find, case_sensitive=case_sensitive, whole_word=whole_word):
                        total += 1
                        if len(found) < limit:
                            line = "".join(r["text"] for r in paragraphs[index]["runs"])
                            found.append({"slide_id": slide["id"], "slide": slide["title"], "element_id": eid, "element": element["name"],
                                          "paragraph": index, "offset": offset, "length": length, "locked": element["locked"],
                                          "before": line[max(0, offset - 24):offset], "match": line[offset:offset + length],
                                          "after": line[offset + length:offset + length + 24]})
            return {"matches": found, "total": total, "truncated": total > len(found)}

    def to_svg(self, slide_id, **kwargs): return slide_to_svg(self._data, slide_id, assets=self._assets, **kwargs)
    def to_agent_bundle(self, *, include_text=True, limit=100):
        slides = []
        for item in self._data["slides"][:limit]:
            row = {"id": item["id"], "title": item["title"], "hidden": item["hidden"], "objects": []}
            for eid in item["reading_order"]:
                element = self._data["elements"][eid]
                record = {"id": eid, "kind": element["kind"], "role": element["accessibility"]["role"],
                          "alt_text": element["accessibility"]["alt_text"]}
                if include_text and "paragraphs" in element["payload"]: record["paragraphs"] = deepcopy(element["payload"].get("paragraphs", []))
                row["objects"].append(record)
            slides.append(row)
        return {"format": "slai.spt/1.0", "document_id": self.document_id, "revision": self.revision,
                "digest": self.content_digest(), "title": self.title, "slides": slides}


class SPTService:
    """Host boundary: every privileged action requires an explicit authorization callback."""
    SCOPES = frozenset({"read", "edit", "comment", "present", "export", "share"})

    def __init__(self, authorize):
        if not callable(authorize): raise TypeError("authorize callback is required")
        self._authorize = authorize

    def _check(self, scope, context, document):
        if scope not in self.SCOPES or not self._authorize(scope, context, document.document_id, document.revision):
            raise SecurityError("SPT operation is not authorized", context={"scope": scope})

    def query(self, document, context, **kwargs): self._check("read", context, document); return document.query_slides(**kwargs)
    def apply(self, document, operations, context, **kwargs): self._check("edit", context, document); return document.apply(operations, **kwargs)
    def present(self, document, slide_id, context, **kwargs): self._check("present", context, document); return document.compile_slide(slide_id, **kwargs)
    def export_svg(self, document, slide_id, context, **kwargs): self._check("export", context, document); return document.to_svg(slide_id, **kwargs)

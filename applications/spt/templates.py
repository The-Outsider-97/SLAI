"""Template library: the built-in designs plus the user's own, and what the editor does with them."""
from __future__ import annotations

import json
import re
from collections import OrderedDict
from uuid import uuid4

from applications.tools.errors import BadRequest, NotFound
from src.utils.spt import SPTError
from src.utils.presentation_formats.spt_template_library import builtin
from src.utils.presentation_formats.spt_templates import validate_template
from src.utils.spt import SPTDocument

CATEGORIES = ("Business", "Creative", "Lifestyle", "Technical", "Basic", "Custom")


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30] or "template"


def card(template):
    """What the Templates tab needs to list a template; the pictures it may carry stay out."""
    theme = template["theme"]["colors"]
    return {"id": template["id"], "name": template["name"], "description": template["description"], "category": template["category"],
            "version": template["version"], "builtin": template["builtin"],
            "colors": [theme.get(k, "#808080") for k in ("background", "accent1", "accent2", "accent3", "dark")],
            "layouts": [{"key": l["key"], "role": l["role"], "name": l["name"]} for l in template["layouts"]]}


class Library:
    """Built-ins are read-only and rebuilt from code; user templates live in the workspace database."""

    def __init__(self, store):
        self.store = store
        self.samples = OrderedDict()      # (id, version, updated-stamp) -> sample document, so thumbnails are made once

    def all(self):
        return builtin() + self.store.templates()

    def get(self, key):
        found = builtin(key) or self.store.template(key)
        if not found:
            raise NotFound("That template is no longer available.")
        return found

    def cards(self, query="", category=""):
        out = [card(t) for t in self.all()]
        q = query.strip().lower()
        if q:
            out = [c for c in out if q in c["name"].lower() or q in c["description"].lower() or q in c["category"].lower()]
        if category:
            out = [c for c in out if c["category"] == category]
        return out

    def sample(self, key):
        template = self.get(key)
        stamp = (template["id"], template["version"], json.dumps(template, sort_keys=True).__hash__())
        if stamp not in self.samples:
            self.samples[stamp] = SPTDocument.sample(template)
            while len(self.samples) > 12:
                self.samples.popitem(last=False)
        self.samples.move_to_end(stamp)
        return self.samples[stamp]

    def scene(self, key, layout):
        doc = self.sample(key)
        template = self.get(key)
        keys = [l["key"] for l in template["layouts"]]
        if layout not in keys:
            raise NotFound("That layout is not in this template.")
        slide = doc.query_slides(limit=None)[keys.index(layout)]
        return doc.compile_slide(slide["id"], authored=False)

    def _fresh_id(self, name):
        base = _slug(name)
        taken = {t["id"] for t in self.all()}
        key = base
        while key in taken:
            key = f"{base}-{uuid4().hex[:6]}"
        return key

    def save(self, template, *, as_new=False, name=None):
        """Keep a user template. Built-in ids are never overwritten: saving over one makes a copy."""
        template = dict(template)
        if name:
            template["name"] = name.strip()[:120]
        if as_new or builtin(template["id"]):
            template["id"] = self._fresh_id(template["name"])
            template["version"] = 1
        else:
            previous = self.store.template(template["id"])
            if previous:
                template["version"] = previous["version"] + 1
        template["builtin"] = False
        if template.get("category") in (None, "", "Basic"):
            template["category"] = "Custom"
        template = validate_template(template)
        self.store.keep_template(template)
        return template

    def manage(self, data):
        action, key = data.get("action"), data.get("id")
        template = self.get(key)
        if action == "duplicate":
            copy = {**template, "id": self._fresh_id(template["name"] + " copy"), "name": (template["name"] + " copy")[:120], "version": 1, "builtin": False}
            return self.save(copy, as_new=True)
        if template["builtin"]:
            raise BadRequest("Built-in templates cannot be changed. Duplicate it to make your own.")
        if action == "rename":
            name = str(data.get("name", "")).strip()
            if not 1 <= len(name) <= 120:
                raise BadRequest("Enter a name between 1 and 120 characters.")
            template["name"] = name
            if "description" in data:
                template["description"] = str(data["description"])[:600]
            if data.get("category") in CATEGORIES:
                template["category"] = data["category"]
            self.store.keep_template(validate_template(template))
            return template
        if action == "delete":
            self.store.drop_template(key)
            return {"id": key}
        raise BadRequest("Unknown template command.")

    def imported(self, raw):
        """A template from a .spt file made by Export (or any deck), or from a template JSON file."""
        if raw[:2] == b"PK":
            try:
                doc = SPTDocument.from_bytes(raw)
                if doc.template_edit:
                    template, _ = doc.to_template()
                else:
                    template = doc.extract_template(template_id=_slug(doc.title), name=doc.title, category="Custom")
            except SPTError as exc:
                raise BadRequest(f"This file is not a usable template: {exc}") from exc
        else:
            try:
                template = json.loads(raw.decode("utf-8"))
            except ValueError as exc:
                raise BadRequest("This file is not a template.") from exc
        try:
            template = validate_template(template)
        except SPTError as exc:
            raise BadRequest(f"This file is not a usable template: {exc}") from exc
        return self.save(template, as_new=True, name=template["name"])

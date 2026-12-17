"""Deterministic theme -> master -> layout -> slide -> object style cascade."""
from __future__ import annotations

from . import spt_paint
from copy import deepcopy

from .utils.spt_errors import ReferenceError, ValidationError
from .utils.spt_helpers import json_safe, merge

DEFAULT_THEME = {
    "name": "SLAI Default", "colors": {"background": "#ffffff", "text": "#111827",
    "accent1": "#2563eb", "accent2": "#0f766e"},
    "fonts": {"heading": ["Inter", "Arial", "sans-serif"],
              "body": ["Inter", "Arial", "sans-serif"]},
    "object": {"opacity": 1.0}, "text": {"font_size": 24.0, "color": "@text"},
}


def validate_theme(theme):
    if not isinstance(theme, dict) or not isinstance(theme.get("name"), str):
        raise ValidationError("invalid presentation theme")
    return json_safe(theme)


def _tokens(value, colors, stack=()):
    if isinstance(value, str) and value.startswith("@"):
        key = value[1:]
        if key in stack: raise ValidationError("cyclic theme color token")
        if key not in colors: raise ReferenceError("unknown theme color token")
        return _tokens(colors[key], colors, stack + (key,))
    if isinstance(value, dict): return {k: _tokens(v, colors, stack) for k, v in value.items()}
    if isinstance(value, list): return [_tokens(v, colors, stack) for v in value]
    return value


def resolve_tokens(value, colors):
    """Like the cascade's colour tokens, but a colour the theme lacks becomes grey: master art must still draw under another theme."""
    if isinstance(value, str) and value.startswith("@"):
        found = colors.get(value[1:])
        return resolve_tokens(found, colors) if isinstance(found, str) and found != value else "#808080"
    if isinstance(value, dict): return {k: resolve_tokens(v, colors) for k, v in value.items()}
    if isinstance(value, list): return [resolve_tokens(v, colors) for v in value]
    return value


def _layer(base, over):
    """One level of the cascade. A level that sets a fill or a paint replaces the inherited one, whichever kind it was."""
    base = deepcopy(base)
    spt_paint.layer(base, over)
    return merge(base, over)


def resolve_style(document, slide, element):
    theme = validate_theme(document["theme"])
    masters = {m["id"]: m for m in document["masters"]}
    layouts = {l["id"]: l for l in document["layouts"]}
    layout = layouts[slide["layout_id"]]
    master = masters[layout["master_id"]]
    result = theme.get("object", {})
    if element["kind"] == "text" or "paragraphs" in element["payload"]:
        result = merge(result, theme.get("text", {}))
    result = _layer(result, master.get("style", {}))
    result = _layer(result, layout.get("style", {}))
    link = element.get("placeholder")
    if link:
        slot = next((p for p in layout.get("placeholders", []) if p["id"] == link["id"]), None)
        if slot: result = _layer(result, slot.get("style", {}))
    result = _layer(result, element.get("style", {}))
    return _tokens(result, theme.get("colors", {}))


def resolve_background(document, slide):
    colors = document["theme"].get("colors", {})
    layout = next((l for l in document["layouts"] if l["id"] == slide["layout_id"]), {})
    return _tokens({"fill": colors.get("background", "#ffffff"), **layout.get("background", {}), **slide["background"]}, colors)

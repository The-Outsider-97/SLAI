"""Deterministic theme -> master -> layout -> slide -> object style cascade."""
from __future__ import annotations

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


def resolve_style(document, slide, element):
    theme = validate_theme(document["theme"])
    masters = {m["id"]: m for m in document["masters"]}
    layouts = {l["id"]: l for l in document["layouts"]}
    layout = layouts[slide["layout_id"]]
    master = masters[layout["master_id"]]
    result = theme.get("object", {})
    if element["kind"] == "text" or "paragraphs" in element["payload"]:
        result = merge(result, theme.get("text", {}))
    result = merge(result, master.get("style", {}))
    result = merge(result, layout.get("style", {}))
    result = merge(result, element.get("style", {}))
    return _tokens(result, theme.get("colors", {}))


def resolve_background(document, slide):
    colors = document["theme"].get("colors", {})
    return _tokens({"fill": colors.get("background", "#ffffff"), **slide["background"]}, colors)

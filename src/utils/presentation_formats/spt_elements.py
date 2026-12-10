"""Presentation object construction and semantic validation."""
from __future__ import annotations

from copy import deepcopy

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite, json_safe, new_id, require_id

KINDS = frozenset({"text", "shape", "image", "connector", "table", "chart", "equation",
                   "audio", "video", "sldc", "sdrw", "sgeo", "group"})
ROLES = frozenset({"none", "title", "heading", "paragraph", "image", "table", "chart",
                   "equation", "media", "decorative"})


def bounds(value):
    if not isinstance(value, dict) or set(value) != {"x", "y", "width", "height"}:
        raise ValidationError("bounds require x, y, width and height")
    out = {k: finite(v, f"bounds.{k}") for k, v in value.items()}
    if out["width"] < 0 or out["height"] < 0:
        raise ValidationError("bounds dimensions cannot be negative")
    return out


def transform(value=None):
    value = value or {}
    if not isinstance(value, dict) or set(value) - {"rotation", "scale_x", "scale_y", "skew_x", "skew_y"}:
        raise ValidationError("invalid transform")
    out = {"rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0, "skew_x": 0.0, "skew_y": 0.0}
    out.update({k: finite(v, f"transform.{k}") for k, v in value.items()})
    if abs(out["scale_x"]) < 1e-9 or abs(out["scale_y"]) < 1e-9:
        raise ValidationError("transform scale cannot be zero")
    return out


def text_payload(text="", *, paragraphs=None):
    if paragraphs is None:
        paragraphs = [{"runs": [{"text": str(text), "style": {}}], "style": {}}]
    return {"paragraphs": json_safe(paragraphs), "overflow": "clip", "fit": "none"}


def new_element(kind: str, element_bounds: dict, *, payload=None, element_id=None, style=None,
                name=None, role="none", alt_text=None, parent_id=None, z_index=0,
                locked=False, visible=True, element_transform=None):
    if kind not in KINDS:
        raise ValidationError("unsupported SPT element kind")
    if role not in ROLES:
        raise ValidationError("unsupported accessibility role")
    if type(z_index) is not int:
        raise ValidationError("z_index must be an integer")
    if role not in {"decorative", "none"} and kind in {"image", "chart", "sdrw", "sgeo"} and not alt_text:
        raise ValidationError("non-decorative visual content requires alt_text")
    return {
        "id": require_id(element_id, "element_id") if element_id else new_id(),
        "kind": kind, "name": name or kind.title(), "bounds": bounds(element_bounds),
        "transform": transform(element_transform), "parent_id": parent_id, "z_index": z_index,
        "style": json_safe(style or {}), "visible": bool(visible), "locked": bool(locked),
        "accessibility": {"role": role, "alt_text": alt_text},
        "payload": json_safe(payload or (text_payload() if kind == "text" else {})),
    }


def validate_element(value: dict, *, asset_ids=frozenset()):
    required = {"id", "kind", "name", "bounds", "transform", "parent_id", "z_index", "style",
                "visible", "locked", "accessibility", "payload"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValidationError("invalid presentation element fields")
    require_id(value["id"])
    if value["kind"] not in KINDS or not isinstance(value["name"], str):
        raise ValidationError("invalid presentation element")
    bounds(value["bounds"]); transform(value["transform"]); json_safe(value["style"]); json_safe(value["payload"])
    if value["parent_id"] is not None: require_id(value["parent_id"], "parent_id")
    if type(value["z_index"]) is not int or type(value["visible"]) is not bool or type(value["locked"]) is not bool:
        raise ValidationError("invalid presentation element flags")
    acc = value["accessibility"]
    if not isinstance(acc, dict) or set(acc) != {"role", "alt_text"} or acc["role"] not in ROLES:
        raise ValidationError("invalid accessibility metadata")
    asset_id = value["payload"].get("asset_id") if isinstance(value["payload"], dict) else None
    if asset_id is not None and asset_id not in asset_ids:
        raise ValidationError("element refers to a missing asset")
    payload = value["payload"]
    kind = value["kind"]
    if kind == "text":
        if not isinstance(payload.get("paragraphs"), list): raise ValidationError("text payload requires paragraphs")
    elif kind == "image":
        if asset_id is None: raise ValidationError("image payload requires an asset_id")
        if payload.get("fit", "contain") not in {"contain", "cover", "stretch", "none"}: raise ValidationError("invalid image fit")
    elif kind == "table":
        rows = payload.get("rows")
        if not isinstance(rows, list) or not rows or any(not isinstance(row, list) for row in rows):
            raise ValidationError("table payload requires a non-empty row matrix")
        width = len(rows[0])
        if width == 0 or any(len(row) != width for row in rows): raise ValidationError("table rows must be rectangular")
    elif kind == "chart":
        series = payload.get("series")
        if not isinstance(series, list) or not series: raise ValidationError("chart payload requires series")
        for item in series:
            if not isinstance(item, dict) or set(item) - {"name", "values", "unit", "source_id", "uncertainty"} or not isinstance(item.get("values"), list):
                raise ValidationError("invalid chart series")
            for number in item["values"]: finite(number, "chart value")
    elif kind == "equation":
        if not isinstance(payload.get("source"), str) or payload.get("syntax") not in {"latex", "mathml", "plain"}:
            raise ValidationError("equation requires source and supported syntax")
    elif (kind in {"sldc", "sdrw", "sgeo"} and asset_id is None
          and not isinstance(payload.get("source_ref"), dict)):
        raise ValidationError("native embed requires immutable asset or source_ref")
    return deepcopy(value)

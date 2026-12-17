"""Presentation object construction and semantic validation."""
from __future__ import annotations

from copy import deepcopy

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite, json_safe, new_id, require_id

KINDS = frozenset({"text", "shape", "image", "connector", "table", "chart", "equation", "diagram",
                   "audio", "video", "sldc", "sdrw", "sgeo", "group"})
ROLES = frozenset({"none", "title", "heading", "paragraph", "image", "table", "chart", "diagram",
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


def shape_payload(shape, text=None):
    """Use the same paragraph boundaries for new labels as for inline edits."""
    payload = {"shape": shape}
    if text is not None:
        if not isinstance(text, str):
            raise ValidationError("Shape text must be a string.")
        payload.update(edit_text(text_payload(), text.replace("\r\n", "\n").replace("\r", "\n")))
    return payload


def _edit_runs(runs, text):
    """Keep styling on the unchanged prefix and suffix of one paragraph."""
    old = "".join(r["text"] for r in runs)
    if old == text:
        return runs
    prefix = 0
    while prefix < min(len(old), len(text)) and old[prefix] == text[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(old), len(text)) - prefix and old[-1-suffix] == text[-1-suffix]:
        suffix += 1
    result = []
    def append(template, value):
        if not value:
            return
        record = {**template, "text": value}
        if result and {**result[-1], "text": value} == record:
            result[-1]["text"] += value
        else:
            result.append(record)
    start = 0
    insertion_style = runs[0] if runs else {"style": {}}
    for run in runs:
        if start < prefix:
            append(run, run["text"][:prefix-start])
            insertion_style = run
        start += len(run["text"])
    append(insertion_style, text[prefix:len(text)-suffix])
    start = 0
    for run in runs:
        end = start + len(run["text"])
        if end > len(old)-suffix:
            append(run, run["text"][max(0, len(old)-suffix-start):])
        start = end
    return result or [{**insertion_style, "text": ""}]


def edit_text(payload, value):
    if not isinstance(value, str):
        raise ValidationError("text must be a string")
    paragraphs = payload["paragraphs"]
    lines = value.split("\n")
    originals = ["".join(r["text"] for r in p["runs"]) for p in paragraphs]
    if "\n".join(originals) == value:
        return payload
    # Anchor unchanged trailing paragraphs when a paragraph is inserted or removed.
    tail = 0
    while tail < min(len(lines), len(originals)) and lines[-tail-1] == originals[-tail-1]:
        tail += 1
    edited = []
    for i, line in enumerate(lines[:len(lines)-tail]):
        base = paragraphs[i] if i < len(paragraphs)-tail else {"style": {}, "runs": []}
        edited.append({**base, "runs": _edit_runs(base["runs"], line)})
    if tail:
        edited.extend(paragraphs[-tail:])
    return {**payload, "paragraphs": edited}


def new_element(kind: str, element_bounds: dict, *, payload=None, element_id=None, style=None,
                name=None, role="none", alt_text=None, parent_id=None, z_index=0,
                locked=False, visible=True, element_transform=None):
    if kind not in KINDS:
        raise ValidationError("unsupported SPT element kind")
    if role not in ROLES:
        raise ValidationError("unsupported accessibility role")
    if type(z_index) is not int:
        raise ValidationError("z_index must be an integer")
    if role not in {"decorative", "none"} and kind in {"image", "chart", "diagram", "sdrw", "sgeo"} and not alt_text:
        raise ValidationError("non-decorative visual content requires alt_text")
    return {
        "id": require_id(element_id, "element_id") if element_id else new_id(),
        "kind": kind, "name": name or kind.title(), "bounds": bounds(element_bounds),
        "transform": transform(element_transform), "parent_id": parent_id, "z_index": z_index,
        "style": json_safe(style or {}), "visible": bool(visible), "locked": bool(locked),
        "accessibility": {"role": role, "alt_text": alt_text},
        "payload": json_safe(payload or (text_payload() if kind == "text" else {})),
    }


def validate_crop(value):
    """The share of the picture cut from each side, and the picture's own width over height. The file is untouched."""
    if not isinstance(value, dict) or set(value) != {"left", "top", "right", "bottom", "aspect"}:
        raise ValidationError("a crop has left, top, right, bottom and aspect")
    for key in ("left", "top", "right", "bottom"):
        finite(value[key], f"crop {key}", minimum=0, maximum=0.99)
    finite(value["aspect"], "picture aspect", minimum=0.001, maximum=1000)
    if value["left"] + value["right"] > 0.99 or value["top"] + value["bottom"] > 0.99:
        raise ValidationError("a crop must leave part of the picture")


def validate_action(action):
    """The inert action record carried by an object, not executable code."""
    if not isinstance(action, dict):
        raise ValidationError("an object action must be a record")
    if set(action) == {"slide_id"}:
        require_id(action["slide_id"], "action slide id")
    elif action.get("kind") == "sequence":
        from .spt_interactions import validate_sequence
        validate_sequence(action)
    elif set(action) != {"kind"} or action["kind"] != "return":
        raise ValidationError("unsupported object action")


def validate_element(value: dict, *, asset_ids=frozenset()):
    required = {"id", "kind", "name", "bounds", "transform", "parent_id", "z_index", "style",
                "visible", "locked", "accessibility", "payload"}
    if not isinstance(value, dict) or set(value) - {"action", "lineage", "placeholder", "edit_hidden", "session_binding"} != required:
        raise ValidationError("invalid presentation element fields")
    if "edit_hidden" in value and type(value["edit_hidden"]) is not bool:
        raise ValidationError("edit_hidden is true or false")
    if "action" in value:
        validate_action(value["action"])
    if "lineage" in value: require_id(value["lineage"], "object lineage")
    if "placeholder" in value:
        link = value["placeholder"]
        from .spt_templates import PLACEHOLDER_ROLES
        if not isinstance(link, dict) or set(link) != {"id", "role"} or link["role"] not in PLACEHOLDER_ROLES or not isinstance(link["id"], str) or not 0 < len(link["id"]) <= 48:
            raise ValidationError("a placeholder link has an id and a role")
    require_id(value["id"])
    if value["kind"] not in KINDS or not isinstance(value["name"], str):
        raise ValidationError("invalid presentation element")
    if not isinstance(value["style"], dict) or not isinstance(value["payload"], dict):
        raise ValidationError("style and payload must be objects")
    bounds(value["bounds"]); transform(value["transform"]); json_safe(value["style"]); json_safe(value["payload"])
    from .spt_paint import check_style
    value = {**value, "style": check_style(value["style"])}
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
    if "session_binding" in value:
        from .spt_interactions import validate_binding
        validate_binding(value["session_binding"], value)
    if kind == "shape" and "contours" in payload:
        from .spt_interpolation import checked_geometry
        if not isinstance(payload["contours"], list) or not 1 <= len(payload["contours"]) <= 32 or "geometry" not in payload:
            raise ValidationError("Provide a main outline and up to 32 additional contours.")
        for contour in payload["contours"]:
            checked_geometry(contour)
    if kind in {"shape","sdrw"} and "geometry" in payload:
        from .spt_interpolation import checked_geometry
        checked_geometry(payload["geometry"])
    if kind == "sdrw" and "stroke_width" in value["style"]:
        finite(value["style"]["stroke_width"], "stroke width", minimum=0, maximum=1000)
    if kind == "sdrw" and payload.get("visual"):
        from .spt_interpolation import checked_geometry
        view=payload.get("view",{})
        if not isinstance(view, dict):
            raise ValidationError("Invalid drawing view.")
        if "outline" in view:
            checked_geometry(view["outline"])
            if not isinstance(view.get("paint"), dict):
                raise ValidationError("Expected drawing style.")
            if set(view["paint"]) != {"fill", "stroke", "stroke_width"}:
                raise ValidationError("Invalid drawing paint fields.")
            finite(view["paint"].get("stroke_width"),"stroke width",minimum=0,maximum=1000)
            if not all(isinstance(view["paint"][k], str) for k in ("fill", "stroke")):
                raise ValidationError("Invalid drawing colors.")
    if kind in {"shape", "text"}:
        style = value["style"]
        for key, choices in {"text_fit": ("fixed", "scale", "auto", "grow"), "overflow_mode": ("clip", "visible", "scroll"),
                             "vertical_align": ("top", "middle", "bottom")}.items():
            if key in style and style[key] not in choices:
                raise ValidationError(f"invalid {key}")
        for key, low, high in (("padding",0,2000), ("paragraph_spacing",0,1000), ("line_spacing",.1,10),
                               ("letter_spacing",-100,500), ("font_weight",1,1000), ("stroke_width",0,1000),
                               ("columns",1,8), ("column_gap",0,500)):
            if key in style: finite(style[key], key, minimum=low, maximum=high)
    if kind == "text" or (kind == "shape" and "paragraphs" in payload):
        if not isinstance(payload.get("paragraphs"), list) or len(payload["paragraphs"])>10000: raise ValidationError("text payload requires paragraphs")
        for paragraph in payload["paragraphs"]:
            if not isinstance(paragraph, dict) or not isinstance(paragraph.get("runs"), list):
                raise ValidationError("a paragraph requires text runs")
            if any(not isinstance(run, dict) or not isinstance(run.get("text"), str) for run in paragraph["runs"]):
                raise ValidationError("a text run requires a string")
        from .spt_richtext import check_paragraphs
        check_paragraphs(payload["paragraphs"])
    elif kind == "image":
        if asset_id is None: raise ValidationError("image payload requires an asset_id")
        if payload.get("fit", "contain") not in {"contain", "cover", "stretch", "none"}: raise ValidationError("invalid image fit")
        if "crop" in payload: validate_crop(payload["crop"])
    elif kind == "table":
        from .spt_tables import validate as validate_table
        validate_table(payload)
    elif kind == "chart":
        from .spt_charts import validate as validate_chart
        validate_chart(payload)
    elif kind == "diagram":
        from .spt_diagrams import validate as validate_diagram
        validate_diagram(payload)
    elif kind == "connector":
        from .spt_connectors import validate as validate_connector
        validate_connector(payload)
    elif kind == "equation":
        if not isinstance(payload.get("source"), str) or payload.get("syntax") not in {"latex", "mathml", "plain"}:
            raise ValidationError("equation requires source and supported syntax")
    elif (kind in {"sldc", "sdrw", "sgeo"} and asset_id is None
          and not isinstance(payload.get("source_ref"), dict)):
        raise ValidationError("native embed requires immutable asset or source_ref")
    if kind == "sgeo" and isinstance(payload.get("view"), dict) and "dynamic3d" in payload["view"]:
        from .spt_models import validate_view
        validate_view(payload["view"]["dynamic3d"])
        if asset_id is None or value.get("action"):
            raise ValidationError("Interactive 3D models require an embedded asset and use camera gestures, not object links.")
    return deepcopy(value)

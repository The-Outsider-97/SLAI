"""Deterministic, bounded and integrity-checked SPT ZIP package I/O."""
from __future__ import annotations

import io
import zipfile
import zlib
from copy import deepcopy
from dataclasses import dataclass

from .spt_types import DEFAULT_LIMITS
from .spt_animations import BASIC_EASINGS, EASINGS, MOTION_PROPERTIES, PATH_PROPERTIES
from .spt_sound import sound_refs
from .spt_timeline import has_ordered_replacements
from .spt_transitions import EXTENDED_TRANSITIONS
from .utils.spt_errors import (
    IntegrityError,
    ResourceLimitError,
    SchemaError,
    SecurityError,
    UnsupportedFeatureError,
)
from .utils.spt_helpers import canonical_json, digest_bytes, load_json, safe_member

MIMETYPE = b"application/vnd.slai.spt+zip"
FORMAT_ID = "slai.spt"
VERSION = "1.0.0"
PROFILE = "slai.spt/1.0"
_STAMP = (1980, 1, 1, 0, 0, 0)


FEATURES = frozenset({"data-objects-v1", "custom-guides-v1", "object-morph-v1", "ordered-builds", "slide-links", "history-return-v1", "declarative-interactions-v1", "automatic-interactions-v1", "superimposed-layers-v1", "dynamic-model-view-v1", "extended-transitions", "motion-effects",
                      "motion-paths", "image-crop", "audio", "extended-easing", "shape-text", "vector-media", "keyframe-styles", "vertex-geometry", "advanced-path", "growing-text", "text-typing", "templates-v1"})


def uses_data_objects(element):
    """Charts, tables, diagrams and connectors of this version: a reader that does not know them must not open the file."""
    payload = element["payload"]
    if element["kind"] in ("diagram", "connector"):
        return True
    if element["kind"] == "chart":
        return payload.get("chart_type", "bar") not in ("bar", "line", "pie") or bool(set(payload) - {"chart_type", "categories", "series"})
    if element["kind"] == "table":
        return bool(set(payload) - {"rows"}) or any(isinstance(v, dict) and set(v) - {"text"} for row in payload.get("rows", []) for v in row)
    return False


def _requirements(elements, slides, playback, assets, extensions, masters=(), layouts=()):
    features = ["custom-guides-v1"] if isinstance(extensions, dict) and extensions.get("guides") else []
    if (any("lineage" in e or "contours" in e["payload"] for e in elements.values())
            or any(s["transition"].get("kind") == "morph" or any(t.get("property") == "morph"
                   for t in s["timeline"]["tracks"]) for s in slides)):
        features.append("object-morph-v1")
    if any(e["kind"] == "shape" and "paragraphs" in e["payload"] for e in elements.values()):
        features.append("shape-text")
    if isinstance(extensions, dict) and extensions.get("superimposed_layers"):
        features.append("superimposed-layers-v1")
    from .spt_models import model_view
    if any(model_view(e) is not None for e in elements.values()):
        features.append("dynamic-model-view-v1")
    if any(uses_data_objects(e) for e in elements.values()):
        features.append("data-objects-v1")
    if any("geometry" in e["payload"] and e["kind"] in {"shape", "sdrw"} for e in elements.values()):
        features.append("vertex-geometry")
    if any(e["payload"].get("visual") for e in elements.values() if e["kind"] in {"sdrw","image"}) or any(
            r["media_type"] in {"image/bmp","image/webp"} for r in assets.values()):
        features.append("vector-media")
    if any(t["property"] in {"geometry","stroke_width","stroke_color","text_color","letter_spacing","line_spacing","paragraph_spacing",
                             "font_size","font_family","font_weight","italic","underline","strike","corner_radius","pivot_x","pivot_y"}
           or (t["property"]=="fill_color" and t.get("easing")!="step") or "relative" in t
           or t.get("effect") == "keyframe" or "curve" in t or "direction" in t or "space" in t
           or "pivot" in t or "crossfade" in t or any("easing" in f for f in t["keyframes"])
           for s in slides for t in s["timeline"]["tracks"]):
        features.append("keyframe-styles")
    if any(t["property"] in PATH_PROPERTIES for s in slides for t in s["timeline"]["tracks"]):
        features.append("motion-paths")
    recipes = (t["motion"] for s in slides for t in s["timeline"]["tracks"] if "motion" in t)
    if any(m.get("shape", "straight") not in {"straight", "curve"} or m.get("reverse") or m.get("constant")
           or any({"handles","curve","sharp"} & p.keys() for p in m["points"]) for m in recipes):
        features.append("advanced-path")
    if any(e["style"].get("text_fit") == "grow" for e in elements.values()):
        features.append("growing-text")
    if any(t["property"] == "typing" for s in slides for t in s["timeline"]["tracks"]):
        features.append("text-typing")
    if any("crop" in item["payload"] for item in elements.values() if item["kind"] == "image"):
        features.append("image-crop")
    if sound_refs({"playback": playback, "slides": slides}):
        features.append("audio")
    if any(has_ordered_replacements(s["timeline"]["tracks"]) for s in slides):
        features.append("ordered-builds")
    if any("action" in item for item in elements.values()):
        features.append("slide-links")
    if any(isinstance(item.get("action"), dict) and item["action"].get("kind") == "return"
           for item in elements.values()):
        features.append("history-return-v1")
    from .spt_interactions import interactive, automatic_actions
    if (isinstance(extensions, dict) and "session_variables" in extensions) or any(interactive(e) for e in elements.values()):
        features.append("declarative-interactions-v1")
    if automatic_actions(elements.values()):
        features.append("automatic-interactions-v1")
    if (any(m.get("objects") or m.get("template") for m in masters) or any("role" in l for l in layouts)
            or any("placeholder" in e for e in elements.values())):
        features.append("templates-v1")
    if any(s["transition"].get("kind", "cut") in EXTENDED_TRANSITIONS for s in slides):
        features.append("extended-transitions")
    if any(t.get("easing") in EASINGS - BASIC_EASINGS for s in slides for t in s["timeline"]["tracks"]):
        features.append("extended-easing")
    if any("effect" in t or t["property"] in MOTION_PROPERTIES for s in slides for t in s["timeline"]["tracks"]):
        features.append("motion-effects")
    return sorted(features)


@dataclass(frozen=True)
class SPTPackage:
    manifest: dict
    document: dict
    assets: dict[str, bytes]


def _info(name, *, stored=False):
    item = zipfile.ZipInfo(name, _STAMP)
    item.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    item.external_attr = 0o600 << 16
    item.create_system = 3
    return item


def _parts(document, assets):
    metadata = deepcopy(document)
    slides = metadata.pop("slides")
    elements = metadata.pop("elements")
    raw_parts = {"presentation.json": canonical_json(metadata)}
    used = set()
    for slide in slides:
        objects = []
        for object_id in slide["object_ids"]:
            if object_id in used: raise SchemaError("an element cannot be owned by multiple slides")
            used.add(object_id); objects.append(elements[object_id])
        raw_parts[f"slides/{slide['id']}.json"] = canonical_json({"slide": slide, "elements": objects})
    if used != set(elements): raise SchemaError("every element must belong to exactly one slide")
    for asset_id, record in metadata["assets"].items():
        raw = assets.get(asset_id)
        if raw is None: raise IntegrityError("asset bytes are missing", context={"asset_id": asset_id})
        if digest_bytes(raw) != record["sha256"] or len(raw) != record["length"]:
            raise IntegrityError("asset bytes do not match their record", context={"asset_id": asset_id})
        raw_parts[record["path"]] = raw
    return raw_parts


def dumps_package(document, assets=None) -> bytes:
    assets = dict(assets or {})
    parts = _parts(document, assets)
    inventory = [{"path": path, "length": len(raw), "sha256": digest_bytes(raw)}
                 for path, raw in sorted(parts.items())]
    manifest = {"format_id": FORMAT_ID, "version": VERSION, "profile": PROFILE,
                "document_id": document["document_id"], "revision": document["revision"],
                "requires": _requirements(document["elements"], document["slides"], document["playback"], document["assets"], document["extensions"], document["masters"], document["layouts"]),
                "parts": inventory}
    manifest_raw = canonical_json(manifest)
    output = io.BytesIO()
    # Sound is stored as it is: it barely compresses, and long silences would trip the ratio limit on reading.
    plain = {r["path"] for r in document["assets"].values() if r["media_type"].startswith(("audio/","image/","application/vnd.slai."))}
    with zipfile.ZipFile(output, "w", allowZip64=True) as archive:
        archive.writestr(_info("mimetype", stored=True), MIMETYPE)
        archive.writestr(_info("manifest.json"), manifest_raw)
        for path in sorted(parts): archive.writestr(_info(path, stored=path in plain), parts[path])
    return output.getvalue()


def loads_package(raw: bytes, *, limits=DEFAULT_LIMITS) -> SPTPackage:
    try:
        return _load(raw, limits=limits)
    # zipfile reports damage in several ways besides BadZipFile: bad deflate data, an unknown compression
    # method or version, a short member, or an impossible offset. Callers only ever see SPT errors.
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, ValueError, OverflowError, OSError) as exc:
        raise IntegrityError("damaged SPT package member") from exc
    except (AttributeError, IndexError, KeyError, TypeError, RecursionError) as exc:
        raise SchemaError("invalid SPT package structure") from exc


def _load(raw, *, limits):
    if not isinstance(raw, bytes): raise SchemaError("SPT package input must be bytes")
    if len(raw) > limits.max_archive_bytes: raise ResourceLimitError("SPT archive exceeds size limit")
    try: archive = zipfile.ZipFile(io.BytesIO(raw), "r")
    except zipfile.BadZipFile as exc: raise SchemaError("invalid SPT ZIP package") from exc
    with archive:
        infos = archive.infolist()
        names = [i.filename for i in infos]
        if len(infos) > limits.max_members: raise ResourceLimitError("SPT member count exceeds limit")
        if len(names) != len(set(names)): raise SecurityError("duplicate SPT package member")
        if not infos or infos[0].filename != "mimetype" or infos[0].compress_type != zipfile.ZIP_STORED:
            raise SchemaError("mimetype must be the first stored package member")
        for info in infos:
            safe_member(info.filename)
            if info.flag_bits & 1: raise SecurityError("encrypted ZIP members are not supported")
            if info.is_dir(): raise SecurityError("directory members are not permitted")
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise SecurityError("symbolic links are not permitted in SPT packages")
            if info.file_size > 1024 * 1024 and info.compress_size and info.file_size / info.compress_size > 1000:
                raise ResourceLimitError("SPT member compression ratio exceeds limit")
        if sum(i.file_size for i in infos) > limits.max_unpacked_bytes:
            raise ResourceLimitError("SPT unpacked size exceeds limit")
        if not {"mimetype", "manifest.json", "presentation.json"} <= set(names):
            raise SchemaError("SPT package is missing required members")
        if archive.read("mimetype") != MIMETYPE: raise SchemaError("invalid SPT mimetype")
        manifest = load_json(archive.read("manifest.json"), label="manifest")
        if (manifest.get("format_id"), manifest.get("version"), manifest.get("profile")) != (FORMAT_ID, VERSION, PROFILE):
            raise UnsupportedFeatureError("unsupported SPT format/version/profile")
        requires = manifest.get("requires", [])
        if not isinstance(requires, list) or not all(isinstance(s, str) and s in FEATURES for s in requires):
            raise UnsupportedFeatureError("unknown required SPT features")
        inventory = manifest.get("parts")
        if not isinstance(inventory, list): raise SchemaError("invalid SPT part inventory")
        declared = {}
        for part in inventory:
            if not isinstance(part, dict) or set(part) != {"path", "length", "sha256"}: raise SchemaError("invalid SPT part record")
            path = safe_member(part["path"])
            if path in declared: raise SchemaError("duplicate inventoried SPT part")
            declared[path] = part
        actual = set(names) - {"mimetype", "manifest.json"}
        if actual != set(declared): raise IntegrityError("SPT member inventory mismatch")
        blobs = {}
        for path, part in declared.items():
            data = archive.read(path)
            if len(data) != part["length"] or digest_bytes(data) != part["sha256"]:
                raise IntegrityError("SPT part digest mismatch", context={"path": path})
            blobs[path] = data
    metadata = load_json(blobs.pop("presentation.json"), label="presentation")
    slides = []; elements = {}
    for path in sorted(p for p in list(blobs) if p.startswith("slides/") and p.endswith(".json")):
        payload = load_json(blobs.pop(path), label=path)
        if not isinstance(payload, dict) or set(payload) != {"slide", "elements"}: raise SchemaError("invalid slide part")
        slide = payload["slide"]
        if path != f"slides/{slide['id']}.json" or {item["id"] for item in payload["elements"]} != set(slide["object_ids"]):
            raise SchemaError("slide part identity or element ownership mismatch")
        slides.append(slide)
        for element in payload["elements"]:
            if element.get("id") in elements: raise SchemaError("duplicate element id across slide parts")
            elements[element["id"]] = element
    slide_by_id = {s["id"]: s for s in slides}
    if len(slide_by_id) != len(slides) or set(slide_by_id) != set(metadata["slide_order"]):
        raise SchemaError("slide order and stored slide parts disagree")
    if sorted(requires) != _requirements(elements, slides, metadata.get("playback", {}), metadata["assets"], metadata.get("extensions"), metadata["masters"], metadata["layouts"]):
        raise SchemaError("manifest does not match the features used by the presentation")
    try: slides = [slide_by_id[i] for i in metadata["slide_order"]]
    except (KeyError, TypeError) as exc: raise SchemaError("slide order references missing slide parts") from exc
    assets = {}
    visual_ids = {e["payload"].get("asset_id") for e in elements.values() if e["payload"].get("visual")}
    from .spt_models import model_view, render_data
    model_ids = {e["payload"].get("asset_id") for e in elements.values() if model_view(e) is not None}
    for asset_id, record in metadata.get("assets", {}).items():
        path = record.get("path")
        if path not in blobs: raise IntegrityError("asset part is missing")
        if len(blobs[path]) > limits.max_asset_bytes: raise ResourceLimitError("SPT asset exceeds size limit")
        data = blobs.pop(path)
        if record["sha256"] != declared[path]["sha256"] or record["length"] != len(data):
            raise IntegrityError("asset bytes do not match their content address")
        from .spt_visual import SDRW, SVG, safe_svg, drawing_preview
        if record.get("media_type") == SVG:
            safe_svg(data)
        if record.get("media_type") == SDRW:
            if asset_id in visual_ids:
                drawing_preview(data)
            else:
                from .spt_embeds import validate_native_bytes
                from src.utils.sdrw import SpatialFormatError
                try:
                    validate_native_bytes("sdrw", data)
                except SpatialFormatError as exc:
                    raise SchemaError("Invalid embedded SDRW drawing.") from exc
        elif asset_id in visual_ids and record["media_type"]!=SVG:
            from .spt_visual import MIMES, inspect_visual
            suffix=next((ext for ext,mime in MIMES.items() if mime==record["media_type"]),None)
            if not suffix: raise SchemaError("Invalid visual media type.")
            inspect_visual("asset"+suffix,data)
        if asset_id in model_ids:
            render_data(data)
        assets[asset_id] = data
    if blobs: raise SchemaError("unclaimed SPT package parts", context={"paths": sorted(blobs)})
    metadata.update({"slides": slides, "elements": elements})
    if manifest["document_id"] != metadata.get("document_id") or manifest["revision"] != metadata.get("revision"):
        raise IntegrityError("manifest/document identity mismatch")
    return SPTPackage(manifest, metadata, assets)


def inspect_package(raw: bytes, *, limits=DEFAULT_LIMITS):
    package = loads_package(raw, limits=limits)
    return {"format_id": FORMAT_ID, "version": VERSION, "profile": PROFILE,
            "document_id": package.document["document_id"], "revision": package.document["revision"],
            "slides": len(package.document["slides"]), "objects": len(package.document["elements"]),
            "assets": len(package.assets), "sha256": digest_bytes(raw), "size": len(raw)}

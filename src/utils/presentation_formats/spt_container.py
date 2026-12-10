"""Deterministic, bounded and integrity-checked SPT ZIP package I/O."""
from __future__ import annotations

import io
import zipfile
from copy import deepcopy
from dataclasses import dataclass

from .spt_types import DEFAULT_LIMITS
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
                "requires": [], "parts": inventory}
    manifest_raw = canonical_json(manifest)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", allowZip64=True) as archive:
        archive.writestr(_info("mimetype", stored=True), MIMETYPE)
        archive.writestr(_info("manifest.json"), manifest_raw)
        for path in sorted(parts): archive.writestr(_info(path), parts[path])
    return output.getvalue()


def loads_package(raw: bytes, *, limits=DEFAULT_LIMITS) -> SPTPackage:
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
        if set(names) < {"mimetype", "manifest.json", "presentation.json"}:
            raise SchemaError("SPT package is missing required members")
        if archive.read("mimetype") != MIMETYPE: raise SchemaError("invalid SPT mimetype")
        manifest = load_json(archive.read("manifest.json"), label="manifest")
        if (manifest.get("format_id"), manifest.get("version"), manifest.get("profile")) != (FORMAT_ID, VERSION, PROFILE):
            raise UnsupportedFeatureError("unsupported SPT format/version/profile")
        if manifest.get("requires"): raise UnsupportedFeatureError("unknown required SPT features")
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
        slides.append(payload["slide"])
        for element in payload["elements"]:
            if element.get("id") in elements: raise SchemaError("duplicate element id across slide parts")
            elements[element["id"]] = element
    slide_by_id = {s["id"]: s for s in slides}
    try: slides = [slide_by_id[i] for i in metadata["slide_order"]]
    except (KeyError, TypeError) as exc: raise SchemaError("slide order references missing slide parts") from exc
    assets = {}
    for asset_id, record in metadata.get("assets", {}).items():
        path = record.get("path")
        if path not in blobs: raise IntegrityError("asset part is missing")
        if len(blobs[path]) > limits.max_asset_bytes: raise ResourceLimitError("SPT asset exceeds size limit")
        assets[asset_id] = blobs.pop(path)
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

"""Reader support for SLAI's own formats: SLDC, SGEO, SDRW and SPT.

The Reader does not re-implement any of these formats. Each file is opened with the format's own loader, which enforces the
format's size, structure and integrity limits and never executes or fetches anything the file contains. This module only turns
what the loader returns into the Reader's document shape:

* ``content`` - a deterministic text rendering of everything a person authored in the file (text, tables, names, notes and
  the string metadata and claims attached to objects);
* ``blocks`` - for every unit that has a stable identifier in the file (an SLDC block, an SGEO object, an SDRW entity, an SPT
  slide or element), the character range it occupies in ``content``. This is what lets a statement found in ``content`` be
  traced back to the identifier it came from;
* ``native`` - what the loader reports about the file itself (format and version, document id, revision, what a reader must
  understand to present it faithfully, integrity inventory) and the attributable claims objects carry.

Nothing is invented: numbers shown for geometry are the file's own parameters, and anything the format computes rather than
stores (areas, bounds, measured dimensions) is not shown.
"""
from __future__ import annotations

__version__ = "1.0.0"

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .utils.reader_error import ParseFailureError, UnsupportedFormatError

NATIVE_EXTENSIONS = frozenset({".sldc", ".sgeo", ".sdrw", ".spt"})

_MAX_LIST_ITEMS = 12
_MAX_LINE = 600


@dataclass
class _Writer:
    """Accumulates text and records the character range of every identified unit."""

    parts: List[str] = field(default_factory=list)
    length: int = 0
    blocks: List[Dict[str, Any]] = field(default_factory=list)

    def line(self, text: str = "") -> None:
        self.parts.append(text)
        self.parts.append("\n")
        self.length += len(text) + 1

    def block(self, block_id: str, kind: str, path: str, write, **extra: Any) -> None:
        start = self.length
        write()
        end = self.length - 1 if self.length > start else start      # exclude the trailing newline
        self.blocks.append({"id": block_id, "kind": kind, "path": path, "start": start, "end": max(start, end), **extra})

    def text(self) -> str:
        return "".join(self.parts).rstrip("\n")


def _evidence_list(value: Any) -> List[Any]:
    """Claim evidence is a single reference or a list of them; a string must not be iterated character by character."""
    if value is None or value == "":
        return []
    if isinstance(value, (str, bytes, Mapping)):
        return [value]
    return list(value)


def _clip(value: str, limit: int = _MAX_LINE) -> str:
    value = " ".join(str(value).split())
    return value if len(value) <= limit else value[: limit - 1] + "\u2026"


def _scalar(value: Any) -> str:
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        shown = ", ".join(_scalar(item) for item in list(value)[:_MAX_LIST_ITEMS])
        return f"[{shown}{', ...' if len(value) > _MAX_LIST_ITEMS else ''}]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}: {_scalar(v)}" for k, v in list(value.items())[:_MAX_LIST_ITEMS]) + "}"
    return _clip(value)


def _geometry_summary(geometry: Any) -> str:
    """The stored parameters of a geometry; bulk numeric buffers are counted, not printed."""
    if not isinstance(geometry, Mapping):
        return ""
    parts = []
    for key in sorted(geometry):
        value = geometry[key]
        if isinstance(value, (list, tuple)) and len(value) > 24:
            parts.append(f"{key}: {len(value)} values")
        elif isinstance(value, Mapping) and len(value) > 8:
            parts.append(f"{key}: {len(value)} entries")
        else:
            parts.append(f"{key}={_scalar(value)}")
    return "; ".join(parts)


def _claims(metadata: Any, subject: str) -> List[Dict[str, Any]]:
    claims = metadata.get("slai.claims") if isinstance(metadata, Mapping) else None
    result = []
    for claim in claims or ():
        if isinstance(claim, Mapping):
            result.append({
                "subject": claim.get("subject", subject), "predicate": claim.get("predicate"), "kind": claim.get("kind"),
                "confidence": claim.get("confidence"), "evidence": _evidence_list(claim.get("evidence")), "agent": claim.get("agent") or None,
                "timestamp": claim.get("timestamp"),
            })
    return result


def _write_metadata(writer: _Writer, metadata: Any, indent: str = "  ") -> None:
    if not isinstance(metadata, Mapping):
        return
    for key in sorted(metadata):
        if key == "slai.claims":
            continue
        writer.line(f"{indent}{key}: {_scalar(metadata[key])}")


def _write_claims(writer: _Writer, claims: Sequence[Mapping[str, Any]], indent: str = "  ") -> None:
    for claim in claims:
        confidence = claim.get("confidence")
        evidence = "; ".join(_clip(item, 160) for item in _evidence_list(claim.get("evidence"))) or "none given"
        who = f", asserted by {claim['agent']}" if claim.get("agent") else ""
        shown = f"{confidence:.2f}" if isinstance(confidence, (int, float)) else "unstated"
        writer.line(f"{indent}claim {claim.get('predicate')} (confidence {shown}{who}); evidence: {evidence}")


class NativeFormatReader:
    """Open SLAI native files with their own loaders and render them for the Reader."""

    def read(self, extension: str, raw: bytes, *, source: str) -> Dict[str, Any]:
        if extension not in NATIVE_EXTENSIONS:
            raise UnsupportedFormatError(source, extension, sorted(NATIVE_EXTENSIONS))
        try:
            if extension == ".sldc":
                return self._sldc(raw, source)
            if extension in (".sgeo", ".sdrw"):
                return self._spatial(extension, raw, source)
            return self._spt(raw, source)
        except (ParseFailureError, UnsupportedFormatError):
            raise
        except Exception as exc:                          # every loader has its own error family; none may leak untyped
            raise ParseFailureError(
                source, f"{extension[1:].upper()} loader rejected the file: {type(exc).__name__}: {_clip(exc, 300)}",
                cause=exc, context={"loader_error": type(exc).__name__, "format": extension[1:]}) from exc

    # ------------------------------------------------------------------ identification and version negotiation

    MIMETYPES = {
        b"application/x-slai-sldc+zip": ("slai.sldc", ".sldc"),
        b"application/x-slai-sgeo+zip": ("slai.sgeo", ".sgeo"),
        b"application/x-slai-sdrw+zip": ("slai.sdrw", ".sdrw"),
        b"application/vnd.slai.spt+zip": ("slai.spt", ".spt"),
    }

    def identify(self, raw: bytes, *, extension: Optional[str] = None) -> Dict[str, Any]:
        """Say which SLAI format a package is, which version, and whether this build can read it, without parsing the document.

        The answer comes from each format's own inspection (index-level integrity only) and its own supported-version and
        required-feature tables; nothing is guessed from the file name. ``read_mode`` is ``native`` (read as stored),
        ``upgrade_in_memory`` (an older version this build reads by upgrading in memory; the file itself is never rewritten) or
        ``refused`` (unknown version or a required feature this build does not implement: reading it would silently drop
        content, so the Reader declines).
        """
        import io
        import zipfile

        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                mimetype = archive.read("mimetype")[:128].strip() if "mimetype" in archive.namelist() else b""
        except Exception as exc:
            return {"format": None, "supported": False, "read_mode": "refused", "reason": f"not a readable package: {type(exc).__name__}"}
        known = self.MIMETYPES.get(mimetype)
        if known is None:
            return {"format": None, "supported": False, "read_mode": "refused", "reason": "package declares no SLAI media type"}
        format_id, expected_extension = known
        result: Dict[str, Any] = {"format": format_id, "version": None, "document_id": None, "revision": None, "requires": [],
                                  "unsupported_requires": [], "supported": False, "read_mode": "refused", "reason": None,
                                  "extension_matches": None if extension is None else extension == expected_extension}
        try:
            if format_id in ("slai.sgeo", "slai.sdrw"):
                from ...utils.spatial_formats.container.inspect import inspect_bytes
                from ...utils.spatial_formats.container.versions import CURRENT_VERSION, FEATURES, SUPPORTED_VERSIONS

                info = inspect_bytes(raw, verify="index", summary=False)
                missing = sorted(set(info.requires) - FEATURES.get(info.format_version, frozenset()))
                result.update(version=info.format_version, document_id=info.document_id, revision=info.revision,
                              requires=list(info.requires), unsupported_requires=missing, current_version=CURRENT_VERSION,
                              spatial_dimension=info.spatial_dimension, units=info.units)
                if info.format_version not in SUPPORTED_VERSIONS:
                    result["reason"] = f"version {info.format_version} is not one of {list(SUPPORTED_VERSIONS)}"
                elif missing:
                    result["reason"] = "requires features this build does not implement: " + ", ".join(missing)
                else:
                    result.update(supported=True, read_mode="native" if info.format_version == CURRENT_VERSION else "upgrade_in_memory")
            elif format_id == "slai.sldc":
                from ...utils import sldc

                info = sldc.inspect_package(raw)
                result.update(version=info.get("version"), document_id=info.get("document_id"), revision=info.get("revision_id"),
                              requires=list(info.get("requires", ())), unsupported_requires=list(info.get("unsupported_requires", ())),
                              current_version=sldc.FORMAT_VERSION, newer_than_known=bool(info.get("newer_than_known")))
                if info.get("supported") and not result["unsupported_requires"]:
                    result.update(supported=True, read_mode="native" if info.get("version") == sldc.FORMAT_VERSION else "upgrade_in_memory")
                else:
                    result["reason"] = ("requires features this build does not implement: " + ", ".join(result["unsupported_requires"])
                                        if result["unsupported_requires"] else "version is not supported by this build")
            else:
                from ...utils.presentation_formats import spt_container

                info = spt_container.inspect_package(raw)
                result.update(version=info.get("version"), document_id=info.get("document_id"), revision=info.get("revision"),
                              current_version=spt_container.VERSION, slides=info.get("slides"), supported=True,
                              read_mode="native" if info.get("version") == spt_container.VERSION else "upgrade_in_memory")
        except Exception as exc:                          # the loader's own refusal is the answer; keep its words
            result["reason"] = f"{type(exc).__name__}: {_clip(exc, 300)}"
            features = (getattr(exc, "context", None) or {}).get("features") if isinstance(getattr(exc, "context", None), Mapping) else None
            if features:
                result["unsupported_requires"] = sorted(str(item) for item in features)
                result["reason"] = "requires features this build does not implement: " + ", ".join(result["unsupported_requires"])
        return result

    # ------------------------------------------------------------------ SLDC

    def _sldc(self, raw: bytes, source: str) -> Dict[str, Any]:
        from ...utils import sldc

        package = sldc.loads_package(raw)
        document = package.document
        writer = _Writer()
        blocks = document.get("blocks", [])
        for index, block in enumerate(blocks):
            if index:
                writer.parts.append("\n")
                writer.length += 1                                 # blank line between blocks, as sldc.extract_text joins them
                writer.parts.append("\n")
                writer.length += 1
            text = sldc.block_text(block)
            start = writer.length
            writer.parts.append(text)
            writer.length += len(text)
            entry: Dict[str, Any] = {"id": block["id"], "kind": block["type"], "path": f"blocks[{index}]", "start": start, "end": writer.length}
            level = (block.get("attributes") or {}).get("level")
            if block["type"] == "heading" and isinstance(level, int):
                entry["level"] = level
            table = block.get("table")
            if block["type"] == "table" and isinstance(table, Mapping):
                entry["table"] = {"rows": len(table["rows"]), "columns": table.get("columns"), "header_rows": table.get("header_rows", 0)}
            writer.blocks.append(entry)
        content = "".join(writer.parts)
        expected = sldc.extract_text(package, validate=False)
        native = {
            "format_id": sldc.FORMAT_ID, "format_version": package.version, "document_id": document.get("id"),
            "title": document.get("title"), "language": document.get("language"), "block_count": len(blocks),
            "revision_id": sldc.revision_id(package), "history_entries": len(document.get("history", ())),
            "reference_count": len(document.get("references", ())), "asset_count": len(package.assets),
            "signature_count": len(package.signatures or ()), "comment_threads": len((package.comments or {}).get("threads", ())) if isinstance(package.comments, Mapping) else 0,
            "content_sha256_of_blocks": sha256(content.encode("utf-8")).hexdigest(),
        }
        warnings = []
        if content != expected:
            warnings.append("native_text_differs_from_sldc_extract_text")
        if native["signature_count"]:
            warnings.append("signatures_present_not_verified_by_reader")
        return {"content": content, "blocks": writer.blocks, "native": native, "content_type": "application/x-slai-sldc+zip",
                "parser": "native_sldc", "warnings": warnings}

    # --------------------------------------------------------------- SGEO / SDRW

    def _spatial(self, extension: str, raw: bytes, source: str) -> Dict[str, Any]:
        from ...utils.spatial_formats.container.reader import loads_package

        package = loads_package(raw)
        manifest, document = package.manifest, package.document
        format_id = manifest.get("format_id")
        warnings = []
        expected = {".sgeo": "slai.sgeo", ".sdrw": "slai.sdrw"}[extension]
        if format_id != expected:
            warnings.append(f"extension_mismatch:{extension}_holds_{format_id}")
        writer = _Writer()
        claims: List[Dict[str, Any]] = []
        writer.line(f"{str(format_id).split('.')[-1].upper()} document: {document.get('name') or document.get('document_id')}")
        writer.line(f"Units: {manifest.get('units')}; dimension: {manifest.get('spatial_dimension')}; revision: {manifest.get('revision')}")
        _write_metadata(writer, document.get("metadata"), indent="")
        if format_id == "slai.sgeo":
            for index, obj in enumerate(document.get("objects", ())):
                subject = obj.get("id", f"objects[{index}]")
                found = _claims(obj.get("metadata"), subject)
                claims.extend(found)

                def render(obj=obj, found=found):
                    geometry = obj.get("geometry") or {}
                    writer.line(f"Object {obj.get('name') or obj.get('id')} [{geometry.get('kind', 'object')}] id={obj.get('id')}"
                                + (f" parent={obj['parent']}" if obj.get("parent") else ""))
                    summary = _geometry_summary({k: v for k, v in geometry.items() if k != "kind"})
                    if summary:
                        writer.line(f"  geometry: {summary}")
                    _write_metadata(writer, obj.get("metadata"))
                    _write_claims(writer, found)
                writer.block(str(subject), geometry_kind(obj), f"objects[{index}]", render)
        else:
            for layer in document.get("layers", ()):
                writer.line(f"Layer {layer.get('name')}" + ("" if layer.get("visible", True) else " (hidden)"))
            for index, entity in enumerate(document.get("entities", ())):
                subject = entity.get("id", f"entities[{index}]")
                found = _claims(entity.get("metadata"), subject)
                claims.extend(found)
                kind = entity.get("kind", "entity")

                def render(entity=entity, found=found, kind=kind):
                    geometry = entity.get("geometry") or {}
                    writer.line(f"Entity {kind} id={entity.get('id')} layer={entity.get('layer')}")
                    for key in ("text", "label", "override", "value_text"):
                        if isinstance(geometry.get(key), str) and geometry[key].strip():
                            writer.line(f"  {key}: {_clip(geometry[key])}")
                    summary = _geometry_summary({k: v for k, v in geometry.items() if k not in ("text", "label", "override", "value_text")})
                    if summary:
                        writer.line(f"  geometry: {summary}")
                    _write_metadata(writer, entity.get("metadata"))
                    _write_claims(writer, found)
                writer.block(str(subject), str(kind), f"entities[{index}]", render)
            for index, block in enumerate(document.get("blocks", ())):
                name = block.get("name") if isinstance(block, Mapping) else None
                writer.block(str(name or f"block[{index}]"), "block_definition", f"blocks[{index}]",
                             lambda name=name, block=block: writer.line(f"Block definition {name} with {len(block.get('entities', ()) if isinstance(block, Mapping) else ())} entities"))
        native = {
            "format_id": format_id, "format_version": manifest.get("format_version"), "source_version": package.source_version,
            "document_id": manifest.get("document_id"), "document_kind": manifest.get("document_kind"), "revision": manifest.get("revision"),
            "units": manifest.get("units"), "spatial_dimension": manifest.get("spatial_dimension"), "requires": list(manifest.get("requires", ())),
            "part_count": len(manifest.get("parts", ())), "asset_count": len(package.assets), "claims": claims,
        }
        if package.source_version and package.source_version != manifest.get("format_version"):
            warnings.append(f"upgraded_in_memory_from_{package.source_version}")
        return {"content": writer.text(), "blocks": writer.blocks, "native": native,
                "content_type": "application/x-slai-%s+zip" % str(format_id).split(".")[-1], "parser": f"native_{extension[1:]}", "warnings": warnings}

    # ------------------------------------------------------------------- SPT

    def _spt(self, raw: bytes, source: str) -> Dict[str, Any]:
        from ...utils.presentation_formats.spt_container import loads_package
        from ...utils.presentation_formats.spt_tables import text_of

        package = loads_package(raw)
        document, manifest = package.document, package.manifest
        slides = {slide["id"]: slide for slide in document.get("slides", ())}
        elements = document.get("elements", {})
        writer = _Writer()
        writer.line(f"Presentation: {document.get('title')}")
        for number, slide_id in enumerate(document.get("slide_order", ()), start=1):
            slide = slides.get(slide_id)
            if slide is None:
                continue

            def render_slide(slide=slide, number=number):
                writer.line(f"Slide {number}: {slide.get('title')}" + (" (hidden)" if slide.get("hidden") else ""))
                order = list(slide.get("reading_order") or ()) or list(slide.get("object_ids") or ())
                for element_id in order:
                    element = elements.get(element_id)
                    if element is None:
                        continue
                    writer.block(element_id, f"element:{element.get('kind')}", f"elements[{element_id}]",
                                 lambda element=element: self._spt_element(writer, element, text_of))
                for note in slide.get("notes") or ():
                    writer.line(f"Note: {_clip(note if isinstance(note, str) else (note.get('text', '') if isinstance(note, Mapping) else note))}")
                for comment in slide.get("comments") or ():
                    if isinstance(comment, Mapping):
                        writer.line(f"Comment: {_clip(comment.get('text', ''))}")
            writer.block(str(slide_id), "slide", f"slides[{number - 1}]", render_slide, number=number)
        native = {
            "format_id": manifest.get("format_id", "slai.spt"), "format_version": document.get("version"), "profile": document.get("profile"),
            "document_id": document.get("document_id"), "revision": document.get("revision"), "title": document.get("title"),
            "slide_count": len(slides), "element_count": len(elements), "asset_count": len(package.assets),
            "requires": list(manifest.get("requires", ())) if isinstance(manifest, Mapping) else [],
        }
        return {"content": writer.text(), "blocks": writer.blocks, "native": native, "content_type": "application/vnd.slai.spt+zip",
                "parser": "native_spt", "warnings": []}

    @staticmethod
    def _spt_element(writer: _Writer, element: Mapping[str, Any], text_of) -> None:
        payload = element.get("payload") or {}
        kind = element.get("kind")
        alt = (element.get("accessibility") or {}).get("alt_text")
        if isinstance(payload.get("paragraphs"), list):
            for paragraph in payload["paragraphs"]:
                runs = paragraph.get("runs", ()) if isinstance(paragraph, Mapping) else ()
                line = "".join(run.get("text", "") for run in runs if isinstance(run, Mapping))
                if line.strip():
                    writer.line(line)
        if kind == "table" and isinstance(payload.get("rows"), list):
            for row in payload["rows"]:
                writer.line("\t".join(text_of(cell) for cell in row))
        if kind == "equation" and isinstance(payload.get("source"), str):
            writer.line(payload["source"])
        if isinstance(alt, str) and alt.strip():
            writer.line(f"[{kind} description: {_clip(alt)}]")


def geometry_kind(obj: Mapping[str, Any]) -> str:
    geometry = obj.get("geometry")
    return str(geometry.get("kind", "object")) if isinstance(geometry, Mapping) else "object"


__all__ = ["NATIVE_EXTENSIONS", "NativeFormatReader"]

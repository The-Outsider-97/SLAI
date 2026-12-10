"""Content-addressed assets and immutable native-format embeds."""
from __future__ import annotations

import mimetypes

from .utils.spt_errors import ResourceLimitError, UnsupportedFeatureError, ValidationError
from .utils.spt_helpers import digest_bytes

NATIVE_FORMATS = frozenset({"sldc", "sdrw", "sgeo"})


def _detect_type(raw: bytes) -> str:
    head = raw[:512].lstrip().lower()
    if raw.startswith(b"\x89PNG\r\n\x1a\n"): return "image/png"
    if raw.startswith(b"\xff\xd8\xff"): return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")): return "image/gif"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WAVE": return "audio/wav"
    if len(raw) >= 12 and raw[4:8] == b"ftyp": return "video/mp4"
    if head.startswith(b"<svg") or b"<svg" in head[:200]: return "image/svg+xml"
    if raw.startswith(b"PK\x03\x04"): return "application/zip"
    return "application/octet-stream"


def asset_record(raw: bytes, *, media_type=None, filename=None, rights=None, max_bytes=128*1024*1024):
    if not isinstance(raw, bytes): raise ValidationError("asset data must be bytes")
    if len(raw) > max_bytes: raise ResourceLimitError("asset exceeds size limit")
    digest = digest_bytes(raw)
    guessed = mimetypes.guess_type(filename or "")[0]
    media_type = media_type or guessed or "application/octet-stream"
    if not isinstance(media_type, str) or "/" not in media_type: raise ValidationError("invalid asset media type")
    detected = _detect_type(raw)
    if media_type == "image/svg+xml":
        lowered = raw.lower()
        if any(token in lowered for token in (b"<script", b"javascript:", b"onload=", b"onerror=", b"http://", b"https://")):
            raise ValidationError("active or externally linked SVG content is not permitted")
    native_zip = media_type.startswith("application/vnd.slai.")
    if ((media_type.startswith(("image/", "audio/", "video/")) and detected != media_type)
            or (native_zip and detected != "application/zip")):
        raise ValidationError("declared asset media type does not match its content",
                              context={"declared": media_type, "detected": detected})
    return {"id": f"sha256-{digest}", "sha256": digest, "length": len(raw), "media_type": media_type,
            "detected_media_type": detected, "filename": filename, "rights": rights,
            "path": f"assets/sha256-{digest}"}


def validate_native_bytes(kind: str, raw: bytes):
    if kind not in NATIVE_FORMATS: raise UnsupportedFeatureError("unsupported native embed kind")
    try:
        if kind == "sldc":
            from src.utils.sldc import inspect_package
            inspect_package(raw)
        elif kind == "sdrw":
            from src.utils.sdrw import SDRWDocument
            SDRWDocument.from_bytes(raw, mode="read").validate().raise_for_errors()
        else:
            from src.utils.sgeo import SGEODocument
            SGEODocument.from_bytes(raw, mode="read").validate().raise_for_errors()
    except ImportError as exc:
        raise UnsupportedFeatureError(f"{kind} validator is unavailable") from exc
    return True

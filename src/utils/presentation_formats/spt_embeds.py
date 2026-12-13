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
    if raw.startswith(b"BM"): return "image/bmp"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP": return "image/webp"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WAVE": return "audio/wav"
    if len(raw) >= 12 and raw[4:8] == b"ftyp":
        return "audio/mp4" if raw[8:12] in (b"M4A ", b"M4B ") else "video/mp4"
    if raw.startswith(b"OggS"): return "audio/ogg"
    # An MP3 starts with its tag or straight with a layer III frame header.
    if raw.startswith(b"ID3") or (len(raw) > 2 and raw[0] == 0xFF and raw[1] & 0xE6 == 0xE2): return "audio/mpeg"
    if head.startswith(b"<svg") or b"<svg" in head[:200]: return "image/svg+xml"
    if raw.startswith(b"PK\x03\x04"): return "application/zip"
    return "application/octet-stream"


AUDIO_TYPES = {"audio/wav": "WAV", "audio/mpeg": "MP3", "audio/ogg": "OGG", "audio/mp4": "M4A"}


def audio_type(raw: bytes, filename: str = ""):
    """The media type of a playable sound file, judged by its content, or None."""
    detected = _detect_type(raw)
    if detected == "video/mp4" and filename.lower().endswith((".m4a", ".aac")):
        return "audio/mp4"  # the same container, written without the audio brand
    return detected if detected in AUDIO_TYPES else None


def asset_record(raw: bytes, *, media_type=None, filename=None, rights=None, max_bytes=128*1024*1024):
    if not isinstance(raw, bytes): raise ValidationError("asset data must be bytes")
    if len(raw) > max_bytes: raise ResourceLimitError("asset exceeds size limit")
    digest = digest_bytes(raw)
    guessed = mimetypes.guess_type(filename or "")[0]
    media_type = media_type or guessed or "application/octet-stream"
    if not isinstance(media_type, str) or "/" not in media_type: raise ValidationError("invalid asset media type")
    detected = _detect_type(raw)
    if media_type == "audio/mp4" and detected == "video/mp4":
        detected = media_type
    if media_type == "image/svg+xml":
        from .spt_visual import safe_svg
        safe_svg(raw)
        detected = media_type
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

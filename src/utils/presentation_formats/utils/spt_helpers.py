"""Canonical data, identifiers and bounded-value helpers."""
from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from hashlib import sha256
from uuid import UUID, uuid4

from .spt_errors import SchemaError, ValidationError

_SAFE_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,255}\Z")
MAX_DEPTH = 32


def new_id() -> str:
    return str(uuid4())


def require_id(value, label="id") -> str:
    try:
        canonical = str(UUID(str(value)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValidationError(f"{label} must be a canonical UUID") from exc
    if value != canonical:
        raise ValidationError(f"{label} must be a canonical UUID")
    return canonical


def finite(value, label="value", *, minimum=-1e9, maximum=1e9) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (type(value) is float and not math.isfinite(value)):
        raise ValidationError(f"{label} must be finite")
    if not minimum <= value <= maximum:  # before float(): a huge integer cannot be converted
        raise ValidationError(f"{label} is outside the supported range")
    return float(value)


def json_safe(value, *, depth=0):
    if depth > MAX_DEPTH:
        raise ValidationError("data nesting exceeds the supported limit")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return finite(value)
    if type(value) is list:
        return [json_safe(v, depth=depth + 1) for v in value]
    if type(value) is dict:
        if any(not isinstance(k, str) for k in value):
            raise ValidationError("object keys must be strings")
        return {k: json_safe(v, depth=depth + 1) for k, v in value.items()}
    raise ValidationError(f"unsupported data type: {type(value).__name__}")


def canonical_json(value) -> bytes:
    return json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def load_json(raw: bytes, *, label="JSON"):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise SchemaError(f"duplicate key in {label}: {key}")
            out[key] = value
        return out
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
                           parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise SchemaError(f"invalid {label}") from exc
    return json_safe(value)


def digest_bytes(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def safe_member(path: str) -> str:
    if (not isinstance(path, str) or not _SAFE_PART.fullmatch(path) or path.startswith("/")
            or "//" in path or any(p in ("", ".", "..") for p in path.split("/"))):
        raise SecurityError("unsafe package member path", context={"path": path})
    return path


def copy(value):
    return deepcopy(value)


def merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for key, value in override.items():
        if value == {"$inherit": True}:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


from .spt_errors import SecurityError  # imported late to keep helper grouping compact

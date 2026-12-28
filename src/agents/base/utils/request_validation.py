"""Strict request validation shared by agent subsystems that accept caller-supplied mappings.

A subsystem binds one :class:`RequestValidator` to its own validation error, so callers keep seeing that
subsystem's stable codes while the checks, the canonical encoding and the error-context redaction exist once.
Messages and contexts name fields, never values: a rejected value can be private.
"""
from __future__ import annotations

__version__ = "2.5.0"

import hashlib
import json
import math
import re
import secrets

from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from src.communication.communication_types import identifier as _wire_identifier

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MAX_CONTEXT_TEXT = 80
_MAX_CONTEXT_ITEMS = 16


def canonical_json(value: Any) -> bytes:
    """Canonical JSON (sorted keys, ASCII, no NaN/Infinity) for exact digests; raises ``TypeError``/``ValueError``."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def digest(value: Any) -> str:
    """Full SHA-256 hex digest of the canonical encoding."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def text_digest(value: str) -> str:
    """SHA-256 of the UTF-8 bytes of a text: the digest anyone can recompute from the document itself."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def new_id(prefix: str) -> str:
    """Unguessable identifier that is also valid on the communication wire."""
    return f"{prefix}-{secrets.token_urlsafe(18)}"


def safe_error_context(context: Mapping[str, Any] | None, private_keys: Iterable[str]) -> dict[str, Any]:
    """Bounded, scalar-only copy of ``context`` without private keys; containers are reduced to their type name."""
    if not isinstance(context, Mapping):
        return {}
    private = set(private_keys)
    safe: dict[str, Any] = {}
    for key, value in list(context.items())[:_MAX_CONTEXT_ITEMS]:
        name = str(key)[:_MAX_CONTEXT_TEXT]
        if name.lower() in private:
            continue
        if value is None or isinstance(value, (bool, int)):
            safe[name] = value
        elif isinstance(value, float):
            safe[name] = value if math.isfinite(value) else None
        elif isinstance(value, str):
            safe[name] = value[:_MAX_CONTEXT_TEXT]
        else:
            safe[name] = type(value).__name__
    return safe


class RequestValidator:
    """Typed field checks raising ``error(message, context={"field": name})``."""

    def __init__(self, error: type[Exception]) -> None:
        self._error = error

    def fail(self, message: str, field: str, **extra: Any) -> Exception:
        return self._error(message, context={"field": field, **extra})  # type: ignore[call-arg]

    def number(self, value: Any, lower: float, upper: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise self.fail("Expected a number", name)
        result = float(value)
        if not math.isfinite(result) or not lower <= result <= upper:
            raise self.fail("Number is not finite or outside its permitted range", name)
        return result

    def integer(self, value: Any, lower: int, upper: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
            raise self.fail("Integer outside its permitted range", name)
        return value

    def boolean(self, value: Any, name: str) -> bool:
        if not isinstance(value, bool):
            raise self.fail("Expected a boolean", name)
        return value

    def text(self, value: Any, name: str, maximum: int, *, empty: bool = False) -> str:
        if not isinstance(value, str):
            raise self.fail("Expected text", name)
        if len(value) > maximum or _CONTROL.search(value) or (not empty and not value.strip()):
            raise self.fail("Text is empty, too long or contains control characters", name, maximum=maximum)
        return value

    def identifier(self, value: Any, name: str) -> str:
        if not isinstance(value, str):
            raise self.fail("Expected an identifier string", name)
        try:
            return _wire_identifier(value)
        except ValueError as exc:
            raise self.fail("Invalid identifier", name) from exc

    def one_of(self, value: Any, allowed: Iterable[str], name: str) -> str:
        if not isinstance(value, str) or value not in tuple(allowed):
            raise self.fail("Unsupported option", name)
        return value

    def fields(self, obj: Any, required: Iterable[str] = (), optional: Iterable[str] = (), name: str = "object") -> dict[str, Any]:
        """A new dict of ``obj``: every required key present and no key outside ``required | optional``."""
        need, may = set(required), set(optional)
        if not isinstance(obj, Mapping) or not all(isinstance(k, str) for k in obj):
            raise self.fail("Expected an object with string keys", name)
        keys = set(obj)
        if not need <= keys or not keys <= need | may:
            missing, extra = sorted(need - keys), sorted(keys - need - may)
            message = f"Missing field: {', '.join(missing)}" if missing else "Unsupported field"      # names of the contract; caller text stays in the context
            raise self.fail(message, name, missing=",".join(missing), unexpected=",".join(extra))
        return dict(obj)

    def sequence(self, value: Any, minimum: int, maximum: int, name: str) -> list[Any]:
        if not isinstance(value, (list, tuple)) or not minimum <= len(value) <= maximum:
            raise self.fail("List has an invalid size", name, minimum=minimum, maximum=maximum)
        return list(value)

    def identifiers(self, value: Any, maximum: int, name: str) -> list[str]:
        items = [self.identifier(v, name) for v in self.sequence(value, 0, maximum, name)]
        if len(set(items)) != len(items):
            raise self.fail("List contains duplicates", name)
        return items

    def iso_date(self, value: Any, name: str) -> date:
        """Calendar date written as ``YYYY-MM-DD``."""
        if not isinstance(value, str) or len(value) != 10:
            raise self.fail("Expected a date written as YYYY-MM-DD", name)
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise self.fail("Expected a date written as YYYY-MM-DD", name) from exc

    def canonical(self, value: Any, name: str, maximum: int) -> bytes:
        """Canonical encoding of a request within a size limit."""
        try:
            encoded = canonical_json(value)
        except (TypeError, ValueError, RecursionError) as exc:
            raise self.fail("Value cannot be encoded as JSON", name) from exc
        if len(encoded) > maximum:
            raise self.fail("Value exceeds its size limit", name, maximum=maximum)
        return encoded


class Section(Mapping):
    """Read-only settings mapping with attribute access; nested mappings are sections, lists are tuples."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_data", {k: _freeze(v) for k, v in data.items()})

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("Settings are read-only")

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __deepcopy__(self, memo: Any) -> "Section":
        return self

    def as_dict(self) -> dict[str, Any]:
        return {k: _thaw(v) for k, v in self._data.items()}


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return Section(value)
    return tuple(_freeze(v) for v in value) if isinstance(value, (list, tuple)) else value


def _thaw(value: Any) -> Any:
    if isinstance(value, Section):
        return value.as_dict()
    return [_thaw(v) for v in value] if isinstance(value, tuple) else value


def parse_settings(raw: Any, spec: Mapping[str, Any], check: RequestValidator, path: str = "config") -> Section:
    """Validate a settings mapping against ``spec``: every key required, unknown keys rejected.

    Leaf rules: ``("int", low, high)``, ``("number", low, high)``, ``("bool",)``, ``("one", options)``, ``("many", options)``,
    ``("text", maximum)``, or a callable ``(value, path) -> value``. A nested mapping is a nested section.
    """
    if isinstance(raw, Mapping):
        raw = {k: v for k, v in raw.items() if k != "__config_path__"}      # added by the shared YAML loader
    data = check.fields(raw, spec, (), path)
    out: dict[str, Any] = {}
    for key, rule in spec.items():
        name, value = f"{path}.{key}", data[key]
        if isinstance(rule, Mapping):
            out[key] = parse_settings(value, rule, check, name)
        elif callable(rule):
            out[key] = rule(value, name)
        elif rule[0] == "int":
            out[key] = check.integer(value, rule[1], rule[2], name)
        elif rule[0] == "number":
            out[key] = check.number(value, rule[1], rule[2], name)
        elif rule[0] == "bool":
            out[key] = check.boolean(value, name)
        elif rule[0] == "one":
            out[key] = check.one_of(value, rule[1], name)
        elif rule[0] == "many":
            out[key] = [check.one_of(v, rule[1], name) for v in check.sequence(value, 0, len(rule[1]), name)]
        else:
            out[key] = check.text(value, name, rule[1])
    return Section(out)


__all__ = ["RequestValidator", "Section", "parse_settings", "canonical_json", "digest", "new_id", "safe_error_context", "text_digest"]

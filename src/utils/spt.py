"""SPT - SLAI's native editable, time-dependent presentation format (``.spt``).

The public facade is intentionally small. The headless implementation lives in
``src.utils.presentation_formats`` and imports no agents or UI framework.
Files are deterministic, content-inventoried ZIP packages containing inert data.
Opening never executes slide content or fetches linked resources.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .presentation_formats.spt_container import (
    FORMAT_ID,
    MIMETYPE,
    PROFILE,
    VERSION,
    inspect_package,
    loads_package,
)
from .presentation_formats.spt_document import SPTDocument, SPTService
from .presentation_formats.spt_interchange import capabilities
from .presentation_formats.spt_types import (
    ApplyResult,
    ConversionReport,
    Issue,
    SaveResult,
    ValidationReport,
)
from .presentation_formats.utils.spt_errors import *

__version__ = VERSION
FORMAT_VERSION = VERSION
SCHEMA = PROFILE
FILE_EXTENSION = ".spt"
MIME_TYPE = MIMETYPE.decode("ascii")


@dataclass(frozen=True)
class SPTPackage:
    manifest: dict
    document: dict
    assets: dict
    sha256: str
    size: int
    path: str | None = None

    def to_document(self, *, mode="write"):
        return SPTDocument(self.document, self.assets, read_only=(mode == "read"))


def new(title="Untitled", **kwargs):
    return SPTDocument.new(title, **kwargs)


def open_document(path, *, mode="read"):
    return SPTDocument.open(path, mode=mode)


def read_package(path):
    raw = Path(path).read_bytes(); package = loads_package(raw)
    return SPTPackage(package.manifest, package.document, package.assets, sha256(raw).hexdigest(),
                      len(raw), str(Path(path)))


def inspect(source):
    raw = bytes(source) if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
    return inspect_package(raw)


def validate(source, *, mode="strict", max_issues=200):
    try:
        raw = bytes(source) if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
        return SPTDocument.from_bytes(raw, mode="read").validate(mode, max_issues=max_issues)
    except SPTError as exc:
        return ValidationReport(None, None, mode, (Issue("error", exc.code, str(exc), exc.path, exc.context),))


__all__ = [
    "FILE_EXTENSION",
    "FORMAT_ID",
    "FORMAT_VERSION",
    "MIME_TYPE",
    "PROFILE",
    "SCHEMA",
    "ApplyResult",
    "ConflictError",
    "ConversionLossError",
    "ConversionReport",
    "IntegrityError",
    "Issue",
    "ReadOnlyDocumentError",
    "ReferenceError",
    "ResourceLimitError",
    "SPTDocument",
    "SPTError",
    "SPTPackage",
    "SPTService",
    "SaveResult",
    "SchemaError",
    "SecurityError",
    "UnsupportedFeatureError",
    "ValidationError",
    "ValidationReport",
    "__version__",
    "capabilities",
    "inspect",
    "new",
    "open_document",
    "read_package",
    "validate",
]

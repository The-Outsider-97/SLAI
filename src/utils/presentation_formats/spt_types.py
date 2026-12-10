"""Typed public result records and format limits."""
from __future__ import annotations

from dataclasses import dataclass, field

from .utils.spt_errors import error_for_code


@dataclass(frozen=True)
class Limits:
    max_archive_bytes: int = 256 * 1024 * 1024
    max_unpacked_bytes: int = 512 * 1024 * 1024
    max_members: int = 10_000
    max_slides: int = 2_000
    max_objects: int = 100_000
    max_tracks: int = 10_000
    max_keyframes: int = 200_000
    max_asset_bytes: int = 128 * 1024 * 1024


DEFAULT_LIMITS = Limits()


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    message: str
    path: str | None = None
    context: dict = field(default_factory=dict)

    def as_dict(self):
        return {"severity": self.severity, "code": self.code, "message": self.message,
                "path": self.path, "context": dict(self.context)}


@dataclass(frozen=True)
class ValidationReport:
    document_id: str | None
    revision: int | None
    mode: str
    issues: tuple[Issue, ...] = ()
    checks: tuple[str, ...] = ()

    @property
    def errors(self): return tuple(i for i in self.issues if i.severity == "error")
    @property
    def warnings(self): return tuple(i for i in self.issues if i.severity == "warning")
    @property
    def ok(self): return not self.errors
    def __bool__(self): return self.ok
    def raise_for_errors(self):
        if self.errors:
            issue = self.errors[0]
            raise error_for_code(issue.code)(issue.message, path=issue.path,
                                             context={"issues": [i.as_dict() for i in self.errors]})
        return self
    def as_dict(self):
        return {"document_id": self.document_id, "revision": self.revision, "mode": self.mode,
                "ok": self.ok, "checks": list(self.checks),
                "issues": [i.as_dict() for i in self.issues]}


@dataclass(frozen=True)
class SaveResult:
    path: str
    sha256: str
    size: int
    document_id: str
    revision: int
    replaced: bool

    def as_dict(self): return self.__dict__.copy()


@dataclass(frozen=True)
class ConversionFinding:
    object_id: str | None
    feature: str
    mapping: str
    reason: str
    severity: str = "warning"

    def as_dict(self): return self.__dict__.copy()


@dataclass(frozen=True)
class ConversionReport:
    source: str
    target: str
    findings: tuple[ConversionFinding, ...] = ()

    @property
    def exact(self): return not any(f.mapping != "exact" for f in self.findings)
    def as_dict(self):
        return {"source": self.source, "target": self.target, "exact": self.exact,
                "findings": [f.as_dict() for f in self.findings]}


@dataclass(frozen=True)
class ApplyResult:
    revision: int
    changed_ids: tuple[str, ...]
    operation_id: str | None = None
    warnings: tuple[str, ...] = ()

    def as_dict(self): return {"revision": self.revision, "changed_ids": list(self.changed_ids),
                                "operation_id": self.operation_id, "warnings": list(self.warnings)}

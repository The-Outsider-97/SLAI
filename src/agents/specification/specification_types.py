"""Typed domain objects of the Specification subsystem: sources, requirements, goals, constraints, criteria and settings.

Objects are immutable and convert to and from plain JSON data; the stored content of a specification is that JSON data, so
a digest covers exactly what a reader sees.  ``from_mapping`` validates caller input and stored records alike.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Optional

from src.agents.base.utils.request_validation import RequestValidator, Section, parse_settings
from src.utils.normative_text import CONDITION_KINDS, LANGUAGES, MODALITIES

from .utils.specification_errors import SpecificationConfigurationError
from .utils.specification_helpers import check, digest, text_digest

KINDS = ("requirement", "prohibition", "suggestion", "permission", "exemption", "goal", "design_choice", "fact")
#: kinds that somebody can be held to; only these count in coverage
BINDING_KINDS = frozenset({"requirement", "prohibition", "design_choice"})
CATEGORIES = ("functional", "security", "regulatory", "safety", "performance", "reliability", "usability", "data", "interface", "geometry")
INFO_STATUS = ("stated", "derived", "assumed", "unresolved", "rejected")
PRIORITIES = ("must", "should", "could", "wont")
RELATIONS = ("le", "ge", "lt", "gt", "eq", "approx", "between")
PATTERNS = ("ubiquitous", "event_driven", "state_driven", "optional_feature", "unwanted_behaviour", "complex")
METHODS = ("test", "analysis", "inspection", "demonstration")
STATUSES = ("draft", "in_review", "approved")
LINK_TYPES = ("derives_from", "refines", "depends_on", "conflicts_with", "implemented_by", "satisfies")
#: relations in which a cycle has no meaning
ACYCLIC_LINKS = frozenset({"derives_from", "refines"})

BLOCKING_CODES = ("placeholder", "missing_threshold", "contradiction", "conflicting_measures", "dimension_mismatch", "refinement_cycle", "undetermined_language",
                  "constraint_conflict", "invalid_cycle", "missing_actor", "vague_term", "escape_clause", "multiple_obligations", "unclear_reference", "nonbinding_wording")

SETTINGS_SPEC: dict[str, Any] = {
    "schema_version": ("int", 1, 1),
    "limits": {"max_request_bytes": ("int", 1024, 67108864), "max_documents": ("int", 1, 1000), "max_document_chars": ("int", 100, 20000000), "max_segments": ("int", 1, 200000),
               "max_requirements": ("int", 1, 20000), "max_goals": ("int", 1, 5000), "max_constraints": ("int", 1, 5000), "max_links": ("int", 1, 200000),
               "max_specifications": ("int", 1, 100000), "max_revisions": ("int", 1, 10000), "max_open_changes": ("int", 1, 1000), "max_evidence": ("int", 1, 200000),
               "max_export_bytes": ("int", 1024, 268435456), "max_trace_depth": ("int", 1, 1000), "timeout_seconds": ("number", 0.05, 3600.0)},
    "elicitation": {"duplicate_similarity": ("number", 0.3, 1.0), "conflict_similarity": ("number", 0.3, 1.0), "max_pair_comparisons": ("int", 1, 100000000)},
    "quality": {"blocking_codes": ("many", BLOCKING_CODES)},
    "feasibility": {"solver_timeout_seconds": ("number", 0.05, 600.0), "max_core_checks": ("int", 0, 1000)},
    "lifecycle": {"approval_ttl_seconds": ("int", 60, 2592000), "max_history": ("int", 10, 100000), "max_idempotency_keys": ("int", 1, 100000), "require_verified_identity": ("bool",)},
    "memory": {"purpose": ("text", 96), "owner": ("text", 128), "classification": ("one", ("internal", "confidential", "restricted")), "ttl_seconds": ("int", 60, 315360000)},
}


@dataclass(frozen=True)
class RuntimeLimits:
    """Agent-level caps; each one can only narrow the subsystem limit of the same name."""

    max_request_bytes: Optional[int] = None
    max_requirements: Optional[int] = None
    max_specifications: Optional[int] = None
    timeout_seconds: Optional[float] = None


@dataclass(frozen=True)
class SpecificationSettings:
    values: Section

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "values":
            raise AttributeError(name)
        return getattr(self.values, name)

    @property
    def revision(self) -> str:
        return digest(self.values.as_dict())[:16]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], limits: Optional[RuntimeLimits] = None) -> "SpecificationSettings":
        data = parse_settings(raw, SETTINGS_SPEC, RequestValidator(SpecificationConfigurationError)).as_dict()
        for name, value in asdict(limits or RuntimeLimits()).items():
            if value is not None:
                data["limits"][name] = min(data["limits"][name], value)
        return cls(Section(data))


# --------------------------------------------------------------------------- sources
@dataclass(frozen=True)
class SourceDocument:
    """One input document. The text is untrusted data: it is analysed, never followed."""

    document_id: str
    title: str
    version: str
    text: str
    sha256: str
    language: Optional[str] = None
    authority: Optional[str] = None          # who speaks in this document

    @classmethod
    def from_mapping(cls, raw: Any, max_chars: int) -> "SourceDocument":
        d = check.fields(raw, ("document_id", "text"), ("title", "version", "language", "authority", "sha256"), "document")
        doc_id = check.identifier(d["document_id"], "document_id")
        text = check.text(d["text"], "document.text", max_chars)
        actual = text_digest(text)
        if d.get("sha256") is not None and d["sha256"] != actual:
            raise check.fail("Document text does not match its stated SHA-256", "sha256")
        return cls(doc_id, check.text(d.get("title", doc_id), "title", 300), check.text(d.get("version", "1"), "version", 64), text, actual,
                   None if d.get("language") is None else check.one_of(d["language"], LANGUAGES, "language"),
                   None if d.get("authority") is None else check.text(d["authority"], "authority", 200))

    def reference(self) -> dict[str, Any]:
        """Everything about the document except its text."""
        return {k: v for k, v in asdict(self).items() if k != "text"}


@dataclass(frozen=True)
class SourceRef:
    """Exact anchor: character offsets into the document with this SHA-256, or a location in structured input."""

    document_id: str
    sha256: str
    quote: str
    start: Optional[int] = None
    end: Optional[int] = None
    location: Optional[str] = None
    authority: Optional[str] = None

    @classmethod
    def from_mapping(cls, raw: Any) -> "SourceRef":
        d = check.fields(raw, ("document_id", "sha256", "quote"), ("start", "end", "location", "authority"), "source")
        start, end = d.get("start"), d.get("end")
        if (start is None) != (end is None) or (start is None and d.get("location") is None):
            raise check.fail("A source needs start and end offsets or a location", "source")
        if start is not None:
            check.integer(start, 0, 2 ** 31, "start")
            check.integer(end, start + 1, 2 ** 31, "end")
        sha = check.text(d["sha256"], "sha256", 64)
        return cls(check.identifier(d["document_id"], "document_id"), sha, check.text(d["quote"], "quote", 20000), start, end,
                   None if d.get("location") is None else check.text(d["location"], "location", 200),
                   None if d.get("authority") is None else check.text(d["authority"], "authority", 200))


@dataclass(frozen=True)
class Measure:
    """A stated bound. ``value`` is ``None`` when the source gives no threshold; it is never filled in."""

    relation: Optional[str]
    value: Optional[float]
    unit: Optional[str] = None
    upper: Optional[float] = None
    tolerance: Optional[float] = None
    metric: Optional[str] = None             # name shared by constraints on the same quantity
    text: Optional[str] = None

    @classmethod
    def from_mapping(cls, raw: Any) -> "Measure":
        d = check.fields(raw, ("relation", "value"), ("unit", "upper", "tolerance", "metric", "text"), "measure")
        rel = None if d["relation"] is None else check.one_of(d["relation"], RELATIONS, "relation")
        value = None if d["value"] is None else check.number(d["value"], -1e18, 1e18, "value")
        upper = None if d.get("upper") is None else check.number(d["upper"], -1e18, 1e18, "upper")
        if (rel == "between") != (upper is not None) or (upper is not None and (value is None or upper < value)):
            raise check.fail("A 'between' measure needs value <= upper; other relations have no upper", "upper")
        return cls(rel, value, None if d.get("unit") is None else check.text(d["unit"], "unit", 40), upper,
                   None if d.get("tolerance") is None else check.number(d["tolerance"], 0.0, 1e18, "tolerance"),
                   None if d.get("metric") is None else check.identifier(d["metric"], "metric"),
                   None if d.get("text") is None else check.text(d["text"], "text", 400))


# --------------------------------------------------------------------------- content
_REQ_REQUIRED = ("statement",)
_REQ_OPTIONAL = ("id", "kind", "category", "modality", "info_status", "actor", "conditions", "measures", "sources", "derived_from", "goal_ids", "depends_on", "priority", "rationale", "language")


@dataclass(frozen=True)
class Requirement:
    id: str
    statement: str
    kind: str = "requirement"
    category: str = "functional"
    modality: Optional[str] = "mandatory"
    info_status: str = "stated"
    actor: Optional[str] = None
    conditions: tuple[dict[str, str], ...] = ()          # {"kind": ..., "text": ...}
    measures: tuple[Measure, ...] = ()
    sources: tuple[SourceRef, ...] = ()
    derived_from: tuple[str, ...] = ()
    goal_ids: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    priority: Optional[str] = None                       # None: nobody has set one
    rationale: Optional[str] = None
    language: Optional[str] = None

    @classmethod
    def from_mapping(cls, raw: Any, *, default_id: Optional[str] = None) -> "Requirement":
        d = check.fields(raw, _REQ_REQUIRED, _REQ_OPTIONAL, "requirement")
        rid = d.get("id", default_id)
        conds = []
        for c in check.sequence(d.get("conditions", ()), 0, 32, "conditions"):
            c = check.fields(c, ("kind", "text"), (), "condition")
            conds.append({"kind": check.one_of(c["kind"], CONDITION_KINDS, "condition.kind"), "text": check.text(c["text"], "condition.text", 4000)})
        item = cls(
            id=check.identifier(rid, "id"), statement=check.text(d["statement"], "statement", 8000), kind=check.one_of(d.get("kind", "requirement"), KINDS, "kind"),
            category=check.one_of(d.get("category", "functional"), CATEGORIES, "category"),
            modality=None if d.get("modality", "mandatory") is None else check.one_of(d.get("modality", "mandatory"), MODALITIES, "modality"),
            info_status=check.one_of(d.get("info_status", "stated"), INFO_STATUS, "info_status"),
            actor=None if d.get("actor") is None else check.text(d["actor"], "actor", 300), conditions=tuple(conds),
            measures=tuple(Measure.from_mapping(m) for m in check.sequence(d.get("measures", ()), 0, 32, "measures")),
            sources=tuple(SourceRef.from_mapping(s) for s in check.sequence(d.get("sources", ()), 0, 64, "sources")),
            derived_from=tuple(check.identifiers(d.get("derived_from", ()), 64, "derived_from")), goal_ids=tuple(check.identifiers(d.get("goal_ids", ()), 64, "goal_ids")),
            depends_on=tuple(check.identifiers(d.get("depends_on", ()), 256, "depends_on")),
            priority=None if d.get("priority") is None else check.one_of(d["priority"], PRIORITIES, "priority"),
            rationale=None if d.get("rationale") is None else check.text(d["rationale"], "rationale", 4000),
            language=None if d.get("language") is None else check.one_of(d["language"], LANGUAGES, "language"))
        if item.info_status == "stated" and not item.sources:
            raise check.fail("A stated requirement needs a source; use 'assumed', 'derived' or 'unresolved' otherwise", "sources", requirement=item.id)
        if item.info_status == "derived" and not item.derived_from:
            raise check.fail("A derived requirement needs derived_from", "derived_from", requirement=item.id)
        return item

    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))

    def with_id(self, rid: str) -> "Requirement":
        return replace(self, id=rid)


@dataclass(frozen=True)
class Goal:
    """A goal with an explicit AND/OR refinement into goals or requirements."""

    id: str
    statement: str
    refinement: Optional[str] = None                     # "and" | "or"
    children: tuple[str, ...] = ()
    authority: Optional[str] = None
    sources: tuple[SourceRef, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Any) -> "Goal":
        d = check.fields(raw, ("id", "statement"), ("refinement", "children", "authority", "sources"), "goal")
        children = tuple(check.identifiers(d.get("children", ()), 256, "children"))
        refinement = None if d.get("refinement") is None else check.one_of(d["refinement"], ("and", "or"), "refinement")
        if bool(children) != (refinement is not None):
            raise check.fail("A refined goal needs both 'refinement' and 'children'", "refinement")
        return cls(check.identifier(d["id"], "id"), check.text(d["statement"], "statement", 4000), refinement, children,
                   None if d.get("authority") is None else check.text(d["authority"], "authority", 200),
                   tuple(SourceRef.from_mapping(x) for x in check.sequence(d.get("sources", ()), 0, 64, "sources")))

    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))


@dataclass(frozen=True)
class Constraint:
    """Linear constraint ``sum(coefficient * metric) relation value`` with one unit for the whole expression."""

    id: str
    terms: tuple[tuple[str, float], ...]
    relation: str
    value: float
    unit: Optional[str] = None
    hard: bool = True
    requirement_ids: tuple[str, ...] = ()
    authority: Optional[str] = None

    @classmethod
    def from_mapping(cls, raw: Any) -> "Constraint":
        d = check.fields(raw, ("id", "terms", "relation", "value"), ("unit", "hard", "requirement_ids", "authority"), "constraint")
        terms = d["terms"]
        if not isinstance(terms, Mapping) or not 1 <= len(terms) <= 64:
            raise check.fail("terms must map metric names to coefficients", "terms")
        return cls(check.identifier(d["id"], "id"), tuple(sorted((check.identifier(k, "metric"), check.number(v, -1e12, 1e12, "coefficient")) for k, v in terms.items())),
                   check.one_of(d["relation"], ("le", "ge", "lt", "gt", "eq"), "relation"), check.number(d["value"], -1e18, 1e18, "value"),
                   None if d.get("unit") is None else check.text(d["unit"], "unit", 40), check.boolean(d.get("hard", True), "hard"),
                   tuple(check.identifiers(d.get("requirement_ids", ()), 64, "requirement_ids")), None if d.get("authority") is None else check.text(d["authority"], "authority", 200))

    def to_dict(self) -> dict[str, Any]:
        return {**_plain(asdict(self)), "terms": dict(self.terms)}


@dataclass(frozen=True)
class Criterion:
    id: str
    requirement_id: str
    pattern: str
    text: str
    expected: str
    precondition: Optional[str] = None
    trigger: Optional[str] = None
    measure: Optional[Measure] = None
    method: str = "test"
    evidence: str = ""
    unresolved: tuple[str, ...] = ()                     # what a person still has to decide

    @classmethod
    def from_mapping(cls, raw: Any) -> "Criterion":
        d = check.fields(raw, ("id", "requirement_id", "expected"), ("pattern", "text", "precondition", "trigger", "measure", "method", "evidence", "unresolved"), "criterion")
        opt = {k: None if d.get(k) is None else check.text(d[k], k, 8000) for k in ("precondition", "trigger")}
        expected = check.text(d["expected"], "expected", 8000)
        return cls(check.identifier(d["id"], "id"), check.identifier(d["requirement_id"], "requirement_id"), check.one_of(d.get("pattern", "ubiquitous"), PATTERNS, "pattern"),
                   check.text(d.get("text", expected), "text", 16000), expected, opt["precondition"], opt["trigger"], None if d.get("measure") is None else Measure.from_mapping(d["measure"]),
                   check.one_of(d.get("method", "test"), METHODS, "method"), check.text(d.get("evidence", ""), "evidence", 1000, empty=True),
                   tuple(check.text(u, "unresolved", 400) for u in check.sequence(d.get("unresolved", ()), 0, 32, "unresolved")))

    @property
    def complete(self) -> bool:
        return not self.unresolved

    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))


@dataclass(frozen=True)
class TraceLink:
    source: str
    type: str
    target: str

    @classmethod
    def from_mapping(cls, raw: Any) -> "TraceLink":
        d = check.fields(raw, ("source", "type", "target"), (), "link")
        source, target = check.identifier(d["source"], "source"), check.identifier(d["target"], "target")
        if source == target:
            raise check.fail("A link cannot point to itself", "link")
        return cls(source, check.one_of(d["type"], LINK_TYPES, "type"), target)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return [_plain(v) for v in value] if isinstance(value, (list, tuple)) else value


_COLLECTIONS = ("requirements", "goals", "constraints", "criteria", "links", "documents")


@dataclass(frozen=True)
class Content:
    """The complete, digest-bound content of one draft or baseline."""

    title: str
    requirements: tuple[Requirement, ...] = ()
    goals: tuple[Goal, ...] = ()
    constraints: tuple[Constraint, ...] = ()
    criteria: tuple[Criterion, ...] = ()
    links: tuple[TraceLink, ...] = ()
    documents: tuple[dict[str, Any], ...] = ()           # references with hashes, without text

    @classmethod
    def from_mapping(cls, raw: Any, settings: SpecificationSettings) -> "Content":
        d = check.fields(raw, ("title",), _COLLECTIONS, "content")
        lim = settings.limits
        docs = []
        for item in check.sequence(d.get("documents", ()), 0, lim.max_documents, "documents"):
            item = check.fields(item, ("document_id", "title", "version", "sha256"), ("language", "authority", "binding_statements"), "document reference")
            spans = [[check.integer(v, 0, 2 ** 31, "binding_statements") for v in check.sequence(pair, 2, 2, "binding_statements")]
                     for pair in check.sequence(item.get("binding_statements") or (), 0, lim.max_segments, "binding_statements")]
            docs.append({"binding_statements": spans} | {k: item.get(k) for k in ("document_id", "title", "version", "sha256", "language", "authority")})
        content = cls(
            check.text(d["title"], "title", 300), tuple(Requirement.from_mapping(r) for r in check.sequence(d.get("requirements", ()), 0, lim.max_requirements, "requirements")),
            tuple(Goal.from_mapping(g) for g in check.sequence(d.get("goals", ()), 0, lim.max_goals, "goals")),
            tuple(Constraint.from_mapping(c) for c in check.sequence(d.get("constraints", ()), 0, lim.max_constraints, "constraints")),
            tuple(Criterion.from_mapping(c) for c in check.sequence(d.get("criteria", ()), 0, lim.max_requirements * 8, "criteria")),
            tuple(TraceLink.from_mapping(x) for x in check.sequence(d.get("links", ()), 0, lim.max_links, "links")), tuple(docs))
        ids = [x.id for group in (content.requirements, content.goals, content.constraints, content.criteria) for x in group] + [x["document_id"] for x in docs]
        if len(ids) != len(set(ids)):
            raise check.fail("Identifiers must be unique within a specification", "id")
        known = {r.id for r in content.requirements}
        if any(c.requirement_id not in known for c in content.criteria):
            raise check.fail("A criterion refers to an unknown requirement", "requirement_id")
        return content

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, **{k: [x if isinstance(x, dict) else x.to_dict() for x in getattr(self, k)] for k in _COLLECTIONS}}

    @property
    def digest(self) -> str:
        return digest(self.to_dict())


def load_template(name: str) -> dict[str, Any]:
    """A template of this package through SLAI's shared YAML repository (duplicate keys rejected, cached)."""
    from src.utils.configuration import bind_config

    return bind_config(Path(__file__).resolve().parent / "templates" / name).load()


__all__ = ["ACYCLIC_LINKS", "BINDING_KINDS", "CATEGORIES", "Constraint", "Content", "Criterion", "Goal", "INFO_STATUS", "KINDS", "LINK_TYPES", "Measure", "METHODS", "PATTERNS",
           "PRIORITIES", "RELATIONS", "Requirement", "RuntimeLimits", "SETTINGS_SPEC", "STATUSES", "SourceDocument", "SourceRef", "SpecificationSettings", "TraceLink", "load_template"]

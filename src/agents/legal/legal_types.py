"""Typed domain objects of the Legal subsystem: context, facts, authorities, norms, priorities, cases and settings.

Everything a caller supplies is a *claim* until something checks it: a fact is asserted unless evidence is cited, a source is
only what its digest shows, and a norm encoding is a candidate until a reviewer's approval of its exact digest is known.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional, Union

from src.agents.base.utils.request_validation import RequestValidator, Section, parse_settings
from src.utils.normative_text import LANGUAGES

from .utils.legal_errors import LegalConfigurationError, LegalEvidenceIntegrityError
from .utils.legal_helpers import check, contains_quote, digest, text_digest

HANDLING = ("synthetic", "public", "confidential", "personal")
SENSITIVE = frozenset({"confidential", "personal"})
FACT_BASIS = ("asserted", "evidenced", "disputed", "assumed")
AUTHORITY_KINDS = ("statute", "regulation", "case", "treaty", "contract", "guidance", "draft", "model_code")
#: texts that nobody is bound by unless a jurisdiction enacted them
NOT_ENACTED = frozenset({"draft", "model_code", "guidance"})
OPERATORS = ("eq", "ne", "lt", "le", "gt", "ge")
PRINCIPLES = ("lex_superior", "lex_specialis", "lex_posterior", "express")
PROFILE_STATUS = ("synthetic", "unvalidated", "reviewed")
OUTCOMES = ("completed", "partial", "insufficient_evidence", "review_required", "unsupported_scope")
Value = Union[bool, float, str]

_cfg = RequestValidator(LegalConfigurationError)


def _profiles(raw: Any, name: str) -> list[dict[str, Any]]:
    out, seen = [], set()
    for item in _cfg.sequence(raw, 1, 200, name):
        d = _cfg.fields(item, ("id", "name", "parents", "status", "levels", "precedence", "reviewed_by", "reviewed_at", "official_sources"), (), name)
        pid = _cfg.identifier(d["id"], f"{name}.id")
        status = _cfg.one_of(d["status"], PROFILE_STATUS, f"{name}.status")
        parents = _cfg.identifiers(d["parents"], 10, f"{name}.parents")
        if pid in seen or not set(parents) <= seen:
            raise _cfg.fail("Profiles need unique ids and must follow their parents", f"{name}.id")
        if status == "reviewed" and not (d["reviewed_by"] and d["reviewed_at"]):
            raise _cfg.fail("A reviewed profile must name its reviewer and date", f"{name}.reviewed_by")
        seen.add(pid)
        out.append({"id": pid, "name": _cfg.text(d["name"], f"{name}.name", 200), "parents": parents, "status": status, "levels": _cfg.identifiers(d["levels"], 20, f"{name}.levels"),
                    "precedence": [_cfg.one_of(p, ("lex_superior", "lex_posterior"), f"{name}.precedence") for p in _cfg.sequence(d["precedence"], 0, 2, f"{name}.precedence")],
                    "reviewed_by": d["reviewed_by"], "reviewed_at": None if d["reviewed_at"] is None else _cfg.iso_date(str(d["reviewed_at"]), f"{name}.reviewed_at").isoformat(),
                    "official_sources": [_cfg.text(u, f"{name}.official_sources", 300) for u in _cfg.sequence(d["official_sources"], 0, 50, f"{name}.official_sources")]})
    return out


def _approved(raw: Any, name: str) -> list[dict[str, Any]]:
    return [{k: _cfg.text(str(v), f"{name}.{k}", 200) for k, v in _cfg.fields(item, ("digest", "profile", "reviewer", "reviewed_at"), (), name).items()} for item in _cfg.sequence(raw, 0, 10000, name)]


SETTINGS_SPEC: dict[str, Any] = {
    "schema_version": ("int", 1, 1), "profiles": _profiles, "approved_norm_sets": _approved,
    "limits": {"max_request_bytes": ("int", 1024, 67108864), "max_facts": ("int", 1, 10000), "max_norms": ("int", 1, 10000), "max_authorities": ("int", 1, 5000), "max_priorities": ("int", 0, 10000),
               "max_claims": ("int", 1, 5000), "max_cases": ("int", 1, 5000), "max_document_chars": ("int", 100, 20000000), "max_clauses": ("int", 1, 100000), "max_findings": ("int", 10, 100000),
               "timeout_seconds": ("number", 0.05, 3600.0)},
    "evidence": {"max_source_age_days": ("int", 1, 36500), "support_overlap": ("number", 0.1, 1.0), "require_authority_text": ("bool",)},
    "contracts": {"clause_similarity": ("number", 0.1, 1.0), "hypothesis_absent": ("number", 0.0, 0.9)},
    "memory": {"purpose": ("text", 96), "owner": ("text", 128), "classification": ("one", ("confidential", "restricted")), "ttl_seconds": ("int", 60, 315360000)},
}


@dataclass(frozen=True)
class RuntimeLimits:
    """Agent-level caps; each one can only narrow the subsystem limit of the same name."""

    max_request_bytes: Optional[int] = None
    max_facts: Optional[int] = None
    max_norms: Optional[int] = None
    timeout_seconds: Optional[float] = None


@dataclass(frozen=True)
class LegalSettings:
    values: Section

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "values":
            raise AttributeError(name)
        return getattr(self.values, name)

    @property
    def revision(self) -> str:
        return digest(self.values.as_dict())[:16]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], limits: Optional[RuntimeLimits] = None) -> "LegalSettings":
        data = parse_settings(raw, SETTINGS_SPEC, _cfg).as_dict()
        for name, value in asdict(limits or RuntimeLimits()).items():
            if value is not None:
                data["limits"][name] = min(data["limits"][name], value)
        return cls(Section(data))

    def profile(self, jurisdiction: str) -> Optional[Section]:
        return next((p for p in self.values.profiles if p.id == jurisdiction), None)

    def within(self, jurisdiction: str) -> tuple[str, ...]:
        """The jurisdiction and everything above it whose law also applies there."""
        out, queue = [], [jurisdiction]
        while queue:
            current = queue.pop(0)
            profile = self.profile(current)
            if profile is not None and current not in out:
                out.append(current)
                queue.extend(profile.parents)
        return tuple(out)


# --------------------------------------------------------------------------- context and facts
@dataclass(frozen=True)
class LegalContext:
    """Scope of one question. Unknown entries stay ``None`` and limit the result; they are never inferred."""

    data_handling: str
    jurisdiction: Optional[str] = None
    event_date: Optional[date] = None
    assessment_date: Optional[date] = None
    issue: str = ""
    purpose: str = ""
    parties: tuple[tuple[str, str], ...] = ()            # (party id, role)

    @classmethod
    def from_mapping(cls, raw: Any) -> "LegalContext":
        d = check.fields(raw, ("data_handling",), ("jurisdiction", "event_date", "assessment_date", "issue", "purpose", "parties"), "context")
        parties = []
        for p in check.sequence(d.get("parties", ()), 0, 100, "parties"):
            p = check.fields(p, ("party_id", "role"), (), "party")
            parties.append((check.identifier(p["party_id"], "party_id"), check.text(p["role"], "role", 200)))
        event, assessed = (None if d.get(k) is None else check.iso_date(d[k], k) for k in ("event_date", "assessment_date"))
        return cls(check.one_of(d["data_handling"], HANDLING, "data_handling"), None if d.get("jurisdiction") is None else check.identifier(d["jurisdiction"], "jurisdiction"), event, assessed,
                   check.text(d.get("issue", ""), "issue", 4000, empty=True), check.text(d.get("purpose", ""), "purpose", 1000, empty=True), tuple(parties))

    def to_dict(self) -> dict[str, Any]:
        return {"data_handling": self.data_handling, "jurisdiction": self.jurisdiction, "event_date": self.event_date and self.event_date.isoformat(), "issue": self.issue, "purpose": self.purpose,
                "assessment_date": self.assessment_date and self.assessment_date.isoformat(), "parties": [{"party_id": a, "role": b} for a, b in self.parties]}


def _value(raw: Any, name: str) -> Value:
    if isinstance(raw, bool):
        return raw
    return check.text(raw, name, 1000) if isinstance(raw, str) else check.number(raw, -1e18, 1e18, name)


@dataclass(frozen=True)
class Fact:
    fact_id: str
    predicate: str
    value: Value
    basis: str = "asserted"
    unit: Optional[str] = None
    evidence: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Any) -> "Fact":
        d = check.fields(raw, ("fact_id", "predicate", "value"), ("basis", "unit", "evidence"), "fact")
        basis = check.one_of(d.get("basis", "asserted"), FACT_BASIS, "basis")
        evidence = tuple(check.text(e, "evidence", 300) for e in check.sequence(d.get("evidence", ()), 0, 50, "evidence"))
        if basis == "evidenced" and not evidence:
            raise check.fail("An evidenced fact has to name its evidence", "evidence", fact_id=str(d["fact_id"])[:40])
        return cls(check.identifier(d["fact_id"], "fact_id"), check.identifier(d["predicate"], "predicate"), _value(d["value"], "value"), basis,
                   None if d.get("unit") is None else check.text(d["unit"], "unit", 40), evidence)


# --------------------------------------------------------------------------- authorities
@dataclass(frozen=True)
class AuthorityVersion:
    version: str
    in_force_from: Optional[date]
    in_force_to: Optional[date]
    published_on: Optional[date]
    provisions: Mapping[str, str]
    sha256: str                                          # of the text, or of the provisions when no full text is given


@dataclass(frozen=True)
class Authority:
    """A source of law or a contract, with its versions and what later happened to it."""

    authority_id: str
    title: str
    kind: str
    jurisdiction: str
    level: Optional[str]
    language: Optional[str]
    publisher: Optional[str]
    url: Optional[str]
    retrieved_on: Optional[date]
    translation: bool
    versions: tuple[AuthorityVersion, ...]
    events: tuple[Mapping[str, Any], ...] = ()
    transitional: tuple[Mapping[str, Any], ...] = ()

    @classmethod
    def from_mapping(cls, raw: Any, max_chars: int) -> "Authority":
        d = check.fields(raw, ("authority_id", "title", "kind", "jurisdiction", "versions"),
                         ("level", "language", "publisher", "url", "retrieved_on", "translation", "events", "transitional"), "authority")
        aid = check.identifier(d["authority_id"], "authority_id")
        versions = tuple(_version(v, max_chars, aid) for v in check.sequence(d["versions"], 1, 200, "versions"))
        names = {v.version for v in versions}
        if len(names) != len(versions):
            raise check.fail("Versions need distinct names", "version")
        events = []
        for e in check.sequence(d.get("events", ()), 0, 100, "events"):
            e = check.fields(e, ("type", "effective_from", "decided_on"), ("retroactive_to", "source"), "event")
            events.append({"type": check.one_of(e["type"], ("repeal", "annulment"), "event.type"), "effective_from": check.iso_date(e["effective_from"], "effective_from"),
                           "decided_on": check.iso_date(e["decided_on"], "decided_on"), "retroactive_to": None if e.get("retroactive_to") is None else check.iso_date(e["retroactive_to"], "retroactive_to"),
                           "source": None if e.get("source") is None else check.text(e["source"], "event.source", 400)})
        transitional = []
        for t in check.sequence(d.get("transitional", ()), 0, 100, "transitional"):
            t = check.fields(t, ("events_before", "version", "source"), (), "transitional")
            if t["version"] not in names:
                raise check.fail("A transitional rule refers to an unknown version", "transitional.version")
            transitional.append({"events_before": check.iso_date(t["events_before"], "events_before"), "version": t["version"], "source": check.text(t["source"], "transitional.source", 400)})
        return cls(aid, check.text(d["title"], "title", 500), check.one_of(d["kind"], AUTHORITY_KINDS, "kind"), check.identifier(d["jurisdiction"], "jurisdiction"),
                   None if d.get("level") is None else check.identifier(d["level"], "level"), None if d.get("language") is None else check.one_of(d["language"], LANGUAGES, "language"),
                   None if d.get("publisher") is None else check.text(d["publisher"], "publisher", 300), None if d.get("url") is None else check.text(d["url"], "url", 1000),
                   None if d.get("retrieved_on") is None else check.iso_date(d["retrieved_on"], "retrieved_on"), check.boolean(d.get("translation", False), "translation"),
                   versions, tuple(events), tuple(transitional))

    def version(self, name: str) -> Optional[AuthorityVersion]:
        return next((v for v in self.versions if v.version == name), None)

    def reference(self) -> dict[str, Any]:
        """Identity of the source without its text."""
        return {"authority_id": self.authority_id, "title": self.title, "kind": self.kind, "jurisdiction": self.jurisdiction, "level": self.level, "publisher": self.publisher, "url": self.url,
                "retrieved_on": self.retrieved_on and self.retrieved_on.isoformat(), "translation": self.translation, "versions": {v.version: v.sha256 for v in self.versions}}


def _version(raw: Any, max_chars: int, authority_id: str) -> AuthorityVersion:
    d = check.fields(raw, ("version", "provisions"), ("in_force_from", "in_force_to", "published_on", "text", "sha256"), "version")
    provisions = d["provisions"]
    if not isinstance(provisions, Mapping) or not 1 <= len(provisions) <= 5000:
        raise check.fail("provisions must map provision ids to their text", "provisions")
    held = {check.text(k, "provision_id", 120): check.text(v, "provision", max_chars) for k, v in provisions.items()}
    actual = text_digest(check.text(d["text"], "text", max_chars)) if "text" in d else digest(held)
    if d.get("sha256") is not None and d["sha256"] != actual:
        raise LegalEvidenceIntegrityError("A source does not match its stated SHA-256", context={"authority_id": authority_id, "version": str(d["version"])[:40]})
    if "text" in d and not all(contains_quote(d["text"], p) for p in held.values()):
        raise LegalEvidenceIntegrityError("A provision does not occur in the text of its version", context={"authority_id": authority_id})
    start, end, published = (None if d.get(k) is None else check.iso_date(d[k], k) for k in ("in_force_from", "in_force_to", "published_on"))
    if start and end and end <= start:
        raise check.fail("in_force_to must be after in_force_from", "in_force_to")
    return AuthorityVersion(check.text(d["version"], "version", 80), start, end, published, held, actual)


# --------------------------------------------------------------------------- norms
@dataclass(frozen=True)
class Condition:
    """``predicate`` is (not) true, or compares with a number or word. ``violated:<norm id>`` refers to a breach."""

    predicate: str
    negated: bool = False
    op: Optional[str] = None
    value: Optional[Value] = None
    unit: Optional[str] = None

    @classmethod
    def from_mapping(cls, raw: Any) -> "Condition":
        d = check.fields(raw, ("predicate",), ("negated", "op", "value", "unit"), "condition")
        op = None if d.get("op") is None else check.one_of(d["op"], OPERATORS, "op")
        if (op is None) != (d.get("value") is None):
            raise check.fail("A comparison needs both 'op' and 'value'", "op")
        value = None if op is None else _value(d["value"], "value")
        if op in ("lt", "le", "gt", "ge") and (isinstance(value, (str, bool))):
            raise check.fail("An order comparison needs a number", "value")
        return cls(check.identifier(d["predicate"], "predicate"), check.boolean(d.get("negated", False), "negated"), op, value, None if d.get("unit") is None else check.text(d["unit"], "unit", 40))

    def show(self) -> str:
        value = f"{self.value:.12g}" if isinstance(self.value, float) else self.value
        core = self.predicate if self.op is None else f"{self.predicate} {self.op} {value}" + (f" {self.unit}" if self.unit else "")
        return f"not ({core})" if self.negated else core


@dataclass(frozen=True)
class ExceptionClause:
    condition: Condition
    burden: str = "unstated"                             # "opponent": presumed absent until shown; that needs a source
    source: Optional[str] = None


@dataclass(frozen=True)
class Norm:
    norm_id: str
    kind: str                                            # constitutive | obligation | prohibition | permission | exemption
    strength: str                                        # strict | defeasible | defeater
    authority_id: str
    provision_id: str
    quote: Optional[str]
    conditions: tuple[Condition, ...]
    exceptions: tuple[ExceptionClause, ...]
    predicate: Optional[str] = None                      # constitutive: what counts as established
    holds: bool = True
    bearer: Optional[str] = None
    action: Optional[str] = None
    counterparty: Optional[str] = None                   # who can claim performance
    performance: Optional[str] = None                    # predicate that says whether the action happened

    @classmethod
    def from_mapping(cls, raw: Any) -> "Norm":
        d = check.fields(raw, ("norm_id", "kind", "authority_id", "provision_id", "conclusion"), ("strength", "quote", "conditions", "exceptions"), "norm")
        kind = check.one_of(d["kind"], ("constitutive", "obligation", "prohibition", "permission", "exemption"), "kind")
        exceptions = []
        for e in check.sequence(d.get("exceptions", ()), 0, 50, "exceptions"):
            e = check.fields(e, ("condition",), ("burden", "source"), "exception")
            burden = check.one_of(e.get("burden", "unstated"), ("unstated", "proponent", "opponent"), "burden")
            if burden == "opponent" and not e.get("source"):
                raise check.fail("A presumption against an exception needs its legal source", "exception.source")
            exceptions.append(ExceptionClause(Condition.from_mapping(e["condition"]), burden, None if e.get("source") is None else check.text(e["source"], "exception.source", 400)))
        base = dict(norm_id=check.identifier(d["norm_id"], "norm_id"), kind=kind, strength=check.one_of(d.get("strength", "defeasible"), ("strict", "defeasible", "defeater"), "strength"),
                    authority_id=check.identifier(d["authority_id"], "authority_id"), provision_id=check.text(d["provision_id"], "provision_id", 120),
                    quote=None if d.get("quote") is None else check.text(d["quote"], "quote", 20000),
                    conditions=tuple(Condition.from_mapping(c) for c in check.sequence(d.get("conditions", ()), 0, 100, "conditions")), exceptions=tuple(exceptions))
        if kind == "constitutive":
            c = check.fields(d["conclusion"], ("predicate",), ("value",), "conclusion")
            return cls(**base, predicate=check.identifier(c["predicate"], "predicate"), holds=check.boolean(c.get("value", True), "conclusion.value"))
        c = check.fields(d["conclusion"], ("bearer", "action"), ("counterparty", "performance"), "conclusion")
        return cls(**base, bearer=check.identifier(c["bearer"], "bearer"), action=check.identifier(c["action"], "action"),
                   counterparty=None if c.get("counterparty") is None else check.identifier(c["counterparty"], "counterparty"),
                   performance=None if c.get("performance") is None else check.identifier(c["performance"], "performance"))

    @property
    def subject(self) -> str:
        """What the conclusion is about; two norms can only conflict on the same subject."""
        return f"fact:{self.predicate}" if self.kind == "constitutive" else f"act:{self.bearer}:{self.action}"

    @property
    def position(self) -> tuple[str, bool]:
        """``("is"|"must"|"may", polarity)``: a prohibition is the duty not to act, an exemption the freedom not to."""
        if self.kind == "constitutive":
            return "is", self.holds
        return ("may" if self.kind in ("permission", "exemption") else "must"), self.kind in ("obligation", "permission")

    def opposes(self, other: "Norm") -> bool:
        if self.subject != other.subject:
            return False
        (a, x), (b, y) = self.position, other.position
        return x != y and not (a == b == "may")          # being allowed to act and allowed not to act is freedom, not conflict

    def show(self) -> str:
        if self.kind == "constitutive":
            return f"{self.predicate} is {'established' if self.holds else 'not the case'}"
        verb = {"permission": "may", "exemption": "need not", "obligation": "must", "prohibition": "must not"}[self.kind]
        return f"{self.bearer} {verb} {self.action}"


@dataclass(frozen=True)
class Priority:
    superior: str
    inferior: str
    principle: str
    source: str

    @classmethod
    def from_mapping(cls, raw: Any) -> "Priority":
        d = check.fields(raw, ("superior", "inferior", "principle", "source"), (), "priority")
        a, b = check.identifier(d["superior"], "superior"), check.identifier(d["inferior"], "inferior")
        if a == b:
            raise check.fail("A norm cannot prevail over itself", "priority")
        return cls(a, b, check.one_of(d["principle"], PRINCIPLES, "principle"), check.text(d["source"], "priority.source", 400))


# --------------------------------------------------------------------------- cases
@dataclass(frozen=True)
class Precedent:
    """A decided case described by the material factors its holding relied on."""

    case_id: str
    court: str
    level: Optional[str]
    jurisdiction: str
    decided_on: date
    outcome: str                                         # the side that won: "pro" | "con"
    pro: tuple[str, ...]
    con: tuple[str, ...]
    holding: str
    values: tuple[str, ...] = ()
    treatment: tuple[Mapping[str, Any], ...] = field(default=())
    binding: Optional[bool] = None                       # None: not stated

    @classmethod
    def from_mapping(cls, raw: Any) -> "Precedent":
        d = check.fields(raw, ("case_id", "court", "jurisdiction", "decided_on", "outcome", "pro_factors", "con_factors", "holding"), ("level", "values", "treatment", "binding"), "precedent")
        pro, con = check.identifiers(d["pro_factors"], 200, "pro_factors"), check.identifiers(d["con_factors"], 200, "con_factors")
        if set(pro) & set(con):
            raise check.fail("A factor cannot favour both sides", "pro_factors")
        treatment = []
        for t in check.sequence(d.get("treatment", ()), 0, 100, "treatment"):
            t = check.fields(t, ("type", "on", "by"), (), "treatment")
            treatment.append({"type": check.one_of(t["type"], ("overruled", "followed", "distinguished", "criticised"), "treatment.type"), "on": check.iso_date(t["on"], "treatment.on"), "by": check.text(t["by"], "treatment.by", 300)})
        return cls(check.identifier(d["case_id"], "case_id"), check.text(d["court"], "court", 300), None if d.get("level") is None else check.identifier(d["level"], "level"),
                   check.identifier(d["jurisdiction"], "jurisdiction"), check.iso_date(d["decided_on"], "decided_on"), check.one_of(d["outcome"], ("pro", "con"), "outcome"), tuple(pro), tuple(con),
                   check.text(d["holding"], "holding", 8000), tuple(check.identifiers(d.get("values", ()), 50, "values")), tuple(treatment),
                   None if d.get("binding") is None else check.boolean(d["binding"], "binding"))


def load_template(name: str) -> dict[str, Any]:
    """A template of this package through SLAI's shared YAML repository."""
    from src.utils.configuration import bind_config

    return bind_config(Path(__file__).resolve().parent / "templates" / name).load()


__all__ = ["AUTHORITY_KINDS", "Authority", "AuthorityVersion", "Condition", "ExceptionClause", "Fact", "HANDLING", "LegalContext", "LegalSettings", "NOT_ENACTED", "Norm", "OUTCOMES", "Precedent",
           "Priority", "RuntimeLimits", "SENSITIVE", "SETTINGS_SPEC", "load_template"]

"""Typed contract of the Negotiation subsystem.

Owns validated domain entities (issue domains, offers, acceptances, decisions, approval
references), the participant/mode/state vocabularies and the validated, immutable
configuration snapshot.  It reuses the communication envelope identifier grammar (through
``negotiation_helpers.identifier``) so every identifier is valid on the wire.

Numeric issues are explicitly discretised onto a finite grid, so every domain is finite and
every search can report whether it was exhaustive.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .utils.negotiation_errors import (
    NegotiationConfigurationError,
    NegotiationUtilityError,
    NegotiationValidationError,
)
from .utils.negotiation_helpers import (
    EPSILON,
    bounded_indices,
    decode_index,
    digest,
    fields,
    identifier,
    integer,
    normalize_value,
    number,
    same_value,
    sequence,
    terms_projection,
)


# --------------------------------------------------------------------------- vocabularies
class NegotiationMode(str, Enum):
    """``advisory`` is the default: evaluate and recommend only; nothing is sent or committed."""

    ADVISORY = "advisory"
    SIMULATION = "simulation"
    REPRESENTED_PARTY = "represented_party"
    NEUTRAL_MEDIATOR = "neutral_mediator"


class Role(str, Enum):
    PARTY = "party"
    MEDIATOR = "mediator"


class SessionStatus(str, Enum):
    OPEN = "open"
    AGREED = "agreed"          # every party accepted the exact current offer
    NO_DEAL = "no_deal"        # a valid outcome: a party rejected finally or the rounds ran out
    WITHDRAWN = "withdrawn"
    EXPIRED = "expired"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self is not SessionStatus.OPEN


class AgreementState(str, Enum):
    PROPOSED = "proposed"
    PARTY_ACCEPTED = "party_accepted"
    PENDING_APPROVAL = "pending_approval"
    AUTHORIZED = "authorized"
    COMMIT_UNKNOWN = "commit_unknown"    # delivery/outcome of a commitment could not be confirmed; reconcile first
    COMMITTED = "committed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    WITHDRAWN = "withdrawn"
    REVOKED = "revoked"


class DecisionKind(str, Enum):
    ACCEPT = "accept"
    COUNTER = "counter"
    REJECT = "reject"
    WITHDRAW = "withdraw"
    CLARIFY = "clarify"
    REVIEW = "review"


class EvidenceOrigin(str, Enum):
    """Where a preference value came from; only confirmed or elicited values may set hard limits."""

    CONFIRMED = "confirmed"
    ELICITED = "elicited"
    ESTIMATED = "estimated"


# --------------------------------------------------------------------------- configuration
class Section(Mapping):
    """Immutable mapping with attribute access for validated configuration sections."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_data", {k: Section(v) if isinstance(v, dict) else v for k, v in data.items()})

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("configuration is immutable")

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def as_dict(self) -> dict[str, Any]:
        return {k: v.as_dict() if isinstance(v, Section) else (list(v) if isinstance(v, tuple) else v) for k, v in self._data.items()}


_INF = float("inf")
_BIDDING = ("hardline", "linear", "boulware", "conceder", "time_dependent")
_ACCEPTANCE = ("ac_next", "ac_const", "ac_time", "ac_combi")
_RULES = ("equal_surplus", "proportional", "shapley")
_KINDS = ("request", "response", "event", "task", "transaction")

# leaf: ("int", lo, hi) | ("float", lo, hi) | ("bool",) | ("str", choices) | ("strs", choices, min, max)
SETTINGS_SPEC: dict[str, Any] = {
    "schema_version": ("int", 1, 1),
    "protocol": {
        "max_parties": ("int", 2, 16),
        "default_rounds": ("int", 1, 4096),
        "max_rounds": ("int", 1, 4096),
        "default_lifetime_seconds": ("int", 1, 604800),
        "max_lifetime_seconds": ("int", 1, 604800),
        "max_offer_ttl_seconds": ("int", 1, 604800),
        "max_message_bytes": ("int", 256, 1048576),
        "max_events_per_party_per_minute": ("int", 1, 100000),
        "idempotency_window": ("int", 8, 65536),
        "history_limit": ("int", 8, 4096),
        "max_conditions": ("int", 0, 32),
    },
    "sessions": {"max_active": ("int", 1, 4096), "max_tenant_active": ("int", 1, 4096)},
    "domain": {
        "max_issues": ("int", 1, 32),
        "max_values_per_issue": ("int", 2, 1024),
        "max_constraints": ("int", 0, 256),
    },
    "preferences": {
        "max_interactions": ("int", 0, 128),
        "max_elicitation_questions": ("int", 1, 16),
        "unconfirmed_blocks_acceptance": ("bool",),
    },
    "strategy": {
        "bidding": {
            "default": ("str", _BIDDING),
            "beta_linear": ("float", 1.0, 1.0),
            "beta_boulware": ("float", 0.01, 1.0),
            "beta_conceder": ("float", 1.0, 100.0),
            "beta_time_dependent": ("float", 0.01, 100.0),
            "tradeoff": ("bool",),
            "tradeoff_band": ("float", 0.0, 0.5),
            "max_candidates": ("int", 1, 1000000),
            "refinement_steps": ("int", 0, 1024),
        },
        "acceptance": {
            "default": ("str", _ACCEPTANCE),
            "respect_batna": ("bool",),
            "time_threshold": ("float", 0.0, 1.0),
            "constant_threshold": ("float", 0.0, 1.0),
        },
    },
    "opponent": {
        "window": ("int", 2, 256),
        "min_observations": ("int", 1, 256),
        "assumed_concession_rate": ("float", 0.0, 1.0),
        "likelihood_sigma": ("float", 0.01, 1.0),
        "probability_floor": ("float", 1e-300, 1e-3),
        "drift_threshold": ("float", 0.05, 1.0),
        "uniform_prior_mass": ("float", 0.0, 1.0),
        "dominant_weight": ("float", 0.05, 1.0),
        "value_smoothing": ("float", 1e-6, 100.0),
        "min_confidence": ("float", 0.0, 1.0),
        "max_hypotheses": ("int", 1, 64),
    },
    "bargaining": {
        "zero_gain_tolerance": ("float", 0.0, 1e-3),
        "max_candidates": ("int", 1, 1000000),
        "frontier_limit": ("int", 1, 4096),
    },
    "mediation": {
        "max_candidates": ("int", 1, 1000000),
        "max_package_iterations": ("int", 1, 64),
        "max_package_size": ("int", 1, 8),
        "require_consent": ("bool",),
    },
    "coalition": {
        "max_parties": ("int", 2, 16),
        "exact_limit": ("int", 2, 16),
        "max_nodes": ("int", 1, 50000000),
        "default_rule": ("str", _RULES),
    },
    "memory": {
        "session_ttl_seconds": ("int", 1, 31536000),
        "experience_ttl_seconds": ("int", 1, 31536000),
        "max_experience_records": ("int", 1, 100000),
        "classification": ("str", ("internal", "confidential", "restricted")),
        "owner": ("str", None),
        "session_purpose": ("str", None),
        "experience_purpose": ("str", None),
        "session_tag": ("str", None),
        "experience_tag": ("str", None),
    },
    "external": {
        "enabled": ("bool",),
        "require_governance_boundary": ("bool",),
        "offer_kind": ("str", _KINDS),
        "response_kind": ("str", _KINDS),
        "classification": ("str", ("internal", "confidential", "restricted")),
    },
    "agreement": {
        "approval_ttl_seconds": ("int", 1, 604800),
        "require_human_approval": ("bool",),
        "allow_delegated_mandate": ("bool",),
        "commit_operation": ("str", None),
    },
    "analysis": {"utility_bucket_width": ("float", 0.01, 1.0), "explanation_limit": ("int", 1, 64), "emit_learning_records": ("bool",)},
}


def _validate_tree(spec: Mapping[str, Any], raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise NegotiationConfigurationError("Configuration section must be a mapping", context={"section": path})
    unknown, missing = set(raw) - set(spec), set(spec) - set(raw)
    if unknown or missing:
        raise NegotiationConfigurationError(
            "Configuration keys are missing or unsupported",
            context={"section": path, "unknown": ",".join(sorted(map(str, unknown)))[:60], "missing": ",".join(sorted(missing))[:60]},
        )
    out: dict[str, Any] = {}
    for key, rule in spec.items():
        where = f"{path}.{key}" if path else key
        value = raw[key]
        if isinstance(rule, dict):
            out[key] = _validate_tree(rule, value, where)
            continue
        kind = rule[0]
        try:
            if kind == "int":
                out[key] = integer(value, int(rule[1]), int(rule[2]), where)
            elif kind == "float":
                out[key] = number(value, float(rule[1]), float(rule[2]), where)
            elif kind == "bool":
                if not isinstance(value, bool):
                    raise NegotiationValidationError("Expected a boolean", context={"field": where})
                out[key] = value
            elif kind == "str":
                if not isinstance(value, str) or not value or len(value) > 96 or (rule[1] is not None and value not in rule[1]):
                    raise NegotiationValidationError("Unsupported option", context={"field": where})
                out[key] = value
            else:  # pragma: no cover - specification error
                raise NegotiationConfigurationError("Unknown configuration rule", context={"field": where})
        except NegotiationValidationError as exc:
            raise NegotiationConfigurationError("Invalid configuration value", context={"section": where}, cause=exc) from exc
    return out


@dataclass(frozen=True)
class RuntimeLimits:
    """Effective runtime bounds supplied by the agent. They can only narrow domain settings."""

    max_candidates: int | None = None
    max_rounds: int | None = None
    max_sessions: int | None = None
    max_lifetime_seconds: int | None = None
    max_message_bytes: int | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in ("max_candidates", "max_rounds", "max_sessions", "max_lifetime_seconds", "max_message_bytes"):
            value = getattr(self, name)
            if value is not None:
                integer(value, 1, 10**9, name)
        if self.timeout_seconds is not None:
            number(self.timeout_seconds, 0.001, 86400.0, "timeout_seconds")


@dataclass(frozen=True)
class NegotiationSettings:
    """Validated, immutable configuration snapshot pinned by every session."""

    values: Section
    fingerprint: str
    limits: RuntimeLimits = field(default_factory=RuntimeLimits)

    def __getattr__(self, name: str) -> Any:
        values = self.__dict__.get("values")
        if values is None or name not in values:
            raise AttributeError(name)
        return values[name]

    @property
    def revision(self) -> str:
        return self.fingerprint[:16]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], limits: RuntimeLimits | None = None) -> "NegotiationSettings":
        data = dict(raw)
        data.pop("__config_path__", None)  # added by the shared loader; not part of the contract
        tree = _validate_tree(SETTINGS_SPEC, data, "")
        proto, strat, coal = tree["protocol"], tree["strategy"], tree["coalition"]
        problems = []
        if proto["default_rounds"] > proto["max_rounds"]:
            problems.append("default_rounds exceeds max_rounds")
        if proto["default_lifetime_seconds"] > proto["max_lifetime_seconds"]:
            problems.append("default_lifetime_seconds exceeds max_lifetime_seconds")
        if tree["opponent"]["min_observations"] > tree["opponent"]["window"]:
            problems.append("opponent.min_observations exceeds opponent.window")
        if coal["exact_limit"] > coal["max_parties"]:
            problems.append("coalition.exact_limit exceeds coalition.max_parties")
        if tree["sessions"]["max_tenant_active"] > tree["sessions"]["max_active"]:
            problems.append("sessions.max_tenant_active exceeds sessions.max_active")
        if strat["bidding"]["beta_boulware"] >= 1.0 or strat["bidding"]["beta_conceder"] <= 1.0:
            problems.append("boulware beta must be < 1 and conceder beta must be > 1")
        if tree["agreement"]["require_human_approval"] is not True:
            problems.append("agreement.require_human_approval cannot be disabled; a verified delegated mandate is the only substitute")
        if problems:
            raise NegotiationConfigurationError("Incompatible configuration", context={"problems": "; ".join(problems)[:80]})
        limits = limits or RuntimeLimits()
        tree = _narrow(tree, limits)
        return cls(Section(tree), digest({"config": tree}), limits)

    def narrowed(self, limits: RuntimeLimits) -> "NegotiationSettings":
        return NegotiationSettings.from_mapping(self.values.as_dict(), limits)


def _narrow(tree: dict[str, Any], limits: RuntimeLimits) -> dict[str, Any]:
    """Runtime bounds may only reduce a domain limit, never raise it."""
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in tree.items()}
    out["strategy"] = {k: dict(v) for k, v in tree["strategy"].items()}
    if limits.max_candidates is not None:
        for section, key in (("strategy", "bidding"), ("mediation", None), ("bargaining", None)):
            target = out[section][key] if key else out[section]
            target["max_candidates"] = min(target["max_candidates"], limits.max_candidates)
    proto = out["protocol"]
    if limits.max_rounds is not None:
        proto["max_rounds"] = min(proto["max_rounds"], limits.max_rounds)
        proto["default_rounds"] = min(proto["default_rounds"], proto["max_rounds"])
    if limits.max_lifetime_seconds is not None:
        proto["max_lifetime_seconds"] = min(proto["max_lifetime_seconds"], limits.max_lifetime_seconds)
        proto["default_lifetime_seconds"] = min(proto["default_lifetime_seconds"], proto["max_lifetime_seconds"])
    if limits.max_message_bytes is not None:
        proto["max_message_bytes"] = min(proto["max_message_bytes"], limits.max_message_bytes)
    if limits.max_sessions is not None:
        out["sessions"]["max_active"] = min(out["sessions"]["max_active"], limits.max_sessions)
        out["sessions"]["max_tenant_active"] = min(out["sessions"]["max_tenant_active"], out["sessions"]["max_active"])
    return out


# --------------------------------------------------------------------------- issue domains
@dataclass(frozen=True)
class Issue:
    name: str
    kind: str                       # "discrete" or "numeric"
    values: tuple[Any, ...]         # finite, canonical values (numeric issues: grid points)
    is_text: bool

    @property
    def size(self) -> int:
        return len(self.values)

    def index_of(self, value: Any) -> int:
        """Position of ``value`` in ``values``; raises when it is not an allowed value of this issue."""
        if isinstance(value, bool) or (self.is_text != isinstance(value, str)) or (not self.is_text and not isinstance(value, (int, float))):
            raise NegotiationValidationError("Value has the wrong type for its issue", context={"issue": self.name})
        for position, allowed in enumerate(self.values):
            if same_value(allowed, value):
                return position
        raise NegotiationValidationError("Value is outside the issue domain", context={"issue": self.name})


@dataclass(frozen=True)
class Constraint:
    cid: str
    kind: str                       # "forbidden" | "requires" | "linear_max"
    terms: Mapping[str, Any] = field(default_factory=dict)       # forbidden: terms; requires: "if" terms
    then: Mapping[str, Any] = field(default_factory=dict)
    coefficients: Mapping[str, float] = field(default_factory=dict)
    limit: float = 0.0

    def spec(self) -> dict[str, Any]:
        if self.kind == "forbidden":
            return {"kind": "forbidden", "terms": terms_projection(self.terms)}
        if self.kind == "requires":
            return {"kind": "requires", "if": terms_projection(self.terms), "then": terms_projection(self.then)}
        return {"kind": "linear_max", "coefficients": dict(sorted(self.coefficients.items())), "limit": self.limit}


@dataclass(frozen=True)
class IssueDomain:
    """Finite multi-issue domain with explicit feasibility constraints."""

    issues: tuple[Issue, ...]
    constraints: tuple[Constraint, ...] = ()

    # ---- construction
    @classmethod
    def parse(cls, raw: Any, settings: NegotiationSettings) -> "IssueDomain":
        fields(raw, ["issues"], ["constraints"], "domain")
        spec = raw["issues"]
        if not isinstance(spec, Mapping) or not 1 <= len(spec) <= settings.domain.max_issues:
            raise NegotiationValidationError("Invalid issue count", context={"maximum": settings.domain.max_issues})
        issues: list[Issue] = []
        for name, definition in spec.items():
            issues.append(cls._parse_issue(identifier(name, "issue"), definition, settings))
        by_name = {i.name: i for i in issues}
        constraints = tuple(
            cls._parse_constraint(f"c{n}", c, by_name)
            for n, c in enumerate(sequence(raw.get("constraints", []), 0, settings.domain.max_constraints, "constraints"))
        )
        return cls(tuple(issues), constraints)

    @staticmethod
    def _parse_issue(name: str, definition: Any, settings: NegotiationSettings) -> Issue:
        limit = settings.domain.max_values_per_issue
        if isinstance(definition, Mapping) and definition.get("type") == "numeric":
            fields(definition, ["type", "min", "max", "step"], (), name)
            low, high, step = (number(definition[k], -1e12, 1e12, name) for k in ("min", "max", "step"))
            if step <= 0 or high < low:
                raise NegotiationValidationError("Numeric issue needs step > 0 and max >= min", context={"issue": name})
            count = int(math.floor((high - low) / step + 1e-9)) + 1
            if not 2 <= count <= limit:
                raise NegotiationValidationError("Numeric grid must have between 2 and the configured maximum of points", context={"issue": name, "maximum": limit})
            return Issue(name, "numeric", tuple(normalize_value(low + k * step) for k in range(count)), False)
        if isinstance(definition, Mapping):
            fields(definition, ["type", "values"], (), name)
            if definition["type"] != "discrete":
                raise NegotiationValidationError("Unknown issue type", context={"issue": name})
            definition = definition["values"]
        values = sequence(definition, 2, limit, name)
        text = isinstance(values[0], str)
        if any(isinstance(v, bool) or isinstance(v, str) != text or not isinstance(v, (str, int, float)) for v in values):
            raise NegotiationValidationError("Issue values must be homogeneous strings or numbers", context={"issue": name})
        canonical = tuple(identifier(v, name) if text else normalize_value(number(v, -1e12, 1e12, name)) for v in values)
        if len({str(v) if text else float(v) for v in canonical}) != len(canonical):
            raise NegotiationValidationError("Duplicate issue value", context={"issue": name})
        return Issue(name, "discrete", canonical, text)

    @staticmethod
    def _parse_constraint(cid: str, raw: Any, by_name: Mapping[str, Issue]) -> Constraint:
        kind = raw.get("kind") if isinstance(raw, Mapping) else None
        if kind == "forbidden":
            fields(raw, ["kind", "terms"], (), cid)
            return Constraint(cid, kind, terms=_partial(by_name, raw["terms"]))
        if kind == "requires":
            fields(raw, ["kind", "if", "then"], (), cid)
            return Constraint(cid, kind, terms=_partial(by_name, raw["if"]), then=_partial(by_name, raw["then"]))
        if kind == "linear_max":
            fields(raw, ["kind", "coefficients", "limit"], (), cid)
            coeffs = raw["coefficients"]
            if not isinstance(coeffs, Mapping) or not coeffs or not set(coeffs) <= set(by_name) or any(by_name[k].is_text for k in coeffs):
                raise NegotiationUtilityError("linear_max needs coefficients over numeric issues", context={"constraint": cid})
            return Constraint(cid, kind, coefficients={k: number(v, -1e9, 1e9, cid) for k, v in coeffs.items()}, limit=number(raw["limit"], -1e15, 1e15, cid))
        raise NegotiationValidationError("Unknown constraint kind", context={"constraint": cid})

    # ---- structure
    @property
    def names(self) -> tuple[str, ...]:
        return tuple(i.name for i in self.issues)

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(i.size for i in self.issues)

    @property
    def size(self) -> int:
        total = 1
        for s in self.sizes:
            total *= s
        return total

    def issue(self, name: str) -> Issue:
        for i in self.issues:
            if i.name == name:
                return i
        raise NegotiationValidationError("Unknown issue", context={"issue": name})

    def spec(self) -> dict[str, Any]:
        """JSON-safe description; ``parse`` of this value yields an equivalent finite domain.

        Numeric issues are serialised as their explicit grid, so a restored domain is identical in
        values, order and constraints (only the ``numeric`` label is not preserved).
        """
        return {
            "issues": {i.name: {"type": "discrete", "values": list(i.values)} for i in self.issues},
            "constraints": [c.spec() for c in self.constraints],
        }

    @property
    def fingerprint(self) -> str:
        return digest(self.spec())

    # ---- terms
    def terms(self, raw: Any, *, partial: bool = False) -> dict[str, Any]:
        """Validate and canonicalise an offer; unknown issues, wrong types and foreign values are rejected."""
        if not isinstance(raw, Mapping) or not raw or not all(isinstance(k, str) for k in raw) or not set(raw) <= set(self.names):
            raise NegotiationValidationError("Unknown or missing issue in terms")
        if not partial and set(raw) != set(self.names):
            raise NegotiationValidationError("Offer must assign every issue")
        return {name: self.issue(name).values[self.issue(name).index_of(value)] for name, value in sorted(raw.items())}

    def violations(self, terms: Mapping[str, Any]) -> list[str]:
        """Ids of violated constraints. Partial terms are checked conservatively: only provable violations count."""
        bad: list[str] = []
        for c in self.constraints:
            if c.kind == "forbidden":
                if c.terms and all(k in terms and same_value(terms[k], v) for k, v in c.terms.items()):
                    bad.append(c.cid)
            elif c.kind == "requires":
                if all(k in terms and same_value(terms[k], v) for k, v in c.terms.items()) and any(
                    k in terms and not same_value(terms[k], v) for k, v in c.then.items()
                ):
                    bad.append(c.cid)
            else:
                total = 0.0
                for name, coef in c.coefficients.items():
                    if name in terms:
                        total += coef * float(terms[name])
                    else:  # unknown issue: use the most favourable value for the constraint (proof of violation only)
                        vals = [coef * float(v) for v in self.issue(name).values]
                        total += min(vals)
                if total > c.limit + EPSILON:
                    bad.append(c.cid)
        return bad

    def is_feasible(self, terms: Mapping[str, Any]) -> bool:
        return not self.violations(terms)

    def decode(self, index: int) -> dict[str, Any]:
        positions = decode_index(index, self.sizes)
        return {i.name: i.values[p] for i, p in zip(self.issues, positions)}

    def bounded_candidates(self, cap: int, seed: int) -> tuple[list[dict[str, Any]], int, bool]:
        """Feasible complete offers from a bounded scan: ``(offers, indices_checked, exhaustive)``."""
        total = self.size
        found: list[dict[str, Any]] = []
        checked = 0
        for index in bounded_indices(total, cap, seed):
            checked += 1
            terms = self.decode(index)
            if self.is_feasible(terms):
                found.append(terms)
        return found, checked, total <= cap


def _partial(by_name: Mapping[str, Issue], raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or not raw or not set(raw) <= set(by_name):
        raise NegotiationValidationError("Constraint terms reference unknown issues")
    return {k: by_name[k].values[by_name[k].index_of(v)] for k, v in sorted(raw.items())}


# --------------------------------------------------------------------------- offers and agreements
@dataclass(frozen=True)
class Offer:
    """One versioned proposal. Terms may be partial; ``outstanding`` lists the unresolved issues."""

    offer_id: str
    session_id: str
    version: int
    proposer: str
    recipients: tuple[str, ...]
    terms: Mapping[str, Any]
    conditions: tuple[str, ...]
    outstanding: tuple[str, ...]
    expires_at: float | None = None
    idempotency_key: str | None = None
    correlation_id: str | None = None

    @property
    def complete(self) -> bool:
        return not self.outstanding

    @property
    def binding(self) -> dict[str, Any]:
        """Everything an acceptance must reproduce exactly."""
        return {
            "offer_id": self.offer_id,
            "session_id": self.session_id,
            "version": self.version,
            "proposer": self.proposer,
            "recipients": sorted(self.recipients),
            "terms": terms_projection(self.terms),
            "conditions": sorted(self.conditions),
            "expires_at": self.expires_at,
        }

    @property
    def digest(self) -> str:
        return digest(self.binding)

    def projection(self) -> dict[str, Any]:
        return {**self.binding, "outstanding": list(self.outstanding), "digest": self.digest}


@dataclass(frozen=True)
class AcceptanceRecord:
    """A party's acceptance of one exact offer. ``identity_ref`` is bound by the host, never by the caller."""

    party: str
    offer_id: str
    offer_version: int
    offer_digest: str
    accepted_at: float
    identity_ref: str | None = None


@dataclass(frozen=True)
class ApprovalRef:
    """Reference to a Governance approval bound to one exact agreement revision."""

    approval_id: str
    agreement_id: str
    agreement_revision: int
    binding_digest: str
    requested_at: float
    expires_at: float


@dataclass(frozen=True)
class StrategyDecision:
    """A recommendation. It is never a party acceptance and never an authorised commitment."""

    kind: DecisionKind
    reason_codes: tuple[str, ...]
    terms: Mapping[str, Any] | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def projection(self) -> dict[str, Any]:
        return {
            "decision": self.kind.value,
            "reason_codes": list(self.reason_codes),
            "terms": dict(self.terms) if self.terms is not None else None,
            "diagnostics": dict(self.diagnostics),
            "recommendation_only": True,
            "binding": False,
        }


__all__ = [
    "AcceptanceRecord", "AgreementState", "ApprovalRef", "Constraint", "DecisionKind", "EvidenceOrigin", "Issue",
    "IssueDomain", "NegotiationMode", "NegotiationSettings", "Offer", "Role", "RuntimeLimits", "SETTINGS_SPEC",
    "Section", "SessionStatus", "StrategyDecision",
]

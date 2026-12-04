"""Typed contract of the Experimentation subsystem.

Owns the vocabularies (lifecycle statuses and the legal transitions between them, evidence kinds, outcome types,
hypothesis types, decisions), the validated immutable settings snapshot with runtime narrowing, and the typed
protocol entities: hypothesis, estimand, endpoint, design, analysis plan, stopping rule, budget and environment.
Parsing and semantic validation of a *whole* protocol belongs to ``experimentation_protocol``; this module only
defines the shapes and the configuration contract.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .utils.experimentation_errors import ExperimentationConfigurationError, ExperimentationValidationError
from .utils.experimentation_helpers import digest, integer, number


# --------------------------------------------------------------------------- vocabularies
class ExperimentStatus(str, Enum):
    """``draft -> preregistered -> ready -> running -> completed/stopped/failed/cancelled -> analyzed -> archived``."""

    DRAFT = "draft"
    PREREGISTERED = "preregistered"
    READY = "ready"                    # approved where required, run created
    RUNNING = "running"
    COMPLETED = "completed"
    STOPPED = "stopped"                # stopped by the prespecified stopping rule or by a budget hard stop
    FAILED = "failed"
    CANCELLED = "cancelled"
    ANALYZED = "analyzed"
    ARCHIVED = "archived"

    @property
    def terminal_data(self) -> bool:
        """The run has ended: no further observations will be collected for it."""
        return self in {ExperimentStatus.COMPLETED, ExperimentStatus.STOPPED, ExperimentStatus.FAILED,
                        ExperimentStatus.CANCELLED, ExperimentStatus.ANALYZED, ExperimentStatus.ARCHIVED}


_S = ExperimentStatus
#: Legal transitions. ``analyzed -> running`` (a further run) and ``analyzed -> ready`` allow replication; there is no way
#: back to ``draft`` or ``preregistered`` once a protocol has been frozen except by an amendment (new revision).
TRANSITIONS: Mapping[ExperimentStatus, frozenset[ExperimentStatus]] = {
    _S.DRAFT: frozenset({_S.PREREGISTERED, _S.ARCHIVED}),
    _S.PREREGISTERED: frozenset({_S.READY, _S.PREREGISTERED, _S.CANCELLED, _S.ARCHIVED}),
    _S.READY: frozenset({_S.RUNNING, _S.PREREGISTERED, _S.READY, _S.COMPLETED, _S.CANCELLED, _S.ARCHIVED}),
    _S.RUNNING: frozenset({_S.COMPLETED, _S.STOPPED, _S.FAILED, _S.CANCELLED}),
    _S.COMPLETED: frozenset({_S.ANALYZED, _S.READY, _S.ARCHIVED}),
    _S.STOPPED: frozenset({_S.ANALYZED, _S.READY, _S.ARCHIVED}),
    _S.FAILED: frozenset({_S.ANALYZED, _S.READY, _S.ARCHIVED}),
    _S.CANCELLED: frozenset({_S.ANALYZED, _S.ARCHIVED}),
    _S.ANALYZED: frozenset({_S.ANALYZED, _S.READY, _S.ARCHIVED}),
    _S.ARCHIVED: frozenset(),
}


class RunStatus(str, Enum):
    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {RunStatus.COMPLETED, RunStatus.STOPPED, RunStatus.FAILED, RunStatus.CANCELLED}


class EvidenceKind(str, Enum):
    """Evidence provenance classes. They are never mixed in one analysis and never relabelled."""

    REAL_RANDOMIZED = "real_randomized"      # randomized assignment executed on a real system or process
    SIMULATED = "simulated"                  # simulation output: never evidence of real-world causation
    OFFLINE_REPLAY = "offline_replay"        # replay of logged data under a declared policy
    OBSERVATIONAL = "observational"          # no randomization by this subsystem
    IMPORTED = "imported"                    # verified import with source lineage


class AnalysisMode(str, Enum):
    CONFIRMATORY = "confirmatory"
    EXPLORATORY = "exploratory"


class OutcomeType(str, Enum):
    CONTINUOUS = "continuous"
    BINARY = "binary"


class HypothesisType(str, Enum):
    SUPERIORITY = "superiority"              # H1: oriented effect > smallest meaningful effect (>= 0)
    NON_INFERIORITY = "non_inferiority"      # H1: oriented effect > -margin
    EQUIVALENCE = "equivalence"              # H1: |effect| < margin (two one-sided tests)
    TWO_SIDED = "two_sided"                  # H1: effect != 0


class Decision(str, Enum):
    """Typed scientific outcomes. ``accept the null`` is deliberately absent."""

    SUPPORTED = "supported"                                  # significant and the interval clears the practical threshold
    SIGNIFICANT_PRACTICALLY_UNCERTAIN = "significant_practically_uncertain"
    EVIDENCE_AGAINST_MEANINGFUL_EFFECT = "evidence_against_meaningful_effect"  # interval excludes the smallest meaningful effect
    NON_INFERIOR = "non_inferior"
    EQUIVALENT = "equivalent"
    INCONCLUSIVE = "inconclusive"
    INVALID = "invalid"                                      # validity findings prevent a trustworthy conclusion
    UNSUPPORTED = "unsupported"                              # design/method/assumption not supported


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    MAJOR = "major"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ("info", "warning", "major", "critical").index(self.value)


class RiskClass(str, Enum):
    """Where effects land. Only ``offline_sandbox`` may run without an independent, protocol-bound approval."""

    OFFLINE_SANDBOX = "offline_sandbox"
    LIVE_SYSTEM = "live_system"
    HUMAN_SUBJECTS = "human_subjects"
    PHYSICAL = "physical"
    SENSITIVE_DATA = "sensitive_data"


# --------------------------------------------------------------------------- configuration contract
class Section:
    """Read-only attribute access over a validated nested mapping."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_data", dict(data))

    def __getattr__(self, name: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if name not in data:
            raise AttributeError(name)
        value = data[name]
        return Section(value) if isinstance(value, dict) else value

    def __setattr__(self, name: str, value: Any) -> None:  # pragma: no cover - immutability guard
        raise AttributeError("Section is read-only")

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def as_dict(self) -> dict[str, Any]:
        return {k: (Section(v).as_dict() if isinstance(v, dict) else (list(v) if isinstance(v, (list, tuple)) else v)) for k, v in self._data.items()}


_I, _F, _B, _S_ = "int", "float", "bool", "str"
SETTINGS_SPEC: dict[str, Any] = {
    "schema_version": ("int", 1, 1),
    "protocol": {
        "max_text_chars": (_I, 64, 100_000), "max_arms": (_I, 2, 16), "max_endpoints": (_I, 1, 64),
        "max_units": (_I, 2, 10_000_000), "max_revisions": (_I, 1, 1000), "max_message_bytes": (_I, 1024, 268_435_456),
        "max_artifacts": (_I, 1, 1024),
    },
    "designs": {
        "supported": ("list", ("two_arm", "paired", "blocked", "cluster", "factorial")),
        "max_factors": (_I, 2, 8), "max_factorial_cells": (_I, 4, 512), "max_strata": (_I, 1, 10_000),
        "max_block_size": (_I, 2, 1024),
        "assignment_algorithms": ("list", ("hash_simple", "permuted_block", "stratified_permuted_block")),
        "min_replicates_per_cell": (_I, 2, 100),
    },
    "methods": {
        "supported": ("list", ("welch_t", "paired_t", "blocked_paired_t", "cluster_mean_t", "two_proportion_newcombe", "mcnemar_exact", "factorial_ols")),
        "min_units_per_arm": (_I, 2, 1000), "min_pairs": (_I, 2, 1000), "min_clusters_per_arm": (_I, 2, 1000),
        "paired_binary_min_pairs": (_I, 2, 100_000), "max_confidence_level": (_F, 0.9, 0.99999), "min_confidence_level": (_F, 0.5, 0.9),
    },
    "defaults": {
        "alpha": (_F, 1e-9, 0.5), "power": (_F, 0.5, 0.9999), "confidence_level": (_F, 0.5, 0.99999),
        "multiplicity": (_S_, ("holm", "bonferroni", "benjamini_hochberg")),
        "alpha_min": (_F, 1e-12, 0.1), "alpha_max": (_F, 1e-6, 0.5), "power_min": (_F, 0.1, 0.99), "power_max": (_F, 0.5, 0.99999),
        "multiplicity_methods": ("list", ("holm", "bonferroni", "benjamini_hochberg")),
    },
    "power": {"max_n_per_arm": (_I, 10, 1_000_000_000), "min_effect_ratio": (_F, 1e-15, 1.0), "sensitivity_max_points": (_I, 2, 200), "icc_max": (_F, 0.01, 0.9999)},
    "sequential": {
        "supported": ("list", ("sprt_bernoulli", "sprt_normal_known_variance", "confidence_sequence_bounded")),
        "alpha_min": (_F, 1e-9, 0.1), "alpha_max": (_F, 1e-6, 0.5), "beta_min": (_F, 1e-9, 0.1), "beta_max": (_F, 1e-6, 0.5),
        "max_samples_cap": (_I, 10, 100_000_000), "min_samples_before_decision": (_I, 1, 1_000_000), "max_rho_ratio": (_F, 1.0, 1e6),
    },
    "information_gain": {
        "max_candidates": (_I, 2, 24), "max_prior_scenarios": (_I, 1, 64), "max_sample_size": (_I, 1, 1_000_000_000),
        "max_selected": (_I, 1, 24), "epsilon": (_F, 1e-18, 1e-3),
    },
    "validity": {
        "srm_alpha": (_F, 1e-9, 0.1), "smd_imbalance_threshold": (_F, 0.001, 2.0), "missing_warning_fraction": (_F, 0.0, 1.0),
        "missing_major_fraction": (_F, 0.0, 1.0), "differential_attrition_threshold": (_F, 0.001, 1.0), "drift_alpha": (_F, 1e-9, 0.2),
        "drift_min_points": (_I, 3, 1_000_000), "duplicate_unit_policies": ("list", ("reject", "aggregate_mean")),
        "non_compliance_warning_fraction": (_F, 0.0, 1.0),
    },
    "evidence": {"max_report_bytes": (_I, 1024, 268_435_456), "require_provenance": (_B,), "numeric_tolerance": (_F, 0.0, 1e-3)},
    "runs": {
        "max_runs": (_I, 1, 1000), "max_concurrency": (_I, 1, 64), "max_active_runs": (_I, 1, 16),
        "unit_timeout_seconds": (_F, 0.001, 86400.0), "run_timeout_seconds": (_F, 0.001, 604800.0), "max_retries": (_I, 0, 5),
        "max_cost": (_F, 0.0, 1e12), "max_compute_seconds": (_F, 0.0, 1e9),
    },
    "sessions": {
        "max_active": (_I, 1, 100_000), "max_tenant_active": (_I, 1, 100_000), "max_lifetime_seconds": (_I, 60, 31_536_000),
        "idempotency_window": (_I, 1, 100_000), "history_limit": (_I, 8, 100_000),
    },
    "memory": {
        "owner": (_S_, None), "classification": (_S_, ("internal", "confidential", "restricted")), "session_tag": (_S_, None),
        "session_purpose": (_S_, None), "observation_tag": (_S_, None), "observation_purpose": (_S_, None),
        "evidence_tag": (_S_, None), "evidence_purpose": (_S_, None), "session_ttl_seconds": (_I, 60, 315_360_000),
        "observation_ttl_seconds": (_I, 60, 315_360_000), "evidence_ttl_seconds": (_I, 60, 315_360_000),
        "max_evidence_records": (_I, 1, 1_000_000),
    },
}


def _validate_tree(spec: Mapping[str, Any], raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ExperimentationConfigurationError("Configuration section must be a mapping", context={"section": path})
    unknown, missing = set(raw) - set(spec), set(spec) - set(raw)
    if unknown or missing:
        raise ExperimentationConfigurationError(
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
                    raise ExperimentationValidationError("Expected a boolean", context={"field": where})
                out[key] = value
            elif kind == "str":
                if not isinstance(value, str) or not value or len(value) > 96 or (rule[1] is not None and value not in rule[1]):
                    raise ExperimentationValidationError("Unsupported option", context={"field": where})
                out[key] = value
            elif kind == "list":
                if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or not value or len(set(value)) != len(value) or not set(value) <= set(rule[1]):
                    raise ExperimentationValidationError("List must be a non-empty subset of the supported identifiers", context={"field": where})
                out[key] = list(value)
            else:  # pragma: no cover - specification error
                raise ExperimentationConfigurationError("Unknown configuration rule", context={"field": where})
        except ExperimentationValidationError as exc:
            raise ExperimentationConfigurationError("Invalid configuration value", context={"section": where}, cause=exc) from exc
    return out


@dataclass(frozen=True)
class RuntimeLimits:
    """Effective runtime bounds supplied by the agent. They can only narrow scientific settings, never widen them."""

    max_units: int | None = None
    max_runs: int | None = None
    max_concurrency: int | None = None
    max_sessions: int | None = None
    max_lifetime_seconds: int | None = None
    max_message_bytes: int | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in ("max_units", "max_runs", "max_concurrency", "max_sessions", "max_lifetime_seconds", "max_message_bytes"):
            value = getattr(self, name)
            if value is not None:
                integer(value, 1, 10**9, name)
        if self.timeout_seconds is not None:
            number(self.timeout_seconds, 0.001, 86400.0, "timeout_seconds")


@dataclass(frozen=True)
class ExperimentationSettings:
    """Validated, immutable configuration snapshot pinned by every experiment."""

    values: Section
    fingerprint: str
    limits: RuntimeLimits = field(default_factory=RuntimeLimits)

    def __getattr__(self, name: str) -> Any:
        values = self.__dict__.get("values")
        if values is None or name not in values:
            raise AttributeError(name)
        return getattr(values, name)

    @property
    def revision(self) -> str:
        return self.fingerprint[:16]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], limits: RuntimeLimits | None = None) -> "ExperimentationSettings":
        data = dict(raw)
        data.pop("__config_path__", None)  # added by the shared loader; not part of the contract
        tree = _validate_tree(SETTINGS_SPEC, data, "")
        problems = []
        d, v, s, runs, sess = tree["defaults"], tree["validity"], tree["sequential"], tree["runs"], tree["sessions"]
        if not d["alpha_min"] <= d["alpha"] <= d["alpha_max"]:
            problems.append("defaults.alpha outside [alpha_min, alpha_max]")
        if not d["power_min"] <= d["power"] <= d["power_max"]:
            problems.append("defaults.power outside [power_min, power_max]")
        if d["multiplicity"] not in d["multiplicity_methods"]:
            problems.append("defaults.multiplicity is not an enabled multiplicity method")
        if tree["methods"]["min_confidence_level"] > d["confidence_level"] or d["confidence_level"] > tree["methods"]["max_confidence_level"]:
            problems.append("defaults.confidence_level outside the supported range")
        if v["missing_warning_fraction"] > v["missing_major_fraction"]:
            problems.append("validity.missing_warning_fraction exceeds missing_major_fraction")
        if s["alpha_min"] > s["alpha_max"] or s["beta_min"] > s["beta_max"]:
            problems.append("sequential alpha/beta ranges are inverted")
        if tree["designs"]["max_factorial_cells"] < 2 ** tree["designs"]["max_factors"] and tree["designs"]["max_factors"] > 2:
            problems.append("designs.max_factorial_cells is smaller than 2^max_factors (fractions must be requested explicitly)")
        if sess["max_tenant_active"] > sess["max_active"]:
            problems.append("sessions.max_tenant_active exceeds sessions.max_active")
        if runs["unit_timeout_seconds"] > runs["run_timeout_seconds"]:
            problems.append("runs.unit_timeout_seconds exceeds runs.run_timeout_seconds")
        if problems:
            raise ExperimentationConfigurationError("Incompatible configuration", context={"problems": "; ".join(problems)[:80]})
        limits = limits or RuntimeLimits()
        tree = _narrow(tree, limits)
        return cls(Section(tree), digest({"config": tree}), limits)

    def narrowed(self, limits: RuntimeLimits) -> "ExperimentationSettings":
        return ExperimentationSettings.from_mapping(self.values.as_dict(), limits)


def _narrow(tree: dict[str, Any], limits: RuntimeLimits) -> dict[str, Any]:
    """Runtime bounds may only reduce a scientific limit, never raise it."""
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in tree.items()}
    if limits.max_units is not None:
        out["protocol"]["max_units"] = min(out["protocol"]["max_units"], limits.max_units)
    if limits.max_message_bytes is not None:
        out["protocol"]["max_message_bytes"] = min(out["protocol"]["max_message_bytes"], limits.max_message_bytes)
    if limits.max_runs is not None:
        out["runs"]["max_runs"] = min(out["runs"]["max_runs"], limits.max_runs)
    if limits.max_concurrency is not None:
        out["runs"]["max_concurrency"] = min(out["runs"]["max_concurrency"], limits.max_concurrency)
    if limits.timeout_seconds is not None:
        out["runs"]["unit_timeout_seconds"] = min(out["runs"]["unit_timeout_seconds"], limits.timeout_seconds)
        out["runs"]["run_timeout_seconds"] = max(out["runs"]["unit_timeout_seconds"], min(out["runs"]["run_timeout_seconds"], limits.timeout_seconds))
    if limits.max_lifetime_seconds is not None:
        out["sessions"]["max_lifetime_seconds"] = min(out["sessions"]["max_lifetime_seconds"], limits.max_lifetime_seconds)
    if limits.max_sessions is not None:
        out["sessions"]["max_active"] = min(out["sessions"]["max_active"], limits.max_sessions)
        out["sessions"]["max_tenant_active"] = min(out["sessions"]["max_tenant_active"], out["sessions"]["max_active"])
    return out


# --------------------------------------------------------------------------- protocol entities
@dataclass(frozen=True)
class Endpoint:
    name: str
    type: OutcomeType
    unit: str
    direction: str                    # "greater" (higher is better), "less" (lower is better) or "two_sided"
    role: str = "primary"             # "primary" | "secondary"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type.value, "unit": self.unit, "direction": self.direction, "role": self.role}


@dataclass(frozen=True)
class Estimand:
    """Population-level quantity the experiment targets (Rubin 1974: a contrast of potential outcomes)."""

    summary: str                      # "mean" | "proportion"
    contrast: str                     # always treatment minus comparator
    scope: str                        # "ITT" | "per_protocol" | "CACE"
    population: str
    unit: str                         # experimental unit (the independent replicate)
    treatment: str
    comparator: str
    endpoint: str

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Hypothesis:
    question: str
    null: str
    alternative: str
    kind: HypothesisType
    mode: AnalysisMode
    estimand: Estimand
    direction: str
    smallest_effect: float            # smallest meaningful effect / equivalence or non-inferiority margin (>= 0), endpoint unit
    smallest_effect_unit: str
    falsification_criterion: str
    assumptions: tuple[str, ...]
    competing_explanations: tuple[str, ...]
    intervention: str
    comparator: str

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        out.update(kind=self.kind.value, mode=self.mode.value, estimand=self.estimand.to_dict(),
                   assumptions=list(self.assumptions), competing_explanations=list(self.competing_explanations))
        return out


@dataclass(frozen=True)
class Budget:
    """Hard limits. ``None`` means *not budgeted in this dimension*; it never means free."""

    max_units: int | None = None
    max_runs: int | None = None
    max_seconds: float | None = None
    max_cost: float | None = None
    max_compute_seconds: float | None = None
    max_concurrency: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Environment:
    kind: EvidenceKind
    risk_class: RiskClass
    runner_id: str | None             # identifier of a trusted runner registered by the composition root; never code
    code_version: str
    data_version: str
    model_version: str
    config_hash: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        out.update(kind=self.kind.value, risk_class=self.risk_class.value)
        return out


__all__ = [
    "AnalysisMode", "Budget", "Decision", "Endpoint", "Environment", "Estimand", "EvidenceKind", "ExperimentStatus",
    "ExperimentationSettings", "Hypothesis", "HypothesisType", "OutcomeType", "RiskClass", "RunStatus", "RuntimeLimits",
    "SETTINGS_SPEC", "Section", "Severity", "TRANSITIONS",
]

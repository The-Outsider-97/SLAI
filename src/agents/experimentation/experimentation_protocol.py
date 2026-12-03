"""Protocol (preregistration) parsing, validation, canonical digests and amendments.

A protocol is the complete, machine-checkable statement of a study made *before* outcomes are seen: hypothesis,
estimand, endpoints, design, assignment algorithm and seed, analysis plan, multiplicity family, stopping rule, sample
size basis, budget and execution environment.  Its canonical SHA-256 digest binds approvals, run manifests, analyses and
reports to exactly these terms, and also pins the validated settings revision so a configuration reload cannot silently
change the semantics of a registered study.

Confirmatory protocols may not rely on defaults: alpha, confidence level, method, multiplicity, stopping rule and sample
size basis must be declared.  Exploratory protocols may use defaults, which are listed in ``defaulted_fields`` and are
never presented as scientific justification.

Amendments create a new immutable revision.  An amendment made after outcome data were seen voids the confirmatory
status of the amended terms (``post_outcome_amendment``); it is recorded, never hidden.
"""
from __future__ import annotations

__version__ = "2.5.0"

import copy

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .experimentation_analysis import _METHODS_BY_STRUCTURE, Analyzer
from .experimentation_types import (
    AnalysisMode, Budget, Endpoint, Environment, EvidenceKind, ExperimentationSettings, Hypothesis, OutcomeType, RiskClass,
)
from .modules.experimental_design import DesignEngine, DesignSpec
from .modules.hypothesis_engine import HypothesisEngine
from .modules.sequential_testing import SequentialTester
from .utils.experimentation_errors import InvalidProtocolError, UnsupportedDesignError
from .utils.experimentation_helpers import digest, fields, identifier, integer, json_safe, number, one_of, sequence, text

SCHEMA = "slai.experimentation.protocol.v1"
_TOP_REQUIRED = ("title", "hypothesis", "endpoints", "design", "assignment")
_TOP_OPTIONAL = ("mode", "analysis", "stopping", "sample_size", "budget", "environment", "covariates", "causal", "notes", "defaulted_fields", "settings_revision", "schema")
#: Fields whose change after outcomes were observed voids a confirmatory claim.
_CONFIRMATORY_TERMS = ("hypothesis", "endpoints", "design", "assignment", "analysis", "stopping", "sample_size")
_SAMPLE_BASES = ("power_analysis", "precision", "resource_constraint", "sequential_maximum", "replication_of_prior")


@dataclass(frozen=True)
class ParsedProtocol:
    canonical: dict[str, Any]
    digest: str
    mode: AnalysisMode
    hypothesis: Hypothesis
    endpoints: Mapping[str, Endpoint]
    design: DesignSpec
    stopping: Mapping[str, Any]
    budget: Budget
    environment: Environment
    defaulted_fields: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    requires_approval: bool = True
    unit_target: int | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return json_safe({"digest": self.digest, "mode": self.mode.value, "design": self.design.to_dict(), "hypothesis": self.hypothesis.to_dict(),
                          "endpoints": [e.to_dict() for e in self.endpoints.values()], "stopping": dict(self.stopping), "budget": self.budget.to_dict(),
                          "environment": self.environment.to_dict(), "defaulted_fields": list(self.defaulted_fields), "warnings": list(self.warnings),
                          "requires_approval": self.requires_approval})


class ProtocolManager:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings
        self._hyp = HypothesisEngine(settings)
        self._designs = DesignEngine(settings)
        self._seq = SequentialTester(settings)
        self._analyzer = Analyzer(settings)

    # ------------------------------------------------------------------ parsing
    def parse(self, raw: Any) -> ParsedProtocol:
        data = fields(raw, _TOP_REQUIRED, _TOP_OPTIONAL, "protocol")
        s = self._s
        if data.get("schema", SCHEMA) != SCHEMA:
            raise InvalidProtocolError("Unsupported protocol schema")
        if "settings_revision" in data and data["settings_revision"] != s.revision:
            raise InvalidProtocolError("Protocol was registered under a different configuration revision; re-register it as a new revision")
        mode = AnalysisMode(one_of(data.get("mode", "confirmatory"), [m.value for m in AnalysisMode], "protocol.mode"))
        confirmatory = mode is AnalysisMode.CONFIRMATORY
        defaulted: set[str] = set(sequence(data.get("defaulted_fields", []), 0, 64, "defaulted_fields"))
        warnings: list[str] = []
        title = text(data["title"], "protocol.title", 200)
        endpoints = self._endpoints(data["endpoints"])
        hypothesis = self._hyp.parse(data["hypothesis"], endpoints, mode)
        design = self._designs.parse(data["design"])
        primary = endpoints[hypothesis.estimand.endpoint]
        # -------------------------------------------------- assignment
        a = fields(data["assignment"], ["algorithm", "seed"], ["block_size"], "assignment")
        one_of(a["algorithm"], s.designs.assignment_algorithms, "assignment.algorithm")
        integer(a["seed"], 0, 2 ** 63 - 1, "assignment.seed")
        # -------------------------------------------------- analysis
        analysis_in = fields(data.get("analysis", {}), [], ["method", "alpha", "confidence_level", "multiplicity", "duplicate_unit_policy"], "analysis")
        missing = [k for k in ("method", "alpha", "confidence_level", "multiplicity") if k not in analysis_in]
        if confirmatory and missing:
            raise InvalidProtocolError("A confirmatory protocol must declare its analysis plan and may not rely on defaults", context={"missing": ",".join(missing)})
        d = s.defaults
        analysis = {
            "method": analysis_in.get("method", "auto"),
            "alpha": number(analysis_in.get("alpha", d.alpha), d.alpha_min, d.alpha_max, "analysis.alpha"),
            "confidence_level": number(analysis_in.get("confidence_level", d.confidence_level), s.methods.min_confidence_level, s.methods.max_confidence_level, "analysis.confidence_level"),
            "duplicate_unit_policy": one_of(analysis_in.get("duplicate_unit_policy", "reject"), s.validity.duplicate_unit_policies, "analysis.duplicate_unit_policy"),
        }
        for k in missing:
            defaulted.add(f"analysis.{k}")
        method = self._analyzer.select_method(design.kind if design.kind != "factorial" else "factorial", primary.type.value, analysis["method"])
        analysis["method"] = method
        mult_in = fields(analysis_in.get("multiplicity", {"method": d.multiplicity}), [], ["family", "method", "error_control", "dependence_assumption"], "analysis.multiplicity")
        family = [text(x, "multiplicity.family", 96) for x in sequence(mult_in.get("family", [primary.name]), 1, s.protocol.max_endpoints, "multiplicity.family")]
        if len(set(family)) != len(family) or primary.name not in family or any(f not in endpoints for f in family):
            raise InvalidProtocolError("The multiplicity family must list distinct declared endpoints and include the primary endpoint")
        m_method = one_of(mult_in.get("method", d.multiplicity), d.multiplicity_methods, "multiplicity.method")
        control = one_of(mult_in.get("error_control", "fdr" if m_method == "benjamini_hochberg" else "fwer"), ("fwer", "fdr"), "multiplicity.error_control")
        dependence = one_of(mult_in.get("dependence_assumption", "none"), ("none", "independent", "positive_dependence"), "multiplicity.dependence_assumption")
        if m_method == "benjamini_hochberg" and not (control == "fdr" and dependence in ("independent", "positive_dependence")):
            raise InvalidProtocolError("Benjamini-Hochberg needs a declared FDR objective and an independence or positive-dependence assumption")
        if m_method in ("holm", "bonferroni") and control != "fwer":
            raise InvalidProtocolError("Holm and Bonferroni control the familywise error rate, not the FDR")
        if design.kind == "factorial" and len(family) > 1:
            raise UnsupportedDesignError("Multi-endpoint families on a factorial design are not validated")
        if design.kind == "factorial" and design.factorial is not None and hypothesis.intervention not in {n for n, _ in design.factorial.factors}:
            raise InvalidProtocolError("For a factorial design the hypothesis intervention must name a factor")
        analysis["multiplicity"] = {"family": family, "method": m_method, "error_control": control, "dependence_assumption": dependence}
        if "multiplicity" in missing:
            defaulted.add("analysis.multiplicity")
        # -------------------------------------------------- stopping
        if "stopping" not in data:
            if confirmatory:
                raise InvalidProtocolError("A confirmatory protocol must declare its stopping rule (use fixed_horizon explicitly)")
            defaulted.add("stopping")
        stopping = self._seq.parse(data.get("stopping", {"kind": "fixed_horizon"}))
        if stopping["kind"] != "fixed_horizon":
            if design.kind != "paired":
                raise UnsupportedDesignError("Sequential monitoring is validated only for paired designs (a stream of within-unit differences)")
            if stopping["kind"] == "sprt_bernoulli" and primary.type is not OutcomeType.BINARY:
                raise InvalidProtocolError("sprt_bernoulli needs a binary primary endpoint")
            if len(family) > 1:
                raise UnsupportedDesignError("Sequential monitoring of several endpoints is not validated")
        # -------------------------------------------------- sample size basis
        unit_target: int | None = None
        sample = None
        if "sample_size" in data:
            sa = fields(data["sample_size"], ["planned_units", "basis"], ["power_record_digest", "note"], "sample_size")
            unit_target = integer(sa["planned_units"], 2, s.protocol.max_units, "sample_size.planned_units")
            sample = {"planned_units": unit_target, "basis": one_of(sa["basis"], _SAMPLE_BASES, "sample_size.basis")}
            for k in ("power_record_digest", "note"):
                if k in sa:
                    sample[k] = text(sa[k], f"sample_size.{k}", 200)
            if sample["basis"] == "power_analysis" and "power_record_digest" not in sample:
                warnings.append("sample size basis is power_analysis but no power_record_digest is attached")
        elif confirmatory:
            raise InvalidProtocolError("A confirmatory protocol must state its planned sample size and the basis for it")
        else:
            defaulted.add("sample_size")
        # -------------------------------------------------- budget / environment / covariates
        budget = self._budget(data.get("budget", {}))
        env = self._environment(data.get("environment", {"kind": "simulated", "risk_class": "offline_sandbox"}), design)
        if "environment" not in data:
            defaulted.add("environment")
        covariates = [text(c, "covariates", 96) for c in sequence(data.get("covariates", []), 0, 32, "covariates")]
        if env.kind in (EvidenceKind.SIMULATED, EvidenceKind.OFFLINE_REPLAY):
            warnings.append(f"evidence kind '{env.kind.value}' cannot establish real-world causation; reports carry this label")
        if env.kind is EvidenceKind.OBSERVATIONAL:
            warnings.append("observational evidence: randomization is not performed by this subsystem; causal claims escalate to Reasoning")
        causal_in = fields(data.get("causal", {}), [], ["interference"], "causal")
        causal = {"interference": one_of(causal_in.get("interference", "unknown"), ("none", "cluster", "network", "unknown"), "causal.interference")}
        notes = [text(n, "notes", s.protocol.max_text_chars) for n in sequence(data.get("notes", []), 0, 16, "notes")]
        canonical: dict[str, Any] = {
            "schema": SCHEMA, "title": title, "mode": mode.value, "hypothesis": copy.deepcopy(dict(data["hypothesis"])),
            "endpoints": [e.to_dict() for e in endpoints.values()], "design": copy.deepcopy(dict(data["design"])),
            "assignment": copy.deepcopy(dict(a)), "analysis": analysis, "stopping": dict(stopping), "covariates": covariates, "causal": causal, "notes": notes,
            "budget": {k: v for k, v in budget.to_dict().items() if v is not None}, "environment": {**env.to_dict()}, "defaulted_fields": sorted(defaulted), "settings_revision": s.revision,
        }
        if sample is not None:
            canonical["sample_size"] = sample
        canonical = json_safe(canonical)
        return ParsedProtocol(
            canonical=canonical, digest=digest(canonical), mode=mode, hypothesis=hypothesis, endpoints=endpoints, design=design, stopping=stopping,
            budget=budget, environment=env, defaulted_fields=tuple(sorted(defaulted)), warnings=tuple(warnings),
            requires_approval=env.risk_class is not RiskClass.OFFLINE_SANDBOX or env.kind is EvidenceKind.REAL_RANDOMIZED, unit_target=unit_target,
            extras={"covariates": covariates},
        )

    def _endpoints(self, raw: Any) -> dict[str, Endpoint]:
        out: dict[str, Endpoint] = {}
        for item in sequence(raw, 1, self._s.protocol.max_endpoints, "endpoints"):
            e = fields(item, ["name", "type", "unit", "direction"], ["role"], "endpoint")
            name = text(e["name"], "endpoint.name", 96)
            if name in out:
                raise InvalidProtocolError("Duplicate endpoint name", context={"field": "endpoints"})
            out[name] = Endpoint(name=name, type=OutcomeType(one_of(e["type"], [t.value for t in OutcomeType], "endpoint.type")), unit=text(e["unit"], "endpoint.unit", 32),
                                 direction=one_of(e["direction"], ("greater", "less", "two_sided"), "endpoint.direction"),
                                 role=one_of(e.get("role", "secondary"), ("primary", "secondary"), "endpoint.role"))
        primaries = [e for e in out.values() if e.role == "primary"]
        if len(primaries) != 1:
            raise InvalidProtocolError("Exactly one primary endpoint must be declared", context={"primaries": len(primaries)})
        return out

    def _budget(self, raw: Any) -> Budget:
        b = fields(raw, [], ["max_units", "max_runs", "max_seconds", "max_cost", "max_compute_seconds", "max_concurrency"], "budget")
        r, p = self._s.runs, self._s.protocol
        return Budget(
            max_units=integer(b["max_units"], 1, p.max_units, "budget.max_units") if "max_units" in b else None,
            max_runs=integer(b["max_runs"], 1, r.max_runs, "budget.max_runs") if "max_runs" in b else None,
            max_seconds=number(b["max_seconds"], 0.001, r.run_timeout_seconds, "budget.max_seconds") if "max_seconds" in b else None,
            max_cost=number(b["max_cost"], 0.0, r.max_cost, "budget.max_cost") if "max_cost" in b else None,
            max_compute_seconds=number(b["max_compute_seconds"], 0.0, r.max_compute_seconds, "budget.max_compute_seconds") if "max_compute_seconds" in b else None,
            max_concurrency=integer(b["max_concurrency"], 1, r.max_concurrency, "budget.max_concurrency") if "max_concurrency" in b else None,
        )

    def _environment(self, raw: Any, design: DesignSpec) -> Environment:
        e = fields(raw, ["kind", "risk_class"], ["runner_id", "code_version", "data_version", "model_version", "config_hash", "description"], "environment")
        kind = EvidenceKind(one_of(e["kind"], [k.value for k in EvidenceKind], "environment.kind"))
        risk = RiskClass(one_of(e["risk_class"], [k.value for k in RiskClass], "environment.risk_class"))
        if kind is EvidenceKind.OBSERVATIONAL and design.kind != "two_arm":
            raise UnsupportedDesignError("Observational evidence is supported only as a flagged two-arm comparison")
        return Environment(
            kind=kind, risk_class=risk, runner_id=identifier(e["runner_id"], "environment.runner_id") if e.get("runner_id") else None,
            code_version=text(e.get("code_version", "unspecified"), "environment.code_version", 128), data_version=text(e.get("data_version", "unspecified"), "environment.data_version", 128),
            model_version=text(e.get("model_version", "unspecified"), "environment.model_version", 128), config_hash=text(e.get("config_hash", self._s.revision), "environment.config_hash", 128),
            description=text(e.get("description", ""), "environment.description", self._s.protocol.max_text_chars, allow_empty=True),
        )

    # ------------------------------------------------------------------ amendments
    def amend(self, previous: ParsedProtocol, changes: Mapping[str, Any], *, reason: str, outcomes_seen: bool, revision: int) -> tuple[ParsedProtocol, dict[str, Any]]:
        """New immutable revision from ``previous`` with whole top-level sections replaced; the old revision is untouched."""
        if revision >= self._s.protocol.max_revisions:
            raise InvalidProtocolError("Revision limit reached", context={"max_revisions": self._s.protocol.max_revisions})
        text(reason, "amendment.reason", 500)
        if not isinstance(changes, Mapping) or not changes:
            raise InvalidProtocolError("An amendment must change at least one section")
        immutable = {"schema", "settings_revision", "defaulted_fields"}
        if immutable & set(changes):
            raise InvalidProtocolError("Derived fields cannot be amended")
        raw = copy.deepcopy(previous.canonical)
        changed = sorted(k for k, v in changes.items() if raw.get(k) != v)
        raw.update(copy.deepcopy(dict(changes)))
        raw["defaulted_fields"] = [f for f in previous.defaulted_fields if f.split(".")[0] not in changes]
        new = self.parse(raw)
        touched = sorted(set(changed) & set(_CONFIRMATORY_TERMS))
        record = {"previous_digest": previous.digest, "new_digest": new.digest, "revision": revision + 1, "reason": reason, "changed_sections": changed,
                  "post_outcome_amendment": bool(outcomes_seen and touched), "terms_changed_after_outcomes": touched if outcomes_seen else []}
        if record["post_outcome_amendment"] and previous.mode is AnalysisMode.CONFIRMATORY:
            record["confirmatory_status"] = "voided"
            record["note"] = "Terms changed after outcome data were seen: the amended analysis is exploratory regardless of its declared mode."
        return new, record

    # ------------------------------------------------------------------ documentation
    def compatibility_matrix(self) -> list[dict[str, Any]]:
        rows = []
        for design in self._s.designs.supported:
            for outcome in ("continuous", "binary"):
                methods = _METHODS_BY_STRUCTURE.get((design, outcome), ())
                rows.append({"design": design, "outcome": outcome, "methods": [m for m in methods if m in self._s.methods.supported],
                             "status": "supported" if methods else "unsupported (fails closed)"})
        return rows


__all__ = ["ParsedProtocol", "ProtocolManager", "SCHEMA"]

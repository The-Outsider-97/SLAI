"""Threats to validity: detect, grade and evidence them -- never repair them silently.

Checks (each returns severity, a stable code and *counts only*, never raw observations):

* ``unknown_unit`` / ``assignment_mismatch`` / ``cross_arm_contamination``  forged, substituted or corrupted evidence (critical);
* ``sample_ratio_mismatch``  observed arm counts contradict the planned ratio (critical, Kohavi et al. 2009);
* ``pseudoreplication``      several rows for one experimental unit treated as independent (blocked unless the protocol
                             declares aggregation to the unit mean; the effective n is always the number of *units*);
* ``missing_outcomes`` / ``differential_attrition``  incomplete outcomes overall and between arms (selection bias);
* ``covariate_imbalance``    standardized mean differences of pre-treatment covariates;
* ``instrumentation_drift``  a trend of the comparator-arm outcome over arrival order (measurement drift);
* ``measurement``            outcomes outside their declared type (non-binary values for a binary endpoint) or no variation;
* ``leakage``                a unit shared between selection/tuning data and confirmatory data, or between runs that must be
                             independent (critical);
* ``protocol_deviation``     evidence produced under another protocol digest/revision, or an amendment made after outcomes
                             were seen (confirmatory claims are then downgraded to exploratory);
* ``small_sample``           too few independent units for a variance estimate (critical);
* ``generalization_limits``  the stated population/environment bound what the result may be claimed to cover (info).

Severity: ``critical`` makes the outcome *invalid*; ``major`` makes it *inconclusive* for a confirmatory claim (the
statistics are still reported); ``warning`` and ``info`` are disclosed.  Outliers are never removed here.
"""
from __future__ import annotations

__version__ = "2.5.0"

import math

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..experimentation_types import ExperimentationSettings, Severity
from ..utils.experimentation_helpers import scipy_stats
from .randomization import Randomizer


def finding(code: str, severity: Severity, message: str, **evidence: Any) -> dict[str, Any]:
    return {"code": code, "severity": severity.value, "message": message, "evidence": evidence}


class ValidityAnalyzer:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings
        self._rnd = Randomizer(settings)

    def analyze(self, *, design: str, arms: Sequence[str], ratio: Sequence[int], endpoint: str, endpoint_type: str,
                assignments: Mapping[str, Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], duplicate_policy: str,
                units: Sequence[Mapping[str, Any]] = (), protocol_digest: str | None = None, evidence_protocol_digest: str | None = None,
                post_outcome_amendment: bool = False, population: str = "", evidence_kind: str = "", sequential: bool = False) -> dict[str, Any]:
        v = self._s.validity
        findings: list[dict[str, Any]] = []
        unknown = [r for r in rows if r["unit_id"] not in assignments]
        if unknown:
            findings.append(finding("unknown_unit", Severity.CRITICAL, "Observations refer to units that were never assigned in this run (forged or misrouted evidence)", rows=len(unknown)))
        known = [r for r in rows if r["unit_id"] in assignments]

        mismatch = [r for r in known if r.get("arm") is not None and design != "paired" and r["arm"] != assignments[r["unit_id"]].get("arm")]
        if mismatch:
            findings.append(finding("assignment_mismatch", Severity.CRITICAL, "Recorded arm differs from the assigned arm (assignment corruption or non-compliance recorded as assignment)", rows=len(mismatch)))
        arms_seen: dict[str, set[str]] = defaultdict(set)
        for r in known:
            if r.get("arm") is not None:
                arms_seen[r["unit_id"]].add(r["arm"])
        if design != "paired" and any(len(a) > 1 for a in arms_seen.values()):
            findings.append(finding("cross_arm_contamination", Severity.CRITICAL, "A unit appears in more than one arm of an unpaired design", units=sum(len(a) > 1 for a in arms_seen.values())))

        # pseudoreplication
        per_key: dict[Any, int] = defaultdict(int)
        for r in known:
            per_key[(r["unit_id"], r.get("arm") if design == "paired" else None)] += 1
        repeated = sum(1 for c in per_key.values() if c > 1)
        if repeated:
            sev = Severity.WARNING if duplicate_policy == "aggregate_mean" else Severity.CRITICAL
            findings.append(finding("pseudoreplication", sev, "Several rows per experimental unit are not independent replicates; the effective sample size is the number of units"
                                    + (" (aggregated to unit means by protocol)" if duplicate_policy == "aggregate_mean" else " (rejected by protocol)"), units_with_repeats=repeated, rows=len(known), units=len(per_key)))

        # missingness / attrition
        value_of = lambda r: r.get("values", {}).get(endpoint)  # noqa: E731
        usable = {(r["unit_id"], r.get("arm") if design == "paired" else None) for r in known if value_of(r) is not None and _finite(value_of(r))}
        planned_units = list(assignments)
        if sequential:
            # A prespecified stopping rule decides the horizon: units never dispatched because the rule fired are not attrition.
            dispatched = {r["unit_id"] for r in known}
            planned_units = [u for u in planned_units if u in dispatched]
        arm_of = {u: assignments[u].get("arm") for u in planned_units}
        if design == "paired":
            complete = {u for u in planned_units if (u, arms[0]) in usable and (u, arms[1]) in usable}
            missing_units = len(planned_units) - len(complete)
            frac = missing_units / max(len(planned_units), 1)
            per_arm_missing = None
        else:
            have = {u for (u, _a) in usable}
            per_arm_missing = {}
            for a in arms if design != "factorial" else sorted({x for x in arm_of.values() if x}):
                members = [u for u in planned_units if arm_of[u] == a]
                per_arm_missing[a] = (sum(1 for u in members if u not in have) / len(members)) if members else 0.0
            frac = sum(1 for u in planned_units if u not in have) / max(len(planned_units), 1)
        if frac > 0:
            sev = Severity.MAJOR if frac >= v.missing_major_fraction else (Severity.WARNING if frac >= v.missing_warning_fraction else Severity.INFO)
            findings.append(finding("missing_outcomes", sev, "Some planned units have no usable primary outcome", fraction=frac, per_arm=per_arm_missing))
        if per_arm_missing and design in ("two_arm", "blocked", "cluster") and len(per_arm_missing) == 2:
            gap = abs(per_arm_missing[arms[0]] - per_arm_missing[arms[1]])
            if gap > v.differential_attrition_threshold:
                findings.append(finding("differential_attrition", Severity.MAJOR, "Outcome loss differs between arms: the observed groups may no longer be exchangeable", difference=gap, threshold=v.differential_attrition_threshold))

        # sample ratio mismatch on units that contribute outcomes
        if design in ("two_arm", "blocked", "cluster"):
            counts = {a: 0 for a in arms}
            for (u, _a) in usable:
                if arm_of.get(u) in counts:
                    counts[arm_of[u]] += 1
            if sum(counts.values()) > 0:
                srm = self._rnd.sample_ratio_mismatch(counts, dict(zip(arms, ratio)))
                if srm["flagged"]:
                    findings.append(finding("sample_ratio_mismatch", Severity.CRITICAL, "Observed arm sizes contradict the planned allocation ratio: freeze and investigate the run", p_value=srm["p_value"], observed=srm["observed"]))
        # covariate balance
        if units and design in ("two_arm", "blocked", "cluster"):
            for b in self._rnd.balance([{"unit_id": u, "arm": arm_of[u]} for u in planned_units], units, arms[0], arms[1]):
                if b["flagged"]:
                    findings.append(finding("covariate_imbalance", Severity.WARNING, "Pre-treatment covariate imbalance (standardized mean difference above threshold)", covariate=b["covariate"], smd=b["smd"]))
        # instrumentation drift on comparator outcomes
        ctrl = [(r.get("index", i), float(value_of(r))) for i, r in enumerate(known) if value_of(r) is not None and _finite(value_of(r)) and (r.get("arm") or arm_of.get(r["unit_id"])) == arms[0]]
        if len(ctrl) >= v.drift_min_points:
            x, y = np.array([c[0] for c in ctrl], float), np.array([c[1] for c in ctrl], float)
            if np.ptp(x) > 0 and np.ptp(y) > 0:
                p = float(scipy_stats().linregress(x, y).pvalue)
                if p < v.drift_alpha:
                    findings.append(finding("instrumentation_drift", Severity.WARNING, "Comparator-arm outcomes trend with arrival order (possible measurement or environment drift)", p_value=p, points=len(ctrl)))
        # measurement validity
        vals = [float(value_of(r)) for r in known if value_of(r) is not None and _finite(value_of(r))]
        if endpoint_type == "binary" and any(x not in (0.0, 1.0) for x in vals):
            findings.append(finding("measurement", Severity.CRITICAL, "A binary endpoint contains values other than 0 and 1"))
        if len(vals) >= 2 and len(set(vals)) == 1:
            findings.append(finding("measurement", Severity.MAJOR, "The primary outcome has no variation: effect estimates and intervals are degenerate", n=len(vals)))
        # independent units per arm
        independent = defaultdict(set)
        for (u, a) in usable:
            independent[arm_of.get(u) if design != "paired" else "pairs"].add(u)
        floor = self._s.methods.min_pairs if design == "paired" else self._s.methods.min_units_per_arm
        if design in ("two_arm", "blocked", "cluster", "paired") and not sequential:      # sequential rules carry their own error bounds, not a variance estimate
            keys = list(arms) if design != "paired" else ["pairs"]
            small = {k: len(independent.get(k, ())) for k in keys if (len(independent.get(k, ())) if design != "paired" else len({u for u in planned_units if (u, arms[0]) in usable and (u, arms[1]) in usable})) < floor}
            if small:
                findings.append(finding("small_sample", Severity.CRITICAL, "Too few independent units for a variance estimate", independent_units=small, minimum=floor))
        # protocol deviation
        if evidence_protocol_digest is not None and protocol_digest is not None and evidence_protocol_digest != protocol_digest:
            findings.append(finding("protocol_deviation", Severity.CRITICAL, "Evidence was produced under a different protocol digest than the one being analysed"))
        if post_outcome_amendment:
            findings.append(finding("protocol_deviation", Severity.MAJOR, "The analysis plan was amended after outcomes were accessed: the analysis is exploratory unless independently confirmed", amended_after_outcomes=True))
        if sequential:
            findings.append(finding("sequential_design", Severity.INFO, "Sequential rule: inference is the prespecified sequential procedure; fixed-horizon p-values are not computed; units not dispatched after the rule fired are not counted as attrition",
                                    units_assigned=len(assignments), units_dispatched=len(planned_units)))
        findings.append(finding("generalization_limits", Severity.INFO, "Claims are limited to the declared population and evidence kind", population=population[:120], evidence_kind=evidence_kind))
        worst = max((Severity(f["severity"]) for f in findings), key=lambda s: s.rank)
        return {"findings": findings, "max_severity": worst.value, "blocking": worst is Severity.CRITICAL, "compromised": worst.rank >= Severity.MAJOR.rank,
                "counts": {s.value: sum(1 for f in findings if f["severity"] == s.value) for s in Severity}}

    @staticmethod
    def leakage(runs: Mapping[str, tuple[str, set[str]]]) -> list[dict[str, Any]]:
        """``runs``: run_id -> (data_role, unit_ids). Units shared by selection/tuning data and confirmatory data are leakage."""
        out = []
        ids = sorted(runs)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                (role_a, units_a), (role_b, units_b) = runs[a], runs[b]
                shared = units_a & units_b
                if shared and (role_a != role_b or "selection" in (role_a, role_b) or "replication" in (role_a, role_b)):
                    out.append(finding("leakage", Severity.CRITICAL, "The same experimental units appear in runs that must be independent (selection vs confirmatory, or original vs independent replication)",
                                       run_a=a, run_b=b, shared_units=len(shared)))
        return out


def _finite(x: Any) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))


__all__ = ["ValidityAnalyzer", "finding"]

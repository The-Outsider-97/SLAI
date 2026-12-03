"""Causal reading of an experiment: estimand, identification assumptions, interference and non-compliance.

Potential-outcomes framework (Rubin 1974).  This module only judges whether a *randomized experiment* identifies its
estimand and separates intention-to-treat (ITT) from per-protocol and complier effects.  General causal inference
(graphs, adjustment sets, counterfactual queries) is owned by the Reasoning agent: an observational or replay design is
**not** analysed here; it is returned as ``identification_supported = False`` with an explicit escalation record.

Assumptions reported for the average treatment effect of a randomized comparison:

* randomization (exchangeability): holds by design only when assignment was generated and verified by this subsystem for
  a randomized evidence kind;
* consistency: a well-defined intervention (a recorded code/model/config version);
* positivity: every arm contains units;
* no interference (SUTVA): declared, never assumed silently -- ``none`` (declared), ``cluster`` (needs a cluster design) or
  ``network``/``unknown`` (the effect is then *not* identified as an ATE);
* simulation evidence identifies an effect inside the simulated system only.

Non-compliance: the ITT effect is the difference of outcome means by *assigned* arm and is unbiased under randomization;
the per-protocol difference (by received treatment) is reported only with a bias warning; the complier average causal
effect (CACE) uses the Wald instrumental-variable estimator ``cov(Y,Z)/cov(D,Z)`` with a heteroskedasticity-robust
linearised standard error, valid under monotonicity and the exclusion restriction (assumed, not testable) and flagged
when the first stage is weak (F < 10).
"""
from __future__ import annotations

__version__ = "2.5.0"

import math

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..experimentation_types import EvidenceKind, ExperimentationSettings
from ..utils.experimentation_errors import StatisticalAssumptionError
from ..utils.experimentation_helpers import finite_values, one_of, scipy_stats

_INTERFERENCE = ("none", "cluster", "network", "unknown")
_RANDOMIZED = {EvidenceKind.REAL_RANDOMIZED, EvidenceKind.SIMULATED, EvidenceKind.IMPORTED}


class CausalExperimentChecker:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings

    def assess(self, *, evidence_kind: EvidenceKind, design: str, causal: Mapping[str, Any] | None, assignment_verified: bool,
               arm_counts: Mapping[str, int], estimand_scope: str) -> dict[str, Any]:
        causal = dict(causal or {})
        interference = one_of(causal.get("interference", "unknown"), _INTERFERENCE, "causal.interference")
        findings: list[dict[str, str]] = []
        assumptions: list[dict[str, str]] = []

        def add(name: str, status: str, basis: str) -> None:
            assumptions.append({"assumption": name, "status": status, "basis": basis})

        randomized = evidence_kind in _RANDOMIZED and assignment_verified
        add("randomization_exchangeability", "satisfied_by_design" if randomized else "not_established",
            "assignment generated and re-verified by this subsystem" if randomized else "no verified randomized assignment for this evidence")
        add("consistency", "assumed", "the intervention is the recorded code/model/config version; a different implementation is a different treatment")
        positive = bool(arm_counts) and all(c > 0 for c in arm_counts.values())
        add("positivity", "satisfied" if positive else "violated", "every arm contains at least one unit" if positive else "an arm has no units")
        if interference == "none":
            add("no_interference_sutva", "declared_not_testable", "declared in the protocol; shared resources or spill-over between units would violate it")
        elif interference == "cluster" and design == "cluster":
            add("no_interference_sutva", "satisfied_between_clusters_by_design", "whole clusters randomized; interference within a cluster is part of the estimand")
        else:
            add("no_interference_sutva", "not_assured", f"interference declared as '{interference}' without a design that contains it")
            findings.append({"severity": "major", "code": "interference", "message": "Interference is possible between units: the average treatment effect is not identified without further assumptions."})
        identified = randomized and positive and assumptions[-1]["status"] != "not_assured"
        escalation = None
        if not randomized:
            findings.append({"severity": "critical", "code": "identification_unsupported",
                             "message": "Without verified randomized assignment this subsystem does not identify causal effects; association must not be read as causation."})
            escalation = {"delegate": "reasoning", "reason": "causal identification from non-randomized evidence needs a causal model and adjustment assumptions",
                          "evidence_kind": evidence_kind.value}
        if evidence_kind is EvidenceKind.SIMULATED:
            findings.append({"severity": "warning", "code": "simulated_evidence",
                             "message": "The effect is an effect inside the simulated system; it is not evidence of a real-world causal effect."})
        if estimand_scope == "per_protocol":
            findings.append({"severity": "warning", "code": "per_protocol_scope", "message": "Per-protocol contrasts break randomization when compliance is selective; interpret with the ITT effect."})
        return {"identification_supported": identified, "estimand_scope": estimand_scope, "assumptions": assumptions, "findings": findings,
                "escalation": escalation, "claim_allowed": "causal effect of assignment" if identified else "association only"}

    def compliance_analysis(self, assigned: Sequence[float], received: Sequence[float], outcome: Sequence[float], confidence: float = 0.95) -> dict[str, Any]:
        """ITT, naive per-protocol and Wald CACE for one-sided non-compliance in a randomized encouragement/assignment design."""
        z = np.asarray(finite_values(list(assigned), "assigned", minimum=4), dtype=float)
        d = np.asarray(finite_values(list(received), "received", minimum=4), dtype=float)
        y = np.asarray(finite_values(list(outcome), "outcome", minimum=4), dtype=float)
        if not (len(z) == len(d) == len(y)) or set(np.unique(z)) - {0.0, 1.0} or set(np.unique(d)) - {0.0, 1.0}:
            raise StatisticalAssumptionError("assigned and received must be 0/1 vectors of the same length as the outcome")
        if z.min() == z.max():
            raise StatisticalAssumptionError("Both assigned arms are required")
        st = scipy_stats()
        n = len(y)
        zc, dc = z - z.mean(), d - d.mean()
        s_zd = float(np.sum(zc * dc))
        itt_y = float(y[z == 1].mean() - y[z == 0].mean())
        itt_d = float(d[z == 1].mean() - d[z == 0].mean())
        out: dict[str, Any] = {"n": n, "itt": {"effect": itt_y}, "compliance_rate_in_assigned_arm": float(d[z == 1].mean()),
                               "contamination_rate_in_control_arm": float(d[z == 0].mean()), "first_stage": {"effect": itt_d}}
        # Welch interval for the ITT effect
        v1, v0 = y[z == 1].var(ddof=1) / (z == 1).sum(), y[z == 0].var(ddof=1) / (z == 0).sum()
        se = math.sqrt(v1 + v0)
        df = (v1 + v0) ** 2 / (v1 ** 2 / ((z == 1).sum() - 1) + v0 ** 2 / ((z == 0).sum() - 1)) if se > 0 else float("nan")
        q = st.t.ppf(1 - (1 - confidence) / 2, df) if se > 0 else float("nan")
        out["itt"].update(standard_error=se, ci=[itt_y - q * se, itt_y + q * se] if se > 0 else None)
        # per protocol (by treatment received): reported with warning only
        if 0 < d.sum() < n:
            out["per_protocol_naive"] = {"effect": float(y[d == 1].mean() - y[d == 0].mean()),
                                         "warning": "Comparison by received treatment is confounded by self-selection into compliance."}
        # first-stage strength and Wald estimator
        fs_resid = dc - (s_zd / np.sum(zc ** 2)) * zc if np.sum(zc ** 2) > 0 else dc
        fs_var = float(np.sum(fs_resid ** 2)) / max(n - 2, 1) / float(np.sum(zc ** 2))
        f_stat = (s_zd / float(np.sum(zc ** 2))) ** 2 / fs_var if fs_var > 0 else float("inf")
        out["first_stage"]["f_statistic"] = f_stat
        if abs(s_zd) < 1e-12 or not np.isfinite(f_stat) and f_stat != float("inf"):
            out["cace"] = None
            out["findings"] = [{"severity": "major", "code": "no_first_stage", "message": "Assignment does not move treatment receipt: CACE is not identified."}]
            return out
        beta = float(np.sum(zc * (y - y.mean())) / s_zd)
        e = (y - y.mean()) - beta * dc
        var = float(np.sum((zc ** 2) * (e ** 2))) / (s_zd ** 2)
        se_b = math.sqrt(var)
        qn = st.norm.ppf(1 - (1 - confidence) / 2)
        out["cace"] = {"effect": beta, "standard_error": se_b, "ci": [beta - qn * se_b, beta + qn * se_b], "interval": "normal, robust linearised",
                       "assumptions": ["monotonicity (no defiers)", "exclusion restriction (assignment affects the outcome only through receipt)", "randomized assignment"]}
        findings = []
        if f_stat < 10:
            findings.append({"severity": "major", "code": "weak_first_stage", "message": "First-stage F < 10: the Wald/CACE interval is unreliable."})
        if (1 - d[z == 1].mean()) > self._s.validity.non_compliance_warning_fraction:
            findings.append({"severity": "warning", "code": "non_compliance", "message": "Material non-compliance: report ITT as the primary effect of assignment."})
        out["findings"] = findings
        return out


__all__ = ["CausalExperimentChecker"]

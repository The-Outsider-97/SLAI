"""Reproduction versus independent replication, effect comparison and bounded evidence synthesis.

Terminology (kept strict because the two are routinely conflated):

* **Reproduction** re-derives the reported statistics from the *same* preserved data and the *same* protocol.  It
  checks computational integrity (digests, numeric agreement within ``evidence.numeric_tolerance``), nothing more.
  A successful reproduction is never evidence that an effect is real.
* **Independent replication** collects *new* data on new units (new randomization seed, unit identifiers disjoint from
  the original) under the same estimand and analysis plan.  Only this can corroborate or contradict a finding.

Comparison of an original and a replication estimate reports several complementary criteria rather than one verdict:
the standardized difference (z = (b_rep - b_orig) / sqrt(se_o^2 + se_r^2)), whether each interval contains the other
estimate, direction agreement, and whether the replication's own decision agrees.  Evidence synthesis uses
inverse-variance pooling (fixed effect), and a DerSimonian-Laird random-effects model only for k >= 3 comparable
studies; heterogeneity is reported with Cochran's Q and I^2 (Higgins & Thompson 2002).  Studies are pooled only when
they share an estimand digest; otherwise synthesis fails closed with the incompatibilities listed.

References: Cochran (1954); DerSimonian & Laird (1986); Higgins & Thompson (2002); Patil, Peng & Leek (2016) on
prediction-interval replication criteria.
"""
from __future__ import annotations

__version__ = "2.5.0"

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..experimentation_types import ExperimentationSettings, Severity
from ..utils.experimentation_errors import EvidenceIntegrityError, ExperimentationValidationError, StatisticalAssumptionError
from ..utils.experimentation_helpers import number, scipy_stats, text
from .validity_analysis import finding


def _study(raw: Mapping[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ExperimentationValidationError("Each study must be an object", context={"index": index})
    se = number(raw.get("standard_error"), 0.0, 1e300, "standard_error")
    if se <= 0.0:
        raise ExperimentationValidationError("standard_error must be positive", context={"index": index})
    return {"id": text(raw.get("id", f"study-{index}"), "id", 128),
            "effect": number(raw.get("effect"), -1e300, 1e300, "effect"), "se": se,
            "estimand_digest": text(raw.get("estimand_digest", ""), "estimand_digest", 128, allow_empty=True),
            "independent": raw.get("independent", True) is True,
            "unit_ids": tuple(raw.get("unit_ids") or ()), "decision": raw.get("decision"), "n": raw.get("n")}


class ReplicationEngine:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._tol = float(settings.evidence.numeric_tolerance)

    # ------------------------------------------------------------------ classification
    def classify(self, original: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
        """Decide whether ``candidate`` is a reproduction, an independent replication, or neither (with reasons).

        Both arguments are run manifests with ``protocol_digest``, ``data_digest``, ``unit_ids`` (iterable) and ``seed``.
        """
        reasons: list[str] = []
        same_protocol = original.get("protocol_digest") == candidate.get("protocol_digest")
        same_data = original.get("data_digest") is not None and original.get("data_digest") == candidate.get("data_digest")
        o_units, c_units = set(original.get("unit_ids") or ()), set(candidate.get("unit_ids") or ())
        overlap = o_units & c_units
        if same_data:
            kind = "reproduction"
            if not same_protocol:
                kind = "invalid"
                reasons.append("same data under a different protocol digest is a re-analysis, not a reproduction")
        elif not c_units:
            kind = "invalid"
            reasons.append("candidate has no unit identifiers, independence cannot be established")
        elif overlap:
            kind = "invalid"
            reasons.append(f"{len(overlap)} unit(s) appear in both runs: not independent")
        elif original.get("seed") is not None and original.get("seed") == candidate.get("seed"):
            kind = "invalid"
            reasons.append("identical randomization seed: assignment is not independent")
        elif not same_protocol:
            kind = "invalid"
            reasons.append("protocol digest differs: not a replication of the same estimand and analysis plan (use a new experiment)")
        else:
            kind = "independent_replication"
        return {"kind": kind, "reasons": reasons, "shared_units": len(overlap), "protocol_digest_match": same_protocol}

    # ------------------------------------------------------------------ reproduction
    def reproduce(self, original: Mapping[str, Any], rederived: Mapping[str, Any]) -> dict[str, Any]:
        """Compare re-derived statistics with the preserved report within the configured tolerance."""
        diffs: list[dict[str, Any]] = []
        o_res = {(r["endpoint"], r.get("term")): r for r in original.get("results", [])}
        n_res = {(r["endpoint"], r.get("term")): r for r in rederived.get("results", [])}
        if set(o_res) != set(n_res):
            raise EvidenceIntegrityError("Re-derived report covers different estimates than the original")
        ok = True
        for key, o in o_res.items():
            n = n_res[key]
            for field in ("effect", "standard_error", "p_value", "adjusted_p_value"):
                d = abs(float(o[field]) - float(n[field]))
                diffs.append({"endpoint": key[0], "term": key[1], "field": field, "abs_difference": d})
                ok &= d <= self._tol
            ok &= o["decision"] == n["decision"]
        ok &= original.get("decision") == rederived.get("decision")
        return {"kind": "reproduction", "reproduced": bool(ok), "tolerance": self._tol, "max_abs_difference": max((d["abs_difference"] for d in diffs), default=0.0),
                "differences": diffs, "interpretation": "Computational reproduction only; it says nothing about whether the effect is real."}

    # ------------------------------------------------------------------ comparison
    def compare(self, original: Mapping[str, Any], replication: Mapping[str, Any], *, confidence_level: float = 0.95) -> dict[str, Any]:
        o, r = _study(original, 0), _study(replication, 1)
        findings = []
        if o["estimand_digest"] != r["estimand_digest"]:
            raise StatisticalAssumptionError("Estimands differ: the estimates are not comparable", context={"original": o["estimand_digest"], "replication": r["estimand_digest"]})
        if not r["independent"]:
            findings.append(finding("not_independent", Severity.CRITICAL, "replication is flagged as not independent of the original data"))
        st = scipy_stats()
        z_crit = float(st.norm.ppf(1 - (1 - confidence_level) / 2))
        se_diff = math.hypot(o["se"], r["se"])
        z = (r["effect"] - o["effect"]) / se_diff
        o_ci = (o["effect"] - z_crit * o["se"], o["effect"] + z_crit * o["se"])
        r_ci = (r["effect"] - z_crit * r["se"], r["effect"] + z_crit * r["se"])
        # original ~ N(b_o, se_o^2); replication prediction interval for a *new* estimate
        pi = (o["effect"] - z_crit * se_diff, o["effect"] + z_crit * se_diff)
        same_direction = (o["effect"] > 0) == (r["effect"] > 0) and o["effect"] != 0 and r["effect"] != 0
        criteria = {
            "same_direction": same_direction,
            "replication_within_prediction_interval": bool(pi[0] <= r["effect"] <= pi[1]),
            "replication_ci_contains_original": bool(r_ci[0] <= o["effect"] <= r_ci[1]),
            "original_ci_contains_replication": bool(o_ci[0] <= r["effect"] <= o_ci[1]),
            "decisions_agree": (o["decision"] == r["decision"]) if o["decision"] and r["decision"] else None,
        }
        ratio = r["effect"] / o["effect"] if o["effect"] != 0 else None
        if not same_direction:
            verdict = "contradicts"
        elif criteria["replication_within_prediction_interval"] and abs(z) < z_crit:
            verdict = "consistent"
        else:
            verdict = "inconsistent_magnitude"
        if r["se"] > 2 * o["se"] and verdict == "consistent":
            verdict = "consistent_but_imprecise"
        return {"kind": "independent_replication_comparison", "verdict": verdict, "difference": r["effect"] - o["effect"], "z": z,
                "p_value_difference": float(2 * st.norm.sf(abs(z))), "effect_ratio": ratio, "criteria": criteria,
                "original_ci": list(o_ci), "replication_ci": list(r_ci), "prediction_interval": list(pi), "confidence_level": confidence_level,
                "findings": findings, "interpretation": "Agreement of intervals is evidence of consistency, not proof of truth; a single replication cannot settle a claim."}

    # ------------------------------------------------------------------ synthesis
    def synthesize(self, studies: Sequence[Mapping[str, Any]], *, confidence_level: float = 0.95) -> dict[str, Any]:
        if len(studies) < 2:
            raise StatisticalAssumptionError("Synthesis needs at least two studies")
        rows = [_study(s, i) for i, s in enumerate(studies)]
        digests = {s["estimand_digest"] for s in rows}
        if len(digests) != 1 or "" in digests:
            raise StatisticalAssumptionError("Studies must share one non-empty estimand digest to be pooled", context={"distinct_estimands": len(digests)})
        ids = [s["id"] for s in rows]
        if len(set(ids)) != len(ids):
            raise ExperimentationValidationError("Study identifiers must be unique")
        seen: dict[Any, str] = {}
        for s in rows:
            for u in s["unit_ids"]:
                if u in seen and seen[u] != s["id"]:
                    raise StatisticalAssumptionError("The same unit appears in several studies: pooled estimates would double-count it", context={"studies": [seen[u], s["id"]]})
                seen[u] = s["id"]
        st = scipy_stats()
        k = len(rows)
        w = [1.0 / s["se"] ** 2 for s in rows]
        sw = math.fsum(w)
        fixed = math.fsum(wi * s["effect"] for wi, s in zip(w, rows)) / sw
        se_fixed = math.sqrt(1.0 / sw)
        q = math.fsum(wi * (s["effect"] - fixed) ** 2 for wi, s in zip(w, rows))
        dfq = k - 1
        p_q = float(st.chi2.sf(q, dfq))
        i2 = max(0.0, (q - dfq) / q) if q > 0 else 0.0
        c = sw - math.fsum(wi ** 2 for wi in w) / sw
        tau2 = max(0.0, (q - dfq) / c) if c > 0 else 0.0
        z = float(st.norm.ppf(1 - (1 - confidence_level) / 2))
        out: dict[str, Any] = {
            "k": k, "estimand_digest": next(iter(digests)), "heterogeneity": {"Q": q, "df": dfq, "p_value": p_q, "I2": i2, "tau2": tau2},
            "fixed_effect": {"estimate": fixed, "standard_error": se_fixed, "ci": [fixed - z * se_fixed, fixed + z * se_fixed]},
            "findings": [], "caveats": ["Q has low power with few studies; a non-significant Q does not demonstrate homogeneity."],
        }
        if k >= 3:
            wr = [1.0 / (s["se"] ** 2 + tau2) for s in rows]
            swr = math.fsum(wr)
            rand = math.fsum(wi * s["effect"] for wi, s in zip(wr, rows)) / swr
            se_r = math.sqrt(1.0 / swr)
            out["random_effects"] = {"estimator": "DerSimonian-Laird", "estimate": rand, "standard_error": se_r, "ci": [rand - z * se_r, rand + z * se_r], "tau2": tau2}
            out["caveats"].append("DerSimonian-Laird intervals are known to be too narrow with few studies; treat them as approximate.")
        else:
            out["random_effects"] = None
            out["findings"].append(finding("random_effects_unavailable", Severity.INFO, "random-effects pooling is not offered for fewer than three studies"))
        if i2 > 0.5 or p_q < 0.1:
            out["findings"].append(finding("heterogeneity", Severity.MAJOR, f"substantial heterogeneity (I2={i2:.2f}); a single pooled effect may not describe any real population"))
        out["recommended"] = "report_range_not_pooled" if i2 > 0.75 else ("random_effects" if k >= 3 and i2 > 0.25 else "fixed_effect")
        return out


__all__ = ["ReplicationEngine"]

"""Statistical analysis: method selection, effect estimation, error control, interpretation and the structured report.

Method selection is by outcome type and *independence structure*, never a generic t-test:

==============  ===============  ==========================================================================
design          outcome          methods (``analysis.method``)
==============  ===============  ==========================================================================
two_arm         continuous       ``welch_t``  (Welch 1947; unequal variances, Satterthwaite df)
two_arm         binary           ``two_proportion_newcombe``  (risk difference, Newcombe 1998 hybrid score interval)
paired          continuous       ``paired_t``  (t on within-unit differences)
paired          binary           ``paired_t`` (normal approximation, n >= ``paired_binary_min_pairs``) or ``mcnemar_exact``
blocked         any             ``blocked_paired_t``  (unweighted mean of within-block differences, t on blocks)
cluster         any             ``cluster_mean_t``  (Welch t on cluster means; the cluster is the replicate)
factorial       continuous       ``factorial_ols``  (effects = 2 x coded OLS coefficients, error df from replication)
==============  ===============  ==========================================================================

Hypothesis decisions (all oriented so that positive = favourable): superiority tests H0: effect <= delta (delta the
smallest meaningful effect), non-inferiority H0: effect <= -margin, equivalence uses two one-sided tests (TOST) against
the predeclared margin, and a two-sided test examines effect = 0.  Outcomes are typed (``Decision``): there is no
"accept the null"; a non-significant result is *inconclusive* unless the interval excludes the smallest meaningful effect
(evidence against it) or a valid equivalence test succeeds.  P-values are combined across the declared multiplicity
family with Holm or Bonferroni (FWER, no dependence assumption) or Benjamini-Hochberg (FDR, only with a declared FDR
intent and an independence/positive-dependence assumption; anything else fails closed).  Reported intervals use the
Bonferroni-adjusted level for the family size, so they are never narrower than the decisions they accompany.
Fixed-horizon analyses never stop early; sequential protocols use ``sequential_testing`` and report no fixed-horizon p.
"""
from __future__ import annotations

__version__ = "2.5.0"

import math

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.agents.stem.math.statistics import Statistics

from .experimentation_types import AnalysisMode, Decision, ExperimentationSettings, HypothesisType
from .modules.experimental_design import DesignEngine
from .modules.sequential_testing import SequentialTester
from .utils.experimentation_errors import InvalidProtocolError, StatisticalAssumptionError, UnsupportedDesignError
from .utils.experimentation_helpers import fmt, json_safe, markdown_table, scipy_stats

_METHODS_BY_STRUCTURE: dict[tuple[str, str], tuple[str, ...]] = {
    ("two_arm", "continuous"): ("welch_t",), ("two_arm", "binary"): ("two_proportion_newcombe",),
    ("paired", "continuous"): ("paired_t",), ("paired", "binary"): ("paired_t", "mcnemar_exact"),
    ("blocked", "continuous"): ("blocked_paired_t",), ("blocked", "binary"): ("blocked_paired_t",),
    ("cluster", "continuous"): ("cluster_mean_t",), ("cluster", "binary"): ("cluster_mean_t",),
    ("factorial", "continuous"): ("factorial_ols",),
}
_STEM: Statistics | None = None


def _stem() -> Statistics:
    global _STEM
    if _STEM is None:
        _STEM = Statistics()
    return _STEM


# --------------------------------------------------------------------------- inference objects
class TInference:
    """t (or normal when ``df`` is None) inference on an estimate with a standard error."""

    kind = "t"

    def __init__(self, effect: float, se: float, df: float | None) -> None:
        self.effect, self.se, self.df = effect, se, df

    def _q(self, p: float) -> float:
        st = scipy_stats()
        return float(st.norm.ppf(p) if self.df is None else st.t.ppf(p, self.df))

    def ci(self, level: float) -> tuple[float, float]:
        q = self._q(1 - (1 - level) / 2)
        return self.effect - q * self.se, self.effect + q * self.se

    def p_greater(self, shift: float = 0.0) -> float:
        """One-sided p-value for H1: effect > shift."""
        st = scipy_stats()
        t = (self.effect - shift) / self.se
        return float(st.norm.sf(t) if self.df is None else st.t.sf(t, self.df))

    def p_less(self, shift: float = 0.0) -> float:
        return 1.0 - self.p_greater(shift) if False else self._cdf((self.effect - shift) / self.se)

    def _cdf(self, t: float) -> float:
        st = scipy_stats()
        return float(st.norm.cdf(t) if self.df is None else st.t.cdf(t, self.df))


def _wilson(x: int, n: int, level: float) -> tuple[float, float, float]:
    z = float(scipy_stats().norm.ppf(1 - (1 - level) / 2))
    p = x / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, centre - half, centre + half


class NewcombeInference:
    """Risk difference ``p1 - p2`` (treatment minus comparator) with Newcombe's hybrid-score interval; p-values by interval inversion."""

    kind = "newcombe"

    def __init__(self, x1: int, n1: int, x2: int, n2: int) -> None:
        self.x1, self.n1, self.x2, self.n2 = x1, n1, x2, n2
        self.effect = x1 / n1 - x2 / n2
        self.se = math.sqrt((x1 / n1) * (1 - x1 / n1) / n1 + (x2 / n2) * (1 - x2 / n2) / n2)
        self.df = None

    def ci(self, level: float) -> tuple[float, float]:
        p1, l1, u1 = _wilson(self.x1, self.n1, level)
        p2, l2, u2 = _wilson(self.x2, self.n2, level)
        d = p1 - p2
        return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)

    def _crossing(self, shift: float, lower: bool) -> float:
        """Smallest one-sided alpha in (0, 0.5] at which the (1-2a) interval excludes ``shift`` on the requested side."""
        lo, hi = 1e-300, 0.5
        f = (lambda a: self.ci(1 - 2 * a)[0] > shift) if lower else (lambda a: self.ci(1 - 2 * a)[1] < shift)
        if not f(hi - 1e-12):
            return 0.5
        for _ in range(200):
            mid = math.sqrt(lo * hi) if lo > 1e-250 else (lo + hi) / 2
            lo, hi = (lo, mid) if f(mid) else (mid, hi)
            if hi / max(lo, 1e-300) < 1 + 1e-9 or hi - lo < 1e-15:
                break
        return hi

    def p_greater(self, shift: float = 0.0) -> float:
        if self.effect > shift:
            return self._crossing(shift, True)
        if self.effect == shift:
            return 0.5
        return 1.0 - self._crossing(shift, False)

    def p_less(self, shift: float = 0.0) -> float:
        return 1.0 - self.p_greater(shift) if self.effect != shift else 0.5


class ExactSignInference:
    """McNemar exact conditional test (zero null only). The interval is a normal approximation on the paired differences."""

    kind = "mcnemar_exact"

    def __init__(self, b: int, c: int, n: int) -> None:
        self.b, self.c, self.n = b, c, n
        self.effect = (b - c) / n
        var = (b + c - (b - c) ** 2 / n) / n ** 2
        self.se = math.sqrt(max(var, 0.0) / n * n) if var > 0 else 0.0
        self.df = None

    def ci(self, level: float) -> tuple[float, float]:
        q = float(scipy_stats().norm.ppf(1 - (1 - level) / 2))
        var = (self.b + self.c - (self.b - self.c) ** 2 / self.n) / self.n ** 2
        se = math.sqrt(max(var, 0.0))
        return self.effect - q * se, self.effect + q * se

    def p_greater(self, shift: float = 0.0) -> float:
        if shift != 0.0:
            raise UnsupportedDesignError("McNemar's exact test supports the zero null only; use paired_t for margins")
        m = self.b + self.c
        return 1.0 if m == 0 else float(scipy_stats().binom.sf(self.b - 1, m, 0.5))

    def p_less(self, shift: float = 0.0) -> float:
        if shift != 0.0:
            raise UnsupportedDesignError("McNemar's exact test supports the zero null only; use paired_t for margins")
        m = self.b + self.c
        return 1.0 if m == 0 else float(scipy_stats().binom.cdf(self.b, m, 0.5))


# --------------------------------------------------------------------------- multiplicity
def adjust_pvalues(p: Sequence[float], method: str) -> list[float]:
    """Holm, Bonferroni or Benjamini-Hochberg adjusted p-values (monotone, capped at 1)."""
    m = len(p)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p[i])
    out = [0.0] * m
    if method == "bonferroni":
        return [min(1.0, x * m) for x in p]
    if method == "holm":
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * p[i])
            out[i] = min(1.0, running)
        return out
    if method == "benjamini_hochberg":
        running = 1.0
        for rank in range(m - 1, -1, -1):
            i = order[rank]
            running = min(running, p[i] * m / (rank + 1))
            out[i] = min(1.0, running)
        return out
    raise UnsupportedDesignError("Unsupported multiplicity method", context={"method": method})


class Analyzer:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings
        self._designs = DesignEngine(settings)
        self._seq = SequentialTester(settings)

    # ------------------------------------------------------------------ selection
    def allowed_methods(self, design: str, endpoint_type: str) -> tuple[str, ...]:
        return _METHODS_BY_STRUCTURE.get((design, endpoint_type), ())

    def select_method(self, design: str, endpoint_type: str, requested: str | None) -> str:
        allowed = [m for m in self.allowed_methods(design, endpoint_type) if m in self._s.methods.supported]
        if not allowed:
            raise UnsupportedDesignError("No validated method for this design and outcome type", context={"design": design, "outcome": endpoint_type})
        if requested in (None, "auto"):
            return allowed[0]
        if requested not in allowed:
            raise InvalidProtocolError("Method does not match the outcome type and independence structure of the design", context={"method": str(requested), "design": design, "outcome": endpoint_type})
        return requested

    # ------------------------------------------------------------------ data preparation
    @staticmethod
    def _numeric(v: Any) -> bool:
        return v is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))

    def _collect(self, rows: Sequence[Mapping[str, Any]], endpoint: str, paired: bool, policy: str) -> tuple[dict[Any, float], dict[str, Any]]:
        """Per-independent-unit values. Several rows per unit are aggregated (``aggregate_mean``) or reported, never pooled as replicates."""
        groups: dict[Any, list[float]] = defaultdict(list)
        invalid = 0
        for r in rows:
            v = r.get("values", {}).get(endpoint)
            if self._numeric(v):
                groups[(r["unit_id"], r.get("arm")) if paired else r["unit_id"]].append(float(v))
            else:
                invalid += 1
        repeated = sum(1 for g in groups.values() if len(g) > 1)
        if repeated and policy != "aggregate_mean":
            raise StatisticalAssumptionError("Repeated rows per unit are not independent replicates and the protocol does not declare aggregation", context={"units_with_repeats": repeated})
        return {k: math.fsum(v) / len(v) for k, v in groups.items()}, {"rows_without_usable_value": invalid, "units_aggregated": repeated}

    def _two_groups(self, values: Mapping[Any, float], assignments: Mapping[str, Mapping[str, Any]], arms: Sequence[str]) -> tuple[list[float], list[float]]:
        x = [v for u, v in values.items() if assignments.get(u, {}).get("arm") == arms[0]]
        y = [v for u, v in values.items() if assignments.get(u, {}).get("arm") == arms[1]]
        return x, y

    # ------------------------------------------------------------------ estimation
    def estimate(self, *, method: str, design: str, arms: Sequence[str], rows: Sequence[Mapping[str, Any]], assignments: Mapping[str, Mapping[str, Any]],
                 endpoint: str, endpoint_type: str, policy: str, factorial: Any = None) -> dict[str, Any]:
        m = self._s.methods
        info: dict[str, Any] = {"method": method}
        if method == "factorial_ols":
            return self._factorial(rows, assignments, endpoint, policy, factorial, info)
        paired = method in ("paired_t", "mcnemar_exact")
        values, notes = self._collect(rows, endpoint, paired, policy)
        info.update(notes)
        if method in ("welch_t", "cluster_mean_t"):
            x, y = self._two_groups(values, assignments, arms)
            floor = m.min_clusters_per_arm if method == "cluster_mean_t" else m.min_units_per_arm
            info["independent_units_per_arm"] = {arms[0]: len(x), arms[1]: len(y)}
            if len(x) < floor or len(y) < floor:
                raise StatisticalAssumptionError("Too few independent units per arm for a variance estimate", context={"minimum": floor})
            mx, my = float(np.mean(x)), float(np.mean(y))
            vx, vy = float(np.var(x, ddof=1)) / len(x), float(np.var(y, ddof=1)) / len(y)
            se = math.sqrt(vx + vy)
            if se == 0.0:
                raise StatisticalAssumptionError("Both groups have zero variance: the sampling distribution is degenerate and inference is undefined")
            df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
            info.update(groups={arms[0]: self._desc(x), arms[1]: self._desc(y)}, df=df,
                        assumptions=["independent units within and between arms", "approximately normal group means (CLT); unequal variances allowed", *(["cluster means are the independent replicates; unweighted"] if method == "cluster_mean_t" else [])])
            if min(len(x), len(y)) < 15:
                info.setdefault("warnings", []).append("fewer than 15 units in an arm: the t interval relies on approximate normality of the outcome")
            return {"inference": TInference(my - mx, se, df), "info": info}
        if method == "two_proportion_newcombe":
            x, y = self._two_groups(values, assignments, arms)
            if any(v not in (0.0, 1.0) for v in x + y):
                raise StatisticalAssumptionError("Binary endpoint contains values other than 0 and 1")
            if len(x) < m.min_units_per_arm or len(y) < m.min_units_per_arm:
                raise StatisticalAssumptionError("Too few independent units per arm", context={"minimum": m.min_units_per_arm})
            info.update(independent_units_per_arm={arms[0]: len(x), arms[1]: len(y)}, groups={arms[0]: {"n": len(x), "events": int(sum(x)), "proportion": sum(x) / len(x)}, arms[1]: {"n": len(y), "events": int(sum(y)), "proportion": sum(y) / len(y)}},
                        assumptions=["independent units", "Newcombe hybrid-score interval; p-values by interval inversion"])
            return {"inference": NewcombeInference(int(sum(y)), len(y), int(sum(x)), len(x)), "info": info}
        if method in ("paired_t", "mcnemar_exact"):
            units = sorted({u for (u, _a) in values})
            d, ca, tr = [], [], []
            for u in units:
                if (u, arms[0]) in values and (u, arms[1]) in values:
                    ca.append(values[(u, arms[0])]); tr.append(values[(u, arms[1])]); d.append(tr[-1] - ca[-1])
            info["independent_units_per_arm"] = {"pairs": len(d)}
            info["pairs_dropped_incomplete"] = len(units) - len(d)
            if len(d) < m.min_pairs:
                raise StatisticalAssumptionError("Too few complete pairs", context={"minimum": m.min_pairs})
            if endpoint_type == "binary":
                if any(v not in (0.0, 1.0) for v in ca + tr):
                    raise StatisticalAssumptionError("Binary endpoint contains values other than 0 and 1")
                if method == "paired_t" and len(d) < m.paired_binary_min_pairs:
                    raise StatisticalAssumptionError("Paired binary differences need more pairs for the normal approximation", context={"minimum": m.paired_binary_min_pairs})
                if method == "mcnemar_exact":
                    b = sum(1 for a, c in zip(tr, ca) if a == 1 and c == 0)
                    c_ = sum(1 for a, c in zip(tr, ca) if a == 0 and c == 1)
                    info.update(groups={"discordant_treatment_wins": b, "discordant_comparator_wins": c_, "pairs": len(d)}, assumptions=["independent pairs", "exact conditional test on discordant pairs; interval is a normal approximation"])
                    return {"inference": ExactSignInference(b, c_, len(d)), "info": info}
            dm = float(np.mean(d))
            sd = float(np.std(d, ddof=1))
            if sd == 0.0:
                raise StatisticalAssumptionError("All within-unit differences are identical: the standard error is zero and inference is undefined")
            info.update(groups={"differences": self._desc(d), arms[0]: self._desc(ca), arms[1]: self._desc(tr)}, df=len(d) - 1,
                        assumptions=["independent units", "approximately normal within-unit differences", "no carry-over between conditions (by design)"])
            return {"inference": TInference(dm, sd / math.sqrt(len(d)), len(d) - 1), "info": info, "stream": d}
        if method == "blocked_paired_t":
            blocks: dict[Any, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            for u, v in values.items():
                a = assignments.get(u)
                if a and a.get("arm") in arms:
                    blocks[a.get("stratum")][a["arm"]].append(v)
            diffs = [float(np.mean(b[arms[1]]) - np.mean(b[arms[0]])) for b in blocks.values() if b.get(arms[0]) and b.get(arms[1])]
            info.update(independent_units_per_arm={"blocks": len(diffs)}, blocks_dropped_incomplete=len(blocks) - len(diffs))
            if len(diffs) < m.min_pairs:
                raise StatisticalAssumptionError("Too few complete blocks", context={"minimum": m.min_pairs})
            sd = float(np.std(diffs, ddof=1))
            if sd == 0.0:
                raise StatisticalAssumptionError("All block differences are identical: inference is undefined")
            info.update(groups={"block_differences": self._desc(diffs)}, df=len(diffs) - 1,
                        assumptions=["blocks are the independent replicates", "equal weight per block", "approximately normal block differences"])
            return {"inference": TInference(float(np.mean(diffs)), sd / math.sqrt(len(diffs)), len(diffs) - 1), "info": info}
        raise UnsupportedDesignError("Unsupported method", context={"method": method})

    @staticmethod
    def _desc(x: Sequence[float]) -> dict[str, Any]:
        n = len(x)
        return {"n": n, "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if n > 1 else None}

    def _factorial(self, rows: Sequence[Mapping[str, Any]], assignments: Mapping[str, Mapping[str, Any]], endpoint: str, policy: str, spec: Any, info: dict[str, Any]) -> dict[str, Any]:
        if spec is None or spec.factorial is None:
            raise InvalidProtocolError("factorial_ols needs a factorial design")
        f = spec.factorial
        values, notes = self._collect(rows, endpoint, False, policy)
        info.update(notes)
        coded = self._designs.coded_matrix(f)
        cell_index = {label: i for i, label in enumerate(spec.arms)}
        xs, ys, cells = [], [], defaultdict(int)
        for u, v in values.items():
            a = assignments.get(u, {}).get("arm")
            if a in cell_index:
                xs.append(coded[cell_index[a]]); ys.append(v); cells[a] += 1
        if not ys:
            raise StatisticalAssumptionError("No usable observations")
        if min(cells.values(), default=0) < self._s.designs.min_replicates_per_cell or len(cells) < f.cells:
            raise StatisticalAssumptionError("Every cell needs the minimum number of replicates for a pure-error estimate", context={"cells_observed": len(cells), "cells": f.cells})
        alias = self._designs.aliasing(f)
        X = np.array(xs, float)
        names = [f.factors[i][0] for i in range(f.k)]
        columns, labels = [np.ones(len(ys))], ["intercept"]
        for i in range(f.k):
            columns.append(X[:, i]); labels.append(names[i])
        interactions = bool(alias["two_factor_interactions_estimable"]) and f.p == 0 and f.cells > f.k + 1
        if interactions:
            for i in range(f.k):
                for j in range(i + 1, f.k):
                    columns.append(X[:, i] * X[:, j]); labels.append(f"{names[i]}:{names[j]}")
        A = np.column_stack(columns)
        y = np.array(ys, float)
        df = len(y) - A.shape[1]
        if df < 1:
            raise StatisticalAssumptionError("No residual degrees of freedom for the factorial model")
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        s2 = float(resid @ resid) / df
        if s2 == 0.0:
            raise StatisticalAssumptionError("Zero residual variance: effects have no standard error")
        cov = s2 * np.linalg.inv(A.T @ A)
        effects = {labels[i]: TInference(2 * float(beta[i]), 2 * math.sqrt(float(cov[i, i])), df) for i in range(1, len(labels))}
        info.update(model_terms=labels[1:], residual_df=df, residual_sd=math.sqrt(s2), aliasing=alias,
                    assumptions=["independent runs", "equal error variance across cells", "effects are mean(high) - mean(low) under +/-1 coding"] + ([] if interactions else ["two-factor interactions are not estimated (aliased or no spare degrees of freedom)"]))
        return {"effects": effects, "info": info}

    # ------------------------------------------------------------------ hypothesis evaluation
    def decide(self, inference: Any, *, kind: HypothesisType, direction: str, delta: float, alpha: float, adjusted: bool, p_adjust: Any | None = None) -> dict[str, Any]:
        """Typed outcome from an inference object. ``p_adjust(p)`` maps the decision p-value to its multiplicity-adjusted value."""
        s = -1.0 if direction == "less" else 1.0
        adj = p_adjust or (lambda p: p)
        eff = s * inference.effect

        def greater(shift: float) -> float:   # p-value for H1: oriented effect > shift
            return inference.p_greater(s * shift) if s > 0 else inference.p_less(-shift)

        def less(shift: float) -> float:      # p-value for H1: oriented effect < shift
            return inference.p_less(s * shift) if s > 0 else inference.p_greater(-shift)

        out: dict[str, Any] = {"oriented_effect": eff, "direction": direction, "smallest_effect": delta}
        if kind is HypothesisType.SUPERIORITY:
            p = greater(delta)
            p0 = greater(0.0)
            out.update(test="oriented effect > smallest meaningful effect", p_value=p, p_value_vs_zero=p0)
            pa = adj(p)
            if pa <= alpha:
                decision = Decision.SUPPORTED
            elif delta > 0 and adj(p0) <= alpha:
                decision = Decision.SIGNIFICANT_PRACTICALLY_UNCERTAIN
            elif delta > 0 and less(delta) <= alpha:
                decision = Decision.EVIDENCE_AGAINST_MEANINGFUL_EFFECT
            else:
                decision = Decision.INCONCLUSIVE
            out["p_value_evidence_against_meaningful_effect"] = less(delta) if delta > 0 else None
        elif kind is HypothesisType.NON_INFERIORITY:
            p = greater(-delta)
            out.update(test="oriented effect > -margin", p_value=p)
            decision = Decision.NON_INFERIOR if adj(p) <= alpha else Decision.INCONCLUSIVE
        elif kind is HypothesisType.EQUIVALENCE:
            p_lo, p_hi = inference.p_greater(-delta), inference.p_less(delta)
            p = max(p_lo, p_hi)
            out.update(test="TOST: effect > -margin and effect < margin", p_value=p, p_lower=p_lo, p_upper=p_hi)
            decision = Decision.EQUIVALENT if adj(p) <= alpha else Decision.INCONCLUSIVE
        else:
            pg, pl = inference.p_greater(0.0), inference.p_less(0.0)
            p = min(1.0, 2 * min(pg, pl))
            out.update(test="effect != 0 (two-sided)", p_value=p)
            if adj(p) <= alpha:
                decision = Decision.SUPPORTED if delta == 0 or abs(inference.effect) >= delta else Decision.SIGNIFICANT_PRACTICALLY_UNCERTAIN
                lo, hi = inference.ci(1 - alpha)
                if delta > 0 and min(abs(lo), abs(hi)) < delta and lo * hi > 0:
                    decision = Decision.SIGNIFICANT_PRACTICALLY_UNCERTAIN
            else:
                lo, hi = inference.ci(1 - alpha)
                decision = Decision.EVIDENCE_AGAINST_MEANINGFUL_EFFECT if delta > 0 and -delta < lo and hi < delta else Decision.INCONCLUSIVE
        out["decision"] = decision
        out["adjusted_p_value"] = adj(out["p_value"])
        return out

    # ------------------------------------------------------------------ complete analysis
    def analyze(self, *, protocol: Mapping[str, Any], hypothesis: Any, endpoints: Mapping[str, Any], design_spec: Any, rows: Sequence[Mapping[str, Any]],
                assignments: Mapping[str, Mapping[str, Any]], validity: Mapping[str, Any], mode: AnalysisMode, evidence_kind: str) -> dict[str, Any]:
        plan = protocol["analysis"]
        design = design_spec.kind
        arms = design_spec.arms
        primary = endpoints[hypothesis.estimand.endpoint]
        policy = plan.get("duplicate_unit_policy", "reject")
        alpha = float(plan.get("alpha", self._s.defaults.alpha))
        conf = float(plan.get("confidence_level", self._s.defaults.confidence_level))
        report: dict[str, Any] = {
            "mode": mode.value, "evidence_kind": evidence_kind, "design": design, "estimand": hypothesis.estimand.to_dict(), "hypothesis_type": hypothesis.kind.value,
            "alpha": alpha, "confidence_level": conf, "validity": {"max_severity": validity["max_severity"], "findings": validity["findings"], "counts": validity["counts"]},
            "method_notes": [], "decision": None, "not_accepting_null": "A non-significant result is never reported as acceptance of the null hypothesis.",
        }
        if validity["blocking"]:
            report.update(decision=Decision.INVALID.value, reason="critical validity findings: no trustworthy inference can be reported", results=[])
            return report
        stopping = protocol.get("stopping", {"kind": "fixed_horizon"})
        if stopping["kind"] != "fixed_horizon":
            return self._sequential_report(report, stopping, hypothesis, rows, assignments, arms, primary, policy, validity)
        # family of endpoints
        family = list(plan["multiplicity"]["family"]) if "multiplicity" in plan else [primary.name]
        method_name = plan.get("method", "auto")
        results: list[dict[str, Any]] = []
        try:
            for name in family:
                ep = endpoints[name]
                m = self.select_method(design, ep.type.value, method_name if name == primary.name else None)
                est = self.estimate(method=m, design=design, arms=arms, rows=rows, assignments=assignments, endpoint=name, endpoint_type=ep.type.value, policy=policy, factorial=design_spec)
                if "effects" in est:
                    for label, inf in est["effects"].items():
                        results.append({"endpoint": name, "term": label, "inference": inf, "info": est["info"], "method": m, "is_primary": name == primary.name and label == hypothesis.intervention})
                else:
                    results.append({"endpoint": name, "term": None, "inference": est["inference"], "info": est["info"], "method": m, "is_primary": name == primary.name, "stream": est.get("stream")})
        except StatisticalAssumptionError as exc:
            report.update(decision=Decision.UNSUPPORTED.value, reason=str(exc.message if hasattr(exc, "message") else exc)[:200], results=[])
            return report
        mult = plan.get("multiplicity", {"method": "holm", "error_control": "fwer", "dependence_assumption": "none"})
        method_mult = mult["method"]
        if method_mult == "benjamini_hochberg" and not (mult.get("error_control") == "fdr" and mult.get("dependence_assumption") in ("independent", "positive_dependence")):
            raise StatisticalAssumptionError("Benjamini-Hochberg requires a declared FDR objective and an independence or positive-dependence assumption")
        if method_mult in ("holm", "bonferroni") and mult.get("error_control", "fwer") != "fwer":
            raise StatisticalAssumptionError("Holm and Bonferroni control the familywise error rate")
        decisions = []
        for r in results:
            ep = endpoints[r["endpoint"]]
            if r["is_primary"]:
                kind, direction, delta = hypothesis.kind, hypothesis.direction, hypothesis.smallest_effect
            else:
                direction = ep.direction
                kind = HypothesisType.SUPERIORITY if direction in ("greater", "less") else HypothesisType.TWO_SIDED
                delta = 0.0
            decisions.append(self.decide(r["inference"], kind=kind, direction=direction, delta=delta, alpha=alpha, adjusted=False))
        adjusted = adjust_pvalues([d["p_value"] for d in decisions], method_mult)
        m_family = len(results)
        level = 1 - (1 - conf) / m_family
        final = []
        for r, d, padj in zip(results, decisions, adjusted):
            ep = endpoints[r["endpoint"]]
            primary_flag = r["is_primary"]
            kind, direction, delta = (hypothesis.kind, hypothesis.direction, hypothesis.smallest_effect) if primary_flag else (HypothesisType.SUPERIORITY if ep.direction in ("greater", "less") else HypothesisType.TWO_SIDED, ep.direction, 0.0)
            dd = self.decide(r["inference"], kind=kind, direction=direction, delta=delta, alpha=alpha, adjusted=True, p_adjust=lambda p, padj=padj, raw=d["p_value"]: padj if p == raw else min(1.0, p * (padj / raw if raw > 0 else 1.0)))
            lo, hi = r["inference"].ci(level)
            item = {
                "endpoint": r["endpoint"], "term": r["term"], "is_primary": primary_flag, "method": r["method"], "unit": ep.unit,
                "effect": r["inference"].effect, "standard_error": r["inference"].se, "ci": [lo, hi], "ci_level": level,
                "effect_size": self._standardized(r), "p_value": d["p_value"], "adjusted_p_value": padj, "multiplicity": {"method": method_mult, "family_size": m_family},
                "decision": dd["decision"].value, "test": dd["test"], "oriented_effect": dd["oriented_effect"],
                "practical": self._practical(dd, delta, direction), "assumptions": r["info"].get("assumptions", []), "warnings": r["info"].get("warnings", []),
                "counts": {k: v for k, v in r["info"].items() if k in ("independent_units_per_arm", "groups", "pairs_dropped_incomplete", "blocks_dropped_incomplete", "rows_without_usable_value", "units_aggregated", "residual_df", "df")},
                "undeclared_extras": None,
            }
            final.append(item)
        primary_item = next(i for i in final if i["is_primary"])
        decision = Decision(primary_item["decision"])
        if validity["compromised"] and mode is AnalysisMode.CONFIRMATORY and decision not in (Decision.INVALID, Decision.UNSUPPORTED, Decision.INCONCLUSIVE):
            report["downgraded_from"] = decision.value
            report["downgrade_reason"] = "major validity findings undermine a confirmatory claim; the statistics are reported but not claimable"
            decision = Decision.INCONCLUSIVE
        report.update(decision=decision.value, results=final, primary=primary_item)
        report["decision_rule"] = primary_item["test"]
        return report

    @staticmethod
    def _standardized(r: Mapping[str, Any]) -> dict[str, Any] | None:
        groups = r["info"].get("groups") or {}
        arms = [k for k, v in groups.items() if isinstance(v, dict) and v.get("sd") is not None and "n" in v]
        if r["method"] in ("welch_t", "cluster_mean_t") and len(arms) == 2:
            a, b = groups[arms[0]], groups[arms[1]]
            sp = math.sqrt(((a["n"] - 1) * a["sd"] ** 2 + (b["n"] - 1) * b["sd"] ** 2) / (a["n"] + b["n"] - 2))
            if sp > 0:
                d = r["inference"].effect / sp
                j = 1 - 3 / (4 * (a["n"] + b["n"]) - 9)
                return {"name": "hedges_g", "value": d * j}
        if r["method"] in ("paired_t", "blocked_paired_t"):
            dif = groups.get("differences") or groups.get("block_differences")
            if dif and dif.get("sd"):
                return {"name": "cohen_dz", "value": dif["mean"] / dif["sd"]}
        return None

    @staticmethod
    def _practical(dd: Mapping[str, Any], delta: float, direction: str) -> dict[str, Any]:
        d = Decision(dd["decision"] if isinstance(dd["decision"], str) else dd["decision"].value)
        return {"smallest_effect": delta, "statement": {
            Decision.SUPPORTED: "statistically and practically relevant (the interval clears the smallest meaningful effect)",
            Decision.SIGNIFICANT_PRACTICALLY_UNCERTAIN: "statistically significant, but the data do not show the effect reaches the smallest meaningful effect",
            Decision.EVIDENCE_AGAINST_MEANINGFUL_EFFECT: "evidence that any effect is smaller than the smallest meaningful effect",
            Decision.NON_INFERIOR: "non-inferior within the predeclared margin", Decision.EQUIVALENT: "equivalent within the predeclared margin (valid TOST)",
            Decision.INCONCLUSIVE: "inconclusive: neither the effect nor its absence is established",
        }.get(d, "not established")}

    def sequential_stream(self, stopping: Mapping[str, Any], direction: str, rows: Sequence[Mapping[str, Any]], arms: Sequence[str], endpoint: str, policy: str) -> list[float]:
        """Per-unit within-pair difference scores in arrival order (ties are dropped for SPRT-Bernoulli: they carry no information)."""
        values, _ = self._collect(sorted(rows, key=lambda r: r.get("index", 0)), endpoint, True, policy)
        order: dict[str, int] = {}
        for r in rows:
            order.setdefault(r["unit_id"], r.get("index", len(order)))
        stream: list[float] = []
        for u in sorted({u for (u, _a) in values}, key=lambda u: order.get(u, 0)):
            if (u, arms[0]) in values and (u, arms[1]) in values:
                diff = values[(u, arms[1])] - values[(u, arms[0])]
                if stopping["kind"] == "sprt_bernoulli":
                    if diff == 0:
                        continue
                    diff = 1.0 if diff > 0 else 0.0
                stream.append(diff if direction != "less" or stopping["kind"] == "sprt_bernoulli" else -diff)
        return stream

    def _sequential_report(self, report: dict[str, Any], stopping: Mapping[str, Any], hypothesis: Any, rows: Sequence[Mapping[str, Any]], assignments: Mapping[str, Mapping[str, Any]],
                           arms: Sequence[str], primary: Any, policy: str, validity: Mapping[str, Any]) -> dict[str, Any]:
        """Stream of per-pair difference scores (paired design, arrival order); the prespecified sequential rule decides."""
        stream = self.sequential_stream(stopping, hypothesis.direction, rows, arms, primary.name, policy)
        outcome = self._seq.evaluate(stopping, stream)
        d = outcome["decision"]
        decision = {"reject_h0": Decision.SUPPORTED, "reject_h0_greater": Decision.SUPPORTED, "reject_h0_less": Decision.EVIDENCE_AGAINST_MEANINGFUL_EFFECT,
                    "accept_h0_boundary": Decision.EVIDENCE_AGAINST_MEANINGFUL_EFFECT}.get(d, Decision.INCONCLUSIVE)
        if validity["compromised"] and report["mode"] == "confirmatory" and decision is not Decision.INCONCLUSIVE:
            report["downgraded_from"], decision = decision.value, Decision.INCONCLUSIVE
        report.update(decision=decision.value, sequential=outcome, results=[], decision_rule="prespecified sequential rule; no fixed-horizon p-value")
        report["method_notes"].append("Sequential inference: only the stopping rule's error bounds apply; ordinary p-values from repeated looks are never reported.")
        return report

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def markdown(report: Mapping[str, Any], title: str = "Experiment report") -> str:
        lines = [f"# {title}", "", f"- **Decision:** `{report.get('decision')}`  |  **Mode:** {report.get('mode')}  |  **Evidence:** {report.get('evidence_kind')}",
                 f"- **Design:** {report.get('design')}  |  **Hypothesis:** {report.get('hypothesis_type')}  |  alpha = {fmt(report.get('alpha'))}  |  CI level = {fmt(report.get('confidence_level'))}"]
        if report.get("reason"):
            lines.append(f"- **Reason:** {report['reason']}")
        if report.get("downgrade_reason"):
            lines.append(f"- **Downgraded from `{report.get('downgraded_from')}`:** {report['downgrade_reason']}")
        lines += ["", report.get("not_accepting_null", ""), ""]
        res = report.get("results") or []
        if res:
            lines += ["## Estimates", "", markdown_table(["endpoint", "term", "method", "effect", "CI", "p (adj.)", "decision"],
                      [[r["endpoint"], r.get("term") or "", r["method"], r["effect"], f"[{fmt(r['ci'][0])}, {fmt(r['ci'][1])}]", f"{fmt(r['p_value'])} ({fmt(r['adjusted_p_value'])})", r["decision"]] for r in res]), ""]
            for r in res:
                if r["is_primary"]:
                    lines += [f"**Practical relevance:** {r['practical']['statement']}.", "", "Independent units / counts: `" + str(json_safe(r["counts"].get("independent_units_per_arm"))) + "`", "",
                              "Assumptions: " + "; ".join(r["assumptions"]), ""]
        if report.get("sequential"):
            s = report["sequential"]
            lines += ["## Sequential result", "", f"- method `{s['method']}`, decision `{s['decision']}`, n used {s['n_used']}", f"- error bounds: {s['error_bounds']}", f"- {s['interpretation']}", ""]
        lines += ["## Validity", "", markdown_table(["code", "severity", "message"], [[f["code"], f["severity"], f["message"]] for f in report["validity"]["findings"]]), ""]
        return "\n".join(lines)


__all__ = ["Analyzer", "ExactSignInference", "NewcombeInference", "TInference", "adjust_pvalues"]

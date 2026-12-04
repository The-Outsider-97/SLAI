"""Sample-size, power, minimum-detectable-effect and precision justification (Lakens 2022).

Every computation requires an *explicit, sourced* variance input: a standard deviation (or baseline rate) with its
``source`` (pilot, historical, literature, prior_run) or a ``sensitivity`` range.  No baseline variance is invented;
a missing one is rejected.  Defaults are never substituted for a confirmatory justification.

Exact mathematics (SciPy): the equal-variance two-sample and the paired/cluster-mean t tests use the *noncentral t*
distribution, the one-sample (paired) test uses ``ncp = d*sqrt(n)/sd_diff`` with ``n-1`` df, and a cluster design is
planned at cluster level with the variance of a cluster mean ``sd^2 * (icc + (1-icc)/m)`` (equal cluster size ``m``),
exactly the analysis used for ``cluster_mean_t``.  Two independent proportions use the standard normal approximation with
the pooled variance under H0 and the unpooled variance under H1; it is an *approximation* and is reported as such (tests
compare it with exact Monte Carlo power of the analysis procedure).  Planning assumes equal variances in the two arms;
the Welch analysis is robust to that, and a sensitivity table is available.
"""
from __future__ import annotations

__version__ = "2.5.0"

import math

from collections.abc import Mapping
from typing import Any, Callable

from ..experimentation_types import ExperimentationSettings
from ..utils.experimentation_errors import InvalidProtocolError, UnsupportedDesignError
from ..utils.experimentation_helpers import fields, integer, number, one_of, scipy_stats, sequence, text

_SOURCES = ("pilot", "historical", "literature", "prior_run", "sensitivity")
_REQUEST_REQUIRED = ("design", "outcome", "alpha", "alternative", "solve")
_REQUEST_OPTIONAL = ("power", "effect", "variance", "baseline_rate", "allocation_ratio", "cluster", "n_per_arm", "half_width",
                     "confidence_level", "budget_units", "sensitivity_points")


class PowerAnalyzer:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings

    # ------------------------------------------------------------------ public API
    def estimate(self, raw: Any) -> dict[str, Any]:
        req = fields(raw, _REQUEST_REQUIRED, _REQUEST_OPTIONAL, "sample_size")
        d = self._s.defaults
        design = one_of(req["design"], ("two_arm", "paired", "blocked", "cluster"), "design")
        outcome = one_of(req["outcome"], ("continuous", "binary"), "outcome")
        alpha = number(req["alpha"], d.alpha_min, d.alpha_max, "alpha")
        sided = one_of(req["alternative"], ("two_sided", "one_sided"), "alternative")
        solve = one_of(req["solve"], ("n", "power", "mde", "precision"), "solve")
        if design == "blocked" and outcome == "binary" or design == "cluster" and outcome == "binary" and "cluster" not in req:
            raise UnsupportedDesignError("Binary outcomes in blocked/cluster designs need an explicit cluster-level plan", context={"design": design})
        if outcome == "binary" and design == "paired":
            raise UnsupportedDesignError("Paired binary sample sizes are not implemented; use the continuous paired plan on the difference scores")
        ratio = [integer(r, 1, 100, "allocation_ratio") for r in sequence(req.get("allocation_ratio", [1, 1]), 2, 2, "allocation_ratio")]
        if design != "two_arm" and ratio != [1, 1]:
            raise InvalidProtocolError("Only a two-arm design supports unequal allocation")
        power_fn, ctx = self._model(design, outcome, req, ratio, alpha, sided)
        out: dict[str, Any] = {"design": design, "outcome": outcome, "alpha": alpha, "alternative": sided, "solve": solve,
                               "method": ctx["method"], "assumptions": ctx["assumptions"], "warnings": list(ctx["warnings"])}
        if solve == "n":
            target = number(req.get("power"), d.power_min, d.power_max, "power") if "power" in req else self._missing("power")
            n = self._solve_n(power_fn, target)
            out.update(self._size(n, ctx, ratio), target_power=target, achieved_power=power_fn(n), justification="power")
        elif solve == "power":
            n = integer(req.get("n_per_arm") if "n_per_arm" in req else self._missing("n_per_arm"), 2, self._s.power.max_n_per_arm, "n_per_arm")
            out.update(self._size(n, ctx, ratio), achieved_power=power_fn(n), justification="power_for_fixed_n")
        elif solve == "mde":
            n = integer(req.get("n_per_arm") if "n_per_arm" in req else self._missing("n_per_arm"), 2, self._s.power.max_n_per_arm, "n_per_arm")
            target = number(req.get("power"), d.power_min, d.power_max, "power") if "power" in req else self._missing("power")
            out.update(self._size(n, ctx, ratio), target_power=target, minimum_detectable_effect=self._mde(design, outcome, req, ratio, alpha, sided, n, target),
                       justification="minimum_detectable_effect")
        else:
            out.update(self._precision(design, outcome, req, ratio, alpha, ctx))
        if "budget_units" in req:
            budget = integer(req["budget_units"], 2, self._s.protocol.max_units, "budget_units")
            total = out.get("total_units")
            out["feasible"] = total is not None and total <= budget
            if total is not None and total > budget:
                out["warnings"].append(f"required total units ({total}) exceed the budget ({budget}): the study is infeasible as specified")
        if "sensitivity_points" in req or ctx.get("sd_range"):
            out["sensitivity"] = self._sensitivity(design, outcome, req, ratio, alpha, sided, solve)
        return out

    # ------------------------------------------------------------------ model construction
    @staticmethod
    def _missing(name: str) -> Any:
        raise InvalidProtocolError("Required input is missing", context={"field": name})

    def _variance(self, req: Mapping[str, Any], paired: bool) -> tuple[float | None, tuple[float, float] | None, dict[str, Any]]:
        v = fields(req.get("variance", None) if "variance" in req else self._missing("variance"), ["source"],
                   ["sd", "sd_range", "sd_diff", "correlation", "reference"], "variance")
        source = one_of(v["source"], _SOURCES, "variance.source")
        info = {"source": source, "reference": text(v.get("reference", "not given"), "variance.reference", 200)}
        if source == "sensitivity":
            rng = sequence(v.get("sd_range") if "sd_range" in v else self._missing("variance.sd_range"), 2, 2, "variance.sd_range")
            lo, hi = number(rng[0], 1e-300, 1e300, "sd_range"), number(rng[1], 1e-300, 1e300, "sd_range")
            if lo >= hi:
                raise InvalidProtocolError("sd_range must be increasing")
            return None, (lo, hi), info
        if paired:
            if "sd_diff" in v:
                sd = number(v["sd_diff"], 1e-300, 1e300, "variance.sd_diff")
            elif "sd" in v and "correlation" in v:
                rho = number(v["correlation"], -1.0, 0.999999, "variance.correlation")
                sd = number(v["sd"], 1e-300, 1e300, "variance.sd") * math.sqrt(2.0 * (1.0 - rho))
            else:
                raise InvalidProtocolError("A paired plan needs sd_diff, or sd with the within-pair correlation")
            return sd, None, info
        if "sd" not in v:
            raise InvalidProtocolError("variance.sd is required (with its source); no baseline variance is invented")
        return number(v["sd"], 1e-300, 1e300, "variance.sd"), None, info

    def _model(self, design: str, outcome: str, req: Mapping[str, Any], ratio: list[int], alpha: float, sided: str):
        st = scipy_stats()
        one_sided = sided == "one_sided"
        warnings: list[str] = []
        if outcome == "binary":
            p0 = number(req["baseline_rate"] if "baseline_rate" in req else self._missing("baseline_rate"), 1e-9, 1 - 1e-9, "baseline_rate")
            needs_effect = req.get("solve") in ("n", "power")
            effect = number(req["effect"] if "effect" in req else self._missing("effect"), 1e-9, 1.0, "effect") if needs_effect else min(0.01, (1 - p0) / 2)
            p1 = p0 + effect
            if p1 >= 1.0:
                raise InvalidProtocolError("baseline_rate + effect must stay below 1: the requested effect is impossible")
            r = ratio[1] / ratio[0]
            zc = st.norm.ppf(1 - alpha) if one_sided else st.norm.ppf(1 - alpha / 2)

            def power(n: int) -> float:
                n1, n2 = n, math.ceil(r * n)
                pbar = (n1 * p0 + n2 * p1) / (n1 + n2)
                se0 = math.sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n2))
                se1 = math.sqrt(p0 * (1 - p0) / n1 + p1 * (1 - p1) / n2)
                up = st.norm.sf((zc * se0 - effect) / se1)
                return float(up if one_sided else up + st.norm.cdf((-zc * se0 - effect) / se1))

            return power, {"method": "two_proportions_normal_approximation", "n_arm2_factor": r, "warnings": warnings,
                           "assumptions": [f"baseline rate {p0:g} (user supplied), effect {effect:g} as a risk difference", "normal approximation: reported power is approximate; verify by simulation for small n or extreme rates"],
                           "units": "units"}
        needs_effect = req.get("solve") in ("n", "power")
        effect = number(req["effect"] if "effect" in req else self._missing("effect"), 1e-300, 1e300, "effect") if needs_effect else 1.0
        paired = design in ("paired", "blocked")
        sd, sd_range, info = self._variance(req, paired)
        ctx: dict[str, Any] = {"warnings": warnings, "assumptions": [f"variance source: {info['source']} ({info['reference']})"], "sd_range": sd_range}
        if sd is None:
            sd = sd_range[1]  # type: ignore[index]
            warnings.append("variance is a sensitivity range: the point result uses the largest standard deviation (conservative)")
        cluster = None
        if design == "cluster":
            c = fields(req.get("cluster") if "cluster" in req else self._missing("cluster"), ["mean_cluster_size", "icc"], ["icc_source"], "cluster")
            m = number(c["mean_cluster_size"], 1.0, 1e9, "cluster.mean_cluster_size")
            icc = number(c["icc"], 0.0, self._s.power.icc_max, "cluster.icc")
            cluster = (m, icc)
            sd = sd * math.sqrt(icc + (1.0 - icc) / m)
            ctx["design_effect"] = 1.0 + (m - 1.0) * icc
            ctx["assumptions"].append(f"equal clusters of {m:g}, ICC {icc:g} ({c.get('icc_source', 'source not given')}); analysis unit = cluster mean")
            ctx["cluster"] = cluster
        r = 1.0 if paired else ratio[1] / ratio[0]
        ctx["n_arm2_factor"] = r
        ctx["method"] = "paired_t_noncentral" if paired else ("cluster_mean_t_noncentral" if cluster else "two_sample_t_noncentral")
        ctx["effect"], ctx["sd_effective"] = effect, sd

        def power_n(n: int, eff: float | None = None, sd_eff: float | None = None) -> float:
            e, s = (effect if eff is None else eff), (sd if sd_eff is None else sd_eff)
            if paired:
                df, ncp = n - 1, e * math.sqrt(n) / s
            else:
                n1, n2 = n, math.ceil(r * n)
                df, ncp = n1 + n2 - 2, e / (s * math.sqrt(1 / n1 + 1 / n2))
            if df < 1:
                return 0.0
            if one_sided:
                return float(st.nct.sf(st.t.ppf(1 - alpha, df), df, ncp))
            tc = st.t.ppf(1 - alpha / 2, df)
            return float(st.nct.sf(tc, df, ncp) + st.nct.cdf(-tc, df, ncp))

        ctx["power_fn"] = power_n
        return power_n, ctx

    # ------------------------------------------------------------------ solving
    def _solve_n(self, power: Callable[[int], float], target: float) -> int:
        cap = self._s.power.max_n_per_arm
        lo, hi = 2, 4
        while power(hi) < target:
            lo, hi = hi, hi * 2
            if hi > cap:
                raise InvalidProtocolError("The requested power is not attainable within the configured sample-size ceiling", context={"ceiling": cap})
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if power(mid) < target else (lo, mid)
        return hi if power(lo) < target else lo

    def _size(self, n: int, ctx: Mapping[str, Any], ratio: list[int]) -> dict[str, Any]:
        r = ctx.get("n_arm2_factor", 1.0)
        n2 = n if ctx["method"] == "paired_t_noncentral" else math.ceil(r * n)
        cluster = ctx.get("cluster")
        out: dict[str, Any] = {"n_per_arm": n, "n_arm2": n2, "total_units": n + n2 if ctx["method"] != "paired_t_noncentral" else n}
        if cluster:
            out.update(unit="clusters", design_effect=ctx["design_effect"], individuals_per_arm=int(math.ceil(n * cluster[0])))
        elif ctx["method"] == "paired_t_noncentral":
            out.update(unit="pairs_or_blocks", n_pairs=n)
        return out

    def _mde(self, design: str, outcome: str, req: Mapping[str, Any], ratio: list[int], alpha: float, sided: str, n: int, target: float) -> float:
        from scipy.optimize import brentq  # type: ignore

        if outcome == "binary":
            p0 = number(req["baseline_rate"] if "baseline_rate" in req else self._missing("baseline_rate"), 1e-9, 1 - 1e-9, "baseline_rate")

            def f(eff: float) -> float:
                r2 = {**req, "effect": eff, "solve": "power"}
                return self._model(design, outcome, r2, ratio, alpha, sided)[0](n) - target

            hi = (1 - p0) * (1 - 1e-9)
            if f(hi) < 0:
                raise InvalidProtocolError("No risk difference is detectable at this sample size and power")
            return float(brentq(f, 1e-9, hi, xtol=1e-12))
        power_n = self._model(design, outcome, {**req, "effect": 1.0, "solve": "power"}, ratio, alpha, sided)[1]["power_fn"]
        sd = self._model(design, outcome, {**req, "effect": 1.0, "solve": "power"}, ratio, alpha, sided)[1]["sd_effective"]
        f = lambda eff: power_n(n, eff=eff) - target  # noqa: E731
        hi = sd
        while f(hi) < 0:
            hi *= 2
            if hi > 1e12 * sd:
                raise InvalidProtocolError("Target power is not attainable at this sample size")
        return float(brentq(f, sd * 1e-9, hi, xtol=sd * 1e-12))

    def _precision(self, design: str, outcome: str, req: Mapping[str, Any], ratio: list[int], alpha: float, ctx: Mapping[str, Any]) -> dict[str, Any]:
        """Smallest n whose expected confidence-interval half-width is <= the requested half-width (no assurance level)."""
        if outcome != "continuous":
            raise UnsupportedDesignError("Precision planning is implemented for continuous outcomes only")
        st = scipy_stats()
        w = number(req["half_width"] if "half_width" in req else self._missing("half_width"), 1e-300, 1e300, "half_width")
        conf = number(req.get("confidence_level", 1 - alpha), 0.5, 0.999999, "confidence_level")
        sd = ctx["sd_effective"]
        paired = ctx["method"] == "paired_t_noncentral"
        r = ctx["n_arm2_factor"]

        def half(n: int) -> float:
            if paired:
                return float(st.t.ppf(1 - (1 - conf) / 2, n - 1) * sd / math.sqrt(n))
            n1, n2 = n, math.ceil(r * n)
            return float(st.t.ppf(1 - (1 - conf) / 2, n1 + n2 - 2) * sd * math.sqrt(1 / n1 + 1 / n2))

        lo, hi = 2, 4
        while half(hi) > w:
            lo, hi = hi, hi * 2
            if hi > self._s.power.max_n_per_arm:
                raise InvalidProtocolError("The requested precision is not attainable within the configured ceiling")
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if half(mid) <= w else (mid, hi)
        n = hi if half(lo) > w else lo
        return {**self._size(n, ctx, ratio), "expected_half_width": half(n), "target_half_width": w, "confidence_level": conf, "justification": "precision"}

    def _sensitivity(self, design: str, outcome: str, req: Mapping[str, Any], ratio: list[int], alpha: float, sided: str, solve: str) -> list[dict[str, Any]]:
        if outcome != "continuous" or solve not in ("n", "power"):
            return []
        v = dict(req.get("variance", {}))
        points = integer(req.get("sensitivity_points", 5), 2, self._s.power.sensitivity_max_points, "sensitivity_points")
        rng = v.get("sd_range") or [v.get("sd", v.get("sd_diff", 1.0)) * 0.5, v.get("sd", v.get("sd_diff", 1.0)) * 1.5]
        lo, hi = float(rng[0]), float(rng[1])
        rows = []
        for i in range(points):
            sd = lo + (hi - lo) * i / (points - 1)
            vv = {"source": "sensitivity" if "sd_range" in v else v.get("source", "sensitivity"), "sd_diff" if "sd_diff" in v else "sd": sd}
            if "sd_range" in v:
                vv = {"source": "pilot", "sd_diff" if design in ("paired", "blocked") else "sd": sd, "reference": "sensitivity grid"}
            r2 = {**req, "variance": vv}
            r2.pop("sensitivity_points", None)
            res = self.estimate(r2)
            rows.append({"sd": sd, "n_per_arm": res.get("n_per_arm"), "achieved_power": res.get("achieved_power")})
        return rows


__all__ = ["PowerAnalyzer"]

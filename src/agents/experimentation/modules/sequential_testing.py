"""Prespecified sequential inference: Wald's SPRT and a time-uniform confidence sequence.

Valid only for the assumptions stated here; there is **no** repeated fixed-horizon significance testing anywhere in this
subsystem, and an unsupported sequential request is rejected rather than approximated.

Wald SPRT (Wald 1945) for two *simple* hypotheses.  With log-likelihood ratio ``L_n = sum log(f1(x_i)/f0(x_i))``:
reject H0 when ``L_n >= log((1-beta)/alpha)``, accept H0 when ``L_n <= log(beta/(1-alpha))``.  The error probabilities
satisfy ``P0(reject) <= alpha`` and ``P1(accept) <= beta`` (Ville/Wald inequality); truncation at a prespecified
``max_samples`` can only *remove* crossings, so the bounds hold for the truncated test too (it returns "no decision").
Streams supported: Bernoulli (``sprt_bernoulli``; for a paired design the stream is the win indicator among discordant
pairs) and Gaussian with *known* variance (``sprt_normal_known_variance``; per-unit paired difference scores).

Confidence sequence (Howard, Ramdas, McAuliffe & Sekhon 2021; normal-mixture boundary, Robbins 1970).  For observations
in ``[lo, hi]`` the centred sum is sub-Gaussian with variance proxy ``v_t = t * ((hi-lo)/2)^2`` (Hoeffding's lemma).
The mixture over ``lambda ~ N(0, 1/rho)`` of the exponential supermartingales is
``M_t = sqrt(rho/(v_t+rho)) * exp(S_t^2 / (2 (v_t+rho)))`` with ``S_t = sum (x_i - mu)``; Ville's inequality gives
``P(exists t: M_t >= 1/alpha) <= alpha`` which is equivalent to
``|S_t| >= sqrt((v_t+rho) * (log((v_t+rho)/rho) + 2 log(1/alpha)))``.  Hence ``mean_t +/- u_t/t`` is a (1-alpha)
confidence sequence valid at *every* time simultaneously, so optional stopping does not inflate the error rate.  ``rho``
only tunes where the interval is tightest (Howard et al.'s heuristic below); validity holds for any ``rho > 0``.
"""
from __future__ import annotations

__version__ = "2.5.0"

import math

from collections.abc import Mapping, Sequence
from typing import Any

from ..experimentation_types import ExperimentationSettings
from ..utils.experimentation_errors import InvalidProtocolError, UnsupportedDesignError
from ..utils.experimentation_helpers import fields, finite_values, integer, number


class SequentialTester:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings

    # ------------------------------------------------------------------ rule parsing
    def parse(self, raw: Any) -> dict[str, Any]:
        """Validate a sequential stopping rule. Unknown or unsupported kinds are rejected."""
        kind = raw.get("kind") if isinstance(raw, Mapping) else None
        if kind == "fixed_horizon":
            fields(raw, ["kind"], [], "stopping")
            return {"kind": "fixed_horizon"}
        if kind not in self._s.sequential.supported:
            raise UnsupportedDesignError("Sequential method is not implemented and validated", context={"kind": str(kind)[:40]})
        sq = self._s.sequential
        if kind == "sprt_bernoulli":
            d = fields(raw, ["kind", "p0", "p1", "alpha", "beta", "max_samples"], [], "stopping")
            p0, p1 = number(d["p0"], 1e-9, 1 - 1e-9, "p0"), number(d["p1"], 1e-9, 1 - 1e-9, "p1")
            if p0 == p1:
                raise InvalidProtocolError("SPRT hypotheses must differ")
            rule = {"kind": kind, "p0": p0, "p1": p1}
        elif kind == "sprt_normal_known_variance":
            d = fields(raw, ["kind", "mu0", "mu1", "sigma", "alpha", "beta", "max_samples"], [], "stopping")
            mu0, mu1 = number(d["mu0"], -1e12, 1e12, "mu0"), number(d["mu1"], -1e12, 1e12, "mu1")
            if mu0 == mu1:
                raise InvalidProtocolError("SPRT hypotheses must differ")
            rule = {"kind": kind, "mu0": mu0, "mu1": mu1, "sigma": number(d["sigma"], 1e-12, 1e12, "sigma")}
        else:
            d = fields(raw, ["kind", "alpha", "max_samples", "lower", "upper", "theta0"], ["rho", "tuned_for_n", "margin"], "stopping")
            lo, hi = number(d["lower"], -1e12, 1e12, "lower"), number(d["upper"], -1e12, 1e12, "upper")
            if not lo < hi:
                raise InvalidProtocolError("Observation bounds must satisfy lower < upper")
            rule = {"kind": kind, "lower": lo, "upper": hi, "theta0": number(d["theta0"], -1e12, 1e12, "theta0"),
                    "margin": number(d.get("margin", 0.0), 0.0, 1e12, "margin")}
        alpha = number(d["alpha"], sq.alpha_min, sq.alpha_max, "alpha")
        rule.update(alpha=alpha, max_samples=integer(d["max_samples"], 2, sq.max_samples_cap, "max_samples"))
        if kind != "confidence_sequence_bounded":
            rule["beta"] = number(d["beta"], sq.beta_min, sq.beta_max, "beta")
        else:
            n_tuned = integer(d.get("tuned_for_n", rule["max_samples"]), 1, sq.max_samples_cap, "tuned_for_n")
            if n_tuned > rule["max_samples"] * sq.max_rho_ratio:
                raise InvalidProtocolError("tuned_for_n is unreasonably large compared with max_samples")
            var = ((rule["upper"] - rule["lower"]) / 2.0) ** 2
            rule["rho"] = number(d["rho"], 1e-12, 1e18, "rho") if "rho" in d else self.rho_for(n_tuned, alpha, var)
        return rule

    @staticmethod
    def rho_for(n_tuned: int, alpha: float, variance_proxy: float) -> float:
        """Howard et al. (2021) heuristic: the mixture is tightest around ``n_tuned``. Validity does not depend on it."""
        a = math.log(1.0 / alpha)
        return n_tuned * variance_proxy / (2.0 * a + math.log(1.0 + 2.0 * a))

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, rule: Mapping[str, Any], stream: Sequence[float]) -> dict[str, Any]:
        """Replay ``stream`` from its start and report the *first* crossing; later observations are ignored (and counted)."""
        values = finite_values(list(stream), "stream", minimum=0, maximum=rule["max_samples"] * 2 + 10)
        kind = rule["kind"]
        if kind == "fixed_horizon":
            raise InvalidProtocolError("Fixed-horizon rules have no sequential evaluation")
        if kind == "confidence_sequence_bounded":
            return self._confidence_sequence(rule, values)
        return self._sprt(rule, values)

    def _llr_increment(self, rule: Mapping[str, Any], x: float) -> float:
        if rule["kind"] == "sprt_bernoulli":
            if x not in (0.0, 1.0):
                raise InvalidProtocolError("A Bernoulli SPRT stream must contain only 0 and 1")
            return x * math.log(rule["p1"] / rule["p0"]) + (1.0 - x) * math.log((1.0 - rule["p1"]) / (1.0 - rule["p0"]))
        return (rule["mu1"] - rule["mu0"]) / rule["sigma"] ** 2 * (x - (rule["mu0"] + rule["mu1"]) / 2.0)

    def _sprt(self, rule: Mapping[str, Any], values: list[float]) -> dict[str, Any]:
        a, b = rule["alpha"], rule["beta"]
        upper, lower = math.log((1.0 - b) / a), math.log(b / (1.0 - a))
        n_min = self._s.sequential.min_samples_before_decision
        llr, decision, stopped_at = 0.0, "continue", None
        for i, x in enumerate(values[: rule["max_samples"]], start=1):
            llr += self._llr_increment(rule, x)
            if i >= n_min and llr >= upper:
                decision, stopped_at = "reject_h0", i
                break
            if i >= n_min and llr <= lower:
                decision, stopped_at = "accept_h0_boundary", i
                break
        used = stopped_at or min(len(values), rule["max_samples"])
        if decision == "continue" and len(values) >= rule["max_samples"]:
            decision, stopped_at = "max_samples_reached_no_decision", rule["max_samples"]
        return {
            "method": rule["kind"], "decision": decision, "n_used": used, "n_ignored_after_stop": max(0, len(values) - used) if stopped_at else 0,
            "log_likelihood_ratio": llr, "upper_boundary": upper, "lower_boundary": lower,
            "error_bounds": {"type_i_at_most": a, "type_ii_at_most": b},
            "interpretation": {"reject_h0": "evidence for H1 at the stated error bounds", "accept_h0_boundary": "H0 preferred over the *specific* H1 at the stated error bounds; this is not a general acceptance of the null",
                               "continue": "no boundary crossed yet", "max_samples_reached_no_decision": "truncated: inconclusive"}[decision],
        }

    def _confidence_sequence(self, rule: Mapping[str, Any], values: list[float]) -> dict[str, Any]:
        alpha, rho = rule["alpha"], rule["rho"]
        sigma2 = ((rule["upper"] - rule["lower"]) / 2.0) ** 2
        for x in values:
            if x < rule["lower"] - 1e-12 or x > rule["upper"] + 1e-12:
                raise InvalidProtocolError("An observation lies outside the declared bounds: the confidence sequence is not valid")
        n_min = self._s.sequential.min_samples_before_decision
        total, decision, stopped_at, first = 0.0, "continue", None, None
        theta0, margin = rule["theta0"], rule["margin"]
        interval = None
        for i, x in enumerate(values[: rule["max_samples"]], start=1):
            total += x
            v = i * sigma2
            u = math.sqrt((v + rho) * (math.log((v + rho) / rho) + 2.0 * math.log(1.0 / alpha)))
            interval = (total / i - u / i, total / i + u / i)
            if i >= n_min and decision == "continue":
                if interval[0] > theta0 + margin:
                    decision, stopped_at = "reject_h0_greater", i
                    first = interval
                    break
                if interval[1] < theta0 - margin:
                    decision, stopped_at = "reject_h0_less", i
                    first = interval
                    break
        used = stopped_at or min(len(values), rule["max_samples"])
        if decision == "continue" and len(values) >= rule["max_samples"]:
            decision, stopped_at = "max_samples_reached_no_decision", rule["max_samples"]
        return {
            "method": rule["kind"], "decision": decision, "n_used": used, "n_ignored_after_stop": max(0, len(values) - used) if stopped_at else 0,
            "confidence_sequence": None if interval is None else {"lower": (first or interval)[0], "upper": (first or interval)[1], "level": 1.0 - alpha},
            "error_bounds": {"type_i_at_most": alpha}, "rho": rho,
            "assumptions": ["independent observations", f"values bounded in [{rule['lower']:g}, {rule['upper']:g}]", "valid at all times simultaneously; no alpha spending needed"],
            "interpretation": "the interval is valid under optional stopping; it is wide for small n by construction",
        }


__all__ = ["SequentialTester"]

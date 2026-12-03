"""Expected information gain (Lindley 1956; Chaloner & Verdinelli 1995) and budget-constrained experiment selection.

The utility is the expected Kullback-Leibler gain from the prior to the posterior,
``EIG(e) = E_y[ KL( p(theta | y, e) || p(theta) ) ] = I(theta; y | e)``, computed **exactly** for three explicit models:

* ``normal_mean``     theta ~ N(mu0, tau^2), y_i | theta ~ N(theta, sigma^2), n observations:
                      ``EIG = 1/2 log(1 + n tau^2 / sigma^2)`` (nats; independent of mu0);
* ``beta_bernoulli``  theta ~ Beta(a, b), n Bernoulli trials: ``sum_y BetaBinomial(y; n, a, b) *
                      KL(Beta(a+y, b+n-y) || Beta(a, b))`` with the closed-form beta KL;
* ``discrete``        finite parameter grid with explicit prior and likelihood matrix ``L[i, y]``:
                      ``sum_{i,y} pi_i L_iy log(L_iy / p(y))``.

Nothing here assigns an arbitrary score: a candidate without an explicit prior, likelihood and *cost* is rejected, and an
unpriced budget dimension is never treated as free.  The ranking is re-evaluated under alternative prior scenarios so its
sensitivity to the prior is reported.  Selection maximises the **sum** of the gains and therefore requires the caller to
declare that the candidates target independent parameters (information is not additive otherwise); the Pareto front of
(gain, cost) is computed with the Optimization subsystem's ``ParetoEfficiency``.  The result is labelled
``data_role = design_selection``: data used to choose experiments must not be reused as held-out confirmatory outcomes.
"""
from __future__ import annotations

__version__ = "2.5.0"

import itertools
import math

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.agents.optimization.modules.pareto_efficiency import Candidate, ParetoEfficiency

from ..experimentation_types import ExperimentationSettings
from ..utils.experimentation_errors import ExperimentationBudgetError, ExperimentationValidationError
from ..utils.experimentation_helpers import fields, identifier, integer, number, one_of, sequence

_COSTS = ("units", "seconds", "cost", "compute_seconds")


def normal_mean_eig(prior_sd: float, noise_sd: float, n: int) -> float:
    return 0.5 * math.log1p(n * prior_sd ** 2 / noise_sd ** 2)


def _beta_kl(a1: np.ndarray, b1: np.ndarray, a2: float, b2: float) -> np.ndarray:
    from scipy.special import betaln, digamma  # type: ignore

    return (betaln(a2, b2) - betaln(a1, b1) + (a1 - a2) * digamma(a1) + (b1 - b2) * digamma(b1) + (a2 - a1 + b2 - b1) * digamma(a1 + b1))


def beta_bernoulli_eig(a: float, b: float, n: int) -> float:
    from scipy.special import betaln, gammaln  # type: ignore

    y = np.arange(0, n + 1, dtype=float)
    log_py = gammaln(n + 1) - gammaln(y + 1) - gammaln(n - y + 1) + betaln(a + y, b + n - y) - betaln(a, b)
    py = np.exp(log_py)
    return float(np.sum(py * _beta_kl(a + y, b + n - y, a, b)))


def discrete_eig(prior: Sequence[float], likelihood: Sequence[Sequence[float]], eps: float) -> float:
    pi = np.asarray(prior, dtype=float)
    lik = np.asarray(likelihood, dtype=float)
    if pi.ndim != 1 or lik.ndim != 2 or lik.shape[0] != pi.shape[0] or not np.all(np.isfinite(pi)) or not np.all(np.isfinite(lik)):
        raise ExperimentationValidationError("Prior and likelihood must be finite with matching dimensions")
    if np.any(pi < 0) or abs(pi.sum() - 1.0) > 1e-9 or np.any(lik < 0) or np.any(np.abs(lik.sum(axis=1) - 1.0) > 1e-9):
        raise ExperimentationValidationError("Prior and each likelihood row must be probability distributions")
    py = pi @ lik
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(lik > 0, pi[:, None] * lik * np.log(np.where(lik > 0, lik, 1.0) / np.where(py > 0, py, 1.0)[None, :]), 0.0)
    return float(max(0.0, terms.sum()))


class InformationPlanner:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings

    # ------------------------------------------------------------------ one candidate
    def _eig(self, model: Mapping[str, Any]) -> float:
        cfg = self._s.information_gain
        kind = one_of(model.get("kind"), ("normal_mean", "beta_bernoulli", "discrete"), "model.kind")
        if kind == "normal_mean":
            m = fields(model, ["kind", "prior_sd", "noise_sd", "n"], ["prior_mean"], "model")
            return normal_mean_eig(number(m["prior_sd"], 1e-12, 1e12, "prior_sd"), number(m["noise_sd"], 1e-12, 1e12, "noise_sd"), integer(m["n"], 1, cfg.max_sample_size, "n"))
        if kind == "beta_bernoulli":
            m = fields(model, ["kind", "a", "b", "n"], [], "model")
            n = integer(m["n"], 1, min(cfg.max_sample_size, 5_000_000), "n")
            return beta_bernoulli_eig(number(m["a"], 1e-6, 1e9, "a"), number(m["b"], 1e-6, 1e9, "b"), n)
        m = fields(model, ["kind", "prior", "likelihood"], [], "model")
        return discrete_eig(sequence(m["prior"], 2, 4096, "prior"), [sequence(r, 2, 4096, "likelihood") for r in sequence(m["likelihood"], 2, 4096, "likelihood")], cfg.epsilon)

    def information_gain(self, model: Any) -> dict[str, Any]:
        """EIG (nats) of one explicitly specified experiment."""
        return {"expected_information_gain_nats": self._eig(model), "model": model.get("kind") if isinstance(model, Mapping) else None,
                "exact": True, "estimation_uncertainty": 0.0, "utility": "kl_prior_to_posterior"}

    # ------------------------------------------------------------------ ranking and selection
    def select(self, raw: Any) -> dict[str, Any]:
        req = fields(raw, ["candidates", "budget", "targets_independent"], ["max_selected"], "selection")
        cfg = self._s.information_gain
        cands_raw = sequence(req["candidates"], 1, cfg.max_candidates, "candidates")
        budget = self._budget(req["budget"])
        independent = req["targets_independent"]
        if not isinstance(independent, bool):
            raise ExperimentationValidationError("targets_independent must be declared as a boolean")
        max_selected = integer(req.get("max_selected", cfg.max_selected), 1, cfg.max_selected, "max_selected")
        if not independent:
            max_selected = 1
        ids, gains, costs, scen_gains = [], [], [], []
        for c in cands_raw:
            d = fields(c, ["id", "model", "cost"], ["prior_scenarios"], "candidate")
            cid = identifier(d["id"], "candidate.id")
            if cid in ids:
                raise ExperimentationValidationError("Candidate identifiers must be unique")
            cost = self._cost(d["cost"], budget)
            gain = self._eig(d["model"])
            scenarios = sequence(d.get("prior_scenarios", []), 0, cfg.max_prior_scenarios, "prior_scenarios")
            ids.append(cid)
            gains.append(gain)
            costs.append(cost)
            scen_gains.append([gain] + [self._eig(s) for s in scenarios])
        n = len(ids)
        best: tuple[float, float, tuple[int, ...]] | None = None
        for r in range(0, min(max_selected, n) + 1):
            for subset in itertools.combinations(range(n), r):
                if any(budget[k] is not None and sum(costs[i][k] for i in subset) > budget[k] + 1e-12 for k in _COSTS):
                    continue
                total = math.fsum(gains[i] for i in subset)
                spend = math.fsum(costs[i]["cost"] + costs[i]["seconds"] for i in subset)
                key = (total, -spend, tuple(-i for i in subset))
                if best is None or key > (best[0], -best[1], tuple(-i for i in best[2])):
                    best = (total, spend, subset)
        chosen = best[2] if best else ()
        n_scen = min(len(g) for g in scen_gains)
        stable = True
        sets = []
        for s in range(n_scen):
            g = [scen_gains[i][s] for i in range(n)]
            bs, bset = -1.0, ()
            for r in range(0, min(max_selected, n) + 1):
                for subset in itertools.combinations(range(n), r):
                    if any(budget[k] is not None and sum(costs[i][k] for i in subset) > budget[k] + 1e-12 for k in _COSTS):
                        continue
                    t = math.fsum(g[i] for i in subset)
                    if t > bs + 1e-12:
                        bs, bset = t, subset
            sets.append(sorted(bset))
        stable = all(s == sets[0] for s in sets) if sets else True
        pareto = ParetoEfficiency()
        front = pareto.non_dominated(
            [Candidate(values={"id": ids[i]}, objectives={"gain": gains[i], "cost": costs[i]["cost"] + costs[i]["seconds"] + costs[i]["units"]}, candidate_id=ids[i]) for i in range(n)],
            {"gain": "max", "cost": "min"},
        )
        return {
            "purpose": "design_selection", "data_role": "selection",
            "selected": [ids[i] for i in chosen], "total_expected_information_gain_nats": best[0] if best else 0.0,
            "candidates": [{"id": ids[i], "expected_information_gain_nats": gains[i], "cost": costs[i],
                            "gain_range_over_prior_scenarios": [min(scen_gains[i]), max(scen_gains[i])]} for i in range(n)],
            "pareto_front": sorted(c.id for c in front), "selection_is_exhaustive": True, "targets_independent": independent,
            "prior_scenarios_evaluated": n_scen, "selection_stable_under_prior_scenarios": stable,
            "notes": ["Gains are information about the stated parameters under the stated priors, not evidence of an effect.",
                      "Outcomes collected to guide selection must not be reused as held-out confirmatory data."]
                     + ([] if independent else ["targets not declared independent: at most one candidate is selected"]),
        }

    def _budget(self, raw: Any) -> dict[str, float | None]:
        b = fields(raw, [], list(_COSTS), "budget")
        out = {k: (None if k not in b or b[k] is None else number(b[k], 0.0, 1e15, f"budget.{k}")) for k in _COSTS}
        if all(v is None for v in out.values()):
            raise ExperimentationBudgetError("A selection budget must bound at least one dimension")
        return out

    @staticmethod
    def _cost(raw: Any, budget: Mapping[str, float | None]) -> dict[str, float]:
        c = fields(raw, [], list(_COSTS), "cost")
        out = {}
        for k in _COSTS:
            if k in c and c[k] is not None:
                out[k] = number(c[k], 0.0, 1e15, f"cost.{k}")
            elif budget[k] is not None:
                raise ExperimentationBudgetError("Unknown price in a budgeted dimension is never treated as zero", context={"dimension": k})
            else:
                out[k] = 0.0
        return out


__all__ = ["InformationPlanner", "beta_bernoulli_eig", "discrete_eig", "normal_mean_eig"]

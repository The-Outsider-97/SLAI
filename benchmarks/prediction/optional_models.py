"""Do the opt-in models earn their place?  Cox vs Kaplan-Meier, particle vs Kalman, Gaussian process vs simpler.

Run from the repository root::

    python -m benchmarks.prediction.optional_models [--first-seed 100] [--out results.json]

The gates below were written before the first run.  The data are synthetic: passing a gate shows the method
behaves as intended on these generators, and failing one says where not to use it.  Neither is evidence about a
real workload, and every one of these models stays experimental.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any

import numpy as np

from src.agents.prediction.models import event_models, temporal_models
from src.agents.prediction.prediction_engine import PredictionEngine

GATES = {
    "cox_proportional_brier_ratio": ("<=", 0.95),   # covariates matter: Cox must beat Kaplan-Meier
    "cox_interval_coverage": (">=", 0.83),          # 90% interval for the survival probability
    "cox_no_effect_brier_ratio": ("<=", 1.02),      # covariates irrelevant: no real loss
    "cox_crossing_abstention_share": (">=", 0.80),  # non-proportional hazards must be refused
    "particle_gaussian_rmse_ratio": ("<=", 1.02),   # ties the exact filter
    "particle_outlier_rmse_ratio": ("<=", 0.85),    # Student-t observation noise against gross errors
    "gp_logistic_map_mae_ratio": ("<=", 0.90),      # against the better of ar_ridge and naive
    "gp_threshold_ar_mae_ratio": ("<=", 0.90),
    "gp_ar2_mae_ratio": ("<=", 1.10),
    "gp_mean_reverting_mae_ratio": ("<=", 1.10),
    "gp_seasonal_trend_mae_ratio": ("<=", 1.10),
    "gp_random_walk_mae_ratio": ("<=", 1.10),
}
NOW, STEP, TENANT = 1_700_000_000.0, 60.0, "bench"


def engine() -> PredictionEngine:
    return PredictionEngine(clock=lambda: NOW)


# ------------------------------------------------------------------ survival
def survival_data(rng: np.random.Generator, kind: str, n: int):
    x = np.column_stack([rng.normal(size=n), rng.integers(0, 2, size=n).astype(float)])
    if kind == "crossing":
        shape = np.where(x[:, 1] > 0, 3.0, 0.7)
        return x, 10.0 * rng.weibull(shape), shape, None
    beta = np.array([0.9, -0.6]) if kind == "proportional" else np.zeros(2)
    scale = 10.0 * np.exp(-(x @ beta) / 1.5)
    return x, scale * rng.weibull(1.5, size=n), scale, beta


def cox_benchmark(first_seed: int, datasets: int = 30) -> dict[str, float]:
    ratios: dict[str, list[float]] = {"proportional": [], "no_effect": []}
    covered, abstained = [], []
    for kind in ("proportional", "no_effect", "crossing"):
        for seed in range(first_seed, first_seed + datasets):
            rng = np.random.default_rng(seed)
            x, event, _, _ = survival_data(rng, kind, 200)
            censor = rng.uniform(0.0, 40.0, size=200)
            durations, observed = np.minimum(event, censor), event <= censor
            rows = [{"duration": float(d), "event_observed": bool(o), "covariates": {"a": float(v[0]), "b": float(v[1])}}
                    for d, o, v in zip(durations, observed, x)]
            step = 3.0
            payload = {"target": {"target_id": "unit", "type": "event_time"}, "horizon": {"steps": 3, "step_seconds": step},
                       "data": {"events": rows, "subject": {"a": 0.0, "b": 0.0}}, "model": {"id": "cox"}}
            answer = engine().predict(TENANT, payload)
            if kind == "crossing":
                abstained.append(answer["status"] == "abstained")
                continue
            if answer["status"] == "abstained":
                ratios[kind].append(1.0)  # an abstention neither helps nor hurts; counted as a tie
                continue
            km = engine().predict(TENANT, {**payload, "data": {"events": rows}, "model": {"id": "kaplan_meier"}})
            baseline = [f["event_probability"] for f in km["forecasts"]]
            model = event_models.cox_fit(durations, observed, x)
            test_x, test_event, scale, _ = survival_data(np.random.default_rng(10_000 + seed), kind, 200)
            cox_error, km_error = [], []
            for subject, when, lam in zip(test_x, test_event, scale):
                for k in range(1, len(baseline) + 1):
                    survival, low, high = model.interval(subject, 0.0, k * step, 0.9)
                    truth = float(when <= k * step)
                    cox_error.append((1.0 - survival - truth) ** 2)
                    km_error.append((baseline[k - 1] - truth) ** 2)
                    if kind == "proportional":
                        covered.append(low <= math.exp(-((k * step / lam) ** 1.5)) <= high)
            ratios[kind].append(float(np.mean(cox_error) / np.mean(km_error)))
    return {"cox_proportional_brier_ratio": float(np.mean(ratios["proportional"])),
            "cox_interval_coverage": float(np.mean(covered)),
            "cox_no_effect_brier_ratio": float(np.mean(ratios["no_effect"])),
            "cox_crossing_abstention_share": float(np.mean(abstained))}


# ------------------------------------------------------------------ particle filter
def particle_benchmark(first_seed: int, datasets: int = 60) -> dict[str, float]:
    out = {}
    for name, share in (("gaussian", 0.0), ("outlier", 0.05)):
        errors: dict[str, list[float]] = {"kalman": [], "particle": []}
        for seed in range(first_seed, first_seed + datasets):
            rng = np.random.default_rng(seed)
            level = np.cumsum(rng.normal(0.0, 0.1, size=63))
            values = level[:60] + rng.normal(0.0, 0.4, size=60)
            values += np.where(rng.random(60) < share, rng.choice((-8.0, 8.0), size=60), 0.0)
            rows = [{"observed_at": NOW - (59 - i) * STEP, "value": [float(v)]} for i, v in enumerate(values)]
            for model in errors:
                parameters: dict[str, Any] = {"A": [[1.0]], "C": [[1.0]], "Q": [[0.01]], "R": [[0.16]]}
                if model == "particle" and name == "outlier":
                    parameters["observation_df"] = 3.0
                answer = engine().predict(TENANT, {
                    "target": {"target_id": "level", "type": "state", "unit": "m"}, "horizon": {"steps": 3, "step_seconds": STEP},
                    "data": {"observations": rows, "initial_state": [0.0], "initial_covariance": [[1.0]]},
                    "model": {"id": model, "parameters": parameters}})
                errors[model].extend((f["mean"][0] - level[60 + k]) ** 2 for k, f in enumerate(answer["forecasts"]))
        out[f"particle_{name}_rmse_ratio"] = float(math.sqrt(np.mean(errors["particle"]) / np.mean(errors["kalman"])))
    return out


# ------------------------------------------------------------------ Gaussian process
def logistic_map(rng, n):
    y = [0.3]
    for _ in range(n - 1):
        y.append(float(np.clip(3.7 * y[-1] * (1 - y[-1]) + rng.normal(0, 0.01), 0.01, 0.99)))
    return np.asarray(y)


def threshold_ar(rng, n):
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = (2.0 - 0.8 * y[t - 1] if y[t - 1] > 0.5 else -1.0 + 0.9 * y[t - 1]) + rng.normal(0, 0.3)
    return y


def ar2(rng, n):
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 1.2 * y[t - 1] - 0.4 * y[t - 2] + rng.normal()
    return y + 20


def mean_reverting(rng, n):
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + rng.normal()
    return y + 5


def seasonal_trend(rng, n):
    t = np.arange(n)
    return 50 + 0.05 * t + 6 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.0, n)


def random_walk(rng, n):
    return 100 + np.cumsum(rng.normal(0, 1.0, n))


def gp_benchmark(first_seed: int, datasets: int = 10) -> dict[str, float]:
    models = engine().settings.models
    base = {key: models[key] for key in ("gp_lags", "gp_window", "gp_lengthscales", "gp_noise", "ridge_lambda", "ar_order")}
    out = {}
    for name, make, season in (("logistic_map", logistic_map, None), ("threshold_ar", threshold_ar, None), ("ar2", ar2, None),
                               ("mean_reverting", mean_reverting, None), ("seasonal_trend", seasonal_trend, 24),
                               ("random_walk", random_walk, None)):
        errors: dict[str, list[float]] = {"gp": [], "ar_ridge": [], "naive": []}
        for seed in range(first_seed, first_seed + datasets):
            y = make(np.random.default_rng(seed), 203)
            for origin in range(160, 200):
                truth = y[origin:origin + 3]
                for model in errors:
                    forecast = temporal_models.FORECASTERS[model](y[:origin], 3, {**base, "seasonal_period": season})
                    errors[model].extend(np.abs(forecast - truth))
        out[f"gp_{name}_mae_ratio"] = float(np.mean(errors["gp"]) / min(np.mean(errors["ar_ridge"]), np.mean(errors["naive"])))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="write the measurements as JSON")
    parser.add_argument("--first-seed", type=int, default=0)
    args = parser.parse_args()
    measured = {**cox_benchmark(args.first_seed), **particle_benchmark(args.first_seed), **gp_benchmark(args.first_seed)}
    report = {}
    for key, (direction, limit) in GATES.items():
        value = measured[key]
        passed = value <= limit if direction == "<=" else value >= limit
        report[key] = {"value": round(value, 4), "gate": f"{direction} {limit}", "passed": passed}
        print(f"{'pass' if passed else 'FAIL'}  {key:34s} {value:8.4f}   gate {direction} {limit}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"first_seed": args.first_seed, "measurements": report}, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

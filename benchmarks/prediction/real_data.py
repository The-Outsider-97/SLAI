"""Out-of-sample check of the Prediction subsystem on real public series.

Run from the repository root (needs ``pip install statsmodels``; only its data files are read)::

    python -m benchmarks.prediction.real_data [--out results.json]

Thirteen series: Nile flow, sunspots, monthly CO2, sea-surface temperature, electrical-equipment orders and eight US
quarterly macro series.  The last 40% of each series (at most 120 decision times) is the test part.  At every decision
time both forecasters see only earlier values:

* **baseline**: whichever of naive, drift and (for monthly data) seasonal naive had the lowest error before the test part;
* **candidate**: ``model: auto``.

Both publish conformal quantiles the same way, so quantile (pinball) losses are comparable.  Values are the revised,
published ones, so this is not a real-time vintage test.  The macro series move together: they are not eight independent
pieces of evidence, and intervals over series are therefore optimistic.

The gates below were written before the first run.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

from src.agents.prediction import prediction_evaluation as pe
from src.agents.prediction.prediction_engine import PredictionEngine
from src.agents.prediction.utils.config_loader import load_global_config

GATES = {
    "error_ratio": ("<=", 1.00),            # geometric mean over series of candidate MAE / baseline MAE
    "error_ratio_upper": ("<=", 1.05),      # upper end of its 95% bootstrap interval over series
    "worst_series_ratio": ("<=", 1.10),
    "pinball_ratio": ("<=", 1.00),          # geometric mean over series
    "coverage": (">=", 0.85),               # of nominal 90% intervals, all series
    "coverage_not_trivial": ("<=", 0.97),
    "worst_series_coverage": (">=", 0.80),
    "confident_half_error": ("<=", 1.00),   # scaled error of the narrower-interval half over that of all forecasts
}
START, STEP = 1_000_000_000.0, 86_400.0      # the grid is nominal: only order and spacing matter to the models
HORIZON, MAX_ORIGINS = 3, 120
MACRO = ("realgdp", "realcons", "realinv", "cpi", "m1", "tbilrate", "unemp", "infl")


def _rows(name: str) -> list[dict[str, str]]:
    spec = importlib.util.find_spec("statsmodels")
    if spec is None:
        raise SystemExit("statsmodels is not installed; it provides the public series")
    path = Path(next(iter(spec.submodule_search_locations))) / "datasets" / name / f"{name}.csv"
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_series() -> dict[str, tuple[np.ndarray, int | None]]:
    out: dict[str, tuple[np.ndarray, int | None]] = {
        "nile": (np.array([float(r["volume"]) for r in _rows("nile")]), None),
        "sunspots": (np.array([float(r["SUNACTIVITY"]) for r in _rows("sunspots")]), None),
    }
    months: dict[str, list[float]] = {}
    for row in _rows("co2"):
        if row["co2"].strip():
            months.setdefault(row["date"][:6], []).append(float(row["co2"]))
    first = min(m for m in months if m >= "196501")  # earlier years have missing months
    out["co2"] = (np.array([np.mean(months[m]) for m in sorted(months) if m >= first]), 12)
    out["elnino"] = (np.array([float(v) for r in _rows("elnino") for k, v in r.items() if k != "YEAR"]), 12)
    out["elec_equip"] = (np.array([float(list(r.values())[1]) for r in _rows("elec_equip")]), 12)
    macro = _rows("macrodata")
    out.update({name: (np.array([float(r[name]) for r in macro]), None) for name in MACRO})
    return out


def _request(name: str, values: np.ndarray, season: int | None, model: str) -> dict:
    return {"target": {"target_id": name, "type": "continuous", "unit": "u"}, "horizon": {"steps": HORIZON, "step_seconds": STEP},
            "data": {"observations": [{"observed_at": START + i * STEP, "value": float(v)} for i, v in enumerate(values)]},
            "model": {"id": model, **({"seasonal_period": season} if season else {})}}


def _baseline(name: str, history: np.ndarray, season: int | None, engine: PredictionEngine, clock: list[float]) -> str:
    clock[0] = START + (len(history) - 1) * STEP
    names = ["naive", "drift"] + (["seasonal_naive"] if season else [])
    body = _request(name, history, season, "auto")
    body["model"]["candidates"] = names
    report = engine.backtest("bench", body)
    return min(names, key=lambda n: report["models"][n]["mae"])


def run() -> dict:
    clock = [START]
    engine = PredictionEngine(clock=lambda: clock[0])
    plain = copy.deepcopy({"prediction": load_global_config()["prediction"]})
    plain["prediction"]["level_shift"]["enabled"] = False  # the baseline stays the plain textbook method
    simple = PredictionEngine(config=plain, clock=lambda: clock[0])
    series_reports, scaled = {}, []
    for name, (values, season) in load_series().items():
        n = len(values)
        origins = min(MAX_ORIGINS, int(0.4 * n))
        first = n - HORIZON - origins
        baseline = _baseline(name, values[: first + 1], season, simple, clock)
        scale = pe.mase_scale(values[: first + 1], season or 1)
        errors = {"candidate": np.full((origins, HORIZON), np.nan), "baseline": np.full((origins, HORIZON), np.nan)}
        losses: dict[str, list[float]] = {"candidate": [], "baseline": []}
        hits, widths, shifts, abstained = [], [], 0, 0
        chosen: dict[str, int] = {}
        for i in range(origins):
            origin = first + i
            clock[0] = START + origin * STEP
            results = {"candidate": engine.predict("bench", _request(name, values[: origin + 1], season, "auto")),
                       "baseline": simple.predict("bench", _request(name, values[: origin + 1], season, baseline))}
            if any(r["status"] == "abstained" for r in results.values()):
                abstained += 1
                continue
            chosen[results["candidate"]["model"]["model_id"]] = chosen.get(results["candidate"]["model"]["model_id"], 0) + 1
            shifts += bool(results["candidate"]["diagnostics"].get("level_shift"))
            for k in range(HORIZON):
                actual = float(values[origin + 1 + k])
                quantiles = {}
                for who, result in results.items():
                    step = result["forecasts"][k]
                    errors[who][i, k] = step["point"] - actual
                    quantiles[who] = step.get("quantiles")
                if all(quantiles.values()):
                    for who, q in quantiles.items():
                        losses[who].append(float(np.mean([pe.pinball(v, float(level), actual) for level, v in q.items()])))
                step = results["candidate"]["forecasts"][k]
                if "interval" in step:
                    low, high = step["interval"]
                    hits.append(low <= actual <= high)
                    widths.append((high - low) / scale)
                    scaled.append(((high - low) / scale, abs(errors["candidate"][i, k]) / scale))
        mae = {who: np.nanmean(np.abs(e), axis=0) for who, e in errors.items()}
        series_reports[name] = {
            "points": n, "decision_times": origins, "abstained": abstained, "baseline": baseline, "models_used": chosen,
            "level_shift_adjustments": shifts,
            "mase": {who: float(np.nanmean(np.abs(e)) / scale) for who, e in errors.items()},
            "rmse": {who: float(np.sqrt(np.nanmean(e * e))) for who, e in errors.items()},
            "bias": float(np.nanmean(errors["candidate"]) / scale),
            "ratio": float(np.nanmean(np.abs(errors["candidate"])) / np.nanmean(np.abs(errors["baseline"]))),
            "ratio_by_step": [float(a / b) for a, b in zip(mae["candidate"], mae["baseline"])],
            "pinball_ratio": float(np.mean(losses["candidate"]) / np.mean(losses["baseline"])),
            "coverage": float(np.mean(hits)), "mean_scaled_width": float(np.mean(widths)),
        }
    ratios = np.log([r["ratio"] for r in series_reports.values()])
    rng = np.random.default_rng(0)
    resampled = np.exp(rng.choice(ratios, size=(4000, len(ratios))).mean(axis=1))
    pairs = np.array(sorted(scaled))
    curve = [{"answered": share, "scaled_error": float(pairs[: max(1, int(share * len(pairs))), 1].mean())} for share in (0.1, 0.25, 0.5, 0.75, 1.0)]
    weights = [r["decision_times"] - r["abstained"] for r in series_reports.values()]
    summary = {
        "error_ratio": float(np.exp(ratios.mean())), "error_ratio_upper": float(np.quantile(resampled, 0.975)),
        "worst_series_ratio": float(np.exp(ratios.max())),
        "pinball_ratio": float(math.exp(np.mean([math.log(r["pinball_ratio"]) for r in series_reports.values()]))),
        "coverage": float(np.average([r["coverage"] for r in series_reports.values()], weights=weights)),
        "worst_series_coverage": min(r["coverage"] for r in series_reports.values()),
        "confident_half_error": curve[2]["scaled_error"] / curve[-1]["scaled_error"],
    }
    summary["coverage_not_trivial"] = summary["coverage"]
    verdicts = {g: bool(summary[g] <= limit if op == "<=" else summary[g] >= limit) for g, (op, limit) in GATES.items()}
    return {"series": series_reports, "summary": summary, "risk_coverage": curve, "gates": {g: {"limit": f"{op} {limit}", "value": summary[g], "met": verdicts[g]} for g, (op, limit) in GATES.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="write the report as JSON")
    arguments = parser.parse_args()
    report = run()
    print(f"{'series':<12}{'baseline':>15}{'ratio':>8}{'steps 1..3':>22}{'pinball':>9}{'cover':>7}{'width':>7}{'shift':>7}")
    for name, r in report["series"].items():
        steps = " ".join(f"{v:.2f}" for v in r["ratio_by_step"])
        print(f"{name:<12}{r['baseline']:>15}{r['ratio']:>8.3f}{steps:>22}{r['pinball_ratio']:>9.3f}{r['coverage']:>7.2f}{r['mean_scaled_width']:>7.2f}{r['level_shift_adjustments']:>7}")
    for gate, r in report["gates"].items():
        print(f"{gate:<24}{r['value']:>8.3f}  {r['limit']:<9}{'met' if r['met'] else 'MISSED'}")
    print("risk-coverage:", ", ".join(f"{c['answered']:.0%} answered -> {c['scaled_error']:.2f}" for c in report["risk_coverage"]))
    if arguments.out:
        Path(arguments.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if all(r["met"] for r in report["gates"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())

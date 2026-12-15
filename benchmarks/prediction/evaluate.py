"""Out-of-sample comparison of the Prediction subsystem with the forecasters SLAI already had.

Run from the repository root::

    python -m benchmarks.prediction.evaluate [--out results.json]

* **A** Financial Intelligence, the existing series forecaster: for every series the method among naive, drift and
  (where the season is known) seasonal naive with the lowest walk-forward error on the history before the test
  segment.
* **B** the Prediction subsystem with ``model: auto``.
* **C** the same request through ``PredictionAgent.execute`` (integration and overhead; it must equal B).

Every test origin sees only the data up to its own time.  Verdicts are not computed here: the raw cases are handed
to the Evaluation Agent's :class:`ComparativeEvaluator`, whose gates are fixed in ``evaluator_config.yaml`` before
the run (forecast: error ratio to A <= 1.00, upper 95% block-bootstrap bound <= 1.05, 90% intervals cover >= 85%).
Time-to-event, category and state models are compared the same way with their own simple baselines.

The data are synthetic.  These results establish behaviour on these generators only; they are not evidence about
any real workload, and no advisory promotion follows from them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np

from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.evaluators.comparative_evaluator import ComparativeEvaluator
from src.agents.financial.financial_intelligence import FinancialIntelligence
from src.agents.financial.financial_types import FinancialDataSource, MarketObservation
from src.agents.prediction.prediction_engine import PredictionEngine
from src.agents.prediction_agent import PredictionAgent

TENANT = "bench"
START, STEP = 1_600_000_000.0, 3600.0
HISTORY, TEST, HORIZON = 160, 40, 3


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> float:
        return self.now


def ar2(rng, n):
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 1.2 * y[t - 1] - 0.4 * y[t - 2] + rng.normal()
    return y + 20


def seasonal(rng, n):
    t = np.arange(n)
    return 50 + 0.05 * t + 6 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.0, n)


def random_walk(rng, n):
    return 100 + np.cumsum(rng.normal(0, 1.0, n))


def regime_shift(rng, n):
    y = rng.normal(0, 1.0, n) + 10
    y[HISTORY + TEST // 3:] += 5
    return y


def mean_reverting(rng, n):
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + rng.normal()
    return y + 5


FAMILIES: dict[str, tuple[Callable, int | None]] = {
    "ar2": (ar2, None), "seasonal_trend": (seasonal, 24), "random_walk": (random_walk, None),
    "regime_shift": (regime_shift, None), "mean_reverting": (mean_reverting, None),
}


def utc(t: float) -> datetime:
    return datetime.fromtimestamp(t, tz=timezone.utc)


def incumbent(service: FinancialIntelligence, values: np.ndarray, season: int | None):
    """Financial's observations for the whole series and its method chosen on the pre-test history."""
    rows = [MarketObservation("S", "value", f"{v:.8f}", utc(START + i * STEP),
                              FinancialDataSource("synthetic", utc(START + i * STEP)), unit="u") for i, v in enumerate(values)]
    methods = ["naive", "drift"] + (["seasonal_naive"] if season else [])
    scores = {m: service.walk_forward_backtest(rows[:HISTORY], as_of=utc(START + (HISTORY - 1) * STEP), method=m,
                                               horizon_steps=HORIZON, min_training_points=60,
                                               seasonal_period=season if m == "seasonal_naive" else None).mean_absolute_error
              for m in methods}
    return rows, min(methods, key=lambda m: scores[m])


def series_cases(records: dict[str, list], timings: dict[str, list], counts: dict[str, int], seeds: range) -> None:
    service, clock = FinancialIntelligence(), Clock()
    engine = PredictionEngine(clock=clock)
    for family, (generate, season) in FAMILIES.items():
        for seed in seeds:
            values = generate(np.random.default_rng([seed, len(family)]), HISTORY + TEST + HORIZON)
            rows, method = incumbent(service, values, season)
            observations = [{"observed_at": START + i * STEP, "value": float(f"{v:.8f}")} for i, v in enumerate(values)]
            for origin in range(HISTORY - 1, HISTORY + TEST - 1):
                clock.now = START + origin * STEP
                began = time.perf_counter()
                a = service.forecast(rows[: origin + 1], as_of=utc(clock.now), horizon_steps=HORIZON, method=method,
                                     seasonal_period=season if method == "seasonal_naive" else None)
                timings["A"].append(time.perf_counter() - began)
                body = {"target": {"target_id": f"{family}-{seed}", "type": "continuous", "unit": "u"},
                        "horizon": {"steps": HORIZON, "step_seconds": STEP}, "data": {"observations": observations[: origin + 1]},
                        "model": {"id": "auto", "seasonal_period": season,
                                  "candidates": ["naive", "drift", "holt", "ar_ridge"] + (["seasonal_naive"] if season else [])}}
                began = time.perf_counter()
                b = engine.predict(TENANT, body)
                timings["B"].append(time.perf_counter() - began)
                counts["requests"] += 1
                if b["status"] == "abstained":
                    counts["abstained"] += 1
                    counts[f"abstained_{b['abstention']['reason']}"] = counts.get(f"abstained_{b['abstention']['reason']}", 0) + 1
                    continue
                for k, step in enumerate(b["forecasts"]):
                    case = {"block": f"{family}:{seed}", "reference": float(values[origin + 1 + k]), "candidate": step["point"],
                            "baseline": float(a.values[k])}
                    if "interval" in step:
                        case["interval"] = step["interval"]
                    records[family].append(case)


def agent_parity(timings: dict[str, list]) -> dict[str, Any]:
    engine, agent = PredictionEngine(), PredictionAgent(SharedMemory(), None)
    differences, compared = 0, 0
    end = time.time()
    for seed in range(20):
        values = seasonal(np.random.default_rng(seed), HISTORY)
        body = {"target": {"target_id": "parity", "type": "continuous", "unit": "u"},
                "horizon": {"steps": HORIZON, "step_seconds": STEP},
                "data": {"observations": [{"observed_at": end - (HISTORY - 1 - i) * STEP, "value": float(v)} for i, v in enumerate(values)]}}
        direct = engine.predict(TENANT, body)
        began = time.perf_counter()
        through = agent.execute({"operation": "predict", "payload": body})["data"]
        timings["C"].append(time.perf_counter() - began)
        compared += 1
        differences += direct["forecasts"] != through["forecasts"]
    agent.shutdown()
    return {"compared": compared, "differing": int(differences)}


def other_cases(records: dict[str, list]) -> None:
    clock = Clock()
    engine = PredictionEngine(clock=clock)
    clock.now = START + 10_000 * STEP
    for seed in range(20):
        rng = np.random.default_rng([seed, 99])
        # time to event: Weibull lifetimes, independent censoring; baseline counts censored records as non-events
        life = 100 * rng.weibull(1.5, 400)
        censor = rng.exponential(120, 400)
        durations, seen = np.minimum(life, censor), life <= censor
        events = [{"duration": float(d), "event_observed": bool(e)} for d, e in zip(durations[:300], seen[:300])]
        out = engine.predict(TENANT, {"target": {"target_id": "life", "type": "event_time"},
                                      "horizon": {"steps": 3, "step_seconds": 40}, "data": {"events": events}})
        for step in out["forecasts"]:
            horizon = step["horizon_seconds"]
            naive = float(np.mean((durations[:300] <= horizon) & seen[:300]))
            for truth in life[300:]:
                happened = float(truth <= horizon)
                records["time_to_event"].append({"block": seed, "reference": happened, "candidate": step["event_probability"],
                                                 "baseline": naive})
        # categories: a sticky two-state source; HMM with its true parameters against the frequency baseline
        transition, emission = np.array([[0.95, 0.05], [0.1, 0.9]]), np.array([[0.9, 0.1], [0.2, 0.8]])
        state, symbols = 0, []
        for _ in range(260):
            state = int(rng.random() < transition[state, 1])
            symbols.append(int(rng.random() < emission[state, 1]))
        names = ("ok", "fault")
        for origin in range(199, 259):
            clock.now = START + origin * STEP
            body = {"target": {"target_id": "mode", "type": "categorical", "categories": list(names)},
                    "horizon": {"steps": 1, "step_seconds": STEP},
                    "data": {"observations": [{"observed_at": START + i * STEP, "value": names[s]} for i, s in enumerate(symbols[: origin + 1])]}}
            frequency = engine.predict(TENANT, body)["forecasts"][0]["probabilities"]["fault"]
            hmm = engine.predict(TENANT, {**body, "model": {"id": "hmm", "parameters": {
                "initial": [0.5, 0.5], "transition": transition.tolist(), "emission": emission.tolist()}}})
            records["hidden_markov"].append({"block": seed, "reference": float(symbols[origin + 1]),
                                             "candidate": hmm["forecasts"][0]["probabilities"]["fault"], "baseline": frequency})
        # state: noisy position of a near-constant-velocity target; baseline repeats the last measurement
        clock.now = START + 10_000 * STEP
        position, velocity, truth, measured = 0.0, 1.0, [], []
        for _ in range(90):
            velocity += rng.normal(0, 0.05)
            position += velocity
            truth.append(position)
            measured.append(position + rng.normal(0, 2.0))
        model = {"A": [[1, 1], [0, 1]], "C": [[1, 0]], "Q": [[1e-6, 0], [0, 0.0025]], "R": [[4.0]]}
        for origin in range(29, 87, 2):
            clock.now = START + origin
            out = engine.predict(TENANT, {"target": {"target_id": "pos", "type": "state", "unit": "m"},
                                          "horizon": {"steps": 3, "step_seconds": 1}, "model": {"id": "kalman", "parameters": model},
                                          "data": {"observations": [{"observed_at": START + i, "value": [measured[i]]} for i in range(origin + 1)],
                                                   "initial_state": [measured[0], 0.0], "initial_covariance": [[10, 0], [0, 10]]}})
            for k, step in enumerate(out["forecasts"]):
                records["kalman_position"].append({"block": seed, "reference": truth[origin + 1 + k], "candidate": step["mean"][0],
                                                   "baseline": measured[origin], "interval": step["intervals"][0]})


def drift_detection(kind: str) -> dict[str, Any]:
    """Outcomes until the first alert after a change, and false alarms without one.

    ``level``: the mean jumps five noise deviations (a model can absorb this).  ``noise``: the noise grows four-fold.
    """
    delays, false_alarms, missed = [], 0, 0
    for seed in range(20):
        for shifted in (False, True):
            rng, clock = np.random.default_rng([seed, 7]), Clock()
            engine = PredictionEngine(clock=clock)
            history = [{"observed_at": START - (79 - i) * STEP, "value": float(rng.normal(10, 1))} for i in range(80)]
            for i in range(120):
                result = engine.predict(TENANT, {"target": {"target_id": "d", "type": "continuous", "unit": "u"},
                                                 "horizon": {"steps": 1, "step_seconds": STEP},
                                                 "data": {"observations": history}, "model": {"id": "ar_ridge"}})
                clock.now += STEP
                changed = shifted and i >= 60
                value = float(rng.normal(10, 4 if changed and kind == "noise" else 1)) + (5.0 if changed and kind == "level" else 0.0)
                engine.submit_outcome(TENANT, {"forecast_id": result["forecast_id"], "target_id": "d", "observed_at": clock.now,
                                               "value": value})
                history = history[1:] + [{"observed_at": clock.now, "value": value}]
                report = engine.get_predictive_health(TENANT)["targets"][0]
                if report["alerts"]:
                    if shifted and i >= 60:
                        delays.append(i - 59)
                    else:
                        false_alarms += 1
                    break
            else:
                missed += shifted
    return {"streams_each": 20, "false_alarm_streams": false_alarms, "missed_shifts": missed,
            "median_delay_outcomes": None if not delays else float(np.median(delays)),
            "max_delay_outcomes": None if not delays else int(max(delays))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="write the reports as JSON")
    parser.add_argument("--first-seed", type=int, default=0, help="first of the ten series seeds (100 for the held-out set)")
    arguments = parser.parse_args()
    evaluator = ComparativeEvaluator()
    records: dict[str, list] = {name: [] for name in (*FAMILIES, "time_to_event", "hidden_markov", "kalman_position")}
    timings: dict[str, list] = {"A": [], "B": [], "C": []}
    counts: dict[str, int] = {"requests": 0, "abstained": 0}

    series_cases(records, timings, counts, range(arguments.first_seed, arguments.first_seed + 10))
    other_cases(records)
    parity = agent_parity(timings)

    # Brier score for probabilities needs squared error; every other family uses the forecast profile (absolute error)
    probability_families = {"time_to_event", "hidden_markov"}
    squared = dict(evaluator.profiles["forecast"], error="squared", min_coverage=None)
    brier = ComparativeEvaluator({**evaluator.section, "profiles": {**evaluator.profiles, "probability": squared}})

    reports: dict[str, Any] = {}
    print(f"{'family':<18}{'cases':>7}{'blocks':>7}{'A/base':>9}{'B/cand':>9}{'ratio':>8}{'95% interval':>18}{'cover':>7}  verdict")
    for name, cases in [*records.items(), ("all_series", [c for f in FAMILIES for c in records[f]])]:
        if name in probability_families:
            report = brier.evaluate(cases, profile="probability")
        else:
            report = evaluator.evaluate(cases, profile="forecast")
        m = report["metrics"]
        interval = m["error_ratio_interval"]
        coverage = "-" if m["coverage"] is None else f"{m['coverage']:.3f}"
        print(f"{name:<18}{m['cases']:>7}{m['blocks']:>7}{m['baseline_error']:>9.4f}{m['candidate_error']:>9.4f}{m['error_ratio']:>8.3f}"
              f"{'[%.3f, %.3f]' % tuple(interval):>18}{coverage:>7}  {report['verdict']}")
        reports[name] = report

    tracemalloc.start()
    engine = PredictionEngine()
    end = time.time()
    values = seasonal(np.random.default_rng(1), 2000)
    engine.predict(TENANT, {"target": {"target_id": "big", "type": "continuous", "unit": "u"},
                            "horizon": {"steps": 12, "step_seconds": STEP},
                            "data": {"observations": [{"observed_at": end - (1999 - i) * STEP, "value": float(v)} for i, v in enumerate(values)]}})
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    latency = {name: {"p50_ms": float(np.percentile(v, 50) * 1000), "p95_ms": float(np.percentile(v, 95) * 1000), "n": len(v)}
               for name, v in timings.items()}
    resources = {"latency": latency, "peak_traced_mib_2000_points_12_steps": peak / 1024 / 1024,
                 "abstention": counts, "agent_parity": parity,
                 "drift_level_shift": drift_detection("level"), "drift_noise_growth": drift_detection("noise")}
    print(json.dumps(resources, indent=2))
    print("note: A/base and B/cand are mean absolute errors (Brier scores for time_to_event and hidden_markov).")
    if arguments.out:
        with open(arguments.out, "w", encoding="utf-8") as handle:
            json.dump({"reports": reports, "resources": resources}, handle, indent=2)
    return 0 if reports["all_series"]["verdict"] == "meets_gates" and not parity["differing"] else 1


if __name__ == "__main__":
    sys.exit(main())

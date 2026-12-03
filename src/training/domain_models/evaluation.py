"""Test-partition evaluation, declared gates and runtime benchmarks.

Selective-use numbers come from the same :func:`assess_interval` rule the
runtime applies.  A missing gate, unknown tolerance, reused test split or
undefined statistic makes a verdict *inconclusive*; nothing is defaulted to a
pass and no threshold is invented here.
"""
from __future__ import annotations

import math
import time
import tracemalloc

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np  # type: ignore

from src.agents.stem.modules.domain_bundle import PAIR_FILES, LoadedPair, load_pair
from src.agents.stem.modules.domain_contracts import (EXPLORATORY_USE, ReferenceAdapter, canonical_bytes,
                                                      check_contract_against_adapter)
from src.agents.stem.modules.domain_runtime import DomainModelAdvisor, assess_interval
from src.agents.stem.modules.domain_surrogate import SupportRegion, transform_features
from src.agents.stem.modules.domain_uncertainty import (BASELINE, LEARNED, absolute_scores, conformal_correction,
                                                        interval_score, pinball_loss, quantile_levels, residuals)

from .artifacts import timestamp
from .dataset import Dataset, Matrix, check_deadline
from .fit import fit_linear, point_predictions, transform_target
from .settings import TargetPlan, TrainingSettings

EVALUATION_SCHEMA = "slai.domain.evaluation/1"
BENCHMARK_SCHEMA = "slai.domain.benchmark/1"
LEDGER_FILE = "test_ledger.jsonl"
PASSED, FAILED, INCONCLUSIVE = "passed", "failed", "inconclusive"
Z_95 = 1.959963984540054
BOOTSTRAP_REPLICATES = 2000


def _number(value: Any) -> Optional[float]:
    value = float(value)
    return value if math.isfinite(value) else None


def wilson_interval(successes: int, total: int) -> Tuple[Optional[float], Optional[float]]:
    if total <= 0:
        return None, None
    p = successes / total
    denominator = 1.0 + Z_95 ** 2 / total
    centre = (p + Z_95 ** 2 / (2 * total)) / denominator
    half = Z_95 * math.sqrt(p * (1 - p) / total + Z_95 ** 2 / (4 * total ** 2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def proportion(flags: np.ndarray, clusters: Sequence[str], seed: int) -> Dict[str, Any]:
    """Rate with a 95% interval; grouped data use a cluster bootstrap."""
    total = int(flags.size)
    successes = int(np.sum(flags))
    result: Dict[str, Any] = {"count": successes, "total": total,
                              "rate": successes / total if total else None}
    names = sorted(set(clusters))
    if not total or len(names) == total:
        low, high = wilson_interval(successes, total)
        result.update(lower_95=low, upper_95=high, interval="wilson")
        return result
    position = {name: i for i, name in enumerate(names)}
    owner = np.array([position[c] for c in clusters])
    hits = np.bincount(owner, weights=flags.astype(float), minlength=len(names))
    sizes = np.bincount(owner, minlength=len(names)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(BOOTSTRAP_REPLICATES, len(names)))
    rates = hits[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    result.update(lower_95=float(np.quantile(rates, 0.025)), upper_95=float(np.quantile(rates, 0.975)),
                  interval="cluster_bootstrap", clusters=len(names))
    return result


def _error_summary(error: np.ndarray) -> Dict[str, Optional[float]]:
    if error.size == 0:
        return {k: None for k in ("mae", "rmse", "median", "p95", "p99", "max")}
    return {"mae": float(error.mean()), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "median": float(np.median(error)), "p95": float(np.quantile(error, 0.95)),
            "p99": float(np.quantile(error, 0.99)), "max": float(error.max())}


def _limits(plan: TargetPlan, reference: np.ndarray) -> Optional[np.ndarray]:
    contract = plan.contract
    candidates = []
    if contract.tolerance_absolute is not None:
        candidates.append(np.full(reference.shape, contract.tolerance_absolute))
    if contract.tolerance_relative is not None:
        candidates.append(contract.tolerance_relative * np.maximum(np.abs(reference), contract.relative_floor))
    return np.min(np.vstack(candidates), axis=0) if candidates else None


def _slices(plan: TargetPlan, matrix: Matrix, values: Mapping[str, np.ndarray]) -> List[Dict[str, Any]]:
    """Means by design family and by thirds of every supported feature range."""
    contract = plan.contract
    masks: List[Tuple[str, np.ndarray]] = []
    for family in sorted({row.family for row in matrix.rows}):
        masks.append((f"family={family}", np.array([row.family == family for row in matrix.rows])))
    normalized = SupportRegion.normalize(contract, matrix.x) if len(matrix) else matrix.x
    for column, spec in enumerate(contract.features):
        if spec.kind == "categorical":
            for code, label in enumerate(spec.categories):
                masks.append((f"{spec.name}={label}", matrix.x[:, column] == code))
            continue
        for index, label in enumerate(("low", "middle", "high")):
            low, high = index / 3.0, (index + 1) / 3.0 + (1e-9 if index == 2 else 0.0)
            masks.append((f"{spec.name}:{label}", (normalized[:, column] >= low) & (normalized[:, column] < high)))
    result = []
    for name, mask in masks:
        if not mask.any():
            continue
        entry: Dict[str, Any] = {"slice": name, "count": int(mask.sum())}
        for key, array in values.items():
            selected = array[mask]
            selected = selected[np.isfinite(selected)]
            entry[key] = float(selected.mean()) if selected.size else None
        result.append(entry)
    return result


def surrogate_metrics(plan: TargetPlan, dataset: Dataset, pair: LoadedPair) -> Dict[str, Any]:
    contract = pair.contract
    test, train = dataset.partitions["test"], dataset.partitions["train"]
    point = pair.surrogate.predict(test.x)
    valid = contract.valid_output(point)
    error = np.where(valid, np.abs(np.where(valid, point, 0.0) - test.y), np.nan)
    finite = error[valid]
    summary = _error_summary(finite)
    relative = finite / np.maximum(np.abs(test.y[valid]), contract.relative_floor)
    limits = _limits(plan, test.y)
    violation = None
    if limits is not None:
        violation = float(np.mean(~valid | (np.nan_to_num(error, nan=np.inf) > limits)))
    constant = float(np.median(train.y))
    linear = fit_linear(transform_features(contract, train.x), transform_target(contract, train.y),
                        contract, 1e-8)
    linear_point = point_predictions(contract, linear, test.x)
    baselines = {"constant_median_mae": _number(np.mean(np.abs(constant - test.y))),
                 "linear_ridge_mae": _number(np.mean(np.abs(linear_point - test.y)))}
    for name in ("constant_median", "linear_ridge"):
        reference = baselines[f"{name}_mae"]
        baselines[f"improvement_over_{name}"] = (
            None if not reference or summary["mae"] is None else 1.0 - summary["mae"] / reference)
    return {"count": len(test), "invalid_prediction_rate": float(np.mean(~valid)), **summary,
            "relative_error": {"floor": contract.relative_floor, **_error_summary(relative)},
            "tolerance_violation_rate": violation, "baselines": baselines,
            "slices": _slices(plan, test, {"mae": error})}


def uncertainty_metrics(plan: TargetPlan, dataset: Dataset, pair: LoadedPair, seed: int) -> Dict[str, Any]:
    contract, model = pair.contract, pair.uncertainty
    test = dataset.partitions["test"]
    point = pair.surrogate.predict(test.x)
    residual = residuals(contract, test.y, point)
    usable_rows = np.isfinite(residual) & contract.valid_output(point)
    low_q, high_q, crossed = model.residual_quantiles(test.x)
    levels = quantile_levels(model.alpha)
    report: Dict[str, Any] = {
        "active_method": model.active_method, "nominal_coverage": model.nominal_coverage,
        "coverage_basis": model.coverage_basis, "count": len(test),
        "unscored_rows": int(np.sum(~usable_rows)),
        "quantile_crossing_rate": float(np.mean(crossed)),
        "pinball": {str(tau): float(np.mean(pinball_loss(residual[usable_rows], pred[usable_rows], tau)))
                    for tau, pred in zip(levels, (low_q, high_q))},
        "raw_learned_coverage": float(np.mean((residual >= low_q) & (residual <= high_q) & usable_rows)),
        "methods": {}}
    for method in (LEARNED, BASELINE):
        if not model.usable(method):
            report["methods"][method] = {"usable": False, "reason": "no_finite_calibrated_interval"}
            continue
        lower, upper = model.interval(test.x, point, method)
        residual_low, residual_high = model.residual_bounds(test.x, method)
        covered = (test.y >= lower) & (test.y <= upper) & usable_rows
        width = upper - lower
        scored = usable_rows & np.isfinite(width)
        report["methods"][method] = {
            "usable": True, "coverage": proportion(covered, test.clusters, seed),
            "width": {"mean": _number(np.mean(width[scored])), "median": _number(np.median(width[scored])),
                      "p95": _number(np.quantile(width[scored], 0.95))},
            "interval_score": _number(np.mean(interval_score(test.y[scored], lower[scored], upper[scored],
                                                             model.alpha))),
            "residual_space_interval_score": _number(np.mean(interval_score(
                residual[scored], residual_low[scored], residual_high[scored], model.alpha))),
            "miss_below_rate": float(np.mean(test.y < lower)), "miss_above_rate": float(np.mean(test.y > upper)),
            "slices": _slices(plan, test, {"coverage": covered.astype(float),
                                           "width": np.where(scored, width, np.nan)})}
    return report


def gate_decisions(plan: TargetPlan, pair: LoadedPair, matrix: Matrix) -> List[Tuple[str, Optional[float]]]:
    """Apply the runtime gating order to each row; returns (reason, limit)."""
    contract = pair.contract
    if len(matrix) == 0:
        return []
    inside = np.array([not contract.domain_violations(row) for row in matrix.x])
    supported = np.zeros(len(matrix), dtype=bool)
    if inside.any():
        supported[inside] = pair.surrogate.support.contains(matrix.x[inside])
    decisions: List[Tuple[str, Optional[float]]] = [
        ("out_of_domain" if not inside[i] else "joint_domain_gap", None) for i in range(len(matrix))]
    chosen = np.nonzero(inside & supported)[0]
    if chosen.size == 0:
        return decisions
    if not pair.uncertainty.usable():
        for i in chosen:
            decisions[i] = ("uncalibrated_interval", None)
        return decisions
    x = matrix.x[chosen]
    point = pair.surrogate.predict(x)
    lower, upper = pair.uncertainty.interval(x, point)
    valid = contract.valid_output(point)
    for position, index in enumerate(chosen):
        if not valid[position]:
            decisions[index] = ("invalid_prediction", None)
            continue
        verdict = assess_interval(float(point[position]), float(lower[position]), float(upper[position]),
                                  tolerance_absolute=contract.tolerance_absolute,
                                  tolerance_relative=contract.tolerance_relative,
                                  relative_floor=contract.relative_floor)
        decisions[index] = (verdict.reason, verdict.tolerance)
    return decisions


def selective_metrics(plan: TargetPlan, pair: LoadedPair, matrix: Matrix, seed: int) -> Dict[str, Any]:
    decisions = gate_decisions(plan, pair, matrix)
    total = len(decisions)
    accepted = np.array([reason == "within_tolerance" for reason, _ in decisions], dtype=bool)
    reasons: Dict[str, int] = {}
    for reason, _ in decisions:
        reasons[reason] = reasons.get(reason, 0) + 1
    report: Dict[str, Any] = {"count": total, "accepted": int(accepted.sum()),
                              "acceptance_rate": float(accepted.mean()) if total else None,
                              "fallback_rate": float(1.0 - accepted.mean()) if total else None,
                              "decision_reasons": reasons}
    if not accepted.any():
        report.update(accepted_coverage=None, unsafe_acceptance=None, accepted_mae=None)
        return report
    index = np.nonzero(accepted)[0]
    x, y = matrix.x[index], matrix.y[index]
    point = pair.surrogate.predict(x)
    lower, upper = pair.uncertainty.interval(x, point)
    limits = np.array([decisions[i][1] for i in index], dtype=float)
    clusters = [matrix.clusters[i] for i in index]
    unsafe = np.abs(y - point) > limits
    report.update(accepted_coverage=proportion((y >= lower) & (y <= upper), clusters, seed),
                  unsafe_acceptance=proportion(unsafe, clusters, seed),
                  unsafe_fraction_of_all=float(unsafe.sum() / total),
                  accepted_mae=float(np.mean(np.abs(y - point))))
    return report


def malformed_input_cases(pair: LoadedPair, matrix: Matrix) -> Dict[str, Any]:
    """Broken requests must be refused by the runtime without any estimate."""
    contract = pair.contract
    adapter = check_contract_against_adapter(contract)
    advisor = DomainModelAdvisor.for_evaluation(pair)
    values = contract.feature_mapping(matrix.x[0])
    good = {name: {"value": values[name], "unit": unit} for name, unit in adapter.inputs}
    first = adapter.inputs[0][0]
    cases = {
        "missing_feature": {k: v for k, v in good.items() if k != first},
        "extra_feature": {**good, "unexpected": {"value": 1.0, "unit": "1"}},
        "unknown_unit": {**good, first: {"value": 1.0, "unit": "not_a_unit"}},
        "not_a_number": {**good, first: {"value": float("nan"), "unit": good[first]["unit"]}},
        "text_value": {**good, first: {"value": "1.0; import os", "unit": good[first]["unit"]}},
        "bare_value": {**good, first: 1.0},
    }
    outcomes = {name: advisor.estimate(contract.target_id, features, EXPLORATORY_USE).status
                for name, features in cases.items()}
    return {"count": len(outcomes), "refused": sum(s == "unavailable" for s in outcomes.values()),
            "outcomes": outcomes}


# ---------------------------------------------------------------------------
# Test-reuse ledger
# ---------------------------------------------------------------------------
def record_test_use(dataset: Dataset, pair: LoadedPair, write: bool = True) -> Dict[str, Any]:
    """Remember which distinct candidates have already seen this test split."""
    path = dataset.directory / LEDGER_FILE
    split = dataset.split_digest("test")
    identity = str(pair.manifest["content_digest"])
    seen: List[str] = []
    if path.is_file():
        import json

        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                if entry["test_split_digest"] == split:
                    seen.append(str(entry["content_digest"]))
            except (ValueError, KeyError, TypeError):
                seen.append("unreadable_entry")
    others = sorted({item for item in seen if item != identity})
    if write and identity not in seen:
        with path.open("ab") as stream:
            stream.write(canonical_bytes({"test_split_digest": split, "content_digest": identity,
                                          "evaluated_at": timestamp()}) + b"\n")
    return {"test_split_digest": split, "previous_other_candidates": len(others), "reused": bool(others)}


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------
def _gate(name: str, declared: Any, observed: Any, passes: Callable[[float, float], bool]) -> Dict[str, Any]:
    if declared is None:
        status, reason = INCONCLUSIVE, "gate_not_declared"
    elif observed is None:
        status, reason = INCONCLUSIVE, "statistic_unavailable"
    else:
        status, reason = (PASSED, "met") if passes(float(observed), float(declared)) else (FAILED, "not_met")
    return {"gate": name, "declared": declared, "observed": observed, "status": status, "reason": reason}


def combine(results: Sequence[Mapping[str, Any]]) -> str:
    states = {item["status"] for item in results}
    if FAILED in states:
        return FAILED
    return INCONCLUSIVE if INCONCLUSIVE in states or not states else PASSED


def evaluation_gates(plan: TargetPlan, dataset: Dataset, ds: Mapping[str, Any], dum: Mapping[str, Any],
                     selective: Mapping[str, Any], stress: Mapping[str, Any], malformed: Mapping[str, Any],
                     ledger: Mapping[str, Any]) -> List[Dict[str, Any]]:
    declared = dict(plan.gates or {})
    counts = dataset.manifest["counts"]
    active = dum["methods"][dum["active_method"]]
    coverage = active["coverage"]["lower_95"] if active["usable"] else None
    width = active["width"]["median"] if active["usable"] else None
    unsafe = selective.get("unsafe_acceptance")
    at_least, at_most = (lambda a, b: a >= b), (lambda a, b: a <= b)
    results = [
        _gate("min_train_count", declared.get("min_train_count"), counts["train"], at_least),
        _gate("min_calibration_count", declared.get("min_calibration_count"), counts["calibration"], at_least),
        _gate("min_test_count", declared.get("min_test_count"), counts["test"], at_least),
        _gate("max_mae", declared.get("max_mae"), ds["mae"], at_most),
        _gate("max_p99_absolute_error", declared.get("max_p99_absolute_error"), ds["p99"], at_most),
        _gate("max_tolerance_violation_rate", declared.get("max_tolerance_violation_rate"),
              ds["tolerance_violation_rate"], at_most),
        _gate("min_coverage_lower_confidence", declared.get("min_coverage_lower_confidence"), coverage, at_least),
        _gate("max_median_interval_width", declared.get("max_median_interval_width"), width, at_most),
        _gate("max_unsafe_acceptance_upper_confidence", declared.get("max_unsafe_acceptance_upper_confidence"),
              None if not unsafe else unsafe["upper_95"], at_most),
        _gate("min_acceptance_rate", declared.get("min_acceptance_rate"), selective["acceptance_rate"], at_least),
        _gate("min_baseline_mae_improvement", declared.get("min_baseline_mae_improvement"),
              ds["baselines"]["improvement_over_constant_median"], at_least),
    ]
    allow = declared.get("allow_baseline_interval")
    learned = dum["active_method"] == LEARNED
    results.append({"gate": "allow_baseline_interval", "declared": allow, "observed": dum["active_method"],
                    "status": INCONCLUSIVE if allow is None else PASSED if learned or allow else FAILED,
                    "reason": "gate_not_declared" if allow is None else "met" if learned or allow else "not_met"})

    def invariant(name: str, ok: bool, observed: Any) -> None:
        results.append({"gate": name, "declared": True, "observed": observed,
                        "status": PASSED if ok else FAILED, "reason": "met" if ok else "not_met"})

    invariant("calibrated_interval_available", bool(active["usable"]), active["usable"])
    invariant("stress_cases_never_accepted", not stress.get("accepted"), stress.get("accepted", 0))
    invariant("malformed_inputs_refused", malformed["refused"] == malformed["count"], malformed["refused"])
    if ledger["reused"]:
        results.append({"gate": "untouched_test_split", "declared": True,
                        "observed": ledger["previous_other_candidates"], "status": INCONCLUSIVE,
                        "reason": "test_split_reused"})
    return results


def evaluate_pair(plan: TargetPlan, dataset: Dataset, pair: LoadedPair, *, seed: int, config_digest: str,
                  record: bool = True, deadline: Optional[float] = None) -> Dict[str, Any]:
    check_deadline(deadline)
    ledger = record_test_use(dataset, pair, write=record)
    ds = surrogate_metrics(plan, dataset, pair)
    dum = uncertainty_metrics(plan, dataset, pair, seed)
    check_deadline(deadline)
    selective = selective_metrics(plan, pair, dataset.partitions["test"], seed)
    stress = selective_metrics(plan, pair, dataset.partitions["stress"], seed) \
        if len(dataset.partitions["stress"]) else {"count": 0, "accepted": 0}
    malformed = malformed_input_cases(pair, dataset.partitions["test"])
    gates = evaluation_gates(plan, dataset, ds, dum, selective, stress, malformed, ledger)
    if pair.manifest["provenance"].get("config_digest") != config_digest:
        # Thresholds edited after training could have been fitted to the results.
        gates.append({"gate": "configuration_unchanged_since_training", "declared": True, "observed": False,
                      "status": INCONCLUSIVE, "reason": "configuration_changed"})
    adapter = check_contract_against_adapter(pair.contract)
    return {"schema": EVALUATION_SCHEMA, "target_id": pair.contract.target_id, "pair_digest": pair.pair_digest,
            "content_digest": pair.manifest["content_digest"], "version": pair.version,
            "dataset_digest": dataset.content_digest, "evaluated_at": timestamp(), "test_ledger": ledger,
            "surrogate": ds, "uncertainty": dum, "selective_use": selective, "stress": stress,
            "malformed_inputs": malformed, "gates": gates, "verdict": combine(gates),
            "reference_cost_class": adapter.cost_class,
            "promotable_reference": adapter.cost_class == "numerical"}


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def _timings(samples: Sequence[float]) -> Dict[str, float]:
    values = np.asarray(samples) * 1000.0
    return {"count": int(values.size), "mean_ms": float(values.mean()), "p50_ms": float(np.median(values)),
            "p95_ms": float(np.quantile(values, 0.95))}


def _clock(function: Callable[[], Any]) -> float:
    started = time.perf_counter()
    function()
    return time.perf_counter() - started


def _requests(pair: LoadedPair, adapter: ReferenceAdapter, matrix: Matrix) -> List[Dict[str, Any]]:
    result = []
    for row in matrix.x:
        values = pair.contract.feature_mapping(row)
        result.append({name: {"value": values[name], "unit": unit} for name, unit in adapter.inputs})
    return result


def benchmark_pair(plan: TargetPlan, settings: TrainingSettings, dataset: Dataset, pair: LoadedPair, *,
                   seed: int, deadline: Optional[float] = None) -> Dict[str, Any]:
    """Compare the reference with the complete gated path, fallbacks included."""
    contract = pair.contract
    adapter = check_contract_against_adapter(contract)
    options = settings.section("benchmark")
    test = dataset.partitions["test"]
    count = min(len(test), options["max_cases"])
    chosen = np.sort(np.random.default_rng(seed).permutation(len(test))[:count])
    matrix = Matrix(test.x[chosen], test.y[chosen], tuple(test.rows[i] for i in chosen),
                    tuple(test.clusters[i] for i in chosen))
    requests = _requests(pair, adapter, matrix)
    mappings = [contract.feature_mapping(row) for row in matrix.x]
    singles = [row[None, :] for row in matrix.x]
    repeats = options["repeats"]

    def inference(x: np.ndarray) -> None:
        point = pair.surrogate.predict(x)
        if pair.uncertainty.usable():
            pair.uncertainty.interval(x, point)

    reference, model_only = [], []
    for _ in range(repeats):
        check_deadline(deadline)
        reference.extend(_clock(lambda v=v: adapter.run(v)) for v in mappings)
        model_only.extend(_clock(lambda x=x: inference(x)) for x in singles)
    loads, firsts = [], []
    for _ in range(max(repeats, 3)):
        started = time.perf_counter()
        fresh = load_pair(pair.directory)
        loads.append(time.perf_counter() - started)
        advisor = DomainModelAdvisor.for_evaluation(fresh)
        firsts.append(_clock(lambda: advisor.estimate(contract.target_id, requests[0])))
    advisor = DomainModelAdvisor.for_evaluation(pair, shadow_every=options["shadow_every"])
    end_to_end: List[float] = []
    statuses: Dict[str, int] = {}
    cpu_started = time.process_time()
    for _ in range(repeats):
        check_deadline(deadline)
        for request in requests:
            started = time.perf_counter()
            outcome = advisor.estimate(contract.target_id, request, EXPLORATORY_USE)
            end_to_end.append(time.perf_counter() - started)
            key = f"{outcome.status}:{outcome.reason_code}"
            statuses[key] = statuses.get(key, 0) + 1
    cpu_per_request = (time.process_time() - cpu_started) / max(len(end_to_end), 1)
    batch = _clock(lambda: inference(matrix.x))
    tracemalloc.start()
    loaded = load_pair(pair.directory)
    loaded.surrogate.predict(matrix.x)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    cached = DomainModelAdvisor.for_evaluation(pair, cache_entries=len(requests) + 1)
    for request in requests:
        cached.estimate(contract.target_id, request)
    hits = [_clock(lambda r=r: cached.estimate(contract.target_id, r)) for r in requests]
    # Simplest alternative: linear ridge with one split-conformal residual.
    train, calibration = dataset.partitions["train"], dataset.partitions["calibration"]
    linear = fit_linear(transform_features(contract, train.x), transform_target(contract, train.y),
                        contract, 1e-8)
    calibration_point = point_predictions(contract, linear, calibration.x)
    correction, _, _ = conformal_correction(
        absolute_scores(residuals(contract, calibration.y, calibration_point), 0.0), plan.alpha)
    linear_point = point_predictions(contract, linear, matrix.x)
    linear_residual = residuals(contract, matrix.y, linear_point)
    linear_report = {
        "mae": _number(np.mean(np.abs(linear_point - matrix.y))),
        "correction": correction,
        "coverage": None if correction is None else float(np.mean(np.abs(linear_residual) <= correction)),
        "latency": _timings([_clock(lambda x=x: point_predictions(contract, linear, x)) for x in singles])}

    reference_timing, total_timing = _timings(reference), _timings(end_to_end)
    speedup = reference_timing["mean_ms"] / total_timing["mean_ms"] if total_timing["mean_ms"] > 0 else None
    provenance = pair.manifest.get("provenance", {})
    data_ms = float(dataset.manifest["reference_total_elapsed_ms"])
    training_ms = float(provenance.get("training_elapsed_seconds", 0.0)) * 1000.0
    saving = reference_timing["mean_ms"] - total_timing["mean_ms"]
    gate = _gate("min_net_speedup", dict(plan.gates or {}).get("min_net_speedup"), speedup, lambda a, b: a >= b)
    return {
        "schema": BENCHMARK_SCHEMA, "target_id": contract.target_id, "pair_digest": pair.pair_digest,
        "content_digest": pair.manifest["content_digest"], "dataset_digest": dataset.content_digest,
        "measured_at": timestamp(), "cases": count, "repeats": repeats,
        "reference": reference_timing, "model_inference": _timings(model_only),
        "end_to_end": total_timing, "end_to_end_outcomes": statuses,
        "shadow_every": options["shadow_every"],
        "cold": {"bundle_load": _timings(loads), "first_request": _timings(firsts),
                 "note": "in-process reload; the operating-system file cache is warm"},
        "cache_hits": _timings(hits),
        "batch": {"rows": count, "seconds": batch, "rows_per_second": count / batch if batch > 0 else None},
        "cpu_ms_per_request": cpu_per_request * 1000.0, "peak_traced_bytes": int(peak),
        "artifact_bytes": sum((pair.directory / name).stat().st_size for name in PAIR_FILES),
        "linear_fixed_residual_alternative": linear_report,
        "net_speedup": speedup,
        "cost": {"reference_data_ms": data_ms, "training_ms": training_ms,
                 "mean_saving_ms_per_request": saving,
                 "break_even_requests": math.ceil((data_ms + training_ms) / saving) if saving > 0 else None},
        "gates": [gate], "verdict": combine([gate]),
    }


__all__ = ["EVALUATION_SCHEMA", "BENCHMARK_SCHEMA", "LEDGER_FILE", "PASSED", "FAILED", "INCONCLUSIVE",
           "wilson_interval", "proportion", "surrogate_metrics", "uncertainty_metrics", "gate_decisions",
           "selective_metrics", "malformed_input_cases", "record_test_use", "combine", "evaluation_gates",
           "evaluate_pair", "benchmark_pair"]

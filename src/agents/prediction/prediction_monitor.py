"""Reconcile issued forecasts with outcomes and watch for degradation.

An outcome is bound to one forecast, target, step and observation time.  Identical replays are
idempotent; a different value for the same step is accepted only as the next revision.  Health is
reported, never acted on: this module does not retrain, switch models or change policy.  Drift uses
the adaptive-window cut test of Bifet and Gavalda (2007) on a bounded window of per-outcome losses;
that bound is conservative on short windows, so sustained interval misses are also tested directly.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections import OrderedDict
from collections.abc import Mapping
from threading import RLock
from typing import Any

import numpy as np
from scipy.special import bdtrc

from .prediction_types import ForecastState, PredictionSettings
from .utils.prediction_errors import OutcomeConflictError, PredictionBudgetError, PredictionValidationError
from .utils.prediction_helpers import digest, fields, identifier, integer, number, text, timestamp, vector

_OUTCOME_OPTIONAL = ("step", "observed_at", "available_at", "value", "category", "state", "duration", "event_observed",
                     "missing", "revision", "model_id", "model_version", "config_revision", "invalidate")


def adwin_change(values: np.ndarray, delta: float, minimum: int = 10) -> bool:
    """Is there a split of the window whose two means differ by more than the ADWIN bound?"""
    n = len(values)
    if n < 2 * minimum:
        return False
    cumulative = np.cumsum(values)
    left = np.arange(minimum, n - minimum + 1)
    right = n - left
    mean_left = cumulative[left - 1] / left
    mean_right = (cumulative[-1] - cumulative[left - 1]) / right
    harmonic = 1.0 / (1.0 / left + 1.0 / right)
    log_term = math.log(2.0 * n / delta)
    variance = float(np.var(values))
    bound = np.sqrt(2.0 / harmonic * variance * log_term) + 2.0 / (3.0 * harmonic) * log_term
    return bool(np.any(np.abs(mean_left - mean_right) > bound))


class PredictionMonitor:
    def __init__(self, settings: PredictionSettings) -> None:
        self.settings = settings
        self._scores: dict[tuple[str, str, str], OrderedDict[tuple[str, int], dict[str, Any]]] = {}
        self._lock = RLock()

    # ------------------------------------------------------------------ reconciliation
    def reconcile(self, record: dict[str, Any], outcome: Any, now: float) -> tuple[dict[str, Any], str]:
        """Apply one outcome to a forecast record.  Returns the updated record and what happened."""
        item = fields(outcome, (), _OUTCOME_OPTIONAL, name="outcome")
        for key, expected in (("model_id", record["model_id"]), ("model_version", record["model_version"]),
                              ("config_revision", record["config_revision"])):
            if item.get(key) is not None and str(item[key]) != str(expected):
                raise OutcomeConflictError("The outcome is bound to a different model or configuration", context={"field": key})
        if record["state"] == ForecastState.INVALIDATED.value:
            raise OutcomeConflictError("The forecast was invalidated")
        if item.get("invalidate") is not None:
            record = {**record, "state": ForecastState.INVALIDATED.value, "invalidated_reason": text(item["invalidate"], "invalidate", 120)}
            self._forget(record)
            return record, "invalidated"
        if record["status"] == "abstained":
            raise PredictionValidationError("An abstained forecast has no outcome to reconcile", context={"field": "forecast_id"})

        steps = {int(f["step"]): f for f in record["forecasts"]}
        step = integer(item.get("step", 1), "outcome.step", 1, max(steps))
        if step not in steps:
            raise PredictionValidationError("The forecast has no such step", context={"field": "outcome.step"})
        normalised = self._normalise(record, steps[step], item, now)
        revision = integer(item.get("revision", 0), "outcome.revision", 0, 10_000)
        fingerprint = digest(normalised)
        outcomes = dict(record.get("outcomes", {}))
        current = outcomes.get(str(step))
        if current is None:
            if revision != 0:
                raise OutcomeConflictError("The first outcome of a step is revision 0", context={"revision": revision})
            result = "recorded"
        elif revision == current["revision"] and fingerprint == current["digest"]:
            return record, "duplicate"
        elif revision == current["revision"] + 1:
            result = "corrected"
        else:
            raise OutcomeConflictError("A different outcome needs the next revision number",
                                       context={"current_revision": current["revision"], "received": revision})
        score = self._score(record, steps[step], normalised)
        outcomes[str(step)] = {**normalised, "revision": revision, "digest": fingerprint, "score": score}
        state = ForecastState.RECONCILED if len(outcomes) >= len(steps) else ForecastState.PARTIAL
        record = {**record, "outcomes": outcomes, "state": state.value}
        self._remember(record, step, score)
        return record, result

    def _normalise(self, record: Mapping[str, Any], forecast: Mapping[str, Any], item: Mapping[str, Any], now: float) -> dict[str, Any]:
        skew = self.settings.time["max_clock_skew_seconds"]
        observed = timestamp(item.get("observed_at"), "outcome.observed_at")
        available = observed if item.get("available_at") is None else timestamp(item["available_at"], "outcome.available_at")
        if available < observed - skew or observed > now + skew or available > now + skew:
            raise PredictionValidationError("Outcome times are not consistent with the present", context={"field": "outcome.observed_at"})
        if observed <= record["data_cutoff_epoch"] - skew and record["target"]["type"] == "continuous" and forecast.get("time_epoch") is None:
            raise PredictionValidationError("The outcome predates the forecast", context={"field": "outcome.observed_at"})
        expected_time = forecast.get("time_epoch")
        if expected_time is not None:
            tolerance = self.settings.time["regular_tolerance"] * record["step_seconds"] + skew
            if abs(observed - expected_time) > tolerance:
                raise PredictionValidationError("The observation time does not match the forecast step", context={"field": "outcome.observed_at"})
        out: dict[str, Any] = {"observed_at": observed, "available_at": available}
        if item.get("missing") is True:
            return {**out, "missing": True}
        kind = record["target"]["type"]
        if kind == "continuous":
            out["value"] = number(item.get("value"), "outcome.value")
        elif kind == "categorical":
            names = tuple(forecast["probabilities"])
            category = item.get("category")
            if category not in names:
                raise PredictionValidationError("Unknown outcome category", context={"field": "outcome.category"})
            out["category"] = category
        elif kind == "state":
            out["state"] = vector(item.get("state"), len(forecast["mean"]), "outcome.state").tolist()
        else:
            out["duration"] = number(item.get("duration"), "outcome.duration", 0.0)
            if not isinstance(item.get("event_observed"), bool):
                raise PredictionValidationError("event_observed must say whether the event happened or was censored", context={"field": "outcome.event_observed"})
            out["event_observed"] = item["event_observed"]
        return out

    def _score(self, record: Mapping[str, Any], forecast: Mapping[str, Any], outcome: Mapping[str, Any]) -> dict[str, Any] | None:
        if outcome.get("missing"):
            return None
        kind = record["target"]["type"]
        epsilon = self.settings.uncertainty["log_loss_epsilon"]
        if kind == "continuous":
            error = forecast["point"] - outcome["value"]
            score: dict[str, Any] = {"error": error, "absolute_error": abs(error)}
            if forecast.get("interval"):
                low, high = forecast["interval"]
                score["covered"] = bool(low <= outcome["value"] <= high)
                score["loss"] = 0.0 if score["covered"] else 1.0
            elif record.get("calibration_mae"):
                score["loss"] = min(1.0, abs(error) / (4.0 * record["calibration_mae"]))
            return score
        if kind == "categorical":
            p = forecast["probabilities"]
            brier = sum((p[c] - (c == outcome["category"])) ** 2 for c in p)
            return {"brier": brier, "log_loss": -math.log(max(p[outcome["category"]], epsilon)), "loss": brier / 2.0,
                    "correct": max(p, key=p.get) == outcome["category"]}
        if kind == "state":
            error = np.asarray(forecast["mean"]) - np.asarray(outcome["state"])
            value = float(np.sqrt(np.mean(error * error)))
            return {"absolute_error": value, **({"loss": min(1.0, value / (4.0 * record["calibration_mae"]))} if record.get("calibration_mae") else {})}
        horizon = forecast.get("horizon_seconds")
        probability = forecast.get("event_probability")
        if horizon is None or probability is None or (not outcome["event_observed"] and outcome["duration"] < horizon):
            return None  # censored before the horizon: the label is unknown
        happened = bool(outcome["event_observed"] and outcome["duration"] <= horizon)
        brier = (probability - happened) ** 2
        return {"brier": brier, "loss": brier, "event": happened}

    # ------------------------------------------------------------------ health
    def _key(self, record: Mapping[str, Any]) -> tuple[str, str, str]:
        return record["tenant_id"], record["target"]["target_id"], record["model_id"]

    def _remember(self, record: Mapping[str, Any], step: int, score: Mapping[str, Any] | None) -> None:
        with self._lock:
            key = self._key(record)
            if key not in self._scores and len(self._scores) >= self.settings.limits["max_forecasts_indexed"]:
                raise PredictionBudgetError("Too many monitored targets")
            window = self._scores.setdefault(key, OrderedDict())
            entry = (record["forecast_id"], step)
            if score is None:
                window.pop(entry, None)
                return
            nominal = record.get("coverage")
            window[entry] = {**score, "nominal": nominal, "reference_mae": record.get("calibration_mae"),
                             "level_shift": record.get("level_shift")}
            while len(window) > self.settings.monitoring["window"]:
                window.popitem(last=False)

    def restore(self, record: Mapping[str, Any]) -> None:
        """Put the scores of a journalled forecast back into its window."""
        if record["state"] != ForecastState.INVALIDATED.value:
            for step, outcome in sorted(record.get("outcomes", {}).items(), key=lambda item: int(item[0])):
                self._remember(record, int(step), outcome.get("score"))

    def _forget(self, record: Mapping[str, Any]) -> None:
        with self._lock:
            window = self._scores.get(self._key(record))
            if window:
                for entry in [k for k in window if k[0] == record["forecast_id"]]:
                    del window[entry]

    def forget_forecast(self, record: Mapping[str, Any]) -> None:
        self._forget(record)

    def health(self, tenant_id: str, target_id: str | None = None) -> list[dict[str, Any]]:
        identifier(tenant_id, "tenant_id")
        cfg = self.settings.monitoring
        reports = []
        with self._lock:
            items = [(k, list(v.values())) for k, v in self._scores.items()
                     if k[0] == tenant_id and (target_id is None or k[1] == target_id)]
        for (_, target, model), scores in sorted(items):
            report: dict[str, Any] = {"target_id": target, "model_id": model, "outcomes": len(scores), "alerts": []}
            errors = [s["absolute_error"] for s in scores if "absolute_error" in s]
            covered = [s["covered"] for s in scores if "covered" in s]
            briers = [s["brier"] for s in scores if "brier" in s]
            if errors:
                report["mae"] = float(np.mean(errors))
            if covered:
                report["observed_coverage"] = float(np.mean(covered))
                report["nominal_coverage"] = next((s["nominal"] for s in reversed(scores) if s["nominal"]), None)
            if briers:
                report["brier"] = float(np.mean(briers))
            if len(scores) < cfg["min_outcomes"]:
                report["status"] = "insufficient_outcomes"
                reports.append(report)
                continue
            nominal = report.get("nominal_coverage")
            if nominal is not None and report["observed_coverage"] < nominal - cfg["coverage_tolerance"]:
                report["alerts"].append("coverage_below_nominal")
            recent = [s["covered"] for s in scores if "covered" in s][-cfg["min_outcomes"]:]
            misses = sum(not c for c in recent)
            # one-sided exact binomial test: so many misses in a short window are very unlikely at the nominal level
            if nominal is not None and len(recent) >= cfg["min_outcomes"] and misses and bdtrc(misses - 1, len(recent), 1.0 - nominal) < cfg["drift_delta"]:
                report["alerts"].append("recent_coverage_below_nominal")
            references = [s["reference_mae"] for s in scores if s.get("reference_mae")]
            if errors and references and report["mae"] > cfg["error_ratio_alert"] * float(np.mean(references)):
                report["alerts"].append("error_above_calibration")
            losses = np.asarray([s["loss"] for s in scores if "loss" in s], dtype=float)
            if adwin_change(losses, cfg["drift_delta"]):
                report["alerts"].append("drift_detected")
            jumps = [s["level_shift"] for s in scores[-cfg["min_outcomes"]:] if s.get("level_shift")]
            if jumps and jumps[-1]["points_since"] <= cfg["min_outcomes"]:
                report["alerts"].append("level_shift")
                report["level_shift"] = jumps[-1]
            report["status"] = "degraded" if report["alerts"] else "healthy"
            report["recommendation"] = "review_and_consider_retraining" if report["alerts"] else "none"
            reports.append(report)
        return reports


__all__ = ["PredictionMonitor", "adwin_change"]

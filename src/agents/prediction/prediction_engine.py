"""The Prediction subsystem facade: validate, pin settings, run a model within budget, record the result.

No model formulas live here.  Every operation takes a tenant id and a plain mapping and returns a
plain mapping.  Forecasts are advisory: nothing in this module executes an intervention.
"""
from __future__ import annotations

__version__ = "2.4.0"

import threading
import time
import uuid

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

from src.agents.base.modules.task_envelope import check_task
from logs.logger import get_logger  # pyright: ignore[reportMissingImports]

from . import prediction_data as pdata
from . import prediction_evaluation as pe
from . import prediction_selection as ps
from . import prediction_uncertainty as pu
from .models import event_models, state_models, temporal_models
from .prediction_memory import GuardedJournal, PredictionMemory
from .prediction_monitor import PredictionMonitor
from .prediction_registry import (PredictionRegistry, check_predictor_categorical, financial_output,
                                  plan_success_output, simulation_output)
from .prediction_types import (MODEL_IDS, RESULT_SCHEMA, SERIES_MODELS, SERIES_SCHEMA, Abstention, AbstentionReason,
                               ForecastState, Horizon, ModelManifest, ModelOutput, PredictionSettings,
                               ResultStatus, RuntimeLimits, Target, TargetType)
from .utils.config_loader import load_global_config, reload_config
from .utils.prediction_errors import (ModelArtifactError, PredictionBudgetError, PredictionDependencyError,
                                      PredictionError, PredictionNumericalError, PredictionTimeoutError, PredictionValidationError,
                                      UnsupportedModelError)
from .utils.prediction_helpers import (covariance, digest, fields, finite_list, identifier, integer, iso, matrix,
                                       number, one_of, sequence, text, timestamp, vector)

logger = get_logger("Prediction Engine")

_REQUEST_KEYS = ("target", "data")
_REQUEST_OPTIONAL = ("horizon", "as_of", "model", "coverage", "quantiles", "validity_seconds", "correlation_id",
                     "dataset_ref", "interval_method", "calibration_id")
_INTERVAL_METHODS = ("conformal", "adaptive_conformal", "model", "none")


class _Call:
    """One validated predict-like request against one pinned settings snapshot."""

    def __init__(self, engine: "PredictionEngine", tenant: str, request: Any, settings: PredictionSettings, now: float) -> None:
        item = fields(request, _REQUEST_KEYS, _REQUEST_OPTIONAL, name="request")
        self.tenant, self.settings, self.now = tenant, settings, now
        self.target = Target.parse(item["target"], settings)
        self.horizon = Horizon.parse(item.get("horizon"), settings)
        skew = settings.time["max_clock_skew_seconds"]
        self.as_of = now if item.get("as_of") is None else timestamp(item["as_of"], "as_of")
        if self.as_of > now + skew:
            raise PredictionValidationError("The data cutoff cannot be in the future", context={"field": "as_of"})
        self.data = item["data"]
        self.model = dict(fields(item.get("model") or {}, (), ("id", "parameters", "seasonal_period", "method", "model_name", "candidates"), name="model"))
        uncertainty = settings.uncertainty
        self.coverage = uncertainty["default_coverage"] if item.get("coverage") is None else number(item["coverage"], "coverage", 0.5, 0.999)
        levels = uncertainty["quantiles"] if item.get("quantiles") is None else tuple(
            number(q, "quantiles", 0.001, 0.999) for q in sequence(item["quantiles"], "quantiles", 32, 1))
        if list(levels) != sorted(set(levels)):
            raise PredictionValidationError("Quantiles must be strictly increasing", context={"field": "quantiles"})
        self.levels = levels
        validity = item.get("validity_seconds")
        validity = settings.time["validity_steps"] * self.horizon.step_seconds if validity is None else number(validity, "validity_seconds", 0.0)
        self.valid_until = now + min(validity, settings.time["max_validity_seconds"])
        self.correlation_id = None if item.get("correlation_id") is None else identifier(item["correlation_id"], "correlation_id")
        self.dataset_ref = None if item.get("dataset_ref") is None else text(item["dataset_ref"], "dataset_ref", 200)
        self.interval_method = None if item.get("interval_method") is None else one_of(item["interval_method"], _INTERVAL_METHODS, "interval_method")
        self.calibration_id = None if item.get("calibration_id") is None else identifier(item["calibration_id"], "calibration_id")
        self.input_digest: str | None = None
        self.origin: float | None = None
        self.selection: dict[str, Any] | None = None
        self.calibration_mae: float | None = None
        deadline = time.monotonic() + settings.limits["timeout_seconds"]

        def check() -> None:
            check_task()
            if time.monotonic() > deadline:
                raise PredictionTimeoutError("Prediction exceeded its time budget", context={"timeout_seconds": settings.limits["timeout_seconds"]})

        self.check: Callable[[], None] = check


def _count_items(value: Any, limit: int) -> None:
    pending, count = [value], 0
    while pending:
        current = pending.pop()
        if isinstance(current, Mapping):
            pending.extend(current.values())
        elif isinstance(current, (list, tuple)):
            pending.extend(current)
        count += 1
        if count > limit:
            raise PredictionBudgetError("The request is larger than the configured payload limit", context={"limit": limit})


class PredictionEngine:
    def __init__(self, *, config: Mapping[str, Any] | None = None, limits: RuntimeLimits | None = None,
                 memory_store: Any = None, provenance: Any = None, journal: Any = None, clock: Callable[[], float] = time.time) -> None:
        self._limits = limits
        self._config_source = config
        self.clock = clock
        self._lock = threading.RLock()
        self._record_locks = tuple(threading.Lock() for _ in range(32))
        self.settings = PredictionSettings.from_mapping(config if config is not None else load_global_config(), limits)
        self.registry = PredictionRegistry(self.settings)
        self.journal = None if journal is None or memory_store is not None else GuardedJournal(journal)
        self.memory = PredictionMemory(self.settings, memory_store, self.journal)
        self.monitor = PredictionMonitor(self.settings)
        self._purged_at = self.clock()
        if self.journal is not None:
            self._resume(self.journal)
        self._provenance = None
        self._active = 0
        self._counts = {"issued": 0, "limited": 0, "abstained": 0}
        if provenance is not None:
            self.bind_trusted_runtime(provenance=provenance)

    def _resume(self, journal: GuardedJournal) -> None:
        """Continue after a restart with the forecasts, health windows and calibration artifacts of before."""
        journal.purge(self._purged_at - self.settings.persistence["ttl_seconds"])
        for record in journal.recent(self.settings.limits["max_forecasts_indexed"]):
            self.memory.restore(record)
            self.monitor.restore(record)
        for record in journal.calibrations()[-self.settings.limits["max_calibration_artifacts"]:]:
            self.registry.restore_calibration(record)
        if journal.damaged:
            logger.warning("Prediction journal has unreadable rows | count=%d", journal.damaged)

    def _save(self, record: Mapping[str, Any]) -> None:
        now = self.clock()
        self.memory.save(record, now)
        if self.journal is not None and now - self._purged_at > 3600.0:
            self._purged_at = now
            self.journal.purge(now - self.settings.persistence["ttl_seconds"])

    def close(self) -> None:
        if self.journal is not None:
            self.journal.close()

    @classmethod
    def from_runtime_limits(cls, limits: RuntimeLimits | None = None, **kwargs: Any) -> "PredictionEngine":
        return cls(limits=limits, **kwargs)

    # ------------------------------------------------------------------ trusted bindings (composition root)
    def bind_trusted_runtime(self, *, memory_store: Any = None, provenance: Any = None,
                             predictors: Any = None, adapters: Mapping[str, Any] | None = None) -> None:
        """Install trusted ports and preloaded predictors.  ``None`` leaves an existing binding unchanged."""
        if provenance is not None and not callable(getattr(provenance, "record_event", None)):
            raise PredictionDependencyError("A bound port lacks the required interface", context={"port": "provenance"})
        with self._lock:
            if memory_store is not None:
                if sum(self._counts.values()):
                    raise PredictionDependencyError("A memory store must be bound before any forecast is issued")
                self.memory = PredictionMemory(self.settings, memory_store)
                if self.journal is not None:
                    self.journal.close()
                    self.journal = None
            self._provenance = provenance or self._provenance
            for manifest, predictor in predictors or ():
                self.registry.bind_predictor(manifest, predictor)
            for name, adapter in (adapters or {}).items():
                self.registry.bind_adapter(name, adapter)

    def approve_calibration(self, tenant_id: str, artifact_id: str, approver: str) -> dict[str, Any]:
        record = self.registry.approve_calibration(identifier(tenant_id, "tenant_id"), artifact_id, approver)
        if self.journal is not None:
            self.journal.approve_calibration(tenant_id, artifact_id, approver, self.clock())
        self._record_event("calibration_approved", {"calibration_id": record["artifact_id"], "version": record["version"], "approver": approver})
        return self._calibration_view(record)

    def reload_config(self) -> str:
        """Validate a fresh configuration and swap it in atomically; running requests keep their snapshot."""
        raw = self._config_source if self._config_source is not None else reload_config()
        fresh = PredictionSettings.from_mapping(raw, self._limits)
        with self._lock:
            self.settings = fresh
            self.registry.settings = fresh
            self.monitor.settings = fresh
        return fresh.revision

    # ------------------------------------------------------------------ shared plumbing
    @contextmanager
    def _slot(self, settings: PredictionSettings) -> Iterator[None]:
        with self._lock:
            if self._active >= settings.limits["max_concurrency"]:
                raise PredictionBudgetError("Too many predictions are running", context={"limit": settings.limits["max_concurrency"]})
            self._active += 1
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1

    def _record_event(self, event_type: str, metadata: Mapping[str, Any]) -> None:
        if self._provenance is None:
            return
        record = {"artifact_id": f"prediction:{event_type}:{uuid.uuid4().hex}", "artifact_type": "prediction-event",
                  "label": event_type, "metadata": dict(metadata)}
        try:
            self._provenance.record_event({"event_type": "artifact", "payload": record})
        except Exception as exc:  # provenance is evidence, not a forecasting dependency
            logger.warning("Provenance event failed | event=%s error=%s", event_type, type(exc).__name__)

    def _parse(self, tenant: str, request: Any, settings: PredictionSettings) -> _Call:
        _count_items(request, settings.limits["max_payload_items"])
        return _Call(self, identifier(tenant, "tenant_id"), request, settings, self.clock())

    # ------------------------------------------------------------------ predict
    def predict(self, tenant_id: str, request: Any) -> dict[str, Any]:
        settings = self.settings
        with self._slot(settings):
            call = self._parse(tenant_id, request, settings)
            handler = {TargetType.CONTINUOUS: self._continuous, TargetType.STATE: self._state,
                       TargetType.CATEGORICAL: self._categorical, TargetType.EVENT_TIME: self._event_time}[call.target.type]
            model_id, output = handler(call)
            return self._issue(call, model_id, output)

    def _issue(self, call: _Call, model_id: str, output: ModelOutput) -> dict[str, Any]:
        if output.abstention is None and model_id in call.settings.models["experimental"]:
            output.limited = True
            output.warnings.append("experimental model: not promoted for advisory use")
        if output.abstention is not None:
            status, forecasts, kind = ResultStatus.ABSTAINED, [], output.result_kind
        else:
            status = ResultStatus.LIMITED if output.limited else ResultStatus.ISSUED
            forecasts, kind = output.forecasts, output.result_kind
        forecast_id = f"fc-{uuid.uuid4().hex}"
        public = [{k: v for k, v in f.items() if k != "time_epoch"} for f in forecasts]
        result = {
            "schema": RESULT_SCHEMA, "forecast_id": forecast_id, "correlation_id": call.correlation_id,
            "tenant_id": call.tenant, "target": call.target.to_dict(), "horizon": call.horizon.to_dict(),
            "result_kind": kind, "status": status.value,
            "abstention": None if output.abstention is None else output.abstention.to_dict(),
            "issued_at": iso(call.now), "data_cutoff": iso(call.as_of),
            "forecast_origin": None if call.origin is None else iso(call.origin), "valid_until": iso(call.valid_until),
            "input": {"schema": SERIES_SCHEMA, "dataset_ref": call.dataset_ref, "digest": call.input_digest},
            "model": {"model_id": model_id, "version": output.model_version, "artifact_digest": output.artifact_sha256,
                      "selection": call.selection},
            "config_revision": call.settings.revision, "coverage": call.coverage,
            "assumptions": output.assumptions, "warnings": output.warnings, "forecasts": public,
            "diagnostics": output.diagnostics, "authority": "advisory_only",
        }
        state = ForecastState.PENDING
        record = {
            "tenant_id": call.tenant, "forecast_id": forecast_id, "state": state.value, "status": status.value,
            "target": call.target.to_dict(), "model_id": model_id, "model_version": output.model_version,
            "config_revision": call.settings.revision, "data_cutoff_epoch": call.as_of, "step_seconds": call.horizon.step_seconds,
            "valid_until_epoch": call.valid_until, "coverage": call.coverage, "calibration_mae": call.calibration_mae,
            "level_shift": output.diagnostics.get("level_shift"),
            "forecasts": [{k: f[k] for k in ("step", "time_epoch", "point", "interval", "probabilities", "mean", "horizon_seconds", "event_probability") if k in f}
                          for f in forecasts],
            "outcomes": {}, "result": result,
        }
        self._save(record)
        with self._lock:
            self._counts[status.value] += 1
        self._record_event("forecast_issued", {"forecast_id": forecast_id, "model_id": model_id, "model_version": output.model_version,
                                               "config_revision": call.settings.revision, "input_digest": call.input_digest,
                                               "status": status.value})
        return result

    # ------------------------------------------------------------------ continuous series
    def _series(self, call: _Call) -> tuple[tuple[Any, ...], pdata.Series | None, Abstention | None, list[str]]:
        item = fields(call.data, ("observations",), name="data")
        records, assumed = pdata.parse_records(item["observations"], call.target, call.settings)
        call.input_digest = pdata.records_digest(records)
        rows = pdata.vintage(records, call.as_of, call.settings.time["max_clock_skew_seconds"])
        series, abstention = pdata.regularise(rows, call.horizon.step_seconds, call.settings, call.target)
        warnings = ["availability times were assumed equal to observation times"] if assumed else []
        if series is not None:
            call.origin = series.origin
            warnings.extend(series.warnings)
            abstention = abstention or pdata.staleness(series, call.as_of, call.settings)
            if abstention is None and pu.out_of_support(series.values, call.settings.uncertainty["out_of_support_ranges"]):
                abstention = Abstention(AbstentionReason.OUT_OF_SUPPORT, "the latest values are far outside the earlier history")
        return records, series, abstention, warnings

    def _continuous(self, call: _Call) -> tuple[str, ModelOutput]:
        settings, requested = call.settings, str(call.model.get("id") or "auto")
        if requested == "financial":
            return self._financial(call)
        records, series, abstention, warnings = self._series(call)
        if abstention is not None or series is None:
            return requested, ModelOutput("point_intervals", abstention=abstention, warnings=warnings)
        season = None if call.model.get("seasonal_period") is None else integer(call.model["seasonal_period"], "model.seasonal_period", 2, settings.limits["max_history"])
        params = ps.model_params(settings, season)
        h = call.horizon.steps
        if requested not in ("auto", "ensemble") and requested not in SERIES_MODELS:
            return self._registered_series(call, requested, series, warnings)

        if requested in ("auto", "ensemble"):
            candidates = sequence(call.model.get("candidates") or settings.selection["candidates"], "model.candidates", 16, 1)
            for name in candidates:
                self.registry.resolve_builtin(one_of(name, SERIES_MODELS, "model.candidates"), TargetType.CONTINUOUS, settings)
            usable = ps.eligible(candidates, settings, params, len(series))
            if not usable:
                return requested, ModelOutput("point_intervals", warnings=warnings, abstention=Abstention(
                    AbstentionReason.INSUFFICIENT_HISTORY, f"{len(series)} points are too few for every candidate"))
            min_train = max(temporal_models.min_history(c, params) for c in usable)
        else:
            self.registry.resolve_builtin(requested, TargetType.CONTINUOUS, settings)
            if requested == "seasonal_naive" and season is None:
                raise PredictionValidationError("seasonal_naive needs model.seasonal_period", context={"field": "model.seasonal_period"})
            min_train = temporal_models.min_history(requested, params)
            if len(series) < min_train:
                return requested, ModelOutput("point_intervals", warnings=warnings, abstention=Abstention(
                    AbstentionReason.INSUFFICIENT_HISTORY, f"{requested} needs at least {min_train} points"))
            usable = (requested,)

        method = call.interval_method or ("model" if requested == "bayesian_ar" else "conformal")
        if method == "model" and requested != "bayesian_ar":
            raise PredictionValidationError("Model-based intervals exist only for bayesian_ar here", context={"field": "interval_method"})

        origins = pe.rolling_origins(records, series, settings, call.target, h, min_train, call.check)
        call.check()
        def choose(at: pe.Origins) -> tuple[str, dict[str, float] | None, slice, np.ndarray]:
            if requested not in ("auto", "ensemble"):
                return requested, None, slice(0, None), ps.forecasts_at(at, requested, h, params, call.check)
            choice = ps.select(at, usable, h, params, settings, ensemble=requested == "ensemble", check=call.check)
            call.selection = {"requested": requested, "candidates": list(usable), "scores_mae": choice.scores,
                              "selection_origins": choice.selection_origins, "weights": choice.weights, "reason": choice.reason}
            rolled = ps.combine(choice.predictions, choice.weights) if choice.weights else choice.predictions[choice.model_id]
            return choice.model_id, choice.weights, choice.calibration, rolled

        def forecast(values: np.ndarray, steps: int) -> np.ndarray:
            if weights:
                return ps.combine({name: temporal_models.FORECASTERS[name](values, steps, params) for name in weights}, weights)
            return temporal_models.FORECASTERS[model_id](values, steps, params)

        model_id, weights, calibration, backtest = choose(origins)
        values, widen, shift = series.values, 1.0, None
        cfg = settings.level_shift
        if cfg["enabled"] and method != "model" and call.calibration_id is None and origins.prefix_stable and len(origins):
            shift = pe.find_level_shift(values, origins.lengths, origins.actuals[:, 0] - backtest[:, 0], forecast, run=cfg["run_length"],
                                        quantile=cfg["error_quantile"], minimum=cfg["min_earlier_errors"], longest=cfg["max_estimation_points"])
        if shift is not None:
            origins, values = pe.align_level(origins, values, shift)
            model_id, weights, calibration, backtest = choose(origins)
            # the size of the jump is itself an estimate from few points, and the errors must carry that uncertainty
            widen = float(np.sqrt(1.0 + 1.0 / min(shift.points_since, cfg["max_estimation_points"])))
            warnings.append("the level of the series jumped; earlier values were moved to the new level before forecasting")
        point = forecast(values, h)
        residuals = (origins.actuals[calibration] - backtest[calibration]) * widen

        if call.calibration_id is not None:
            residuals = self._approved_residuals(call, model_id, h)
        forecasts, limited = self._point_intervals(call, series.origin, point, residuals, method, warnings)
        if method == "model":
            predictive = temporal_models.bayesian_ar_predictive(series.values, h, params)
            for forecast, p in zip(forecasts, predictive):
                distribution = pu.student_t(p["loc"], p["scale"], p["df"], call.coverage, call.levels)
                forecast.update(distribution, coverage=call.coverage, interval_method="student_t_predictive",
                                distribution={"family": "student_t", **p})
            limited = False
        finite = np.abs(residuals[np.isfinite(residuals)])
        call.calibration_mae = float(finite.mean()) if len(finite) else None

        test = origins.actuals[calibration]
        diagnostics = {
            "data_quality": pdata.quality_summary(series, call.as_of),
            "backtest": {"origins": int(len(test)), "leak_free_vintages": not origins.prefix_stable,
                         "steps": [pe.point_metrics(backtest[calibration][:, k], test[:, k], pe.mase_scale(values, season or 1))
                                   for k in range(h)] if len(test) else []},
        }
        if shift is not None:
            diagnostics["level_shift"] = {"started_at": iso(float(series.times[shift.position])), "size": shift.size,
                                          "points_since": shift.points_since}
        assumptions = [temporal_models.ASSUMPTIONS[name] for name in (weights or {model_id: 1.0})]
        if method in ("conformal", "adaptive_conformal"):
            assumptions.append("Future errors resemble past out-of-sample errors; intervals are empirical, not guaranteed.")
        return model_id, ModelOutput("point_intervals" if not limited else "point", forecasts, assumptions, warnings,
                                     model_version=__version__, diagnostics=diagnostics, limited=limited)

    def _point_intervals(self, call: _Call, origin: float, point: np.ndarray, residuals: np.ndarray | None,
                         method: str, warnings: list[str]) -> tuple[list[dict[str, Any]], bool]:
        uncertainty = call.settings.uncertainty
        values = finite_list(point)
        forecasts, limited = [], False
        for k, value in enumerate(values):
            moment = origin + (k + 1) * call.horizon.step_seconds
            forecast: dict[str, Any] = {"step": k + 1, "time": iso(moment), "time_epoch": moment, "point": value}
            if method in ("conformal", "adaptive_conformal") and residuals is not None:
                column = residuals[:, k] if residuals.ndim == 2 else residuals
                column = column[np.isfinite(column)]
                forecast["calibration_n"] = int(len(column))
                coverage = call.coverage
                bounds = None
                if len(column) >= uncertainty["min_calibration"]:
                    if method == "adaptive_conformal":
                        warmup = max(5, int(np.ceil(2.0 / (1.0 - coverage))))
                        state = pu.adaptive_level(column, coverage, uncertainty["adaptive_gamma"], warmup)
                        forecast["adaptive"] = state
                        coverage_used = state["coverage"]
                    else:
                        coverage_used = coverage
                    bounds = pu.conformal_bounds(column, coverage_used)
                if bounds is None:
                    limited = True
                else:
                    # the point always lies inside its own interval, even when every past error had one sign
                    forecast["interval"] = [value + min(0.0, bounds[0]), value + max(0.0, bounds[1])]
                    forecast["coverage"] = coverage
                    forecast["interval_method"] = method
                    quantiles = pu.residual_quantiles(column, call.levels)
                    if quantiles:
                        forecast["quantiles"] = {level: value + r for level, r in quantiles.items()}
            else:
                limited = True
            forecasts.append(forecast)
        if limited and method != "model":
            warnings.append(f"intervals withheld where fewer than {uncertainty['min_calibration']} out-of-sample errors support them"
                            if method != "none" else "no intervals were requested")
        return forecasts, limited

    def _approved_residuals(self, call: _Call, model_id: str, h: int) -> np.ndarray:
        record = self.registry.calibration(call.tenant, call.calibration_id or "")
        if record["status"] != "approved":
            raise ModelArtifactError("The calibration artifact is not approved")
        if (record.get("kind"), record["target_id"], record["model_id"], record["step_seconds"]) != (
                "residuals", call.target.target_id, model_id, call.horizon.step_seconds) or record["horizon"] < h:
            raise ModelArtifactError("The calibration artifact does not match this target, model, step and horizon")
        columns = record["residuals"][:h]
        width = max(len(c) for c in columns)
        matrix_ = np.full((width, h), np.nan)
        for k, column in enumerate(columns):
            matrix_[: len(column), k] = column
        return matrix_

    def _allowlisted(self, call: _Call, model_id: str) -> tuple[ModelManifest, Any]:
        manifest, predictor = self.registry.predictor(model_id, call.target.type, call.target.target_id, call.as_of, call.horizon.steps)
        if (manifest.model_id, manifest.version, manifest.artifact_sha256) not in call.settings.models["manifest_allowlist"]:
            raise ModelArtifactError("The model is no longer in the configured allowlist", context={"model_id": model_id})
        return manifest, predictor

    def _registered_series(self, call: _Call, model_id: str, series: pdata.Series, warnings: list[str]) -> tuple[str, ModelOutput]:
        manifest, predictor = self._allowlisted(call, model_id)
        h = call.horizon.steps
        try:
            raw = predictor.predict(tuple(float(v) for v in series.values), horizon_steps=h)
        except Exception as exc:
            raise PredictionDependencyError("Registered model inference failed", context={"model_id": model_id}, cause=exc) from exc
        point = vector(list(raw) if isinstance(raw, (list, tuple, np.ndarray)) else raw, h, "model_output", maximum=h)
        residuals = None if call.calibration_id is None else self._approved_residuals(call, model_id, h)
        forecasts, limited = self._point_intervals(call, series.origin, point, residuals,
                                                   call.interval_method or ("conformal" if residuals is not None else "none"), warnings)
        if residuals is None:
            warnings.append("no approved calibration artifact for this model")
        else:
            finite = np.abs(residuals[np.isfinite(residuals)])
            call.calibration_mae = float(finite.mean()) if len(finite) else None
        return model_id, ModelOutput("point_intervals" if not limited else "point", forecasts,
                                     ["As declared by the model owner's validation."], warnings,
                                     model_version=manifest.version, artifact_sha256=manifest.artifact_sha256, limited=limited,
                                     diagnostics={"data_quality": pdata.quality_summary(series, call.as_of)})

    def _financial(self, call: _Call) -> tuple[str, ModelOutput]:
        service = self.registry.adapter("financial")
        if service is None:
            return "financial", ModelOutput("point", abstention=Abstention(AbstentionReason.MODEL_UNAVAILABLE, "no financial forecaster is bound"))
        call.input_digest = digest(call.data)
        output = financial_output(service, call.target.target_id, call.data, call.as_of, call.horizon.steps, call.horizon.step_seconds,
                                  str(call.model.get("method") or "naive"), call.model.get("seasonal_period"), call.model.get("model_name"))
        for forecast in output.forecasts:
            forecast["time_epoch"] = timestamp(forecast["time"], "time")
        call.origin = timestamp(output.diagnostics["origin"], "origin")
        return "financial", output

    # ------------------------------------------------------------------ state and trajectory
    def _state(self, call: _Call) -> tuple[str, ModelOutput]:
        settings, h, step = call.settings, call.horizon.steps, call.horizon.step_seconds
        requested = str(call.model.get("id") or "")
        if requested == "simulation":
            return self._simulation(call)
        if requested and requested not in MODEL_IDS:
            return self._particle(call, requested)
        self.registry.resolve_builtin(requested, TargetType.STATE, settings)
        if requested == "particle":
            return self._particle(call, None)
        max_dim = settings.limits["max_state_dim"]
        call.input_digest = digest(call.data)
        warnings: list[str] = []
        diagnostics: dict[str, Any] = {}
        inputs = None
        if requested == "kalman":
            item = fields(call.data, ("observations", "initial_state", "initial_covariance"), ("inputs", "future_inputs"), name="data")
            model = state_models.linear_model(call.model.get("parameters"), max_dim, filtering=True)
            observations, times, warnings, abstention = pdata.state_observations(item["observations"], settings, model.p, step, call.as_of)
            if len(times):
                call.origin = float(times[-1])
            if abstention is not None:
                return requested, ModelOutput("state_distribution", abstention=abstention, warnings=warnings)
            x0 = vector(item["initial_state"], model.n, "initial_state")
            P0 = covariance(item["initial_covariance"], model.n, "initial_covariance")
            if item.get("inputs") is not None:
                inputs = matrix(item["inputs"], len(observations) - 1, model.m, "inputs", max_size=settings.limits["max_history"])
            x, P, diagnostics = state_models.kalman_filter(model, x0, P0, observations, inputs)
            future = None if item.get("future_inputs") is None else matrix(item["future_inputs"], h, model.m, "future_inputs", max_size=max(h, max_dim))
            means, covariances = state_models.propagate(model, x, h, inputs=future, P0=P)
        else:
            item = fields(call.data, ("state", "observed_at"), ("covariance", "inputs", "process_noise"), name="data")
            if requested == "kinematic":
                parameters = fields(call.model.get("parameters"), ("order", "dimensions"), name="model.parameters")
                model = state_models.kinematic_model(parameters["order"], integer(parameters["dimensions"], "dimensions", 1, max_dim // 2), step)
                if item.get("process_noise") is not None:
                    model = state_models.LinearModel(model.A, None, model.C, covariance(item["process_noise"], model.n, "process_noise"), None)
            else:
                model = state_models.linear_model(call.model.get("parameters"), max_dim, filtering=False)
            x0 = vector(item["state"], model.n, "state")
            call.origin = timestamp(item["observed_at"], "observed_at")
            if call.origin > call.as_of + settings.time["max_clock_skew_seconds"]:
                raise PredictionValidationError("The state was observed after the data cutoff", context={"field": "observed_at"})
            if call.as_of - call.origin > settings.time["max_staleness_steps"] * step + settings.time["max_clock_skew_seconds"]:
                return requested, ModelOutput("state_distribution", abstention=Abstention(AbstentionReason.STALE_DATA, "the state is too old"))
            P0 = None if item.get("covariance") is None else covariance(item["covariance"], model.n, "covariance")
            if item.get("inputs") is not None:
                inputs = matrix(item["inputs"], h, model.m, "inputs", max_size=max(h, max_dim))
            means, covariances = state_models.propagate(model, x0, h, inputs=inputs, P0=P0)

        forecasts, errors = [], []
        for k in range(h):
            moment = (call.origin or call.as_of) + (k + 1) * step
            forecast: dict[str, Any] = {"step": k + 1, "time": iso(moment), "time_epoch": moment, "mean": finite_list(means[k])}
            if covariances is not None:
                P = covariances[k]
                forecast["covariance"] = [finite_list(row) for row in P]
                deviation = np.sqrt(np.maximum(np.diag(P), 0.0))
                forecast["intervals"] = [pu.gaussian(float(m), float(s), call.coverage, ())["interval"] for m, s in zip(means[k], deviation)]
                if model.R is not None:
                    S = model.C @ P @ model.C.T + model.R
                    forecast["observation_mean"] = finite_list(model.C @ means[k])
                    forecast["observation_covariance"] = [finite_list(row) for row in S]
                errors.append(float(np.mean(deviation)))
            forecasts.append(forecast)
        limited = covariances is None
        if limited:
            warnings.append("deterministic propagation: no uncertainty was supplied, so none is reported")
        call.calibration_mae = float(np.mean(errors)) * 0.7979 if errors else None  # mean |N(0, s)| = s * sqrt(2/pi)
        assumptions = ["The declared linear model and noise describe the system.",
                       "Gaussian errors; intervals are model-based and not empirically calibrated." if covariances is not None
                       else "No disturbances.", "Observational forecast, not a control command."]
        return requested, ModelOutput("state_distribution", forecasts, assumptions, warnings, model_version=__version__,
                                      diagnostics=diagnostics, limited=limited)

    def _simulation(self, call: _Call) -> tuple[str, ModelOutput]:
        """Scenario-conditioned trajectory from a model registered with the Simulation Agent."""
        agent = self.registry.adapter("simulation")
        if agent is None:
            return "simulation", ModelOutput("scenario_trajectory", abstention=Abstention(AbstentionReason.MODEL_UNAVAILABLE, "no Simulation Agent is bound"))
        settings, step = call.settings, call.horizon.step_seconds
        call.input_digest = digest(call.data)
        skew = settings.time["max_clock_skew_seconds"]
        output = simulation_output(agent, call.data, call.model.get("parameters"), call.as_of, call.horizon.steps, step, call.coverage,
                                   settings.limits["max_state_dim"], settings.time["max_staleness_steps"] * step + skew, skew)
        if output.diagnostics.get("origin"):
            call.origin = timestamp(output.diagnostics["origin"], "origin")
        return "simulation", output

    def _particle(self, call: _Call, registered: str | None) -> tuple[str, ModelOutput]:
        """Particle filtering of a declared linear model (optionally heavy-tailed) or an allowlisted state model."""
        settings, h, step = call.settings, call.horizon.steps, call.horizon.step_seconds
        max_dim, count = settings.limits["max_state_dim"], settings.models["particle_count"]
        model_id = registered or "particle"
        call.input_digest = digest(call.data)
        rng = np.random.default_rng(int(digest([call.input_digest, h, step])[:16], 16))  # same request, same particles
        linear, version, artifact = None, __version__, None
        if registered is None:
            item = fields(call.data, ("observations", "initial_state", "initial_covariance"), name="data")
            parameters = dict(call.model.get("parameters") or {})
            freedom = parameters.pop("observation_df", None)
            linear = state_models.linear_model(parameters, max_dim, filtering=True)
            if linear.B is not None:
                raise PredictionValidationError("The built-in particle filter takes no inputs", context={"field": "model.parameters.B"})
            x0 = vector(item["initial_state"], linear.n, "initial_state")
            spread = state_models.noise_sampler(covariance(item["initial_covariance"], linear.n, "initial_covariance"))
            noise = state_models.noise_sampler(linear.Q)
            state_dim, observed_dim = linear.n, linear.p
            initial = x0 + spread(count, rng)
            transition = lambda particles, generator: particles @ linear.A.T + noise(len(particles), generator)
            likelihood = state_models.observation_log_likelihood(
                linear, None if freedom is None else number(freedom, "model.parameters.observation_df", 1.0, 1000.0))
        else:
            manifest, predictor = self._allowlisted(call, registered)
            item = fields(call.data, ("observations",), name="data")
            state_dim = integer(predictor.state_dim, "state_dim", 1, max_dim)
            observed_dim = integer(predictor.observation_dim, "observation_dim", 1, max_dim)
            version, artifact = manifest.version, manifest.artifact_sha256

            def guarded(method: str) -> Callable[..., Any]:
                def run(*args: Any) -> Any:
                    try:
                        return getattr(predictor, method)(*args)
                    except Exception as exc:
                        raise PredictionDependencyError("Registered model inference failed", context={"model_id": model_id}, cause=exc) from exc
                return run

            initial = np.asarray(guarded("initial")(count, rng), dtype=float)
            transition, likelihood = guarded("transition"), guarded("log_likelihood")
        if initial.shape != (count, state_dim) or not np.all(np.isfinite(initial)):
            raise PredictionNumericalError("The initial particles are invalid")
        observations, times, warnings, abstention = pdata.state_observations(item["observations"], settings, observed_dim, step, call.as_of)
        if len(times):
            call.origin = float(times[-1])
        if abstention is not None:
            return model_id, ModelOutput("state_distribution", abstention=abstention, warnings=warnings)
        particles, weights, diagnostics = state_models.particle_filter(initial, observations, transition, likelihood, rng, call.check)
        forecasts, errors = [], []
        for k, summary in enumerate(state_models.particle_forecast(particles, weights, h, transition, rng, call.coverage)):
            moment = (call.origin or call.as_of) + (k + 1) * step
            forecasts.append({"step": k + 1, "time": iso(moment), "time_epoch": moment, "mean": finite_list(summary["mean"]),
                              "covariance": [finite_list(row) for row in summary["covariance"]],
                              "intervals": summary["intervals"].tolist()})
            errors.append(float(np.mean(np.sqrt(np.maximum(np.diag(summary["covariance"]), 0.0)))))
        limited = diagnostics["smallest_effective_sample"] < 0.02 * count
        if limited:
            warnings.append("the particle cloud nearly collapsed at some step")
        if "particle" in settings.models["experimental"]:
            limited = True
            if registered is not None:
                warnings.append("experimental model: not promoted for advisory use")
        call.calibration_mae = float(np.mean(errors)) * 0.7979
        return model_id, ModelOutput(
            "state_distribution", forecasts,
            ["The declared or registered state-space model describes the system.",
             "Intervals come from the particle cloud; they are model-based and not empirically calibrated.",
             "Observational forecast, not a control command."],
            warnings, model_version=version, artifact_sha256=artifact, diagnostics=diagnostics, limited=limited)

    # ------------------------------------------------------------------ categorical
    def _categorical(self, call: _Call) -> tuple[str, ModelOutput]:
        requested = str(call.model.get("id") or "category_frequency")
        if requested == "plan_success":
            return self._plan_success(call)
        if requested == "category_frequency":
            return self._frequency(call)
        if requested == "hmm":
            return self._hmm(call)
        return self._registered_categorical(call, requested)

    def _category_codes(self, call: _Call) -> tuple[tuple[Any, ...], pdata.Series | None, Abstention | None, list[str]]:
        item = fields(call.data, ("observations",), name="data")
        records, assumed = pdata.parse_records(item["observations"], call.target, call.settings)
        call.input_digest = pdata.records_digest(records)
        rows = pdata.vintage(records, call.as_of, call.settings.time["max_clock_skew_seconds"])
        series, abstention = pdata.regularise(rows, call.horizon.step_seconds, call.settings, call.target)
        warnings = ["availability times were assumed equal to observation times"] if assumed else []
        if series is not None:
            call.origin = series.origin
            warnings.extend(series.warnings)
            abstention = abstention or pdata.staleness(series, call.as_of, call.settings)
        return records, series, abstention, warnings

    def _categorical_steps(self, call: _Call, rows: np.ndarray, origin: float | None) -> list[dict[str, Any]]:
        out = []
        for k, row in enumerate(rows):
            forecast: dict[str, Any] = {"step": k + 1,
                                        "probabilities": dict(zip(call.target.categories, finite_list(row)))}
            forecast["point"] = max(forecast["probabilities"], key=forecast["probabilities"].get)
            if origin is not None:
                moment = origin + (k + 1) * call.horizon.step_seconds
                forecast.update(time=iso(moment), time_epoch=moment)
            out.append(forecast)
        return out

    def _frequency(self, call: _Call) -> tuple[str, ModelOutput]:
        settings = call.settings
        self.registry.resolve_builtin("category_frequency", TargetType.CATEGORICAL, settings)
        _, series, abstention, warnings = self._category_codes(call)
        if abstention is not None or series is None:
            return "category_frequency", ModelOutput("categorical", abstention=abstention, warnings=warnings)
        codes = series.values[~series.imputed].astype(int)
        support = settings.uncertainty["min_event_support"]
        if len(codes) < support:
            return "category_frequency", ModelOutput("categorical", warnings=warnings, abstention=Abstention(
                AbstentionReason.INSUFFICIENT_SUPPORT, f"{len(codes)} observed labels, fewer than {support}"))
        smoothing, k = settings.models["category_smoothing"], len(call.target.categories)
        probabilities, counts = event_models.category_probabilities(codes, k, smoothing)
        # rolling one-step evaluation: each label is scored against counts of the labels before it
        onehot = np.eye(k)[codes]
        before = np.cumsum(onehot, axis=0) - onehot
        start = max(support, 1)
        diagnostics: dict[str, Any] = {"support": int(len(codes)), "counts": dict(zip(call.target.categories, map(int, counts)))}
        if len(codes) - start >= settings.uncertainty["min_calibration"]:
            past = (before[start:] + max(smoothing, 1e-9))
            predicted = past / past.sum(axis=1, keepdims=True)
            top = predicted.argmax(axis=1)
            diagnostics["backtest"] = {
                "n": int(len(codes) - start), "brier": pe.brier(predicted, codes[start:]),
                "log_loss": pe.log_loss(predicted, codes[start:], settings.uncertainty["log_loss_epsilon"]),
                "reliability": pe.reliability(predicted[np.arange(len(top)), top], (top == codes[start:]).astype(float)),
            }
            limited = False
        else:
            limited = True
            warnings.append("too few later labels to check calibration")
        forecasts = self._categorical_steps(call, np.tile(probabilities, (call.horizon.steps, 1)), series.origin)
        return "category_frequency", ModelOutput("categorical", forecasts,
                                                 [f"Labels are exchangeable over time; Dirichlet pseudo-count {smoothing:g} per category."],
                                                 warnings, model_version=__version__, diagnostics=diagnostics, limited=limited)

    def _hmm(self, call: _Call) -> tuple[str, ModelOutput]:
        settings = call.settings
        self.registry.resolve_builtin("hmm", TargetType.CATEGORICAL, settings)
        model = state_models.markov_model(call.model.get("parameters"), len(call.target.categories), settings.limits["max_state_dim"])
        _, series, abstention, warnings = self._category_codes(call)
        if abstention is not None or series is None:
            return "hmm", ModelOutput("categorical", abstention=abstention, warnings=warnings)
        symbols = [-1 if imputed else int(code) for code, imputed in zip(np.nan_to_num(series.values, nan=-1.0), series.imputed)]
        belief, log_likelihood = state_models.hmm_filter(model, symbols)
        states, emissions = state_models.hmm_predict(model, belief, call.horizon.steps)
        forecasts = self._categorical_steps(call, emissions / emissions.sum(axis=1, keepdims=True), series.origin)
        for forecast, state in zip(forecasts, states):
            forecast["state_probabilities"] = finite_list(state)
        return "hmm", ModelOutput("categorical", forecasts, ["The supplied hidden Markov model is correct; its parameters are not re-estimated."],
                                  warnings + ["probabilities are model-implied and not empirically calibrated"], model_version=__version__,
                                  diagnostics={"log_likelihood": log_likelihood, "filtered_state": finite_list(belief)}, limited=True)

    def _registered_categorical(self, call: _Call, model_id: str) -> tuple[str, ModelOutput]:
        manifest, predictor = self._allowlisted(call, model_id)
        item = fields(call.data, ("features",), ("observed_at",), name="data")
        features = sequence(item["features"], "data.features", 4096, 1)
        call.input_digest = digest(features)
        try:
            raw = predictor.predict(features)
        except Exception as exc:
            raise PredictionDependencyError("Registered model inference failed", context={"model_id": model_id}, cause=exc) from exc
        kind, values = check_predictor_categorical(raw)
        k = len(call.target.categories)
        warnings: list[str] = []
        calibration = None
        if call.calibration_id is not None:
            calibration = self.registry.calibration(call.tenant, call.calibration_id)
            if calibration["status"] != "approved" or (calibration.get("kind"), calibration["target_id"], calibration["model_id"]) != (
                    "temperature", call.target.target_id, model_id) or kind != "logits":
                raise ModelArtifactError("The calibration artifact is not an approved temperature for this model's logits")
        if kind == "logits":
            logits = vector(values, k, "logits", maximum=k)
            probabilities = pu.softmax(logits, calibration["temperature"] if calibration else 1.0)
        else:
            probabilities = pu.check_probabilities(values, k)
        if calibration is None:
            warnings.append("no approved calibration artifact: treat these as scores, not calibrated probabilities")
        forecasts = self._categorical_steps(call, np.tile(probabilities, (call.horizon.steps, 1)), None)
        return model_id, ModelOutput("categorical", forecasts, ["As declared by the model owner's validation."], warnings,
                                     model_version=manifest.version, artifact_sha256=manifest.artifact_sha256,
                                     limited=calibration is None,
                                     diagnostics={"calibration_id": call.calibration_id} if calibration else {})

    def _plan_success(self, call: _Call) -> tuple[str, ModelOutput]:
        predictor = self.registry.adapter("plan_success")
        if predictor is None:
            return "plan_success", ModelOutput("plan_outcome", abstention=Abstention(AbstentionReason.MODEL_UNAVAILABLE, "no plan predictor is bound"))
        if call.target.categories != ("success", "failure") or call.horizon.steps != 1:
            raise PredictionValidationError("Plan outcomes use categories [success, failure] and a one-step horizon", context={"field": "target"})
        output = plan_success_output(predictor, call.data, call.settings.limits["max_history"])
        call.input_digest = digest(repr(call.data.get("plan")))
        return "plan_success", output

    # ------------------------------------------------------------------ time to event
    def _event_time(self, call: _Call) -> tuple[str, ModelOutput]:
        settings = call.settings
        requested = str(call.model.get("id") or "kaplan_meier")
        self.registry.resolve_builtin(requested, TargetType.EVENT_TIME, settings)
        item = fields(call.data, ("events",), ("elapsed", "subject"), name="data")
        events = pdata.parse_events(item["events"], settings, call.as_of)
        call.input_digest = events.digest
        call.origin = call.as_of
        elapsed = 0.0 if item.get("elapsed") is None else number(item["elapsed"], "data.elapsed", 0.0)
        if requested == "cox":
            return self._cox(call, events, elapsed, item.get("subject"))
        uncertainty = settings.uncertainty
        observed = int(events.observed.sum())
        if len(events.durations) < uncertainty["min_event_support"] or observed < uncertainty["min_at_risk"]:
            return "kaplan_meier", ModelOutput("survival", abstention=Abstention(
                AbstentionReason.INSUFFICIENT_SUPPORT, f"{len(events.durations)} records with {observed} observed events"))
        curve = event_models.kaplan_meier(events.durations, events.observed)
        if curve.at_risk_at(events.durations, elapsed) < uncertainty["min_at_risk"]:
            return "kaplan_meier", ModelOutput("survival", abstention=Abstention(
                AbstentionReason.NOT_IDENTIFIED, "too few records survive to the elapsed time"))
        forecasts, warnings = [], []
        if events.names or item.get("subject") is not None:
            warnings.append("covariates are ignored by kaplan_meier")
        for k in range(1, call.horizon.steps + 1):
            span = k * call.horizon.step_seconds
            if not curve.identified(elapsed + span):
                warnings.append(f"steps from {k} lie beyond the longest follow-up and are not identified")
                break
            survival, low, high = curve.interval(elapsed, elapsed + span, call.coverage)
            forecasts.append({"step": k, "time": iso(call.as_of + span), "horizon_seconds": span, "survival": survival,
                              "event_probability": 1.0 - survival, "point": 1.0 - survival,
                              "interval": [1.0 - high, 1.0 - low], "coverage": call.coverage})
        if not forecasts:
            return "kaplan_meier", ModelOutput("survival", warnings=warnings, abstention=Abstention(
                AbstentionReason.NOT_IDENTIFIED, "no requested time is within follow-up"))
        median = curve.median()
        return "kaplan_meier", ModelOutput(
            "survival", forecasts,
            ["Censoring is independent of the event time; records are exchangeable with the case being predicted.",
             "Durations are in seconds.", "Probabilities are conditional on no event before the elapsed time."],
            warnings, model_version=__version__,
            diagnostics={"records": int(len(events.durations)), "events": observed, "censored": int(len(events.durations) - observed),
                         "max_follow_up": curve.max_follow_up, "median_time": median, "elapsed": elapsed},
            limited=bool(warnings))

    def _cox(self, call: _Call, events: pdata.EventData, elapsed: float, subject: Any) -> tuple[str, ModelOutput]:
        """Proportional-hazards survival for one subject, only while its assumptions are not contradicted."""
        settings = call.settings
        if events.covariates is None:
            raise PredictionValidationError("cox needs covariates on every record", context={"field": "data.events.covariates"})
        names, values = pdata.parse_covariates(subject, settings)
        if names != events.names:
            raise PredictionValidationError("The subject needs the same covariates as the records", context={"field": "data.subject"})

        def abstain(reason: AbstentionReason, detail: str) -> tuple[str, ModelOutput]:
            return "cox", ModelOutput("survival", abstention=Abstention(reason, detail))

        uncertainty, observed = settings.uncertainty, int(events.observed.sum())
        needed = max(uncertainty["min_at_risk"], settings.models["min_events_per_covariate"] * len(names))
        if len(events.durations) < uncertainty["min_event_support"] or observed < needed:
            return abstain(AbstentionReason.INSUFFICIENT_SUPPORT, f"{observed} observed events; {needed} are needed")
        x = np.asarray(values)
        if np.any(x < events.covariates.min(axis=0)) or np.any(x > events.covariates.max(axis=0)):
            return abstain(AbstentionReason.OUT_OF_SUPPORT, "the subject's covariates lie outside the observed range")
        if int(np.sum(events.durations >= elapsed)) < uncertainty["min_at_risk"]:
            return abstain(AbstentionReason.NOT_IDENTIFIED, "too few records survive to the elapsed time")
        call.check()
        try:
            model = event_models.cox_fit(events.durations, events.observed, events.covariates)
        except event_models.CoxNotIdentified as exc:
            return abstain(AbstentionReason.NOT_IDENTIFIED, str(exc))
        ph = np.minimum(model.ph_p_values * len(names), 1.0)  # Bonferroni over covariates
        if float(ph.min()) < settings.models["min_ph_p_value"]:
            return abstain(AbstentionReason.NOT_IDENTIFIED, "the proportional-hazards assumption is rejected for "
                           + ", ".join(n for n, p in zip(names, ph) if p < settings.models["min_ph_p_value"]))
        forecasts, warnings = [], []
        for k in range(1, call.horizon.steps + 1):
            span = k * call.horizon.step_seconds
            if elapsed + span > model.max_follow_up:
                warnings.append(f"steps from {k} lie beyond the longest follow-up and are not identified")
                break
            survival, low, high = model.interval(x, elapsed, elapsed + span, call.coverage)
            forecasts.append({"step": k, "time": iso(call.as_of + span), "horizon_seconds": span, "survival": survival,
                              "event_probability": 1.0 - survival, "point": 1.0 - survival,
                              "interval": [1.0 - high, 1.0 - low], "coverage": call.coverage})
        if not forecasts:
            return abstain(AbstentionReason.NOT_IDENTIFIED, "no requested time is within follow-up")
        deviation = np.sqrt(np.maximum(np.diag(model.covariance), 0.0))
        return "cox", ModelOutput(
            "survival", forecasts,
            ["Hazards are proportional across covariate values (screened, not proven).",
             "Censoring is independent of the event time given the covariates.",
             "Associations in the records; no causal effect is claimed."],
            warnings, model_version=__version__, limited=bool(warnings),
            diagnostics={"records": int(len(events.durations)), "events": observed, "censored": int(len(events.durations) - observed),
                         "max_follow_up": model.max_follow_up, "elapsed": elapsed,
                         "log_hazard_ratios": {n: float(b) for n, b in zip(names, model.coefficients)},
                         "standard_errors": {n: float(s) for n, s in zip(names, deviation)},
                         "proportional_hazards_p": {n: float(p) for n, p in zip(names, ph)}})

    # ------------------------------------------------------------------ backtest and calibration
    def _backtest_inputs(self, call: _Call) -> tuple[pdata.Series | None, pe.Origins | None, tuple[str, ...], dict[str, Any], Abstention | None, list[str]]:
        records, series, abstention, warnings = self._series(call)
        if series is None:
            return None, None, (), {}, abstention, warnings
        settings = call.settings
        season = None if call.model.get("seasonal_period") is None else integer(call.model["seasonal_period"], "model.seasonal_period", 2, settings.limits["max_history"])
        params = ps.model_params(settings, season)
        requested = call.model.get("id")
        names = [requested] if requested not in (None, "auto") else list(call.model.get("candidates") or settings.selection["candidates"])
        for name in sequence(names, "model.candidates", 16, 1):
            self.registry.resolve_builtin(one_of(name, SERIES_MODELS, "model.candidates"), TargetType.CONTINUOUS, settings)
        usable = tuple(n for n in names if (n != "seasonal_naive" or season) and len(series) >= temporal_models.min_history(n, params))
        if not usable:
            return series, None, (), params, Abstention(AbstentionReason.INSUFFICIENT_HISTORY, "history is too short to backtest"), warnings
        if "naive" not in usable:
            usable = ("naive", *usable)
        min_train = max(temporal_models.min_history(c, params) for c in usable)
        origins = pe.rolling_origins(records, series, settings, call.target, call.horizon.steps, min_train, call.check)
        return series, origins, usable, params, None, warnings

    def backtest(self, tenant_id: str, request: Any) -> dict[str, Any]:
        """Rolling-origin comparison against the naive baseline; changes no live calibration."""
        settings = self.settings
        with self._slot(settings):
            call = self._parse(tenant_id, request, settings)
            if call.target.type is not TargetType.CONTINUOUS:
                raise PredictionValidationError("Backtesting is provided for continuous series", context={"field": "target.type"})
            series, origins, usable, params, abstention, warnings = self._backtest_inputs(call)
            if origins is None or not len(origins):
                reason = abstention or Abstention(AbstentionReason.INSUFFICIENT_HISTORY, "no leak-free origin could be scored")
                return {"status": ResultStatus.ABSTAINED.value, "abstention": reason.to_dict(), "warnings": warnings}
            h, season = call.horizon.steps, params.get("seasonal_period")
            scale = pe.mase_scale(series.values, season or 1)
            predictions = {name: ps.forecasts_at(origins, name, h, params, call.check) for name in usable}
            baseline_loss = pe.origin_losses(predictions["naive"], origins.actuals)
            report = {}
            block = max(h, int(round(len(origins) ** (1.0 / 3.0))))
            for name, predicted in predictions.items():
                call.check()
                steps = []
                for k in range(h):
                    metrics = pe.point_metrics(predicted[:, k], origins.actuals[:, k], scale)
                    metrics.update(self._sequential_coverage(origins.actuals[:, k] - predicted[:, k], k + 1, call))
                    steps.append(metrics)
                loss = pe.origin_losses(predicted, origins.actuals)
                report[name] = {"mae": float(np.nanmean(loss)), "steps": steps,
                                "improvement_over_naive": None if name == "naive" else pe.block_bootstrap(baseline_loss - loss, block)}
            return {
                "status": ResultStatus.ISSUED.value, "origins": len(origins), "config_revision": settings.revision,
                "input_digest": call.input_digest, "leak_free_vintages": not origins.prefix_stable, "coverage_nominal": call.coverage,
                "models": report, "warnings": warnings,
                "interpretation": "Out-of-sample errors on this series only; positive improvement means lower error than naive.",
            }

    def _sequential_coverage(self, residuals: np.ndarray, step: int, call: _Call) -> dict[str, Any]:
        """Coverage of conformal intervals built, at each origin, only from errors already observed then."""
        need = call.settings.uncertainty["min_calibration"]
        hits, widths = [], []
        for i in range(len(residuals)):
            known = residuals[: max(0, i - step + 1)]
            known = known[np.isfinite(known)]
            if len(known) < need or not np.isfinite(residuals[i]):
                continue
            bounds = pu.conformal_bounds(known, call.coverage)
            if bounds is None:
                continue
            low, high = min(0.0, bounds[0]), max(0.0, bounds[1])
            hits.append(low <= residuals[i] <= high)
            widths.append(high - low)
        if not hits:
            return {"coverage": None, "mean_width": None, "coverage_n": 0}
        return {"coverage": float(np.mean(hits)), "mean_width": float(np.mean(widths)), "coverage_n": len(hits)}

    def calibrate(self, tenant_id: str, request: Any) -> dict[str, Any]:
        """Create a versioned *candidate* calibration artifact.  It has no effect until approved."""
        settings = self.settings
        with self._slot(settings):
            tenant = identifier(tenant_id, "tenant_id")
            _count_items(request, settings.limits["max_payload_items"])
            if isinstance(request, Mapping) and "examples" in request:
                return self._calibrate_temperature(tenant, request, settings)
            call = self._parse(tenant, request, settings)
            if call.target.type is not TargetType.CONTINUOUS:
                raise PredictionValidationError("Residual calibration applies to continuous targets", context={"field": "target.type"})
            model_id = one_of(call.model.get("id"), SERIES_MODELS, "model.id")
            series, origins, _, params, abstention, warnings = self._backtest_inputs(call)
            if origins is None:
                return {"status": ResultStatus.ABSTAINED.value, "abstention": abstention.to_dict(), "warnings": warnings}
            residuals = origins.actuals - ps.forecasts_at(origins, model_id, call.horizon.steps, params, call.check)
            columns = [[float(v) for v in residuals[:, k][np.isfinite(residuals[:, k])]] for k in range(call.horizon.steps)]
            if min(map(len, columns)) < settings.uncertainty["min_calibration"]:
                return {"status": ResultStatus.ABSTAINED.value, "warnings": warnings, "abstention": Abstention(
                    AbstentionReason.INSUFFICIENT_HISTORY, "too few out-of-sample errors to calibrate").to_dict()}
            record = self.registry.add_calibration(tenant, {
                "kind": "residuals", "target_id": call.target.target_id, "model_id": model_id, "step_seconds": call.horizon.step_seconds,
                "horizon": call.horizon.steps, "residuals": columns, "input_digest": call.input_digest,
                "config_revision": settings.revision, "created_at": iso(call.now)})
            self._keep_calibration(record)
            self._record_event("calibration_created", {"calibration_id": record["artifact_id"], "model_id": model_id, "version": record["version"]})
            return {"status": record["status"], "calibration": self._calibration_view(record), "warnings": warnings}

    def _calibrate_temperature(self, tenant: str, request: Any, settings: PredictionSettings) -> dict[str, Any]:
        item = fields(request, ("target", "model", "examples"), ("correlation_id",), name="request")
        target = Target.parse(item["target"], settings)
        if target.type is not TargetType.CATEGORICAL:
            raise PredictionValidationError("Temperature calibration applies to categorical targets", context={"field": "target.type"})
        model_id = identifier(fields(item["model"], ("id",), name="model")["id"], "model.id")
        if not self.registry.is_registered(model_id):
            raise UnsupportedModelError("Unknown or unauthorised model", context={"model_id": model_id})
        examples = sequence(item["examples"], "examples", settings.limits["max_history"], 1)
        minimum = settings.uncertainty["min_calibration"]
        if len(examples) < 2 * minimum:
            return {"status": ResultStatus.ABSTAINED.value, "abstention": Abstention(
                AbstentionReason.INSUFFICIENT_SUPPORT, f"temperature scaling needs at least {2 * minimum} held-out examples").to_dict()}
        k = len(target.categories)
        logits, codes = [], []
        for example in examples:
            entry = fields(example, ("logits", "label"), name="example")
            logits.append(vector(entry["logits"], k, "logits", maximum=k))
            codes.append(target.categories.index(one_of(entry["label"], target.categories, "label")))
        split = int(len(examples) * 0.6)
        fitted = pu.fit_temperature(np.asarray(logits[:split]), np.asarray(codes[:split]))
        held = pu.softmax(np.asarray(logits[split:]), fitted["temperature"])
        raw = pu.softmax(np.asarray(logits[split:]))
        epsilon = settings.uncertainty["log_loss_epsilon"]
        record = self.registry.add_calibration(tenant, {
            "kind": "temperature", "target_id": target.target_id, "model_id": model_id, "temperature": fitted["temperature"],
            "holdout": {"n": len(examples) - split,
                        "log_loss_before": pe.log_loss(raw, np.asarray(codes[split:]), epsilon),
                        "log_loss_after": pe.log_loss(held, np.asarray(codes[split:]), epsilon)},
            "input_digest": digest([[list(map(float, l)), c] for l, c in zip(logits, codes)]),
            "config_revision": settings.revision, "created_at": iso(self.clock())})
        self._keep_calibration(record)
        self._record_event("calibration_created", {"calibration_id": record["artifact_id"], "model_id": model_id, "version": record["version"]})
        return {"status": record["status"], "calibration": self._calibration_view(record), "warnings": []}

    def _keep_calibration(self, record: Mapping[str, Any]) -> None:
        if self.journal is not None:
            self.journal.save_calibration(record)

    @staticmethod
    def _calibration_view(record: Mapping[str, Any]) -> dict[str, Any]:
        keys = ("artifact_id", "version", "kind", "target_id", "model_id", "status", "approved_by", "content_digest",
                "config_revision", "created_at", "temperature", "holdout", "step_seconds", "horizon")
        view = {k: record[k] for k in keys if k in record}
        if "residuals" in record:
            view["residual_counts"] = [len(c) for c in record["residuals"]]
        return view

    # ------------------------------------------------------------------ evaluation of supplied or stored results
    def evaluate_predictions(self, tenant_id: str, request: Any) -> dict[str, Any]:
        """Score supplied pairs or this tenant's reconciled forecasts.  Never updates live monitoring."""
        settings = self.settings
        tenant = identifier(tenant_id, "tenant_id")
        _count_items(request, settings.limits["max_payload_items"])
        item = fields(request, (), ("kind", "records", "forecast_ids"), name="request")
        if (item.get("forecast_ids") is None) == (item.get("records") is None):
            raise PredictionValidationError("Give exactly one of records or forecast_ids", context={"field": "request"})
        if item.get("forecast_ids") is not None:
            return self._evaluate_stored(tenant, sequence(item["forecast_ids"], "forecast_ids", 1000, 1))
        kind = one_of(item.get("kind"), ("continuous", "categorical", "gaussian", "quantile"), "kind")
        records = sequence(item["records"], "records", settings.limits["max_history"], 1)
        epsilon = settings.uncertainty["log_loss_epsilon"]
        if kind == "continuous":
            rows = [fields(r, ("predicted", "actual"), ("lower", "upper"), name="record") for r in records]
            predicted = np.asarray([number(r["predicted"], "predicted") for r in rows])
            actual = np.asarray([number(r["actual"], "actual") for r in rows])
            out = pe.point_metrics(predicted, actual, pe.mase_scale(actual))
            bounded = [r for r in rows if r.get("lower") is not None and r.get("upper") is not None]
            if bounded:
                lows = np.asarray([number(r["lower"], "lower") for r in bounded])
                highs = np.asarray([number(r["upper"], "upper") for r in bounded])
                if np.any(lows > highs):
                    raise PredictionValidationError("Interval bounds are reversed", context={"field": "records"})
                truth = np.asarray([number(r["actual"], "actual") for r in bounded])
                out.update(coverage=float(np.mean((truth >= lows) & (truth <= highs))), mean_width=float(np.mean(highs - lows)),
                           coverage_n=len(bounded))
            return {"kind": kind, "metrics": out}
        if kind == "categorical":
            probabilities, codes = [], []
            for r in records:
                row = fields(r, ("probabilities", "label"), name="record")
                p = row["probabilities"]
                if not isinstance(p, Mapping) or len(p) < 2:
                    raise PredictionValidationError("probabilities must map category to probability", context={"field": "probabilities"})
                names = tuple(sorted(p))
                probabilities.append(pu.check_probabilities([p[c] for c in names], len(names)))
                codes.append(names.index(one_of(row["label"], names, "label")))
            if len({len(p) for p in probabilities}) != 1:
                raise PredictionValidationError("Every record needs the same categories", context={"field": "records"})
            matrix_, labels = np.asarray(probabilities), np.asarray(codes)
            top = matrix_.argmax(axis=1)
            return {"kind": kind, "metrics": {"n": len(labels), "brier": pe.brier(matrix_, labels), "log_loss": pe.log_loss(matrix_, labels, epsilon),
                                              "log_loss_clip": epsilon,
                                              "reliability": pe.reliability(matrix_[np.arange(len(top)), top], (top == labels).astype(float))}}
        if kind == "gaussian":
            rows = [fields(r, ("mean", "std", "actual"), name="record") for r in records]
            scores = [pe.crps_gaussian(number(r["mean"], "mean"), number(r["std"], "std", 0.0), number(r["actual"], "actual")) for r in rows]
            return {"kind": kind, "metrics": {"n": len(scores), "crps": float(np.mean(scores))}}
        totals: dict[str, list[float]] = {}
        for r in records:
            row = fields(r, ("quantiles", "actual"), name="record")
            actual_value = number(row["actual"], "actual")
            if not isinstance(row["quantiles"], Mapping) or not row["quantiles"]:
                raise PredictionValidationError("quantiles must map level to value", context={"field": "quantiles"})
            levels = sorted((number(float(k), "quantile_level", 0.0, 1.0), number(v, "quantile", )) for k, v in row["quantiles"].items())
            if any(b[1] < a[1] for a, b in zip(levels, levels[1:])):
                raise PredictionValidationError("Quantiles cross", context={"field": "quantiles"})
            for level, value in levels:
                totals.setdefault(f"{level:g}", []).append(pe.pinball(value, level, actual_value))
        return {"kind": kind, "metrics": {"pinball": {level: float(np.mean(v)) for level, v in totals.items()}, "n": len(records)}}

    def _evaluate_stored(self, tenant: str, forecast_ids: list[Any]) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = {}
        pending = 0
        for forecast_id in forecast_ids:
            record = self.memory.load(tenant, forecast_id)
            scores = [o["score"] for o in record.get("outcomes", {}).values() if o.get("score")]
            pending += not scores
            groups.setdefault(f"{record['target']['target_id']}|{record['model_id']}|{record['model_version']}", []).extend(scores)
        metrics = {}
        for key, scores in groups.items():
            summary: dict[str, Any] = {"n": len(scores)}
            for field_name, name in (("absolute_error", "mae"), ("brier", "brier"), ("log_loss", "log_loss"), ("covered", "coverage")):
                values = [float(s[field_name]) for s in scores if field_name in s]
                if values:
                    summary[name] = float(np.mean(values))
            metrics[key] = summary
        return {"kind": "stored", "groups": metrics, "forecasts_without_outcomes": int(pending)}

    # ------------------------------------------------------------------ outcomes, retrieval, status
    def _record_lock(self, tenant: str, forecast_id: str) -> threading.Lock:
        return self._record_locks[int(digest([tenant, forecast_id])[:8], 16) % len(self._record_locks)]

    def submit_outcome(self, tenant_id: str, request: Any) -> dict[str, Any]:
        tenant = identifier(tenant_id, "tenant_id")
        _count_items(request, self.settings.limits["max_payload_items"])
        if not isinstance(request, Mapping):
            raise PredictionValidationError("request must be a mapping")
        outcome = dict(request)
        forecast_id = identifier(outcome.pop("forecast_id", None), "forecast_id")
        target_id = identifier(outcome.pop("target_id", None), "target_id")
        with self._record_lock(tenant, forecast_id):
            record = self.memory.load(tenant, forecast_id)
            if record["target"]["target_id"] != target_id:
                raise PredictionValidationError("The outcome names a different target than the forecast", context={"field": "target_id"})
            if record["result"]["result_kind"] == "scenario_trajectory":
                raise PredictionValidationError("A scenario-conditioned result is not a forecast, so it takes no outcome",
                                                context={"field": "forecast_id"})
            updated, result = self.monitor.reconcile(record, outcome, self.clock())
            if result != "duplicate":
                self._save(updated)
        if result != "duplicate":
            self._record_event(f"outcome_{result}", {"forecast_id": forecast_id, "state": updated["state"]})
        return {"forecast_id": forecast_id, "result": result, "state": updated["state"]}

    def get_prediction(self, tenant_id: str, request: Any) -> dict[str, Any]:
        item = fields(request, ("forecast_id",), name="request")
        record = self.memory.load(identifier(tenant_id, "tenant_id"), item["forecast_id"])
        expired = self.clock() > record["valid_until_epoch"]
        state = record["state"]
        if state == ForecastState.PENDING.value and expired:
            state = ForecastState.EXPIRED.value
        usable = not expired and record["status"] != "abstained" and state != ForecastState.INVALIDATED.value
        outcomes = {step: {k: v for k, v in o.items() if k != "digest"} for step, o in record.get("outcomes", {}).items()}
        return {"prediction": record["result"], "state": state, "usable": usable, "outcomes": outcomes}

    # ------------------------------------------------------------------ evidence for other agents (not agent operations)
    def error_evidence(self, tenant_id: str, forecast_id: str) -> dict[str, Any] | None:
        """Aggregate error of a fully reconciled forecast; ``None`` until then or when nothing was scored."""
        record = self.memory.load(identifier(tenant_id, "tenant_id"), forecast_id)
        if record["state"] != ForecastState.RECONCILED.value:
            return None
        outcomes = [record["outcomes"][step] for step in sorted(record["outcomes"])]
        scores = [o["score"] for o in outcomes if o.get("score")]
        for key, metric in (("absolute_error", "forecast_absolute_error"), ("brier", "forecast_brier")):
            values = [s[key] for s in scores if key in s]
            if values:
                covered = [bool(s["covered"]) for s in scores if "covered" in s]
                return {"forecast_id": forecast_id, "target_id": record["target"]["target_id"], "target_type": record["target"]["type"],
                        "unit": record["target"].get("unit"), "model_id": record["model_id"], "model_version": record["model_version"],
                        "metric": metric, "value": float(np.mean(values)), "steps": len(values),
                        "coverage": float(np.mean(covered)) if covered else None,
                        "outcome_digest": digest([forecast_id, [o["digest"] for o in outcomes]])}
        return None

    def advisory(self, tenant_id: str, forecast_id: str, *, include_distribution: bool = False) -> dict[str, Any] | None:
        """Freshness and reliability of a target's forecasts, for consumers that keep their own authority."""
        tenant = identifier(tenant_id, "tenant_id")
        record = self.memory.load(tenant, forecast_id)
        if record["result"]["result_kind"] == "scenario_trajectory":
            return None
        target = record["target"]["target_id"]
        reports = self.monitor.health(tenant, target)
        alerts = sorted({alert for report in reports for alert in report["alerts"]})
        own = [report for report in reports if report["model_id"] == record["model_id"]]
        if alerts:
            reliability = "degraded"
        elif own:
            reliability = own[0]["status"]
        else:
            reliability = "unknown"
        now = self.clock()
        out = {"schema": "slai.prediction.advisory.v1", "tenant_id": tenant, "target_id": target, "forecast_id": forecast_id,
               "forecast_status": record["status"], "model_id": record["model_id"], "data_cutoff": record["result"]["data_cutoff"],
               "valid_until_epoch": record["valid_until_epoch"], "reliability": reliability, "alerts": alerts,
               "outcomes": sum(report["outcomes"] for report in reports), "config_revision": record["config_revision"],
               "published_epoch": now}
        if include_distribution and record["forecasts"]:
            first = record["forecasts"][0]
            out["first_step"] = {k: first[k] for k in ("point", "interval", "probabilities", "mean", "event_probability") if k in first}
        return out

    def delete_prediction(self, tenant_id: str, request: Any) -> dict[str, Any]:
        item = fields(request, ("forecast_id",), name="request")
        tenant = identifier(tenant_id, "tenant_id")
        record = self.memory.load(tenant, item["forecast_id"])
        self.monitor.forget_forecast(record)
        self.memory.delete(tenant, record["forecast_id"], self.clock())
        self._record_event("forecast_deleted", {"forecast_id": record["forecast_id"]})
        return {"forecast_id": record["forecast_id"], "deleted": True}

    def get_model_status(self, tenant_id: str, request: Any = None) -> dict[str, Any]:
        identifier(tenant_id, "tenant_id")
        fields(request or {}, name="request")
        settings = self.settings
        return {"models": self.registry.status(settings), "config_revision": settings.revision}

    def get_predictive_health(self, tenant_id: str, request: Any = None) -> dict[str, Any]:
        item = fields(request or {}, (), ("target_id",), name="request")
        tenant = identifier(tenant_id, "tenant_id")
        reports = self.monitor.health(tenant, item.get("target_id"))
        return {"targets": reports, "accounting": self._accounting(tenant, item.get("target_id")), "advice_only": True}

    def _accounting(self, tenant: str, target_id: str | None) -> dict[str, dict[str, int]]:
        """What the scores leave out: every issued step is scored, unscored for a stated reason, overdue or not due yet."""
        now, out = self.clock(), {}
        for record in self.memory.records(tenant):
            target = record["target"]["target_id"]
            if target_id is not None and target != target_id:
                continue
            row = out.setdefault(target, dict.fromkeys(("forecasts", "abstained", "invalidated", "steps_scored", "steps_missing",
                                                        "steps_unscorable", "steps_overdue", "steps_not_due"), 0))
            row["forecasts"] += 1
            if record["status"] == "abstained" or record["state"] == ForecastState.INVALIDATED.value:
                row["abstained" if record["status"] == "abstained" else "invalidated"] += 1
                continue
            for step in record["forecasts"]:
                outcome = record.get("outcomes", {}).get(str(step["step"]))
                if outcome is not None:
                    row["steps_missing" if outcome.get("missing") else "steps_scored" if outcome.get("score") else "steps_unscorable"] += 1
                else:
                    due = step.get("time_epoch") or record["data_cutoff_epoch"] + step["step"] * record["step_seconds"]
                    row["steps_overdue" if now > due else "steps_not_due"] += 1
        return out

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"config_revision": self.settings.revision, "active": self._active, "forecasts_indexed": len(self.memory),
                    "protected_store_bound": self.memory.enabled,
                    "journal": None if self.journal is None else {"path": str(self.journal.path), "damaged_rows": self.journal.damaged},
                    "provenance_bound": self._provenance is not None,
                    "results": dict(self._counts)}


__all__ = ["PredictionEngine", "PredictionError"]

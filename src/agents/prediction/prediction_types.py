"""Typed settings, limits, targets, horizons and model manifests for the Prediction subsystem."""
from __future__ import annotations

__version__ = "2.4.0"

import re

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from .utils.prediction_errors import ModelArtifactError, PredictionConfigurationError, PredictionValidationError
from .utils.prediction_helpers import boolean, digest, fields, identifier, integer, number, one_of, sequence, text

RESULT_SCHEMA = "slai.prediction.forecast.v1"
SERIES_SCHEMA = "slai.prediction.series.v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class TargetType(str, Enum):
    CONTINUOUS = "continuous"
    CATEGORICAL = "categorical"
    STATE = "state"
    EVENT_TIME = "event_time"


class ResultStatus(str, Enum):
    ISSUED = "issued"        # point or distribution with calibrated or model-based uncertainty
    LIMITED = "limited"      # a usable answer that lacks part of the evidence; warnings say which
    ABSTAINED = "abstained"  # no forecast


class ForecastState(str, Enum):
    PENDING = "pending"
    PARTIAL = "partially_reconciled"
    RECONCILED = "reconciled"
    EXPIRED = "expired"
    INVALIDATED = "invalidated"


class AbstentionReason(str, Enum):
    INSUFFICIENT_HISTORY = "insufficient_history"
    STALE_DATA = "stale_data"
    MISSING_DATA = "missing_data"
    OUT_OF_SUPPORT = "out_of_support"
    INSUFFICIENT_SUPPORT = "insufficient_event_support"
    NOT_IDENTIFIED = "not_identified"
    MODEL_UNAVAILABLE = "model_unavailable"


@dataclass(frozen=True)
class RuntimeLimits:
    """Agent-level caps.  ``None`` means "no extra cap"; a value can only narrow the subsystem's own."""

    max_history: int | None = None
    max_horizon: int | None = None
    max_concurrency: int | None = None
    max_payload_items: int | None = None
    max_forecasts_indexed: int | None = None
    timeout_seconds: float | None = None


_LIMIT_KEYS = {
    "max_history": (8, 100_000), "max_horizon": (1, 4096), "max_horizon_seconds": (1, 3_153_600_000),
    "max_state_dim": (1, 64), "max_categories": (2, 1024), "max_backtest_origins": (1, 2000),
    "max_forecasts_indexed": (1, 1_000_000), "max_registered_models": (1, 10_000),
    "max_calibration_artifacts": (1, 100_000), "max_concurrency": (1, 256), "max_payload_items": (100, 2_000_000),
}
_TIME_KEYS = {"regular_tolerance": (0.0, 0.49), "max_staleness_steps": (0.0, 1e6), "max_clock_skew_seconds": (0.0, 3600.0),
              "validity_steps": (0.0, 1e6), "max_validity_seconds": (1.0, 3.2e9)}
_SELECTION_KEYS = ("candidates", "min_folds", "selection_fraction", "min_relative_improvement")
_UNCERTAINTY_KEYS = ("min_calibration", "default_coverage", "quantiles", "adaptive_gamma", "out_of_support_ranges",
                     "min_event_support", "min_at_risk", "log_loss_epsilon")
_LEVEL_SHIFT_DEFAULTS = {"enabled": True, "run_length": 3, "error_quantile": 0.95, "min_earlier_errors": 20,
                         "max_estimation_points": 12}
_MONITOR_KEYS = ("window", "min_outcomes", "coverage_tolerance", "error_ratio_alert", "drift_delta")
_MODEL_KEYS = ("enabled", "experimental", "smoothing_alphas", "smoothing_betas", "damping_phis", "ar_order",
               "ridge_lambda", "prior_precision", "category_smoothing", "manifest_allowlist", "gp_lags", "gp_window",
               "gp_lengthscales", "gp_noise", "particle_count", "min_events_per_covariate", "max_covariates",
               "min_ph_p_value")
MODEL_IDS = ("naive", "seasonal_naive", "drift", "holt", "ar_ridge", "bayesian_ar", "kinematic", "linear_state",
             "kalman", "hmm", "category_frequency", "kaplan_meier", "gp", "particle", "cox")
SERIES_MODELS = ("naive", "seasonal_naive", "drift", "holt", "ar_ridge", "bayesian_ar", "gp")


def _grid(value: Any, name: str, lower: float, upper: float) -> tuple[float, ...]:
    return tuple(number(v, name, lower, upper) for v in sequence(value, name, 32, 1))


@dataclass(frozen=True)
class PredictionSettings:
    """One validated, immutable snapshot of ``prediction_config.yaml`` narrowed by :class:`RuntimeLimits`."""

    limits: Mapping[str, Any]
    time: Mapping[str, float]
    data: Mapping[str, Any]
    models: Mapping[str, Any]
    selection: Mapping[str, Any]
    uncertainty: Mapping[str, Any]
    monitoring: Mapping[str, Any]
    persistence: Mapping[str, Any]
    level_shift: Mapping[str, Any]
    revision: str

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any], narrowing: RuntimeLimits | None = None) -> "PredictionSettings":
        try:
            root = fields(config["prediction"], ("schema_version", "limits", "time", "data", "models", "selection",
                                                 "uncertainty", "monitoring", "persistence"), ("level_shift",), name="prediction")
            integer(root["schema_version"], "schema_version", 1, 1)

            limits = dict(fields(root["limits"], (*_LIMIT_KEYS, "timeout_seconds"), name="limits"))
            for key, (low, high) in _LIMIT_KEYS.items():
                limits[key] = integer(limits[key], f"limits.{key}", low, high)
            limits["timeout_seconds"] = number(limits["timeout_seconds"], "limits.timeout_seconds", 1e-3, 3600.0)

            time_cfg = dict(fields(root["time"], tuple(_TIME_KEYS), name="time"))
            for key, (low, high) in _TIME_KEYS.items():
                time_cfg[key] = number(time_cfg[key], f"time.{key}", low, high)

            data = dict(fields(root["data"], ("missing_policy", "max_missing_fraction", "max_missing_gap"), name="data"))
            one_of(data["missing_policy"], ("reject", "carry_forward"), "data.missing_policy")
            data["max_missing_fraction"] = number(data["max_missing_fraction"], "data.max_missing_fraction", 0.0, 0.9)
            data["max_missing_gap"] = integer(data["max_missing_gap"], "data.max_missing_gap", 0, 1000)

            models = dict(fields(root["models"], _MODEL_KEYS, name="models"))
            for key in ("enabled", "experimental"):
                models[key] = tuple(one_of(v, MODEL_IDS, f"models.{key}") for v in sequence(models[key], f"models.{key}", 64))
            models["smoothing_alphas"] = _grid(models["smoothing_alphas"], "models.smoothing_alphas", 1e-4, 1.0)
            models["smoothing_betas"] = _grid(models["smoothing_betas"], "models.smoothing_betas", 0.0, 1.0)
            models["damping_phis"] = _grid(models["damping_phis"], "models.damping_phis", 0.5, 1.0)
            models["ar_order"] = integer(models["ar_order"], "models.ar_order", 1, 64)
            models["ridge_lambda"] = number(models["ridge_lambda"], "models.ridge_lambda", 1e-9, 1e9)
            models["prior_precision"] = number(models["prior_precision"], "models.prior_precision", 1e-9, 1e9)
            for key, low, high in (("gp_lags", 1, 32), ("gp_window", 20, 500), ("particle_count", 100, 100_000),
                                   ("min_events_per_covariate", 2, 1000), ("max_covariates", 1, 32)):
                models[key] = integer(models[key], f"models.{key}", low, high)
            models["gp_lengthscales"] = _grid(models["gp_lengthscales"], "models.gp_lengthscales", 1e-2, 1e3)
            models["gp_noise"] = _grid(models["gp_noise"], "models.gp_noise", 1e-6, 10.0)
            models["min_ph_p_value"] = number(models["min_ph_p_value"], "models.min_ph_p_value", 0.0, 0.5)
            models["category_smoothing"] = number(models["category_smoothing"], "models.category_smoothing", 0.0, 1e6)
            allow = []
            for entry in sequence(models["manifest_allowlist"], "models.manifest_allowlist", 10_000):
                item = fields(entry, ("model_id", "version", "artifact_sha256"), name="manifest_allowlist")
                sha = str(item["artifact_sha256"]).lower()
                if not _SHA256.fullmatch(sha):
                    raise PredictionValidationError("artifact_sha256 must be 64 hex characters", context={"field": "manifest_allowlist"})
                allow.append((identifier(item["model_id"], "model_id"), text(str(item["version"]), "version"), sha))
            models["manifest_allowlist"] = frozenset(allow)

            selection = dict(fields(root["selection"], _SELECTION_KEYS, name="selection"))
            selection["candidates"] = tuple(one_of(v, SERIES_MODELS, "selection.candidates") for v in sequence(selection["candidates"], "selection.candidates", 16, 1))
            selection["min_folds"] = integer(selection["min_folds"], "selection.min_folds", 2, 1000)
            selection["selection_fraction"] = number(selection["selection_fraction"], "selection.selection_fraction", 0.1, 0.9)
            selection["min_relative_improvement"] = number(selection["min_relative_improvement"], "selection.min_relative_improvement", 0.0, 0.9)

            uncertainty = dict(fields(root["uncertainty"], _UNCERTAINTY_KEYS, name="uncertainty"))
            uncertainty["min_calibration"] = integer(uncertainty["min_calibration"], "uncertainty.min_calibration", 5, 100_000)
            uncertainty["default_coverage"] = number(uncertainty["default_coverage"], "uncertainty.default_coverage", 0.5, 0.999)
            uncertainty["quantiles"] = _grid(uncertainty["quantiles"], "uncertainty.quantiles", 0.001, 0.999)
            if list(uncertainty["quantiles"]) != sorted(set(uncertainty["quantiles"])):
                raise PredictionValidationError("Quantiles must be strictly increasing", context={"field": "uncertainty.quantiles"})
            uncertainty["adaptive_gamma"] = number(uncertainty["adaptive_gamma"], "uncertainty.adaptive_gamma", 0.0, 0.5)
            uncertainty["out_of_support_ranges"] = number(uncertainty["out_of_support_ranges"], "uncertainty.out_of_support_ranges", 0.0, 1e6)
            uncertainty["min_event_support"] = integer(uncertainty["min_event_support"], "uncertainty.min_event_support", 1, 100_000)
            uncertainty["min_at_risk"] = integer(uncertainty["min_at_risk"], "uncertainty.min_at_risk", 1, 100_000)
            uncertainty["log_loss_epsilon"] = number(uncertainty["log_loss_epsilon"], "uncertainty.log_loss_epsilon", 1e-300, 1e-3)

            monitoring = dict(fields(root["monitoring"], _MONITOR_KEYS, name="monitoring"))
            monitoring["window"] = integer(monitoring["window"], "monitoring.window", 10, 5000)
            monitoring["min_outcomes"] = integer(monitoring["min_outcomes"], "monitoring.min_outcomes", 5, 5000)
            monitoring["coverage_tolerance"] = number(monitoring["coverage_tolerance"], "monitoring.coverage_tolerance", 0.0, 1.0)
            monitoring["error_ratio_alert"] = number(monitoring["error_ratio_alert"], "monitoring.error_ratio_alert", 1.0, 1e6)
            monitoring["drift_delta"] = number(monitoring["drift_delta"], "monitoring.drift_delta", 1e-9, 0.5)

            shift = dict(fields(root.get("level_shift") or _LEVEL_SHIFT_DEFAULTS, tuple(_LEVEL_SHIFT_DEFAULTS), name="level_shift"))
            if not isinstance(shift["enabled"], bool):
                raise PredictionValidationError("Must be true or false", context={"field": "level_shift.enabled"})
            shift["run_length"] = integer(shift["run_length"], "level_shift.run_length", 2, 50)
            shift["error_quantile"] = number(shift["error_quantile"], "level_shift.error_quantile", 0.5, 0.9999)
            shift["min_earlier_errors"] = integer(shift["min_earlier_errors"], "level_shift.min_earlier_errors", 5, 5000)
            shift["max_estimation_points"] = integer(shift["max_estimation_points"], "level_shift.max_estimation_points", 2, 1000)

            persistence = dict(fields(root["persistence"], ("owner", "classification", "session_purpose", "session_tag", "ttl_seconds"), name="persistence"))
            for key in ("owner", "classification", "session_purpose", "session_tag"):
                persistence[key] = identifier(persistence[key], f"persistence.{key}")
            persistence["ttl_seconds"] = integer(persistence["ttl_seconds"], "persistence.ttl_seconds", 1, 315_360_000)
        except (KeyError, TypeError, PredictionValidationError) as exc:
            field_name = getattr(exc, "context", {}).get("field") if isinstance(exc, PredictionValidationError) else str(exc)[:60]
            raise PredictionConfigurationError("prediction_config.yaml is invalid", context={"field": field_name}, cause=exc) from exc

        revision = digest({k: v for k, v in config.items() if not str(k).startswith("__")})[:16]
        caps = narrowing or RuntimeLimits()
        for key in ("max_history", "max_horizon", "max_concurrency", "max_payload_items", "max_forecasts_indexed"):
            cap = getattr(caps, key)
            if cap is not None:
                limits[key] = min(limits[key], integer(cap, f"runtime.{key}", 1, 10_000_000))
        if caps.timeout_seconds is not None:
            limits["timeout_seconds"] = min(limits["timeout_seconds"], number(caps.timeout_seconds, "runtime.timeout_seconds", 1e-6, 3600.0))
        return cls(limits, time_cfg, data, models, selection, uncertainty, monitoring, persistence, shift, revision)


@dataclass(frozen=True)
class Target:
    target_id: str
    type: TargetType
    unit: str | None = None
    categories: tuple[str, ...] = ()

    @classmethod
    def parse(cls, value: Any, settings: PredictionSettings) -> "Target":
        item = fields(value, ("target_id", "type"), ("unit", "categories"), name="target")
        kind = TargetType(one_of(item["type"], [t.value for t in TargetType], "target.type"))
        unit = None if item.get("unit") is None else text(item["unit"], "target.unit", 32)
        categories: tuple[str, ...] = ()
        if kind is TargetType.CATEGORICAL:
            names = sequence(item.get("categories"), "target.categories", settings.limits["max_categories"], 2)
            categories = tuple(text(c, "target.categories") for c in names)
            if len(set(categories)) != len(categories):
                raise PredictionValidationError("Categories must be unique", context={"field": "target.categories"})
        elif item.get("categories") is not None:
            raise PredictionValidationError("Only categorical targets declare categories", context={"field": "target.categories"})
        if kind in (TargetType.CONTINUOUS, TargetType.STATE) and unit is None:
            raise PredictionValidationError("Numeric targets must declare a unit", context={"field": "target.unit"})
        return cls(identifier(item["target_id"], "target.target_id"), kind, unit, categories)

    def to_dict(self) -> dict[str, Any]:
        return {"target_id": self.target_id, "type": self.type.value, "unit": self.unit, "categories": list(self.categories) or None}


@dataclass(frozen=True)
class Horizon:
    steps: int
    step_seconds: float

    @classmethod
    def parse(cls, value: Any, settings: PredictionSettings) -> "Horizon":
        item = fields(value, ("steps", "step_seconds"), name="horizon")
        steps = integer(item["steps"], "horizon.steps", 1, settings.limits["max_horizon"])
        step = number(item["step_seconds"], "horizon.step_seconds", 1e-6, settings.limits["max_horizon_seconds"])
        if steps * step > settings.limits["max_horizon_seconds"]:
            raise PredictionValidationError("Horizon is longer than the configured limit", context={"field": "horizon"})
        return cls(steps, step)

    def to_dict(self) -> dict[str, Any]:
        return {"steps": self.steps, "step_seconds": self.step_seconds}


@dataclass(frozen=True)
class ModelManifest:
    """Evidence a trusted model owner declares for an externally trained predictor.

    Passing this schema is not proof the metrics are true; the allowlist in the subsystem
    configuration is what admits a specific artifact.
    """

    model_id: str
    version: str
    target_type: TargetType
    artifact_sha256: str
    trained_data_through: float
    validated_at: float
    validation_method: str
    validation_metric: str
    validation_score: float
    max_horizon: int = 1
    target_id: str | None = None

    def __post_init__(self) -> None:
        try:
            identifier(self.model_id, "model_id")
            text(self.version, "version")
            if not isinstance(self.target_type, TargetType):
                raise PredictionValidationError("target_type must be a TargetType", context={"field": "target_type"})
            if not _SHA256.fullmatch(str(self.artifact_sha256)):
                raise PredictionValidationError("artifact_sha256 must be 64 lowercase hex characters", context={"field": "artifact_sha256"})
            number(self.trained_data_through, "trained_data_through")
            number(self.validated_at, "validated_at")
            if self.validated_at < self.trained_data_through:
                raise PredictionValidationError("Validation cannot predate the training cutoff", context={"field": "validated_at"})
            one_of(self.validation_method, ("walk_forward", "temporal_holdout"), "validation_method")
            identifier(self.validation_metric, "validation_metric")
            number(self.validation_score, "validation_score", 0.0)
            integer(self.max_horizon, "max_horizon", 1, 4096)
            if self.target_id is not None:
                identifier(self.target_id, "target_id")
        except PredictionValidationError as exc:
            raise ModelArtifactError("Model manifest is invalid", context=dict(getattr(exc, "context", {})), cause=exc) from exc

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["target_type"] = self.target_type.value
        return out


@dataclass(frozen=True)
class Abstention:
    reason: AbstentionReason
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"reason": self.reason.value, "detail": self.detail}


@dataclass
class ModelOutput:
    """What a model or adapter returns to the engine before the common envelope is added."""

    result_kind: str
    forecasts: list[dict[str, Any]] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    abstention: Abstention | None = None
    model_version: str = "1"
    artifact_sha256: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    limited: bool = False


__all__ = [
    "MODEL_IDS", "RESULT_SCHEMA", "SERIES_MODELS", "SERIES_SCHEMA", "Abstention", "AbstentionReason", "ForecastState",
    "Horizon", "ModelManifest", "ModelOutput", "PredictionSettings", "ResultStatus", "RuntimeLimits", "Target",
    "TargetType", "boolean",
]

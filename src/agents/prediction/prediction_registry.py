"""What Prediction may run: built-in models, allowlisted predictors, specialist adapters and calibrations.

Requests select a name; they never supply code, classes, paths or artifacts.  A trusted composition
root binds preloaded predictor objects (resolved and loaded by its own means, for example
``src.agents.model_hub``); this module checks each manifest against the configured allowlist and
never deserialises anything.  Specialist adapters call their owner's public method, so plan features,
outcome labels, Decimal semantics and fallback behaviour stay with the owner.  Storage reuses
``optimization.registries.base_registry.RegistryStore``.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Mapping
from threading import RLock
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .prediction_types import (MODEL_IDS, SERIES_MODELS, Abstention, AbstentionReason, ModelManifest,
                               ModelOutput, PredictionSettings, TargetType)
from .utils.prediction_errors import (ModelArtifactError, PredictionDependencyError, PredictionValidationError,
                                      UnsupportedModelError)
from .utils.prediction_helpers import digest, fields, finite_list, identifier, integer, iso, sequence, text, timestamp, vector

_TARGETS: dict[str, TargetType] = {
    **{name: TargetType.CONTINUOUS for name in SERIES_MODELS},
    "kinematic": TargetType.STATE, "linear_state": TargetType.STATE, "kalman": TargetType.STATE,
    "hmm": TargetType.CATEGORICAL, "category_frequency": TargetType.CATEGORICAL,
    "kaplan_meier": TargetType.EVENT_TIME, "particle": TargetType.STATE, "cox": TargetType.EVENT_TIME,
}
ADAPTERS = ("plan_success", "financial", "simulation")
_ADAPTER_METHODS = {"plan_success": "predict_plan", "financial": "forecast", "simulation": "execute"}
_ADAPTER_TARGETS = {"plan_success": "categorical", "financial": "continuous", "simulation": "state"}
STATE_PREDICTOR_METHODS = ("initial", "transition", "log_likelihood")


@runtime_checkable
class RegisteredPredictor(Protocol):
    """A trusted, preloaded inference object.

    Continuous targets: ``predict(history, horizon_steps=h) -> sequence of numbers``.
    Categorical targets: ``predict(features) -> {"probabilities": [...]}`` or ``{"logits": [...]}``.
    State targets instead expose ``state_dim``, ``observation_dim``, ``initial(count, rng)``,
    ``transition(particles, rng)`` and ``log_likelihood(particles, observation)`` for particle filtering.
    """

    def predict(self, *args: Any, **kwargs: Any) -> Any: ...


class PredictionRegistry:
    def __init__(self, settings: PredictionSettings) -> None:
        from ..optimization.registries.base_registry import RegistryStore

        self.settings = settings
        self._predictors = RegistryStore()   # model_id -> (manifest, predictor)
        self._adapters = RegistryStore()     # adapter name -> adapter
        self._calibrations = RegistryStore() # "tenant/artifact_id" -> record
        self._lock = RLock()

    # ------------------------------------------------------------------ built-in models
    def resolve_builtin(self, model_id: str, target_type: TargetType, settings: PredictionSettings) -> str:
        if model_id not in MODEL_IDS or model_id not in settings.models["enabled"]:
            raise UnsupportedModelError("Model is not available", context={"model_id": model_id})
        if _TARGETS[model_id] is not target_type:
            raise UnsupportedModelError("Model does not serve this target type", context={"model_id": model_id, "target_type": target_type.value})
        return model_id

    # ------------------------------------------------------------------ trusted predictors and adapters
    def bind_predictor(self, manifest: ModelManifest, predictor: Any) -> None:
        if not isinstance(manifest, ModelManifest):
            raise ModelArtifactError("A ModelManifest is required")
        if manifest.target_type is TargetType.STATE:
            if not all(callable(getattr(predictor, name, None)) for name in STATE_PREDICTOR_METHODS) or not all(
                    isinstance(getattr(predictor, name, None), int) for name in ("state_dim", "observation_dim")):
                raise ModelArtifactError("A state model must expose its dimensions, initial(), transition() and log_likelihood()",
                                         context={"model_id": manifest.model_id})
        elif not isinstance(predictor, RegisteredPredictor):
            raise ModelArtifactError("The predictor must expose predict()", context={"model_id": manifest.model_id})
        if manifest.model_id in MODEL_IDS or manifest.model_id in ADAPTERS:
            raise ModelArtifactError("The model id is reserved", context={"model_id": manifest.model_id})
        if (manifest.model_id, manifest.version, manifest.artifact_sha256) not in self.settings.models["manifest_allowlist"]:
            raise ModelArtifactError("The manifest is not in the configured allowlist", context={"model_id": manifest.model_id})
        with self._lock:
            if self._predictors.contains(manifest.model_id):
                raise ModelArtifactError("The model id is already bound", context={"model_id": manifest.model_id})
            if len(self._predictors) >= self.settings.limits["max_registered_models"]:
                raise ModelArtifactError("The predictor registry is full")
            self._predictors.register(manifest.model_id, (manifest, predictor))

    def bind_adapter(self, name: str, adapter: Any) -> None:
        if name not in ADAPTERS:
            raise PredictionDependencyError("Unknown adapter", context={"adapter": str(name)[:40]})
        method = _ADAPTER_METHODS[name]
        if not callable(getattr(adapter, method, None)):
            raise PredictionDependencyError("The adapter lacks the required method", context={"adapter": name})
        with self._lock:
            self._adapters.register(name, adapter, replace=True)

    def adapter(self, name: str) -> Any:
        with self._lock:
            return self._adapters.get(name) if self._adapters.contains(name) else None

    def predictor(self, model_id: str, target_type: TargetType, target_id: str, as_of: float,
                  horizon_steps: int) -> tuple[ModelManifest, Any]:
        with self._lock:
            if not self._predictors.contains(model_id):
                raise UnsupportedModelError("Unknown or unauthorised model", context={"model_id": model_id[:40]})
            manifest, predictor = self._predictors.get(model_id)
        if manifest.target_type is not target_type or (manifest.target_id not in (None, target_id)):
            raise ModelArtifactError("The model was not validated for this target", context={"model_id": model_id})
        if as_of < manifest.validated_at or as_of < manifest.trained_data_through:
            raise ModelArtifactError("The model was trained or validated after the data cutoff", context={"model_id": model_id})
        if horizon_steps > manifest.max_horizon:
            raise ModelArtifactError("The horizon exceeds what the model was validated for", context={"model_id": model_id, "max_horizon": manifest.max_horizon})
        return manifest, predictor

    def is_registered(self, model_id: str) -> bool:
        with self._lock:
            return self._predictors.contains(model_id)

    def status(self, settings: PredictionSettings) -> list[dict[str, Any]]:
        out = [{"model_id": name, "kind": "builtin", "target_type": _TARGETS[name].value,
                "status": "experimental" if name in settings.models["experimental"] else "available"}
               for name in settings.models["enabled"]]
        with self._lock:
            for name in self._predictors.names():
                manifest, _ = self._predictors.get(name)
                out.append({"model_id": name, "kind": "registered", "target_type": manifest.target_type.value,
                            "status": "allowlisted", "version": manifest.version, "artifact_sha256": manifest.artifact_sha256,
                            "trained_data_through": iso(manifest.trained_data_through), "validated_at": iso(manifest.validated_at),
                            "validation_metric": manifest.validation_metric, "validation_score": manifest.validation_score})
            out.extend({"model_id": name, "kind": "adapter", "target_type": _ADAPTER_TARGETS[name],
                        "status": "bound"} for name in self._adapters.names())
        return out

    # ------------------------------------------------------------------ calibration artifacts
    def add_calibration(self, tenant_id: str, record: dict[str, Any]) -> dict[str, Any]:
        """Store a new candidate.  Identical content returns the existing artifact; nothing is overwritten."""
        content = {k: v for k, v in record.items() if k not in ("created_at",)}
        artifact_id = f"cal-{digest([tenant_id, content])[:24]}"
        key = f"{tenant_id}/{artifact_id}"
        with self._lock:
            if self._calibrations.contains(key):
                return self._calibrations.get(key)
            if len(self._calibrations) >= self.settings.limits["max_calibration_artifacts"]:
                raise ModelArtifactError("The calibration registry is full")
            series = [r for r in map(self._calibrations.get, self._calibrations.names())
                      if (r["tenant_id"], r["target_id"], r["model_id"]) == (tenant_id, record["target_id"], record["model_id"])]
            stored = {**record, "artifact_id": artifact_id, "tenant_id": tenant_id, "version": len(series) + 1,
                      "status": "candidate", "approved_by": None, "content_digest": digest(content)}
            self._calibrations.register(key, stored)
            return stored

    def restore_calibration(self, record: Mapping[str, Any]) -> None:
        with self._lock:
            self._calibrations.register(f"{record['tenant_id']}/{record['artifact_id']}", dict(record), replace=True)

    def calibration(self, tenant_id: str, artifact_id: str) -> dict[str, Any]:
        key = f"{tenant_id}/{identifier(artifact_id, 'calibration_id')}"
        with self._lock:
            if not self._calibrations.contains(key):
                raise ModelArtifactError("Unknown calibration artifact")
            return self._calibrations.get(key)

    def approve_calibration(self, tenant_id: str, artifact_id: str, approver: str) -> dict[str, Any]:
        record = self.calibration(tenant_id, artifact_id)
        with self._lock:
            if record["status"] != "approved":
                record = {**record, "status": "approved", "approved_by": identifier(approver, "approver")}
                self._calibrations.register(f"{tenant_id}/{artifact_id}", record, replace=True)
            return record


# ---------------------------------------------------------------------------- specialist adapters
_PLAN_KEYS = ("plan",)
_PLAN_OPTIONAL = ("family", "plan_id", "agents", "resources", "safety_margins", "system_load", "task_history")


def plan_success_output(predictor: Any, payload: Any, max_tasks: int) -> ModelOutput:
    """Planning's predictor, in its own mode (collect, shadow or advisory), presented as a Prediction result."""
    item = fields(payload, _PLAN_KEYS, _PLAN_OPTIONAL, name="data")
    plan = sequence(item["plan"], "data.plan", max_tasks, 1)
    result = predictor.predict_plan(plan, **{k: item[k] for k in _PLAN_OPTIONAL if k in item})
    if not result or "success_probability" not in result:
        detail = {"collect": "Planning's predictor is collecting data only"}.get(result.get("mode") if result else None,
                  "Planning's predictor is disabled, unavailable or failed; planning behaviour is unchanged")
        return ModelOutput("plan_outcome", abstention=Abstention(AbstentionReason.MODEL_UNAVAILABLE, detail))
    advice = result.get("advice", {})
    warnings = []
    if result.get("mode") == "shadow":
        warnings.append("shadow mode: for comparison only, not for decisions")
    if result.get("promotion") != "approved":
        warnings.append("the model is not promoted; its probabilities are provisional")
    if not result.get("reliable", False):
        warnings.append("high ensemble disagreement or out-of-distribution features")
    success = float(result["success_probability"])
    forecast = {"step": 1, "point": success, "probabilities": {"success": success, "failure": 1.0 - success},
                "other_probabilities": {k: result.get(k) for k in ("replan_probability", "resource_risk_probability", "deadline_miss_probability")},
                "duration_seconds": result.get("duration"), "risk_tier": result.get("risk_tier"),
                "recommendation": advice.get("recommendation")}
    return ModelOutput("plan_outcome", [forecast], assumptions=["Plan features and labels as defined by Planning's feature schema."],
                       warnings=warnings, model_version=str(result.get("model_version")), artifact_sha256=result.get("model_sha256"),
                       limited=bool(warnings), diagnostics={"owner": "planning", "mode": result.get("mode"), "plan_id": result.get("plan_id")})


def financial_output(service: Any, target_id: str, payload: Any, as_of: float, horizon_steps: int,
                     step_seconds: float, method: str, seasonal_period: Any, model_name: Any) -> ModelOutput:
    """Financial's forecaster on Financial's own observation types; values stay exact decimals."""
    from datetime import datetime, timezone

    from ..financial.financial_types import FinancialDataSource, MarketObservation

    item = fields(payload, ("instrument_id", "field_name", "observations"), ("currency", "unit"), name="data")
    observations = []
    for row in sequence(item["observations"], "data.observations", service.max_history_points, 1):
        entry = fields(row, ("observed_at", "value", "retrieved_at", "source_id"), ("revision",), name="observation")
        if not isinstance(entry["value"], str):
            raise PredictionValidationError("Financial values must be decimal strings", context={"field": "observation.value"})
        source = FinancialDataSource(entry["source_id"], entry["retrieved_at"], revision=entry.get("revision"))
        observations.append(MarketObservation(item["instrument_id"], item["field_name"], entry["value"], entry["observed_at"],
                                              source, item.get("currency"), item.get("unit")))
    result = service.forecast(observations, as_of=datetime.fromtimestamp(as_of, tz=timezone.utc), horizon_steps=horizon_steps,
                              method=method, seasonal_period=seasonal_period, model_name=model_name)
    origin = result.last_observation_at.timestamp()
    forecasts = [{"step": k + 1, "time": iso(origin + (k + 1) * step_seconds), "point": float(v), "exact": str(v)}
                 for k, v in enumerate(result.values)]
    if any(not math.isfinite(f["point"]) for f in forecasts):
        raise PredictionValidationError("Financial forecast values are out of numerical range")
    return ModelOutput("point", forecasts, assumptions=[result.interpretation],
                       warnings=["Financial's forecaster gives point values only; no interval is claimed",
                                 "forecast times assume one observation per declared step"],
                       model_version=result.model_version or "financial-" + result.method.value,
                       artifact_sha256=result.model_artifact_sha256, limited=True,
                       diagnostics={"owner": "financial", "target_id": text(target_id, "target_id", 128),
                                    "source_ids": list(result.source_ids), "origin": iso(origin),
                                    "currency": None if result.currency is None else str(result.currency), "unit": result.unit})


def simulation_output(agent: Any, payload: Any, parameters: Any, as_of: float, horizon_steps: int,
                      step_seconds: float, coverage: float, max_dim: int, max_staleness: float, skew: float) -> ModelOutput:
    """Monte Carlo rollouts of a model the host registered with the Simulation Agent.

    The call goes through ``agent.execute`` so Simulation's own governance and limits apply.  The result
    describes that model under the supplied actions; it is not a forecast of the world.
    """
    item = fields(payload, ("state", "observed_at", "actions"), ("parameters",), name="data")
    options = fields(parameters, ("simulation_model_id",), ("samples", "seed"), name="model.parameters")
    model_id = identifier(options["simulation_model_id"], "model.parameters.simulation_model_id")
    samples = integer(options.get("samples", 200), "model.parameters.samples", 20, 5000)
    seed = integer(options.get("seed", 0), "model.parameters.seed", 0, 2 ** 31 - 1)
    initial = vector(item["state"], None, "data.state", maximum=max_dim)
    actions = sequence(item["actions"], "data.actions", horizon_steps, horizon_steps)
    origin = timestamp(item["observed_at"], "observed_at")
    if origin > as_of + skew:
        raise PredictionValidationError("The state was observed after the data cutoff", context={"field": "observed_at"})

    def abstain(reason: AbstentionReason, detail: str) -> ModelOutput:
        return ModelOutput("scenario_trajectory", abstention=Abstention(reason, detail))

    if as_of - origin > max_staleness:
        return abstain(AbstentionReason.STALE_DATA, "the state is too old")
    response = agent.execute({
        "operation": "monte_carlo", "model_id": model_id,
        "simulation": {"initial_state": [float(v) for v in initial], "actions": list(actions), "seed": seed,
                       "time_step": step_seconds, "mode": "stochastic", "parameters": item.get("parameters") or {}},
        "options": {"sample_count": samples, "seed": seed, "concurrency": 1},
    })
    results = response.get("results") if isinstance(response, Mapping) else None
    if not results:
        return abstain(AbstentionReason.MODEL_UNAVAILABLE, "the Simulation Agent refused or failed the request")
    paths = []
    for result in results:
        steps = result["trajectory"]["steps"]
        if len(steps) == horizon_steps + 1:  # a rollout that terminated early has no value for later steps
            paths.append([np.atleast_1d(np.asarray(step["state"], dtype=float)) for step in steps[1:]])
    if len(paths) < 20 or any(row.shape != initial.shape for path in paths for row in path):
        return abstain(AbstentionReason.INSUFFICIENT_SUPPORT, f"only {len(paths)} rollouts covered the whole horizon")
    cloud = np.asarray(paths)  # (samples, steps, state)
    if not np.all(np.isfinite(cloud)):
        raise PredictionValidationError("Simulation returned non-finite states")
    forecasts = []
    for k in range(horizon_steps):
        states = cloud[:, k, :]
        moment = origin + (k + 1) * step_seconds
        forecasts.append({"step": k + 1, "time": iso(moment), "time_epoch": moment, "mean": finite_list(states.mean(axis=0)),
                          "intervals": np.quantile(states, [0.5 - coverage / 2.0, 0.5 + coverage / 2.0], axis=0).T.tolist()})
    warnings = ["scenario-conditioned: describes the simulation model under the supplied actions, not the real world"]
    if len(paths) < len(results) or response.get("failures"):
        warnings.append("some rollouts failed or terminated early and were left out")
    return ModelOutput("scenario_trajectory", forecasts, ["The registered simulation model and actions hold."], warnings,
                       model_version=str(results[0].get("model_version")), limited=True,
                       diagnostics={"owner": "simulation", "simulation_model_id": model_id, "rollouts": len(paths),
                                    "batch_id": response.get("batch_id"), "origin": iso(origin)})


def check_predictor_categorical(raw: Any) -> tuple[str, list[float]]:
    if isinstance(raw, Mapping) and set(raw) in ({"probabilities"}, {"logits"}):
        kind, values = next(iter(raw.items()))
        if isinstance(values, (list, tuple)):
            return kind, list(values)
    raise ModelArtifactError("The predictor must return exactly one of 'probabilities' or 'logits'")


__all__ = [
    "ADAPTERS", "PredictionRegistry", "RegisteredPredictor", "check_predictor_categorical", "financial_output",
    "plan_success_output", "simulation_output",
]

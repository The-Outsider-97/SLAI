"""Say which parts of a simulation answer were stated, assumed, calculated or estimated.

* **stated**: supplied by the caller in the request.
* **assumed**: something the run depended on that the caller did not supply: a library default, a value the engine
  generated (the seed), a horizon taken from the number of actions, or a constant built into the model.
* **calculated**: the deterministic consequence of the stated and assumed inputs under the model's transition function.
  For a stochastic run it is one realisation for that seed, not an expectation.
* **estimated**: a statistic computed from several sampled runs or from sampled model outputs (Monte Carlo summaries,
  convergence, sensitivity indices). It carries sampling error, reported next to it where the result has it.

The classification is derived from the request mapping and the result object; nothing here runs a model or changes a result.
A request passed as an object (not a mapping) cannot show whether a field was written out, so a field equal to the library
default is reported as assumed, with that caveat.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional

from .engine.rollout_engine import CounterfactualRollout
from .simulation_types import (
    MonteCarloResult,
    ScenarioBatchResult,
    SensitivityEstimate,
    SimulationRequest,
    SimulationResult,
)

SCHEMA = "simulation_agent.information_states.v1"
_REQUEST_FIELDS = ("initial_state", "actions", "parameters", "interventions", "seed", "mode", "time_step",
                   "horizon_steps", "horizon_time", "timeout_seconds")
_REQUIRED = {"initial_state", "actions"}
_IDENTITY_KEYS = frozenset({"model_id", "version", "stochastic", "thread_safe", "model_type", "metadata"})
_DISCRETISATION = ("Calculated values are exact consequences of the model's discrete transition under the inputs listed; how far they are "
                   "from any underlying continuous system (time-step error, model form error) is not quantified here.")


def _defaults() -> Mapping[str, Any]:
    defaults: dict[str, Any] = {}
    for item in dataclasses.fields(SimulationRequest):
        if item.name not in _REQUEST_FIELDS:
            continue
        if item.default is not dataclasses.MISSING:
            defaults[item.name] = item.default
        elif item.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            defaults[item.name] = item.default_factory()  # type: ignore[misc]
    return defaults


def _shown(value: Any) -> Any:
    """A scalar is shown as is; a container is described by its size so large payloads are not copied."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return value.value if hasattr(value, "value") else value
    if hasattr(value, "value") and not isinstance(value, (list, tuple, dict)):
        return getattr(value, "value")
    if isinstance(value, Mapping):
        return {"keys": len(value)}
    try:
        return {"items": len(value)}
    except TypeError:
        return {"type": type(value).__name__}


def _request_payload(raw: Optional[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    if raw is None:
        return None
    nested = raw.get("simulation", raw.get("request"))
    if isinstance(nested, Mapping):
        return nested
    if isinstance(nested, SimulationRequest):
        return None
    return raw


def _input_states(request: Any, outcome: Any, raw: Optional[Mapping[str, Any]], model: Any) -> tuple[list, list]:
    stated: list[dict[str, Any]] = []
    assumed: list[dict[str, Any]] = []
    simulation: Optional[SimulationRequest] = getattr(request, "simulation", None)
    if simulation is not None:
        written = _request_payload(raw)
        defaults = _defaults()
        for name in _REQUEST_FIELDS:
            value = getattr(simulation, name)
            if written is not None:
                explicit = written.get(name) is not None
                basis = "library default"
            else:
                explicit = name in _REQUIRED or name not in defaults or value != defaults[name]
                basis = "library default (an explicit identical value cannot be told apart in a request object)"
            if explicit:
                stated.append({"field": name, "value": _shown(value)})
            elif name == "seed":
                continue  # reported below with the seed the engine actually used
            elif name in {"horizon_steps", "horizon_time"}:
                continue  # reported below as one derived horizon
            elif name == "timeout_seconds":
                continue  # no budget is not an assumption about the model
            else:
                assumed.append({"field": name, "value": _shown(value), "basis": basis})
        horizon_given = any(item["field"] in {"horizon_steps", "horizon_time"} for item in stated)
        if not horizon_given:
            assumed.append({"field": "horizon", "value": {"steps": len(simulation.actions)},
                            "basis": "the run lasts as many steps as there are actions supplied"})
        used_seed = None
        if isinstance(outcome, SimulationResult):
            used_seed = outcome.seed
        elif isinstance(outcome, MonteCarloResult):
            used_seed = outcome.root_seed
        if used_seed is not None and not any(item["field"] == "seed" for item in stated):
            assumed.append({"field": "seed", "value": used_seed,
                            "basis": "generated by the engine; pass it back as the request seed to reproduce the run"})
    overrides = getattr(request, "parameter_overrides", None)
    if overrides:
        stated.append({"field": "parameter_overrides", "value": _shown(overrides)})
    if getattr(request, "interventions", None):
        stated.append({"field": "interventions", "value": _shown(request.interventions)})
    for scenario_field in ("scenario", "scenarios"):
        if getattr(request, scenario_field, None):
            stated.append({"field": scenario_field, "value": _shown(getattr(request, scenario_field)) if scenario_field == "scenarios" else "given"})
    if getattr(request, "model_id", None) or getattr(request, "model", None) is not None:
        stated.append({"field": "model", "value": getattr(request, "model_id", None) or getattr(model, "model_id", type(request.model).__name__)})
    if model is not None:
        try:
            built_in = dict(model.snapshot())
        except Exception:  # a model whose snapshot fails simply contributes nothing
            built_in = {}
        for key, value in built_in.items():
            if key in _IDENTITY_KEYS:
                continue  # which model ran is stated above; only constants the model carries are assumptions
            assumed.append({"field": f"model.{key}", "value": _shown(value), "basis": f"built into model {getattr(model, 'model_id', '?')} v{getattr(model, 'version', '?')}"})
    return stated, assumed


def _result_states(result: SimulationResult, label: str = "") -> tuple[list, list]:
    prefix = f"{label}." if label else ""
    stochastic = not result.runtime.deterministic
    calculated = [{
        "path": prefix + "trajectory", "also": [prefix + "terminal_state", prefix + "termination_reason"],
        "basis": f"model {result.model_id} v{result.model_version}, " + (f"one stochastic realisation for seed {result.seed}, not an expectation"
                                                                          if stochastic else "deterministic transition"),
    }]
    estimated = []
    for path, content in (("distributions", result.distributions), ("uncertainty", result.uncertainty), ("sensitivity", result.sensitivity)):
        if content:
            estimated.append({"path": prefix + path, "basis": "statistics over sampled values attached to this result"})
    return calculated, estimated


def describe_information_states(request: Any, outcome: Any, *, raw_request: Optional[Mapping[str, Any]] = None, model: Any = None) -> dict[str, Any]:
    stated, assumed = _input_states(request, outcome, raw_request, model)
    calculated: list[dict[str, Any]] = []
    estimated: list[dict[str, Any]] = []
    caveats = [_DISCRETISATION]

    if isinstance(outcome, SimulationResult):
        calculated, estimated = _result_states(outcome)
    elif isinstance(outcome, MonteCarloResult):
        calculated.append({"path": "results", "basis": f"{len(outcome.results)} individual runs, each one realisation for its own seed"})
        for name, summary in outcome.summaries.items():
            estimated.append({"path": f"summaries.{name}", "sample_count": summary.count,
                              "uncertainty": "confidence_interval" if summary.confidence_interval is not None else "none reported",
                              "basis": "statistics over the sampled runs"})
        for name, diagnostics in outcome.convergence.items():
            estimated.append({"path": f"convergence.{name}", "sample_count": diagnostics.sample_count,
                              "standard_error": diagnostics.standard_error, "converged": diagnostics.converged,
                              "basis": "running estimate of the mean and its standard error"})
        if outcome.failures:
            caveats.append(f"{len(outcome.failures)} of {outcome.sample_count} samples failed and are not in the estimates.")
    elif isinstance(outcome, ScenarioBatchResult):
        for scenario_id, result in outcome.results.items():
            done, est = _result_states(result, f"results.{scenario_id}")
            calculated += done
            estimated += est
        caveats.append("Scenarios are separate runs; differences between them are differences between two model outputs, each calculated.")
    elif isinstance(outcome, CounterfactualRollout):
        if outcome.baseline is not None:
            done, est = _result_states(outcome.baseline, "baseline")
            calculated += done
            estimated += est
        done, est = _result_states(outcome.alternate, "alternate")
        calculated += done
        estimated += est
        caveats.append("The counterfactual is the difference between two model runs; it is causal only to the extent the model's transition encodes the intervention.")
    elif isinstance(outcome, SensitivityEstimate):
        estimated.append({"path": "indices", "method": outcome.method, "basis": "computed from sampled model outputs supplied to the method"})
    elif isinstance(outcome, Mapping):
        kind = str(outcome.get("kind", ""))
        if kind in {"distribution", "convergence", "monte_carlo", "branch_frequencies"}:
            estimated.append({"path": kind, "basis": "statistics over the supplied samples"})
        elif kind == "trajectory_divergence":
            calculated.append({"path": "divergence", "basis": "distance between the two supplied trajectories"})
        elif "terminal_state" in outcome or "trajectory" in outcome:
            calculated.append({"path": "trajectory", "basis": "single model transition or rollout"})

    return {
        "schema": SCHEMA,
        "operation": getattr(getattr(request, "operation", None), "value", None),
        "inputs": {"stated": stated, "assumed": assumed},
        "outputs": {"calculated": calculated, "estimated": estimated},
        "caveats": caveats,
    }


__all__ = ["describe_information_states", "SCHEMA"]

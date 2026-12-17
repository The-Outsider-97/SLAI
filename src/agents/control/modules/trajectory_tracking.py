"""Reference handling: setpoints, timestamped trajectories and feedforward.

Planning owns route and trajectory *generation*; this module only checks, resamples and converts a
supplied reference.  Units and frame must match the plant exactly.  States are interpolated linearly
at the plant sample period; feedforward solves ``B u_ff[k] = x_r[k+1] - A x_r[k]`` in the least-squares
sense and the reference is rejected when the model mismatch exceeds ``numerics.reference_tolerance``
(finely sampled references from a planner are rarely exact zero-order-hold solutions).
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np

from ..control_types import ControlSettings, ReferenceHorizon, SystemDefinition
from ..utils.control_errors import ControlValidationError
from ..utils.control_helpers import fields, identifier, matrix, number, units, vector
from .state_space_controller import steady_state_target

_EQUILIBRIUM_TOLERANCE = 1e-6


class ReferenceUnavailable(Exception):
    """An expected outcome (infeasible or expired reference), converted to a proposal status."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def setpoint(spec: Any, system: SystemDefinition, horizon: int, *, model_based: bool) -> ReferenceHorizon:
    fields(spec, (), ("state", "output", "units"), "reference")
    if ("state" in spec) == ("output" in spec):
        raise ControlValidationError("A setpoint names exactly one of state or output", context={"field": "reference"})
    kind = "state" if "state" in spec else "output"
    size = system.n if kind == "state" else system.p
    expected = system.state_units if kind == "state" else system.output_units
    if "units" in spec and units(spec["units"], size, "reference.units") != expected:
        raise ControlValidationError("Reference units do not match the plant", context={"field": "reference.units"})
    target = vector(spec[kind], size, f"reference.{kind}")
    output = target if kind == "output" else system.C @ target
    if not model_based:
        return ReferenceHorizon(None, None, output)
    H = np.eye(system.n) if kind == "state" else system.C
    equilibrium = steady_state_target(system.A, system.B, H, target, _EQUILIBRIUM_TOLERANCE)
    if equilibrium is None:
        raise ReferenceUnavailable("reference_has_no_equilibrium")
    x_s, u_s = equilibrium
    return ReferenceHorizon(np.tile(x_s, (horizon + 1, 1)), np.tile(u_s, (horizon, 1)), output)


def trajectory(spec: Any, system: SystemDefinition, time: float, horizon: int, settings: ControlSettings,
               *, model_based: bool) -> ReferenceHorizon:
    """Resample a trajectory from ``time`` over ``horizon`` steps; the final value is held beyond its end."""
    fields(spec, ("times", "units", "frame"), ("states", "outputs", "inputs"), "trajectory")
    if ("states" in spec) == ("outputs" in spec):
        raise ControlValidationError("A trajectory carries exactly one of states or outputs", context={"field": "trajectory"})
    kind = "states" if "states" in spec else "outputs"
    if model_based and kind != "states":
        raise ControlValidationError("Model-based tracking needs a state trajectory", context={"field": "trajectory.states"})
    size = system.n if kind == "states" else system.p
    expected = system.state_units if kind == "states" else system.output_units
    if units(spec["units"], size, "trajectory.units") != expected:
        raise ControlValidationError("Trajectory units do not match the plant", context={"field": "trajectory.units"})
    if identifier(spec["frame"], "trajectory.frame") != system.frame:
        raise ControlValidationError("Trajectory frame does not match the plant", context={"field": "trajectory.frame"})
    limit = settings.limits["max_trajectory_points"]
    raw_times = spec["times"]
    if not isinstance(raw_times, (list, tuple)) or not 2 <= len(raw_times) <= limit:
        raise ControlValidationError("Trajectory needs between two and the maximum number of points", context={"field": "trajectory.times"})
    times = np.asarray([number(t, "trajectory.times") for t in raw_times])
    if np.any(np.diff(times) <= 0):
        raise ControlValidationError("Trajectory times must strictly increase", context={"field": "trajectory.times"})
    values = matrix(spec[kind], times.size, size, f"trajectory.{kind}", max_size=max(limit, size))
    Ts = system.sample_period
    if time < times[0] - 1e-9 or time > times[-1] + 1e-9:
        raise ReferenceUnavailable("reference_expired_or_not_started")
    sample = time + Ts * np.arange(horizon + 1)
    resampled = np.column_stack([np.interp(sample, times, values[:, i]) for i in range(size)])
    held = bool(sample[-1] > times[-1] + 1e-9)
    if not model_based:
        return ReferenceHorizon(None, None, resampled[0] if kind == "outputs" else system.C @ resampled[0], False, {"held_beyond_end": held})

    delta = (resampled[1:] - resampled[:-1] @ system.A.T).T               # (n, H)
    if "inputs" in spec:
        planned = matrix(spec["inputs"], times.size, system.m, "trajectory.inputs", max_size=max(limit, system.m))
        feedforward = np.column_stack([np.interp(sample[:-1], times, planned[:, i]) for i in range(system.m)])
    else:
        feedforward = np.linalg.lstsq(system.B, delta, rcond=None)[0].T
    mismatch = float(np.max(np.abs(system.B @ feedforward.T - delta))) if horizon else 0.0
    if mismatch > settings.numerics["reference_tolerance"] * (1.0 + float(np.max(np.abs(resampled)))):
        raise ReferenceUnavailable("reference_not_dynamically_feasible")
    lower, upper = system.constraints.input_lower, system.constraints.input_upper
    if np.any(feedforward < lower - 1e-9) or np.any(feedforward > upper + 1e-9):
        raise ReferenceUnavailable("reference_needs_inadmissible_input")
    return ReferenceHorizon(resampled, feedforward, system.C @ resampled[0], False,
                            {"held_beyond_end": held, "feedforward_residual": mismatch})


def reference_from_forecast(response: Any, *, origin_time: float, initial: Sequence[float], units: Sequence[str],
                            frame: str, kind: str = "outputs", accept_limited: bool = False) -> dict[str, Any]:
    """Turn a Prediction ``get_prediction`` response into a timestamped ``reference`` for trajectory tracking.

    Call this before the control loop: neither this nor the loop contacts Prediction.  ``origin_time`` is the
    control-clock reading at the forecast origin and ``initial`` the measured value then.  Control still
    checks units, frame, time validity, dynamic feasibility and its own envelope.
    """
    result = response.get("prediction") if isinstance(response, Mapping) else None
    if not isinstance(result, Mapping):
        raise ControlValidationError("Expected a get_prediction response", context={"field": "forecast"})
    if response.get("usable") is not True:
        raise ReferenceUnavailable("forecast_not_usable")
    column = {"state_distribution": "mean", "point_intervals": "point", "point": "point"}.get(result.get("result_kind"))
    if column is None:  # probabilities, survival and what-if scenarios are not values to track
        raise ReferenceUnavailable("forecast_is_not_a_value_trajectory")
    if result.get("status") != "issued" and not (accept_limited and result.get("status") == "limited"):
        raise ReferenceUnavailable("forecast_status_not_accepted")
    if kind not in ("states", "outputs"):
        raise ControlValidationError("kind must be states or outputs", context={"field": "kind"})
    size = len(units)
    if column == "point" and (size != 1 or result["target"].get("unit") != units[0]):
        raise ControlValidationError("Forecast unit does not match the reference", context={"field": "units"})
    start = number(origin_time, "origin_time")
    times, rows = [start], [vector(list(initial), size, "initial").tolist()]
    origin = datetime.fromisoformat(result["forecast_origin"])
    for step in result["forecasts"]:
        value = step[column] if column == "mean" else [step[column]]
        rows.append(vector(value, size, "forecast").tolist())
        times.append(start + (datetime.fromisoformat(step["time"]) - origin).total_seconds())
    if len(times) < 2:
        raise ReferenceUnavailable("forecast_has_no_steps")
    return {"trajectory": {"times": times, "units": list(units), "frame": identifier(frame, "frame"), kind: rows}}


def build_reference(spec: Any, system: SystemDefinition, time: float, horizon: int, settings: ControlSettings,
                    *, model_based: bool) -> ReferenceHorizon:
    if not isinstance(spec, dict):
        raise ControlValidationError("reference must be an object", context={"field": "reference"})
    if "trajectory" in spec:
        fields(spec, ("trajectory",), name="reference")
        return trajectory(spec["trajectory"], system, time, horizon, settings, model_based=model_based)
    return setpoint(spec, system, horizon, model_based=model_based)


__all__ = ["ReferenceUnavailable", "build_reference", "reference_from_forecast", "setpoint", "trajectory"]

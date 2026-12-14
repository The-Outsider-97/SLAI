"""Discrete PI/PID with derivative-on-measurement filtering and anti-windup, plus simulated relay tuning.

For each loop, with ``e = r - y`` and actual sample time ``dt``::

    D[k] = tau/(tau+dt) * D[k-1] - kd/(tau+dt) * (y[k] - y[k-1])      (derivative on measurement)
    v    = bias + kp*e + I[k] + D[k]
    u    = v limited to the magnitude and slew-rate window
    I[k+1] = I[k] + ki*dt*e + min(1, dt/Tt) * (u - v)                 (back-calculation)

Anti-windup follows Astrom & Rundqwist (1989); ``conditional`` instead freezes the integrator while it
would push further into saturation.  Saturation here is part of the declared control law and is always
reported; it is not a silent repair of a solver result.  Relay tuning (Astrom & Hagglund, 1984) is run
**only on a model** -- this module never excites equipment.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..control_types import ControllerOutput, ProposalStatus, SystemDefinition
from ..utils.control_errors import ControlModelError, ControlValidationError
from ..utils.control_helpers import fields, integer, number, one_of, vector

_ANTI_WINDUP = ("back_calculation", "conditional", "none")


@dataclass(frozen=True)
class PIDLoop:
    input: int
    output: int
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    derivative_filter: float = 0.0
    anti_windup: str = "back_calculation"
    tracking_time: float | None = None

    def tracking_constant(self, dt: float) -> float:
        if self.tracking_time is not None:
            return self.tracking_time
        if self.kp == 0.0 or self.ki == 0.0:
            return dt
        ti = abs(self.kp / self.ki)
        td = abs(self.kd / self.kp)
        return math.sqrt(ti * td) if td > 0 else ti


class PIDController:
    kind = "pid"
    needs_state_estimate = False

    def __init__(self, system: SystemDefinition, params: Any, *_: Any, **__: Any) -> None:
        spec = fields(params, ("loops",), ("bias",), "controller")
        loops = spec["loops"]
        if not isinstance(loops, (list, tuple)) or not 1 <= len(loops) <= system.m:
            raise ControlValidationError("loops must define between one and one-per-input SISO loops", context={"field": "loops"})
        parsed: list[PIDLoop] = []
        for raw in loops:
            item = fields(raw, ("input", "output", "kp"), ("ki", "kd", "derivative_filter", "anti_windup", "tracking_time"), "loop")
            parsed.append(PIDLoop(
                input=integer(item["input"], "loop.input", 0, system.m - 1),
                output=integer(item["output"], "loop.output", 0, system.p - 1),
                kp=number(item["kp"], "loop.kp"), ki=number(item.get("ki", 0.0), "loop.ki"), kd=number(item.get("kd", 0.0), "loop.kd"),
                derivative_filter=number(item.get("derivative_filter", 0.0), "loop.derivative_filter", 0.0),
                anti_windup=one_of(item.get("anti_windup", "back_calculation"), _ANTI_WINDUP, "loop.anti_windup"),
                tracking_time=None if item.get("tracking_time") is None else number(item["tracking_time"], "loop.tracking_time", 1e-9),
            ))
        if len({loop.input for loop in parsed}) != len(parsed):
            raise ControlModelError("Each input may be driven by only one PID loop")
        self.loops = tuple(parsed)
        self.bias = np.zeros(system.m) if spec.get("bias") is None else vector(spec["bias"], system.m, "bias")
        self.tolerance = 1e-9

    def initial_state(self, bumpless_input: np.ndarray | None = None) -> dict[str, Any]:
        size = len(self.loops)
        return {
            "integral": [0.0] * size, "derivative": [0.0] * size, "previous_y": [None] * size, "last_output": None,
            "bumpless": None if bumpless_input is None else [float(v) for v in bumpless_input],
        }

    def evidence(self) -> dict[str, Any]:
        return {"controller": self.kind, "loops": len(self.loops), "stability_claim": "none (tune and verify by rollout)"}

    def compute(self, state: Mapping[str, Any], context: Any) -> ControllerOutput:
        dt = context.dt
        y, previous = context.measurement, context.previous_input
        reference = context.reference.output
        if reference is None:
            raise ControlValidationError("PID requires an output reference", context={"field": "reference"})
        if any(math.isnan(y[loop.output]) or math.isnan(reference[loop.output]) for loop in self.loops):
            return ControllerOutput(ProposalStatus.BLOCKED, None, dict(state), reasons=("measurement_missing",))
        lower, upper = context.envelope.input_window(previous, dt)
        if np.any(lower > upper):
            return ControllerOutput(ProposalStatus.INFEASIBLE, None, dict(state), reasons=("input_window_empty",))

        u = np.clip(self.bias, lower, upper)
        integral, derivative = list(state["integral"]), list(state["derivative"])
        previous_y = list(state["previous_y"])
        terms: list[dict[str, float]] = []
        saturated = False
        for index, loop in enumerate(self.loops):
            i, value = loop.input, float(y[loop.output])
            error = float(reference[loop.output]) - value
            d = 0.0
            if loop.kd != 0.0 and previous_y[index] is not None:
                denominator = loop.derivative_filter + dt
                d = loop.derivative_filter / denominator * derivative[index] - loop.kd / denominator * (value - previous_y[index])
            accumulated = integral[index]
            p = loop.kp * error
            if state.get("bumpless") is not None:
                accumulated = state["bumpless"][i] - self.bias[i] - p - d
            elif loop.ki != 0.0 and state.get("last_output") is not None and previous is not None:
                # external tracking: follow what was actually applied if it differs from what was proposed
                mismatch = float(previous[i]) - state["last_output"][i]
                if abs(mismatch) > self.tolerance:
                    accumulated += mismatch
            v = self.bias[i] + p + accumulated + d
            limited = min(max(v, lower[i]), upper[i])
            clipped = limited != v
            saturated = saturated or clipped
            increment = loop.ki * dt * error
            if loop.ki != 0.0:
                if loop.anti_windup == "back_calculation":
                    accumulated += increment + min(1.0, dt / loop.tracking_constant(dt)) * (limited - v)
                elif loop.anti_windup == "conditional":
                    accumulated += 0.0 if clipped and (v - limited) * increment > 0 else increment
                else:
                    accumulated += increment
            integral[index], derivative[index], previous_y[index] = accumulated, d, value
            u[i] = limited
            terms.append({"p": p, "d": d, "unsaturated": v, "error": error})
        if not np.all(np.isfinite(u)) or not all(math.isfinite(x) for x in integral):
            return ControllerOutput(ProposalStatus.REJECTED, None, dict(state), reasons=("non_finite_controller_state",))
        new_state = {"integral": integral, "derivative": derivative, "previous_y": previous_y,
                     "last_output": [float(x) for x in u], "bumpless": None}
        return ControllerOutput(ProposalStatus.PROPOSED, u, new_state, saturated=saturated, evidence={"terms": terms})


def relay_tune(system: SystemDefinition, *, input_index: int, output_index: int, amplitude: float,
               steps: int, phase_margin_deg: float = 60.0, hysteresis: float = 0.0) -> dict[str, Any]:
    """Simulated relay experiment and phase-margin PID design on the declared model.

    Returns candidate gains.  The describing-function estimate ``Ku = 4d / (pi*a)`` is approximate, so
    candidates must be verified by closed-loop rollout before use.
    """
    d = number(amplitude, "amplitude", 1e-12)
    total = integer(steps, "steps", 20, 200_000)
    margin = math.radians(number(phase_margin_deg, "phase_margin_deg", 5.0, 85.0))
    band = number(hysteresis, "hysteresis", 0.0)
    b = system.B[:, integer(input_index, "input_index", 0, system.m - 1)]
    c = system.C[integer(output_index, "output_index", 0, system.p - 1), :]
    x = np.zeros(system.n)
    command = d
    outputs: list[float] = []
    switches: list[int] = []
    for k in range(total):
        y = float(c @ x)
        if command > 0 and y > band:
            command = -d
            switches.append(k)
        elif command < 0 and y < -band:
            command = d
            switches.append(k)
        outputs.append(y)
        x = system.A @ x + b * command
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1e9:
            return {"status": "failed", "reason": "relay_response_diverged"}
    if len(switches) < 8:
        return {"status": "failed", "reason": "no_sustained_oscillation"}
    last = switches[-7:]
    periods = [(last[i + 2] - last[i]) * system.sample_period for i in range(0, 5, 2)]
    period = float(np.mean(periods))
    if period <= 0 or (max(periods) - min(periods)) > 0.2 * period:
        return {"status": "failed", "reason": "oscillation_not_steady"}
    window = outputs[last[0]:last[-1] + 1]
    a = (max(window) - min(window)) / 2.0
    if a <= band or a <= 0:
        return {"status": "failed", "reason": "oscillation_amplitude_too_small"}
    ultimate_gain = 4.0 * d / (math.pi * math.sqrt(a * a - band * band))
    omega = 2.0 * math.pi / period
    kp = ultimate_gain * math.cos(margin)
    alpha = 4.0                                   # Ti = alpha * Td
    tangent = math.tan(margin)
    td = (tangent + math.sqrt(4.0 / alpha + tangent * tangent)) / (2.0 * omega)
    ti = alpha * td
    return {"status": "candidate", "ultimate_gain": ultimate_gain, "ultimate_period": period,
            "gains": {"kp": kp, "ki": kp / ti, "kd": kp * td}, "phase_margin_deg": phase_margin_deg,
            "verification": "required: closed-loop rollout on the model before any use"}


__all__ = ["PIDController", "PIDLoop", "relay_tune"]

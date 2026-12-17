"""Performance metrics and aggregation of stability evidence.

Metrics describe one recorded run; they are not proofs.  Stability evidence is a linear analysis of the
declared model (saturation, filtering of the reference and model error excluded) and says so.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .control_types import SystemDefinition


def settling_time(error: np.ndarray, band: float, dwell: int, sample_period: float) -> float | None:
    """First time after which ``|error| <= band`` holds to the end, for at least ``dwell`` samples."""
    outside = np.flatnonzero(np.abs(error) > band)
    start = 0 if outside.size == 0 else int(outside[-1]) + 1
    return start * sample_period if error.size - start >= max(1, dwell) else None


def response_metrics(outputs: np.ndarray, references: np.ndarray, inputs: np.ndarray, sample_period: float, *,
                     settling_band: float = 0.02, dwell: int = 10, constant_reference: bool = True) -> dict[str, Any]:
    """``outputs``/``references``: K x p; ``inputs``: K x m."""
    if outputs.shape[0] == 0:
        return {"samples": 0}
    error = references - outputs
    result: dict[str, Any] = {
        "samples": int(outputs.shape[0]),
        "rmse": np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
        "iae": (np.sum(np.abs(error), axis=0) * sample_period).tolist(),
        "max_abs_error": np.max(np.abs(error), axis=0).tolist(),
        "control_effort": (np.sum(inputs ** 2, axis=0) * sample_period).tolist(),
        "input_total_variation": np.sum(np.abs(np.diff(inputs, axis=0)), axis=0).tolist(),
        "peak_input": np.max(np.abs(inputs), axis=0).tolist(),
    }
    if constant_reference:
        overshoot, settling = [], []
        for channel in range(outputs.shape[1]):
            step = references[0, channel] - outputs[0, channel]
            if abs(step) <= 1e-12:
                overshoot.append(None)
                settling.append(None)
                continue
            beyond = (outputs[:, channel] - references[:, channel]) * np.sign(step)
            overshoot.append(float(max(0.0, np.max(beyond)) / abs(step)))
            settling.append(settling_time(error[:, channel], settling_band * abs(step), dwell, sample_period))
        result.update(overshoot_fraction=overshoot, settling_time=settling, settling_band=settling_band, dwell_samples=dwell)
    return result


def run_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts over per-step records produced by the control pipeline."""
    statuses: dict[str, int] = {}
    solver: dict[str, int] = {}
    for record in records:
        statuses[record["status"]] = statuses.get(record["status"], 0) + 1
        if record.get("solver_status"):
            solver[record["solver_status"]] = solver.get(record["solver_status"], 0) + 1
    times = np.asarray([record.get("compute_seconds", 0.0) for record in records], dtype=float)
    nis = [record["nis"] for record in records if record.get("nis") is not None]
    summary: dict[str, Any] = {
        "steps": len(records), "statuses": statuses, "solver_statuses": solver,
        "saturated_steps": sum(bool(r.get("saturated")) for r in records),
        "deadline_misses": sum(bool(r.get("deadline_missed")) for r in records),
        "mean_nis": float(np.mean(nis)) if nis else None,
    }
    if times.size:
        summary["compute_seconds"] = {f"p{q}": float(np.percentile(times, q)) for q in (50, 95, 99)}
    return summary


def pid_closed_loop_radius(system: SystemDefinition, loops: Sequence[Any]) -> float | None:
    """Spectral radius of the unsaturated PID loop on the declared model (``D = 0`` only)."""
    if np.any(system.D):
        return None
    n, count, Ts = system.n, len(loops), system.sample_period
    size = n + 3 * count                                    # x, integral, derivative, previous output
    state_map = np.zeros((size, size))
    input_rows = np.zeros((system.m, size))
    for index, loop in enumerate(loops):
        c = system.C[loop.output]
        denominator = loop.derivative_filter + Ts
        a = loop.derivative_filter / denominator
        b = loop.kd / denominator
        derivative = np.zeros(size)                         # D[k] as a function of the augmented state
        derivative[:n] = -b * c
        derivative[n + count + index] = a
        derivative[n + 2 * count + index] = b
        integrator = n + index
        input_rows[loop.input] = derivative
        input_rows[loop.input, :n] -= loop.kp * c
        input_rows[loop.input, integrator] += 1.0
        state_map[integrator, integrator] = 1.0 if loop.ki != 0.0 else 0.0
        state_map[integrator, :n] = -loop.ki * Ts * c
        state_map[n + count + index] = derivative
        state_map[n + 2 * count + index, :n] = c
    state_map[:n, :n] = system.A
    state_map[:n] += system.B @ input_rows
    return float(np.max(np.abs(np.linalg.eigvals(state_map))))


__all__ = ["pid_closed_loop_radius", "response_metrics", "run_summary", "settling_time"]

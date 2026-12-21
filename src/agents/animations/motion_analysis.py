"""Motion plausibility and discontinuity analysis over sampled world transforms.

This module analyses *sampled* motion. It does not evaluate scenes, interpolate, or decide what motion is acceptable: scene
evaluation stays in SGEO, and every physical bound (maximum speed, acceleration, angular speed) is supplied by the caller with
the request. Nothing here is a built-in notion of "natural" movement.

What is computed, from the 4x4 world transforms of each object at each sample time:

* translation speed, translation acceleration and angular speed, by finite differences on the actual (possibly non-uniform) sample
  times;
* per-object summaries: path length, net displacement, peak speed/acceleration/angular speed and when they occur;
* discontinuity candidates: an interval whose speed is far above the *local* speed around it (a robust median over neighbouring
  intervals), which is how a teleport or a pop in rotation looks in sampled data;
* handedness flips (the sign of the determinant of the linear part changes, i.e. the object was mirrored) and degenerate scale;
* violations of the limits the caller supplied.

Honest limits, repeated in every report: finite differences describe the samples, not the continuous motion between them. A jump
is localised only to the interval between two samples; motion faster than the sampling can resolve may be missed or be reported
as a jump; and a discontinuity that a track declares with step interpolation is marked ``declared_by_track`` instead of being
hidden, because whether it is intended is the caller's decision.
"""
from __future__ import annotations

__version__ = "1.0.0"

import hashlib
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

_LIMIT_KEYS = ("max_speed", "max_acceleration", "max_angular_speed")


class MotionAnalysisError(ValueError):
    """The samples or parameters cannot be analysed (non-increasing times, wrong shapes, bad limits)."""


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise MotionAnalysisError(f"{name} must be a positive finite number")
    return float(value)


def _finding_id(kind: str, object_id: str, start: float, end: float) -> str:
    return "mot-" + hashlib.sha1(f"{kind}|{object_id}|{start!r}|{end!r}".encode()).hexdigest()[:10]


def _local_baseline(values: np.ndarray, radius: int) -> np.ndarray:
    """Median of the neighbouring intervals (the interval itself excluded), per column. Edges use the neighbours that exist."""
    count = values.shape[0]
    baseline = np.zeros_like(values)
    for k in range(count):
        low, high = max(0, k - radius), min(count, k + radius + 1)
        neighbours = np.concatenate([values[low:k], values[k + 1:high]], axis=0)
        baseline[k] = np.median(neighbours, axis=0) if neighbours.shape[0] else 0.0
    return baseline


def analyze_motion(times: Sequence[float], object_ids: Sequence[str], transforms: np.ndarray, *,
                   limits: Mapping[str, Any] | None = None, jump_factor: float = 8.0, jump_floor: float | None = None,
                   neighbourhood: int = 3, declared_steps: Mapping[str, Iterable[str]] | None = None,
                   max_findings: int = 200) -> dict[str, Any]:
    """Analyse ``transforms`` of shape ``(samples, objects, 16)`` (row-major 4x4 world matrices) taken at ``times``."""
    t = np.asarray(times, dtype=float)
    m = np.asarray(transforms, dtype=float)
    if t.ndim != 1 or t.size < 2:
        raise MotionAnalysisError("motion analysis needs at least two sample times")
    if m.shape != (t.size, len(object_ids), 16):
        raise MotionAnalysisError("transforms must have shape (samples, objects, 16)")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(m)):
        raise MotionAnalysisError("sample times and transforms must be finite")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise MotionAnalysisError("sample times must be strictly increasing")
    jump_factor = _positive(jump_factor, "jump_factor")
    if not isinstance(neighbourhood, int) or isinstance(neighbourhood, bool) or not 1 <= neighbourhood <= 50:
        raise MotionAnalysisError("neighbourhood must be an integer between 1 and 50")
    checked_limits: dict[str, float] = {}
    for key, value in (limits or {}).items():
        if key not in _LIMIT_KEYS:
            raise MotionAnalysisError(f"unknown limit {key!r}; supported: {list(_LIMIT_KEYS)}")
        checked_limits[key] = _positive(value, key)
    declared = {str(k): set(v) for k, v in (declared_steps or {}).items()}

    position = m[:, :, [3, 7, 11]]                                           # (T, N, 3)
    linear = m[:, :, [0, 1, 2, 4, 5, 6, 8, 9, 10]].reshape(t.size, len(object_ids), 3, 3)
    scale = np.linalg.norm(linear, axis=2)                                   # column norms (T, N, 3)
    det = np.linalg.det(linear)
    with np.errstate(divide="ignore", invalid="ignore"):
        rotation = np.where(scale[:, :, None, :] > 0, linear / np.where(scale[:, :, None, :] > 0, scale[:, :, None, :], 1.0), np.eye(3))

    step = np.linalg.norm(np.diff(position, axis=0), axis=2)                 # (T-1, N)
    speed = step / dt[:, None]
    velocity = np.diff(position, axis=0) / dt[:, None, None]
    mid_dt = (dt[:-1] + dt[1:]) / 2.0
    acceleration = (np.linalg.norm(np.diff(velocity, axis=0), axis=2) / mid_dt[:, None]) if t.size > 2 else np.zeros((0, len(object_ids)))
    relative = np.einsum("tnji,tnjk->tnik", rotation[:-1], rotation[1:])
    cosine = np.clip((np.trace(relative, axis1=2, axis2=3) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cosine)                                                # radians per interval
    flipped = np.sign(det[:-1]) * np.sign(det[1:]) < 0                       # a mirrored frame has no relative rotation to compare
    angle = np.where(flipped, 0.0, angle)
    angular = angle / dt[:, None]

    extent = float(np.ptp(position.reshape(-1, 3), axis=0).max()) if position.size else 0.0
    floor_speed = jump_floor if jump_floor is not None else max(1e-9, 1e-6 * extent) / float(np.median(dt))
    floor_speed = _positive(floor_speed, "jump_floor")
    floor_angular = max(1e-6, 1e-3) / float(np.median(dt))                   # 1e-3 rad per interval is below any visible pop

    base_speed = _local_baseline(speed, neighbourhood)
    base_angular = _local_baseline(angular, neighbourhood)

    findings: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    def add(kind: str, oid: str, k: int, **extra: Any) -> None:
        finding = {"id": _finding_id(kind, oid, float(t[k]), float(t[k + 1])), "kind": kind, "object_id": oid,
                   "interval": [float(t[k]), float(t[k + 1])], "basis": "finite_difference_of_samples", **extra}
        findings.append(finding)

    for n, oid in enumerate(object_ids):
        peaks = {}
        for name, series, offset in (("speed", speed[:, n], 0), ("angular_speed", angular[:, n], 0), ("acceleration", acceleration[:, n] if acceleration.size else np.zeros(0), 1)):
            if series.size:
                k = int(np.argmax(series))
                peaks[name] = {"value": float(series[k]), "time": float(t[k + offset] if name == "acceleration" else t[k]), "interval_index": k}
        summaries[oid] = {
            "path_length": float(step[:, n].sum()),
            "net_displacement": float(np.linalg.norm(position[-1, n] - position[0, n])),
            "peak": peaks,
            "final_scale": [float(x) for x in scale[-1, n]],
        }
        translation_declared = "translation" in declared.get(oid, set())
        rotation_declared = "rotation_angle" in declared.get(oid, set())
        for k in np.nonzero(speed[:, n] > np.maximum(jump_factor * base_speed[:, n], floor_speed))[0]:
            k = int(k)
            add("position_discontinuity", oid, k, magnitude=float(step[k, n]), speed=float(speed[k, n]), local_speed=float(base_speed[k, n]),
                ratio=(float(speed[k, n] / base_speed[k, n]) if base_speed[k, n] > 0 else None), declared_by_track=translation_declared,
                state="inferred", note="a jump relative to the surrounding samples; its exact time is only known to lie inside the interval")
        for k in np.nonzero(angular[:, n] > np.maximum(jump_factor * base_angular[:, n], floor_angular))[0]:
            k = int(k)
            add("rotation_discontinuity", oid, k, magnitude_rad=float(angle[k, n]), angular_speed=float(angular[k, n]),
                local_angular_speed=float(base_angular[k, n]), declared_by_track=rotation_declared, state="inferred",
                note="relative rotation between samples is far above the local rate; rotations of 180 degrees or more per interval alias")
        sign = np.sign(det[:, n])
        for k in np.nonzero(sign[:-1] * sign[1:] < 0)[0]:
            add("handedness_flip", oid, int(k), state="calculated", note="the determinant of the linear part changed sign: the object was mirrored; no rotation is compared across this interval")
        degenerate = np.nonzero(np.any(scale[:, n] < 1e-9, axis=1))[0]
        if degenerate.size:
            k = int(degenerate[0])
            add("degenerate_scale", oid, min(k, t.size - 2), state="calculated", samples=int(degenerate.size),
                note="an axis has (numerically) zero length; rotations derived from it are not meaningful")
        for key, series, offset, unit in (("max_speed", speed[:, n], 0, "length/s"), ("max_angular_speed", angular[:, n], 0, "rad/s"),
                                          ("max_acceleration", acceleration[:, n] if acceleration.size else np.zeros(0), 1, "length/s^2")):
            limit = checked_limits.get(key)
            if limit is None or not series.size:
                continue
            for k in np.nonzero(series > limit)[0]:
                add("limit_violation", oid, int(k), limit=key, allowed=limit, observed=float(series[k]), unit=unit, state="calculated",
                    note="measured on the sampled series against the limit the request supplied")
    findings.sort(key=lambda f: (f["interval"][0], f["object_id"], f["kind"]))
    total = len(findings)
    return {
        "analysis_version": __version__,
        "sample_count": int(t.size), "object_count": len(object_ids),
        "time_range": [float(t[0]), float(t[-1])], "step_seconds": {"min": float(dt.min()), "max": float(dt.max())},
        "parameters": {"jump_factor": jump_factor, "neighbourhood": neighbourhood, "limits": checked_limits, "jump_floor_speed": floor_speed},
        "objects": summaries,
        "findings": findings[:max_findings], "finding_count": total, "findings_truncated": total > max_findings,
        "limits_of_analysis": [
            "finite differences describe the samples, not the continuous motion between them",
            "a discontinuity is localised only to the interval between two samples",
            "motion faster than the sampling resolves can be missed or appear as a jump; resample more finely to check a finding",
            "declared_by_track marks jumps a step-interpolated track explains; whether they are intended is the caller's decision",
        ],
    }

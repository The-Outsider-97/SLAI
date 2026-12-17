"""Numerical operating envelopes and independent admissibility checks.

The envelope is a box on inputs, input slew rate and state.  It is checked here independently of
whatever control law or solver produced a value.  Nothing is clipped here: a violating value is
reported so the caller can reject it.  Governance and Safety remain the authorisation and policy
authorities; an envelope can only be narrowed by Control, never widened.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from dataclasses import dataclass
from typing import Any

import numpy as np

from .utils.control_errors import ControlModelError
from .utils.control_helpers import bounds_list, digest, fields, frozen, vector

_KEYS = ("input_lower", "input_upper", "input_rate_limit", "state_lower", "state_upper")


@dataclass(frozen=True)
class ConstraintEnvelope:
    input_lower: np.ndarray
    input_upper: np.ndarray
    input_rate_limit: np.ndarray      # units per second; inf = unconstrained
    state_lower: np.ndarray
    state_upper: np.ndarray

    @classmethod
    def from_mapping(cls, spec: Any, n: int, m: int) -> "ConstraintEnvelope":
        spec = {} if spec is None else fields(spec, (), _KEYS, "constraints")

        def bound(key: str, size: int, fill: float) -> np.ndarray:
            raw = spec.get(key)
            return np.full(size, fill) if raw is None else vector(raw, size, key, allow_none_as=fill)

        envelope = cls(
            frozen(bound("input_lower", m, -np.inf)), frozen(bound("input_upper", m, np.inf)),
            frozen(bound("input_rate_limit", m, np.inf)),
            frozen(bound("state_lower", n, -np.inf)), frozen(bound("state_upper", n, np.inf)),
        )
        envelope._validate()
        return envelope

    def _validate(self) -> None:
        if np.any(self.input_lower > self.input_upper) or np.any(self.state_lower > self.state_upper):
            raise ControlModelError("Constraint envelope is empty: a lower bound exceeds its upper bound")
        if np.any(self.input_rate_limit <= 0):
            raise ControlModelError("Input rate limits must be positive")

    def narrowed(self, spec: Any) -> "ConstraintEnvelope":
        """Intersection with a second envelope; the result is never looser than ``self``."""
        if spec is None:
            return self
        other = ConstraintEnvelope.from_mapping(spec, self.state_lower.size, self.input_lower.size)
        result = ConstraintEnvelope(
            frozen(np.maximum(self.input_lower, other.input_lower)), frozen(np.minimum(self.input_upper, other.input_upper)),
            frozen(np.minimum(self.input_rate_limit, other.input_rate_limit)),
            frozen(np.maximum(self.state_lower, other.state_lower)), frozen(np.minimum(self.state_upper, other.state_upper)),
        )
        result._validate()
        return result

    @property
    def has_state_bounds(self) -> bool:
        return bool(np.any(np.isfinite(self.state_lower)) or np.any(np.isfinite(self.state_upper)))

    @property
    def has_rate_limits(self) -> bool:
        return bool(np.any(np.isfinite(self.input_rate_limit)))

    @property
    def has_bounded_inputs(self) -> bool:
        return bool(np.all(np.isfinite(self.input_lower)) and np.all(np.isfinite(self.input_upper)))

    def input_window(self, previous: np.ndarray | None, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Box of inputs reachable now from ``previous`` (magnitude and slew limits combined)."""
        lower, upper = np.array(self.input_lower), np.array(self.input_upper)
        if self.has_rate_limits:
            if previous is None:
                raise ControlModelError("Rate limits require a known previous input")
            step = self.input_rate_limit * dt
            lower, upper = np.maximum(lower, previous - step), np.minimum(upper, previous + step)
        return lower, upper

    def input_violations(self, u: np.ndarray, previous: np.ndarray | None, dt: float, tolerance: float) -> list[str]:
        if not np.all(np.isfinite(u)):
            return ["input.non_finite"]
        out: list[str] = []
        for i, value in enumerate(u):
            if value < self.input_lower[i] - tolerance:
                out.append(f"input[{i}].lower")
            if value > self.input_upper[i] + tolerance:
                out.append(f"input[{i}].upper")
            limit = self.input_rate_limit[i]
            if math.isfinite(limit):
                if previous is None:
                    out.append(f"input[{i}].rate_unknown")
                elif abs(value - previous[i]) > limit * dt + tolerance:
                    out.append(f"input[{i}].rate")
        return out

    def state_violations(self, x: np.ndarray, tolerance: float) -> list[str]:
        if not np.all(np.isfinite(x)):
            return ["state.non_finite"]
        out = [f"state[{i}].lower" for i in np.flatnonzero(x < self.state_lower - tolerance)]
        out += [f"state[{i}].upper" for i in np.flatnonzero(x > self.state_upper + tolerance)]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {key: bounds_list(getattr(self, key)) for key in _KEYS}

    @property
    def revision(self) -> str:
        return digest(self.to_dict())[:16]


__all__ = ["ConstraintEnvelope"]

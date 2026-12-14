"""Shared plants, profiles and trusted-port test doubles for the Control tests.

Synthetic linear plants establish mechanics only; they say nothing about physical equipment.  The port
doubles stand in for Governance, Execution and protection hardware *as objects passed to one engine*;
no module is replaced process-wide.
"""
from __future__ import annotations

import copy

from src.agents.control.control_engine import ControlEngine
from src.agents.control.control_interface import EffectReceipt
from src.agents.control.control_types import ControlSettings
from src.agents.control.utils.config_loader import load_global_config

SCALAR_STABLE = {
    "system_id": "scalar", "sample_period": 0.1, "A": [[0.9]], "B": [[0.1]],
    "units": {"state": ["K"], "input": ["W"], "output": ["K"]}, "time_base": "simulation",
}
SCALAR_UNSTABLE = {
    "system_id": "unstable", "sample_period": 0.1, "A": [[1.2]], "B": [[0.1]],
    "units": {"state": ["rad"], "input": ["Nm"], "output": ["rad"]}, "time_base": "simulation",
    "constraints": {"input_lower": [-10], "input_upper": [10], "state_lower": [-2], "state_upper": [2]},
}
DOUBLE_INTEGRATOR = {
    "system_id": "dint", "sample_period": 0.1, "A": [[1, 0.1], [0, 1]], "B": [[0.005], [0.1]],
    "units": {"state": ["m", "m/s"], "input": ["m/s^2"], "output": ["m", "m/s"]}, "time_base": "simulation",
    "constraints": {"input_lower": [-1], "input_upper": [1], "state_lower": [-5, -1], "state_upper": [5, 1]},
}
COUPLED_MIMO = {
    "system_id": "mimo", "sample_period": 0.1, "A": [[1.05, 0.1], [0.05, 0.9]], "B": [[0.1, 0.02], [0.01, 0.1]],
    "units": {"state": ["a", "b"], "input": ["u1", "u2"], "output": ["a", "b"]}, "time_base": "simulation",
}
NOISY_POSITION = {
    "system_id": "noisy", "sample_period": 0.1, "A": [[1, 0.1], [0, 1]], "B": [[0.005], [0.1]], "C": [[1, 0]],
    "units": {"state": ["m", "m/s"], "input": ["m/s^2"], "output": ["m"]}, "time_base": "simulation",
    "process_noise": [[1e-6, 0], [0, 1e-4]], "measurement_noise": [[0.0025]],
}

LQR2 = {"controller": {"type": "lqr", "Q": [[1, 0], [0, 1]], "R": [[1]], "saturation": "saturate"}}
MPC2 = {"controller": {"type": "mpc", "Q": [[1, 0], [0, 1]], "R": [[1]], "horizon": 15}}
PID_DINT = {"controller": {"type": "pid", "loops": [{"input": 0, "output": 0, "kp": 2.0, "kd": 3.0}]}}
LQR1 = {"controller": {"type": "lqr", "Q": [[1]], "R": [[1]]}}


def settings(**overrides) -> ControlSettings:
    """The shipped configuration with selected ``section__key`` values replaced."""
    raw = {"control": copy.deepcopy(load_global_config()["control"])}
    for dotted, value in overrides.items():
        section, key = dotted.split("__")
        raw["control"][section][key] = value
    return ControlSettings.from_mapping(raw)


def engine_with(plant: dict, *, tenant: str = "t1", **kwargs) -> ControlEngine:
    engine = ControlEngine(**kwargs)
    engine.register_system(tenant, {"system": plant})
    return engine


def open_session(engine: ControlEngine, plant: dict, profile: dict, *, tenant: str = "t1", **extra) -> str:
    request = {"system_id": plant["system_id"], "profile": profile, **extra}
    return engine.initialize_controller(tenant, request)["session_id"]


def observation(sequence: int, measurement, *, period: float = 0.1, applied=None) -> dict:
    out = {"sequence": sequence, "timestamp": sequence * period, "measurement": measurement}
    if applied is not None:
        out["applied_input"] = applied
    return out


class FakeClock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class Approvals:
    def __init__(self, clock, max_uses: int = 1) -> None:
        self.clock, self.records, self.revoked, self.consumed = clock, {}, set(), []
        self.max_uses = max_uses

    def request(self, binding, *, ttl, summary):
        approval_id = f"apr-{len(self.records)}"
        self.records[approval_id] = (copy.deepcopy(dict(binding)), self.clock() + ttl)
        return approval_id, self.clock() + ttl

    def verify(self, approval_id, binding):
        record = self.records.get(approval_id)
        if record is None:
            return False, "unknown"
        if approval_id in self.revoked:
            return False, "revoked"
        if self.clock() >= record[1]:
            return False, "expired"
        if record[0] != dict(binding):
            return False, "material_change"
        if self.consumed.count(approval_id) >= self.max_uses:
            return False, "consumed"
        return True, "ok"

    def consume(self, approval_id, binding):
        ok, reason = self.verify(approval_id, binding)
        if not ok:
            raise PermissionError(reason)
        self.consumed.append(approval_id)


class Effects:
    """Records every command that reaches the effect boundary."""

    def __init__(self, outcome: str = "applied") -> None:
        self.outcome, self.commands, self.inspected = outcome, [], 0
        self.inspect_outcome: str | None = None

    def apply(self, command, *, idempotency_key):
        self.commands.append((idempotency_key, dict(command)))
        if self.outcome == "raise":
            raise ConnectionError("link lost")
        applied = tuple(command["input"]) if self.outcome == "applied" else None
        return EffectReceipt(self.outcome, "ref", applied)

    def inspect(self, command, *, idempotency_key):
        self.inspected += 1
        return None if self.inspect_outcome is None else EffectReceipt(self.inspect_outcome)


class Protection:
    def __init__(self) -> None:
        self.ok = True

    def healthy(self, system_id):
        return self.ok


class Safety:
    def __init__(self) -> None:
        self.allow, self.fail, self.escalations = True, False, []

    def review(self, summary):
        if self.fail:
            raise TimeoutError("safety service unavailable")
        return self.allow, "policy"

    def escalate(self, summary):
        self.escalations.append(dict(summary))

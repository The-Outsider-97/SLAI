"""Synthetic series, targets and engines for the Prediction tests.

Synthetic data establishes mechanics only; it says nothing about forecasting skill on real workloads.
"""
from __future__ import annotations

import copy
import math
import random

from src.agents.prediction.prediction_engine import PredictionEngine
from src.agents.prediction.utils.config_loader import load_global_config

NOW = 1_700_000_000.0
STEP = 60.0
T = "tenant-a"
LOAD = {"target_id": "load", "type": "continuous", "unit": "kW"}
MODE = {"target_id": "mode", "type": "categorical", "categories": ["idle", "busy"]}
FAILURE = {"target_id": "pump", "type": "event_time"}


class Clock:
    def __init__(self, now: float = NOW) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def raw_config(**overrides) -> dict:
    """The shipped configuration with selected ``section__key`` values replaced."""
    raw = {"prediction": copy.deepcopy(load_global_config()["prediction"])}
    for dotted, value in overrides.items():
        section, key = dotted.split("__")
        raw["prediction"][section][key] = value
    return raw


def engine(clock=None, **kwargs) -> PredictionEngine:
    overrides = {k: kwargs.pop(k) for k in list(kwargs) if "__" in k}
    if overrides:
        kwargs["config"] = raw_config(**overrides)
    return PredictionEngine(clock=clock or Clock(), **kwargs)


def series(n: int = 80, *, end: float = NOW, step: float = STEP, seed: int = 7, noise: float = 0.2) -> list[dict]:
    """A slow trend with a smooth cycle and Gaussian noise, the last point observed at ``end``."""
    rng = random.Random(seed)
    return [{"observed_at": end - (n - 1 - i) * step, "value": 10.0 + 0.05 * i + math.sin(i / 6.0) + rng.gauss(0.0, noise)}
            for i in range(n)]


def request(observations=None, *, target=None, steps: int = 3, step: float = STEP, model=None, **extra) -> dict:
    out = {"target": dict(target or LOAD), "horizon": {"steps": steps, "step_seconds": step},
           "data": {"observations": series() if observations is None else observations}, **extra}
    if model is not None:
        out["model"] = {"id": model} if isinstance(model, str) else model
    return out


def outcome(result: dict, step: int = 1, value: float = 1.0, **extra) -> dict:
    """An outcome observed exactly at the forecast step (the clock must have reached it)."""
    forecast = result["forecasts"][step - 1]
    return {"forecast_id": result["forecast_id"], "target_id": result["target"]["target_id"], "step": step,
            "observed_at": forecast["time"], "value": value, **extra}

"""Predicting: where the points margin is heading, kept as an advisory *shadow* of the game.

After every resolved turn each SLAI seat forecasts its core-point margin (own points minus the opponent's) for the next two turns, then reconciles the forecast
with what actually happened. The forecast never steers a decision: the search already evaluates the position, and a forecast of a quantity that the next plans decide
would be circular. What it is for is *knowing how good it is*: the error against the plain "nothing changes" baseline, whether the Prediction Agent's own health report
agrees, and (once there are enough cases from enough games) an independent re-check by the Evaluation Agent.

The Prediction Agent is the real forecaster when it is loaded; otherwise the forecast is the baseline itself and says so. With the short series a game gives (at
most ``max_turns`` points) the agent usually selects its naive model and withholds intervals; the report shows that instead of hiding it.
"""
from __future__ import annotations

from typing import Any

STEPS = 2                       # turns ahead
CASE_LIMIT = 4000               # reconciled cases kept for the independent check (the oldest are dropped)


class MarginTrack:
    """One seat's margin series for one game, and the forecasts still waiting for their turn."""

    def __init__(self, block: str) -> None:
        self.block = block
        self.history: list[float] = []
        self.pending: list[dict[str, Any]] = []

    def resolve(self, value: float) -> list[dict[str, Any]]:
        """Add the margin after the latest turn. Returns the forecasts that are now answered, each as ``{block, step, reference, candidate, baseline, interval, ...}``."""
        self.history.append(float(value))
        index = len(self.history) - 1
        due = [p for p in self.pending if p["due"] == index]
        self.pending = [p for p in self.pending if p["due"] > index]
        return [{"block": self.block, "step": p["step"], "reference": float(value), "candidate": p["point"], "baseline": p["baseline"], "interval": p.get("interval"),
                 "forecastId": p.get("forecast_id"), "time": p.get("time"), "real": p["real"]} for p in due]

    def expect(self, steps: list[dict[str, Any]], *, forecast_id: str | None, real: bool) -> None:
        """Record a new forecast (made after the latest turn) for the following ``len(steps)`` turns."""
        index, baseline = len(self.history) - 1, self.history[-1]
        for entry in steps:
            self.pending.append({"due": index + int(entry["step"]), "step": int(entry["step"]), "point": float(entry["point"]), "baseline": baseline, "interval": entry.get("interval"),
                                 "forecast_id": forecast_id, "time": entry.get("time"), "real": real})


def persistence(history: list[float]) -> list[dict[str, Any]]:
    """The baseline forecast: the margin stays where it is."""
    return [{"step": s, "point": history[-1]} for s in range(1, STEPS + 1)]


class Scoreboard:
    """Reconciled cases and their summary: the forecast's error against the baseline, by model, with the abstentions counted."""

    def __init__(self) -> None:
        self.cases: list[dict[str, Any]] = []
        self.issued = self.limited = self.abstained = self.lite = 0
        self.models: dict[str, int] = {}
        self.dropped = 0

    def count(self, status: str, model: str | None) -> None:
        if status == "issued":
            self.issued += 1
        elif status == "limited":
            self.limited += 1
        elif status == "abstained":
            self.abstained += 1
        else:
            self.lite += 1
        if model:
            self.models[model] = self.models.get(model, 0) + 1

    def add(self, cases: list[dict[str, Any]]) -> None:
        self.cases.extend(cases)
        if len(self.cases) > CASE_LIMIT:
            self.dropped += len(self.cases) - CASE_LIMIT
            del self.cases[:len(self.cases) - CASE_LIMIT]

    def summary(self) -> dict[str, Any]:
        n = len(self.cases)
        err = sum(abs(c["candidate"] - c["reference"]) for c in self.cases)
        base = sum(abs(c["baseline"] - c["reference"]) for c in self.cases)
        blocks = len({c["block"] for c in self.cases})
        return {"cases": n, "games": blocks, "mae": round(err / n, 4) if n else None, "baselineMae": round(base / n, 4) if n else None,
                "skill": round(1.0 - err / base, 4) if base > 0 else None,                    # > 0: better than "nothing changes"; 0: the same; < 0: worse
                "issued": self.issued, "limited": self.limited, "abstained": self.abstained, "baselineOnly": self.lite, "models": dict(self.models), "dropped": self.dropped}

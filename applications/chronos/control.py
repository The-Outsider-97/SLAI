"""Control: keeping the search inside its time box without wasting it.

The SLAI player searches a restricted matrix game under a wall-clock limit (``think_ms``). If a position is expensive the search is cut short, and a cut-short search
compares fewer plans against fewer opponent plans: the decision is worse and the explanation says "cut short". The controller here regulates the *effort* (how many
opponent plans are sampled and how many candidates each style builds) so the search finishes at a target share of the time box.

It is a plain discrete integral controller, written for this one scalar loop: plant = search, measured output = ``search_ms / limit_ms``, control = an effort scale in
``[floor, 1]``. Three properties are deliberate:

* the first search of a game starts from where the previous game ended (``start``): how expensive positions are depends on the machine and the board, not on the
  game, so a cold start at full effort would be cut short once per game;
* the user's configured effort is a *ceiling*: the controller only ever lowers it, and returns to it when positions get cheap;
* anti-windup: the integrator is not driven further into a bound it is already on;
* a search that was actually cut short is an event, answered at once (the scale is cut by ``cut``) rather than waiting for the integral to catch up.

The linear-plant ``ControlAgent`` of SLAI is not used: Chronos has no state-space plant for it to regulate, so calling it would be decoration.
"""
from __future__ import annotations

import threading
from typing import Any

TARGET = 0.55            # share of the time box the search should use
GAIN = 0.4               # integral gain per decision; the plant gain (load per unit of scale) is at most about 2 here, so the loop is well inside its stability limit
FLOOR = 0.25             # never search with less than a quarter of the configured effort
CUT = 0.6                # multiplier applied after a search that was cut short
MIN_SAMPLES, MIN_PER_STYLE = 4, 1


class BudgetGovernor:
    def __init__(self, target: float = TARGET, gain: float = GAIN, floor: float = FLOOR, cut: float = CUT, start: float = 1.0) -> None:
        if not 0.05 <= target <= 0.95 or not 0.0 < gain <= 1.0 or not 0.05 <= floor <= 1.0 or not 0.1 <= cut < 1.0:
            raise ValueError("governor: target in [0.05, 0.95], gain in (0, 1], floor in [0.05, 1], cut in [0.1, 1)")
        self.target, self.gain, self.floor, self.cut = target, gain, floor, cut
        if not floor <= start <= 1.0:
            raise ValueError("governor: start is between the floor and 1")
        self.start = self.scale = start
        self.decisions = self.cuts = self.saturated = 0
        self.last_load = 0.0
        self.lock = threading.Lock()

    def reset(self) -> None:
        with self.lock:
            self.scale = self.start
            self.decisions = self.cuts = self.saturated = 0
            self.last_load = 0.0

    def effort(self, samples: int, per_style: int) -> tuple[int, int]:
        """The effort for the next search: the configured ``(samples, per_style)`` scaled down, never below the minimum."""
        with self.lock:
            s = self.scale
        return max(MIN_SAMPLES, min(samples, round(samples * s))), max(MIN_PER_STYLE, min(per_style, round(per_style * (0.5 + 0.5 * s))))

    def update(self, used_ms: float, limit_ms: float, truncated: bool) -> dict[str, Any]:
        """Feed back one finished search; returns what the controller did (for the explanation)."""
        load = max(0.0, used_ms / max(limit_ms, 1.0))
        with self.lock:
            self.decisions += 1
            self.last_load = load
            before = self.scale
            if truncated:
                self.cuts += 1
                self.scale = max(self.floor, self.scale * self.cut)
            else:
                error = self.target - load
                at_top, at_floor = self.scale >= 1.0, self.scale <= self.floor
                if (at_top and error > 0) or (at_floor and error < 0):               # anti-windup: already on that bound, do not push into it
                    self.saturated += 1
                else:
                    self.scale = min(1.0, max(self.floor, self.scale + self.gain * error))
            return {"load": round(load, 3), "target": self.target, "scale": round(self.scale, 3), "before": round(before, 3), "cut": bool(truncated)}

    def view(self) -> dict[str, Any]:
        with self.lock:
            return {"scale": round(self.scale, 3), "target": self.target, "load": round(self.last_load, 3), "decisions": self.decisions, "cuts": self.cuts, "saturated": self.saturated}

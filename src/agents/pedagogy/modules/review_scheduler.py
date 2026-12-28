"""Proposed review dates from independent answers: expanding, bounded intervals.

Spacing helps retention and the useful gap grows with how long something must be remembered (Cepeda et al. 2006).  The exact
numbers are engineering defaults.  This module computes dates; it starts nothing and notifies nobody.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any, Optional

from ..pedagogy_types import PedagogySettings
from ..utils.pedagogy_helpers import DAY, iso


class ReviewScheduler:
    def __init__(self, settings: PedagogySettings) -> None:
        self._r = settings.review

    def after(self, state: Optional[Mapping[str, Any]], correct: bool, now: float, goal_days: Optional[float]) -> dict[str, Any]:
        """New review state after an independent answer. An answer long before the due date does not lengthen the interval."""
        r = self._r
        cap = min(r.max_interval_days, max(r.first_interval_days, goal_days * r.goal_gap_ratio)) if goal_days else r.max_interval_days
        if state is None:
            days, successes = r.first_interval_days, int(correct)
        elif not correct:
            days, successes = max(r.first_interval_days, state["interval_days"] * r.lapse_factor), 0
        else:
            elapsed = max(0.0, now - state["last"]) / DAY
            days = state["interval_days"] * r.growth if elapsed >= 0.8 * state["interval_days"] else state["interval_days"]
            successes = state["successes"] + 1
        days = min(cap, days)
        return {"interval_days": days, "due": now + days * DAY, "last": now, "successes": successes}

    @staticmethod
    def due(states: Mapping[str, Mapping[str, Any]], now: float, horizon_days: float = 0.0) -> list[dict[str, Any]]:
        """Reviews due now or within the horizon, the relatively most overdue first."""
        rows = [{"competency_id": cid, "due_at": iso(s["due"]), "overdue_days": round(max(0.0, now - s["due"]) / DAY, 3), "interval_days": round(s["interval_days"], 3),
                 "priority": round(max(0.0, now - s["last"]) / (s["interval_days"] * DAY), 3)} for cid, s in states.items() if s["due"] <= now + horizon_days * DAY]
        return sorted(rows, key=lambda x: (-x["priority"], x["competency_id"]))


__all__ = ["ReviewScheduler"]

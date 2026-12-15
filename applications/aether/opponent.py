"""What the SLAI player has learned about the one it plays against.

Every turn the opponent plays is read as a *style* (what the turn actually changed: their route, ours, wells, locks) and counted, with older turns
fading. From the counts come the weights the search expects the opponent to judge its answers with, and a few numbers the learner sees (how often
they disrupt, how much they go for wells, how often they push and lock). The model is saved per kind of opponent (``player``, ``npc:veteran``,
``slai``) and loaded again next match, so a second match against the same opponent starts with what the first one taught.
"""
from __future__ import annotations

import math
from typing import Any

from . import heur as H
from . import rules as R
from .search import Actions

DECAY = 0.93                   # weight of a turn one turn later
PRIOR = 0.6                    # pseudo-count per style before anything is seen
CONFIDENCE_HALF = 8.0          # turns observed at which the model is trusted half-way
RATE = 0.15                    # how fast the habit rates move
MODEL_SCHEMA = "aether.opponent.v1"
HABITS = ("disrupt_rate", "push_rate", "lock_rate", "wells_rate", "advance_rate", "place_rate")


class InvalidModel(ValueError):
    """A saved opponent model of the current schema whose contents are impossible."""


def _number(doc: dict[str, Any], key: str, low: float, high: float, default: float) -> float:
    v = doc.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not low <= float(v) <= high:
        raise InvalidModel(f"{key} must be a finite number in [{low}, {high}], got {v!r}")
    return float(v)


def _count(doc: dict[str, Any], key: str) -> int:
    v = doc.get(key, 0)
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise InvalidModel(f"{key} must be a non-negative whole number, got {v!r}")
    return v


def read_turn(before: R.State, actions: Actions) -> tuple[str, dict[str, float]]:
    """What the side to move did with this turn: the style it reads as, and which habits it showed (0 or 1 each)."""
    mover = before.active
    foe = R.other(mover)
    after = before
    for action in actions:
        if after.winner or after.active != mover or after.turn != before.turn:
            break
        after = R.apply(after, action, check=False)
    kinds = [k for k, _ in actions]
    my_path = H.path_cost(before.board, foe) - H.path_cost(after.board, foe)            # positive: the other side got closer (we measure from the mover)
    own_gain = H.path_cost(before.board, mover) - H.path_cost(after.board, mover)       # positive: the mover got closer
    wells = R.wells_of(after, mover) - R.wells_of(before, mover)
    well_walk = H.well_distance(before, mover) - H.well_distance(after, mover)
    locked_elsewhere = any(k == "ATTUNE" and c not in R.WELLS for k, c in actions)
    disrupted = my_path < 0 and any(k in ("ROTATE", "SHIFT") for k in kinds)
    scores = {
        "weave": max(0.0, own_gain),
        "sever": max(0.0, -my_path) * 1.3,
        "harvest": 4.0 * max(0, wells) + 0.5 * max(0.0, well_walk),
        "anchor": 2.0 if locked_elsewhere else 0.0,
        "balance": 0.6,
    }
    style = max(H.STYLES, key=lambda s: scores[s])
    habits = {"disrupt_rate": float(disrupted), "push_rate": float("SHIFT" in kinds), "lock_rate": float(locked_elsewhere),
              "wells_rate": float(wells > 0 or well_walk > 0.9), "advance_rate": float("ADVANCE" in kinds), "place_rate": float("PLACE" in kinds)}
    return style, habits


def validate_model(data: dict[str, Any]) -> dict[str, Any]:
    """The checked fields of a saved model of the current schema. Raises ``InvalidModel`` naming the first impossible value; nothing is repaired silently."""
    counts = data.get("counts", {})
    if not isinstance(counts, dict):
        raise InvalidModel("counts is not an object")
    clean: dict[str, float] = {}
    for k, v in counts.items():
        if k not in H.STYLES:
            raise InvalidModel(f"counts names an unknown style {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise InvalidModel(f"count of {k} must be a finite non-negative number, got {v!r}")
        clean[k] = float(v)
    out: dict[str, Any] = {"counts": clean, "turns": _number(data, "turns", 0.0, 1e9, 0.0), "games": _count(data, "games"),
                           "pred_hits": _count(data, "pred_hits"), "pred_total": _count(data, "pred_total")}
    for key in HABITS:
        out[key] = _number(data, key, 0.0, 1.0, 0.2)
    if out["pred_hits"] > out["pred_total"]:
        raise InvalidModel("more forecast hits than forecasts")
    return out


class OpponentModel:
    def __init__(self, key: str, data: dict[str, Any] | None = None) -> None:
        self.key = key
        self.counts: dict[str, float] = {s: 0.0 for s in H.STYLES}
        self.turns = 0.0
        self.games = 0
        self.pred_hits = 0
        self.pred_total = 0
        for habit in HABITS:
            setattr(self, habit, 0.2)
        if data and data.get("schema") == MODEL_SCHEMA and data.get("rules") == R.RULES_VERSION:
            ok = validate_model(data)                          # raises InvalidModel: the caller quarantines the record and starts a fresh model
            self.counts.update(ok.pop("counts"))
            for name, value in ok.items():
                setattr(self, name, value)

    # ---- learning
    def observe(self, before: R.State, actions: Actions) -> str:
        style, habits = read_turn(before, actions)
        if self.turns >= 3.0:                                  # score the model's own forecast before it learns the answer
            self.pred_total += 1
            self.pred_hits += 1 if self.top_style() == style else 0
        for s in self.counts:
            self.counts[s] *= DECAY
        self.counts[style] += 1.0
        self.turns += 1.0
        for name, seen in habits.items():
            setattr(self, name, getattr(self, name) + RATE * (seen - getattr(self, name)))
        return style

    def end_game(self) -> None:
        self.games += 1
        for s in self.counts:                                  # keep the lessons, soften them
            self.counts[s] *= 0.6
        self.turns *= 0.6

    # ---- reading
    def confidence(self) -> float:
        support = sum(self.counts.values())
        return support / (support + CONFIDENCE_HALF)

    def distribution(self) -> dict[str, float]:
        total = sum(self.counts.values()) + PRIOR * len(H.STYLES)
        return {s: (self.counts[s] + PRIOR) / total for s in H.STYLES}

    def top_style(self) -> str:
        dist = self.distribution()
        return max(H.STYLES, key=lambda s: dist[s])

    def reply_weights(self, table: dict[str, tuple[float, ...]] | None = None) -> tuple[float, ...]:
        """How this opponent is expected to judge its answers: the plain weights, moved towards their mix of styles as it becomes known."""
        table = table or H.STYLE_WEIGHTS
        dist, conf = self.distribution(), self.confidence()
        base = table["balance"]
        return tuple((1 - conf) * base[i] + conf * sum(dist[s] * table[s][i] for s in H.STYLES) for i in range(len(base)))

    def features(self) -> dict[str, float]:
        return {"disrupt": self.disrupt_rate, "wells_pref": self.wells_rate, "push": self.push_rate, "lock": self.lock_rate, "confidence": self.confidence()}

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"schema": MODEL_SCHEMA, "rules": R.RULES_VERSION, "counts": {k: round(v, 4) for k, v in self.counts.items()},
                               "turns": round(self.turns, 3), "games": self.games, "pred_hits": self.pred_hits, "pred_total": self.pred_total}
        out.update({h: round(getattr(self, h), 4) for h in HABITS})
        return out

    def view(self) -> dict[str, Any]:
        return {"key": self.key, "games": self.games, "turnsSeen": round(self.turns, 1), "confidence": round(self.confidence(), 3),
                "distribution": {k: round(v, 3) for k, v in self.distribution().items()}, "likelyStyle": self.top_style(),
                "disruptRate": round(self.disrupt_rate, 3), "pushRate": round(self.push_rate, 3), "lockRate": round(self.lock_rate, 3),
                "wellsRate": round(self.wells_rate, 3), "forecastHits": self.pred_hits, "forecastTotal": self.pred_total}

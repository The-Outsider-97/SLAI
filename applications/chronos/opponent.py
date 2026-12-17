"""What the SLAI player has learned about the one it plays against.

Every revealed plan is read as a *style* (``heur.classify_plan``: which weighting would have liked those moves) and counted, with older turns fading. From the
counts come the distribution the search samples the opponent's next plan from, and a few numbers the learner sees (aggression, core preference, how often the
Strategos moves). The model is saved per kind of opponent (``player``, ``npc:veteran``, ``slai`` ...) and loaded again next game, so a second game against the
same opponent starts with what the first one taught.
"""
from __future__ import annotations

import math
import random
import hashlib
import json
from typing import Any

from . import rules as R
from .heur import Ctx, STYLES, build_plan, classify_plan, plan_stats, random_plan
from .rules import Move, State

DECAY = 0.93                   # weight of a turn one turn later
PRIOR = 0.5                    # pseudo-count per style before anything is seen
CONFIDENCE_HALF = 8.0          # turns observed at which the model is trusted half-way
MODEL_SCHEMA = "chronos.opponent.v5"
# Adaptation. The opponent can change what it does (a person trying something new, a game that turned). A CUSUM on how much *more surprised* the model is than it
# expected to be declares a change, and then the old evidence is mostly let go. Calibration. The counts-based forecast is over- or under-confident in a way that
# depends on the opponent; one exponent fitted online on the model's own forecasts (``beta``: above 1 sharpens, below 1 flattens) corrects it.
CUSUM_SLACK = 0.5              # nats of surprise beyond expectation that are ignored at each observation
CUSUM_ALARM = 4.0              # accumulated excess surprise that declares a change
FORGET = 0.35                  # share of the evidence kept when a change is declared
BETA_RANGE = (0.35, 1.6)
BETA_STEP = 0.04
MAX_OPENINGS = 64
MAX_OPENING_COUNT = 20
MAX_TILES = max(R.SIZES) ** 2
ORDER_KINDS = len(R.KIND_NAMES) + 1                           # a slot holds a Scout, a Warden, a Strategos, a Cavalry or a tactical delay (the last column)
ARMY_KEYS = tuple(R.army_key((s, c)) for s in R.ARMY_SCOUTS for c in range(R.CAVALRY_MAX + 1))


class InvalidModel(ValueError):
    """A saved opponent model of the current schema whose contents are impossible (negative or non-finite counts, rates outside [0, 1], malformed openings ...)."""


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


def validate_model(data: dict[str, Any]) -> dict[str, Any]:
    """The parsed, checked fields of a saved model of the current schema. Raises ``InvalidModel`` naming the first impossible value; nothing is repaired silently."""
    counts = data.get("counts", {})
    if not isinstance(counts, dict):
        raise InvalidModel("counts is not an object")
    clean_counts: dict[str, float] = {}
    for k, v in counts.items():
        if k not in STYLES:
            raise InvalidModel(f"counts names an unknown style {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise InvalidModel(f"count of {k} must be a finite non-negative number, got {v!r}")
        clean_counts[k] = float(v)
    out: dict[str, Any] = {"counts": clean_counts, "turns": _number(data, "turns", 0.0, 1e9, 0.0), "games": _count(data, "games"),
                           "moves_mean": _number(data, "moves_mean", 0.0, float(R.CLASSIC_PIECES), 3.5),
                           "strategos_rate": _number(data, "strategos_rate", 0.0, 1.0, 0.1), "onto_enemy_rate": _number(data, "onto_enemy_rate", 0.0, 1.0, 0.1),
                           "centre_rate": _number(data, "centre_rate", 0.0, 1.0, 0.0), "pred_hits": _count(data, "pred_hits"), "pred_total": _count(data, "pred_total"),
                           "brier": _number(data, "brier", 0.0, 2.0, 1.0 - 1.0 / len(STYLES)),
                           "brier_raw": _number(data, "brier_raw", 0.0, 2.0, 1.0 - 1.0 / len(STYLES)), "beta": _number(data, "beta", BETA_RANGE[0], BETA_RANGE[1], 1.0),
                           "shift_stat": _number(data, "shift_stat", 0.0, 1e3, 0.0), "shifts": _count(data, "shifts"),
                           "delay_rate": _number(data, "delay_rate", 0.0, 1.0, 0.1)}
    formation_counts = data.get("formation_counts", {})
    if not isinstance(formation_counts, dict) or set(formation_counts) - set(R.FORMATION_NAMES):
        raise InvalidModel("invalid formation preferences")
    out["formation_counts"] = {key: _number(formation_counts, key, 0.0, 1e9, 0.0) for key in R.FORMATION_NAMES}
    orders = data.get("order_counts", [[0.0] * ORDER_KINDS for _ in range(9)])
    if (not isinstance(orders, list) or len(orders) != 9 or any(not isinstance(row, list) or len(row) != ORDER_KINDS for row in orders)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for row in orders for v in row)):
        raise InvalidModel("invalid temporal order preferences")
    out["order_counts"] = orders
    armies = data.get("army_counts", {})
    names = list(ARMY_KEYS)
    if not isinstance(armies, dict) or set(armies) - set(names):
        raise InvalidModel("invalid army preferences")
    out["army_counts"] = {n: _number(armies, n, 0.0, 1e9, 0.0) for n in names}
    arms = {f"{n}:{f}" for n in names for f in R.FORMATION_NAMES[:-1]}
    stats = data.get("deployment_stats", {})
    if not isinstance(stats, dict) or set(stats) - arms:
        raise InvalidModel("invalid deployment record")
    clean_stats: dict[str, list[float]] = {}
    for arm, row in stats.items():
        if (not isinstance(row, list) or len(row) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in row)
                or not 0 <= row[1] <= row[0] or row[0] != int(row[0])):
            raise InvalidModel("a deployment record is impossible (results exceed games)")
        clean_stats[arm] = [float(row[0]), float(row[1])]
    out["deployment_stats"] = clean_stats
    if out["pred_hits"] > out["pred_total"]:
        raise InvalidModel("more forecast hits than forecasts")
    openings = data.get("openings", {})
    if not isinstance(openings, dict) or len(openings) > MAX_OPENINGS:
        raise InvalidModel("openings is not an object of at most 64 entries")
    clean_openings: dict[str, dict[str, Any]] = {}
    for key, entry in openings.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            raise InvalidModel("an opening entry is malformed")
        plan, n = entry.get("plan"), entry.get("count")
        if not isinstance(plan, list) or not 1 <= len(plan) <= R.CLASSIC_PIECES or isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_OPENING_COUNT:
            raise InvalidModel("an opening entry has a bad plan or count")
        moves: list[list[int]] = []
        for mv in plan:
            if isinstance(mv, (list, tuple)) and tuple(mv) == R.DELAY:
                moves.append(list(R.DELAY))
                continue
            if (not isinstance(mv, (list, tuple)) or len(mv) != 2 or any(isinstance(x, bool) or not isinstance(x, int) for x in mv)
                    or not 0 <= mv[0] < R.MAX_PIECES or not 0 <= mv[1] < MAX_TILES):
                raise InvalidModel("an opening move is not [piece 0-29, tile]")
            moves.append([mv[0], mv[1]])
        movement = R.movement_orders([tuple(m) for m in moves])
        if len({m[0] for m in movement}) != len(movement) or moves.count(list(R.DELAY)) > 1 or moves[-1] == list(R.DELAY):
            raise InvalidModel("an opening plan moves one piece twice, delays more than once or ends in a delay")
        clean_openings[key] = {"plan": moves, "count": n}
    out["openings"] = clean_openings
    return out


class OpponentModel:
    def __init__(self, key: str, data: dict[str, Any] | None = None) -> None:
        self.key = key
        self.counts: dict[str, float] = {s: 0.0 for s in STYLES}
        self.turns = 0.0
        self.games = 0
        self.moves_mean = 3.5
        self.strategos_rate = 0.1
        self.onto_enemy_rate = 0.1
        self.random_share = 0.1
        self.pred_hits = 0
        self.pred_total = 0
        self.brier = 1.0 - 1.0 / len(STYLES)
        self.openings: dict[str, dict[str, Any]] = {}
        self.centre_rate = 0.0
        self.delay_rate = 0.1
        self.formation_counts = {key: 0.0 for key in R.FORMATION_NAMES}
        self.army_counts = {key: 0.0 for key in ARMY_KEYS}                     # the opponent's own choices of army: "scouts/cavalry" -> times seen at the start of a game
        self.deployment_stats: dict[str, list[float]] = {}                      # *our* results against this opponent: "scouts/cavalry:formation" -> [games, score] (win 1, draw .5)
        self.order_counts = [[0.0] * ORDER_KINDS for _ in range(9)]
        self.brier_raw = 1.0 - 1.0 / len(STYLES)                                # the forecast's Brier score before calibration, for comparison with ``brier``
        self.beta, self.shift_stat, self.shifts = 1.0, 0.0, 0
        if data and data.get("schema") == MODEL_SCHEMA and data.get("rules") == R.RULES_VERSION:
            ok = validate_model(data)                                      # raises InvalidModel: the caller quarantines the record and starts a fresh model
            self.counts.update(ok["counts"])
            for key in ("turns", "games", "moves_mean", "strategos_rate", "onto_enemy_rate", "pred_hits", "pred_total", "brier", "centre_rate",
                        "delay_rate", "formation_counts", "order_counts", "army_counts", "deployment_stats", "brier_raw", "beta", "shift_stat", "shifts"):
                setattr(self, key, ok[key])
            self.openings = dict(list(ok["openings"].items())[-MAX_OPENINGS:])

    # ---- learning
    def observe(self, state_before: State, side: int, plan: list[Move]) -> str:
        """Read the plan ``side`` just played (from the position it was made in) and update the model; returns the style it was read as."""
        style = classify_plan(state_before, side, plan)
        raw, forecast = self._raw(), self.distribution()
        shifted = False
        if self.turns >= 1.0:                                       # score the model's own forecast before it learns from the answer
            self.pred_total += 1
            self.pred_hits += 1 if self.top_style() == style else 0
            self.brier += 0.2 * (sum((forecast[s] - float(s == style)) ** 2 for s in STYLES) - self.brier)
            self.brier_raw += 0.2 * (sum((raw[s] - float(s == style)) ** 2 for s in STYLES) - self.brier_raw)
            self._calibrate(raw, style)
            surprise = -math.log(max(forecast[style], 1e-6))
            expected = -sum(p * math.log(max(p, 1e-12)) for p in forecast.values())
            self.shift_stat = max(0.0, self.shift_stat + surprise - expected - CUSUM_SLACK)
            if self.shift_stat >= CUSUM_ALARM:
                shifted, self.shift_stat, self.shifts = True, 0.0, self.shifts + 1
        for s in self.counts:                                       # evidence ages; after a detected change most of it is let go
            self.counts[s] *= FORGET if shifted else DECAY
        self.counts[style] += 1.0
        self.turns = self.turns * 0.995 + 1.0
        st = plan_stats(state_before, side, plan)
        a = 0.2
        self.moves_mean += a * (st["moves"] - self.moves_mean)
        self.delay_rate += a * (float(R.DELAY in plan) - self.delay_rate)
        for slot, move in enumerate(plan):
            for kind in range(ORDER_KINDS):
                self.order_counts[slot][kind] *= DECAY
            self.order_counts[slot][ORDER_KINDS - 1 if R.is_delay(move) else state_before.kinds[move[0]]] += 1.0
        if state_before.turn == 1:
            self.formation_counts[state_before.formations[side]] += 1.0
            self.army_counts[R.army_key(state_before.armies[side])] += 1.0
        self.strategos_rate += a * (min(1.0, st["strategos"]) - self.strategos_rate)
        self.onto_enemy_rate += a * (min(1.0, st["onto_enemy"]) - self.onto_enemy_rate)
        centre = state_before.rules.mid * state_before.rules.size + state_before.rules.mid
        self.centre_rate += a * (float(any(dst == centre for _, dst in plan)) - self.centre_rate)
        if state_before.turn <= 4:
            key = self._opening_key(state_before, side)
            entry = self.openings.get(key)
            encoded = [list(R.DELAY) if (p, d) == R.DELAY else [p % state_before.cap, d] for p, d in plan]
            if entry is not None and entry.get("plan") == encoded:
                entry["count"] = min(MAX_OPENING_COUNT, entry["count"] + 1)
            else:
                self.openings[key] = {"plan": encoded, "count": 1}
            if len(self.openings) > MAX_OPENINGS:
                self.openings.pop(next(iter(self.openings)))
        return style

    def end_game(self) -> None:
        self.games += 1
        for s in self.counts:                                       # keep the lessons, soften them: the next game is a fresh start with a prejudice
            self.counts[s] *= 0.6
        self.turns *= 0.6
        self.shift_stat = 0.0

    def record_result(self, army: Any, formation: str, score: float) -> None:
        """Our own result (1 win, 0.5 draw, 0 loss) with a deployment against this opponent: what ``SlaiBrain.select_deployment`` learns from."""
        arm = f"{R.army_key(R.as_army(army))}:{formation}"
        if R.army_key(R.as_army(army)) not in ARMY_KEYS:
            raise ValueError("an army is 2-7 Scouts and 0-2 Cavalry")
        if formation not in R.FORMATION_NAMES[:-1] or not 0.0 <= score <= 1.0:
            raise ValueError("a deployment result is a predefined formation and a score in [0, 1]")
        row = self.deployment_stats.setdefault(arm, [0.0, 0.0])
        row[0] += 1.0
        row[1] += score

    # ---- reading
    def confidence(self) -> float:
        support = sum(self.counts.values())
        uniform = 1.0 - 1.0 / len(STYLES)
        skill = max(0.0, min(1.0, 1.0 - self.brier / uniform))
        return support / (support + CONFIDENCE_HALF) * skill

    def _raw(self) -> dict[str, float]:
        total = sum(self.counts.values()) + PRIOR * len(STYLES)
        return {s: (self.counts[s] + PRIOR) / total for s in STYLES}

    def distribution(self) -> dict[str, float]:
        """The forecast of the opponent's next style, calibrated by ``beta`` (see the module constants)."""
        raw = self._raw()
        if self.beta == 1.0:
            return raw
        powered = {s: p ** self.beta for s, p in raw.items()}
        total = sum(powered.values())
        return {s: v / total for s, v in powered.items()}

    def _calibrate(self, raw: dict[str, float], style: str) -> None:
        """One stochastic-gradient step on the log loss of the calibrated forecast with respect to ``beta``."""
        logs = {s: math.log(p) for s, p in raw.items()}
        weights = {s: math.exp(self.beta * v) for s, v in logs.items()}
        total = sum(weights.values())
        gradient = -logs[style] + sum(weights[s] / total * logs[s] for s in STYLES)
        self.beta = min(BETA_RANGE[1], max(BETA_RANGE[0], self.beta - BETA_STEP * gradient))

    def entropy(self) -> float:
        d = self.distribution().values()
        return -sum(p * math.log(p) for p in d) / math.log(len(STYLES))

    def features(self) -> dict[str, float]:
        d = self.distribution()
        return {"aggression": d["hunt"] + d["trade"] + d["contest"], "core_pref": d["core_rush"] + d["core_hold"], "defence": d["guard"],
                "strategos_activity": self.strategos_rate, "confidence": self.confidence(), "predictability": 1.0 - self.entropy(), "delay_rate": self.delay_rate,
                "change_pressure": min(1.0, self.shift_stat / CUSUM_ALARM), "calibration": max(-1.0, min(1.0, (self.beta - 1.0) / 0.6))}

    def top_style(self) -> str:
        d = self.distribution()
        return max(d, key=d.get)  # type: ignore[arg-type]

    # ---- sampling the opponent's next plan
    def sample_plan(self, state: State, side: int, rng: random.Random, ctx: Ctx | None = None) -> list[Move]:
        """A plan ``side`` (the opponent) might play from ``state``: a style drawn from the model, built with that style's own noise; sometimes anything legal."""
        entry = self.openings.get(self._opening_key(state, side)) if state.turn <= 4 else None
        if entry and entry["count"] >= 3 and rng.random() < min(0.35, (entry["count"] - 2) / 20.0):
            plan = [R.DELAY if (p, d) == R.DELAY else (side * state.cap + p, d) for p, d in entry["plan"]]
            try:
                R.validate_plan(state, side, plan)
                return plan
            except R.RuleError:
                pass
        if rng.random() < self.random_share * (1.0 - 0.5 * self.confidence()):
            return random_plan(state, side, rng)
        d = self.distribution()
        style = rng.choices(STYLES, [d[s] for s in STYLES])[0]
        low, high = R.required_moves(state, side)
        n = max(low, min(high, int(round(self.moves_mean + rng.choice((-1, 0, 0, 1))))))
        plan = build_plan(ctx or Ctx(state, side), style, rng, moves=n)
        # A learned slot-kind likelihood can reorder only independent orders: preserve dependencies
        # in which one piece first vacates another's planned destination.
        if self.turns >= 3 and rng.random() < 0.35:
            remaining, ordered = plan[:], []
            while remaining:
                available = [mv for mv in remaining if not any(state.pos[other[0]] == mv[1] for other in remaining if other != mv)] or remaining
                weights = [0.5 + self.order_counts[len(ordered)][state.kinds[mv[0]]] for mv in available]
                move = rng.choices(available, weights)[0]
                remaining.remove(move)
                ordered.append(move)
            try:                                                           # a reordering is a guess about habit: keep it only while it is still a legal plan
                R.validate_plan(state, side, ordered)
                plan = ordered
            except R.RuleError:
                pass
        if state.rules.tactical_delays and rng.random() < self.delay_rate:
            variants = R.delay_variants(state, side, plan)
            if variants:
                return rng.choices(variants, [0.5 + self.order_counts[p.index(R.DELAY)][ORDER_KINDS - 1] for p in variants])[0]
        return plan

    def to_json(self) -> dict[str, Any]:
        return {"schema": MODEL_SCHEMA, "rules": R.RULES_VERSION, "brier": self.brier, "openings": self.openings, "centre_rate": self.centre_rate,
                "delay_rate": self.delay_rate, "formation_counts": self.formation_counts, "order_counts": self.order_counts, "army_counts": self.army_counts,
                "deployment_stats": self.deployment_stats, "brier_raw": self.brier_raw, "beta": self.beta, "shift_stat": self.shift_stat, "shifts": self.shifts,
                "counts": {k: round(v, 4) for k, v in self.counts.items()}, "turns": round(self.turns, 3), "games": self.games, "moves_mean": round(self.moves_mean, 3),
                "strategos_rate": round(self.strategos_rate, 4), "onto_enemy_rate": round(self.onto_enemy_rate, 4), "pred_hits": self.pred_hits,
                "pred_total": self.pred_total}

    def view(self) -> dict[str, Any]:
        return {"key": self.key, "games": self.games, "turnsSeen": round(self.turns, 1), "confidence": round(self.confidence(), 3),
                "distribution": {k: round(v, 3) for k, v in self.distribution().items()}, "likelyStyle": self.top_style(), "movesMean": round(self.moves_mean, 2),
                "strategosRate": round(self.strategos_rate, 3), "forecastHits": self.pred_hits, "forecastTotal": self.pred_total,
                "forecastBrier": round(self.brier, 4), "centreRate": round(self.centre_rate, 3), "openingPositions": len(self.openings),
                "delayRate": round(self.delay_rate, 3), "formationCounts": dict(self.formation_counts), "armyCounts": dict(self.army_counts),
                "calibration": {"beta": round(self.beta, 3), "brierRaw": round(self.brier_raw, 4), "brier": round(self.brier, 4)}, "shifts": self.shifts,
                "features": {k: round(v, 3) for k, v in self.features().items()}}

    @staticmethod
    def _opening_key(state: State, side: int) -> str:
        # Public position only; never a pending plan, a match object or a human identity.
        data = (state.rules.fingerprint(), R.ACTION_SCHEMA, state.turn, side, state.key())
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()[:24]

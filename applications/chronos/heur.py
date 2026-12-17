"""Position knowledge shared by the NPC and the SLAI player: what a tile is worth, who can reach it, and a plan builder that turns a *style* (a weighting of
what matters) into a concrete plan. The NPC uses one fixed style per level and nothing else; the SLAI player uses all of them as the vocabulary of its
search, its learner, its opponent model and its tactics library."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

from . import rules as R
from .rules import CAVALRY, Move, Rules, SCORE_VALUE, State, STRATEGOS, VALUE, WARDEN

STYLES = ("core_rush", "core_hold", "hunt", "guard", "contest", "trade", "probe")
STYLE_LABELS = {"core_rush": "Core rush", "core_hold": "Core hold", "hunt": "Strategos hunt", "guard": "Guard the Strategos", "contest": "Contest the core",
                "trade": "Favourable trades", "probe": "Probe and feint"}
STYLE_MOVES = {"core_rush": 5, "core_hold": 3, "hunt": 4, "guard": 3, "contest": 4, "trade": 4, "probe": 3}
FEATURES = ("core", "prog", "risk", "risk_strategos", "hunt", "trade", "guard", "hold", "strategos_move", "deny", "cover")
# weights per style, in FEATURES order
WEIGHTS: dict[str, tuple[float, ...]] = {
    #                core prog risk r_str hunt trade guard hold  s_mv deny cover
    "core_rush":    (3.0, 0.9, 0.7, 5.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.8, 0.0),
    "core_hold":    (2.2, 0.6, 1.0, 6.0, 0.0, 0.2, 0.2, 3.0, 0.4, 0.4, 0.2),
    "hunt":         (0.4, 0.3, 0.35, 4.5, 1.7, 0.9, 0.0, 0.0, 0.2, 0.0, 0.0),
    "guard":        (0.6, 0.2, 1.0, 8.0, 0.0, 0.5, 1.4, 1.2, 0.6, 0.2, 0.7),
    "contest":      (1.4, 0.8, 0.35, 4.5, 0.1, 1.3, 0.0, 0.0, 0.0, 1.6, 0.0),
    "trade":        (0.7, 0.3, 0.1, 4.5, 0.4, 2.2, 0.0, 0.0, 0.0, 0.5, 0.0),
    "probe":        (0.6, 0.6, 0.6, 5.0, 0.6, 0.4, 0.2, 0.0, 0.0, 0.2, 0.0),
}
NOISE = {"core_rush": 0.35, "core_hold": 0.3, "hunt": 0.4, "guard": 0.3, "contest": 0.4, "trade": 0.4, "probe": 1.1}


@lru_cache(maxsize=None)
def manhattan_table(size: int) -> tuple[tuple[int, ...], ...]:
    n = size * size
    return tuple(tuple(abs(a // size - b // size) + abs(a % size - b % size) for b in range(n)) for a in range(n))


class Ctx:
    """Facts about a position for one side, computed once and read by every move score."""

    __slots__ = ("state", "side", "foe", "size", "rules", "centre", "dist", "man", "foe_attack", "own_attack", "foe_strategos", "own_strategos", "dests", "alive",
                 "foe_alive")

    def __init__(self, state: State, side: int) -> None:
        self.state, self.side, self.foe, self.rules, self.size = state, side, 1 - side, state.rules, state.rules.size
        size = self.size
        self.centre = self.rules.mid * size + self.rules.mid
        self.man = manhattan_table(size)
        self.dist = self.man[self.centre]
        self.alive = state.alive(side)
        self.foe_alive = state.alive(self.foe)
        self.foe_attack = self._attack_counts(self.foe_alive)
        self.own_attack = self._attack_counts(self.alive)
        sf, so = state.strategos(self.foe), state.strategos(side)
        self.foe_strategos, self.own_strategos = state.pos[sf], state.pos[so]
        self.dests = {p: R.legal_destinations(state, p) for p in self.alive}

    def _attack_counts(self, pieces: Sequence[int]) -> list[int]:
        out = [0] * (self.size * self.size)
        st = self.state
        cap, cell = st.cap, st.cell
        for p in pieces:
            side = p // cap
            for d, path in R.reach(self.size, st.kinds[p], st.pos[p]):
                if path and any(cell[t] >= 0 and cell[t] // cap != side for t in path):          # an enemy on any crossed tile blocks the move
                    continue
                if cell[d] >= 0 and cell[d] // cap == side:
                    continue
                out[d] += 1
        return out


CAVALRY_DENY = True            # the Cavalry's small bonus for standing on an empty core tile (a switch so the benchmarks can measure what it contributes)


def move_features(ctx: Ctx, piece: int, dst: int) -> tuple[float, ...]:
    st, rules = ctx.state, ctx.rules
    src = st.pos[piece]
    kind = st.kinds[piece]
    val = VALUE[kind]                                           # material at stake
    score = SCORE_VALUE[kind]                                   # what the piece earns on the core (a Cavalry earns nothing)
    core = float(score * (R.modifier(rules, dst) - R.modifier(rules, src)))
    foe_side = ctx.foe
    cap = st.cap
    prog = float(ctx.dist[src] - ctx.dist[dst])
    threatened = ctx.foe_attack[dst]
    risk = float(min(threatened, 2) * val) if kind != STRATEGOS else 0.0
    risk_s = float(min(threatened, 3)) if kind == STRATEGOS else 0.0
    here = ctx.foe_attack[src]
    if kind == STRATEGOS and here:
        risk_s -= float(min(here, 3)) * 0.8                      # leaving a reached tile is worth something: staying is the risk
    hunt = float(ctx.man[src][ctx.foe_strategos] - ctx.man[dst][ctx.foe_strategos]) if ctx.foe_strategos >= 0 and kind != STRATEGOS else 0.0
    occupant = st.cell[dst]
    trade = float(VALUE[st.kinds[occupant]] - val) if occupant >= 0 and occupant // cap == foe_side else 0.0
    if occupant >= 0 and occupant // cap == foe_side and kind == STRATEGOS:
        trade = -9.0
    guard = 0.0
    if ctx.own_strategos >= 0 and kind != STRATEGOS:
        guard = float(ctx.man[src][ctx.own_strategos] - ctx.man[dst][ctx.own_strategos]) * (1.0 if ctx.foe_attack[ctx.own_strategos] or ctx.foe_alive else 0.0)
    hold = -1.0 if score and R.in_core(rules, src) else 0.0     # only a scoring piece loses by leaving the core
    s_move = -1.0 if kind == STRATEGOS else 0.0
    deny = 0.0
    if occupant >= 0 and occupant // cap == foe_side and R.in_core(rules, dst):
        deny = float(SCORE_VALUE[st.kinds[occupant]] * R.modifier(rules, dst)) / 2.0
    elif CAVALRY_DENY and kind == CAVALRY and occupant < 0 and R.in_core(rules, dst) and not R.in_core(rules, src):
        deny = float(R.modifier(rules, dst)) / 2.0              # a Cavalry cannot score but its body denies the tile (a heuristic, to be validated by play)
    cover = 0.0
    if kind != STRATEGOS and ctx.own_strategos >= 0:
        cover = 1.0 if ctx.man[dst][ctx.own_strategos] <= 2 and ctx.own_attack[dst] >= 1 else 0.0
    return (core, prog, -risk, -risk_s, hunt, trade, guard, hold, s_move, deny, cover)


def score_move(ctx: Ctx, style: str, piece: int, dst: int) -> float:
    w = WEIGHTS[style]
    f = move_features(ctx, piece, dst)
    total = sum(a * b for a, b in zip(w, f))
    occupant = ctx.state.cell[dst]
    if occupant >= 0 and occupant // ctx.state.cap == ctx.side:
        total -= 6.0                                              # a friend is standing there: the move would be cancelled
    return total


def plan_stats(state: State, side: int, plan: Sequence[Move]) -> dict[str, float]:
    """What a plan *does*, in plain numbers (used to read an opponent's revealed plan, and in the explanation shown after a turn)."""
    delays = sum(R.is_delay(m) for m in plan)
    plan = R.movement_orders(plan)
    ctx = Ctx(state, side)
    core = prog = hunt = trade = 0.0
    strategos_moves = onto_enemy = 0
    for piece, dst in plan:
        f = move_features(ctx, piece, dst)
        core += f[0]
        prog += f[1]
        hunt += f[4]
        trade += f[5] if f[5] else 0.0
        if state.kinds[piece] == STRATEGOS:
            strategos_moves += 1
        occ = state.cell[dst]
        if occ >= 0 and occ // state.cap != side:
            onto_enemy += 1
    n = max(1, len(plan))
    return {"moves": float(len(plan)), "delays": float(delays), "core": core, "prog": prog / n, "hunt": hunt, "trade": trade, "strategos": float(strategos_moves), "onto_enemy": float(onto_enemy)}


PROBE_FIT = 0.30         # below this share of its moves explained by the best style's own noise-free plan, a plan is read as ``probe`` (see ``classify_plan``)


def classify_plan(state: State, side: int, plan: Sequence[Move]) -> str:
    """The style whose own noise-free plan this one most resembles (same piece to the same tile counts most, the same piece or the same tile a little); ties
    go to the style whose weights liked the moves best. That is how an opponent's revealed plan is read: comparing raw scores would favour whichever style has the
    biggest weights, and in the opening several styles all just advance.

    ``probe`` is the *unexplained* category: a plan that no style's reference plan explains (the best one accounts for less than ``PROBE_FIT`` of its moves) is
    read as ``probe``, as is an empty plan. It means "none of the known styles", not "this opponent meant to probe". Measured on synthetic plans
    (``python -m applications.chronos.calibrate_classifier``, docs/CLASSIFIER_CALIBRATION.md): about 1% of plans built by the six styles fall below the threshold and
    about 57% of uniformly random legal plans do; plans built by the ``probe`` style are mostly read as another style (about 7-8% come back as ``probe``)."""
    plan = R.movement_orders(plan)
    if not plan:
        return "probe"
    ctx = Ctx(state, side)
    moves = set(plan)
    pieces = {p for p, _ in plan}
    tiles = {d for _, d in plan}
    rng = random.Random(0)
    best, best_style, best_fit = -1e9, "probe", 0.0
    for style in STYLES:
        if style == "probe":
            continue
        ref = build_plan(ctx, style, rng, noise=0.0, moves=len(plan))
        match = 0.0
        for p, d in ref:
            if (p, d) in moves:
                match += 1.0
            else:
                match += 0.25 * (p in pieces) + 0.25 * (d in tiles)
        liked = sum(score_move(ctx, style, p, d) for p, d in plan) / len(plan)
        # Identical reference plans carry no evidence of a different intent. A raw weight
        # scale must not turn a core rush into a hunt when both prescribe the same opening.
        value = match if match == len(plan) else match + 0.01 * liked
        best_fit = max(best_fit, match / len(plan))
        if value > best:
            best, best_style = value, style
    return "probe" if best_fit < PROBE_FIT else best_style


def build_plan(ctx: Ctx, style: str, rng: random.Random, *, noise: float | None = None, moves: int | None = None) -> list[Move]:
    """A concrete plan for ``ctx.side`` in ``style``: the best-scoring distinct moves, no two to one tile, in slot order (moves that free a tile first,
    the Strategos last unless it is the point)."""
    state = ctx.state
    low, high = R.required_moves(state, ctx.side)
    want = max(low, min(high, moves if moves is not None else STYLE_MOVES[style]))
    jitter = NOISE[style] if noise is None else noise
    best: list[tuple[float, int, int]] = []
    options: dict[int, list[tuple[float, int]]] = {}
    for p in ctx.alive:
        opts = [(score_move(ctx, style, p, d) + rng.gauss(0.0, jitter), d) for d in ctx.dests[p]]
        opts.sort(reverse=True)
        if opts:
            options[p] = opts
            best.append((opts[0][0], p, opts[0][1]))
    best.sort(reverse=True)
    chosen: list[tuple[float, int, int]] = []
    taken: set[int] = set()
    used: set[int] = set()
    for score, p, d in best:
        if len(chosen) >= want:
            break
        for sc, dd in options[p]:
            if dd not in taken:
                chosen.append((sc, p, dd))
                taken.add(dd)
                used.add(p)
                break
    if len(chosen) < low:                                       # every piece must move: fill with the best remaining moves
        for p in ctx.alive:
            if p in used or len(chosen) >= low or p not in options:
                continue
            for sc, dd in options[p]:
                if dd not in taken:
                    chosen.append((sc, p, dd))
                    taken.add(dd)
                    used.add(p)
                    break
    if len(chosen) < low:
        # Distinct destinations are a preference, not a legality condition. A crowded board
        # may force a cancelled move; omitting that piece would violate mandatory movement.
        for p in ctx.alive:
            if p not in used and len(chosen) < low and options.get(p):
                sc, dd = options[p][0]
                chosen.append((sc, p, dd))
                used.add(p)
    # Escape an exposed Strategos before a later-slot attack can make the escape void.
    wanted = {d for _, _, d in chosen}
    threatened = ctx.own_strategos >= 0 and ctx.foe_attack[ctx.own_strategos] > 0
    chosen.sort(key=lambda t: (0 if threatened and state.kinds[t[1]] == STRATEGOS else 1,
                               0 if state.pos[t[1]] in wanted else 1, 1 if state.kinds[t[1]] == STRATEGOS else 0, -t[0]))
    return [(p, d) for _, p, d in chosen]


def random_plan(state: State, side: int, rng: random.Random, moves: int | None = None) -> list[Move]:
    """Any legal plan (the unpredictable part of an opponent model)."""
    low, high = R.required_moves(state, side)
    n = rng.randint(low, high) if moves is None else max(low, min(high, moves))
    pieces = state.alive(side)
    rng.shuffle(pieces)
    plan: list[Move] = []
    taken: set[int] = set()
    for p in pieces:
        if len(plan) >= n:
            break
        destinations = R.legal_destinations(state, p)
        opts = [d for d in destinations if d not in taken] or destinations
        if opts:
            d = rng.choice(opts)
            plan.append((p, d))
            taken.add(d)
    return plan


# ---------------------------------------------------------------------------------------------------------------------------------------- evaluation
def exposure(state: State, side: int, ctx_attack: list[int] | None = None) -> int:
    """How many enemy pieces could land on this side's Strategos tile next slot (the Strategos is lost if it stays and one of them comes)."""
    t = state.pos[state.strategos(side)]
    if t < 0:
        return 0
    size, cap, cell = state.rules.size, state.cap, state.cell
    n = 0
    for p in state.alive(1 - side):
        for d, path in R.reach(size, state.kinds[p], state.pos[p]):
            if path and any(cell[q] >= 0 and cell[q] // cap == side for q in path):
                continue
            if d == t:
                n += 1
                break
    return n


@lru_cache(maxsize=None)
def core_tiles(size: int) -> frozenset[int]:
    r = Rules(size)
    return frozenset(t for t in range(size * size) if R.in_core(r, t))


def next_turn_points(state: State, side: int) -> float:
    """Core points ``side`` could stand on after one more turn if nothing opposed it: what it has plus its best five pieces that can step onto the core."""
    rules = state.rules
    core = core_tiles(rules.size)
    gain = []
    for p in state.alive(side):
        t = state.pos[p]
        if t in core:
            continue
        if not SCORE_VALUE[state.kinds[p]]:
            continue                                            # a Cavalry could stand on the core but would add nothing
        for d, _ in R.reach(rules.size, state.kinds[p], t):
            if d in core:
                gain.append(SCORE_VALUE[state.kinds[p]])
                break
    gain.sort(reverse=True)
    return state.core_points()[side] + sum(gain[:rules.moves_per_turn])


def evaluate(state: State, side: int, outcome: R.Outcome | None = None) -> float:
    """How good the position is for ``side`` in [-1, 1]; a finished game is exactly +1, -1 or 0."""
    if outcome is not None and outcome.kind in ("win", "draw"):
        return 0.0 if outcome.winner is None else (1.0 if outcome.winner == side else -1.0)
    rules = state.rules
    foe = 1 - side
    p = state.core_points()
    win = rules.win_points
    core = max(-1.0, min(1.0, (p[side] - p[foe]) / win))
    near = (1.0 if p[side] >= win - 1 else 0.0) - (1.0 if p[foe] >= win - 1 else 0.0)
    material = (state.material(side) - state.material(foe)) / (13.0 * rules.capacity / 9.0)       # 13 is a full nine-piece army's material
    holder = state.centre_holder()
    centre = 0.0 if holder is None else (1.0 if holder == side else -1.0)
    blocker = state.centre_piece()
    if holder is None and blocker >= 0:                         # a Cavalry on the centre scores nothing but keeps everyone else off it
        centre = 0.35 if blocker // state.cap == side else -0.35
    centre_t = rules.mid * rules.size + rules.mid
    man = manhattan_table(rules.size)[centre_t]
    own = [man[state.pos[q]] for q in state.alive(side)]
    foes = [man[state.pos[q]] for q in state.alive(foe)]
    adv = 0.0
    if own and foes:
        adv = (sum(foes) / len(foes) - sum(own) / len(own)) / rules.size
    safety = 0.0
    if not state.strategoi_gone:
        safety = (min(exposure(state, foe), 3) - min(exposure(state, side), 3)) / 3.0
    race = (min(win, next_turn_points(state, side)) - min(win, next_turn_points(state, foe))) / win
    v = 0.34 * core + 0.10 * near + 0.22 * material + 0.07 * centre + 0.08 * adv + 0.18 * safety + 0.14 * race
    return max(-0.95, min(0.95, v))


# ---------------------------------------------------------------------------------------------------------------------------------------- situation
def situation(state: State, side: int) -> dict[str, Any]:
    """Public facts about the position from ``side``'s seat (everything is on the board; only plans are secret)."""
    rules, foe = state.rules, 1 - side
    p = state.core_points()
    c = state.core_pieces()
    man = manhattan_table(rules.size)[rules.mid * rules.size + rules.mid]
    own, foes = state.alive(side), state.alive(foe)
    potential = R.scoring_potential(state)
    return {"turn": state.turn, "size": rules.size, "own_n": len(own), "foe_n": len(foes), "own_material": state.material(side), "foe_material": state.material(foe),
            "own_points": p[side], "foe_points": p[foe], "own_core": c[side], "foe_core": c[foe], "holder": state.centre_holder(), "side": side,
            "own_exposure": exposure(state, side), "foe_exposure": exposure(state, foe), "own_strategos": state.strategos_alive(side),
            "foe_strategos": state.strategos_alive(foe), "own_progress": (sum(man[state.pos[q]] for q in own) / max(1, len(own))),
            "foe_progress": (sum(man[state.pos[q]] for q in foes) / max(1, len(foes))), "sudden_death": state.sudden_death, "gone": state.strategoi_gone,
            "win": rules.win_points, "max_turns": rules.max_turns, "own_potential": potential[side], "foe_potential": potential[foe],
            "alternative_victory": R.alternative_victory_active(state), "movement_slots": rules.moves_per_turn,
            "tactical_delays": rules.tactical_delays, "max_delays": rules.max_delays,
            "own_formation": state.formations[side], "foe_formation": state.formations[foe], "own_scouts": state.armies[side][0], "foe_scouts": state.armies[foe][0], "own_cavalry": state.armies[side][1],
            "foe_cavalry": state.armies[foe][1], "capacity": rules.capacity, "cavalry_enabled": rules.cavalry}


def situation_tags(sit: dict[str, Any]) -> set[str]:
    """Words describing the position; the tactics library is searched with them."""
    tags: set[str] = set()
    t = sit["turn"]
    tags.add("opening" if t <= 3 else "midgame" if t <= 12 else "endgame")
    if sit.get("alternative_victory"):
        tags.add("first_lead_wins")
        tags.add("endgame")
    else:
        tags.add("normal_scoring")
    if sit["own_points"] > sit["foe_points"]:
        tags.add("ahead_core")
    elif sit["own_points"] < sit["foe_points"]:
        tags.add("behind_core")
    else:
        tags.add("level_core")
    if sit["own_points"] >= sit["win"] - 2:
        tags.add("close_to_winning")
    if sit["foe_points"] >= sit["win"] - 2:
        tags.add("foe_close_to_winning")
    if sit["own_material"] > sit["foe_material"]:
        tags.add("ahead_material")
    elif sit["own_material"] < sit["foe_material"]:
        tags.add("behind_material")
    if sit["own_exposure"]:
        tags.add("strategos_exposed")
    if sit["foe_exposure"]:
        tags.add("foe_strategos_exposed")
    if sit["holder"] == sit["side"]:
        tags.add("own_centre")
    elif sit["holder"] is not None:
        tags.add("foe_centre")
    else:
        tags.add("open_centre")
    if sit["own_n"] < 5:
        tags.add("few_pieces")
    if sit["gone"]:
        tags.add("no_strategoi")
    if sit["sudden_death"]:
        tags.add("sudden_death")
    if t >= sit["max_turns"] - 3:
        tags.add("turn_limit")
    return tags

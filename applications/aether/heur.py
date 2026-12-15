"""Position features and the styles of play built on them. Pure Python: used by the search, the NPCs and the SLAI player alike.

Features are read from one player's point of view. A *style* is a weight vector over the same features, so one search can answer "what is the
best turn for each style" without looking at the board twice; the SLAI learner then chooses between those answers.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, NamedTuple

from . import rules as R

INF = 99
# Path work is counted in half actions so that the queue below stays integral.
_ROTATE_STEP, _EMPTY_COST, _BLOCKED_COST = 2, 3, 7

FEATURES = ("own_path", "foe_path", "own_wells", "foe_wells", "own_well_near", "foe_well_near", "anchored", "resonators", "wells_open_foe", "room",
            "built", "reach")
STYLES = ("balance", "weave", "sever", "harvest", "anchor")
STYLE_LABELS = {"balance": "Balance", "weave": "Weave the path", "sever": "Sever their path", "harvest": "Harvest the wells", "anchor": "Anchor and deny"}
STYLE_NOTES = {
    "balance": "weigh both victories and both threats evenly",
    "weave": "shorten the route from home edge to far edge",
    "sever": "break up the opponent's route",
    "harvest": "walk to the Power Wells and capture them",
    "anchor": "lock tiles that matter and keep the opponent out",
}
#                  own_path foe_path own_wells foe_wells own_near foe_near anchored resonators wells_open_foe room built reach
STYLE_WEIGHTS: dict[str, tuple[float, ...]] = {
    "balance": (1.60, 0.90, 4.0, 4.5, 0.50, 0.45, 0.35, 0.20, 1.0, 0.15, 0.55, 0.40),
    "weave":   (2.60, 0.55, 2.5, 3.0, 0.20, 0.25, 0.60, 0.15, 0.5, 0.15, 0.80, 0.70),
    "sever":   (1.00, 1.90, 2.5, 3.5, 0.20, 0.40, 0.30, 0.15, 0.8, 0.10, 0.40, 0.30),
    "harvest": (0.80, 0.65, 6.5, 4.5, 1.40, 0.55, 0.25, 0.30, 1.4, 0.30, 0.30, 0.20),
    "anchor":  (1.30, 0.90, 4.0, 5.5, 0.35, 0.80, 1.20, 0.05, 1.8, 0.10, 0.40, 0.30),
}


def _side_costs(tile: int, player: int) -> tuple[int, ...]:
    """The work (half actions) to make ``tile`` carry ``player``'s route between each pair of sides, indexed by the 4-bit pair."""
    out = [INF] * 16
    for need in range(16):
        if not tile:
            out[need] = _EMPTY_COST
            continue
        kind, turns, colour, lock = R.tile_type(tile), R.tile_turns(tile), R.tile_colour(tile), R.tile_lock(tile)
        if colour not in (R.NEUTRAL, player):
            out[need] = INF if lock else _BLOCKED_COST
        elif R.MASKS[kind][turns] & need == need:
            out[need] = 0
        elif lock:
            out[need] = INF
        else:
            quarters = next((k for k in (1, 2, 3) if R.MASKS[kind][(turns + k) % 4] & need == need), None)
            out[need] = quarters * _ROTATE_STEP if quarters else _BLOCKED_COST
    return tuple(out)


_COSTS: dict[tuple[int, int], tuple[int, ...]] = {}


def _costs(tile: int, player: int) -> tuple[int, ...]:
    found = _COSTS.get((tile, player))
    if found is None:
        found = _COSTS[(tile, player)] = _side_costs(tile, player)
    return found


@lru_cache(maxsize=300_000)
def path_cost(board: tuple[int, ...], player: int, architect: int = -1) -> float:
    """An estimate of the actions ``player`` still needs for an edge-to-edge path (0 = complete). Cheapest route, each square counted once.
    With ``architect`` given, an empty square also costs the walk needed to stand next to it (tiles are placed beside the Architect)."""
    home_edge, goal_edge = (R.N, R.S) if player == R.RED else (R.S, R.N)
    goal_row = R.GOAL_ROW[player]
    tables = [_costs(t, player) for t in board]
    if architect >= 0:
        row, col = divmod(architect, R.SIZE)
        for cell, tile in enumerate(board):
            if not tile:
                walk = max(0, abs(cell // R.SIZE - row) + abs(cell % R.SIZE - col) - 1)
                tables[cell] = _WALKED[min(walk, 4)]
    best: dict[int, int] = {}
    buckets: list[list[tuple[int, int]]] = [[] for _ in range(80)]
    for col in range(R.SIZE):
        cell = R.HOME_ROW[player] * R.SIZE + col
        buckets[0].append((cell, home_edge))
        best[cell * 16 + home_edge] = 0
    for cost, bucket in enumerate(buckets):
        for cell, entry in bucket:                                  # zero-cost neighbours are appended while we iterate
            if best.get(cell * 16 + entry) != cost:
                continue
            if cell < 0:                                            # the virtual goal
                return cost / 2
            table = tables[cell]
            if cell // R.SIZE == goal_row:
                total = cost + table[entry | goal_edge]
                if total < 80 and total < best.get(-16, INF):
                    best[-16] = total
                    buckets[total].append((-1, 0))
            for side, nxt in R.NEIGHBOURS[cell]:
                if side == entry:
                    continue
                total = cost + table[entry | side]
                if total >= 80:
                    continue
                key = nxt * 16 + R.OPPOSITE[side]
                if total < best.get(key, INF):
                    best[key] = total
                    buckets[total].append((nxt, R.OPPOSITE[side]))
    return 40.0


_WALKED = tuple(tuple(_EMPTY_COST + walk for _ in range(16)) for walk in range(5))


def path_value(cost: float) -> float:
    """Steeper the closer a path is to completion."""
    return 12.0 / (1.0 + cost / 2.0)


def well_distance(state: R.State, player: int) -> float:
    """Actions to take the next Power Well: walk there, have a coloured tile there, attune. 12 means out of the question."""
    if R.resonators_left(state, player) <= 0 or R.wells_of(state, player) >= R.WELLS_TO_WIN:
        return 12.0
    row, col = divmod(state.pos[player - 1], R.SIZE)
    best = 12.0
    for well in R.WELLS:
        tile = state.board[well]
        if tile and (tile >> 6) & 3:
            continue
        r, c = divmod(well, R.SIZE)
        walk = abs(r - row) + abs(c - col)
        cost = 1.3 * walk + 1.0                                     # moving needs connected tiles, which often takes work
        if not tile:
            cost += 1.0
        elif (tile >> 4) & 3 == R.NEUTRAL:
            cost += 2.5                                             # the grey tile has to be pushed away first
        if cost < best:
            best = cost
    return best


class _Position(NamedTuple):
    """The only parts of a state the features depend on (resonators and wells are read from the board)."""

    board: tuple[int, ...]
    pos: tuple[int, int]


def features(state: R.State, player: int) -> tuple[float, ...]:
    return _features(state.board, state.pos, player)


@lru_cache(maxsize=200_000)                                   # different action orders meet in the same position very often
def _features(board: tuple[int, ...], pos: tuple[int, int], player: int) -> tuple[float, ...]:
    state: Any = _Position(board, pos)
    foe = R.other(player)
    own_wells, foe_wells = R.wells_of(state, player), R.wells_of(state, foe)
    anchored = 0.0
    here = state.pos[player - 1]
    for cell, tile in enumerate(board):
        lock = (tile >> 6) & 3 if tile else 0
        if lock and cell not in R.WELLS and (tile >> 4) & 3 in (R.NEUTRAL, lock):
            anchored += 1.0 if lock == player else -1.0
    mask = R.MASK_OF[board[here]]
    room = sum(1 for side, nxt in R.NEIGHBOURS[here] if mask & side and board[nxt] and R.MASK_OF[board[nxt]] & R.OPPOSITE[side])
    own_net = R.network(board, player)
    own_tiles = sum(1 for t in board if t and (t >> 4) & 3 == player)
    foe_tiles = sum(1 for t in board if t and (t >> 4) & 3 == foe)
    reach_own = max((abs(c // R.SIZE - R.HOME_ROW[player]) + 1 for c in own_net), default=0)
    return (
        path_value(path_cost(board, player, state.pos[player - 1])),
        -path_value(path_cost(board, foe, state.pos[foe - 1])),
        float(own_wells),
        -float(foe_wells),
        (12.0 - well_distance(state, player)) / 3.0,
        -(12.0 - well_distance(state, foe)) / 3.0,
        max(-2.0, min(2.0, anchored)),
        float(R.resonators_left(state, player) - R.resonators_left(state, foe)),
        -1.0 if len(R.WELLS) - own_wells >= R.WELLS_TO_WIN else 0.0,      # two wells of ours shut their well victory
        float(room),
        float(own_tiles - foe_tiles),
        float(reach_own),
    )


def value(feats: tuple[float, ...], weights: tuple[float, ...]) -> float:
    return sum(f * w for f, w in zip(feats, weights))


WIN = 1000.0


def outcome_value(state: R.State, player: int) -> float:
    """The value of a finished state; sooner wins and later losses are worth a little more."""
    if state.winner == R.DRAW:
        return 0.0
    return WIN - state.turn if state.winner == player else -WIN + state.turn


ENDGAME_FROM = 36                    # the turn after which the board adjudication starts to matter


def standing(state: R.State, player: int) -> float:
    """Who the board would be given to at the turn limit (most Power Wells, then longest reach), growing in importance as the limit approaches:
    +1 / -1 on wells, +0.7 / -0.7 on reach, scaled from 0 at ``ENDGAME_FROM`` to 1 at the limit."""
    urgency = min(1.0, max(0.0, (state.turn - ENDGAME_FROM) / (R.MAX_TURNS - ENDGAME_FROM)))
    if not urgency:
        return 0.0
    foe = R.other(player)
    wells = R.wells_of(state, player) - R.wells_of(state, foe)
    if wells:
        return urgency if wells > 0 else -urgency
    reach = R.reach(state.board, player) - R.reach(state.board, foe)
    return 0.7 * urgency * ((reach > 0) - (reach < 0))


def evaluate(state: R.State, player: int, weights: tuple[float, ...] = STYLE_WEIGHTS["balance"]) -> float:
    return outcome_value(state, player) if state.winner else value(features(state, player), weights)


def situation(state: R.State, player: int) -> dict[str, Any]:
    """The facts about the position that reasoning, planning, knowledge and the learner are given."""
    foe = R.other(player)
    return {
        "turn": state.turn, "turns_left": max(0, R.MAX_TURNS - state.turn), "actions": state.left,
        "own_path": path_cost(state.board, player), "foe_path": path_cost(state.board, foe),
        "own_reach": R.reach(state.board, player), "foe_reach": R.reach(state.board, foe),
        "own_wells": R.wells_of(state, player), "foe_wells": R.wells_of(state, foe),
        "own_resonators": R.resonators_left(state, player), "foe_resonators": R.resonators_left(state, foe),
        "own_well_dist": well_distance(state, player), "foe_well_dist": well_distance(state, foe),
        "tiles_left": len(state.deck) - state.placed, "first": state.first == player,
    }


def tags(sit: dict[str, Any]) -> list[str]:
    """Words describing the position, used to look up tactics."""
    out = ["opening" if sit["turn"] <= 6 else "endgame" if sit["turns_left"] <= 10 else "midgame"]
    if sit["own_path"] <= 3:
        out.append("path-near")
    if sit["foe_path"] <= 3:
        out.append("path-threat")
    if sit["own_wells"] >= 2:
        out.append("wells-near")
    if sit["foe_wells"] >= 2:
        out.append("wells-threat")
    if sit["own_wells"] == 1 or sit["foe_wells"] == 1:
        out.append("wells-contested")
    if sit["own_resonators"] <= 1:
        out.append("scarce-resonators")
    if sit["own_path"] + 2 <= sit["foe_path"]:
        out.append("ahead")
    elif sit["foe_path"] + 2 <= sit["own_path"]:
        out.append("behind")
    if sit["tiles_left"] <= 4:
        out.append("board-full")
    return out

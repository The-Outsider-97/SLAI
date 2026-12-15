"""The v2.2 scoreboard, ported: a *score* for how the match was won and *points* (1-100) for how well, signed from the point of view of the screen."""
from __future__ import annotations

import math
from typing import Any

from . import rules as R


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _round(value: float) -> int:
    return math.floor(value + 0.5)                       # as JavaScript's Math.round in the original


def well_tiles(state: R.State, winner: int) -> tuple[int, int]:
    """The winner's captured wells, split into those on the winner's own tiles and those on the opponent's."""
    own = enemy = 0
    for cell in R.WELLS:
        tile = state.board[cell]
        if not tile or R.tile_lock(tile) != winner:
            continue
        colour = R.tile_colour(tile)
        if colour == winner:
            own += 1
        elif colour != R.NEUTRAL:
            enemy += 1
    return own, enemy


def score_of(state: R.State) -> int:
    if state.winner not in R.PLAYERS:
        return 0
    if state.reason == "path":
        return 6
    if state.reason != "wells":
        return 3
    own, enemy = well_tiles(state, state.winner)
    return 3 if own + enemy == 0 else _round(3 + own / (own + enemy) * 2)


def points_of(state: R.State) -> int:
    if state.winner not in R.PLAYERS:
        return 0
    speed = _clamp((24 - state.turn) * 3, 0, 60)
    base = 28 if state.reason == "path" else 16
    own, enemy = well_tiles(state, state.winner)
    control = _clamp(own * 7 - enemy * 3, -10, 20)
    return int(_clamp(_round(base + speed + control + (score_of(state) - 3) * 8), 1, 100))


def viewer_side(seats: dict[int, dict[str, Any]]) -> int:
    """Whose point of view the points are signed from: the person at the screen, or Red when nobody plays."""
    return next((side for side in R.PLAYERS if seats[side]["kind"] == "player"), R.RED)


def match_record(state: R.State, seats: dict[int, dict[str, Any]]) -> dict[str, Any]:
    winner = state.winner
    points = points_of(state)
    if winner in R.PLAYERS and winner != viewer_side(seats):
        points = -points
    return {"turns": state.turn, "rounds": math.ceil(state.turn / 2), "wells": {"red": R.wells_of(state, R.RED), "blue": R.wells_of(state, R.BLUE)},
            "winner": "Draw" if winner == R.DRAW else R.NAMES[winner] if winner else "In Progress", "score": score_of(state), "points": points}

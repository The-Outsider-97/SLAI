"""Small builders for positions used by the tests."""
from __future__ import annotations

from dataclasses import replace

from applications.aether import rules as R


def at(row: int, col: int) -> int:
    return R.cell_at(row, col)


def tile(kind: int, turns: int = 0, colour: int = R.NEUTRAL, lock: int = 0) -> int:
    return R.make_tile(kind, turns, colour, lock)


def vertical(colour: int = R.NEUTRAL, lock: int = 0) -> int:
    return tile(R.STRAIGHT, 0, colour, lock)


def horizontal(colour: int = R.NEUTRAL, lock: int = 0) -> int:
    return tile(R.STRAIGHT, 1, colour, lock)


def position(tiles: dict[tuple[int, int], int], *, red: tuple[int, int], blue: tuple[int, int], active: int = R.RED, **changes) -> R.State:
    """A position holding exactly ``tiles``; the architects' squares must be among them."""
    board = [0] * R.CELLS
    for (row, col), value in tiles.items():
        board[at(row, col)] = value
    state = R.State(board=tuple(board), pos=(at(*red), at(*blue)), deck=R.make_deck(7), active=active, first=active)
    assert board[state.pos[0]] and board[state.pos[1]], "architects stand on tiles"
    return replace(state, seen=(state.key(),), **changes)

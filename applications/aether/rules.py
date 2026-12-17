"""The rules of Aether Shift: the only place where a move is judged. Pure Python, no I/O, no SLAI.

``docs/RULES.md`` states the same rules in words, including every difference from the original v2.2 game and why it was made.

Board encoding
    25 cells in row-major order (row 0 is Red's home edge, row 4 Blue's). A cell is ``0`` (empty) or a packed tile: shape, quarter turns,
    colour (neutral / Red / Blue) and the owner of the resonator locking it. Openings are a 4-bit mask: N=1, E=2, S=4, W=8.

Actions are ``(kind, arg)``: ``arg`` is a cell index, or a shift id for SHIFT (see :func:`shift_id`).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Any, Iterable

RULES_VERSION = 1
SIZE = 5
CELLS = SIZE * SIZE
RED, BLUE, DRAW = 1, 2, 3
PLAYERS = (RED, BLUE)
NEUTRAL = 0
NAMES = {RED: "Red Architect", BLUE: "Blue Architect", NEUTRAL: "neutral"}
COLORS = {NEUTRAL: "neutral", RED: "red", BLUE: "blue"}
HOME_ROW = {RED: 0, BLUE: SIZE - 1}
GOAL_ROW = {RED: SIZE - 1, BLUE: 0}
START = {RED: 2, BLUE: 22}                       # (0,2) and (4,2)
WELLS = (0, 4, 20, 24)
RESONATORS = 4
WELLS_TO_WIN = 3
ACTIONS_PER_TURN = 2
MAX_TURNS = 60                                   # player turns; after the last one the board is adjudicated
REPETITIONS = 3                                  # a position (board, architects, side to move) occurring this often is adjudicated
VISIBLE_TILES = 2                                # upcoming tiles both players may see

STRAIGHT, CURVE, T_JUNCTION, CROSS = range(4)
TYPE_NAMES = ("STRAIGHT", "CURVE", "T_JUNCTION", "CROSS")
SHAPE_WORDS = ("straight", "curve", "T junction", "cross")
DECK_TYPES = (STRAIGHT, CURVE, T_JUNCTION)
N, E, S, W = 1, 2, 4, 8
SIDES = (N, E, S, W)
OPPOSITE = {N: S, E: W, S: N, W: E}
BASE_MASK = (N | S, N | E, E | S | W, N | E | S | W)
ACTION_KINDS = ("PLACE", "SHIFT", "ROTATE", "ADVANCE", "ATTUNE")       # the order of the five action cards
DIRECTIONS = ("down", "up", "right", "left")


def _turned(mask: int, quarters: int) -> int:
    for _ in range(quarters % 4):
        mask = ((mask << 1) | (mask >> 3)) & 15                       # clockwise: N->E->S->W->N
    return mask


MASKS = tuple(tuple(_turned(BASE_MASK[t], r) for r in range(4)) for t in range(4))
PRESENT = 256


def make_tile(kind: int, turns: int = 0, colour: int = NEUTRAL, lock: int = 0) -> int:
    return PRESENT | (kind & 3) | ((turns & 3) << 2) | ((colour & 3) << 4) | ((lock & 3) << 6)


def tile_type(tile: int) -> int:
    return tile & 3


def tile_turns(tile: int) -> int:
    return (tile >> 2) & 3


def tile_colour(tile: int) -> int:
    return (tile >> 4) & 3


def tile_lock(tile: int) -> int:
    return (tile >> 6) & 3


MASK_OF = tuple(MASKS[t & 3][(t >> 2) & 3] if t & PRESENT else 0 for t in range(512))     # openings by packed tile


def other(player: int) -> int:
    return BLUE if player == RED else RED


def rc(cell: int) -> tuple[int, int]:
    return divmod(cell, SIZE)


def cell_at(row: int, col: int) -> int:
    return row * SIZE + col


def cell_name(cell: int) -> str:
    row, col = rc(cell)
    return f"{'ABCDE'[col]}{row + 1}"


def _neighbour(cell: int, side: int) -> int | None:
    row, col = rc(cell)
    row, col = row + (side == S) - (side == N), col + (side == E) - (side == W)
    return cell_at(row, col) if 0 <= row < SIZE and 0 <= col < SIZE else None


NEIGHBOURS = tuple(tuple((side, _neighbour(c, side)) for side in SIDES if _neighbour(c, side) is not None) for c in range(CELLS))


# ------------------------------------------------------------------------------------------------------------------- shifting
def shift_id(axis: str, index: int, step: int) -> int:
    """``axis`` "row" or "col", ``step`` +1 (right / down) or -1 (left / up)."""
    return (0 if axis == "row" else 10) + index * 2 + (0 if step > 0 else 1)


def shift_parts(sid: int) -> tuple[str, int, int]:
    axis = "row" if sid < 10 else "col"
    index, back = divmod(sid % 10, 2)
    return axis, index, -1 if back else 1


def shift_inverse(sid: int) -> int:
    return sid ^ 1


def shift_line(sid: int) -> tuple[int, ...]:
    axis, index, _ = shift_parts(sid)
    return tuple(cell_at(index, c) if axis == "row" else cell_at(c, index) for c in range(SIZE))


SHIFT_IDS = tuple(range(20))
SHIFT_LINES = tuple(shift_line(s) for s in SHIFT_IDS)


def shift_direction(sid: int) -> str:
    axis, _, step = shift_parts(sid)
    return ("right" if step > 0 else "left") if axis == "row" else ("down" if step > 0 else "up")


def click_directions(cell: int) -> tuple[str, ...]:
    """The pushes an edge square offers: always inward from the edge it lies on. A corner offers two."""
    row, col = rc(cell)
    return tuple(d for d, on in (("down", row == 0), ("up", row == SIZE - 1), ("right", col == 0), ("left", col == SIZE - 1)) if on)


def shift_from_click(cell: int, direction: str) -> int | None:
    if direction not in click_directions(cell):
        return None
    row, col = rc(cell)
    if direction in ("down", "up"):
        return shift_id("col", col, 1 if direction == "down" else -1)
    return shift_id("row", row, 1 if direction == "right" else -1)


def shift_entry_cell(sid: int) -> int:
    """The edge square a person clicks to make this shift."""
    axis, index, step = shift_parts(sid)
    end = 0 if step > 0 else SIZE - 1
    return cell_at(index, end) if axis == "row" else cell_at(end, index)


def shifted(board: tuple[int, ...], positions: tuple[int, int], sid: int) -> tuple[tuple[int, ...], tuple[int, int]]:
    """The board and architects after pushing the line one step; what falls off wraps around, architects ride their tiles."""
    line, step = SHIFT_LINES[sid], 1 if sid % 2 == 0 else -1
    out = list(board)
    moved: dict[int, int] = {}
    for i, source in enumerate(line):
        target = line[(i + step) % SIZE]
        out[target] = board[source]
        moved[source] = target
    return tuple(out), (moved.get(positions[0], positions[0]), moved.get(positions[1], positions[1]))


# ------------------------------------------------------------------------------------------------------------------- state
@dataclass(frozen=True)
class State:
    board: tuple[int, ...]
    pos: tuple[int, int]                         # Red architect, Blue architect
    deck: tuple[int, ...]                        # the shapes still to be placed come from here, in order
    active: int = RED
    first: int = RED
    left: int = ACTIONS_PER_TURN
    turn: int = 1
    placed: int = 0
    shifts_prev: tuple[int, ...] = ()            # shifts made in the previous turn (may not be reversed now)
    shifts_now: tuple[int, ...] = ()
    seen: tuple[tuple, ...] = ()                 # position keys at the start of each turn
    winner: int = 0                              # 0 playing, RED, BLUE or DRAW
    reason: str = ""                             # path | wells | limit | repetition | resign
    detail: str = ""                             # for adjudications: wells | reach | even
    win_path: tuple[int, ...] = ()

    def __deepcopy__(self, memo: dict) -> "State":
        return self                              # immutable all the way down: copying it would only cost time

    def position(self, player: int) -> int:
        return self.pos[player - 1]

    def key(self) -> tuple:
        return (self.board, self.pos, self.active)


def make_deck(seed: int, length: int = 18) -> tuple[int, ...]:
    """Shuffled bags holding two of each placeable shape; the board can never take more than ``length`` new tiles."""
    rng = random.Random(f"aether-deck:{seed}")
    out: list[int] = []
    while len(out) < length:
        bag = list(DECK_TYPES) * 2
        rng.shuffle(bag)
        out.extend(bag)
    return tuple(out[:length])


def initial_board() -> tuple[int, ...]:
    board = [0] * CELLS
    board[cell_at(0, 2)] = make_tile(STRAIGHT, 0, RED)
    board[cell_at(4, 2)] = make_tile(STRAIGHT, 0, BLUE)
    board[cell_at(2, 2)] = make_tile(CROSS)
    for (row, col), turns in (((1, 1), 1), ((1, 3), 2), ((3, 1), 0), ((3, 3), 3)):
        board[cell_at(row, col)] = make_tile(CURVE, turns)
    return tuple(board)


def new_game(seed: int = 0, first: int = RED) -> State:
    state = State(board=initial_board(), pos=(START[RED], START[BLUE]), deck=make_deck(seed), active=first, first=first)
    return replace(state, seen=(state.key(),))


def upcoming(state: State, count: int = VISIBLE_TILES) -> tuple[int, ...]:
    return state.deck[state.placed:state.placed + count]


def public_view(state: State, rng: random.Random) -> State:
    """What a player is allowed to know: the visible tiles are kept, the order of the later ones is replaced by a guess."""
    cut = state.placed + VISIBLE_TILES
    hidden = list(state.deck[cut:])
    rng.shuffle(hidden)
    return replace(state, deck=state.deck[:cut] + tuple(hidden))


# ------------------------------------------------------------------------------------------------------------------- queries
def resonators_left(state: State, player: int) -> int:
    return RESONATORS - sum(1 for t in state.board if t and (t >> 6) & 3 == player)


def wells_of(state: State, player: int) -> int:
    return sum(1 for c in WELLS if state.board[c] and (state.board[c] >> 6) & 3 == player)


def usable(tile: int, player: int) -> bool:
    """Whether ``player`` may count this tile in a path: grey tiles and their own."""
    return bool(tile) and (tile >> 4) & 3 in (NEUTRAL, player)


def network(board: tuple[int, ...], player: int) -> dict[int, int | None]:
    """Every tile joined to the player's home edge by their usable tiles, mapped to the tile it was reached from."""
    home, edge = HOME_ROW[player], N if player == RED else S
    parent: dict[int, int | None] = {}
    queue: list[int] = []
    for col in range(SIZE):
        cell = home * SIZE + col
        if usable(board[cell], player) and MASK_OF[board[cell]] & edge:
            parent[cell] = None
            queue.append(cell)
    for cell in queue:                                      # the list grows while we walk it: breadth first
        mask = MASK_OF[board[cell]]
        for side, nxt in NEIGHBOURS[cell]:
            if mask & side and nxt not in parent and usable(board[nxt], player) and MASK_OF[board[nxt]] & OPPOSITE[side]:
                parent[nxt] = cell
                queue.append(nxt)
    return parent


def winning_path(board: tuple[int, ...], player: int) -> tuple[int, ...]:
    """The cells of a complete edge-to-edge path for ``player``, or ``()``."""
    reached = network(board, player)
    goal, edge = GOAL_ROW[player], S if player == RED else N
    for col in range(SIZE):
        cell = goal * SIZE + col
        if cell in reached and MASK_OF[board[cell]] & edge:
            path, at = [], cell
            while at is not None:
                path.append(at)
                at = reached[at]
            return tuple(reversed(path))
    return ()


def reach(board: tuple[int, ...], player: int) -> int:
    """How many rows, counted from home, the player's network covers (0-5)."""
    return max((abs(c // SIZE - HOME_ROW[player]) + 1 for c in network(board, player)), default=0)


def connected(board: tuple[int, ...], a: int, b: int) -> bool:
    if not board[a] or not board[b]:
        return False
    return any(nxt == b and MASK_OF[board[a]] & side and MASK_OF[board[b]] & OPPOSITE[side] for side, nxt in NEIGHBOURS[a])


# ------------------------------------------------------------------------------------------------------------------- legality
def place_error(state: State, cell: int) -> str | None:
    if state.board[cell]:
        return "That square already has a tile."
    if state.placed >= len(state.deck):
        return "There are no tiles left to place."
    if all(nxt != cell for _, nxt in NEIGHBOURS[state.position(state.active)]):
        return "Place on an empty square next to your Architect."
    return None


def rotate_error(state: State, cell: int) -> str | None:
    tile = state.board[cell]
    if not tile:
        return "There is no tile to rotate."
    if (tile >> 6) & 3:
        return "That tile is locked by a resonator."
    if tile & 3 == CROSS:
        return "Rotating a cross changes nothing."
    return None


def shift_error(state: State, sid: int) -> str | None:
    if sid not in SHIFT_IDS:
        return "That is not a row or column push."
    if any((state.board[c] >> 6) & 3 for c in SHIFT_LINES[sid]):
        return "That line holds a locked tile and cannot move."
    if shift_inverse(sid) in state.shifts_prev:
        return "You may not push a line straight back in the turn after your opponent pushed it."
    board, pos = shifted(state.board, state.pos, sid)
    if board == state.board and pos == state.pos:
        return "Pushing that line changes nothing."
    return None


def advance_error(state: State, cell: int) -> str | None:
    here = state.position(state.active)
    if all(nxt != cell for _, nxt in NEIGHBOURS[here]):
        return "Your Architect moves one square at a time."
    if not connected(state.board, here, cell):
        return "The paths do not connect that way."
    return None


def attune_error(state: State, cell: int) -> str | None:
    player = state.active
    if cell != state.position(player):
        return "You can only attune the tile your Architect stands on."
    tile = state.board[cell]
    if not tile:
        return "There is no tile to attune."
    if (tile >> 6) & 3:
        return "That tile already holds a resonator."
    if resonators_left(state, player) <= 0:
        return "You have no resonators left."
    if cell in WELLS and (tile >> 4) & 3 == NEUTRAL:
        return "A grey tile cannot capture a Power Well."
    return None


_ERRORS = {"PLACE": place_error, "ROTATE": rotate_error, "SHIFT": shift_error, "ADVANCE": advance_error, "ATTUNE": attune_error}


def action_error(state: State, action: tuple[str, int]) -> str | None:
    """Why the action is not allowed now, or ``None`` when it is."""
    if state.winner:
        return "The match is over."
    kind, arg = action
    check = _ERRORS.get(kind)
    if check is None:
        return "Unknown action."
    if not isinstance(arg, int) or isinstance(arg, bool) or not 0 <= arg < (len(SHIFT_IDS) if kind == "SHIFT" else CELLS):
        return "That target is off the board."
    return check(state, arg)


def legal_actions(state: State) -> list[tuple[str, int]]:
    if state.winner:
        return []
    board, player = state.board, state.active
    here = state.position(player)
    out: list[tuple[str, int]] = []
    if state.placed < len(state.deck):
        out.extend(("PLACE", nxt) for _, nxt in NEIGHBOURS[here] if not board[nxt])
    out.extend(("SHIFT", s) for s in SHIFT_IDS if shift_error(state, s) is None)
    out.extend(("ROTATE", c) for c, t in enumerate(board) if t and not (t >> 6) & 3 and t & 3 != CROSS)
    mask = MASK_OF[board[here]]
    out.extend(("ADVANCE", nxt) for side, nxt in NEIGHBOURS[here] if mask & side and board[nxt] and MASK_OF[board[nxt]] & OPPOSITE[side])
    if attune_error(state, here) is None:
        out.append(("ATTUNE", here))
    return out


def has_action(state: State) -> bool:
    """Whether anything at all is legal; cheaper than listing everything."""
    if not state.winner and any(t and not (t >> 6) & 3 and t & 3 != CROSS for t in state.board):
        return True
    return bool(legal_actions(state))


# ------------------------------------------------------------------------------------------------------------------- applying
class IllegalAction(ValueError):
    pass


def _moved(state: State, kind: str, arg: int) -> State:
    """The board after the action, before wins and turn order are looked at. The action must be legal."""
    board, pos, placed, shifts_now = state.board, state.pos, state.placed, state.shifts_now
    player = state.active
    if kind == "SHIFT":
        board, pos = shifted(board, pos, arg)
        shifts_now = shifts_now + (arg,)
    elif kind == "ADVANCE":
        pos = (arg, pos[1]) if player == RED else (pos[0], arg)
    else:
        cells = list(board)
        if kind == "PLACE":
            cells[arg] = make_tile(state.deck[placed], 0, player)
            placed += 1
        elif kind == "ROTATE":
            tile = cells[arg]
            cells[arg] = (tile & ~(3 << 2)) | (((((tile >> 2) & 3) + 1) % 4) << 2)
        else:                                               # ATTUNE
            cells[arg] = cells[arg] | (player << 6)
        board = tuple(cells)
    return State(board, pos, state.deck, player, state.first, state.left - 1, state.turn, placed, state.shifts_prev, shifts_now, state.seen)


def adjudicate(state: State, reason: str) -> State:
    """Decide a match that ran out of turns or repeated itself: more wells, else the longer reach, else a draw."""
    for detail, score in (("wells", {p: wells_of(state, p) for p in PLAYERS}), ("reach", {p: reach(state.board, p) for p in PLAYERS})):
        if score[RED] != score[BLUE]:
            return replace(state, winner=RED if score[RED] > score[BLUE] else BLUE, reason=reason, detail=detail)
    return replace(state, winner=DRAW, reason=reason, detail="even")


def _end_turn(state: State) -> State:
    if state.turn >= MAX_TURNS:
        return adjudicate(state, "limit")
    nxt = replace(state, active=other(state.active), left=ACTIONS_PER_TURN, turn=state.turn + 1, shifts_prev=state.shifts_now, shifts_now=())
    key = nxt.key()
    nxt = replace(nxt, seen=nxt.seen + (key,))
    if nxt.seen.count(key) >= REPETITIONS:
        return adjudicate(nxt, "repetition")
    return nxt


def apply(state: State, action: tuple[str, int], *, check: bool = True) -> State:
    """The state after one action: wins are looked for, and the turn passes after the second action."""
    if check:
        error = action_error(state, action)
        if error:
            raise IllegalAction(error)
    after = _moved(state, *action)
    if action[0] in ("PLACE", "ROTATE", "SHIFT"):             # only these change the paths
        for player in (state.active, other(state.active)):    # if one action completes both, the player who acted wins
            path = winning_path(after.board, player)
            if path:
                return replace(after, winner=player, reason="path", win_path=path)
    if after.left > 0 and has_action(after):
        return after
    if wells_of(after, after.active) >= WELLS_TO_WIN:         # wells are counted at the end of your turn
        return replace(after, winner=after.active, reason="wells")
    ended = _end_turn(after)
    for _ in range(2):                                        # a player with nothing legal to do passes
        if ended.winner or has_action(ended):
            break
        ended = _end_turn(ended)
    return ended


def resign(state: State, player: int) -> State:
    if state.winner:
        raise IllegalAction("The match is over.")
    return replace(state, winner=other(player), reason="resign")


def turns_of(state: State) -> Iterable[tuple[tuple[tuple[str, int], ...], State]]:
    """Every way to use the rest of the current turn: ``(actions, resulting state)``."""
    player, turn = state.active, state.turn
    for first in legal_actions(state):
        mid = apply(state, first, check=False)
        if mid.winner or mid.turn != turn or mid.active != player:
            yield (first,), mid
            continue
        for second in legal_actions(mid):
            yield (first, second), apply(mid, second, check=False)


# ------------------------------------------------------------------------------------------------------------------- words
def describe(state: State, action: tuple[str, int]) -> str:
    """One log line for the action, read before it is applied."""
    kind, arg = action
    who = NAMES[state.active]
    if kind == "PLACE":
        shape = SHAPE_WORDS[state.deck[state.placed]] if state.placed < len(state.deck) else "tile"
        return f"{who} placed a {shape} on {cell_name(arg)}."
    if kind == "ROTATE":
        return f"{who} rotated the tile on {cell_name(arg)}."
    if kind == "SHIFT":
        axis, index, _ = shift_parts(arg)
        line = f"row {index + 1}" if axis == "row" else f"column {'ABCDE'[index]}"
        return f"{who} pushed {line} {shift_direction(arg)}."
    if kind == "ADVANCE":
        return f"{who} advanced to {cell_name(arg)}."
    return f"{who} attuned {cell_name(arg)}" + (" and captured the Power Well." if arg in WELLS else ".")


def result_text(state: State) -> str:
    if not state.winner:
        return "In Progress"
    if state.reason == "path":
        return "Edge link established."
    if state.reason == "wells":
        return "Well dominance achieved."
    if state.reason == "resign":
        return "Opponent withdrew."
    why = "Turn limit reached" if state.reason == "limit" else "Position repeated"
    how = {"wells": "decided on Power Wells", "reach": "decided on reach", "even": "nothing separates the Architects"}[state.detail]
    return f"{why}: {how}."


# ------------------------------------------------------------------------------------------------------------------- views and saves
def cell_view(tile: int) -> dict[str, Any] | None:
    if not tile:
        return None
    mask = MASK_OF[tile]
    return {"type": TYPE_NAMES[tile & 3], "rotation": ((tile >> 2) & 3) * 90, "color": COLORS[(tile >> 4) & 3],
            "lock": (tile >> 6) & 3, "open": [bool(mask & s) for s in SIDES]}


def to_dict(state: State) -> dict[str, Any]:
    return {"v": RULES_VERSION, "board": list(state.board), "pos": list(state.pos), "deck": list(state.deck), "active": state.active, "first": state.first,
            "left": state.left, "turn": state.turn, "placed": state.placed, "shiftsPrev": list(state.shifts_prev), "shiftsNow": list(state.shifts_now),
            "seen": [[list(b), list(p), a] for b, p, a in state.seen], "winner": state.winner, "reason": state.reason, "detail": state.detail,
            "winPath": list(state.win_path)}


def _ints(value: Any, low: int, high: int, length: int | None = None) -> tuple[int, ...]:
    if not isinstance(value, list) or (length is not None and len(value) != length):
        raise ValueError("a saved list has the wrong shape")
    if any(not isinstance(x, int) or isinstance(x, bool) or not low <= x <= high for x in value):
        raise ValueError("a saved value is out of range")
    return tuple(value)


def _int(value: Any, low: int, high: int) -> int:
    return _ints([value], low, high)[0]


def _tiles(value: Any) -> tuple[int, ...]:
    board = _ints(value, 0, 511, CELLS)
    if any(t and (not t & PRESENT or (t >> 4) & 3 == 3 or (t >> 6) & 3 == 3) for t in board):
        raise ValueError("a saved tile is not a tile")
    return board


def from_dict(data: Any) -> State:
    """A saved state, checked field by field. Raises ``ValueError`` on anything that could not have come from :func:`to_dict`."""
    try:
        if data["v"] != RULES_VERSION:
            raise ValueError(f"saved under rules version {data['v']!r}, this is version {RULES_VERSION}")
        state = State(
            board=_tiles(data["board"]), pos=_ints(data["pos"], 0, CELLS - 1, 2), deck=_ints(data["deck"], 0, 2), active=_int(data["active"], 1, 2),
            first=_int(data["first"], 1, 2), left=_int(data["left"], 0, ACTIONS_PER_TURN), turn=_int(data["turn"], 1, MAX_TURNS),
            placed=_int(data["placed"], 0, CELLS), shifts_prev=_ints(data["shiftsPrev"], 0, 19), shifts_now=_ints(data["shiftsNow"], 0, 19),
            seen=tuple((_tiles(b), _ints(p, 0, CELLS - 1, 2), _int(a, 1, 2)) for b, p, a in data["seen"]), winner=_int(data["winner"], 0, 3),
            reason=str(data["reason"]), detail=str(data["detail"]), win_path=_ints(data["winPath"], 0, CELLS - 1))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"saved match is incomplete: {type(exc).__name__}: {exc}") from exc
    if state.placed > len(state.deck) or any(not state.board[p] for p in state.pos):
        raise ValueError("saved match is inconsistent: an Architect stands on no tile, or more tiles were placed than exist")
    if any(resonators_left(state, p) < 0 for p in PLAYERS):
        raise ValueError("saved match is inconsistent: too many resonators on the board")
    return state

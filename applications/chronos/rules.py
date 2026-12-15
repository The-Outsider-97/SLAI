"""The rules of Chronos: the one authority on what a move, a clash and a win are. Everything else (the NPC, the SLAI player's search, the server, the tests)
asks this module; nothing re-implements a rule.

Board and pieces
    A square board (9x9; 11x11 and 13x13 are accepted variants), the middle 3x3 is the *core* and its middle tile the *centre* (x2). Each side has nine pieces
    on its home row: always one Strategos and eight others, of which 2 to 7 are Scouts and the rest Wardens (the *army*; Classic is six Scouts and two Wardens,
    ordered Scout Scout Scout Warden Strategos Warden Scout Scout Scout). Five predefined formations and Custom arrange any army.
    Army and formation are privately committed together and simultaneously revealed. Values: Strategos 3, Warden 2, Scout 1.
    Strategos moves one adjacent tile in any of eight directions. A Scout moves up to two tiles orthogonally or one diagonally; a Warden moves one tile orthogonally.

A turn
    Both sides secretly write an ordered plan within a shared immutable limit (3, 4, 5 or 6 slots; default five). A piece is ordered at most once, at least one.
    With fewer pieces than the limit, every surviving piece needs an order. Optional delays (off by default, at most one, never trailing) consume slots, not movements.
    Plans resolve *slot by slot*: slot k reveals and resolves each side's k-th action simultaneously; an explicit delay does not affect the opponent's action.

Resolving one slot (see ``resolve_slot``), in this order for each move
    1. the piece is already gone                           -> *void*       (the move is spent)
    2. a two-tile move across a tile held by an enemy       -> *blocked*    (jumping over an enemy is not allowed; over a friend it is)
    3. the destination holds one of the mover's own pieces  -> *cancelled*  (no friendly elimination: the first piece there stays)
    4. otherwise the piece goes.
    Then: two moves to the same tile eliminate both pieces; a piece landing on an enemy that is *not moving this slot* ("braced") eliminates both; an enemy
    that moves away this slot is not there any more. Whenever a Strategos is eliminated its owner loses the game (the "Strategos exception"); if both
    Strategoi are eliminated in the same slot each player secretly chooses *continue* or *stop* (``mutual_outcome``).

Winning (checked after every slot, in this order)
    Strategos eliminated  ->  annihilation (a side with no piece left; both sides empty is a draw)  ->  five core points. When both sides have five or
    more at once: the side on the centre wins, else the side that used fewer pieces for its points, else a Sudden Death turn (most core points after one
    more full turn wins, equal is a draw). Below the target, if either side's remaining scoring potential is insufficient, the first core-point lead wins.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import math
from typing import Any, Iterable, Sequence

SCOUT, WARDEN, STRATEGOS = 0, 1, 2
KIND_NAMES = ("scout", "warden", "strategos")
VALUE = (1, 2, 3)
LINEUP = (SCOUT, SCOUT, SCOUT, WARDEN, STRATEGOS, WARDEN, SCOUT, SCOUT, SCOUT)
PIECES_PER_SIDE = 9
SIDE_LETTERS = ("A", "B")
SIZES = (9, 11, 13)
RULES_VERSION = "chronos.rules.v4"
# Older documents this version can still open: v3 (every army Classic, no army field) and v2 (also delays off, 1-9 slots). Unfinished ones are migrated, finished ones replay.
MIGRATABLE_VERSIONS = ("chronos.rules.v2", "chronos.rules.v3")
ACTION_SCHEMA = "chronos.plan.v2"
MATCH_MOVE_LIMITS = (3, 4, 5, 6)
FORMATION_NAMES = ("classic", "central_concentration", "distributed_defence", "flank_reinforcement", "strategos_protection", "custom")
FORMATION_LABELS = ("Classic", "Central Concentration", "Distributed Defence", "Flank Reinforcement", "Strategos Protection", "Custom")

# The army: one Strategos, 2..7 Scouts, and the rest of the nine Wardens. Piece identifiers are stable per army (A5/B5 is always the Strategos); *which*
# identifiers are Wardens is decided here and nowhere else. The Classic army (six Scouts) is the original lineup, so every older document reads unchanged.
ARMY_SCOUTS = tuple(range(2, 8))
CLASSIC_SCOUTS = 6
STRATEGOS_INDEX = 4
WARDEN_INDEXES = (3, 5, 2, 6, 1, 7, 0, 8)          # identifiers become Wardens in this order, outward from the Strategos


def validate_scouts(scouts: Any) -> int:
    if type(scouts) is not int or scouts not in ARMY_SCOUTS:
        raise RuleError("army", f"An army has {ARMY_SCOUTS[0]} to {ARMY_SCOUTS[-1]} Scouts, one Strategos and Wardens for the rest (at least one Warden).")
    return scouts


@lru_cache(maxsize=None)
def army_kinds(scouts: int) -> tuple[int, ...]:
    """The kind of each of a side's nine pieces (by identifier) in an army of ``scouts`` Scouts."""
    wardens = PIECES_PER_SIDE - 1 - validate_scouts(scouts)
    kinds = [SCOUT] * PIECES_PER_SIDE
    kinds[STRATEGOS_INDEX] = STRATEGOS
    for index in WARDEN_INDEXES[:wardens]:
        kinds[index] = WARDEN
    return tuple(kinds)


def army_label(scouts: int) -> str:
    return f"{scouts} Scouts · {PIECES_PER_SIDE - 1 - scouts} Wardens · 1 Strategos"


# A predefined formation is where the Strategos stands and the order in which Wardens take the other home-rank columns; the Scouts fill the rest. With two Wardens
# these are exactly the five original layouts. Home-rank columns are numbered 0..8 from the side's own left (see ``formation_tiles`` for how the other side mirrors).
FORMATION_SPECS = {
    "classic": (4, (3, 5, 2, 6, 1, 7, 0, 8)),
    "central_concentration": (5, (3, 4, 2, 6, 1, 7, 0, 8)),
    "distributed_defence": (4, (1, 7, 3, 5, 0, 8, 2, 6)),
    "flank_reinforcement": (4, (0, 8, 1, 7, 2, 6, 3, 5)),
    "strategos_protection": (3, (2, 4, 1, 5, 0, 6, 7, 8)),
}


def formation_pattern(key: str, scouts: int = CLASSIC_SCOUTS) -> tuple[int, ...]:
    """The kinds standing on the nine home-rank columns of formation ``key`` for an army of ``scouts`` Scouts."""
    if key not in FORMATION_SPECS:
        raise RuleError("formation", "Choose a predefined formation or provide a custom deployment.")
    column, order = FORMATION_SPECS[key]
    pattern = [SCOUT] * PIECES_PER_SIDE
    pattern[column] = STRATEGOS
    for index in order[:PIECES_PER_SIDE - 1 - validate_scouts(scouts)]:
        pattern[index] = WARDEN
    return tuple(pattern)


FORMATION_PATTERNS = tuple(formation_pattern(key) for key in FORMATION_NAMES[:-1])      # the Classic army's five layouts (kept for the tests and the learner's schema)
STRATEGOS_DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

CONTINUE, STOP = "continue", "stop"
CHOICES = (CONTINUE, STOP)


class RuleError(ValueError):
    """A plan or choice that breaks a rule; ``code`` is stable (the client and the tests rely on it)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(frozen=True)
class Rules:
    size: int = 9
    moves_per_turn: int = 5
    win_points: int = 5
    max_turns: int = 40                 # an improvement on the printed rules, which have no end for a standoff: see ``adjudicate_turn_limit``
    tactical_delays: bool = False
    max_delays: int = 1

    def __post_init__(self) -> None:
        if type(self.size) is not int or self.size not in SIZES:
            raise RuleError("board_size", f"The board is {', '.join(map(str, SIZES))} tiles wide.")
        if (any(type(v) is not int for v in (self.moves_per_turn, self.win_points, self.max_turns, self.max_delays))
                or not 1 <= self.moves_per_turn <= PIECES_PER_SIDE or not 1 <= self.win_points <= 40 or not 4 <= self.max_turns <= 400
                or type(self.tactical_delays) is not bool or not 0 <= self.max_delays <= 1):
            raise RuleError("rules", "Moves per turn, points to win, the turn limit and the tactical-delay settings must be whole numbers (and true/false for delays) within range.")

    def validate_new_match(self) -> None:
        """New games offer 3..6 slots; historical 1..9-slot documents remain readable and resumable."""
        if self.moves_per_turn not in MATCH_MOVE_LIMITS:
            raise RuleError("movement_limit", "New matches use 3, 4, 5 or 6 movement slots.")

    @lru_cache(maxsize=256)
    def fingerprint(self, version: str = RULES_VERSION) -> str:
        data = (version, ACTION_SCHEMA, self.size, self.moves_per_turn, self.win_points, self.max_turns, self.tactical_delays, self.max_delays)
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()

    @property
    def mid(self) -> int:
        return self.size // 2

    @property
    def offset(self) -> int:
        return (self.size - PIECES_PER_SIDE) // 2

    @property
    def home_rows(self) -> tuple[int, int]:
        return (0, self.size - 1)

    @property
    def core_lo(self) -> int:
        return self.mid - 1

    @property
    def core_hi(self) -> int:
        return self.mid + 1


# ---------------------------------------------------------------------------------------------------------------------------------------- pieces
def owner_of(piece: int) -> int:
    return piece // PIECES_PER_SIDE


def kind_of(piece: int, scouts: int) -> int:
    """The kind of ``piece`` in an army of ``scouts`` Scouts. Code that holds a state reads ``state.kinds[piece]`` instead: the two sides may field different armies."""
    return army_kinds(scouts)[piece % PIECES_PER_SIDE]


def piece_id(piece: int) -> str:
    return f"{SIDE_LETTERS[owner_of(piece)]}{piece % PIECES_PER_SIDE + 1}"


def piece_from_id(text: Any) -> int:
    if isinstance(text, str) and len(text) == 2 and text[0] in SIDE_LETTERS and text[1] in "123456789":
        return SIDE_LETTERS.index(text[0]) * PIECES_PER_SIDE + int(text[1]) - 1
    raise RuleError("piece", f"'{text}' is not a piece (A1..A9 or B1..B9).")


def strategos_of(side: int) -> int:
    return side * PIECES_PER_SIDE + STRATEGOS_INDEX


# ---------------------------------------------------------------------------------------------------------------------------------------- geometry
@lru_cache(maxsize=None)
def reach_table(size: int) -> tuple[tuple[tuple[tuple[int, int], ...], ...], ...]:
    """Geometry indexed by piece kind, then tile. Only Scouts have a crossed middle tile."""
    long_: list[tuple[tuple[int, int], ...]] = []
    short: list[tuple[tuple[int, int], ...]] = []
    strategos: list[tuple[tuple[int, int], ...]] = []
    for r in range(size):
        for c in range(size):
            lo: list[tuple[int, int]] = []
            sh: list[tuple[int, int]] = []
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                r1, c1, r2, c2 = r + dr, c + dc, r + 2 * dr, c + 2 * dc
                if 0 <= r1 < size and 0 <= c1 < size:
                    sh.append((r1 * size + c1, -1))
                    lo.append((r1 * size + c1, -1))
                    if 0 <= r2 < size and 0 <= c2 < size:
                        lo.append((r2 * size + c2, r1 * size + c1))
            for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                r1, c1 = r + dr, c + dc
                if 0 <= r1 < size and 0 <= c1 < size:
                    lo.append((r1 * size + c1, -1))
            long_.append(tuple(lo))
            short.append(tuple(sh))
            strategos.append(tuple(((r + dr) * size + c + dc, -1) for dr, dc in STRATEGOS_DIRECTIONS
                                    if 0 <= r + dr < size and 0 <= c + dc < size))
    return tuple(long_), tuple(short), tuple(strategos)


def reach(size: int, kind: int, cell: int) -> tuple[tuple[int, int], ...]:
    return reach_table(size)[kind][cell]


def middle_of(size: int, kind: int, src: int, dst: int) -> int | None:
    """The tile crossed by the move, ``-1`` when it crosses none, ``None`` when the move is not one the piece can make."""
    for d, mid in reach(size, kind, src):
        if d == dst:
            return mid
    return None


def rc(size: int, cell: int) -> tuple[int, int]:
    return divmod(cell, size)


def in_core(rules: Rules, cell: int) -> bool:
    return modifier(rules, cell) > 0


@lru_cache(maxsize=3)
def modifier_table(size: int) -> tuple[int, ...]:
    mid = size // 2
    return tuple(2 if r == mid and c == mid else int(abs(r - mid) <= 1 and abs(c - mid) <= 1)
                 for r in range(size) for c in range(size))


def modifier(rules: Rules, cell: int) -> int:
    """The core multiplier of a tile: 2 on the centre, 1 elsewhere on the core, 0 outside it."""
    return modifier_table(rules.size)[cell]


# ---------------------------------------------------------------------------------------------------------------------------------------- state
class State:
    """Where every piece is. ``pos[p]`` is the tile of piece ``p`` (or -1 once eliminated); ``cell[t]`` the piece on tile ``t`` (or -1)."""

    __slots__ = ("rules", "pos", "cell", "turn", "strategoi_gone", "sudden_death", "formations", "armies", "kinds")

    def __init__(self, rules: Rules, pos: Sequence[int] | None = None, turn: int = 1, strategoi_gone: bool = False, sudden_death: bool = False,
                 formations: Sequence[str] | None = None, armies: Sequence[int] | None = None) -> None:
        self.rules = rules
        self.formations = tuple(formations or ("classic", "classic"))
        self.armies = tuple(validate_scouts(n) for n in (armies or (CLASSIC_SCOUTS, CLASSIC_SCOUTS)))        # Scouts per side; the kind of every piece follows from it
        if len(self.armies) != 2:
            raise RuleError("army", "Both sides field an army.")
        self.kinds = army_kinds(self.armies[0]) + army_kinds(self.armies[1])
        self.turn, self.strategoi_gone, self.sudden_death = turn, strategoi_gone, sudden_death
        self.cell = [-1] * (rules.size * rules.size)
        if pos is None:
            pos = []
            for side, row in enumerate(rules.home_rows):
                pos.extend(row * rules.size + rules.offset + k for k in range(PIECES_PER_SIDE))
        self.pos = list(pos)
        for p, t in enumerate(self.pos):
            if t >= 0:
                self.cell[t] = p

    @classmethod
    def initial(cls, rules: Rules, deployments: Sequence[Sequence[int]] | None = None, armies: Sequence[int] | None = None) -> "State":
        if deployments is None:
            return cls(rules, armies=armies)
        if len(deployments) != 2:
            raise RuleError("formation", "Both sides must deploy.")
        armies = tuple(armies or (CLASSIC_SCOUTS, CLASSIC_SCOUTS))
        tiles = [validate_formation(rules, side, deployments[side]) for side in (0, 1)]
        return cls(rules, tiles[0] + tiles[1], formations=[identify_formation(rules, s, tiles[s], armies[s]) for s in (0, 1)], armies=armies)

    def copy(self) -> "State":
        other = State.__new__(State)
        other.rules, other.pos, other.cell = self.rules, self.pos[:], self.cell[:]
        other.formations, other.armies, other.kinds = self.formations, self.armies, self.kinds
        other.turn, other.strategoi_gone, other.sudden_death = self.turn, self.strategoi_gone, self.sudden_death
        return other

    # ---- queries
    def alive(self, side: int) -> list[int]:
        base = side * PIECES_PER_SIDE
        return [p for p in range(base, base + PIECES_PER_SIDE) if self.pos[p] >= 0]

    def count(self, side: int) -> int:
        base = side * PIECES_PER_SIDE
        return sum(1 for p in range(base, base + PIECES_PER_SIDE) if self.pos[p] >= 0)

    def strategos_alive(self, side: int) -> bool:
        return self.pos[strategos_of(side)] >= 0

    def kill(self, piece: int) -> None:
        t = self.pos[piece]
        if t >= 0:
            self.cell[t] = -1
            self.pos[piece] = -1

    def place(self, piece: int, tile: int) -> None:
        t = self.pos[piece]
        if t >= 0:
            self.cell[t] = -1
        self.pos[piece] = tile
        self.cell[tile] = piece

    def core_points(self) -> tuple[int, int]:
        pts = [0, 0]
        rules = self.rules
        for p, t in enumerate(self.pos):
            if t >= 0:
                m = modifier(rules, t)
                if m:
                    pts[p // PIECES_PER_SIDE] += VALUE[self.kinds[p]] * m
        return pts[0], pts[1]

    def core_pieces(self) -> tuple[int, int]:
        n = [0, 0]
        for p, t in enumerate(self.pos):
            if t >= 0 and in_core(self.rules, t):
                n[p // PIECES_PER_SIDE] += 1
        return n[0], n[1]

    def centre_holder(self) -> int | None:
        p = self.cell[self.rules.mid * self.rules.size + self.rules.mid]
        return None if p < 0 else owner_of(p)

    def material(self, side: int) -> int:
        return sum(VALUE[self.kinds[p]] for p in self.alive(side))

    def key(self) -> tuple[int, ...]:
        """Where everything is and what it is: two positions are the same only when the armies match as well."""
        return (*self.pos, *self.armies)


# ---------------------------------------------------------------------------------------------------------------------------------------- plans
Move = tuple[int, int]          # (piece, destination tile)
DELAY: Move = (-1, -1)         # explicit temporal action; None continues to mean unused slot


def is_delay(move: Move) -> bool:
    return move == DELAY


def movement_orders(plan: Iterable[Move]) -> list[Move]:
    return [move for move in plan if not is_delay(move)]


def delay_variants(state: State, side: int, plan: Sequence[Move]) -> list[list[Move]]:
    """Every eligible one-delay placement, preserving the movements and their relative order."""
    if not state.rules.tactical_delays or state.rules.max_delays < 1 or DELAY in plan or len(plan) >= state.rules.moves_per_turn:
        return []
    variants = [list(plan[:i]) + [DELAY] + list(plan[i:]) for i in range(len(plan))]
    for candidate in variants:
        validate_plan(state, side, candidate)
    return variants


def required_moves(state: State, side: int) -> tuple[int, int]:
    """(fewest, most) moves a plan of ``side`` may have: up to five, but with fewer than five pieces every piece must move; never an empty plan."""
    n = state.count(side)
    most = min(state.rules.moves_per_turn, n)
    return (n if n < state.rules.moves_per_turn else 1), most


def validate_plan(state: State, side: int, plan: Sequence[Move]) -> None:
    """Raise ``RuleError`` unless ``plan`` is a legal plan for ``side`` from ``state`` (the position at the start of the turn)."""
    if type(side) is not int or side not in (0, 1):
        raise RuleError("side", "Side is 0 or 1.")
    if not isinstance(plan, (list, tuple)) or any(not isinstance(m, tuple) or len(m) != 2 for m in plan):
        raise RuleError("plan", "An ordered plan contains (piece, destination) movement orders or the explicit delay action.")
    low, high = required_moves(state, side)
    if low == 0:
        raise RuleError("no_pieces", "This side has no pieces left.")
    delays = sum(is_delay(move) for move in plan)
    if delays and not state.rules.tactical_delays:
        raise RuleError("delay_disabled", "Tactical delays are disabled for this match.")
    if delays > state.rules.max_delays:
        raise RuleError("delay_limit", f"At most {state.rules.max_delays} tactical delay(s) per turn.")
    if plan and is_delay(plan[-1]):
        raise RuleError("trailing_delay", "A delay must precede a movement order; remove the trailing delay.")
    movements = len(plan) - delays
    if len(plan) > state.rules.moves_per_turn or movements > high:
        raise RuleError("too_many_moves", f"A plan has at most {high} move(s) now.")
    if movements < low:
        raise RuleError("too_few_moves", f"Plan at least {low} move(s)." if low == 1 else f"With {low} pieces left every piece must move ({low} moves).")
    seen: set[int] = set()
    size = state.rules.size
    for piece, dst in plan:
        if (piece, dst) == DELAY:
            continue
        if type(piece) is not int or type(dst) is not int:
            raise RuleError("plan", "Movement orders contain integer piece and tile identifiers.")
        if not 0 <= piece < 2 * PIECES_PER_SIDE or owner_of(piece) != side:
            raise RuleError("not_yours", f"{piece_id(piece) if 0 <= piece < 18 else piece} is not your piece.")
        if state.pos[piece] < 0:
            raise RuleError("eliminated", f"{piece_id(piece)} is no longer on the board.")
        if piece in seen:
            raise RuleError("twice", f"{piece_id(piece)} cannot move twice in one turn.")
        seen.add(piece)
        if not 0 <= dst < size * size or middle_of(size, state.kinds[piece], state.pos[piece], dst) is None:
            raise RuleError("out_of_reach", f"{piece_id(piece)} cannot reach that tile.")


def legal_destinations(state: State, piece: int) -> list[int]:
    """Where ``piece`` could be sent in a plan (any tile within reach: whether the move will succeed is only known when the slot is resolved)."""
    t = state.pos[piece]
    return [] if t < 0 else [d for d, _ in reach(state.rules.size, state.kinds[piece], t)]


# ---------------------------------------------------------------------------------------------------------------------------------------- one slot
# What happened to one side's move in a slot.
MOVED, VOID, BLOCKED, CANCELLED, CLASH, BRACED, IDLE, DELAYED = "moved", "void", "blocked", "cancelled", "clash", "braced", "idle", "delay"


def resolve_slot(state: State, moves: Sequence[Move | None], log: list[dict[str, Any]] | None = None) -> tuple[list[int], list[str]]:
    """Resolve one slot for both sides at once, changing ``state``. ``moves[side]`` is a ``(piece, tile)`` or ``None`` (that side has no move in this slot).
    Returns the eliminated pieces and what happened to each side's move (``MOVED``, ``VOID`` ...). ``log`` (when given) receives one record per move."""
    size = state.rules.size
    status = [IDLE, IDLE]
    go: list[Move | None] = [None, None]
    for side in (0, 1):
        mv = moves[side]
        if mv is None:
            continue
        if is_delay(mv):
            if not state.rules.tactical_delays:
                raise RuleError("delay_disabled", "Tactical delays are disabled for this match.")
            status[side] = DELAYED
            continue
        piece, dst = mv
        src = state.pos[piece]
        if src < 0:
            status[side] = VOID
            continue
        mid = middle_of(size, state.kinds[piece], src, dst)
        if mid is None:                       # cannot happen for a validated plan; treated as spent rather than trusted
            status[side] = VOID
            continue
        if mid >= 0 and state.cell[mid] >= 0 and owner_of(state.cell[mid]) != side:
            status[side] = BLOCKED
            continue
        occupant = state.cell[dst]
        if occupant >= 0 and owner_of(occupant) == side:
            status[side] = CANCELLED
            continue
        go[side] = (piece, dst)
        status[side] = MOVED
    dead: list[int] = []
    origin = [state.pos[m[0]] if m else -1 for m in go]
    a, b = go
    if a is not None and b is not None and a[1] == b[1]:                      # both land on the same tile: both pieces are eliminated
        dead += [a[0], b[0]]
        status[0] = status[1] = CLASH
    else:
        stationary_enemy = [None, None]
        for side in (0, 1):
            g = go[side]
            if g is None:
                continue
            occupant = state.cell[g[1]]
            if occupant >= 0:                                                  # an enemy (a friend would have cancelled the move)
                other = go[1 - side]
                if other is None or other[0] != occupant:                      # it is not moving away this slot: it is braced
                    stationary_enemy[side] = occupant
        for side in (0, 1):
            g = go[side]
            if g is None:
                continue
            braced = stationary_enemy[side]
            if braced is not None:
                dead += [g[0], braced]
                status[side] = BRACED
    dead = list(dict.fromkeys(dead))
    # apply: the movers that survive first leave their tile, then land (so a swap works), then the eliminated are removed
    survivors = [(g, s) for s, g in enumerate(go) if g is not None and g[0] not in dead]
    for g, _ in survivors:
        t = state.pos[g[0]]
        if t >= 0 and state.cell[t] == g[0]:
            state.cell[t] = -1
    for piece in dead:
        t = state.pos[piece]
        if t >= 0 and state.cell[t] == piece:
            state.cell[t] = -1
        state.pos[piece] = -1
    for g, _ in survivors:
        state.pos[g[0]] = g[1]
        state.cell[g[1]] = g[0]
    if log is not None:
        for side in (0, 1):
            mv = moves[side]
            if mv is None:
                continue
            if is_delay(mv):
                log.append({"side": side, "action": "delay", "piece": "delay", "from": None, "to": -1, "outcome": DELAYED, "eliminated": []})
                continue
            log.append({"side": side, "piece": piece_id(mv[0]), "from": origin[side] if origin[side] >= 0 else None, "to": mv[1], "outcome": status[side],
                        "eliminated": [piece_id(p) for p in dead]})
    return dead, status


# ---------------------------------------------------------------------------------------------------------------------------------------- outcomes
@dataclass
class Outcome:
    """How a game ended (or that it must go on): ``winner`` is 0, 1, or None for a draw; ``reason`` is stable text for the log and the client."""

    kind: str                       # "win" | "draw" | "mutual" | "sudden_death"
    winner: int | None = None
    reason: str = ""
    detail: str = ""

    def view(self) -> dict[str, Any]:
        return {"kind": self.kind, "winner": self.winner, "reason": self.reason, "detail": self.detail}


@lru_cache(maxsize=32)
def scoring_multipliers(rules: Rules) -> tuple[int, ...]:
    """Available scoring capacity, ignoring occupancy and access (an optimistic bound)."""
    return tuple(sorted((m for t in range(rules.size ** 2) if (m := modifier(rules, t)) > 0), reverse=True))


def maximum_core_points(state: State, side: int) -> int:
    """Sound upper bound: match the highest surviving values to the highest scoring multipliers.

    For nine pieces and the current core this is surviving material plus its largest value.
    Ignoring enemies, distance and mandatory movement can overestimate, never falsely rule out five.
    Capacity is derived from the rules so additional pieces cannot all occupy the one centre.
    """
    values = sorted((VALUE[state.kinds[p]] for p in state.alive(side)), reverse=True)
    return sum(v * m for v, m in zip(values, scoring_multipliers(state.rules)))


def scoring_potential(state: State) -> tuple[int, int]:
    return maximum_core_points(state, 0), maximum_core_points(state, 1)


def alternative_victory_active(state: State) -> bool:
    return not state.sudden_death and min(scoring_potential(state)) < state.rules.win_points


def check_end(state: State, *, final_slot: bool = True) -> Outcome | None:
    """The result of the position after a slot, or ``None`` when play goes on. See the module text for the order."""
    rules = state.rules
    a0, a1 = state.strategos_alive(0), state.strategos_alive(1)
    if not state.strategoi_gone:
        if not a0 and not a1:
            return Outcome("mutual", None, "mutual_strategos", "Both Strategoi were eliminated in the same slot.")
        if not a0 or not a1:
            w = 1 if not a0 else 0
            return Outcome("win", w, "strategos", "The Strategos was eliminated.")
    n0, n1 = state.count(0), state.count(1)
    if n0 == 0 and n1 == 0:
        return Outcome("draw", None, "wipeout", "Neither side has a piece left on the board.")
    if n0 == 0 or n1 == 0:
        return Outcome("win", 1 if n0 == 0 else 0, "annihilation", "The other side has no piece left.")
    if state.sudden_death:
        return None                                                            # a Sudden Death turn is settled by the points at its end
    p0, p1 = state.core_points()
    win = rules.win_points
    if p0 >= win and p1 >= win:
        holder = state.centre_holder()
        if holder is not None:
            return Outcome("win", holder, "tiebreak_centre", f"Both reached {win} points; the centre decides.")
        c0, c1 = state.core_pieces()
        if c0 != c1:
            return Outcome("win", 0 if c0 < c1 else 1, "tiebreak_fewest", f"Both reached {win} points; fewer pieces used decides ({c0} v {c1}).")
        return Outcome("sudden_death", None, "sudden_death", "Everything is level: one more turn decides it by core points.")
    if p0 >= win:
        return Outcome("win", 0, "core", f"{p0} core points.")
    if p1 >= win:
        return Outcome("win", 1, "core", f"{p1} core points.")
    potential = scoring_potential(state)
    if min(potential) < win and p0 != p1:
        return Outcome("win", 0 if p0 > p1 else 1, "insufficient_scoring_potential",
                       f"At least one side can no longer reach {win} core points (maximum {potential[0]} v {potential[1]}); "
                       f"the first core-point lead wins: {p0} v {p1}.")
    return None


def finish_turn_outcome(state: State, end: Outcome | None, *, was_sudden_death: bool) -> Outcome | None:
    """Authoritative turn boundary, shared by live matches and search simulations."""
    if end is not None and end.kind == "sudden_death":
        state.sudden_death = True
        return None
    if end is not None:
        return end
    if was_sudden_death:
        return settle_sudden_death(state)
    if state.turn >= state.rules.max_turns:
        return adjudicate_turn_limit(state)
    return None


def settle_sudden_death(state: State) -> Outcome:
    """After the Sudden Death turn: the most core points wins, equal is a draw."""
    p0, p1 = state.core_points()
    if p0 == p1:
        return Outcome("draw", None, "sudden_death", f"Sudden Death ended level at {p0} points.")
    return Outcome("win", 0 if p0 > p1 else 1, "sudden_death", f"Sudden Death: {max(p0, p1)} v {min(p0, p1)} core points.")


def adjudicate_turn_limit(state: State) -> Outcome:
    """The printed rules never end a standoff. After ``Rules.max_turns`` turns the game is settled by (in order) core points, the centre, the value of the
    pieces left; equal on all of them is a draw."""
    p0, p1 = state.core_points()
    if p0 != p1:
        return Outcome("win", 0 if p0 > p1 else 1, "turn_limit", f"Turn limit: {p0} v {p1} core points.")
    holder = state.centre_holder()
    if holder is not None:
        return Outcome("win", holder, "turn_limit", "Turn limit: level on points, the centre decides.")
    m0, m1 = state.material(0), state.material(1)
    if m0 != m1:
        return Outcome("win", 0 if m0 > m1 else 1, "turn_limit", f"Turn limit: level on points, more material ({m0} v {m1}).")
    return Outcome("draw", None, "turn_limit", "Turn limit: level on every count.")


def mutual_outcome(choice0: str, choice1: str) -> Outcome | None:
    """Both Strategoi were eliminated in one slot and each player secretly chose to *continue* or to *stop*.

    The printed table labels its columns inconsistently (its key says o = continue, x = stop, but its text says that both continuing means the game goes on and
    that a wipe-out is then a draw). Read together with the rule text, it is: both continue, the game goes on without Strategoi; both stop, a draw; one
    continues and one stops, the player who continued wins (the other conceded). Returns ``None`` when the game goes on."""
    if choice0 not in CHOICES or choice1 not in CHOICES:
        raise RuleError("choice", "Choose 'continue' or 'stop'.")
    if choice0 == CONTINUE and choice1 == CONTINUE:
        return None
    if choice0 == STOP and choice1 == STOP:
        return Outcome("draw", None, "mutual_stop", "Both players stopped after losing their Strategoi.")
    winner = 0 if choice0 == CONTINUE else 1
    return Outcome("win", winner, "mutual_concede", "The other player stopped after both Strategoi were lost.")


# ---------------------------------------------------------------------------------------------------------------------------------------- a whole turn
@dataclass
class TurnResult:
    slots: list[dict[str, Any]] = field(default_factory=list)
    outcome: Outcome | None = None
    next_slot: int = 0                    # the slot to resume from after a mutual-Strategos choice
    finished: bool = True                 # False when the turn is paused for the secret choice


def resolve_turn(state: State, plans: Sequence[Sequence[Move]], *, start_slot: int = 0, log: bool = True) -> TurnResult:
    """Resolve slots ``start_slot..`` of a turn, changing ``state``. Stops early on a result; pauses (``finished=False``) when both Strategoi fall in one slot,
    so the caller can collect the two secret choices and resume with ``start_slot=result.next_slot``."""
    if len(plans) != 2:
        raise RuleError("plan", "Submit one ordered plan for each side.")
    if start_slot == 0:
        for side in (0, 1):
            validate_plan(state, side, plans[side])
    res = TurnResult()
    slots = max(len(plans[0]), len(plans[1]))
    if start_slot > 0:
        # A mutual-Strategos choice resumes the same resolved position, even at the last slot.
        end = check_end(state)
        if end is not None:
            res.outcome, res.next_slot = end, start_slot
            res.finished = end.kind != "mutual"
            return res
    for k in range(start_slot, slots):
        moves = [plans[s][k] if k < len(plans[s]) else None for s in (0, 1)]
        entries: list[dict[str, Any]] | None = [] if log else None
        dead, _ = resolve_slot(state, moves, entries)
        end = check_end(state)
        if log:
            res.slots.append({"slot": k, "moves": entries, "eliminated": [piece_id(p) for p in dead], "points": list(state.core_points()),
                              "scoringPotential": list(scoring_potential(state)), "alternativeVictory": alternative_victory_active(state)})
        if end is not None and end.kind in ("win", "draw"):
            res.outcome, res.next_slot = end, k + 1
            return res
        if end is not None and end.kind == "mutual":
            res.outcome, res.next_slot, res.finished = end, k + 1, False
            return res
        if end is not None and end.kind == "sudden_death":
            res.outcome, res.next_slot = end, k + 1
            return res
    res.next_slot = slots
    return res


def tiles_view(state: State) -> list[dict[str, Any]]:
    return [{"id": piece_id(p), "side": owner_of(p), "kind": KIND_NAMES[state.kinds[p]], "tile": state.pos[p]} for p in range(2 * PIECES_PER_SIDE)]


def parse_plan(state: State, side: int, raw: Any) -> list[Move]:
    """A plan as the client sends it, ``[{"piece": "A5", "to": [row, col]}, ...]``, as ``(piece, tile)`` pairs; raises ``RuleError`` (not validated yet)."""
    if not isinstance(raw, list):
        raise RuleError("plan", "A plan is a list of moves.")
    out: list[Move] = []
    size = state.rules.size
    for item in raw:
        if not isinstance(item, dict):
            raise RuleError("plan", "Every move is an object with 'piece' and 'to'.")
        if item.get("action") == "delay":
            if set(item) - {"action", "piece", "to"} or item.get("piece", "delay") != "delay" or item.get("to", [-1, -1]) != [-1, -1]:
                raise RuleError("plan", "A delay cannot carry a piece movement.")
            out.append(DELAY)
            continue
        if item.get("action", "move") != "move":
            raise RuleError("plan", "Unknown plan action.")
        to = item.get("to")
        if (not isinstance(to, (list, tuple)) or len(to) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in to)
                or not (0 <= to[0] < size and 0 <= to[1] < size)):
            raise RuleError("out_of_reach", "A move goes to a tile [row, column] on the board.")
        out.append((piece_from_id(item.get("piece")), to[0] * size + to[1]))
    return out


def plan_view(size: int, plan: Iterable[Move]) -> list[dict[str, Any]]:
    return [{"action": "delay", "piece": "delay", "to": [-1, -1]} if (p, d) == DELAY else {"piece": piece_id(p), "to": list(divmod(d, size))} for p, d in plan]


# Formation rules belong here, shared by setup, persistence, AI and benchmarks.
def deployment_zone(rules: Rules, side: int) -> tuple[int, ...]:
    if type(side) is not int or side not in (0, 1):
        raise RuleError("side", "Side is 0 or 1.")
    return tuple(rules.home_rows[side] * rules.size + rules.offset + col for col in range(PIECES_PER_SIDE))


def formation_tiles(rules: Rules, side: int, key: str = "classic", scouts: int = CLASSIC_SCOUTS) -> list[int]:
    """The home-rank tile of each of a side's nine pieces (by identifier) in predefined formation ``key`` for an army of ``scouts`` Scouts."""
    if key not in FORMATION_NAMES[:-1]:
        raise RuleError("formation", "Choose a predefined formation or provide a custom deployment.")
    pattern = formation_pattern(key, scouts)
    available = {kind: [i for i, k in enumerate(pattern) if k == kind] for kind in (SCOUT, WARDEN, STRATEGOS)}
    zone = deployment_zone(rules, side)
    # Reflect non-Classic patterns for the opposite side, so local left/right is consistent.
    columns = [available[kind].pop(0) for kind in army_kinds(scouts)]
    return [zone[8 - col if side == 1 and key != "classic" else col] for col in columns]


def validate_formation(rules: Rules, side: int, tiles: Sequence[int]) -> list[int]:
    zone = set(deployment_zone(rules, side))
    if (not isinstance(tiles, (list, tuple)) or len(tiles) != PIECES_PER_SIDE or any(type(t) is not int for t in tiles)
            or len(set(tiles)) != PIECES_PER_SIDE or set(tiles) != zone):
        raise RuleError("formation", "Deploy all nine pieces on distinct tiles of the centred nine-tile home rank.")
    return list(tiles)


def parse_formation(rules: Rules, side: int, raw: Any) -> list[int]:
    if not isinstance(raw, list) or len(raw) != PIECES_PER_SIDE:
        raise RuleError("formation", "A deployment has exactly nine piece positions.")
    tiles = [-1] * PIECES_PER_SIDE
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise RuleError("formation", "Every deployment entry names an existing piece and a tile.")
        if set(item) - {"piece", "to"}:
            raise RuleError("formation", "Deployment entries contain only 'piece' and 'to'; piece types are fixed by the army and the identifiers.")
        p = piece_from_id(item.get("piece"))
        to = item.get("to")
        if owner_of(p) != side or p in seen or not isinstance(to, (list, tuple)) or len(to) != 2 or any(type(t) is not int for t in to):
            raise RuleError("formation", "A deployment must contain each of your nine pieces exactly once.")
        if not (0 <= to[0] < rules.size and 0 <= to[1] < rules.size):
            raise RuleError("formation", "Deployment coordinates are outside the board.")
        seen.add(p)
        tiles[p % PIECES_PER_SIDE] = to[0] * rules.size + to[1]
    return validate_formation(rules, side, tiles)


def formation_view(rules: Rules, side: int, tiles: Sequence[int]) -> list[dict[str, Any]]:
    """A deployment as plan-shaped entries (piece identifier and ``[row, column]``); which piece is what follows from the army."""
    return plan_view(rules.size, [(side * PIECES_PER_SIDE + i, tile) for i, tile in enumerate(validate_formation(rules, side, tiles))])


def identify_formation(rules: Rules, side: int, tiles: Sequence[int], scouts: int = CLASSIC_SCOUTS) -> str:
    # Scout and Warden labels do not change an arrangement's strategic identity.
    kinds = army_kinds(scouts)

    def signature(values: Sequence[int]) -> tuple[tuple[int, int], ...]:
        return tuple(sorted((tile, kinds[i]) for i, tile in enumerate(values)))
    for key in FORMATION_NAMES[:-1]:
        if signature(tiles) == signature(formation_tiles(rules, side, key, scouts)):
            return key
    return "custom"


def plan_complexity(state: State, side: int) -> dict[str, Any]:
    """Exact LEGAL SUBMISSION counts. Execution can cancel orders; these are not reachable-state counts."""
    low, high = required_moves(state, side)
    degrees = [len(legal_destinations(state, p)) for p in state.alive(side)]
    elementary = [1] + [0] * high
    for degree in degrees:
        for k in range(high, 0, -1):
            elementary[k] += degree * elementary[k - 1]
    by_length: dict[int, int] = {}
    plain = delayed = 0
    if degrees:
        for k in range(low, high + 1):
            count = math.factorial(k) * elementary[k]
            plain += count
            placements = k if state.rules.tactical_delays and state.rules.max_delays and k < state.rules.moves_per_turn else 0
            delayed += count * placements
            by_length[k] = by_length.get(k, 0) + count
            if placements:
                by_length[k + 1] = by_length.get(k + 1, 0) + count * placements
    return {"individualOrders": sum(degrees), "movementOnlyPlans": plain, "delayPlans": delayed, "legalPlans": plain + delayed,
            "bySlots": by_length, "movementRange": [low, high], "predefinedFormationPairs": 25,
            "armiesPerSide": len(ARMY_SCOUTS),
            "customPhysicalFormationsByScouts": {n: math.factorial(9) // (math.factorial(n) * math.factorial(8 - n)) for n in ARMY_SCOUTS},
            "interpretation": "Exact submitted plans; cancelled, blocked and eliminated-piece orders remain legal submissions. Not distinct successors."}

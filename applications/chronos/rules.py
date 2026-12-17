"""The rules of Chronos: the one authority on what a move, a clash and a win are. Everything else (the NPC, the SLAI player's search, the server, the tests)
asks this module; nothing re-implements a rule.

Board and pieces
    A square board (9x9, 11x11, 13x13 or 15x15), the middle 3x3 is the *core* and its middle tile the *centre* (x2). A side's army fills its home rank (the two
    home ranks on 15x15): ``Rules.capacity`` pieces, which is the board width, or twice that on 15x15 (9, 11, 13 and 30). Every army has exactly one Strategos,
    2 to 7 Scouts, optionally (13x13 and 15x15, when the match enables them) up to 2 Cavalry, and Wardens for the rest (at least one). Classic on 9x9 is six Scouts
    and two Wardens, ordered Scout Scout Scout Warden Strategos Warden Scout Scout Scout. Five predefined formations and Custom arrange any army. Army and formation
    are privately committed together and simultaneously revealed.
    Material: Strategos 3, Warden 2, Cavalry 2, Scout 1. Core points: Strategos 3, Warden 2, Scout 1, **Cavalry 0** (it may stand on, cross and contest the core and the
    centre, but never scores there and never holds the centre for a tiebreak).
    Strategos moves one adjacent tile in any of eight directions. A Scout moves up to two tiles orthogonally or one diagonally; a Warden one tile orthogonally;
    a Cavalry up to three tiles orthogonally or two diagonally. A move may cross friends but never an enemy (every crossed tile is checked).

A turn
    Both sides secretly write an ordered plan within a shared immutable limit (3, 4, 5 or 6 slots; default five). A piece is ordered at most once, at least one.
    With fewer pieces than the limit, every surviving piece needs an order. Optional delays (off by default, at most one, never trailing) consume slots, not movements.
    Plans resolve *slot by slot*: slot k reveals and resolves each side's k-th action simultaneously; an explicit delay does not affect the opponent's action.

Resolving one slot (see ``resolve_slot``), in this order for each move
    1. the piece is already gone                           -> *void*       (the move is spent)
    2. the move crosses a tile held by an enemy              -> *blocked*    (an enemy cannot be jumped; a friend can)
    3. the destination holds one of the mover's own pieces  -> *cancelled*  (no friendly elimination: the first piece there stays)
    4. otherwise the piece goes.
    Then: two moves to the same tile eliminate both pieces; a piece landing on an enemy that is *not moving this slot* ("braced") eliminates both; an enemy
    that moves away this slot is not there any more. Whenever a Strategos is eliminated its owner loses the game (the "Strategos exception"); if both
    Strategoi are eliminated in the same slot each player secretly chooses *continue* or *stop* (``mutual_outcome``).

Winning (checked after every slot, in this order)
    Strategos eliminated  ->  annihilation (a side with no piece left; both sides empty is a draw)  ->  five core points. When both sides have five or
    more at once: the side holding the centre with a scoring piece wins, else the side that used fewer scoring pieces for its points, else a Sudden Death turn (most core
    points after one more full turn wins, equal is a draw). Below the target, if either side's remaining scoring potential is insufficient, the first core-point lead wins.

Versions
    ``chronos.rules.v5`` (this module) adds capacity, Cavalry and the 15x15 board. Older documents keep their semantics: v2-v4 armies have nine pieces on a
    centred nine-tile home rank on every board (``Rules.capacity == 9``), no Cavalry. They are read, resumed and replayed under those rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import math
import re
from typing import Any, Iterable, Sequence

SCOUT, WARDEN, STRATEGOS, CAVALRY = 0, 1, 2, 3          # the first three keep their historical encodings
KIND_NAMES = ("scout", "warden", "strategos", "cavalry")
VALUE = (1, 2, 3, 2)                                    # material (adjudication and accounting)
SCORE_VALUE = (1, 2, 3, 0)                              # points on the core; the one place that decides whether a piece scores (Cavalry never does)
LINEUP = (SCOUT, SCOUT, SCOUT, WARDEN, STRATEGOS, WARDEN, SCOUT, SCOUT, SCOUT)     # the historical nine-piece line-up (Classic on 9x9)
CLASSIC_PIECES = 9                                      # the original army size; also the capacity of every historical document
MAX_PIECES = 30                                         # the largest army (15x15)
SIDE_LETTERS = ("A", "B")
SIZES = (9, 11, 13, 15)
CAVALRY_SIZES = (13, 15)
CAVALRY_MAX = 2
RULES_VERSION = "chronos.rules.v5"
# Older documents this version can still open: v4 (armies of Scouts and Wardens, nine pieces), v3 (every army Classic, no army field), v2 (also delays off, 1-9 slots).
# Unfinished ones are migrated, finished ones replay; none of them has Cavalry or a capacity above nine.
MIGRATABLE_VERSIONS = ("chronos.rules.v2", "chronos.rules.v3", "chronos.rules.v4")
ACTION_SCHEMA = "chronos.plan.v2"
MATCH_MOVE_LIMITS = (3, 4, 5, 6)
FORMATION_NAMES = ("classic", "central_concentration", "distributed_defence", "flank_reinforcement", "strategos_protection", "custom")
FORMATION_LABELS = ("Classic", "Central Concentration", "Distributed Defence", "Flank Reinforcement", "Strategos Protection", "Custom")
ID_PATTERN = re.compile(r"^([AB])([1-9]|[12][0-9]|30)\Z")        # canonical identifiers only: no leading zeros, no sign, no spaces


def deployment_rows(size: int) -> int:
    """15x15 deploys on two ranks; every other board on one."""
    return 2 if size == 15 else 1


def army_capacity(size: int) -> int:
    """The most pieces one side fields on a board of this width (new matches always use all of it)."""
    return size * deployment_rows(size)


# The army: one Strategos, 2..7 Scouts, 0..2 Cavalry (13x13 and 15x15, when the match enables them) and Wardens for the rest. Piece identifiers are stable per army;
# *which* identifiers have which kind is decided here and nowhere else. The Strategos is identifier number (capacity - 1) // 2 + 1 (A5/B5 in a nine-piece army, so every
# historical document reads unchanged). Wardens take the identifiers nearest the Strategos, Cavalry the two outermost ones, Scouts the rest.
ARMY_SCOUTS = tuple(range(2, 8))
CLASSIC_SCOUTS = 6
Army = tuple[int, int]                                  # (Scouts, Cavalry); Wardens are what is left
CLASSIC_ARMY: Army = (CLASSIC_SCOUTS, 0)


class RuleError(ValueError):
    """A plan or choice that breaks a rule; ``code`` is stable (the client and the tests rely on it)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def validate_scouts(scouts: Any) -> int:
    if type(scouts) is not int or scouts not in ARMY_SCOUTS:
        raise RuleError("army", f"An army has {ARMY_SCOUTS[0]} to {ARMY_SCOUTS[-1]} Scouts, one Strategos and Wardens for the rest (at least one Warden).")
    return scouts


def as_army(value: Any) -> Army:
    """An army as the callers hold it: a pair ``(scouts, cavalry)`` or, for historical documents, just the number of Scouts. Exact integers only."""
    if type(value) is int:
        return (value, 0)
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(type(v) is int for v in value):
        return (value[0], value[1])
    raise RuleError("army", "An army is a number of Scouts and a number of Cavalry (whole numbers).")


def army_key(army: Any) -> str:
    """The army as stable text (``"6/0"``: Scouts/Cavalry): the key of the opponent model's army and deployment records."""
    scouts, cavalry = as_army(army)
    return f"{scouts}/{cavalry}"


def strategos_index(capacity: int) -> int:
    return (capacity - 1) // 2


@lru_cache(maxsize=None)
def outward_order(capacity: int) -> tuple[int, ...]:
    """Identifier indexes by distance from the Strategos, the lower index first on a tie (for nine pieces: 3, 5, 2, 6, 1, 7, 0, 8)."""
    s = strategos_index(capacity)
    order: list[int] = []
    for d in range(1, capacity):
        for i in (s - d, s + d):
            if 0 <= i < capacity:
                order.append(i)
    return tuple(order)


@lru_cache(maxsize=None)
def army_kinds(capacity: int, scouts: int, cavalry: int = 0) -> tuple[int, ...]:
    """The kind of each of a side's ``capacity`` pieces (by identifier) in an army of ``scouts`` Scouts and ``cavalry`` Cavalry."""
    validate_scouts(scouts)
    if type(cavalry) is not int or not 0 <= cavalry <= CAVALRY_MAX:
        raise RuleError("army", f"An army has {0} to {CAVALRY_MAX} Cavalry.")
    if type(capacity) is not int or not CLASSIC_PIECES <= capacity <= MAX_PIECES:
        raise RuleError("army", "An army fills its home ranks: 9 to 30 pieces.")
    wardens = capacity - 1 - scouts - cavalry
    if wardens < 1:
        raise RuleError("army", f"A {capacity}-piece army needs one Strategos, at least one Warden, {scouts} Scouts and {cavalry} Cavalry in total: that is too many.")
    kinds = [SCOUT] * capacity
    kinds[strategos_index(capacity)] = STRATEGOS
    order = outward_order(capacity)
    for i in order[:wardens]:
        kinds[i] = WARDEN
    rest = sorted(order[wardens:])                       # the outer identifiers: Cavalry takes the two extremes (first the lowest), the Scouts what lies between
    for n in range(cavalry):
        kinds[rest.pop(0) if n % 2 == 0 else rest.pop()] = CAVALRY
    return tuple(kinds)


def army_label(capacity: int, army: Any) -> str:
    scouts, cavalry = as_army(army)
    text = f"{scouts} Scouts · {capacity - 1 - scouts - cavalry} Wardens · 1 Strategos"
    return text + (f" · {cavalry} Cavalry" if cavalry else "")


# A predefined formation on a nine-piece home rank is where the Strategos stands and the order in which Wardens take the other columns; the Scouts fill the rest. With two
# Wardens these are exactly the five original layouts. Home-rank columns are numbered 0..8 from the side's own left (see ``formation_tiles`` for how the other side
# mirrors). Wider or deeper home ranks use ``_general_slots`` (the same intent as a rule, not a table).
FORMATION_SPECS = {
    "classic": (4, (3, 5, 2, 6, 1, 7, 0, 8)),
    "central_concentration": (5, (3, 4, 2, 6, 1, 7, 0, 8)),
    "distributed_defence": (4, (1, 7, 3, 5, 0, 8, 2, 6)),
    "flank_reinforcement": (4, (0, 8, 1, 7, 2, 6, 3, 5)),
    "strategos_protection": (3, (2, 4, 1, 5, 0, 6, 7, 8)),
}


def formation_pattern(key: str, scouts: int = CLASSIC_SCOUTS) -> tuple[int, ...]:
    """The kinds standing on the nine home-rank columns of formation ``key`` for a nine-piece army of ``scouts`` Scouts (the historical layouts)."""
    if key not in FORMATION_SPECS:
        raise RuleError("formation", "Choose a predefined formation or provide a custom deployment.")
    column, order = FORMATION_SPECS[key]
    pattern = [SCOUT] * CLASSIC_PIECES
    pattern[column] = STRATEGOS
    for index in order[:CLASSIC_PIECES - 1 - validate_scouts(scouts)]:
        pattern[index] = WARDEN
    return tuple(pattern)


FORMATION_PATTERNS = tuple(formation_pattern(key) for key in FORMATION_NAMES[:-1])      # the Classic army's five layouts (kept for the tests and the learner's schema)
STRATEGOS_DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
ORTHOGONAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
# Straight-line reach by kind: (orthogonal range, diagonal range); the Strategos uses its own eight-direction order. Cavalry goes one tile farther than a Scout.
KIND_RANGES = ((2, 1), (1, 0), (1, 1), (3, 2))

CONTINUE, STOP = "continue", "stop"
CHOICES = (CONTINUE, STOP)


@dataclass(frozen=True)
class Rules:
    size: int = 9
    moves_per_turn: int = 5
    win_points: int = 5
    max_turns: int = 40                 # an improvement on the printed rules, which have no end for a standoff: see ``adjudicate_turn_limit``
    tactical_delays: bool = False
    max_delays: int = 1
    capacity: int = 0                   # pieces per side; 0 = the board's full capacity (new matches). Historical 11x11 and 13x13 documents have nine.
    cavalry: bool = False               # whether the match lets a side field Cavalry (13x13 and 15x15 only); fixed before army selection

    def __post_init__(self) -> None:
        if type(self.size) is not int or self.size not in SIZES:
            raise RuleError("board_size", f"The board is {', '.join(map(str, SIZES))} tiles wide.")
        if (any(type(v) is not int for v in (self.moves_per_turn, self.win_points, self.max_turns, self.max_delays, self.capacity))
                or not 1 <= self.moves_per_turn <= CLASSIC_PIECES or not 1 <= self.win_points <= 40 or not 4 <= self.max_turns <= 400
                or type(self.tactical_delays) is not bool or not 0 <= self.max_delays <= 1 or type(self.cavalry) is not bool):
            raise RuleError("rules", "Moves per turn, points to win, the turn limit and the tactical-delay settings must be whole numbers (and true/false for delays) within range.")
        full = army_capacity(self.size)
        capacity = self.capacity or full
        if capacity != full and not (capacity == CLASSIC_PIECES and self.size in (11, 13)):
            raise RuleError("capacity", f"A {self.size}x{self.size} army has {full} pieces (historical matches on 11x11 and 13x13 have {CLASSIC_PIECES}).")
        object.__setattr__(self, "capacity", capacity)
        if self.cavalry and (self.size not in CAVALRY_SIZES or capacity != full):
            raise RuleError("cavalry", "Cavalry is available on 13x13 and 15x15 matches only.")

    def validate_new_match(self) -> None:
        """New games offer 3..6 slots; historical 1..9-slot documents remain readable and resumable."""
        if self.moves_per_turn not in MATCH_MOVE_LIMITS:
            raise RuleError("movement_limit", "New matches use 3, 4, 5 or 6 movement slots.")

    @lru_cache(maxsize=256)
    def fingerprint(self, version: str = RULES_VERSION) -> str:
        """Identity of the rule set. A historical version hashes exactly what it hashed then (no capacity, no Cavalry), so old caches and models stay recognisable."""
        if version in MIGRATABLE_VERSIONS:
            if self.capacity != CLASSIC_PIECES and self.size != 9 or self.cavalry:
                raise RuleError("version", f"{version} cannot describe this rule set (capacity {self.capacity}, Cavalry {self.cavalry}).")
            data: tuple[Any, ...] = (version, ACTION_SCHEMA, self.size, self.moves_per_turn, self.win_points, self.max_turns, self.tactical_delays, self.max_delays)
        else:
            data = (version, ACTION_SCHEMA, self.size, self.moves_per_turn, self.win_points, self.max_turns, self.tactical_delays, self.max_delays,
                    self.capacity, self.rows, self.cavalry, "cavalry-scores-zero")
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()

    @property
    def mid(self) -> int:
        return self.size // 2

    @property
    def rows(self) -> int:
        """Home ranks per side."""
        return deployment_rows(self.size)

    @property
    def width(self) -> int:
        """Tiles across one home rank that belong to the deployment zone (nine on a historical 11x11 or 13x13, the board's width otherwise)."""
        return self.capacity if self.rows == 1 else self.size

    @property
    def offset(self) -> int:
        return (self.size - self.width) // 2

    @property
    def legacy(self) -> bool:
        """True for the historical nine-piece armies on 11x11 and 13x13."""
        return self.capacity != army_capacity(self.size)

    @property
    def home_rows(self) -> tuple[int, int]:
        return (0, self.size - 1)

    @property
    def core_lo(self) -> int:
        return self.mid - 1

    @property
    def core_hi(self) -> int:
        return self.mid + 1


def army_options(rules: Rules) -> list[Army]:
    """Every legal army for this match, in a fixed order (Scouts, then Cavalry)."""
    cavalry = range(CAVALRY_MAX + 1) if rules.cavalry else range(1)
    return [(s, c) for s in ARMY_SCOUTS for c in cavalry if rules.capacity - 1 - s - c >= 1]


def validate_army(rules: Rules, army: Any) -> Army:
    """The army as an exact ``(scouts, cavalry)`` pair, or ``RuleError``: counts must be integers in range, Cavalry only when the match allows it, Wardens at least one."""
    scouts, cavalry = as_army(army)
    validate_scouts(scouts)
    if not 0 <= cavalry <= CAVALRY_MAX:
        raise RuleError("army", f"An army has 0 to {CAVALRY_MAX} Cavalry.")
    if cavalry and not rules.cavalry:
        raise RuleError("cavalry", "Cavalry is not available in this match.")
    if rules.capacity - 1 - scouts - cavalry < 1:
        raise RuleError("army", f"A {rules.capacity}-piece army needs at least one Warden: {scouts} Scouts and {cavalry} Cavalry leave none.")
    return (scouts, cavalry)


# ---------------------------------------------------------------------------------------------------------------------------------------- pieces
# A piece is numbered ``side * capacity + local index``; identifiers are A1..A<capacity> and B1..B<capacity>. Ownership therefore needs the capacity, never "nine".
def owner_of(piece: int, capacity: int) -> int:
    return piece // capacity


def kind_of(piece: int, scouts: int, capacity: int = CLASSIC_PIECES, cavalry: int = 0) -> int:
    """The kind of ``piece`` in an army of ``scouts`` Scouts. Code that holds a state reads ``state.kinds[piece]`` instead: the two sides may field different armies."""
    return army_kinds(capacity, scouts, cavalry)[piece % capacity]


def piece_id(piece: int, capacity: int) -> str:
    return f"{SIDE_LETTERS[piece // capacity]}{piece % capacity + 1}"


def piece_from_id(text: Any, capacity: int) -> int:
    """The piece an identifier names. Only canonical identifiers of a ``capacity``-piece army are accepted (A1..A30 at most, no leading zeros)."""
    match = ID_PATTERN.match(text) if isinstance(text, str) else None
    if match is None or int(match.group(2)) > capacity:
        raise RuleError("piece", f"'{text}' is not a piece (A1..A{capacity} or B1..B{capacity}).")
    return SIDE_LETTERS.index(match.group(1)) * capacity + int(match.group(2)) - 1


def strategos_of(side: int, capacity: int = CLASSIC_PIECES) -> int:
    return side * capacity + strategos_index(capacity)


# ---------------------------------------------------------------------------------------------------------------------------------------- geometry
@lru_cache(maxsize=None)
def reach_table(size: int) -> tuple[tuple[tuple[tuple[int, tuple[int, ...]], ...], ...], ...]:
    """Geometry indexed by piece kind, then tile: every ``(destination, crossed tiles)`` in a fixed order. Crossed tiles are those strictly between the two ends."""
    tables: list[list[tuple[tuple[int, tuple[int, ...]], ...]]] = [[], [], [], []]
    for r in range(size):
        for c in range(size):
            for kind in (SCOUT, WARDEN, CAVALRY):
                orth, diag = KIND_RANGES[kind]
                entries: list[tuple[int, tuple[int, ...]]] = []
                for dr, dc in ORTHOGONAL:
                    crossed: list[int] = []
                    for dist in range(1, orth + 1):
                        rr, cc = r + dr * dist, c + dc * dist
                        if not (0 <= rr < size and 0 <= cc < size):
                            break
                        entries.append((rr * size + cc, tuple(crossed)))
                        crossed.append(rr * size + cc)
                if diag:
                    for dr, dc in DIAGONAL:
                        crossed = []
                        for dist in range(1, diag + 1):
                            rr, cc = r + dr * dist, c + dc * dist
                            if not (0 <= rr < size and 0 <= cc < size):
                                break
                            entries.append((rr * size + cc, tuple(crossed)))
                            crossed.append(rr * size + cc)
                tables[kind].append(tuple(entries))
            tables[STRATEGOS].append(tuple(((r + dr) * size + c + dc, ()) for dr, dc in STRATEGOS_DIRECTIONS if 0 <= r + dr < size and 0 <= c + dc < size))
    return tuple(tuple(t) for t in tables)


@lru_cache(maxsize=None)
def reach_index(size: int) -> tuple[tuple[dict[int, tuple[int, ...]], ...], ...]:
    """The same geometry as a lookup: ``reach_index(size)[kind][tile][destination]`` is the tuple of crossed tiles (empty for a step), absent when unreachable."""
    return tuple(tuple(dict(entries) for entries in table) for table in reach_table(size))


def reach(size: int, kind: int, cell: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    return reach_table(size)[kind][cell]


def path_of(size: int, kind: int, src: int, dst: int) -> tuple[int, ...] | None:
    """The tiles crossed by the move (``()`` for a single step), ``None`` when it is not a move this kind can make from ``src``."""
    return reach_index(size)[kind][src].get(dst)


def rc(size: int, cell: int) -> tuple[int, int]:
    return divmod(cell, size)


def in_core(rules: Rules, cell: int) -> bool:
    return modifier(rules, cell) > 0


@lru_cache(maxsize=8)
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

    __slots__ = ("rules", "pos", "cell", "turn", "strategoi_gone", "sudden_death", "formations", "armies", "kinds", "cap")

    def __init__(self, rules: Rules, pos: Sequence[int] | None = None, turn: int = 1, strategoi_gone: bool = False, sudden_death: bool = False,
                 formations: Sequence[str] | None = None, armies: Sequence[Any] | None = None) -> None:
        self.rules = rules
        self.cap = cap = rules.capacity
        self.formations = tuple(formations or ("classic", "classic"))
        self.armies = tuple(validate_army(rules, a) for a in (armies or (CLASSIC_ARMY, CLASSIC_ARMY)))        # (Scouts, Cavalry) per side; every piece's kind follows from it
        if len(self.armies) != 2:
            raise RuleError("army", "Both sides field an army.")
        self.kinds = army_kinds(cap, *self.armies[0]) + army_kinds(cap, *self.armies[1])
        self.turn, self.strategoi_gone, self.sudden_death = turn, strategoi_gone, sudden_death
        self.cell = [-1] * (rules.size * rules.size)
        if pos is None:
            pos = formation_tiles(rules, 0, "classic", self.armies[0]) + formation_tiles(rules, 1, "classic", self.armies[1])
        self.pos = list(pos)
        if len(self.pos) != 2 * cap:
            raise RuleError("state", f"A state holds exactly {2 * cap} piece positions.")
        for p, t in enumerate(self.pos):
            if t >= 0:
                self.cell[t] = p

    @classmethod
    def initial(cls, rules: Rules, deployments: Sequence[Sequence[int]] | None = None, armies: Sequence[Any] | None = None) -> "State":
        if deployments is None:
            return cls(rules, armies=armies)
        if len(deployments) != 2:
            raise RuleError("formation", "Both sides must deploy.")
        armies = tuple(validate_army(rules, a) for a in (armies or (CLASSIC_ARMY, CLASSIC_ARMY)))
        tiles = [validate_formation(rules, side, deployments[side]) for side in (0, 1)]
        return cls(rules, tiles[0] + tiles[1], formations=[identify_formation(rules, s, tiles[s], armies[s]) for s in (0, 1)], armies=armies)

    def copy(self) -> "State":
        other = State.__new__(State)
        other.rules, other.cap, other.pos, other.cell = self.rules, self.cap, self.pos[:], self.cell[:]
        other.formations, other.armies, other.kinds = self.formations, self.armies, self.kinds
        other.turn, other.strategoi_gone, other.sudden_death = self.turn, self.strategoi_gone, self.sudden_death
        return other

    # ---- queries
    def owner(self, piece: int) -> int:
        return piece // self.cap

    def strategos(self, side: int) -> int:
        return side * self.cap + (self.cap - 1) // 2

    def alive(self, side: int) -> list[int]:
        base = side * self.cap
        return [p for p in range(base, base + self.cap) if self.pos[p] >= 0]

    def count(self, side: int) -> int:
        base = side * self.cap
        return sum(1 for p in range(base, base + self.cap) if self.pos[p] >= 0)

    def strategos_alive(self, side: int) -> bool:
        return self.pos[self.strategos(side)] >= 0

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
        """Points on the core. Only scoring pieces count: a Cavalry on the centre or anywhere else on the core is worth nothing."""
        pts = [0, 0]
        rules, cap = self.rules, self.cap
        for p, t in enumerate(self.pos):
            if t >= 0:
                m = modifier(rules, t)
                if m:
                    pts[p // cap] += SCORE_VALUE[self.kinds[p]] * m
        return pts[0], pts[1]

    def core_pieces(self) -> tuple[int, int]:
        """Scoring pieces on the core (the fewest-pieces tiebreak); a Cavalry there is not counted."""
        n = [0, 0]
        for p, t in enumerate(self.pos):
            if t >= 0 and SCORE_VALUE[self.kinds[p]] and in_core(self.rules, t):
                n[p // self.cap] += 1
        return n[0], n[1]

    def centre_piece(self) -> int:
        """The piece physically on the centre tile, or -1 (any kind: occupancy for movement and combat)."""
        return self.cell[self.rules.mid * self.rules.size + self.rules.mid]

    def centre_holder(self) -> int | None:
        """The side holding the centre *for scoring and tiebreaks*: the owner of a scoring piece on it. A Cavalry there blocks the tile but holds nothing."""
        p = self.centre_piece()
        return None if p < 0 or not SCORE_VALUE[self.kinds[p]] else p // self.cap

    def material(self, side: int) -> int:
        return sum(VALUE[self.kinds[p]] for p in self.alive(side))

    def key(self) -> tuple[int, ...]:
        """Where everything is and what it is: two positions are the same only when the armies match as well."""
        return (*self.pos, *self.armies[0], *self.armies[1])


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
    """(fewest, most) moves a plan of ``side`` may have: up to the slot limit, but with fewer pieces than slots every piece must move; never an empty plan."""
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
    size, cap = state.rules.size, state.cap
    for piece, dst in plan:
        if (piece, dst) == DELAY:
            continue
        if type(piece) is not int or type(dst) is not int:
            raise RuleError("plan", "Movement orders contain integer piece and tile identifiers.")
        if not 0 <= piece < 2 * cap or piece // cap != side:
            raise RuleError("not_yours", f"{piece_id(piece, cap) if 0 <= piece < 2 * cap else piece} is not your piece.")
        if state.pos[piece] < 0:
            raise RuleError("eliminated", f"{piece_id(piece, cap)} is no longer on the board.")
        if piece in seen:
            raise RuleError("twice", f"{piece_id(piece, cap)} cannot move twice in one turn.")
        seen.add(piece)
        if not 0 <= dst < size * size or path_of(size, state.kinds[piece], state.pos[piece], dst) is None:
            raise RuleError("out_of_reach", f"{piece_id(piece, cap)} cannot reach that tile.")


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
    size, cap = state.rules.size, state.cap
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
        path = path_of(size, state.kinds[piece], src, dst)
        if path is None:                      # cannot happen for a validated plan; treated as spent rather than trusted
            status[side] = VOID
            continue
        # every crossed tile is read from the position at the start of the slot: an enemy that is about to leave still blocks
        if any(state.cell[t] >= 0 and state.cell[t] // cap != side for t in path):
            status[side] = BLOCKED
            continue
        occupant = state.cell[dst]
        if occupant >= 0 and occupant // cap == side:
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
            log.append({"side": side, "piece": piece_id(mv[0], cap), "from": origin[side] if origin[side] >= 0 else None, "to": mv[1], "outcome": status[side],
                        "eliminated": [piece_id(p, cap) for p in dead]})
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

    Only surviving *scoring* pieces count (a Cavalry scores nothing and is left out); their values, highest first, are paired with the core's multipliers, highest
    first: with the standard 3x3 core that is at most nine pieces and the multipliers (2, 1, 1, 1, 1, 1, 1, 1, 1), the centre's x2 used once.
    Ignoring enemies, distance and mandatory movement can overestimate, never falsely rule out five. A side with only Cavalry left has a bound of zero.
    """
    values = sorted((SCORE_VALUE[state.kinds[p]] for p in state.alive(side) if SCORE_VALUE[state.kinds[p]]), reverse=True)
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
    if holder is not None:                                                     # a Cavalry on the centre holds nothing: the tiebreak passes to material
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
            res.slots.append({"slot": k, "moves": entries, "eliminated": [piece_id(p, state.cap) for p in dead], "points": list(state.core_points()),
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
    cap = state.cap
    return [{"id": piece_id(p, cap), "side": p // cap, "kind": KIND_NAMES[state.kinds[p]], "tile": state.pos[p]} for p in range(2 * cap)]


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
        out.append((piece_from_id(item.get("piece"), state.cap), to[0] * size + to[1]))
    return out


def plan_view(rules: Rules, plan: Iterable[Move]) -> list[dict[str, Any]]:
    cap, size = rules.capacity, rules.size
    return [{"action": "delay", "piece": "delay", "to": [-1, -1]} if (p, d) == DELAY else {"piece": piece_id(p, cap), "to": list(divmod(d, size))} for p, d in plan]


# ---------------------------------------------------------------------------------------------------------------------------------------- deployment
# Formation rules belong here, shared by setup, persistence, AI and benchmarks.
def deployment_zone(rules: Rules, side: int) -> tuple[int, ...]:
    """Every tile a side may deploy on, in ascending order: ``capacity`` tiles, all of them used by a full army."""
    if type(side) is not int or side not in (0, 1):
        raise RuleError("side", "Side is 0 or 1.")
    size, rows = rules.size, rules.rows
    ranks = [side * (size - rows) + k for k in range(rows)]
    return tuple(sorted(r * size + rules.offset + col for r in ranks for col in range(rules.width)))


def _slot_tile(rules: Rules, side: int, rank: int, col: int, key: str) -> int:
    """The tile of side-relative slot ``(rank, col)``: rank 0 is the rank facing the enemy, columns run from the side's own left. The second side is a reflection
    (a half-turn on 15x15), which keeps the two armies symmetrical; on a historical nine-piece rank Classic is left as it always was."""
    size, rows, width = rules.size, rules.rows, rules.width
    mirror = side == 1 and (key != "classic" or not rules.legacy and rules.capacity != CLASSIC_PIECES)
    row = (rows - 1 - rank) if side == 0 else size - 1 - (rows - 1 - rank)
    return row * size + rules.offset + ((width - 1 - col) if mirror else col)


def _general_slots(rules: Rules, key: str, army: Army) -> dict[tuple[int, int], int]:
    """Side-relative slot ``(rank, column)`` -> kind for a predefined formation on a home rank wider (or deeper) than nine tiles. The same intent as the nine-tile
    layouts as a rule: the Strategos sits on the rear rank; Wardens take the slots a formation prefers; Cavalry take the outermost slots left (flanks and reserve);
    the Scouts keep the rest. Nothing here requires Cavalry or a fixed composition."""
    rows, width = rules.rows, rules.width
    scouts, cavalry = army
    wardens = rules.capacity - 1 - scouts - cavalry
    mid, centre, back = (width - 1) / 2, width // 2, rows - 1

    def spread(col: int) -> float:
        return abs(col - mid) / mid

    if key == "classic":
        scol, warden_key = centre, lambda r, c: (spread(c), r)
    elif key == "central_concentration":
        scol, warden_key = min(centre + 1, width - 1), lambda r, c: (abs(c - (centre - 0.5)), r)
    elif key == "distributed_defence":
        scol, warden_key = centre, None                                           # Wardens are spread evenly along the whole rank, not gathered anywhere
    elif key == "flank_reinforcement":
        scol, warden_key = centre, lambda r, c: (-spread(c), r)
    elif key == "strategos_protection":
        scol, warden_key = max(centre - 1, 0), lambda r, c: (max(abs(c - max(centre - 1, 0)), abs(r - back)), spread(c), r)
    else:
        raise RuleError("formation", "Choose a predefined formation or provide a custom deployment.")
    slots = [(rank, col) for rank in range(rows) for col in range(width)]
    strategos = (back, scol)
    rest = [s for s in slots if s != strategos]
    if warden_key is None:
        ordered = sorted(rest, key=lambda s: (s[1], s[0]))
        chosen_wardens = [ordered[int((i + 0.5) * len(ordered) / wardens)] for i in range(wardens)] if wardens else []
    else:
        chosen_wardens = sorted(rest, key=lambda s: (*warden_key(*s), s[1]))[:wardens]
    taken = set(chosen_wardens)
    left = [s for s in rest if s not in taken]
    chosen_cavalry = sorted(left, key=lambda s: (-spread(s[1]), s[0], s[1]))[:cavalry]
    layout = {s: SCOUT for s in slots}
    layout[strategos] = STRATEGOS
    for s in chosen_wardens:
        layout[s] = WARDEN
    for s in chosen_cavalry:
        layout[s] = CAVALRY
    return layout


def formation_tiles(rules: Rules, side: int, key: str = "classic", army: Any = CLASSIC_ARMY) -> list[int]:
    """The tile of each of a side's pieces (by identifier) in predefined formation ``key`` for ``army`` (a pair, or just the Scouts for a historical call)."""
    if key not in FORMATION_NAMES[:-1]:
        raise RuleError("formation", "Choose a predefined formation or provide a custom deployment.")
    army = validate_army(rules, army)
    if rules.capacity == CLASSIC_PIECES and rules.rows == 1:                     # the historical nine-tile rank: the original layouts, unchanged
        pattern = formation_pattern(key, army[0])
        layout = {(0, col): kind for col, kind in enumerate(pattern)}
    else:
        layout = _general_slots(rules, key, army)
    available: dict[int, list[tuple[int, int]]] = {kind: [] for kind in KIND_NAMES_INDEX}
    for slot in sorted(layout):
        available[layout[slot]].append(slot)
    return [_slot_tile(rules, side, *available[kind].pop(0), key) for kind in army_kinds(rules.capacity, *army)]


KIND_NAMES_INDEX = (SCOUT, WARDEN, STRATEGOS, CAVALRY)


def validate_formation(rules: Rules, side: int, tiles: Sequence[int]) -> list[int]:
    zone = set(deployment_zone(rules, side))
    n = rules.capacity
    if (not isinstance(tiles, (list, tuple)) or len(tiles) != n or any(type(t) is not int for t in tiles)
            or len(set(tiles)) != n or set(tiles) != zone):
        raise RuleError("formation", f"Deploy all {n} pieces on distinct tiles of the home rank{'s' if rules.rows > 1 else ''} (every tile of the zone is used once).")
    return list(tiles)


def parse_formation(rules: Rules, side: int, raw: Any) -> list[int]:
    n = rules.capacity
    if not isinstance(raw, list) or len(raw) != n:
        raise RuleError("formation", f"A deployment has exactly {n} piece positions.")
    tiles = [-1] * n
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise RuleError("formation", "Every deployment entry names an existing piece and a tile.")
        if set(item) - {"piece", "to"}:
            raise RuleError("formation", "Deployment entries contain only 'piece' and 'to'; piece types are fixed by the army and the identifiers.")
        p = piece_from_id(item.get("piece"), n)
        to = item.get("to")
        if p // n != side or p in seen or not isinstance(to, (list, tuple)) or len(to) != 2 or any(type(t) is not int for t in to):
            raise RuleError("formation", f"A deployment must contain each of your {n} pieces exactly once.")
        if not (0 <= to[0] < rules.size and 0 <= to[1] < rules.size):
            raise RuleError("formation", "Deployment coordinates are outside the board.")
        seen.add(p)
        tiles[p % n] = to[0] * rules.size + to[1]
    return validate_formation(rules, side, tiles)


def formation_view(rules: Rules, side: int, tiles: Sequence[int]) -> list[dict[str, Any]]:
    """A deployment as plan-shaped entries (piece identifier and ``[row, column]``); which piece is what follows from the army."""
    n = rules.capacity
    return plan_view(rules, [(side * n + i, tile) for i, tile in enumerate(validate_formation(rules, side, tiles))])


def identify_formation(rules: Rules, side: int, tiles: Sequence[int], army: Any = CLASSIC_ARMY) -> str:
    # Scout and Warden labels do not change an arrangement's strategic identity.
    army = validate_army(rules, army)
    kinds = army_kinds(rules.capacity, *army)

    def signature(values: Sequence[int]) -> tuple[tuple[int, int], ...]:
        return tuple(sorted((tile, kinds[i]) for i, tile in enumerate(values)))
    for key in FORMATION_NAMES[:-1]:
        if signature(tiles) == signature(formation_tiles(rules, side, key, army)):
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
    cap = state.rules.capacity
    options = army_options(state.rules)
    return {"individualOrders": sum(degrees), "movementOnlyPlans": plain, "delayPlans": delayed, "legalPlans": plain + delayed,
            "bySlots": by_length, "movementRange": [low, high], "predefinedFormationPairs": 25,
            "armiesPerSide": len(options), "capacity": cap,
            "customPhysicalFormationsByArmy": {f"{s}/{c}": math.factorial(cap) // (math.factorial(s) * math.factorial(c) * math.factorial(cap - 1 - s - c))
                                                for s, c in options},
            "interpretation": "Exact submitted plans; cancelled, blocked and eliminated-piece orders remain legal submissions. Not distinct successors."}

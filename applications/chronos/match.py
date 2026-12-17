"""One game of Chronos from the first plan to the last: whose turn it is to plan, what is still secret, how a turn is recorded, and how a game ends.

The match never decides *what* a player plays. Plans arrive from outside (a person through the server, the NPC, the SLAI player) and are validated by
``rules.validate_plan``; the match only keeps them secret until both are in, resolves them with ``rules.resolve_turn`` and records everything a replay needs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from . import rules as R
from .rules import Move, Outcome, Rules, State
from .seeds import LEGACY_STREAM, STREAM

MODES = ("player-slai", "npc-slai", "player-npc", "slai-slai")
MODE_LABELS = {"player-slai": "Player v. SLAI", "npc-slai": "NPC v. SLAI", "player-npc": "Player v. NPC", "slai-slai": "SLAI v. SLAI"}
SEAT_KINDS = ("player", "npc", "slai")
DEPLOYMENT, PLANNING, CHOICE, OVER = "deployment", "planning", "choice", "over"


def seats_for(mode: str, human_side: int = 0, npc_level: str = "veteran") -> list[dict[str, Any]]:
    """Who sits where. In ``player-*`` modes the person sits on ``human_side``; in ``npc-slai`` the NPC sits on it."""
    if mode not in MODES:
        raise R.RuleError("mode", f"The mode is one of {', '.join(MODES)}.")
    if human_side not in (0, 1):
        raise R.RuleError("side", "Side is 0 (Player 1) or 1 (Player 2).")
    first, second = {"player-slai": ("player", "slai"), "npc-slai": ("npc", "slai"), "player-npc": ("player", "npc"), "slai-slai": ("slai", "slai")}[mode]
    out: list[dict[str, Any] | None] = [None, None]
    out[human_side], out[1 - human_side] = {"kind": first}, {"kind": second}
    for seat in out:
        assert seat is not None
        if seat["kind"] == "npc":
            seat["level"] = npc_level
    return [s for s in out if s is not None]


def tile_name(size: int, tile: int) -> str:
    r, c = divmod(tile, size)
    return f"{chr(ord('A') + c)}{r + 1}"


@dataclass
class Match:
    id: str
    mode: str
    rules: Rules
    seats: list[dict[str, Any]]
    seed: int = 0
    state: State = field(init=False)
    phase: str = PLANNING
    plans: list[list[Move] | None] = field(default_factory=lambda: [None, None])
    choices: list[str | None] = field(default_factory=lambda: [None, None])
    history: list[dict[str, Any]] = field(default_factory=list)
    outcome: Outcome | None = None
    created: float = field(default_factory=time.time)
    decisions: list[dict[str, Any]] = field(default_factory=list)      # what the AI seats decided and why, per turn (public only after the turn is resolved)
    _paused: dict[str, Any] | None = None
    rules_version: str = R.RULES_VERSION
    npc_stream: str = STREAM                                           # how the computer seats' randomness is derived (see ``seeds``); older saves say ``LEGACY_STREAM``
    deployments: list[list[int] | None] = field(default_factory=lambda: [None, None])
    army_choices: list[R.Army | None] = field(default_factory=lambda: [None, None])        # (Scouts, Cavalry) per side, committed together with the formation (never in a view before the reveal)
    initial_pos: list[int] | None = None
    migrated_from: str | None = None

    def __post_init__(self) -> None:
        self.state = State.initial(self.rules)
        self.initial_pos = list(self.state.pos)

    def begin_deployment(self) -> None:
        if self.turn != 1 or self.history or self.phase != PLANNING or any(self.plans) or any(d is not None for d in self.deployments) or self.migrated_from:
            raise R.RuleError("phase", "Deployment is only available before the match starts.")
        self.phase, self.deployments, self.army_choices, self.initial_pos = DEPLOYMENT, [None, None], [None, None], None

    def submit_formation(self, side: int, tiles: Sequence[int], army: Any = R.CLASSIC_ARMY) -> None:
        """Commit a side's army (Scouts and Cavalry, the Strategos and Wardens for the rest) and where all its pieces stand. Both are secret until both sides have committed."""
        if self.phase != DEPLOYMENT:
            raise R.RuleError("phase", "Deployment is already finalized.")
        if self.deployments[side] is not None:
            raise R.RuleError("deployment_locked", "Your formation is already committed.")
        clean = R.validate_formation(self.rules, side, tiles)
        army = R.validate_army(self.rules, army)
        self.deployments[side], self.army_choices[side] = clean, army
        if all(d is not None for d in self.deployments):
            # Revalidate both at the reveal boundary. No AI or view ever reads the private list.
            self.state = State.initial(self.rules, self.deployments, self.army_choices)  # type: ignore[arg-type]
            self.initial_pos, self.phase = list(self.state.pos), PLANNING

    # ------------------------------------------------------------------------------------------------------------------ seats
    def kind(self, side: int) -> str:
        return str(self.seats[side]["kind"])

    def person_sides(self) -> list[int]:
        return [s for s in (0, 1) if self.kind(s) == "player"]

    @property
    def turn(self) -> int:
        return self.state.turn

    @property
    def over(self) -> bool:
        return self.phase == OVER

    # ------------------------------------------------------------------------------------------------------------------ planning
    def submit_plan(self, side: int, plan: Sequence[Move]) -> None:
        if self.phase != PLANNING:
            raise R.RuleError("phase", "Plans are only taken while a turn is being planned.")
        R.validate_plan(self.state, side, plan)
        if self.plans[side] is not None:
            raise R.RuleError("already_planned", "This side has already planned this turn.")
        self.plans[side] = list(plan)

    def withdraw_plan(self, side: int) -> None:
        if self.phase == PLANNING:
            self.plans[side] = None

    def ready(self) -> bool:
        return self.phase == PLANNING and self.plans[0] is not None and self.plans[1] is not None

    # ------------------------------------------------------------------------------------------------------------------ resolving
    def resolve(self) -> dict[str, Any]:
        """Reveal and resolve both plans. Returns the turn's record (also appended to ``history``); the turn may pause for the secret choice."""
        if not self.ready():
            raise R.RuleError("not_ready", "Both sides must plan before the turn is resolved.")
        plans = [list(self.plans[0] or []), list(self.plans[1] or [])]
        record: dict[str, Any] = {"turn": self.state.turn, "suddenDeath": self.state.sudden_death, "strategoiGoneBefore": self.state.strategoi_gone, "before": list(self.state.pos),
                                  "formations": list(self.state.formations), "armies": [list(a) for a in self.state.armies], "rulesFingerprint": self.fingerprint(), "actionSchema": R.ACTION_SCHEMA,
                                  "scoringPotentialBefore": list(R.scoring_potential(self.state)), "alternativeVictoryBefore": R.alternative_victory_active(self.state),
                                  "plans": [R.plan_view(self.rules, p) for p in plans], "slots": [], "choices": None, "outcome": None,
                                  "after": None, "points": None}
        self.plans = [None, None]
        self.history.append(record)
        self._paused = {"plans": plans}
        return self._continue(record, 0)

    def fingerprint(self) -> str:
        """The rule-set identity under the version this game was played by (a historical game keeps the fingerprint it always had)."""
        return self.rules.fingerprint(self.rules_version if self.rules_version in R.MIGRATABLE_VERSIONS else R.RULES_VERSION)

    def _continue(self, record: dict[str, Any], start: int) -> dict[str, Any]:
        assert self._paused is not None
        plans = self._paused["plans"]
        res = R.resolve_turn(self.state, plans, start_slot=start)
        record["slots"].extend(res.slots)
        end = res.outcome
        if end is not None and end.kind == "mutual":
            self.phase, self._paused["next"] = CHOICE, res.next_slot
            self.choices = [None, None]
            record["outcome"] = end.view()
            self._snapshot(record)
            return record
        if end is not None and end.kind == "sudden_death":
            record["note"] = end.detail
        end = R.finish_turn_outcome(self.state, end, was_sudden_death=bool(record.get("suddenDeath")))
        self._paused = None
        record["outcome"] = end.view() if end is not None else None
        self._snapshot(record)
        if end is not None:
            self.outcome, self.phase = end, OVER
        else:
            self.state.turn += 1
            self.phase = PLANNING
        return record

    def _snapshot(self, record: dict[str, Any]) -> None:
        record["after"] = list(self.state.pos)
        record["points"] = list(self.state.core_points())
        record["scoringPotential"] = list(R.scoring_potential(self.state))
        record["alternativeVictory"] = R.alternative_victory_active(self.state)
        record["rulesVersion"] = self.rules_version

    # ------------------------------------------------------------------------------------------------------------------ the secret choice
    def submit_choice(self, side: int, choice: str) -> dict[str, Any] | None:
        """One side's secret choice after both Strategoi fell. Returns the turn's record once both choices are in and have been applied."""
        if self.phase != CHOICE or self._paused is None:
            raise R.RuleError("phase", "There is no choice to make.")
        if choice not in R.CHOICES:
            raise R.RuleError("choice", "Choose 'continue' or 'stop'.")
        if self.choices[side] is not None:
            raise R.RuleError("already_chose", "This side has already chosen.")
        self.choices[side] = choice
        if self.choices[0] is None or self.choices[1] is None:
            return None
        record = self.history[-1]
        record["choices"] = list(self.choices)
        end = R.mutual_outcome(self.choices[0], self.choices[1])  # type: ignore[arg-type]
        if end is not None:
            self._paused = None
            record["outcome"] = end.view()
            self.outcome, self.phase = end, OVER
            return record
        self.state.strategoi_gone = True
        self.phase = PLANNING                                                    # (the turn goes on; ``_continue`` sets the phase again where needed)
        nxt = self._paused["next"]
        record["outcome"] = None
        return self._continue(record, nxt)

    def resign(self, side: int) -> dict[str, Any]:
        """``side`` gives the game up: the other side wins. Allowed in any phase before the end."""
        if self.phase == OVER:
            raise R.RuleError("phase", "The game is already over.")
        end = Outcome("win", 1 - side, "resigned", f"Player {side + 1} resigned.")
        record = {"turn": self.state.turn, "suddenDeath": self.state.sudden_death, "before": list(self.state.pos), "after": list(self.state.pos), "plans": [[], []], "slots": [],
                  "choices": None, "outcome": end.view(), "points": self.points(), "note": "resigned"}
        self.history.append(record)
        self.plans, self._paused = [None, None], None
        self.outcome, self.phase = end, OVER
        return record

    def needs_choice(self, side: int) -> bool:
        return self.phase == CHOICE and self.choices[side] is None

    # ------------------------------------------------------------------------------------------------------------------ views
    def points(self) -> list[int]:
        return list(self.state.core_points())

    def board(self) -> dict[str, Any]:
        s = self.state
        return {"size": self.rules.size, "turn": s.turn, "suddenDeath": s.sudden_death, "strategoiGone": s.strategoi_gone, "points": self.points(),
                "pieces": R.tiles_view(s), "centreHolder": s.centre_holder(),
                "scoringPotential": list(R.scoring_potential(s)), "alternativeVictory": self.rules_version == R.RULES_VERSION and R.alternative_victory_active(s)}

    def required(self, side: int) -> dict[str, int]:
        low, high = R.required_moves(self.state, side)
        return {"min": low, "max": high, "slots": self.rules.moves_per_turn, "maxDelays": self.rules.max_delays if self.rules.tactical_delays else 0}

    def view(self, viewer: int | None = None, *, history_from: int = 0) -> dict[str, Any]:
        """What a client may see. Plans in progress are never included: a side's plan becomes public only inside the record of the resolved turn."""
        board = self.board()
        if self.phase == DEPLOYMENT:
            # Only the viewer's own pieces are placed (and typed by the army they committed, Classic until they do); the other side stays off the board and Classic.
            cap = self.rules.capacity
            army = R.CLASSIC_ARMY if viewer is None or self.army_choices[viewer] is None else self.army_choices[viewer]
            own = None if viewer is None else self.deployments[viewer] or R.formation_tiles(self.rules, viewer, "classic", army)
            kinds = R.army_kinds(cap, *army)                    # type: ignore[misc]
            board["pieces"] = [dict(p, tile=own[R.piece_from_id(p["id"], cap) % cap], kind=R.KIND_NAMES[kinds[R.piece_from_id(p["id"], cap) % cap]])
                               if own is not None and p["side"] == viewer else dict(p, tile=-1) for p in board["pieces"]]
        return {"id": self.id, "mode": self.mode, "modeLabel": MODE_LABELS[self.mode], "seats": self.seats, "seed": self.seed if self.over else None, "phase": self.phase,
                "rules": {"size": self.rules.size, "movesPerTurn": self.rules.moves_per_turn, "winPoints": self.rules.win_points, "maxTurns": self.rules.max_turns,
                          "version": self.rules_version, "tacticalDelays": self.rules.tactical_delays, "maxDelays": self.rules.max_delays,
                          "capacity": self.rules.capacity, "deploymentRows": self.rules.rows, "cavalry": self.rules.cavalry,
                          "fingerprint": self.fingerprint(), "actionSchema": R.ACTION_SCHEMA},
                "deployment": {"confirmed": [d is not None for d in self.deployments],
                               "formations": None if self.phase == DEPLOYMENT else list(self.state.formations),
                               "armies": None if self.phase == DEPLOYMENT else [list(a) for a in self.state.armies]},
                "initialPosition": None if self.phase == DEPLOYMENT else self.initial_pos,
                "board": board, "planned": [p is not None for p in self.plans], "needsChoice": [self.needs_choice(0), self.needs_choice(1)],
                "required": [self.required(0), self.required(1)], "outcome": self.outcome.view() if self.outcome else None,
                "history": self.history[history_from:], "historyFrom": history_from, "turns": len(self.history), "viewer": viewer}

    def summary(self) -> dict[str, Any]:
        o = self.outcome
        return {"id": self.id, "mode": self.mode, "modeLabel": MODE_LABELS[self.mode], "seats": self.seats, "turns": len(self.history), "phase": self.phase,
                "winner": o.winner if o else None, "reason": o.reason if o else None, "points": self.points(), "pieces": [self.state.count(0), self.state.count(1)],
                "created": self.created, "size": self.rules.size}

    # ------------------------------------------------------------------------------------------------------------------ persistence
    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "mode": self.mode, "rulesVersion": self.rules_version, "npcStream": self.npc_stream, "rules": {"size": self.rules.size, "moves": self.rules.moves_per_turn, "win": self.rules.win_points,
                                                             "max": self.rules.max_turns, "delays": self.rules.tactical_delays, "maxDelays": self.rules.max_delays,
                                                             "capacity": self.rules.capacity, "cavalry": self.rules.cavalry}, "seats": self.seats, "seed": self.seed, "phase": self.phase,
                "deployments": self.deployments, "armyChoices": [None if a is None else list(a) for a in self.army_choices], "armies": [list(a) for a in self.state.armies],
                "initialPosition": self.initial_pos,
                "formations": list(self.state.formations), "migratedFrom": self.migrated_from,
                "actionSchema": R.ACTION_SCHEMA, "rulesFingerprint": self.fingerprint(),
                "pos": self.state.pos, "turn": self.state.turn, "gone": self.state.strategoi_gone, "sd": self.state.sudden_death,
                "choices": self.choices, "history": self.history, "outcome": self.outcome.view() if self.outcome else None, "created": self.created,
                "decisions": self.decisions, "paused": None if self._paused is None else {"plans": [[(p, d) for p, d in pl] for pl in self._paused["plans"]],
                                                                                              "next": self._paused.get("next", 0)}}

    @classmethod
    def from_json(cls, data: Any) -> "Match":
        """Rebuild a game from a saved document. The whole document is validated first and nothing is constructed from a part of it: a document that is
        malformed, internally inconsistent or hand-edited raises ``RuleError("corrupt_save", ...)``; an unfinished game of older rules raises ``rules_version``."""
        doc = validate_document(data)
        version = doc["rulesVersion"]
        if version != R.RULES_VERSION and version not in R.MIGRATABLE_VERSIONS and doc["phase"] != OVER:
            raise R.RuleError("rules_version", "This unfinished game uses older Chronos rules. Start a new game; completed games remain available for replay.")
        r = doc["rules"]
        m = cls(doc["id"], doc["mode"], _rules_of(doc), doc["seats"], doc["seed"])
        m.state = State(m.rules, doc["pos"], doc["turn"], doc["gone"], doc["sd"], doc.get("formations"), doc.get("armies"))
        m.deployments, m.initial_pos = doc.get("deployments", [None, None]), doc.get("initialPosition", list(State.initial(m.rules).pos))
        m.army_choices = [None if a is None else tuple(a) for a in doc.get("armyChoices", [None, None])]
        m.migrated_from = version if version in R.MIGRATABLE_VERSIONS else doc.get("migratedFrom")
        m.phase, m.choices, m.history, m.created = doc["phase"], list(doc["choices"]), list(doc["history"]), doc["created"]
        m.decisions = list(doc["decisions"])
        m.rules_version = R.RULES_VERSION if version in R.MIGRATABLE_VERSIONS else version
        m.npc_stream = doc["npcStream"]
        if doc["outcome"]:
            o = doc["outcome"]
            m.outcome = Outcome(o["kind"], o["winner"], o["reason"], o.get("detail", ""))
        if doc["paused"]:
            m._paused = {"plans": [[(p, d) for p, d in pl] for pl in doc["paused"]["plans"]], "next": doc["paused"]["next"]}
        return m


def _corrupt(why: str) -> "R.RuleError":
    return R.RuleError("corrupt_save", f"This saved game cannot be restored: {why}.")


def _int(value: Any, name: str, low: int | None = None, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _corrupt(f"{name} is not a whole number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise _corrupt(f"{name} is out of range ({value})")
    return value


def _rules_of(doc: dict[str, Any]) -> Rules:
    """The rules a saved game was played by. A historical document (any version before v5) predates capacity and Cavalry: its armies have nine pieces whatever the
    board, and it has no Cavalry, so a missing field never expands an old game."""
    r = doc["rules"]
    if doc.get("rulesVersion") != R.RULES_VERSION:
        return Rules(r["size"], r["moves"], r["win"], r["max"], r.get("delays", False), r.get("maxDelays", 1), R.CLASSIC_PIECES if r["size"] in (9, 11, 13) else 0, False)
    return Rules(r["size"], r["moves"], r["win"], r["max"], r.get("delays", False), r.get("maxDelays", 1), r.get("capacity", 0), r.get("cavalry", False))


def validate_document(data: Any) -> dict[str, Any]:
    """Check a saved match document completely and return a normalised copy (defaults filled for fields older saves lack). Raises ``RuleError("corrupt_save")``.

    Checked: the shape of every part; exactly ``2 * capacity`` positions (18 in a historical game), each an integer on the board or -1, no two pieces on one tile; the phase and the
    data that must go with it (a paused turn exactly while a choice is pending; an outcome exactly when the game is over); the seats and the mode; and that a
    recorded resume point is a real slot of the paused plans. Completed games of older rules stay readable for replay: only what a replay reads is required."""
    if not isinstance(data, dict):
        raise _corrupt("the document is not an object")
    for key in ("id", "mode", "rules", "seats", "phase", "pos", "turn", "gone", "sd", "choices", "history"):
        if key not in data:
            raise _corrupt(f"'{key}' is missing")
    doc: dict[str, Any] = dict(data)
    if not isinstance(doc["id"], str) or not doc["id"].strip():
        raise _corrupt("the id is empty")
    if doc["mode"] not in MODES:
        raise _corrupt(f"the mode {doc['mode']!r} is unknown")
    if doc["phase"] not in (DEPLOYMENT, PLANNING, CHOICE, OVER):
        raise _corrupt(f"the phase {doc['phase']!r} is unknown")
    version = doc.setdefault("rulesVersion", "chronos.rules.v1")
    if not isinstance(version, str):
        raise _corrupt("the rules version is not text")
    rules = doc["rules"]
    if not isinstance(rules, dict) or any(k not in rules for k in ("size", "moves", "win", "max")):
        raise _corrupt("the rules are incomplete")
    if version == R.RULES_VERSION:
        for name in ("capacity", "cavalry"):
            if name not in rules:
                raise _corrupt(f"the rules of a {R.RULES_VERSION} game must state their {name}")
        _int(rules["capacity"], "capacity", R.CLASSIC_PIECES, R.MAX_PIECES)
        if not isinstance(rules["cavalry"], bool):
            raise _corrupt("the Cavalry setting is not true/false")
    try:
        _int(rules["size"], "board size"), _int(rules["moves"], "moves per turn"), _int(rules["win"], "points to win"), _int(rules["max"], "turn limit")
        built = _rules_of(doc)
    except R.RuleError as exc:
        if exc.code == "corrupt_save":
            raise
        raise _corrupt(f"the rules are out of range ({exc.message})") from exc
    if version == R.RULES_VERSION and (doc.get("actionSchema") != R.ACTION_SCHEMA or doc.get("rulesFingerprint") != built.fingerprint()):
        raise _corrupt("the action schema or immutable rules fingerprint does not match this saved game")
    if version in ("chronos.rules.v3", "chronos.rules.v4") and doc.get("rulesFingerprint") not in (None, built.fingerprint(version)):
        raise _corrupt("the immutable rules fingerprint does not match this saved game")
    pos = doc["pos"]
    cap = built.capacity
    total = 2 * cap
    if not isinstance(pos, list) or len(pos) != total:
        raise _corrupt(f"there must be exactly {total} piece positions")
    tiles = [_int(t, f"position {i}", -1, built.size * built.size - 1) for i, t in enumerate(pos)]
    occupied = [t for t in tiles if t >= 0]
    if len(occupied) != len(set(occupied)):
        raise _corrupt("two pieces stand on the same tile")
    turn = _int(doc["turn"], "turn", 1)
    for flag in ("gone", "sd"):
        if not isinstance(doc[flag], bool):
            raise _corrupt(f"'{flag}' is not true/false")
    limit = built.max_turns + (1 if doc["sd"] else 0)                  # the Sudden Death turn follows the last regular one
    if doc["phase"] != OVER and turn > limit:
        raise _corrupt(f"the turn ({turn}) is past the turn limit ({limit}) of a game still in progress")
    choices = doc["choices"]
    if not isinstance(choices, list) or len(choices) != 2 or any(c is not None and c not in R.CHOICES for c in choices):
        raise _corrupt("the secret choices are malformed")
    seats = doc["seats"]
    if not isinstance(seats, list) or len(seats) != 2 or any(not isinstance(s, dict) or s.get("kind") not in SEAT_KINDS for s in seats):
        raise _corrupt("the seats are malformed")
    kinds = sorted(str(s["kind"]) for s in seats)
    # The former batch runner labelled both-SLAI self-play as npc-slai. Its seat
    # descriptors make the intended mode unambiguous; preserve these v2 records.
    if version == "chronos.rules.v2" and doc["mode"] == "npc-slai" and kinds == ["slai", "slai"]:
        doc["mode"] = "slai-slai"
    if kinds != sorted({"player-slai": ("player", "slai"), "npc-slai": ("npc", "slai"), "player-npc": ("player", "npc"), "slai-slai": ("slai", "slai")}[doc["mode"]]):
        raise _corrupt("the seats do not match the mode")
    if not isinstance(doc["history"], list) or any(not isinstance(h, dict) for h in doc["history"]):
        raise _corrupt("the history is malformed")
    deployments = doc.get("deployments", [None, None])
    if not isinstance(deployments, list) or len(deployments) != 2:
        raise _corrupt("the deployment commitments are malformed")
    try:
        for side, deployment in enumerate(deployments):
            if deployment is not None:
                R.validate_formation(built, side, deployment)
        initial = doc.get("initialPosition")
        if initial is not None:
            if not isinstance(initial, list) or len(initial) != total:
                raise _corrupt("the initial position is malformed")
            for side in (0, 1):
                R.validate_formation(built, side, initial[side * cap:(side + 1) * cap])
        formations = doc.get("formations", ["classic", "classic"])
        if not isinstance(formations, (list, tuple)) or len(formations) != 2 or any(f not in R.FORMATION_NAMES for f in formations):
            raise _corrupt("the formation names are malformed")
        armies = doc.setdefault("armies", [list(R.CLASSIC_ARMY), list(R.CLASSIC_ARMY)])        # absent in v2/v3 saves: every army was Classic; v4 saved Scouts only
        if not isinstance(armies, (list, tuple)) or len(armies) != 2:
            raise _corrupt("the armies are malformed")
        armies = doc["armies"] = [list(R.validate_army(built, a)) for a in armies]
        army_choices = doc.setdefault("armyChoices", [list(R.CLASSIC_ARMY) if d is not None else None for d in deployments])
        if not isinstance(army_choices, list) or len(army_choices) != 2 or any((c is None) != (d is None) for c, d in zip(army_choices, deployments)):
            raise _corrupt("the army commitments do not match the deployment commitments")
        army_choices = doc["armyChoices"] = [None if c is None else list(R.validate_army(built, c)) for c in army_choices]
        if version == R.RULES_VERSION and all(c is not None for c in army_choices) and list(armies) != list(army_choices):
            raise _corrupt("the armies on the board differ from the committed armies")
    except R.RuleError as exc:
        raise _corrupt(f"the deployment is invalid ({exc.message})") from exc
    if doc["phase"] == DEPLOYMENT:
        if (turn != 1 or doc["history"] or doc["gone"] or doc["sd"] or doc.get("paused") or initial is not None
                or all(d is not None for d in deployments) or any(choices)):
            raise _corrupt("deployment must precede all gameplay and the simultaneous reveal")
    if version == R.RULES_VERSION:
        for record in doc["history"]:
            if record.get("note") == "resigned":
                continue
            try:
                before = record["before"]
                if not isinstance(before, list) or len(before) != total or any(type(t) is not int or t < -1 or t >= built.size**2 for t in before):
                    raise ValueError("bad before-position")
                state = State(built, before, record["turn"], bool(record.get("strategoiGoneBefore")), bool(record.get("suddenDeath")), armies=record.get("armies"))
                if len(record["plans"]) != 2:
                    raise ValueError("bad plan pair")
                for side in (0, 1):
                    R.validate_plan(state, side, R.parse_plan(state, side, record["plans"][side]))
            except (R.RuleError, ValueError, TypeError, KeyError, IndexError) as exc:
                raise _corrupt(f"a recorded plan is invalid ({exc})") from exc
    seed = doc.setdefault("seed", 0)
    _int(seed, "seed")
    created = doc.setdefault("created", time.time())
    if isinstance(created, bool) or not isinstance(created, (int, float)):
        raise _corrupt("the creation time is not a number")
    decisions = doc.setdefault("decisions", [])
    if not isinstance(decisions, list) or any(not isinstance(d, dict) for d in decisions):
        raise _corrupt("the decision notes are malformed")
    stream = doc.setdefault("npcStream", LEGACY_STREAM)
    if not isinstance(stream, str):
        raise _corrupt("the random-stream policy is not text")
    outcome = doc.setdefault("outcome", None)
    if outcome is not None:
        if (not isinstance(outcome, dict) or outcome.get("kind") not in ("win", "draw") or outcome.get("winner") not in (0, 1, None)
                or not isinstance(outcome.get("reason"), str) or (outcome["kind"] == "draw") != (outcome.get("winner") is None)):
            raise _corrupt("the outcome is malformed")
    if (doc["phase"] == OVER) != (outcome is not None):
        raise _corrupt("a finished game must have an outcome, and an unfinished one must not")
    paused = doc.setdefault("paused", None)
    if doc["phase"] == CHOICE and paused is None:
        raise _corrupt("a game waiting for a secret choice has no paused turn")
    if doc["phase"] == PLANNING and paused is not None:
        raise _corrupt("a game being planned has a paused turn")
    if paused is not None:
        paused = doc["paused"] = dict(paused) if isinstance(paused, dict) else paused      # never edit the caller's document
        if not isinstance(paused, dict) or not isinstance(paused.get("plans"), list) or len(paused["plans"]) != 2:
            raise _corrupt("the paused turn is malformed")
        longest = 0
        for plan in paused["plans"]:
            if not isinstance(plan, list):
                raise _corrupt("a paused plan is malformed")
            for mv in plan:
                if not isinstance(mv, (list, tuple)) or len(mv) != 2:
                    raise _corrupt("a paused move is malformed")
                if tuple(mv) != R.DELAY:
                    _int(mv[0], "paused piece", 0, total - 1)
                    _int(mv[1], "paused destination", 0, built.size * built.size - 1)
                elif not built.tactical_delays:
                    raise _corrupt("a paused turn contains disabled tactical delays")
            if len(plan) > built.moves_per_turn or sum(tuple(mv) == R.DELAY for mv in plan) > built.max_delays or (plan and tuple(plan[-1]) == R.DELAY):
                raise _corrupt("a paused plan has invalid movement slots or delays")
            longest = max(longest, len(plan))
        paused["next"] = _int(paused.get("next", 0), "resume slot", 0, longest)
    return doc


# ---------------------------------------------------------------------------------------------------------------------------------------- log text
OUTCOME_WORDS = {R.MOVED: "moves to", R.VOID: "is gone, move wasted", R.BLOCKED: "cannot jump an enemy to", R.CANCELLED: "is cancelled (a friend stands on)",
                 R.CLASH: "collides on", R.BRACED: "hits a braced enemy on"}


def describe_turn(record: dict[str, Any], size: int) -> list[str]:
    """Plain sentences for the log panel, one per move, in slot order."""
    lines = [f"Turn {record['turn']}" + (" (Sudden Death)" if record.get("suddenDeath") else "")]
    names = ("P1", "P2")
    for slot in record["slots"]:
        for m in slot["moves"]:
            if m.get("outcome") == R.DELAYED:
                lines.append(f"  slot {slot['slot'] + 1}: {names[m['side']]} delays.")
                continue
            where = tile_name(size, m["to"])
            lines.append(f"  slot {slot['slot'] + 1}: {names[m['side']]} {m['piece']} {OUTCOME_WORDS.get(m['outcome'], m['outcome'])} {where}")
        if slot["eliminated"]:
            lines.append(f"    eliminated: {', '.join(slot['eliminated'])}")
    if record.get("note"):
        lines.append("  " + str(record["note"]))
    end = record.get("outcome")
    if end:
        lines.append("  " + (end.get("detail") or end.get("reason", "")))
    return lines

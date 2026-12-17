"""One match from the first action to the last: who sits where, whose turn it is, what happened, and how it ends.

The match never decides *what* is played. Actions arrive from outside (a person through the server, an NPC, the SLAI player), are judged by
``rules`` and recorded. A saved match is checked completely before anything is built from it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from . import rules as R
from . import scoring

MODES = ("player-slai", "npc-slai", "player-npc")
MODE_LABELS = {"player-slai": "Player v. SLAI", "npc-slai": "NPC v. SLAI", "player-npc": "Player v. NPC"}
SEAT_KINDS = ("player", "npc", "slai")
_PAIRS = {"player-slai": ("player", "slai"), "npc-slai": ("npc", "slai"), "player-npc": ("player", "npc")}
LOG_KEEP = 400


class MatchError(ValueError):
    """``code`` is stable; ``message`` is for a person."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def seats_for(mode: str, side: int = R.RED, npc_level: str = "regular") -> dict[int, dict[str, Any]]:
    """Who sits where. In ``player-*`` modes the person takes ``side``; in ``npc-slai`` the NPC takes it."""
    if mode not in MODES:
        raise MatchError("mode", f"The mode is one of {', '.join(MODE_LABELS.values())}.")
    if side not in R.PLAYERS:
        raise MatchError("side", "Side is 1 (Red) or 2 (Blue).")
    first, second = _PAIRS[mode]
    seats = {side: {"kind": first}, R.other(side): {"kind": second}}
    for seat in seats.values():
        if seat["kind"] == "npc":
            seat["level"] = npc_level
    return {s: seats[s] for s in R.PLAYERS}


def seat_label(seat: dict[str, Any]) -> str:
    return {"player": "Player", "slai": "SLAI"}.get(seat["kind"]) or f"NPC ({seat.get('level', 'regular')})"


@dataclass
class Turn:
    """The turn being played: the position it began in and what has been done so far (what the opponent model reads when it is complete)."""

    before: R.State
    actions: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class Match:
    id: str
    mode: str
    seats: dict[int, dict[str, Any]]
    seed: int = 0
    state: R.State = None                                      # type: ignore[assignment]
    log: list[dict[str, Any]] = field(default_factory=list)    # {n, turn, side, text, kind, arg}
    current_turn: Turn = None                                  # type: ignore[assignment]
    created: float = field(default_factory=time.time)
    decisions: list[dict[str, Any]] = field(default_factory=list)      # why the computer seats played what they played
    learning: dict[str, Any] | None = None                     # what the SLAI player learned when the match ended
    count: int = 0                                             # actions so far (the client asks only for newer ones)

    def __post_init__(self) -> None:
        if self.state is None:
            raise MatchError("state", "A match needs a starting state.")
        if self.current_turn is None:
            self.current_turn = Turn(self.state)

    @classmethod
    def new(cls, match_id: str, mode: str, side: int = R.RED, npc_level: str = "regular", first: int = R.BLUE, seed: int = 0) -> "Match":
        if first not in R.PLAYERS:
            raise MatchError("first", "The first move belongs to 1 (Red) or 2 (Blue).")
        return cls(match_id, mode, seats_for(mode, side, npc_level), seed, R.new_game(seed, first))

    # ------------------------------------------------------------------------------------------------------------------ seats
    def kind(self, side: int) -> str:
        return str(self.seats[side]["kind"])

    def person_sides(self) -> list[int]:
        return [s for s in R.PLAYERS if self.kind(s) == "player"]

    @property
    def over(self) -> bool:
        return bool(self.state.winner)

    @property
    def to_move(self) -> str | None:
        return None if self.over else self.kind(self.state.active)

    # ------------------------------------------------------------------------------------------------------------------ playing
    def _write(self, side: int, text: str, kind: str, arg: int | None = None) -> dict[str, Any]:
        self.count += 1
        entry = {"n": self.count, "turn": self.state.turn, "side": side, "text": text, "kind": kind, "arg": arg}
        self.log.append(entry)
        del self.log[:-LOG_KEEP]
        return entry

    def apply(self, action: tuple[str, int]) -> Turn | None:
        """One action of the side to move. Returns the completed turn when this action ended it (or the match)."""
        before = self.state
        error = R.action_error(before, action)
        if error:
            raise MatchError("illegal", error)
        text = R.describe(before, action)
        self._write(before.active, text, action[0], action[1])
        after = R.apply(before, action, check=False)
        self.state = after
        self.current_turn.actions.append((action[0], action[1]))
        if not after.winner and after.active == before.active and after.turn == before.turn:
            return None
        done, self.current_turn = self.current_turn, Turn(after)
        if not after.winner and after.turn > before.turn + 1:
            self._write(R.other(after.active), f"{R.NAMES[R.other(after.active)]} had no legal action and passed.", "PASS")
        if after.winner:
            self._write(0, self.ending(), "END")
        return done

    def resign(self, side: int) -> None:
        if self.over:
            raise MatchError("over", "The match is already over.")
        if side not in R.PLAYERS:
            raise MatchError("side", "Side is 1 (Red) or 2 (Blue).")
        self._write(side, f"{R.NAMES[side]} resigned.", "RESIGN")
        self.state = R.resign(self.state, side)
        self.current_turn = Turn(self.state)
        self._write(0, self.ending(), "END")

    def ending(self) -> str:
        who = "The match is a draw" if self.state.winner == R.DRAW else f"{R.NAMES[self.state.winner]} wins the match"
        return f"{who}. {R.result_text(self.state)}"

    # ------------------------------------------------------------------------------------------------------------------ views
    def targets(self) -> dict[str, Any]:
        """Where each action may be used right now (for a person's turn). Shifts are listed by the edge square that makes them."""
        out: dict[str, Any] = {kind: [] for kind in R.ACTION_KINDS}
        shifts: dict[int, list[dict[str, Any]]] = {}
        for kind, arg in R.legal_actions(self.state):
            if kind == "SHIFT":
                shifts.setdefault(R.shift_entry_cell(arg), []).append({"direction": R.shift_direction(arg), "arg": arg})
            else:
                out[kind].append(arg)
        out["SHIFT"] = [{"cell": cell, "options": options} for cell, options in sorted(shifts.items())]
        return out

    def view(self, *, since: int = 0) -> dict[str, Any]:
        state = self.state
        person = self.to_move == "player"
        return {
            "id": self.id, "mode": self.mode, "modeLabel": MODE_LABELS[self.mode],
            "seats": [{"side": s, **self.seats[s], "label": seat_label(self.seats[s])} for s in R.PLAYERS],
            "board": [R.cell_view(t) for t in state.board], "positions": list(state.pos), "wellSquares": list(R.WELLS),
            "active": state.active, "first": state.first, "actionsLeft": state.left, "turn": state.turn, "maxTurns": R.MAX_TURNS,
            "resonators": [R.resonators_left(state, p) for p in R.PLAYERS], "wells": [R.wells_of(state, p) for p in R.PLAYERS],
            "upcoming": [R.TYPE_NAMES[k] for k in R.upcoming(state)], "tilesLeft": max(0, len(state.deck) - state.placed),
            "over": self.over, "winner": state.winner or None, "reason": state.reason or None, "resultText": R.result_text(state), "winPath": list(state.win_path),
            "toMove": self.to_move, "targets": self.targets() if person else None,
            "record": scoring.match_record(state, self.seats), "viewer": scoring.viewer_side(self.seats), "hasPerson": bool(self.person_sides()),
            "log": [e for e in self.log if e["n"] > since], "count": self.count, "created": self.created, "learning": self.learning,
        }

    # ------------------------------------------------------------------------------------------------------------------ persistence
    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "mode": self.mode, "seats": {str(s): self.seats[s] for s in R.PLAYERS}, "seed": self.seed, "state": R.to_dict(self.state),
                "turnStart": R.to_dict(self.current_turn.before), "turnActions": [list(a) for a in self.current_turn.actions], "log": self.log, "created": self.created,
                "decisions": self.decisions, "learning": self.learning, "count": self.count}

    @classmethod
    def from_json(cls, data: Any) -> "Match":
        """Rebuild a saved match, or raise ``MatchError('corrupt_save', ...)``. Nothing is built from a part of a document."""
        def corrupt(why: str) -> MatchError:
            return MatchError("corrupt_save", f"This saved match cannot be restored: {why}.")

        try:
            mode, match_id = data["mode"], data["id"]
            if mode not in MODES or not isinstance(match_id, str) or not match_id:
                raise corrupt("its mode or id is not valid")
            seats = {s: dict(data["seats"][str(s)]) for s in R.PLAYERS}
            if any(seat.get("kind") not in SEAT_KINDS for seat in seats.values()) or sorted(str(s["kind"]) for s in seats.values()) != sorted(_PAIRS[mode]):
                raise corrupt("the seats do not match the mode")
            state, start = R.from_dict(data["state"]), R.from_dict(data["turnStart"])
            actions = [(str(kind), int(arg)) for kind, arg in data["turnActions"]]
            replayed = start
            for action in actions:
                if R.action_error(replayed, action):
                    raise corrupt("the turn in progress does not follow the rules")
                replayed = R.apply(replayed, action, check=False)
            if not state.winner and (replayed.board, replayed.pos, replayed.left) != (state.board, state.pos, state.left):
                raise corrupt("the turn in progress does not lead to the saved position")
            log, decisions, count = data["log"], data["decisions"], data["count"]
            if not isinstance(log, list) or not isinstance(decisions, list) or any(not isinstance(x, dict) for x in log + decisions) or not isinstance(count, int):
                raise corrupt("its log is malformed")
            seed, created, learning = data["seed"], data["created"], data["learning"]
            if not isinstance(seed, int) or not isinstance(created, (int, float)) or not (learning is None or isinstance(learning, dict)):
                raise corrupt("a field has the wrong type")
        except MatchError:
            raise
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise corrupt(str(exc) or type(exc).__name__) from exc
        return cls(match_id, mode, seats, seed, state, list(log), Turn(start, actions), float(created), list(decisions), learning, count)

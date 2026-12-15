"""The NPC: a fixed, readable opponent that does *not* use SLAI. It picks one style per level, scores every move with ``heur``, never searches, never learns and
never reads the other side. It is the baseline the SLAI player is measured against (and a sparring partner for people).

levels: ``rookie`` plays a few roughly sensible moves with much noise; ``regular`` a core-minded plan of four; ``veteran`` mixes core and hunt styles by
position, keeps its Strategos out of reach, and uses up to five moves.
"""
from __future__ import annotations

import random
from typing import Sequence

from . import rules as R
from .heur import Ctx, STYLES, build_plan, random_plan, situation
from .rules import Move, State
from .seeds import LEGACY_STREAM, STREAM, decision_seed

LEVELS = ("rookie", "regular", "veteran")
LEVEL_LABELS = {"rookie": "Rookie", "regular": "Regular", "veteran": "Veteran"}
LEVEL_BLURBS = {"rookie": "Plays a few hasty moves and often wanders. Forgiving.",
                "regular": "Rushes the core, then holds it. Predictable, so it is easy to read and to counter.",
                "veteran": "Switches between hunting, guarding and contesting depending on the position. A fair test."}


class Npc:
    """``stream`` is how its randomness is derived. ``chronos.stream.v2`` seeds every decision from ``(seed, turn, side)``, so an NPC rebuilt after a restart plays
    exactly what the uninterrupted one would have. The legacy stream is one generator advancing through the game (what games saved by earlier versions used, and
    what a caller that reseeds ``rng`` itself, such as the headless batch runner, relies on); it cannot be restored mid-game."""

    def __init__(self, level: str = "veteran", seed: int = 0, *, stream: str = LEGACY_STREAM) -> None:
        if level not in LEVELS:
            raise R.RuleError("npc_level", f"NPC level is one of {', '.join(LEVELS)}.")
        self.level, self.seed, self.stream = level, seed, stream
        self.rng = random.Random(seed)

    def _stream(self, state: State, side: int, purpose: str) -> None:
        if self.stream == STREAM:
            self.rng.seed(decision_seed(self.seed, "npc", state.turn, side, purpose))

    def plan(self, state: State, side: int) -> list[Move]:
        self._stream(state, side, "plan")
        ctx = Ctx(state, side)
        if self.level == "rookie":
            if self.rng.random() < 0.35:
                return random_plan(state, side, self.rng, self.rng.randint(1, 3))
            return build_plan(ctx, "core_rush", self.rng, noise=1.6, moves=self.rng.randint(1, 3))
        if self.level == "regular":
            style = "core_rush" if state.turn <= 6 or not state.strategos_alive(1 - side) else "core_hold"
            return build_plan(ctx, style, self.rng, noise=0.7, moves=4)
        sit = situation(state, side)
        if sit["foe_exposure"] and state.strategos_alive(1 - side):
            style = "hunt"
        elif sit["own_exposure"]:
            style = "guard"
        elif sit["own_points"] >= sit["win"] - 2:
            style = "core_hold" if sit["own_points"] >= sit["foe_points"] else "contest"
        elif sit["foe_points"] > sit["own_points"]:
            style = "contest"
        else:
            style = "core_rush"
        return build_plan(ctx, style, self.rng, noise=0.45, moves=5 if style in ("core_rush", "contest") else 4)

    def choose(self, state: State, side: int) -> str:
        """The secret choice after both Strategoi fell: a rookie flips a coin, the others always continue (it never loses by doing so)."""
        if self.level == "rookie":
            self._stream(state, side, "choice")
            return self.rng.choice(R.CHOICES)
        return R.CONTINUE


def public_levels() -> list[dict[str, str]]:
    return [{"key": k, "label": LEVEL_LABELS[k], "blurb": LEVEL_BLURBS[k]} for k in LEVELS]

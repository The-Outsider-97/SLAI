"""The rule-based opponents. They use the same rules and features as everyone else, and nothing from SLAI.

rookie    takes a win it can see, otherwise picks among a handful of random turns the one that looks best
regular   examines every turn and takes the best-looking one, but never looks at your answer
veteran   a short two-ply search: it will not hand you an immediate win if it can help it
"""
from __future__ import annotations

import random

from . import heur as H
from . import rules as R
from . import search as S

LEVELS = ("rookie", "regular", "veteran")
LEVEL_LABELS = {"rookie": "Rookie", "regular": "Regular", "veteran": "Veteran"}


def choose(state: R.State, level: str, rng: random.Random) -> S.Actions:
    """The actions for the rest of the current turn. ``state`` should be the player's public view."""
    if level not in LEVELS:
        raise ValueError(f"unknown NPC level {level!r}")
    player = state.active
    if level == "veteran":
        result = S.search(state, budget_s=0.35, per_style=2, beam=5)
        if result.winning:
            return result.winning.actions
        weights = H.STYLE_WEIGHTS["balance"]
        return max(result.candidates, key=lambda c: c.score(weights) + rng.uniform(0, 0.4)).actions
    candidates = S.enumerate_turns(state)
    wins = [c for c in candidates if c.state.winner == player]
    if wins:
        return rng.choice(wins).actions
    if level == "rookie":
        candidates = rng.sample(candidates, min(14, len(candidates)))
    noise = 3.0 if level == "rookie" else 0.8
    return max(candidates, key=lambda c: H.evaluate(c.state, player) + rng.uniform(0, noise)).actions

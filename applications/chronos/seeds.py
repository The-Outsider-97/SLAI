"""Deterministic random streams: every random choice in a game is derived from where in the game it is made, never from how many choices came before it.

A saved and restored game therefore continues exactly as an uninterrupted one would (an advancing generator cannot be restored from the match document), and
a headless batch seeds the same way. ``STREAM`` names the policy so a document written under another one stays readable (``Match.npc_stream``).
"""
from __future__ import annotations

import hashlib

STREAM = "chronos.stream.v2"            # one seed per (seed, game, turn, seat): the policy of every game started by this version
LEGACY_STREAM = "chronos.stream.v1"     # games saved before the policy existed: one generator advancing through the game (cannot be restored exactly)


def decision_seed(seed: int, game: int | str, turn: int, side: int, purpose: str = "") -> int:
    """The seed of one decision: stable across processes and Python versions. ``purpose`` separates streams that share a turn (plan, secret choice)."""
    raw = f"{seed}:{game}:{turn}:{side}" + (f":{purpose}" if purpose else "")
    return int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8], "big")

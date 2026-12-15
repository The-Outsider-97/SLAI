"""Preferences (schema-checked JSON, shared ``Prefs``): the defaults a new match starts with and how the computer plays."""
from __future__ import annotations

from ..tools.storage import Pref

PREF_SCHEMA = {
    "mode": Pref(str, allowed=("player-slai", "npc-slai", "player-npc")),
    "side": Pref(int, low=1, high=2),               # the person's colour (in NPC v. SLAI, the NPC's)
    "first": Pref(int, low=1, high=2),              # who moves first
    "npc_level": Pref(str, allowed=("rookie", "regular", "veteran")),
    "think": Pref(str, allowed=("quick", "normal", "deep")),
    "learning": Pref(str, allowed=("off", "evaluate", "train")),
    "show_reasoning": Pref(bool),
    "show_targets": Pref(bool),
    "step_ms": Pref(int, low=150, high=3000),       # pause before each computer action, so a person can follow it
}
# Blue moves first and Blue is the computer, as v2.2's "VS AI (AI STARTS)".
DEFAULTS = {"mode": "player-slai", "side": 1, "first": 2, "npc_level": "regular", "think": "normal", "learning": "train", "show_reasoning": True,
            "show_targets": True, "step_ms": 700}

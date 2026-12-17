"""Preferences (schema-checked JSON, shared ``Prefs``): appearance, how the game is shown, and the defaults a new game starts with."""
from __future__ import annotations

from ..tools.storage import Pref

PREF_SCHEMA = {
    "theme": Pref(str, allowed=("system", "light", "dark", "contrast")),
    "scale": Pref(float, low=0.85, high=1.4),
    "motion": Pref(str, allowed=("system", "reduce")),
    "sound": Pref(bool),
    "mode": Pref(str, allowed=("player-slai", "npc-slai", "player-npc", "slai-slai")),
    "side": Pref(int, low=0, high=1),
    "npc_level": Pref(str, allowed=("rookie", "regular", "veteran")),
    "size": Pref(int, allowed=(9, 11, 13)),
    "think": Pref(str, allowed=("quick", "normal", "deep")),
    "learning": Pref(str, allowed=("off", "evaluate", "train")),
    "show_reasoning": Pref(bool),
    "show_threats": Pref(bool),
    "playback_ms": Pref(int, low=150, high=2500),
    "confirm_resign": Pref(bool),
    "view": Pref(str, allowed=("2d", "3d")),
    "board_style": Pref(str, allowed=("dark", "rulebook")),
    "piece_labels": Pref(bool),
}
DEFAULTS = {"theme": "dark", "scale": 1.0, "motion": "system", "sound": False, "mode": "player-slai", "side": 0, "npc_level": "veteran", "size": 9, "think": "normal",
            "learning": "train", "show_reasoning": True, "show_threats": False, "playback_ms": 650, "confirm_resign": True,
            "view": "2d", "board_style": "dark", "piece_labels": True}
THINK_MS = {"quick": 500, "normal": 1200, "deep": 3000}

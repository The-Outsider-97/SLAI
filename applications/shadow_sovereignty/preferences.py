"""Preferences (schema-checked JSON, shared ``Prefs``): appearance, how the map is drawn, and what Edit remembers.

``map`` chooses how political ownership shows: ``original`` the picture's own borders and colours only; ``borders`` the atlas's borders over the picture;
``colours`` every territory filled with a colour; ``auto`` follows the history (the original picture until something has been changed, then ``colours``)."""
from __future__ import annotations

from ..tools.storage import Pref

PREF_SCHEMA = {
    "theme": Pref(str, allowed=("system", "light", "dark", "contrast")),
    "scale": Pref(float, low=0.85, high=1.4),
    "motion": Pref(str, allowed=("system", "reduce")),
    "texture": Pref(str, allowed=("albedo", "physical", "height", "normal")),
    "quality": Pref(str, allowed=("auto", "1024", "2048", "4096")),
    "borders": Pref(bool),
    "labels": Pref(bool),
    "islands": Pref(bool),
    "rivers": Pref(bool),
    "map": Pref(str, allowed=("auto", "original", "borders", "colours")),
    "opacity": Pref(float, low=0.2, high=1.0),
    "rotate": Pref(bool),
    "confirm_reset": Pref(bool),
    "nearby_degrees": Pref(float, low=1.0, high=90.0),
}
DEFAULTS = {"theme": "system", "scale": 1.0, "motion": "system", "texture": "albedo", "quality": "auto", "borders": True, "labels": True, "islands": False,
            "rivers": True, "map": "auto", "opacity": 0.55, "rotate": False, "confirm_reset": True, "nearby_degrees": 20.0}

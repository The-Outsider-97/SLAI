"""Slide transition contracts kept distinct from object animation."""
from __future__ import annotations

from .spt_sound import validate_sound
from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

BASIC_TRANSITIONS = frozenset({"cut", "fade", "push", "wipe", "cover", "reveal"})
# Added later: a file using one declares the "extended-transitions" feature, so an older reader says why it cannot open it.
EXTENDED_TRANSITIONS = frozenset({"fade-black", "split", "blinds", "circle", "diamond", "clock", "dissolve",
                                  "zoom", "flip", "spin", "morph"})
TRANSITIONS = BASIC_TRANSITIONS | EXTENDED_TRANSITIONS


def validate_transition(value):
    if not isinstance(value, dict) or set(value) - {"kind", "duration", "direction", "sound", "morph"}:
        raise ValidationError("invalid slide transition")
    kind = value.get("kind", "cut")
    if kind not in TRANSITIONS: raise ValidationError("unsupported slide transition")
    duration = finite(value.get("duration", 0), "transition duration", minimum=0, maximum=60)
    if kind == "cut" and duration != 0: raise ValidationError("cut transition must have zero duration")
    direction = value.get("direction", "left")
    if direction not in {"left", "right", "up", "down"}: raise ValidationError("invalid transition direction")
    clean = {"kind": kind, "duration": duration, "direction": direction}
    if kind == "morph":
        from copy import deepcopy
        from .spt_morph_spec import validate_options
        validate_options(value.get("morph", {}), route=True)
        clean["morph"] = deepcopy(value.get("morph", {}))
    elif "morph" in value:
        raise ValidationError("Morph links require a morph transition.")
    if value.get("sound"):
        clean["sound"] = validate_sound(value["sound"])
    return clean


def evaluate_transition(value, time_seconds):
    spec = validate_transition(value)
    progress = 1.0 if spec["duration"] == 0 else min(1.0, max(0.0, time_seconds / spec["duration"]))
    return {"kind": spec["kind"], "progress": progress, "direction": spec["direction"],
            "outgoing_opacity": 1.0 - progress if spec["kind"] == "fade" else 1.0,
            "incoming_opacity": progress if spec["kind"] == "fade" else 1.0}

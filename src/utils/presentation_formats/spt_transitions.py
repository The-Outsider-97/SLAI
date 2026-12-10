"""Slide transition contracts kept distinct from object animation."""
from __future__ import annotations

from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite

BASIC_TRANSITIONS = frozenset({"cut", "fade", "push", "wipe", "cover", "reveal"})


def validate_transition(value):
    if not isinstance(value, dict) or set(value) - {"kind", "duration", "direction"}:
        raise ValidationError("invalid slide transition")
    kind = value.get("kind", "cut")
    if kind not in BASIC_TRANSITIONS: raise ValidationError("unsupported slide transition")
    duration = finite(value.get("duration", 0), "transition duration", minimum=0, maximum=60)
    if kind == "cut" and duration != 0: raise ValidationError("cut transition must have zero duration")
    direction = value.get("direction", "left")
    if direction not in {"left", "right", "up", "down"}: raise ValidationError("invalid transition direction")
    return {"kind": kind, "duration": duration, "direction": direction}


def evaluate_transition(value, time_seconds):
    spec = validate_transition(value)
    progress = 1.0 if spec["duration"] == 0 else min(1.0, max(0.0, time_seconds / spec["duration"]))
    return {"kind": spec["kind"], "progress": progress, "direction": spec["direction"],
            "outgoing_opacity": 1.0 - progress if spec["kind"] == "fade" else 1.0,
            "incoming_opacity": progress if spec["kind"] == "fade" else 1.0}

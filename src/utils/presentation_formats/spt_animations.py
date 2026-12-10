"""Bounded declarative SPT animation validation and pure evaluation."""
from __future__ import annotations

from copy import deepcopy
from itertools import pairwise

from .utils.spt_errors import ResourceLimitError, ValidationError
from .utils.spt_helpers import finite, require_id

PROPERTIES = frozenset({"opacity", "x", "y", "width", "height", "rotation", "scale_x",
                        "scale_y", "visible", "fill_color"})
EASINGS = frozenset({"linear", "step", "ease", "ease-in", "ease-out", "ease-in-out"})
TRIGGERS = frozenset({"absolute", "on-click", "with-previous", "after-previous"})


def _value(value, prop):
    if prop == "visible":
        if type(value) is not bool: raise ValidationError("visibility keyframes require booleans")
        return value
    if prop == "fill_color":
        if not isinstance(value, str) or not value.startswith("#") or len(value) not in (7, 9):
            raise ValidationError("color keyframes require #RRGGBB or #RRGGBBAA")
        try: int(value[1:], 16)
        except ValueError as exc: raise ValidationError("invalid animation color") from exc
        return value.lower()
    return finite(value, f"animation {prop}")


def validate_track(track, *, object_ids, max_keyframes=100_000):
    allowed = {"id", "target_id", "property", "keyframes", "easing", "delay", "duration",
               "repeat", "fill", "composition", "trigger", "order"}
    if not isinstance(track, dict) or set(track) - allowed or not {"id", "target_id", "property", "keyframes"} <= set(track):
        raise ValidationError("invalid animation track fields")
    require_id(track["id"], "track id"); require_id(track["target_id"], "animation target")
    if track["target_id"] not in object_ids: raise ValidationError("animation target is missing")
    prop = track["property"]
    if prop not in PROPERTIES: raise ValidationError("unsupported animation property")
    easing = track.get("easing", "linear")
    if easing not in EASINGS: raise ValidationError("unsupported animation easing")
    trigger = track.get("trigger", "absolute")
    if trigger not in TRIGGERS: raise ValidationError("unsupported animation trigger")
    duration = finite(track.get("duration", 1.0), "animation duration", minimum=0, maximum=86_400)
    delay = finite(track.get("delay", 0.0), "animation delay", minimum=0, maximum=86_400)
    repeat = track.get("repeat", 1)
    if type(repeat) is not int or not 1 <= repeat <= 1000: raise ValidationError("animation repeat must be 1..1000")
    frames = track["keyframes"]
    if not isinstance(frames, list) or not frames or len(frames) > max_keyframes:
        raise ResourceLimitError("invalid animation keyframe count")
    previous = -1.0
    clean = []
    for frame in frames:
        if not isinstance(frame, dict) or set(frame) != {"offset", "value"}:
            raise ValidationError("keyframe requires offset and value")
        offset = finite(frame["offset"], "keyframe offset", minimum=0, maximum=1)
        if offset <= previous: raise ValidationError("keyframe offsets must be strictly increasing")
        previous = offset
        clean.append({"offset": offset, "value": _value(frame["value"], prop)})
    if clean[0]["offset"] != 0.0 or clean[-1]["offset"] != 1.0:
        raise ValidationError("animation keyframes must include offsets 0 and 1")
    if prop in {"visible", "fill_color"} and easing != "step":
        raise ValidationError("discrete animation properties require step easing")
    out = deepcopy(track)
    out.update({"easing": easing, "trigger": trigger, "duration": duration, "delay": delay,
                "repeat": repeat, "fill": track.get("fill", "both"),
                "composition": track.get("composition", "replace"), "order": int(track.get("order", 0)),
                "keyframes": clean})
    if out["fill"] not in {"none", "forwards", "backwards", "both"} or out["composition"] not in {"replace", "add"}:
        raise ValidationError("unsupported animation fill/composition")
    if out["composition"] == "add" and prop in {"visible", "fill_color"}:
        raise ValidationError("discrete animation properties cannot be additive")
    return out


def _ease(value, kind):
    if kind == "step": return 0.0
    if kind == "linear": return value
    if kind == "ease-in": return value * value
    if kind == "ease-out": return 1 - (1 - value) ** 2
    if kind == "ease-in-out": return 2 * value * value if value < .5 else 1 - ((-2 * value + 2) ** 2) / 2
    return value * value * (3 - 2 * value)


def _color(a, b, t):
    channels = 4 if len(a) == 9 else 3
    av = [int(a[1+i*2:3+i*2], 16) for i in range(channels)]
    bv = [int(b[1+i*2:3+i*2], 16) for i in range(channels)]
    return "#" + "".join(f"{round(x+(y-x)*t):02x}" for x, y in zip(av, bv))


def evaluate_track(track, time_seconds, *, start_time=0.0):
    start = start_time + track["delay"]
    duration = track["duration"]
    local = time_seconds - start
    total = duration * track["repeat"]
    if local < 0:
        return track["keyframes"][0]["value"] if track["fill"] in {"backwards", "both"} else None
    if duration == 0:
        return track["keyframes"][-1]["value"]
    if local >= total:
        return track["keyframes"][-1]["value"] if track["fill"] in {"forwards", "both"} else None
    progress = (local % duration) / duration
    frames = track["keyframes"]
    for left, right in pairwise(frames):
        if left["offset"] <= progress <= right["offset"]:
            span = right["offset"] - left["offset"]
            u = _ease((progress - left["offset"]) / span, track["easing"])
            if track["property"] == "visible": return left["value"]
            if track["property"] == "fill_color": return _color(left["value"], right["value"], u)
            return left["value"] + (right["value"] - left["value"]) * u
    return frames[-1]["value"]

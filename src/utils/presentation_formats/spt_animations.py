"""Bounded declarative SPT animation validation and pure evaluation."""
from __future__ import annotations

from copy import deepcopy
from itertools import pairwise
from bisect import bisect_right
import re
from .spt_interpolation import (COLORS, DISCRETE, RANGES, checked_curve, checked_geometry, interpolate, morph, simple, topology)

from .spt_motion import ease, validate_motion, LEG_EASINGS
from .spt_sound import validate_sound
from .utils.spt_errors import ResourceLimitError, ValidationError
from .utils.spt_helpers import finite, require_id

# Motion relative to where the object is, so an effect still fits after the object is moved or resized:
# shift_x/shift_y are fractions of the slide, zoom and spin act around the object's centre, reveal_x/reveal_y are the
# visible fraction counted from the left/top (negative: from the right/bottom).
# path_x/path_y are the same kind of offset, kept apart so that other effects run on top of a motion path; path_turn is the
# angle in degrees a path turns the object by, about its centre, on top of any spin.
PATH_PROPERTIES = frozenset({"path_x", "path_y", "path_turn"})
# typing is the share of a text box's letters, words or lines (the track's `unit`) that show.
MOTION_PROPERTIES = frozenset({"shift_x", "shift_y", "zoom", "spin", "reveal_x", "reveal_y", "typing"}) | PATH_PROPERTIES
PROPERTIES = frozenset({"opacity", "x", "y", "width", "height", "rotation", "scale_x",
                        "scale_y", "visible", "fill_color"}) | MOTION_PROPERTIES | COLORS | DISCRETE | set(RANGES) | {"geometry", "paint"}
BASIC_EASINGS = frozenset({"linear", "step", "ease", "ease-in", "ease-out", "ease-in-out"})
# Overshoot, wind-up, bounce and spring; older versions of SPT do not know them.
EASINGS = BASIC_EASINGS | frozenset(LEG_EASINGS)
TRIGGERS = frozenset({"absolute", "on-click", "with-previous", "after-previous"})


def _value(value, prop):
    if prop == "geometry": return checked_geometry(value)
    if prop == "paint":
        from .spt_paint import check_paint
        return check_paint(value)
    if prop == "font_family":
        if not isinstance(value,str) or not re.fullmatch(r"[\w .-]{1,80}",value):
            raise ValidationError("Invalid font family.")
        return value
    if prop in RANGES:
        low, high = RANGES[prop]
        return finite(value,prop,minimum=low,maximum=high)
    if prop in DISCRETE:
        if type(value) is not bool: raise ValidationError("discrete keyframes require booleans")
        return value
    if prop in COLORS:
        if not isinstance(value, str) or not re.fullmatch(r"#[a-fA-F0-9]{6}(?:[a-fA-F0-9]{2})?",value):
            raise ValidationError("color keyframes require #RRGGBB or #RRGGBBAA")
        return value.lower()
    if prop == "zoom":
        return finite(value, "animation zoom", minimum=0, maximum=100)
    if prop in {"reveal_x", "reveal_y"}:
        return finite(value, f"animation {prop}", minimum=-1, maximum=1)
    if prop == "typing":
        return finite(value, "animation typing", minimum=0, maximum=1)
    return finite(value, f"animation {prop}")


def validate_track(track, *, object_ids, max_keyframes=100_000):
    allowed = {"id", "target_id", "property", "keyframes", "easing", "delay", "duration",
               "repeat", "fill", "composition", "trigger", "order", "effect", "sound", "motion", "pivot", "direction", "space", "curve", "crossfade", "relative", "morph", "unit", "cursor", "muted", "sync"}
    if not isinstance(track, dict) or set(track) - allowed or not {"id", "target_id", "property", "keyframes"} <= set(track):
        raise ValidationError("invalid animation track fields")
    require_id(track["id"], "track id"); require_id(track["target_id"], "animation target")
    effect = track.get("effect", "effect")
    if not isinstance(effect, str) or not 0 < len(effect) <= 40 or not set(effect) <= set("abcdefghijklmnopqrstuvwxyz0123456789-"):
        raise ValidationError("an effect name is up to 40 lowercase letters, digits and hyphens")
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
    if ("unit" in track or "cursor" in track) and prop != "typing":
        raise ValidationError("a typing unit is for typing effects")
    if track.get("unit", "letter") not in {"letter", "word", "line"} or type(track.get("cursor", True)) is not bool:
        raise ValidationError("type by letter, word or line, with the cursor on or off")
    if track.get("direction","direct") not in {"cw","ccw","shortest","direct"} or track.get("space","rgb") not in {"rgb","oklab"}:
        raise ValidationError("Unsupported rotation or color interpolation.")
    if any(type(track.get(key,False)) is not bool for key in ("crossfade","relative")):
        raise ValidationError("Invalid animation option.")
    if track.get("relative") and prop not in {"rotation","x","y"}:
        raise ValidationError("Relative values are for position and rotation.")
    if "pivot" in track:
        if not isinstance(track["pivot"],list) or len(track["pivot"])!=2:
            raise ValidationError("Pivot requires two relative coordinates.")
        for v in track["pivot"]: finite(v,"pivot",minimum=-10,maximum=10)
    if easing=="custom" or "curve" in track: checked_curve(track.get("curve"))
    if prop=="geometry" and len(frames)>128: raise ValidationError("At most 128 outline keyframes.")
    previous = -1.0
    clean = []
    key_ids = set()
    for frame in frames:
        if not isinstance(frame, dict) or set(frame)-{"easing","curve","id"} != {"offset","value"}:
            raise ValidationError("keyframe requires offset and value")
        if "id" in frame:
            require_id(frame["id"], "key id")
            if frame["id"] in key_ids: raise ValidationError("key ids must be unique within a track")
            key_ids.add(frame["id"])
        offset = finite(frame["offset"], "keyframe offset", minimum=0, maximum=1)
        if offset <= previous: raise ValidationError("keyframe offsets must be strictly increasing")
        previous = offset
        if frame.get("easing",easing) not in EASINGS: raise ValidationError("Unknown segment easing.")
        if frame.get("easing")=="custom" or "curve" in frame: checked_curve(frame.get("curve",track.get("curve")))
        clean.append({**frame, "offset": offset, "value": _value(frame["value"], prop)})
    if clean[0]["offset"] != 0.0 or clean[-1]["offset"] != 1.0:
        raise ValidationError("animation keyframes must include offsets 0 and 1")
    if prop == "morph":
        from .spt_morph_spec import validate_options
        spec = track.get("morph")
        validate_options(spec)
        if (spec["to"] not in object_ids or spec["to"] == track["target_id"] or
                clean[0]["value"] != 0 or clean[-1]["value"] != 1 or track.get("fill", "both") != "both"
                or track.get("composition", "replace") != "replace"):
            raise ValidationError("Morph between two distinct objects from 0 to 1 with replace and both.")
    elif "morph" in track:
        raise ValidationError("Morph options require a morph track.")
    if prop == "geometry":
        for left,right in pairwise(clean):
            a,b = left["value"], right["value"]
            if topology(a)!=topology(b):
                raise ValidationError("Match vertex IDs, control handles and topology before morphing.")
            if any(not simple(morph(a,b,t/8)) for t in range(1,8)):
                raise ValidationError("This morph crosses itself or collapses between keys.")
    if prop == "visible" and easing != "step":
        raise ValidationError("discrete animation properties require step easing")
    if type(track.get("muted", False)) is not bool:
        raise ValidationError("muted is true or false")
    if "sync" in track and (not isinstance(track["sync"], str) or not 0 < len(track["sync"]) <= 40):
        raise ValidationError("a synchronized group has a short name")
    if type(track.get("order", 0)) is not int:
        raise ValidationError("animation order must be an integer")
    out = deepcopy(track)
    if "sound" in out:
        out["sound"] = validate_sound(out["sound"])
    if "motion" in out:
        out["motion"] = validate_motion(out["motion"])
    out.update({"easing": easing, "trigger": trigger, "duration": duration, "delay": delay,
                "repeat": repeat, "fill": track.get("fill", "both"),
                "composition": track.get("composition", "replace"), "order": int(track.get("order", 0)),
                "keyframes": clean})
    if out["fill"] not in {"none", "forwards", "backwards", "both"} or out["composition"] not in {"replace", "add"}:
        raise ValidationError("unsupported animation fill/composition")
    if out["composition"] == "add" and prop in DISCRETE | COLORS | {"geometry", "paint"}:
        raise ValidationError("discrete animation properties cannot be additive")
    return out


def _ease(value, kind):
    if kind == "step": return 0.0
    if kind == "linear": return value
    if kind == "ease-in": return value * value
    if kind == "ease-out": return 1 - (1 - value) ** 2
    if kind == "ease-in-out": return 2 * value * value if value < .5 else 1 - ((-2 * value + 2) ** 2) / 2
    if kind in EASINGS - BASIC_EASINGS: return ease(kind, value)
    return value * value * (3 - 2 * value)


def evaluate_track(track, time_seconds, *, start_time=0.0, reduced_motion=False):
    start = start_time + track.get("delay", 0)
    duration = 0 if reduced_motion else track.get("duration", 1)
    local = time_seconds - start
    total = duration * track.get("repeat", 1)
    fill = track.get("fill", "both")
    if local < 0:
        return track["keyframes"][0]["value"] if fill in {"backwards", "both"} else None
    if duration == 0 and local == 0:
        return track["keyframes"][-1]["value"]
    if local >= total:
        return track["keyframes"][-1]["value"] if fill in {"forwards", "both"} else None
    progress = (local % duration) / duration
    frames = track["keyframes"]
    i = bisect_right(frames,progress,key=lambda frame:frame["offset"])
    left,right=frames[i-1],frames[i]
    t = (progress-left["offset"])/(right["offset"]-left["offset"])
    easing = left.get("easing",track.get("easing","linear"))
    u = ease(easing,t,left.get("curve",track.get("curve"))) if easing=="custom" else _ease(t,easing)
    return interpolate(track,left,right,u)

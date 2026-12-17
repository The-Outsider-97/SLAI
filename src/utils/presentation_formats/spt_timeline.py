"""Deterministic slide state as a pure function of time and ordered event history."""
from __future__ import annotations

from copy import deepcopy

from .spt_animations import evaluate_track, validate_track
from .utils.spt_errors import ValidationError
from .utils.spt_helpers import finite


def validate_timeline(value, *, object_ids, max_tracks=10_000, max_keyframes=200_000):
    if not isinstance(value, dict) or set(value) != {"tracks", "events"}:
        raise ValidationError("timeline requires tracks and events")
    if len(value["tracks"]) > max_tracks: raise ValidationError("timeline track budget exceeded")
    clean = []
    count = 0; track_ids = set()
    for track in value["tracks"]:
        item = validate_track(track, object_ids=object_ids, max_keyframes=max_keyframes)
        if item["id"] in track_ids: raise ValidationError("duplicate animation track id")
        track_ids.add(item["id"])
        count += len(item["keyframes"])
        if count > max_keyframes: raise ValidationError("timeline keyframe budget exceeded")
        clean.append(item)
    events = value["events"]
    if not isinstance(events, list) or any(not isinstance(e, dict) for e in events):
        raise ValidationError("timeline events must be structured records")
    clean.sort(key=lambda x: x["order"])
    seen = set()
    cue, together = "absolute", set()  # what a "with-previous" track starts with, and what starts at that moment
    for item in clean:
        key = (item["target_id"], item["property"])
        if item["trigger"] != "with-previous":
            cue, together = item["trigger"], set()
        if item["composition"] == "replace" and key in seen and (
                cue not in {"on-click", "after-previous"} or key in together):
            raise ValidationError("start another effect on this property on click or after the previous effect")
        seen.add(key); together.add(key)
    from .spt_morph_spec import validate_chains
    validate_chains(clean)
    return {"tracks": clean, "events": deepcopy(events)}


def has_ordered_replacements(tracks):
    seen = set()
    for item in sorted(tracks, key=lambda t: t.get("order", 0)):
        key = (item["target_id"], item["property"])
        if key in seen and item.get("composition", "replace") == "replace":
            return True
        seen.add(key)
    return False


def _schedule(timeline, time_seconds, event_history, reduced_motion, *, automatic=False):
    now = finite(time_seconds, "playhead", minimum=0)
    clicks = [finite(e["time"], "click time", minimum=0) for e in event_history if e.get("kind") == "click"]
    if any(left > right for left, right in zip(clicks, clicks[1:])):
        raise ValidationError("clicks must be chronological")
    pending = iter(t for t in clicks if t <= now)
    previous_start = previous_end = finished = 0.0
    for track in sorted(timeline["tracks"], key=lambda item: item.get("order", 0)):
        if track.get("muted"): continue       # a muted track is left out of playback, build order included; it stays in the file
        trigger = track.get("trigger", "absolute")
        if trigger == "on-click": anchor = finished if automatic else next(pending, None)
        elif trigger == "with-previous": anchor = previous_start
        elif trigger == "after-previous": anchor = previous_end
        else: anchor = 0.0
        if anchor is None:
            previous_start = previous_end = None
        else:
            previous_start = anchor + track.get("delay", 0)
            previous_end = previous_start + (0 if reduced_motion else track.get("duration", 1) * track.get("repeat", 1))
            finished = max(finished,previous_end)
        yield track, anchor, previous_end


def preview_plan(timeline, reduced_motion=False):
    """Auto-click after the preceding builds settle. Keep authored delays and absolute starts."""
    starts, clicks, length = {}, [], 0
    for track, anchor, end in _schedule(timeline, 0, (), reduced_motion, automatic=True):
        starts[track["id"]] = anchor + track.get("delay",0)
        if track.get("trigger")=="on-click":
            clicks.append({"kind":"click","time":anchor})
        length = max(length,end)
    return starts,clicks,length


def active_until(timeline, time_seconds, event_history, reduced_motion):
    return max((end for _, _, end in _schedule(timeline, time_seconds, event_history, reduced_motion)
                if end is not None), default=0.0)


def sound_cues(timeline, time_seconds, event_history, reduced_motion):
    """`(track id, sound, start)` for every effect with a sound that has started."""
    return [(track["id"], track["sound"], anchor + track.get("delay", 0))
            for track, anchor, _ in _schedule(timeline, time_seconds, event_history, reduced_motion)
            if anchor is not None and track.get("sound") and anchor + track.get("delay", 0) <= time_seconds]


def evaluate_timeline(timeline, time_seconds, *, event_history=(), reduced_motion=False):
    """Resolve cues in authored order. Seeking never consumes future clicks."""
    state = {}
    seen = set()
    for track, anchor, _ in _schedule(timeline, time_seconds, event_history, reduced_motion):
        key = (track["target_id"], track["property"])
        subsequent = key in seen and track.get("composition", "replace") == "replace"
        seen.add(key)
        if subsequent and (anchor is None or time_seconds < anchor + track.get("delay", 0)):
            continue
        if anchor is None:
            value = track["keyframes"][0]["value"] if track.get("fill", "both") in {"both", "backwards"} else None
        else:
            value = evaluate_track(track, time_seconds, start_time=anchor, reduced_motion=reduced_motion)
        if value is None: continue
        target = state.setdefault(track["target_id"], {})
        prop = track["property"]
        if prop in ("rotation","scale_x","scale_y","width","height") and ("pivot" in track or track.get("effect")=="keyframe"):
            target[prop+"_pivot"] = track.get("pivot",[.5,.5])
        if prop in ("rotation","x","y"):
            target[prop+"_relative"] = track.get("relative",False)
        if prop == "typing":
            target["typing_unit"] = track.get("unit", "letter")
            target["typing_cursor"] = track.get("cursor", True)
        if track.get("composition") == "add" and isinstance(value, (int, float)):
            target[prop] = target.get(prop, 0.0) + value
        else: target[prop] = value
    return state

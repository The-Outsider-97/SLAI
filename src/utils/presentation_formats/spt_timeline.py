"""Deterministic slide state as a pure function of time and ordered event history."""
from __future__ import annotations

from copy import deepcopy

from .spt_animations import evaluate_track, validate_track
from .utils.spt_errors import ValidationError


def validate_timeline(value, *, object_ids, max_tracks=10_000, max_keyframes=200_000):
    if not isinstance(value, dict) or set(value) != {"tracks", "events"}:
        raise ValidationError("timeline requires tracks and events")
    if len(value["tracks"]) > max_tracks: raise ValidationError("timeline track budget exceeded")
    clean = []
    targets = set()
    count = 0; track_ids = set()
    for track in value["tracks"]:
        item = validate_track(track, object_ids=object_ids, max_keyframes=max_keyframes)
        if item["id"] in track_ids: raise ValidationError("duplicate animation track id")
        track_ids.add(item["id"])
        count += len(item["keyframes"])
        if count > max_keyframes: raise ValidationError("timeline keyframe budget exceeded")
        key = (item["target_id"], item["property"])
        if key in targets and item["composition"] == "replace":
            raise ValidationError("ambiguous replace tracks target the same property")
        targets.add(key); clean.append(item)
    events = value["events"]
    if not isinstance(events, list) or any(not isinstance(e, dict) for e in events):
        raise ValidationError("timeline events must be structured records")
    return {"tracks": sorted(clean, key=lambda x: (x["order"], x["id"])), "events": deepcopy(events)}


def evaluate_timeline(timeline, time_seconds, *, event_history=()):
    clicks = [e for e in event_history if e.get("kind") == "click" and isinstance(e.get("time"), (int, float))]
    state = {}
    previous_start = previous_end = 0.0
    for track in timeline["tracks"]:
        trigger = track["trigger"]
        if trigger == "absolute": start = 0.0
        elif trigger == "with-previous": start = previous_start
        elif trigger == "after-previous": start = previous_end
        else:
            index = sum(1 for t in timeline["tracks"] if t["order"] < track["order"] and t["trigger"] == "on-click")
            if index >= len(clicks): continue
            start = float(clicks[index]["time"])
        value = evaluate_track(track, float(time_seconds), start_time=start)
        previous_start, previous_end = start, start + track["delay"] + track["duration"] * track["repeat"]
        if value is None: continue
        target = state.setdefault(track["target_id"], {})
        prop = track["property"]
        if track["composition"] == "add" and isinstance(value, (int, float)):
            target[prop] = target.get(prop, 0.0) + value
        else: target[prop] = value
    return state

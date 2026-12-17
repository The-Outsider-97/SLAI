"""Editing keyframes as a group: stable key identities, one transaction per gesture, and the rules that keep a track valid.

A track's keys are stored as offsets 0..1 of its duration, with the first key at 0 and the last at 1. Every edit here works in
seconds on the track's own clock (offset times duration) and then settles the track again:

* the earliest key becomes offset 0 and the latest offset 1; the track's delay and duration change to match, so no key moves in
  slide time because another one was trimmed or dragged past an end;
* a track cannot start before the beginning of its cue, so a drag that would do that is refused (negative time);
* two keys closer than `MIN_GAP` seconds are a collision. The edit is refused, unless the caller asks for the key it lands on to
  be replaced;
* fewer than two keys left removes the track (a single key is no animation).

Only tracks the timeline authors (effect "keyframe") are edited. Paths and effects have their own editors.
"""
from __future__ import annotations

from copy import deepcopy

from .spt_animations import EASINGS, validate_track
from .spt_interpolation import COLORS, DISCRETE, RANGES, checked_curve
from .spt_timeline import preview_plan
from .utils.spt_errors import ConflictError, ReferenceError, ValidationError
from .utils.spt_helpers import finite, new_id

AUTHORED = "keyframe"
MIN_GAP = 1e-4          # seconds: keys closer than this are one key
MIN_SPAN = 0.05         # seconds: the shortest a track can become
ACTIONS = ("move", "scale", "delete", "duplicate", "reverse", "easing", "value", "retarget")

# Properties whose keys can move to one another's tracks: what a number means has to stay the same.
_CLASSES = {
    "length": {"x", "y", "width", "height", "corner_radius", "stroke_width", "shift_x", "shift_y", "path_x", "path_y"},
    "scale": {"scale_x", "scale_y"},
    "angle": {"rotation", "spin", "path_turn"},
    "alpha": {"opacity"},
    "pivot": {"pivot_x", "pivot_y"},
    "color": set(COLORS),
    "flag": {"italic", "underline", "strike", "visible"},
}
_FLIPPED = {"ease-in": "ease-out", "ease-out": "ease-in"}


def compatible(left: str, right: str) -> bool:
    """Keys of `left` can live in a `right` track: the same property, or two of a kind (x and y, fill and stroke color)."""
    if left == right:
        return True
    return any(left in group and right in group for group in _CLASSES.values())


def ensure_ids(track: dict) -> None:
    """Give every key an identity that survives edits, copies, reordering and undo. Existing identities are kept."""
    seen = set()
    for key in track["keyframes"]:
        if not key.get("id") or key["id"] in seen:
            key["id"] = new_id()
        seen.add(key["id"])


def ensure_all_ids(tracks: list) -> None:
    for track in tracks:
        ensure_ids(track)


def _track(slide, track_id):
    track = next((t for t in slide["timeline"]["tracks"] if t["id"] == track_id), None)
    if track is None:
        raise ReferenceError("animation does not exist")
    return track


def _authored(slide, work, track_id):
    track = _track(slide, track_id)
    if track.get("effect") != AUTHORED:
        raise ValidationError("only keyframe tracks are edited here; paths and effects have their own editors")
    if work["elements"][track["target_id"]]["locked"]:
        raise ConflictError("element is locked")
    return track


def _starts(slide) -> dict:
    return preview_plan(slide["timeline"])[0]


def _local(track):
    duration = track.get("duration", 1.0)
    return [k["offset"] * duration for k in track["keyframes"]]


def settle(track: dict, entries: list, *, replace: bool = False) -> bool:
    """Rebuild a track from `(seconds on the track's old clock, key)` pairs. Returns False when too few keys are left."""
    entries = sorted(entries, key=lambda pair: pair[0])
    if replace:      # a key that lands on another takes its place: the later pair in `entries` input order wins
        merged = []
        for pair in entries:
            if merged and abs(pair[0] - merged[-1][0]) < MIN_GAP:
                merged[-1] = pair
            else:
                merged.append(pair)
        entries = merged
    for (a, _), (b, _) in zip(entries, entries[1:]):
        if b - a < MIN_GAP:
            raise ConflictError("two keys would sit at the same time; move one of them or choose to replace")
    if len(entries) < 2:
        return False
    first, last = entries[0][0], entries[-1][0]
    if last - first < MIN_SPAN:
        raise ValidationError(f"a track needs at least {MIN_SPAN} s between its first and last key")
    delay = track.get("delay", 0.0) + first
    if delay < -1e-9:
        raise ValidationError("keys cannot move before the start of the animation")
    span = last - first
    frames = []
    for seconds, key in entries:
        offset = round(min(1.0, max(0.0, (seconds - first) / span)), 9)
        frames.append({**key, "offset": offset})
    frames[0]["offset"], frames[-1]["offset"] = 0.0, 1.0
    for a, b in zip(frames, frames[1:]):
        if b["offset"] <= a["offset"]:
            raise ConflictError("two keys would sit at the same time; move one of them or choose to replace")
    track["keyframes"] = frames
    track["delay"] = round(max(0.0, delay), 9)
    track["duration"] = round(span, 9)
    return True


def _mirror(key: dict) -> dict:
    """The same key as seen with time running the other way: eases swap, a custom curve is flipped end for end."""
    out = dict(key)
    if out.get("easing") in _FLIPPED:
        out["easing"] = _FLIPPED[out["easing"]]
    if out.get("curve"):
        x1, y1, x2, y2 = out["curve"]
        out["curve"] = [round(1 - x2, 6), round(1 - y2, 6), round(1 - x1, 6), round(1 - y1, 6)]
    return out


def _selection(slide, work, refs) -> dict:
    """`{track id: {key ids}}` for refs of `{track_id, key_id}`; a track marked `sync` brings its partners' keys at the same time."""
    if not isinstance(refs, list) or not refs or len(refs) > 5000:
        raise ValidationError("select between 1 and 5000 keys")
    chosen: dict = {}
    for ref in refs:
        if not isinstance(ref, dict) or set(ref) != {"track_id", "key_id"}:
            raise ValidationError("a key is addressed by its track and key id")
        track = _authored(slide, work, ref["track_id"])
        key_id = ref["key_id"]
        if isinstance(key_id, str) and key_id.startswith("#") and key_id[1:].isdigit():
            # a deck saved before keys had identities: its keys are addressed by place for the one gesture that gives them ids
            index = int(key_id[1:])
            if index >= len(track["keyframes"]):
                raise ReferenceError("key does not exist")
            key_id = track["keyframes"][index]["id"]
        if not any(k.get("id") == key_id for k in track["keyframes"]):
            raise ReferenceError("key does not exist")
        chosen.setdefault(track["id"], set()).add(key_id)
    return chosen


def _synced(slide, chosen: dict, starts: dict) -> dict:
    """Keys in a synchronized group (tracks of one object sharing `sync`) that sit at the same moment follow each other."""
    out = {tid: set(ids) for tid, ids in chosen.items()}
    by_id = {t["id"]: t for t in slide["timeline"]["tracks"]}
    for tid, ids in chosen.items():
        track = by_id[tid]
        group = track.get("sync")
        if not group:
            continue
        moments = [starts.get(tid, track.get("delay", 0)) + k["offset"] * track.get("duration", 1.0)
                   for k in track["keyframes"] if k.get("id") in ids]
        for other in slide["timeline"]["tracks"]:
            if other["id"] == tid or other.get("effect") != AUTHORED or other["target_id"] != track["target_id"] or other.get("sync") != group:
                continue
            base = starts.get(other["id"], other.get("delay", 0))
            for k in other["keyframes"]:
                when = base + k["offset"] * other.get("duration", 1.0)
                if any(abs(when - m) < MIN_GAP * 10 for m in moments):
                    out.setdefault(other["id"], set()).add(k["id"])
    return out


def _check(track, work, slide):
    validate_track(track, object_ids=set(slide["object_ids"]))


def edit_keys(slide: dict, work: dict, operation: dict) -> set:
    """One gesture on a set of keys, applied to all of them or to none. Returns the ids of everything changed."""
    action = operation.get("action")
    if action not in ACTIONS:
        raise ValidationError("unknown key action")
    replace = operation.get("on_collision", "reject")
    if replace not in {"reject", "replace"}:
        raise ValidationError("on_collision is reject or replace")
    starts = _starts(slide)
    for track in slide["timeline"]["tracks"]:
        if track.get("effect") == AUTHORED:
            ensure_ids(track)
    chosen = _selection(slide, work, operation.get("keys"))
    if operation.get("linked", True):
        chosen = _synced(slide, chosen, starts)
        for tid in chosen:
            _authored(slide, work, tid)
    changed, removed, made = set(), [], []
    new_keys: dict = {}
    if action == "retarget":
        return _retarget(slide, work, operation, chosen, starts)
    for tid, ids in chosen.items():
        track = _track(slide, tid)
        duration = track.get("duration", 1.0)
        entries = [(k["offset"] * duration, deepcopy(k)) for k in track["keyframes"]]
        picked = [pair for pair in entries if pair[1]["id"] in ids]
        rest = [pair for pair in entries if pair[1]["id"] not in ids]
        if action == "move":
            delta = finite(operation.get("delta"), "move", minimum=-86400, maximum=86400)
            entries = rest + [(t + delta, k) for t, k in picked]
        elif action == "scale":
            factor = finite(operation.get("factor"), "stretch", minimum=0.01, maximum=100)
            anchor = finite(operation.get("anchor", 0), "anchor", minimum=0, maximum=86400)
            base = starts.get(tid, track.get("delay", 0.0))
            entries = rest + [(anchor + factor * (base + t - anchor) - base, k) for t, k in picked]
        elif action == "delete":
            entries = rest
        elif action == "duplicate":
            delta = finite(operation.get("delta"), "offset", minimum=-86400, maximum=86400)
            copies = [(t + delta, {**deepcopy(k), "id": new_id()}) for t, k in picked]
            new_keys[tid] = [k["id"] for _, k in copies]
            entries = entries + copies
        elif action == "reverse":
            if len(picked) < 2:
                raise ValidationError("select at least two keys of a track to reverse")
            picked.sort(key=lambda p: p[0])
            low, high = picked[0][0], picked[-1][0]
            # the keys keep their values; their times mirror, and each segment's ease runs the other way
            mirrored = [(low + high - t, k) for t, k in picked]
            mirrored.sort(key=lambda p: p[0])
            eases = [_mirror({k: v for k, v in key.items() if k in {"easing", "curve"}}) for _, key in picked[:-1]][::-1]
            flipped = []
            for index, (t, key) in enumerate(mirrored):
                key = {k: v for k, v in key.items() if k not in {"easing", "curve"}}
                if index < len(eases):
                    key.update(eases[index])
                flipped.append((t, key))
            entries = rest + flipped
        elif action == "easing":
            easing = operation.get("easing")
            if easing not in EASINGS | {"custom"}:
                raise ValidationError("unsupported animation easing")
            if track["property"] in DISCRETE and easing != "step":
                raise ValidationError(f"{track['property']} switches at a key: its segments can only hold")
            if easing == "custom":
                curve = checked_curve(operation.get("curve"))
            updated = []
            last = max(t for t, _ in entries)
            for t, k in entries:
                if k["id"] in ids and t < last - 1e-12:
                    k = {key: value for key, value in k.items() if key not in {"easing", "curve"}}
                    k["easing"] = easing
                    if easing == "custom":
                        k["curve"] = curve
                updated.append((t, k))
            entries = updated
        elif action == "value":
            entries = rest + [(t, {**k, "value": operation["value"]}) for t, k in picked]
        if not settle(track, entries, replace=replace == "replace"):
            removed.append(tid)
        else:
            _check(track, work, slide)
        changed.add(tid)
    if removed:
        slide["timeline"]["tracks"] = [t for t in slide["timeline"]["tracks"] if t["id"] not in removed]
    changed.add(slide["id"])
    return changed


def _retarget(slide, work, operation, chosen, starts) -> set:
    """Move keys into another keyframe track of a compatible property, keeping each key at the same moment on the slide."""
    destination = _authored(slide, work, operation.get("to_track"))
    changed = {destination["id"], slide["id"]}
    moving = []
    for tid, ids in chosen.items():
        if tid == destination["id"]:
            continue
        source = _track(slide, tid)
        if not compatible(source["property"], destination["property"]):
            raise ValidationError(f"{source['property'].replace('_', ' ')} keys do not fit a {destination['property'].replace('_', ' ')} track")
        base = starts.get(tid, source.get("delay", 0.0))
        duration = source.get("duration", 1.0)
        entries = [(k["offset"] * duration, deepcopy(k)) for k in source["keyframes"]]
        taken = [(base + t, k) for t, k in entries if k["id"] in ids]
        rest = [(t, k) for t, k in entries if k["id"] not in ids]
        moving.extend(taken)
        if not settle(source, rest):
            slide["timeline"]["tracks"] = [t for t in slide["timeline"]["tracks"] if t["id"] != tid]
        else:
            _check(source, work, slide)
        changed.add(tid)
    if not moving:
        raise ValidationError("choose keys of another track to move")
    base = starts.get(destination["id"], destination.get("delay", 0.0))
    duration = destination.get("duration", 1.0)
    entries = [(k["offset"] * duration, k) for k in destination["keyframes"]]
    for when, key in moving:
        entries.append((when - base, {**key, "id": key["id"]}))
    if not settle(destination, entries, replace=operation.get("on_collision") == "replace"):
        raise ValidationError("not enough keys")
    _check(destination, work, slide)
    return changed


# ------------------------------------------------------------------------------------------------ paste and the Painter

def _base_value(element: dict, prop: str):
    bounds, transform = element["bounds"], element.get("transform") or {}
    if prop in {"x", "y", "width", "height"}:
        return bounds[prop]
    if prop == "rotation":
        return transform.get("rotation", 0.0)
    return None


def paste_keys(slide: dict, work: dict, operation: dict) -> set:
    """Put copied keys on an object at a moment. Each copied property goes to that property's track (made if needed), as
    absolute values, or relative: x, y and rotation keep their change from the first copied key, starting where the object is."""
    target = operation.get("element_id")
    if target not in slide["object_ids"]:
        raise ReferenceError("element is not on this slide")
    if work["elements"][target]["locked"]:
        raise ConflictError("element is locked")
    items = operation.get("items")
    if not isinstance(items, list) or not items or len(items) > 5000:
        raise ValidationError("paste between 1 and 5000 keys")
    at = finite(operation.get("at", 0), "paste time", minimum=0, maximum=86400)
    relative = operation.get("placement", "absolute")
    if relative not in {"absolute", "relative"}:
        raise ValidationError("placement is absolute or relative")
    by_property: dict = {}
    for item in items:
        if not isinstance(item, dict) or not {"property", "time", "value"} <= set(item) or set(item) - {"property", "time", "value", "easing", "curve"}:
            raise ValidationError("a copied key has a property, a time and a value")
        by_property.setdefault(item["property"], []).append(item)
    allowed = operation.get("properties")
    if allowed is not None:
        by_property = {p: v for p, v in by_property.items() if p in allowed}
    if not by_property:
        raise ValidationError("none of the copied properties were chosen")
    starts = _starts(slide)
    changed = {slide["id"]}
    element = work["elements"][target]
    for prop, keys in by_property.items():
        keys.sort(key=lambda k: k["time"])
        track = next((t for t in slide["timeline"]["tracks"]
                      if t["target_id"] == target and t["property"] == prop and t.get("effect") == AUTHORED), None)
        shift = 0.0
        if relative == "relative" and prop in {"x", "y", "rotation"}:
            here = _base_value(element, prop)
            shift = (here if here is not None else 0.0) - keys[0]["value"]
            if track is not None and track.get("relative"):
                shift = 0.0       # a relative track already measures from where the object is
        entries = []
        for key in keys:
            frame = {"id": new_id(), "value": key["value"] + shift if shift and isinstance(key["value"], (int, float)) else key["value"]}
            for name in ("easing", "curve"):
                if key.get(name) is not None:
                    frame[name] = key[name]
            entries.append((at + finite(key["time"], "key time", minimum=0, maximum=86400), frame))
        if track is None:
            track = {"id": new_id(), "target_id": target, "property": prop, "effect": AUTHORED,
                     "easing": "linear", "delay": 0.0, "duration": 1.0, "repeat": 1, "fill": "both",
                     "composition": "replace", "trigger": "absolute",
                     "order": max((t.get("order", 0) for t in slide["timeline"]["tracks"]), default=-1) + 1,
                     "keyframes": [{"offset": 0.0, "value": entries[0][1]["value"]}, {"offset": 1.0, "value": entries[-1][1]["value"]}]}
            if len(entries) < 2:    # one copied key: hold it for a moment so there is something to animate
                entries.append((entries[0][0] + 1.0, {**deepcopy(entries[0][1]), "id": new_id()}))
            track["delay"] = round(entries[0][0], 9)
            track["duration"] = round(max(MIN_SPAN, entries[-1][0] - entries[0][0]), 9)
            track["keyframes"] = []
            ensure_ids({"keyframes": [k for _, k in entries]})
            settle(track, [(t - entries[0][0], k) for t, k in entries], replace=True)
            track["delay"] = round(entries[0][0], 9)
            validate_track(track, object_ids=set(slide["object_ids"]))
            slide["timeline"]["tracks"].append(track)
        else:
            ensure_ids(track)
            base = starts.get(track["id"], track.get("delay", 0.0))
            duration = track.get("duration", 1.0)
            existing = [(k["offset"] * duration, deepcopy(k)) for k in track["keyframes"]]
            incoming = [(t - base, k) for t, k in entries]
            if any(t < -1e-9 for t, _ in incoming):
                raise ValidationError("keys cannot be pasted before the start of the animation")
            if not settle(track, existing + incoming, replace=operation.get("on_collision") == "replace"):
                raise ValidationError("not enough keys")
            _check(track, work, slide)
        changed.add(track["id"])
    return changed


def paint_animation(slide: dict, work: dict, operation: dict) -> set:
    """Copy the keyframe tracks of one object onto others (the Animation Painter): fresh ids everywhere, timing kept, and
    x, y and rotation measured from where each target is when `placement` is relative."""
    source = operation.get("source_id")
    targets = operation.get("target_ids")
    for element_id in [source, *(targets or [])]:
        if element_id not in slide["object_ids"]:
            raise ReferenceError("element is not on this slide")
    if not isinstance(targets, list) or not targets or source in targets or len(set(targets)) != len(targets):
        raise ValidationError("choose other objects to paint")
    for target in targets:
        if work["elements"][target]["locked"]:
            raise ConflictError("element is locked")
    only = operation.get("properties")
    placement = operation.get("placement", "relative")
    if placement not in {"absolute", "relative"}:
        raise ValidationError("placement is absolute or relative")
    originals = [t for t in slide["timeline"]["tracks"]
                 if t["target_id"] == source and t.get("effect") == AUTHORED and "morph" not in t and (only is None or t["property"] in only)]
    if not originals:
        raise ValidationError("the first object has no keyframes to copy")
    order = max((t.get("order", 0) for t in slide["timeline"]["tracks"]), default=-1) + 1
    changed = {slide["id"]}
    for target in targets:
        element = work["elements"][target]
        for original in originals:
            clone = deepcopy(original)
            clone.update({"id": new_id(), "target_id": target, "order": order})
            order += 1
            clone.pop("sync", None)
            for key in clone["keyframes"]:
                key["id"] = new_id()
            prop = clone["property"]
            if placement == "relative" and prop in {"x", "y", "rotation"} and not clone.get("relative"):
                here, there = _base_value(element, prop), _base_value(work["elements"][source], prop)
                delta = (here or 0.0) - (there or 0.0)
                for key in clone["keyframes"]:
                    key["value"] = key["value"] + delta
            slide["timeline"]["tracks"].append(validate_track(clone, object_ids=set(slide["object_ids"])))
            changed.add(clone["id"])
    return changed


def _frames(*pairs):
    return [{"offset": o, "value": v, **({"easing": e} if e else {})} for o, v, e in pairs]


def _preset(name: str, element: dict, canvas: dict):
    w, h = canvas["width"], canvas["height"]
    b = element["bounds"]
    far_x, far_y = b["x"] + b["width"] + 20, b["y"] + b["height"] + 20
    table = {
        "slide-in-left": [("x", [(0, -far_x, "ease-out"), (1, 0, None)], 0.6, True)],
        "slide-in-right": [("x", [(0, w - b["x"] + 20, "ease-out"), (1, 0, None)], 0.6, True)],
        "slide-in-top": [("y", [(0, -far_y, "ease-out"), (1, 0, None)], 0.6, True)],
        "slide-in-bottom": [("y", [(0, h - b["y"] + 20, "ease-out"), (1, 0, None)], 0.6, True)],
        "fade-in": [("opacity", [(0, 0, "ease-in-out"), (1, 1, None)], 0.6, False)],
        "fade-out": [("opacity", [(0, 1, "ease-in-out"), (1, 0, None)], 0.6, False)],
        "pop": [("scale_x", [(0, 0.2, "ease-out"), (0.7, 1.12, "ease-in-out"), (1, 1, None)], 0.5, False),
                ("scale_y", [(0, 0.2, "ease-out"), (0.7, 1.12, "ease-in-out"), (1, 1, None)], 0.5, False)],
        "pulse": [("scale_x", [(0, 1, "ease-in-out"), (0.5, 1.1, "ease-in-out"), (1, 1, None)], 0.8, False),
                  ("scale_y", [(0, 1, "ease-in-out"), (0.5, 1.1, "ease-in-out"), (1, 1, None)], 0.8, False)],
        "shake": [("x", [(0, 0, "ease-in-out"), (.2, -12, "ease-in-out"), (.4, 12, "ease-in-out"), (.6, -10, "ease-in-out"), (.8, 8, "ease-in-out"), (1, 0, None)], 0.5, True)],
        "swing": [("rotation", [(0, 0, "ease-in-out"), (.25, 14, "ease-in-out"), (.5, -10, "ease-in-out"), (.75, 6, "ease-in-out"), (1, 0, None)], 0.9, True)],
        "spin": [("rotation", [(0, 0, "ease-in-out"), (1, 360, None)], 1.0, True)],
    }
    return table[name]


PRESETS = ("slide-in-left", "slide-in-right", "slide-in-top", "slide-in-bottom", "fade-in", "fade-out", "pop", "pulse", "shake", "swing", "spin")


def apply_preset(slide: dict, work: dict, operation: dict) -> set:
    """A named motion as ordinary keyframe tracks the person can edit, with fresh ids for each object it is applied to."""
    name = operation.get("preset")
    if name not in PRESETS:
        raise ValidationError("unknown motion preset")
    targets = operation.get("element_ids")
    if not isinstance(targets, list) or not targets or len(set(targets)) != len(targets):
        raise ValidationError("select objects to animate")
    at = finite(operation.get("at", 0), "start time", minimum=0, maximum=86400)
    scale = finite(operation.get("speed", 1), "speed", minimum=0.1, maximum=10)
    only = operation.get("properties")
    trigger = operation.get("trigger", "absolute")
    changed = {slide["id"]}
    order = max((t.get("order", 0) for t in slide["timeline"]["tracks"]), default=-1) + 1
    for target in targets:
        if target not in slide["object_ids"]:
            raise ReferenceError("element is not on this slide")
        if work["elements"][target]["locked"]:
            raise ConflictError("element is locked")
        for prop, frames, seconds, relative in _preset(name, work["elements"][target], work["canvas"]):
            if only is not None and prop not in only:
                continue
            track = {"id": new_id(), "target_id": target, "property": prop, "effect": AUTHORED, "easing": "linear",
                     "delay": at, "duration": round(seconds / scale, 6), "repeat": 1, "fill": "both", "composition": "replace",
                     "trigger": trigger, "order": order, "relative": relative,
                     "keyframes": [{"id": new_id(), **f} for f in _frames(*frames)]}
            order += 1
            slide["timeline"]["tracks"].append(validate_track(track, object_ids=set(slide["object_ids"])))
            changed.add(track["id"])
    return changed


def update_tracks(slide: dict, work: dict, operation: dict) -> set:
    """Mute or unmute tracks and put them in a synchronized group. Muted tracks are left out of playback, never deleted."""
    ids = operation.get("track_ids")
    updates = operation.get("updates")
    if not isinstance(ids, list) or not ids or not isinstance(updates, dict) or set(updates) - {"muted", "sync"}:
        raise ValidationError("choose tracks and muted or sync")
    changed = {slide["id"]}
    for track_id in ids:
        track = _track(slide, track_id)
        if work["elements"][track["target_id"]]["locked"]:
            raise ConflictError("element is locked")
        if "muted" in updates:
            if type(updates["muted"]) is not bool:
                raise ValidationError("muted is true or false")
            if updates["muted"]:
                track["muted"] = True
            else:
                track.pop("muted", None)
        if "sync" in updates:
            value = updates["sync"]
            if value in (None, ""):
                track.pop("sync", None)
            elif isinstance(value, str) and 0 < len(value) <= 40 and track.get("effect") == AUTHORED:
                track["sync"] = value
            else:
                raise ValidationError("a synchronized group has a short name and holds keyframe tracks")
        changed.add(track_id)
    return changed

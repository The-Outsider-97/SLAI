"""A motion path: an object travels from where it sits through further points, each leg with its own duration.

It is stored as one pair of ordinary tracks (`path_x`, `path_y`, fractions of the slide) measured from the object's own
position, so moving the object moves its whole path, and other effects can run on top of it.
"""
from __future__ import annotations

from .spt_animations import validate_track
from .spt_motion import MAX_POINTS, is_plain, sample, validate_motion
from .utils.spt_errors import ValidationError
from .utils.spt_helpers import new_id

PATH_EFFECT = "path"


OPTIONS = ("trigger", "delay", "smooth", "shape", "orient", "face", "back", "repeat", "constant", "reverse")


def recipe(points, *, smooth=True, shape="straight", orient="keep", face=0, back=False, repeat=1, constant=False, reverse=False):
    """The full, checked recipe for `points`; a point with no easing of its own gets the path-wide one."""
    if not isinstance(points, list) or not 0 < len(points) <= MAX_POINTS:
        raise ValidationError(f"a motion path has 1 to {MAX_POINTS} points after its start")
    fill = "ease-in-out" if smooth else "linear"
    return validate_motion({"points": [{**p, "easing": p.get("easing", fill)} if isinstance(p, dict) else p for p in points],
                            "shape": shape, "orient": orient, "face": face, "back": back, "repeat": repeat, "constant": constant, "reverse": reverse})


def path_tracks(element_id, points, canvas, *, trigger="on-click", delay=0.0, order=0, sound=None, **options):
    """`points` are `{x, y, duration}` (and optionally easing, wait, turn): the offset in points from the object's
    position and the seconds to get there. Options: smooth, shape, orient, face, back, repeat."""
    spec = recipe(points, **options)
    if is_plain(spec):
        # One keyframe per point, eased by the track itself: the form every version of SPT writes.
        legs = [(p["x"] / canvas["width"], p["y"] / canvas["height"], p["duration"]) for p in spec["points"]]
        total = sum(leg[2] for leg in legs)
        offsets, passed = [0.0], 0.0
        for leg in legs:
            passed += leg[2]
            offsets.append(passed / total)
        offsets[-1] = 1.0
        frames = {"path_x": [0.0] + [leg[0] for leg in legs], "path_y": [0.0] + [leg[1] for leg in legs]}
        frames = {k: [{"offset": o, "value": v} for o, v in zip(offsets, values)] for k, values in frames.items()}
        easing, extra = spec["points"][0]["easing"], None
    else:
        run = sample(spec, canvas)
        total = run["total"]
        frames = {"path_x": [{"offset": o, "value": v} for o, v in run["x"]],
                  "path_y": [{"offset": o, "value": v} for o, v in run["y"]]}
        if run["turn"]:
            frames["path_turn"] = [{"offset": o, "value": v} for o, v in run["turn"]]
        easing, extra = "linear", spec
    tracks = []
    for axis, (prop, keyframes) in enumerate(frames.items()):
        track = {"id": new_id(), "target_id": element_id, "property": prop, "effect": PATH_EFFECT,
                 "easing": easing, "duration": total, "delay": delay if axis == 0 else 0.0,
                 "trigger": trigger if axis == 0 else "with-previous", "order": order + axis, "fill": "both",
                 "keyframes": keyframes}
        if spec["repeat"] > 1: track["repeat"] = spec["repeat"]
        if axis == 0:
            if sound: track["sound"] = sound
            if extra: track["motion"] = extra
        tracks.append(track)
    return tracks


def set_paths(slide, element_ids, points, canvas, *, trigger="on-click", delay=0.0, **options):
    """Give several objects the same path as one block: the first starts on `trigger`, the others start with it."""
    tracks = sorted(slide["timeline"]["tracks"], key=lambda t: t.get("order", 0))
    old = [t for t in tracks if t["target_id"] in element_ids and t.get("effect") == PATH_EFFECT]
    at = tracks.index(old[0]) if old else len(tracks)
    kept = [t for t in tracks if t not in old]
    if points:
        # The object that already led keeps leading, so a re-edit does not reshuffle the sequence.
        lead = old[0]["target_id"] if old else element_ids[0]
        block = []
        for target in [lead, *(i for i in element_ids if i != lead)]:
            sound = next((t["sound"] for t in old if t["target_id"] == target and t.get("sound")), None)
            first = not block
            new = path_tracks(target, points, canvas, trigger=trigger if first else "with-previous",
                              delay=delay if first else 0.0, sound=sound, **options)
            block.extend(validate_track(t, object_ids={target}) for t in new)
        kept[at:at] = block
    for order, track in enumerate(kept):
        track["order"] = order
    slide["timeline"]["tracks"] = kept


def set_path(slide, element_id, points, canvas, **options):
    """Replace the object's path (an empty list removes it), keeping its place in the sequence and its sound."""
    tracks = sorted(slide["timeline"]["tracks"], key=lambda t: t.get("order", 0))
    old = [t for t in tracks if t["target_id"] == element_id and t.get("effect") == PATH_EFFECT]
    at = tracks.index(old[0]) if old else len(tracks)
    kept = [t for t in tracks if t not in old]
    if points:
        if old:
            options.setdefault("sound", old[0].get("sound"))
        new = path_tracks(element_id, points, canvas, **options)
        kept[at:at] = [validate_track(t, object_ids={element_id}) for t in new]
    for order, track in enumerate(kept):
        track["order"] = order
    slide["timeline"]["tracks"] = kept

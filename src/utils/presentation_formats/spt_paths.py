"""A motion path: an object travels from where it sits through further points, each leg with its own duration.

It is stored as one pair of ordinary tracks (`path_x`, `path_y`, fractions of the slide) measured from the object's own
position, so moving the object moves its whole path, and other effects can run on top of it.
"""
from __future__ import annotations

from .spt_animations import validate_track
from .spt_motion import MAX_POINTS, PLAIN_EASINGS, is_plain, sample, validate_motion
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


def _frames(spec, canvas):
    """The keyframes a recipe is stored as: ({property: [{offset, value}]}, total seconds, track easing, recipe to keep or None)."""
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
        return frames, total, spec["points"][0]["easing"], None
    run = sample(spec, canvas)
    frames = {"path_x": [{"offset": o, "value": v} for o, v in run["x"]],
              "path_y": [{"offset": o, "value": v} for o, v in run["y"]]}
    if run["turn"]:
        frames["path_turn"] = [{"offset": o, "value": v} for o, v in run["turn"]]
    return frames, run["total"], "linear", spec


def path_tracks(element_id, points, canvas, *, trigger="on-click", delay=0.0, order=0, sound=None, **options):
    """`points` are `{x, y, duration}` (and optionally easing, wait, turn): the offset in points from the object's
    position and the seconds to get there. Options: smooth, shape, orient, face, back, repeat."""
    spec = recipe(points, **options)
    frames, total, easing, extra = _frames(spec, canvas)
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


# ---------------------------------------------------------------------------------------------------------------------
# One animation model. A motion path is a *group* of path tracks (path_x, path_y and, when the object turns, path_turn) that
# always change together, and the recipe stored on path_x says how they were made. The Keyframe Timeline shows that same
# group as one row whose keys are the waypoints. Tracks that no longer fit their recipe are never silently "fixed":
# an edit that would split them is refused, and `convert_path_to_keys` / `convert_keys_to_path` are the explicit ways
# between the two views.
# ---------------------------------------------------------------------------------------------------------------------
GROUP_PROPERTIES = ("path_x", "path_y", "path_turn")
_EPS = 1e-9


def path_group(tracks, element_id):
    """`{property: track}` of the element's path tracks, in the order they are stored."""
    group = {}
    for track in tracks:
        if track["target_id"] == element_id and track.get("effect") == PATH_EFFECT:
            if track["property"] in group: group.setdefault("_duplicate", track)
            group[track["property"]] = track
    return group


def _same(frames, expected):
    return (len(frames) == len(expected)
            and all(abs(a["offset"] - b["offset"]) <= _EPS and abs(a["value"] - b["value"]) <= _EPS for a, b in zip(frames, expected)))


def group_problem(group, canvas):
    """Why this path group no longer works as one path, or None when it does."""
    if "_duplicate" in group: return "an object has two path tracks for the same direction"
    x, y, turn = group.get("path_x"), group.get("path_y"), group.get("path_turn")
    if x is None or y is None: return "a motion path needs both its horizontal and its vertical track"
    for other in (y, turn):
        if other is None: continue
        if other["duration"] != x["duration"] or other.get("repeat", 1) != x.get("repeat", 1) or other.get("delay", 0) != 0 \
                or other.get("trigger") != "with-previous":
            return "the tracks of a motion path must share its duration and repeat, and start with its first track"
    spec = x.get("motion")
    if spec is None:
        if [f["offset"] for f in x["keyframes"]] != [f["offset"] for f in y["keyframes"]]:
            return "the horizontal and vertical keys of a motion path must sit at the same times"
        return "a path_turn track needs the route that made it" if turn else None
    try:
        frames, total, _easing, _extra = _frames(validate_motion(spec), canvas)
    except ValidationError as error:
        return str(error)
    if abs(total - x["duration"]) > 1e-6: return "the duration no longer matches the route"
    if set(frames) != {t for t in ("path_x", "path_y", "path_turn") if t in group}:
        return "the turning of the route no longer matches its tracks"
    if not all(_same(group[prop]["keyframes"], keys) for prop, keys in frames.items()):
        return "the keys no longer follow the route"
    return None


def path_status(tracks, element_id, canvas):
    """`None` for no path, else `{"ok": bool, "problem": str|None, "recipe": bool}`: what the timeline and editor show."""
    group = path_group(tracks, element_id)
    if not group: return None
    problem = group_problem(group, canvas)
    return {"ok": problem is None, "problem": problem, "recipe": "motion" in group.get("path_x", {})}


def guard_paths(before, after, canvas):
    """Refuse an edit that changes a path group so its tracks no longer move together. A group left exactly as it was
    is not looked at, so a deck made before this check stays readable and editable."""
    old = {}
    for track in before:
        if track.get("effect") == PATH_EFFECT: old.setdefault(track["target_id"], []).append(track)
    for target in {t["target_id"] for t in after if t.get("effect") == PATH_EFFECT}:
        now = [t for t in after if t["target_id"] == target and t.get("effect") == PATH_EFFECT]
        if sorted(map(repr, now)) == sorted(map(repr, old.get(target, []))): continue
        problem = group_problem(path_group(after, target), canvas)
        if problem:
            raise ValidationError("A motion path moves as one: " + problem + ". Edit it in the path editor, or convert it to keyframes first.")


def _renumber(tracks):
    for order, track in enumerate(tracks): track["order"] = order


def convert_path_to_keys(slide, element_id, canvas):
    """Turn the object's motion path into ordinary Keyframe Timeline tracks (x and y, and rotation when the route turns),
    relative to where the object sits. The movement is identical; what is lost is the route recipe, so the path editor no
    longer opens it."""
    tracks = sorted(slide["timeline"]["tracks"], key=lambda t: t.get("order", 0))
    group = path_group(tracks, element_id)
    if not group: raise ValidationError("this object has no motion path")
    taken = {t["property"] for t in tracks if t["target_id"] == element_id and t.get("effect") != PATH_EFFECT}
    if taken & {"x", "y", "rotation"}:
        raise ValidationError("this object already has position or rotation keys; remove or merge them before converting its path")
    scale = {"path_x": ("x", canvas["width"]), "path_y": ("y", canvas["height"]), "path_turn": ("rotation", 1)}
    made = []
    for prop, track in group.items():
        name, factor = scale[prop]
        new = {key: value for key, value in track.items() if key not in ("id", "property", "effect", "motion", "keyframes", "sound")}
        new.update({"id": new_id(), "property": name, "effect": "keyframe", "relative": True, "easing": track.get("easing", "linear"),
                    "keyframes": [{**f, "value": f["value"] * factor} for f in track["keyframes"]]})
        if prop == "path_turn": new["pivot"] = [0.5, 0.5]
        if track.get("sound"): new["sound"] = track["sound"]
        made.append(new)
    at = tracks.index(next(iter(group.values())))
    kept = [t for t in tracks if t not in group.values()]
    kept[at:at] = [validate_track(t, object_ids={element_id}) for t in made]
    _renumber(kept)
    slide["timeline"]["tracks"] = kept


def convert_keys_to_path(slide, element_id, canvas):
    """The other way: relative x and y keys that start at 0, sit at the same times and share one easing become a motion
    path whose waypoints are those keys. Anything else is refused, with the reason."""
    tracks = sorted(slide["timeline"]["tracks"], key=lambda t: t.get("order", 0))
    find = lambda p: [t for t in tracks if t["target_id"] == element_id and t.get("effect") == "keyframe" and t["property"] == p]
    xs, ys = find("x"), find("y")
    if len(xs) != 1 or len(ys) != 1: raise ValidationError("a path needs exactly one x track and one y track")
    x, y = xs[0], ys[0]
    if path_group(tracks, element_id): raise ValidationError("this object already has a motion path")
    if not (x.get("relative") and y.get("relative")): raise ValidationError("only keys relative to the object's position can become a path")
    if any(x.get(k, d) != y.get(k, d) for k, d in (("duration", 1), ("delay", 0), ("repeat", 1))):
        raise ValidationError("x and y must share duration, delay and repeat")
    if x["trigger"] != y["trigger"] and y["trigger"] != "with-previous":
        raise ValidationError("y must start with x")
    if [f["offset"] for f in x["keyframes"]] != [f["offset"] for f in y["keyframes"]]:
        raise ValidationError("x and y keys must sit at the same times")
    if x["keyframes"][0]["value"] != 0 or y["keyframes"][0]["value"] != 0:
        raise ValidationError("a path starts where the object sits, so the first keys must be 0")
    easings = {f.get("easing", x.get("easing", "linear")) for f in x["keyframes"][:-1]} | {f.get("easing", y.get("easing", "linear")) for f in y["keyframes"][:-1]}
    if len(easings) != 1 or not easings <= set(PLAIN_EASINGS):
        raise ValidationError("every segment needs the same simple easing to become a path")
    easing = easings.pop()
    total = x.get("duration", 1)
    points = [{"x": b["value"], "y": c["value"], "duration": (b["offset"] - a["offset"]) * total, "easing": easing}
              for a, b, c in zip(x["keyframes"], x["keyframes"][1:], y["keyframes"][1:])]
    at = tracks.index(x)
    kept = [t for t in tracks if t is not x and t is not y]
    new = path_tracks(element_id, points, canvas, trigger=x["trigger"], delay=x.get("delay", 0.0), repeat=x.get("repeat", 1), sound=x.get("sound"))
    kept[at:at] = [validate_track(t, object_ids={element_id}) for t in new]
    _renumber(kept)
    slide["timeline"]["tracks"] = kept

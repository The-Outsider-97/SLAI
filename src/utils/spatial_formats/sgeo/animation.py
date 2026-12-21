"""Versioned SGEO animation metadata and deterministic read-only scene evaluation.

The ``slai.animation.v1`` metadata extension stores bounded *declarative*
tracks, never executable expressions or full per-frame geometry duplicates.
Time is seconds, not frame number. Translational/axis-angle tracks are local
deltas composed after a static object transform. Interpolation is clamped to
the first/last keyframe; playback/looping and IK are not implied.

Ownership
---------
This is the authoritative SGEO v1 animation schema and scene evaluator.
SLAI's Animation Agent may orchestrate calls but must not implement a second
copy of its interpolation, family evaluation, or scene state. Resource ceilings
below are SGEO format limits, not application configuration defaults.
"""
from __future__ import annotations

from math import isfinite
from dataclasses import dataclass, field
from types import MappingProxyType

from ..common.errors import ConflictError, ReferenceError, ResourceLimitError, ValidationError
from ..common.transforms import (compose, from_axis_angle, from_translation, from_scale,
                                 from_quaternion, unit_quaternion, slerp_quaternion,
                                 require_transform, invert_transform, transform_point)
from ..common.helpers import cubic_hermite_value, json_copy
from ..common.helpers import finite, vector
from ..common.ids import require_canonical_id, require_id
from .families import generate_geometry

ANIMATION_KEY = "slai.animation.v1"
ANIMATION_V2_KEY = "slai.animation.v2"
ANIMATION_KEYS = (ANIMATION_KEY, ANIMATION_V2_KEY)
MAX_TRACKS = 4096
MAX_KEYFRAMES = 100_000
MAX_TIME = 1e9


def validate_animation(spec: dict, scene) -> dict:
    """Validate tracks, targets and native-family parameter compatibility."""
    if not isinstance(spec, dict) or set(spec) != {"duration", "tracks"}:
        raise ValidationError("animation must contain exactly duration and tracks")
    duration = finite(spec["duration"], "animation duration", limit=MAX_TIME)
    if duration <= 0:
        raise ValidationError("animation duration must be positive")
    tracks = spec["tracks"]
    if not isinstance(tracks, list):
        raise ValidationError("animation tracks must be a list")
    if len(tracks) > MAX_TRACKS:
        raise ResourceLimitError("too many animation tracks")
    objects = {obj["id"]: obj for obj in scene.objects}
    families = {fam["id"]: fam for fam in scene.families}
    targets = set()
    total = 0
    for track in tracks:
        if not isinstance(track, dict) or set(track) - {"object_id", "property", "keyframes", "interpolation", "axis"}:
            raise ValidationError("invalid animation track fields")
        oid = require_id(track.get("object_id"))
        obj = objects.get(oid)
        if obj is None:
            raise ReferenceError("animation refers to a missing scene object", context={"object_id": oid})
        prop = track.get("property")
        if not isinstance(prop, str) or (prop not in {"translation", "rotation_angle", "visibility"}
                                         and not prop.startswith("parameter.")):
            raise ValidationError("unsupported animation track property")
        key = (oid, prop)
        if key in targets:
            raise ValidationError("duplicate animation target/property")
        targets.add(key)
        if prop == "rotation_angle":
            if set(track) - {"object_id", "property", "keyframes", "interpolation", "axis"} or "axis" not in track:
                raise ValidationError("rotation_angle track requires an axis")
            axis = vector(track["axis"], 3, "rotation axis")
            if sum(x*x for x in axis) < 1e-24:
                raise ValidationError("rotation axis is zero")
        elif "axis" in track:
            raise ValidationError("only rotation_angle tracks accept axis")
        if prop.startswith("parameter."):
            name = prop.removeprefix("parameter.")
            family = families.get(obj.get("family_id"))
            if family is None or name not in family["parameters"]:
                raise ValidationError("animated parameter must exist in target family")
            definition = family["parameters"][name]
            if (definition["type"] not in {"length", "angle", "number", "integer"}
                    or "expression" in definition or definition.get("read_only", False)):
                raise ValidationError("animated parameter must be an independent numeric family parameter")
        interpolation = track.get("interpolation", "linear")
        if interpolation not in {"step", "linear"}:
            raise ValidationError("unsupported animation interpolation")
        if prop == "visibility" and interpolation != "step":
            raise ValidationError("visibility requires step interpolation")
        frames = track.get("keyframes")
        if not isinstance(frames, list) or not frames:
            raise ValidationError("animation track must contain keyframes")
        total += len(frames)
        if total > MAX_KEYFRAMES:
            raise ResourceLimitError("animation keyframe budget exceeded")
        previous = -1.0
        for frame in frames:
            if not isinstance(frame, dict) or set(frame) != {"time", "value"}:
                raise ValidationError("keyframe must contain exactly time and value")
            timestamp = finite(frame["time"], "keyframe time", limit=MAX_TIME)
            if timestamp < 0 or timestamp > duration or timestamp <= previous:
                raise ValidationError("keyframe timestamps must be strictly increasing within duration")
            previous = timestamp
            value = frame["value"]
            if prop == "translation":
                vector(value, 3, "translation")
            elif prop == "visibility":
                if type(value) is not bool:
                    raise ValidationError("visibility keyframes must be booleans")
            else:
                finite(value, "animation scalar", limit=1e9)
                if prop.startswith("parameter.") and definition["type"] == "integer" and interpolation != "step":
                    raise ValidationError("integer parameter animation requires step interpolation")
                if prop.startswith("parameter."):
                    if (value < definition.get("min", 0 if definition["type"] == "length" else -1e12)
                            or value > definition.get("max", 1e12)):
                        raise ValidationError("animated parameter keyframe is outside its declared bounds")
                    if definition["type"] == "integer" and not float(value).is_integer():
                        raise ValidationError("integer animation keyframes require integral values")
    return json_copy(spec)




def _validate_continuous_track(track, *, minimum=None, maximum=None):
    """Prove scalar bounds and nonsingular scale across each track segment.

    Hermite interpolation is cubic on each segment. Its extrema occur at
    endpoints or roots of the quadratic derivative; evaluating only keys
    would miss overshoot, illegal joint angles, or scales crossing zero.
    """
    from math import sqrt
    prop = track["property"]
    method = track.get("interpolation", "linear")
    if method == "step" or prop not in {"scale", "joint"} and (
            minimum is None and maximum is None):
        return
    frames = track["keyframes"]
    for a, b in zip(frames, frames[1:]):
        dt = b["time"] - a["time"]
        values_a = a["value"] if prop == "scale" else [a["value"]]
        values_b = b["value"] if prop == "scale" else [b["value"]]
        for idx, (p0, p1) in enumerate(zip(values_a, values_b)):
            candidates = [p0, p1]
            if method == "cubic":
                m0 = a["out_tangent"][idx] if prop == "scale" else a["out_tangent"]
                m1 = b["in_tangent"][idx] if prop == "scale" else b["in_tangent"]
                m0, m1 = m0*dt, m1*dt
                aa = 2*p0 + m0 - 2*p1 + m1
                bb = -3*p0 - 2*m0 + 3*p1 - m1
                cc = m0
                critical = []
                if abs(aa) < 1e-14:
                    if abs(bb) > 1e-14:
                        critical.append(-cc / (2*bb))
                else:
                    discriminant = (2*bb)**2 - 12*aa*cc
                    if discriminant >= 0:
                        root = sqrt(discriminant)
                        critical.extend(((-2*bb + root)/(6*aa), (-2*bb-root)/(6*aa)))
                for t in critical:
                    if 0 < t < 1:
                        candidates.append(cubic_hermite_value(p0, m0, p1, m1, t))
            lowest, highest = min(candidates), max(candidates)
            if prop == "scale" and lowest <= 1e-9 and highest >= -1e-9:
                raise ValidationError("animated scale crosses a singular zero")
            if minimum is not None and lowest < minimum - 1e-9:
                raise ValidationError("animation spline exceeds declared lower bound")
            if maximum is not None and highest > maximum + 1e-9:
                raise ValidationError("animation spline exceeds declared upper bound")


def validate_animation_v2(spec: dict, scene) -> dict:
    """Validate SGEO v2 typed transform tracks without changing v1 semantics.

    New v2 fields intentionally remain constrained to features with a native
    SGEO transform representation. Other requested properties require entity
    models and must not be stored as unevaluable tracks.
    """
    if not isinstance(spec, dict) or set(spec) - {"duration", "tracks", "drivers", "constraints", "joints", "clips", "instances", "layers", "skins", "transitions", "events", "choreographies"} or not {"duration", "tracks"} <= set(spec):
        raise ValidationError("v2 animation requires duration/tracks and optional drivers/constraints")
    duration = finite(spec["duration"], "animation duration", limit=MAX_TIME)
    if duration <= 0:
        raise ValidationError("animation duration must be positive")
    tracks = spec["tracks"]
    if not isinstance(tracks, list):
        raise ValidationError("animation tracks must be a list")
    if len(tracks) > MAX_TRACKS:
        raise ResourceLimitError("too many animation tracks")
    objects = {obj["id"]: obj for obj in scene.objects}
    families = {fam["id"]: fam for fam in scene.families}
    from .kinematics import validate_joints
    joints = validate_joints(spec.get("joints", []), objects)
    seen = set()
    count = 0
    for track in tracks:
        if not isinstance(track, dict) or set(track) - {
            "object_id", "property", "keyframes", "interpolation", "axis"
        }:
            raise ValidationError("invalid v2 animation track fields")
        oid = require_canonical_id(track.get("object_id"))
        obj = objects.get(oid)
        if obj is None:
            raise ReferenceError("animation refers to a missing scene object", context={"object_id": oid})
        prop = track.get("property")
        if not isinstance(prop, str) or (prop not in {
            "translation", "rotation_angle", "rotation_quaternion",
            "scale", "visibility", "joint"
        } and not prop.startswith("parameter.")):
            raise ValidationError("unsupported v2 animation property")
        if (oid, prop) in seen:
            raise ValidationError("duplicate animation target/property")
        if prop == "rotation_quaternion" and (oid, "rotation_angle") in seen:
            raise ValidationError("multiple rotational tracks on one target")
        if prop == "rotation_angle" and (oid, "rotation_quaternion") in seen:
            raise ValidationError("multiple rotational tracks on one target")
        seen.add((oid, prop))
        if prop == "rotation_angle":
            axis = vector(track.get("axis"), 3, "rotation axis")
            if sum(x*x for x in axis) < 1e-24:
                raise ValidationError("rotation axis is zero")
        elif "axis" in track:
            raise ValidationError("axis only supported for axis-angle tracks")
        definition = None
        if prop == "joint" and (oid not in joints or joints[oid]["kind"] == "fixed"):
            raise ValidationError("joint animation requires a movable declared joint")
        if prop.startswith("parameter."):
            fam = families.get(obj.get("family_id"))
            name = prop.removeprefix("parameter.")
            if fam is None or name not in fam["parameters"]:
                raise ValidationError("animated parameter must exist in target family")
            definition = fam["parameters"][name]
            if (definition["type"] not in {"length", "angle", "number", "integer"}
                    or "expression" in definition or definition.get("read_only", False)):
                raise ValidationError("animated parameter must be independent and numeric")
        interpolation = track.get("interpolation", "linear")
        allowed = {"step"} if prop == "visibility" or (
            definition is not None and definition["type"] == "integer") else (
            {"step", "slerp"} if prop == "rotation_quaternion"
            else {"step", "linear", "cubic"}
        )
        if not isinstance(interpolation, str) or interpolation not in allowed:
            raise ValidationError("unsupported interpolation for v2 property type")
        frames = track.get("keyframes")
        if not isinstance(frames, list) or not frames:
            raise ValidationError("animation track must contain keyframes")
        count += len(frames)
        if count > MAX_KEYFRAMES:
            raise ResourceLimitError("animation keyframe budget exceeded")
        previous = -1.0
        for frame in frames:
            if not isinstance(frame, dict) or set(frame) - {"time", "value", "in_tangent", "out_tangent"}:
                raise ValidationError("invalid v2 keyframe fields")
            if set(frame) < {"time", "value"}:
                raise ValidationError("v2 keyframe requires time and value")
            timestamp = finite(frame["time"], "keyframe time", limit=MAX_TIME)
            if timestamp < 0 or timestamp > duration or timestamp <= previous:
                raise ValidationError("keyframe times must increase strictly within duration")
            previous = timestamp
            value = frame["value"]
            if prop in {"translation", "scale"}:
                values = vector(value, 3, prop)
                if prop == "scale" and any(abs(x) < 1e-9 for x in values):
                    raise ValidationError("v2 scale components must be nonsingular")
            elif prop == "rotation_quaternion":
                unit_quaternion(value)
            elif prop == "visibility":
                if type(value) is not bool:
                    raise ValidationError("visibility keyframes must be booleans")
            else:
                num = finite(value, "animation scalar", limit=1e9)
                if prop == "joint" and not joints[oid]["lower"] <= num <= joints[oid]["upper"]:
                    raise ValidationError("animated joint violates its declared limits")
                if definition is not None:
                    if (num < definition.get("min", 0 if definition["type"] == "length" else -1e12)
                            or num > definition.get("max", 1e12)):
                        raise ValidationError("animated parameter is outside declared bounds")
                    if definition["type"] == "integer" and not num.is_integer():
                        raise ValidationError("integer animation requires integral values")
            tangent_fields = {"in_tangent", "out_tangent"} & set(frame)
            if interpolation != "cubic" and tangent_fields:
                raise ValidationError("tangents require cubic interpolation")
            if interpolation == "cubic":
                if tangent_fields != {"in_tangent", "out_tangent"}:
                    raise ValidationError("cubic keyframes require both tangents")
                for direction in ("in_tangent", "out_tangent"):
                    if prop in {"translation", "scale"}:
                        vector(frame[direction], 3, direction)
                    else:
                        finite(frame[direction], direction, limit=1e9)
    occupied = _validate_clips(spec, scene, seen)
    for track in tracks:
        prop = track["property"]
        if prop == "scale":
            _validate_continuous_track(track)
        elif prop == "joint":
            joint = joints[track["object_id"]]
            _validate_continuous_track(track, minimum=joint["lower"], maximum=joint["upper"])
        elif prop.startswith("parameter."):
            family = families[objects[track["object_id"]]["family_id"]]
            definition = family["parameters"][prop.removeprefix("parameter.")]
            _validate_continuous_track(
                track,
                minimum=definition.get("min", 0 if definition["type"] == "length" else -1e12),
                maximum=definition.get("max", 1e12),
            )
    _validate_drivers(spec.get("drivers", []), objects, seen, joints, occupied)
    _validate_constraints(spec.get("constraints", []), objects, duration=duration)
    _validate_layers(spec, scene)
    _validate_skins(spec, scene)
    _validate_transitions(spec)
    _validate_events(spec, objects)
    _validate_choreographies(spec)
    return json_copy(spec)







def _validate_events(spec, objects):
    """Bounded declarative markers; evaluation never executes side effects."""
    events = spec.get("events", [])
    if not isinstance(events, list) or len(events) > 4096:
        raise ValidationError("events must be a list of at most 4096 markers")
    seen = set()
    for event in events:
        if (not isinstance(event, dict) or set(event) - {
                "id", "name", "time", "object_id"
            } or not {"id", "name", "time"} <= set(event)):
            raise ValidationError("invalid animation event marker")
        eid = require_canonical_id(event["id"])
        if eid in seen:
            raise ValidationError("duplicate animation event identifier")
        seen.add(eid)
        name = event["name"]
        if not isinstance(name, str) or not 1 <= len(name) <= 128:
            raise ValidationError("event name must be a nonempty bounded string")
        moment = finite(event["time"], "animation event time", limit=MAX_TIME)
        if not 0 <= moment <= spec["duration"]:
            raise ValidationError("event time exceeds animation duration")
        if "object_id" in event and require_canonical_id(event["object_id"]) not in objects:
            raise ReferenceError("event references missing object")


def query_animation_events(scene, start, end, *, include_start=False) -> tuple:
    """Query markers in a directed half-open time interval, without effects.

    Forward traversal returns (start, end], reverse returns [end, start);
    include_start makes the initial boundary inclusive. This lets a playback
    consumer avoid duplicate events across adjacent ticks while seeking at
    arbitrary times. The caller is responsible for dispatching side effects.
    """
    a = finite(start, "event start time", limit=MAX_TIME)
    b = finite(end, "event end time", limit=MAX_TIME)
    if a < 0 or b < 0 or type(include_start) is not bool:
        raise ValidationError("event interval must be nonnegative and include_start boolean")
    with scene._mutation_lock:
        scene.validate()
        data = scene.metadata.get(ANIMATION_V2_KEY)
        if data is None:
            return ()
        markers = data.get("events", [])
        if b >= a:
            chosen = [e for e in markers if (a <= e["time"] if include_start else a < e["time"]) and e["time"] <= b]
            chosen.sort(key=lambda e: (e["time"], e["id"]))
        else:
            chosen = [e for e in markers if b <= e["time"] and (e["time"] <= a if include_start else e["time"] < a)]
            chosen.sort(key=lambda e: (-e["time"], e["id"]))
        return tuple(json_copy(chosen))


def _validate_choreographies(spec):
    """Synchronize clip instances by one authoritative leader local phase."""
    entries = spec.get("choreographies", [])
    if not isinstance(entries, list) or len(entries) > 128:
        raise ValidationError("choreographies must be a list of at most 128")
    instances = {i["id"]: i for i in spec.get("instances", [])}
    seen, followers = set(), set()
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {
                "id", "leader", "followers"
            }):
            raise ValidationError("choreography requires id, leader, and followers")
        cid = require_canonical_id(entry["id"])
        if cid in seen:
            raise ValidationError("duplicate choreography identifier")
        seen.add(cid)
        leader = require_canonical_id(entry["leader"])
        if leader not in instances or instances[leader].get("playback", "once") != "once":
            raise ValidationError("choreography leader must be a once-playing clip instance")
        mapped = entry["followers"]
        if not isinstance(mapped, list) or not 1 <= len(mapped) <= 128:
            raise ValidationError("choreography followers must contain 1..128 bindings")
        for participant in mapped:
            if not isinstance(participant, dict) or set(participant) - {"instance_id", "phase_offset"} or "instance_id" not in participant:
                raise ValidationError("invalid choreography follower")
            fid = require_canonical_id(participant["instance_id"])
            if fid not in instances or fid == leader or fid in followers:
                raise ValidationError("unknown, repeated, or self-referential choreography follower")
            if instances[fid].get("playback", "once") != "once":
                raise ValidationError("choreography followers currently require once playback")
            offset = finite(participant.get("phase_offset", 0), "choreography phase offset", limit=1)
            if not -1 <= offset <= 1:
                raise ValidationError("choreography phase offset must be in [-1,1]")
            followers.add(fid)
        if leader in followers:
            raise ValidationError("choreography dependency cycle")
    if any(e["leader"] in followers for e in entries):
        raise ValidationError("choreography leaders cannot also follow another group")


def _choreography_times(spec, timestamp, definitions, instances):
    """Map follower clip-time to leader normalized phase, keeping data immutable."""
    overrides = {}
    for entry in spec.get("choreographies", []):
        leader = instances[entry["leader"]]
        length = definitions[leader["clip_id"]]["duration"]
        phase = (timestamp - leader["start"]) * leader.get("speed", 1) / length
        for follower in entry["followers"]:
            instance = instances[follower["instance_id"]]
            own_length = definitions[instance["clip_id"]]["duration"]
            overrides[follower["instance_id"]] = (phase + follower.get("phase_offset", 0)) * own_length
    return overrides


def _transition_weight(transition, timestamp):
    progress = min(1.0, max(0.0, (timestamp - transition["start"]) / transition["duration"]))
    easing = transition.get("easing", "linear")
    if easing == "smoothstep":
        return progress * progress * (3 - 2 * progress)
    if easing == "ease_in":
        return progress * progress * progress
    if easing == "ease_out":
        return 1 - (1 - progress) ** 3
    return progress


def _validate_transitions(spec):
    """Validate deterministic clip crossfades between overlapping instances."""
    transitions = spec.get("transitions", [])
    if not isinstance(transitions, list) or len(transitions) > 256:
        raise ValidationError("transitions must be a list of at most 256")
    instances = {entry["id"]: entry for entry in spec.get("instances", [])}
    clips = {entry["id"]: entry for entry in spec.get("clips", [])}
    ids, pairs = set(), set()
    for transition in transitions:
        if not isinstance(transition, dict) or set(transition) - {
            "id", "source", "destination", "start", "duration", "easing", "interruption"
        } or not {"id", "source", "destination", "start", "duration"} <= set(transition):
            raise ValidationError("invalid transition fields")
        tid = require_canonical_id(transition["id"])
        if tid in ids:
            raise ValidationError("duplicate transition identifier")
        ids.add(tid)
        source = require_canonical_id(transition["source"])
        destination = require_canonical_id(transition["destination"])
        if source not in instances or destination not in instances or source == destination:
            raise ValidationError("transition requires distinct existing clip instances")
        a, b = instances[source], instances[destination]
        if a["object_id"] != b["object_id"]:
            raise ValidationError("transition clips must target the same object")
        channels_a = {track["property"] for track in clips[a["clip_id"]]["tracks"]}
        channels_b = {track["property"] for track in clips[b["clip_id"]]["tracks"]}
        if channels_a != channels_b or "visibility" in channels_a or "joint" in channels_a:
            raise ValidationError("transition requires matching supported continuous channels")
        if transition.get("easing", "linear") not in {"linear", "smoothstep", "ease_in", "ease_out"}:
            raise ValidationError("unsupported transition easing")
        if transition.get("interruption", "reject") not in {"reject", "from_blended_pose"}:
            raise ValidationError("unsupported transition interruption policy")
        start = finite(transition["start"], "transition start", limit=MAX_TIME)
        duration = finite(transition["duration"], "transition duration", limit=MAX_TIME)
        if duration <= 0 or start < 0 or start + duration > spec["duration"]:
            raise ValidationError("transition interval exceeds animation duration")
        for instance in (a, b):
            clip_duration = clips[instance["clip_id"]]["duration"]
            end = instance["start"] + instance.get("repeat", 1)*clip_duration/instance.get("speed", 1)
            if start < instance["start"] or start + duration > end:
                raise ValidationError("transition must lie within both clip instance intervals")
        pair = (source, destination)
        if pair in pairs:
            raise ValidationError("duplicate transition pair")
        pairs.add(pair)
    # Explicit interruptions freeze the previous blended pose at the new
    # transition's start. Destination changes are ordered by start time.
    by_source = {}
    for transition in transitions:
        by_source.setdefault(transition["source"], []).append(transition)
    for chain in by_source.values():
        chain.sort(key=lambda item: (item["start"], item["id"]))
        for i, current in enumerate(chain):
            if i == 0:
                if current.get("interruption", "reject") != "reject":
                    raise ValidationError("first transition cannot interrupt a nonexistent transition")
                continue
            previous = chain[i-1]
            if current["start"] <= previous["start"]:
                raise ValidationError("simultaneous transition starts are ambiguous")
            if current.get("interruption") == "from_blended_pose":
                prior_destination = instances[previous["destination"]]
                prior_duration = clips[prior_destination["clip_id"]]["duration"]
                prior_end = (prior_destination["start"]
                             + prior_destination.get("repeat", 1)*prior_duration
                             / prior_destination.get("speed", 1))
                if current["start"] > prior_end:
                    raise ValidationError("interruption cannot reference an expired blended pose")
            if current["start"] < previous["start"] + previous["duration"]:
                if current.get("interruption") != "from_blended_pose":
                    raise ValidationError("overlapping transitions require explicit interruption")
                if current["destination"] == previous["destination"]:
                    raise ValidationError("interrupted destination must change")
    for i, a in enumerate(transitions):
        for b in transitions[i+1:]:
            if instances[a["source"]]["object_id"] != instances[b["source"]]["object_id"]:
                continue
            if a["source"] == b["source"]:
                continue  # Same-source chains were checked above.
            if (a["start"] < b["start"] + b["duration"]
                    and b["start"] < a["start"] + a["duration"]):
                raise ValidationError("overlapping unrelated transitions are unsupported")


def _blend_transition(a, b, weight):
    prop, value_a, value_b = a[0]["property"], a[1], b[1]
    if prop == "rotation_quaternion":
        return (b[0], list(slerp_quaternion(value_a, value_b, weight)))
    if isinstance(value_a, (list, tuple)):
        return (b[0], [x + weight*(y-x) for x,y in zip(value_a,value_b)])
    return (b[0], value_a + weight*(value_b-value_a))


def _validate_skins(spec, scene):
    """Validate bounded mesh-local linear blend skinning bindings.

    Inverse bind transforms map rest mesh-local coordinates to joint-local
    coordinates. Evaluated matrices are mesh_world^-1 * joint_world * inverse_bind.
    This explicitly accommodates mesh and skeleton parents in world space.
    """
    skins = spec.get("skins", [])
    if not isinstance(skins, list) or len(skins) > 128:
        raise ValidationError("skins must be a list of at most 128 bindings")
    objects = {obj["id"]: obj for obj in scene.objects}
    bound = set()
    for skin in skins:
        if not isinstance(skin, dict) or set(skin) != {
            "mesh_id", "joints", "inverse_bind_matrices", "influences"
        }:
            raise ValidationError("skin requires mesh_id, joints, inverse_bind_matrices, influences")
        mesh_id = require_canonical_id(skin["mesh_id"])
        mesh = objects.get(mesh_id)
        if mesh is None or not isinstance(mesh.get("geometry"), dict) or mesh["geometry"].get("kind") != "mesh":
            raise ValidationError("skin target must be an existing triangle mesh")
        if mesh_id in bound:
            raise ValidationError("mesh cannot have multiple skin bindings")
        bound.add(mesh_id)
        joints, inverse, influences = (skin[key] for key in (
            "joints", "inverse_bind_matrices", "influences"))
        if not isinstance(joints, list) or not 1 <= len(joints) <= 256:
            raise ValidationError("skin must have 1..256 joints")
        if len(set(joints)) != len(joints):
            raise ValidationError("duplicate skin joints")
        if any(require_canonical_id(jid) not in objects for jid in joints):
            raise ReferenceError("skin references a missing joint object")
        if not isinstance(inverse, list) or len(inverse) != len(joints):
            raise ValidationError("inverse bind matrix count must equal joint count")
        for matrix in inverse:
            require_transform(matrix)
        if not isinstance(influences, list) or len(influences) != len(mesh["geometry"]["vertices"]):
            raise ValidationError("skin requires influences for every mesh vertex")
        for entries in influences:
            if not isinstance(entries, list) or not 1 <= len(entries) <= 8:
                raise ValidationError("skin vertex requires 1..8 influences")
            indices = set()
            total = 0.0
            for entry in entries:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise ValidationError("skin influence must be [joint_index, weight]")
                index, weight = entry
                if type(index) is not int or not 0 <= index < len(joints) or index in indices:
                    raise ValidationError("skin joint index invalid or repeated")
                indices.add(index)
                weight = finite(weight, "skin weight", limit=1)
                if weight <= 0:
                    raise ValidationError("skin weights must be positive")
                total += weight
            if abs(total - 1.0) > 1e-6:
                raise ValidationError("skin weights must sum to one")


def _deform_skins(scene, skins):
    """Evaluate LBS on the detached scene; source mesh data is never changed."""
    worlds = scene.world_transforms()
    objects = {obj["id"]: obj for obj in scene.objects}
    for skin in skins:
        oid = skin["mesh_id"]
        obj = objects[oid]
        to_mesh = invert_transform(worlds[oid])
        matrices = [
            compose(compose(to_mesh, worlds[jid]), bind)
            for jid, bind in zip(skin["joints"], skin["inverse_bind_matrices"])
        ]
        geometry = obj["geometry"]
        deformed = []
        for vertex, entries in zip(geometry["vertices"], skin["influences"]):
            point = [0.0, 0.0, 0.0]
            for index, weight in entries:
                transformed = transform_point(matrices[index], vertex)
                for axis in range(3):
                    point[axis] += weight * transformed[axis]
            if any(not isfinite(value) for value in point):
                raise ValidationError("skinning generated nonfinite geometry")
            deformed.append(point)
        geometry["vertices"] = deformed


def _validate_layers(spec, scene):
    """Validate bounded native v2 composition using the existing track validator.

    Layer tracks are authored in object-local coordinates. Additive layers
    require explicit reference values and support only translation, positive
    scale, and quaternion rotation; no implicit reference pose is assumed.
    """
    layers = spec.get("layers", [])
    if not isinstance(layers, list) or len(layers) > 64:
        raise ValidationError("layers must be a list of at most 64 entries")
    ids = set()
    count = 0
    for layer in layers:
        if not isinstance(layer, dict) or set(layer) - {
            "id", "mode", "weight", "enabled", "tracks", "reference", "mask", "time_offset", "time_scale"
        } or not {"id", "mode", "weight", "tracks"} <= set(layer):
            raise ValidationError("invalid animation layer fields")
        lid = require_canonical_id(layer["id"])
        if lid in ids:
            raise ValidationError("duplicate layer identifier")
        ids.add(lid)
        mode = layer["mode"]
        if mode not in {"override", "additive"}:
            raise ValidationError("unsupported animation layer mode")
        weight = finite(layer["weight"], "layer weight", limit=1)
        if not 0 <= weight <= 1 or type(layer.get("enabled", True)) is not bool:
            raise ValidationError("layer weight must be [0,1] and enabled boolean")
        tracks = layer["tracks"]
        if not isinstance(tracks, list) or not tracks:
            raise ValidationError("layer tracks must be a nonempty list")
        count += len(tracks)
        if count > MAX_TRACKS:
            raise ResourceLimitError("layer track count exceeds native budget")
        # This recursive call reuses the authoritative v2 track checks, without
        # nested layers, clips, drivers, or other composition state.
        validate_animation_v2({
            "duration": spec["duration"], "tracks": tracks,
            "joints": spec.get("joints", []),
        }, scene)
        refs = layer.get("reference", {})
        if not isinstance(refs, dict):
            raise ValidationError("layer reference must be a property mapping")
        if mode == "override" and refs:
            raise ValidationError("override layers do not accept additive references")
        keys = {t["object_id"] + ":" + t["property"] for t in tracks}
        mask = layer.get("mask", sorted(keys))
        if (not isinstance(mask, list) or not mask or len(mask) > MAX_TRACKS
                or any(not isinstance(key, str) for key in mask)
                or len(set(mask)) != len(mask) or not set(mask) <= keys):
            raise ValidationError("layer mask must select unique existing track bindings")
        offset = finite(layer.get("time_offset", 0), "layer time offset", limit=MAX_TIME)
        speed = finite(layer.get("time_scale", 1), "layer time scale", limit=1e4)
        if speed <= 0:
            raise ValidationError("layer time scale must be positive")
        if mode == "additive" and any(t["property"] == "rotation_quaternion" for t in tracks):
            for t in tracks:
                if t["property"] == "rotation_quaternion" and t.get("interpolation", "linear") == "linear":
                    raise ValidationError("quaternion additive tracks require step or slerp")
        if mode == "additive":
            if set(refs) != keys:
                raise ValidationError("additive references must match every layer track")
            for track in tracks:
                prop = track["property"]
                if prop not in {"translation", "rotation_quaternion", "scale"}:
                    raise ValidationError("additive layer property is unsupported")
                value = refs[track["object_id"] + ":" + prop]
                if prop == "rotation_quaternion":
                    unit_quaternion(value)
                else:
                    components = vector(value, 3, "additive reference")
                    if prop == "scale" and any(x <= 0 for x in components):
                        raise ValidationError("additive reference scale must be positive")
                    if prop == "scale":
                        _validate_continuous_track(track)
                        for frame in track["keyframes"]:
                            if any(x <= 0 for x in frame["value"]):
                                raise ValidationError("additive scale must be positive")


def _quat_product(a, b):
    w,x,y,z = a
    v,p,q,r = b
    return unit_quaternion((
        w*v-x*p-y*q-z*r, w*p+x*v+y*r-z*q,
        w*q-x*r+y*v+z*p, w*r+x*q-y*p+z*v,
    ))


def _compose_layer(grouped, layer, timestamp):
    """Apply layer-local values to the existing sampled-property state."""
    if not layer.get("enabled", True) or layer["weight"] == 0:
        return
    weight = layer["weight"]
    mode = layer["mode"]
    selected = set(layer.get("mask", (
        track["object_id"] + ":" + track["property"] for track in layer["tracks"]
    )))
    local_time = (timestamp - layer.get("time_offset", 0)) * layer.get("time_scale", 1)
    for track in layer["tracks"]:
        oid, prop = track["object_id"], track["property"]
        if oid + ":" + prop not in selected:
            continue
        value = _sample_v2(track, local_time)
        target = grouped.setdefault(oid, {})
        previous = target.get(prop)
        if prop == "rotation_quaternion" and "rotation_angle" in target:
            raise ValidationError("layer quaternion conflicts with axis-angle rotation")
        if prop == "rotation_angle" and "rotation_quaternion" in target:
            raise ValidationError("layer axis-angle conflicts with quaternion rotation")
        if mode == "override":
            if previous is None or weight == 1:
                if previous is None and weight < 1:
                    raise ValidationError("partial override requires an existing base channel")
                result = value
            elif prop == "rotation_quaternion":
                result = list(slerp_quaternion(previous[1], value, weight))
            elif prop == "visibility":
                result = value if weight >= 0.5 else previous[1]
            elif isinstance(value, (list, tuple)):
                result = [a + weight*(b-a) for a,b in zip(previous[1], value)]
            else:
                result = previous[1] + weight*(value-previous[1])
        else:
            reference = layer["reference"][oid + ":" + prop]
            if prop == "translation":
                base = previous[1] if previous else [0.,0.,0.]
                result = [b + weight*(a-r) for b,a,r in zip(base,value,reference)]
            elif prop == "scale":
                base = previous[1] if previous else [1.,1.,1.]
                result = [b * (a/r)**weight for b,a,r in zip(base,value,reference)]
                if any(not isfinite(x) or x < 1e-9 for x in result):
                    raise ValidationError("additive scale produced singular result")
            elif prop == "rotation_quaternion":
                base = previous[1] if previous else [1.,0.,0.,0.]
                qref = unit_quaternion(reference)
                qinv = (qref[0], -qref[1], -qref[2], -qref[3])
                delta = _quat_product(qinv, unit_quaternion(value))
                offset = slerp_quaternion((1.,0.,0.,0.), delta, weight)
                result = list(_quat_product(unit_quaternion(base), offset))
            else:
                raise ValidationError("unsupported additive property")
        target[prop] = (track, result)


def _validate_clips(spec, scene, direct_targets) -> set:
    """Validate bounded reusable property clips and non-overlapping bindings.

    P1 composition is intentionally deterministic: one writer per target
    property at a time; disjoint clips may reuse the same binding. Layer blending
    and simultaneous overrides require a separately versioned policy.
    """
    clips, instances = spec.get("clips", []), spec.get("instances", [])
    if not isinstance(clips, list) or len(clips) > 256:
        raise ValidationError("clips must be a bounded list (max 256)")
    if not isinstance(instances, list) or len(instances) > 1024:
        raise ValidationError("clip instances must be a bounded list (max 1024)")
    definitions = {}
    for clip in clips:
        if not isinstance(clip, dict) or set(clip) != {"id", "duration", "tracks"}:
            raise ValidationError("clip requires id, duration and tracks")
        cid = require_canonical_id(clip["id"])
        if cid in definitions:
            raise ValidationError("duplicate clip identifier")
        cd = finite(clip["duration"], "clip duration", limit=MAX_TIME)
        if cd <= 0:
            raise ValidationError("clip duration must be positive")
        if not isinstance(clip["tracks"], list) or not clip["tracks"] or len(clip["tracks"]) > 128:
            raise ValidationError("clip must have between 1 and 128 tracks")
        properties = []
        for track in clip["tracks"]:
            if not isinstance(track, dict) or "object_id" in track:
                raise ValidationError("clip tracks bind by instance, not fixed object ID")
            if set(track) - {"property", "keyframes", "interpolation", "axis"}:
                raise ValidationError("unknown clip track fields")
            prop = track.get("property")
            if not isinstance(prop, str) or (prop not in {
                "translation", "rotation_angle", "rotation_quaternion", "scale",
                "visibility", "joint"
            } and not prop.startswith("parameter.")):
                raise ValidationError("unsupported clip track property")
            if prop in properties:
                raise ValidationError("duplicate clip track property")
            properties.append(prop)
            method = track.get("interpolation", "linear")
            allowed = {"step"} if prop == "visibility" else (
                {"step", "slerp"} if prop == "rotation_quaternion"
                else {"step", "linear", "cubic"}
            )
            if not isinstance(method, str) or method not in allowed:
                raise ValidationError("unsupported clip track interpolation")
            if prop == "rotation_angle":
                axis = vector(track.get("axis"), 3, "clip rotation axis")
                if sum(x*x for x in axis) < 1e-24:
                    raise ValidationError("clip rotation axis must be nonzero")
            elif "axis" in track:
                raise ValidationError("axis only supported for clip axis-angle rotation")
            frames = track.get("keyframes")
            if not isinstance(frames, list) or not frames:
                raise ValidationError("clip track must contain keyframes")
            previous = -1
            for frame in frames:
                if not isinstance(frame, dict) or set(frame) - {
                    "time", "value", "in_tangent", "out_tangent"
                } or not {"time", "value"} <= set(frame):
                    raise ValidationError("invalid clip keyframe fields")
                timestamp = finite(frame["time"], "clip keyframe time", limit=MAX_TIME)
                if timestamp <= previous or timestamp < 0 or timestamp > cd:
                    raise ValidationError("clip keyframe time must increase within clip duration")
                previous = timestamp
                value = frame["value"]
                if prop in {"translation", "scale"}:
                    components = vector(value, 3, "clip vector")
                    if prop == "scale" and any(abs(x) < 1e-9 for x in components):
                        raise ValidationError("clip scale must be nonsingular")
                elif prop == "rotation_quaternion":
                    unit_quaternion(value)
                elif prop == "visibility":
                    if type(value) is not bool:
                        raise ValidationError("clip visibility must be boolean")
                else:
                    finite(value, "clip scalar", limit=1e9)
                tangents = {"in_tangent", "out_tangent"} & set(frame)
                if method != "cubic" and tangents:
                    raise ValidationError("clip tangents require cubic interpolation")
                if method == "cubic":
                    if tangents != {"in_tangent", "out_tangent"}:
                        raise ValidationError("cubic clip keys require both tangents")
                    for key in tangents:
                        if prop in {"translation", "scale"}:
                            vector(frame[key], 3, "clip tangent")
                        else:
                            finite(frame[key], "clip tangent", limit=1e9)
        for track in clip["tracks"]:
            if track["property"] == "scale":
                _validate_continuous_track(track)
        definitions[cid] = clip
    # Axis-angle and quaternion rotations both write one authoritative local
    # rotation channel. Treat them as the same destination even though their
    # serialized property names differ.
    def channel(property_name):
        return "rotation" if property_name in {"rotation_angle", "rotation_quaternion"} else property_name

    if any("rotation_angle" in properties and "rotation_quaternion" in properties
           for properties in (
               [track["property"] for track in clip["tracks"]]
               for clip in definitions.values()
           )):
        raise ValidationError("clip cannot contain two rotation representations")
    authored_channels = {(oid, channel(prop)) for oid, prop in direct_targets}
    occupied = set(direct_targets)
    transitions = spec.get("transitions", [])
    transition_pairs = {frozenset((t["source"], t["destination"])) for t in transitions}
    # Successive destinations in a declared interruption chain can overlap.
    for prior in transitions:
        for newer in transitions:
            if (prior["source"] == newer["source"] and
                    prior["start"] < newer["start"] and
                    newer.get("interruption") == "from_blended_pose"):
                transition_pairs.add(frozenset((prior["destination"], newer["destination"])))
    instance_intervals: dict[tuple, list[tuple[float, float, str]]] = {}
    instance_ids = set()
    total_sampled_frames = sum(len(t["keyframes"]) for t in spec["tracks"])
    total_sampled_frames += sum(len(t["keyframes"]) for c in definitions.values() for t in c["tracks"])
    if total_sampled_frames > MAX_KEYFRAMES:
        raise ResourceLimitError("clip definition keyframe budget exceeded")
    for instance in instances:
        if not isinstance(instance, dict) or set(instance) - {
            "id", "clip_id", "object_id", "start", "speed", "playback", "repeat"
        } or not {"id", "clip_id", "object_id", "start"} <= set(instance):
            raise ValidationError("invalid clip instance fields")
        iid = require_canonical_id(instance["id"])
        if iid in instance_ids:
            raise ValidationError("duplicate clip instance identifier")
        instance_ids.add(iid)
        cid = require_canonical_id(instance["clip_id"])
        oid = require_canonical_id(instance["object_id"])
        if cid not in definitions:
            raise ReferenceError("clip instance references a missing definition")
        start = finite(instance["start"], "clip instance start", limit=MAX_TIME)
        speed = finite(instance.get("speed", 1), "clip instance speed", limit=1e4)
        playback = instance.get("playback", "once")
        repeat = instance.get("repeat", 1)
        if playback not in {"once", "reverse", "loop", "pingpong"}:
            raise ValidationError("unsupported clip playback mode")
        if type(repeat) is not int or not 1 <= repeat <= 1024:
            raise ValidationError("clip repeat must be an integer in [1,1024]")
        if playback in {"once", "reverse"} and repeat != 1:
            raise ValidationError("once/reverse playback cannot repeat")
        if start < 0 or speed <= 0 or start + repeat*definitions[cid]["duration"]/speed > spec["duration"] + 1e-9:
            raise ValidationError("clip instance exceeds animation duration")
        # Reuse the exact same native typed-track validator and binding rules.
        mapped = [
            {"object_id": oid, **track} for track in definitions[cid]["tracks"]
        ]
        validate_animation_v2({
            "duration": definitions[cid]["duration"], "tracks": mapped,
            "joints": spec.get("joints", []),
        }, scene)
        total_sampled_frames += sum(len(t["keyframes"]) for t in mapped)
        if total_sampled_frames > MAX_KEYFRAMES:
            raise ResourceLimitError("instanced clip sampling budget exceeded")
        for track in mapped:
            target = (oid, track["property"])
            channel_target = (oid, channel(track["property"]))
            if channel_target in authored_channels:
                raise ValidationError("clip binding conflicts with an authored property channel")
            interval = (start, start + repeat*definitions[cid]["duration"]/speed)
            instance_intervals.setdefault(channel_target, []).append((*interval, iid))
            occupied.add(target)
    for windows in instance_intervals.values():
        windows.sort()
        for i, previous in enumerate(windows):
            for current in windows[i+1:]:
                if current[0] > previous[1]:
                    break
                if frozenset((current[2], previous[2])) not in transition_pairs:
                    raise ValidationError("overlapping clips cannot write the same property")
    # Validate even dormant reusable assets with a supported scene binding.
    # Without a compatible target, their property semantics remain checked
    # only when an instance is added; no claim of evaluated functionality.
    return occupied


def _validate_drivers(drivers, objects, track_targets, joints, occupied_targets=None) -> tuple:
    """Validate bounded directed scalar mechanical couplings and detect cycles."""
    if not isinstance(drivers, list) or len(drivers) > MAX_TRACKS:
        raise ValidationError("drivers must be a bounded list")
    graph = {}
    destinations = set()
    all_targets = set()
    for driver in drivers:
        if (isinstance(driver, dict) and isinstance(driver.get("target_object_id"), str)
                and isinstance(driver.get("target_property"), str)):
            all_targets.add((driver["target_object_id"], driver["target_property"]))
    for driver in drivers:
        if not isinstance(driver, dict) or set(driver) - {
            "source_object_id", "source_property", "target_object_id",
            "target_property", "factor", "offset", "axis"
        } or not {"source_object_id", "source_property", "target_object_id",
                  "target_property", "factor"} <= set(driver):
            raise ValidationError("invalid mechanical driver fields")
        src = require_canonical_id(driver["source_object_id"])
        dst = require_canonical_id(driver["target_object_id"])
        if src not in objects or dst not in objects:
            raise ReferenceError("driver references a missing object")
        sp, tp = driver["source_property"], driver["target_property"]
        if not isinstance(sp, str) or not isinstance(tp, str):
            raise ValidationError("driver properties must be strings")
        if sp not in {"rotation_angle", "joint"} and not (isinstance(sp, str) and sp.startswith("parameter.")):
            raise ValidationError("driver source must be an animated scalar")
        if tp not in {"rotation_angle", "translation", "joint"}:
            raise ValidationError("driver target must be rotation_angle or translation")
        source = (src, sp)
        target = (dst, tp)
        # The two rotational representations share one transform channel.
        alternate = (dst, "rotation_quaternion") if tp == "rotation_angle" else None
        occupied = occupied_targets if occupied_targets is not None else track_targets
        if (target in occupied or target in destinations
                or (alternate is not None and alternate in occupied)):
            raise ValidationError("driver target conflicts with a track or another driver")
        if source not in track_targets and source not in all_targets:
            raise ValidationError("driver source must be an existing animated property")
        destinations.add(target)
        if tp == "joint" and (dst not in joints or joints[dst]["kind"] == "fixed"):
            raise ValidationError("joint driver target requires a movable declared joint")
        finite(driver["factor"], "driver factor")
        finite(driver.get("offset", 0), "driver offset")
        if tp in {"rotation_angle", "translation"}:
            axis = vector(driver.get("axis"), 3, "driver axis")
            if sum(component*component for component in axis) < 1e-24:
                raise ValidationError("driver axis must be nonzero")
        elif "axis" in driver:
            raise ValidationError("joint drivers derive axis from their joint declaration")
        graph.setdefault(source, set()).add(target)
    # Kahn's algorithm: a coupled relationship requires a solver, not silent
    # evaluation-order-dependent feedback.
    nodes = set(graph) | {x for targets in graph.values() for x in targets}
    indegree = {node: 0 for node in nodes}
    for targets in graph.values():
        for target in targets:
            indegree[target] += 1
    ready = sorted(node for node, degree in indegree.items() if degree == 0)
    visited = 0
    while ready:
        node = ready.pop(0)
        visited += 1
        for target in sorted(graph.get(node, ())):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
        ready.sort()
    if visited != len(nodes):
        raise ValidationError("mechanical driver dependency cycle requires simultaneous solving")
    return tuple(sorted(nodes))


def _evaluate_drivers(drivers: list, grouped: dict):
    """Resolve validated scalar mechanical drivers once, in stable DAG order.

    The source-to-consumer index avoids rescanning all drivers for every
    depth of a long motion chain; no independent graph/store is introduced.
    """
    from heapq import heappop, heappush
    consumers: dict[tuple, list] = {}
    for index, driver in enumerate(drivers):
        source = (driver["source_object_id"], driver["source_property"])
        consumers.setdefault(source, []).append((index, driver))
    ready = []
    for oid, properties in grouped.items():
        for prop in properties:
            heappush(ready, (oid, prop))
    resolved = 0
    while ready:
        source_oid, source_prop = heappop(ready)
        sampled = grouped[source_oid][source_prop][1]
        for _, driver in consumers.pop((source_oid, source_prop), ()):
            if isinstance(sampled, bool) or not isinstance(sampled, (int, float)):
                raise ValidationError("mechanical driver source is not scalar")
            scalar = finite(sampled * driver["factor"] + driver.get("offset", 0),
                            "driven motion")
            target_prop = driver["target_property"]
            target_oid = driver["target_object_id"]
            axis = (vector(driver["axis"], 3, "driver axis")
                    if target_prop != "joint" else None)
            driven = ([component * scalar for component in axis]
                      if target_prop == "translation" else scalar)
            generated = {"property": target_prop}
            if axis is not None:
                generated["axis"] = list(axis)
            grouped.setdefault(target_oid, {})[target_prop] = (generated, driven)
            heappush(ready, (target_oid, target_prop))
            resolved += 1
    if consumers or resolved != len(drivers):
        raise ValidationError("unresolved mechanical driver dependency")



def _validate_constraints(constraints, objects, *, duration=MAX_TIME) -> None:
    """Validate bounded, typed, world-position constraints for root objects."""
    if not isinstance(constraints, list) or len(constraints) > 128:
        raise ValidationError("constraints must be a bounded list (max 128)")
    identifiers = set()
    object_mobility = {}
    common_fields = {"id", "kind", "object_id", "movable",
                     "tolerance", "start", "end"}
    fields = {
        "position": {"target"},
        "distance": {"other_id", "distance"},
        "bounds": {"minimum", "maximum"},
        "attachment": {"other_id", "offset"},
        "alignment": {"other_id", "axis"},
    }
    for item in constraints:
        if not isinstance(item, dict) or not {"id", "kind", "object_id", "movable"} <= set(item):
            raise ValidationError("constraint requires id, kind, object_id and movable")
        kind = item["kind"]
        if not isinstance(kind, str) or kind not in fields:
            raise ValidationError("unsupported native animation constraint kind")
        if set(item) - (common_fields | fields[kind]):
            raise ValidationError("unexpected fields for animation constraint kind")
        if not fields[kind] <= set(item):
            raise ValidationError("missing required constraint parameters")
        ident = require_canonical_id(item["id"])
        if ident in identifiers:
            raise ValidationError("duplicate constraint id")
        identifiers.add(ident)
        oid = require_canonical_id(item["object_id"])
        if oid not in objects:
            raise ReferenceError("constraint refers to a missing object")
        if type(item["movable"]) is not bool:
            raise ValidationError("constraint movable must be boolean")
        if oid in object_mobility and object_mobility[oid] is not item["movable"]:
            raise ValidationError("conflicting mobility declarations for constrained object")
        object_mobility[oid] = item["movable"]
        if objects[oid].get("parent") is not None:
            raise ValidationError("native position constraints require root objects")
        tolerance = finite(item.get("tolerance", 1e-6), "constraint tolerance", limit=1e6)
        if tolerance <= 0:
            raise ValidationError("constraint tolerance must be positive")
        start = finite(item.get("start", 0), "constraint activation start", limit=MAX_TIME)
        end = finite(item.get("end", duration), "constraint activation end", limit=MAX_TIME)
        if start < 0 or end < start or end > duration:
            raise ValidationError("invalid constraint activation interval")
        if kind == "position":
            vector(item["target"], 3, "position target")
        elif kind == "bounds":
            lo = vector(item["minimum"], 3, "bounds minimum")
            hi = vector(item["maximum"], 3, "bounds maximum")
            if any(lo[i] > hi[i] for i in range(3)):
                raise ValidationError("animation bounds minimum exceeds maximum")
        else:
            other = require_canonical_id(item.get("other_id"))
            if other not in objects or other == oid:
                raise ReferenceError("invalid constraint endpoint")
            if objects[other].get("parent") is not None:
                raise ValidationError("native coupled constraints require root objects")
            if kind == "distance":
                if finite(item.get("distance"), "constraint distance", limit=1e9) < 0:
                    raise ValidationError("distance must be nonnegative")
            elif kind == "attachment":
                vector(item["offset"], 3, "attachment offset")
            else:
                axis = vector(item["axis"], 3, "alignment axis")
                if sum(x*x for x in axis) < 1e-24:
                    raise ValidationError("alignment axis must be nonzero")



def solve_animation_constraints(scene, constraints: list, *, max_iterations: int = 200) -> dict:
    """Solve supported coupled root-position constraints on a detached scene.

    Uses SLAI's canonical OptimizationProblem and OptimizationSolver rather
    than maintaining a parallel nonlinear numerical solver. No mutation is
    performed when numerical convergence cannot be independently verified.
    A failed optimizer is *unresolved*, never a proof of infeasibility.
    """
    if type(max_iterations) is not int or not 1 <= max_iterations <= 2000:
        raise ValidationError("max_iterations must be an integer in [1, 2000]")
    objects = {obj["id"]: obj for obj in scene.objects}
    _validate_constraints(constraints, objects)
    initial_world = scene.world_transforms()
    original = {oid: tuple(initial_world[oid][k] for k in (3, 7, 11)) for oid in objects}
    movable_ids = sorted({c["object_id"] for c in constraints if c["movable"]})
    names = {(oid, k): "v%d_%d" % (i, k) for i, oid in enumerate(movable_ids) for k in range(3)}

    def location(oid, point):
        return tuple(point[names[(oid, k)]] if oid in movable_ids else original[oid][k]
                     for k in range(3))

    def residual(c, point):
        a = location(c["object_id"], point)
        kind = c["kind"]
        if kind == "position":
            return [a[k] - c["target"][k] for k in range(3)]
        if kind == "bounds":
            lo, hi = c["minimum"], c["maximum"]
            return [
                min(0.0, a[k] - lo[k]) + max(0.0, a[k] - hi[k])
                for k in range(3)
            ]
        b = location(c["other_id"], point)
        if kind == "distance":
            from math import hypot
            return [hypot(*(a[k]-b[k] for k in range(3))) - c["distance"]]
        if kind == "attachment":
            return [a[k] - b[k] - c["offset"][k] for k in range(3)]
        # Alignment is satisfied when (a-b) is parallel to the axis.
        ax, ay, az = vector(c["axis"], 3, "alignment axis")
        norm = (ax*ax + ay*ay + az*az)**0.5
        ax, ay, az = ax/norm, ay/norm, az/norm
        dx, dy, dz = (a[k]-b[k] for k in range(3))
        return [dy*az-dz*ay, dz*ax-dx*az, dx*ay-dy*ax]

    def report(point, status, *, solver_status=None, iterations=None):
        details = []
        for c in constraints:
            deviations = residual(c, point)
            maximum = max((abs(v) for v in deviations), default=0.0)
            details.append({
                "id": c["id"], "kind": c["kind"], "residual": maximum,
                "tolerance": c.get("tolerance", 1e-6),
                "satisfied": maximum <= c.get("tolerance", 1e-6),
            })
        valid = all(d["satisfied"] for d in details)
        return {"status": "satisfied" if valid else status,
                "solver_status": solver_status, "iterations": iterations,
                "constraints": details, "max_residual": max(
                    (d["residual"] for d in details), default=0.0),
                "positions": {oid: list(location(oid, point)) for oid in movable_ids}}

    start = {name: original[oid][k] for (oid, k), name in names.items()}
    original_report = report(start, "unsatisfied")
    if original_report["status"] == "satisfied":
        return original_report
    # Any violated constraint with no movable endpoint is independently
    # infeasible, regardless of other unconstrained movable entities.
    for constraint, detail in zip(constraints, original_report["constraints"]):
        endpoints = {constraint["object_id"]}
        if "other_id" in constraint:
            endpoints.add(constraint["other_id"])
        if not detail["satisfied"] and not (endpoints & set(movable_ids)):
            return {**original_report, "status": "infeasible",
                    "solver_status": "analytic_fixed_endpoints"}
    if not movable_ids:
        original_report["status"] = "infeasible"
        return original_report

    def apply_solution(solution):
        for oid, xyz in solution["positions"].items():
            obj = objects[oid]
            transform = list(obj["transform"])
            for component, value in zip((3, 7, 11), xyz):
                transform[component] = value
            obj["transform"] = transform
        return solution

    if len(constraints) == 1:
        # Common one-constraint mechanisms have exact geometric projections.
        # In particular a coincident distance pair has undefined numerical
        # gradient; choose the deterministic +X direction rather than asking
        # a local optimizer to escape that degenerate starting state.
        constraint = constraints[0]
        if constraint["movable"] and constraint["kind"] in {
                "distance", "attachment", "alignment", "bounds"}:
            from math import hypot
            oid = constraint["object_id"]
            current = original[oid]
            kind = constraint["kind"]
            if kind == "bounds":
                xyz = [
                    max(constraint["minimum"][i],
                        min(constraint["maximum"][i], current[i]))
                    for i in range(3)
                ]
            else:
                other = original[constraint["other_id"]]
                if kind == "attachment":
                    xyz = [other[i] + constraint["offset"][i]
                           for i in range(3)]
                elif kind == "distance":
                    delta = [current[i]-other[i] for i in range(3)]
                    norm = hypot(*delta)
                    direction = [1.0, 0.0, 0.0] if norm < 1e-12 else [
                        value/norm for value in delta
                    ]
                    xyz = [
                        other[i] + constraint["distance"]*direction[i]
                        for i in range(3)
                    ]
                else:
                    axis = constraint["axis"]
                    norm = hypot(*axis)
                    unit = [value/norm for value in axis]
                    distance_along = sum(
                        (current[i]-other[i])*unit[i] for i in range(3)
                    )
                    xyz = [other[i] + distance_along*unit[i]
                           for i in range(3)]
            candidate = dict(start)
            for component in range(3):
                candidate[names[(oid, component)]] = xyz[component]
            analytic = report(candidate, "unsatisfied",
                              solver_status="analytic")
            if analytic["status"] == "satisfied":
                return apply_solution(analytic)

    if all(c["kind"] == "position" for c in constraints):
        # Position-only constraints are separable linear systems; satisfy
        # their tolerance intervals analytically instead of invoking NLP.
        candidate_point = dict(start)
        impossible = False
        for oid in movable_ids:
            related = [c for c in constraints if c["object_id"] == oid]
            for coordinate in range(3):
                lower = max(
                    c["target"][coordinate] - c.get("tolerance", 1e-6)
                    for c in related
                )
                upper = min(
                    c["target"][coordinate] + c.get("tolerance", 1e-6)
                    for c in related
                )
                if lower > upper:
                    impossible = True
                    break
                candidate_point[names[(oid, coordinate)]] = (
                    lower + (upper - lower)/2
                )
            if impossible:
                break
        solved = report(candidate_point, "infeasible" if impossible else "unsatisfied",
                        solver_status="analytic")
        if solved["status"] == "satisfied":
            return apply_solution(solved)
        if impossible:
            return solved

    # No global optimality guarantee. This is a constrained local nonlinear
    # solve with residual checks against each physical-space tolerance.
    from src.agents.optimization.optimization_types import (
        Variable, VariableDomain, Objective, Constraint, ConstraintSense,
        OptimizationProblem, ProblemClass,
    )
    from src.agents.optimization.optimization_solver import OptimizationSolver
    variables = tuple(
        Variable(name=name, domain=VariableDomain.real(-1e9, 1e9), initial=start[name])
        for name in start
    )
    # Multi-residual least squares avoids SLSQP's requirement that the
    # number of strict equality equations not exceed the degrees of freedom.
    # Hard feasibility is determined AFTER solving by each original tolerance.
    def weighted_error(point):
        violation = sum(
            sum(component * component for component in residual(c, point))
            for c in constraints
        )
        regularizer = 1e-8 * sum(
            (point[name] - original_value) ** 2
            for name, original_value in start.items()
        )
        return violation + regularizer

    objective = Objective(name="constraint_residuals", function=weighted_error)
    problem = OptimizationProblem(
        name="sgeo_animation_constraints", variables=variables,
        objectives=(objective,), constraints=(),
        problem_class=ProblemClass.NLP, deterministic=True,
    )
    from src.agents.optimization.utils.optimization_errors import (
        OptimizationError, SolverUnavailableError, OptimizationConfigurationError,
    )
    try:
        result = OptimizationSolver().solve_single_detailed(
            problem, solver="scipy_nonlinear",
            options={"x0": [start[name] for name in start],
                     "scipy_options": {"maxiter": max_iterations},
                     "time_limit_seconds": 5.0},
            allow_fallback=False,
        )
        solution = result.solution
    except (SolverUnavailableError, ImportError) as exc:
        return {**original_report, "status": "unsupported",
                "solver_status": type(exc).__name__}
    except OptimizationConfigurationError as exc:
        return {**original_report, "status": "invalid",
                "solver_status": type(exc).__name__}
    except (OptimizationError, RuntimeError, ArithmeticError) as exc:
        return {**original_report, "status": "numerically_unresolved",
                "solver_status": type(exc).__name__}
    if solution is None or solution.primal_solution is None:
        return {**original_report, "status": "numerically_unresolved",
                "solver_status": None if solution is None else solution.status.value}
    solved = report(solution.primal_solution, "numerically_unresolved",
                    solver_status=solution.status.value,
                    iterations=solution.iteration_count)
    if solved["status"] != "satisfied":
        return solved
    # Commit only after independently verifying every physical residual.
    return apply_solution(solved)


def _sample_v2(track: dict, time: float):
    frames = track["keyframes"]
    if time <= frames[0]["time"]:
        return json_copy(frames[0]["value"])
    if time >= frames[-1]["time"]:
        return json_copy(frames[-1]["value"])
    low, high = 0, len(frames) - 1
    while high - low > 1:
        mid = (low + high) // 2
        if frames[mid]["time"] <= time:
            low = mid
        else:
            high = mid
    before, after = frames[low], frames[high]
    method = track.get("interpolation", "linear")
    if method == "step":
        return json_copy(before["value"])
    dt = after["time"] - before["time"]
    alpha = (time - before["time"]) / dt
    a, b = before["value"], after["value"]
    if method == "slerp":
        return list(slerp_quaternion(a, b, alpha))
    if method == "cubic":
        def interpolate(x, y, m, n):
            return cubic_hermite_value(x, dt*m, y, dt*n, alpha)
        if isinstance(a, (tuple, list)):
            values = [interpolate(x, y, m, n) for x, y, m, n in zip(
                a, b, before["out_tangent"], after["in_tangent"]
            )]
        else:
            values = interpolate(a, b, before["out_tangent"], after["in_tangent"])
    elif isinstance(a, (tuple, list)):
        values = [x + (y-x)*alpha for x,y in zip(a,b)]
    else:
        values = a + (b-a)*alpha
    if track["property"] == "scale" and any(abs(x) < 1e-9 for x in values):
        raise ValidationError("interpolated scale is singular")
    return values


def _sample(track: dict, time: float):
    frames = track["keyframes"]
    if time <= frames[0]["time"]:
        return json_copy(frames[0]["value"])
    if time >= frames[-1]["time"]:
        return json_copy(frames[-1]["value"])
    # Binary search avoids traversing long animation tracks on every query.
    low, high = 0, len(frames) - 1
    while high - low > 1:
        mid = (low + high) // 2
        if frames[mid]["time"] <= time:
            low = mid
        else:
            high = mid
    first, second = frames[low], frames[high]
    if track.get("interpolation", "linear") == "step":
        return json_copy(first["value"])
    fraction = (time - first["time"]) / (second["time"] - first["time"])
    a, b = first["value"], second["value"]
    if track["property"] == "translation":
        return [a[i] + (b[i] - a[i])*fraction for i in range(3)]
    return a + (b - a)*fraction


@dataclass(frozen=True, slots=True)
class EvaluatedScene:
    """Detached scene state with guarded read/query access; never the live scene."""

    time: float
    revision: int
    _scene: object
    _hidden: frozenset[str]
    constraint_report: object = None
    _index: object = field(init=False, repr=False)
    _transforms: object = field(init=False, repr=False)
    _bounds: object = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_index", MappingProxyType({obj["id"]: obj for obj in self._scene.objects}))
        # Every EvaluatedScene is built from a private copy that evaluate_scene has just validated, so the matrices are computed
        # once and the bounds reuse them; the public Scene queries would validate the whole scene again for each.
        matrices = self._scene._world_matrices()
        object.__setattr__(self, "_transforms", MappingProxyType(matrices))
        object.__setattr__(self, "_bounds", MappingProxyType(self._scene._bounds_from(matrices)))

    def ids(self, *, include_hidden: bool = False) -> tuple[str, ...]:
        return tuple(oid for oid in self._index if include_hidden or oid not in self._hidden)

    def geometric_ids(self) -> tuple[str, ...]:
        """Return visible geometric objects without copying any mesh payloads."""
        return tuple(oid for oid in self._bounds if oid not in self._hidden)

    def visible(self, object_id: str) -> bool:
        if object_id not in self._index:
            raise ReferenceError("unknown evaluated object")
        return object_id not in self._hidden

    def get_object_state(self, object_id: str) -> dict:
        require_id(object_id)
        found = self._index.get(object_id)
        if found is None:
            raise ReferenceError("unknown evaluated object")
        return {"time": self.time, "revision": self.revision, "visible": object_id not in self._hidden,
                "object": json_copy(found), "world_transform": self.world_transform(object_id)}

    def world_transform(self, object_id: str) -> tuple:
        if object_id not in self._transforms:
            raise ReferenceError("unknown evaluated object")
        return self._transforms[object_id]

    def world_bounds(self, object_id: str, *, include_hidden: bool = False):
        if not include_hidden and not self.visible(object_id):
            raise ValidationError("object is hidden at the requested time")
        if object_id not in self._bounds:
            raise ValidationError("object has no geometric representation")
        return self._bounds[object_id]

    def snapshot(self):
        """Return an independent mutable copy for downstream computation."""
        return self._scene._detached_copy()


def evaluate_scene(scene, time: float, *, expected_revision: int | None = None) -> EvaluatedScene:
    """Read a consistent, detached scene snapshot and evaluate at ``time``.

    ``expected_revision`` is an optional optimistic check performed under the
    same SGEO mutation lock as the copy. A mismatched revision raises SGEO's
    native ``ConflictError``. This intentionally does not change the existing
    ``Scene.evaluate(time)`` call or the ``slai.animation.v1`` schema.
    """
    timestamp = finite(time, "evaluation time", limit=MAX_TIME)
    if timestamp < 0:
        raise ValidationError("evaluation time must be nonnegative")
    if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
        raise ValidationError("expected_revision must be a positive integer")
    with scene._mutation_lock:
        if expected_revision is not None and scene.revision != expected_revision:
            raise ConflictError("scene revision does not match expected revision")
        scene.validate()
        candidate = scene._detached_copy()
    active = ANIMATION_V2_KEY if ANIMATION_V2_KEY in candidate.metadata else ANIMATION_KEY
    spec = candidate.metadata.get(active)
    if spec is None:
        return EvaluatedScene(timestamp, candidate.revision, candidate, frozenset())
    index = {obj["id"]: obj for obj in candidate.objects}
    families = {f["id"]: f for f in candidate.families}
    grouped: dict[str, dict[str, tuple[dict, object]]] = {}
    for track in spec["tracks"]:
        grouped.setdefault(track["object_id"], {})[track["property"]] = (track, _sample_v2(track, timestamp) if active == ANIMATION_V2_KEY else _sample(track, timestamp))
    if active == ANIMATION_V2_KEY and spec.get("instances"):
        definitions = {clip["id"]: clip for clip in spec.get("clips", [])}
        by_instance_id = {instance["id"]: instance for instance in spec["instances"]}
        sample_cache = {}

        def sample_instance(iid, at_time):
            cache_key = (iid, at_time)
            if cache_key in sample_cache:
                return sample_cache[cache_key]
            instance = by_instance_id[iid]
            clip = definitions[instance["clip_id"]]
            remapped = _choreography_times(spec, at_time, definitions, by_instance_id)
            local_time = remapped.get(
                iid, (at_time - instance["start"]) * instance.get("speed", 1)
            )
            span = clip["duration"]
            cycles = instance.get("repeat", 1)
            if local_time < 0 or local_time > span * cycles:
                sample_cache[cache_key] = None
                return None
            mode = instance.get("playback", "once")
            if mode == "reverse":
                local_time = span - local_time
            elif mode in {"loop", "pingpong"}:
                # An exact final boundary resolves to the final sample,
                # rather than spuriously restarting at the first keyframe.
                cycle = min(int(local_time / span), cycles - 1)
                phase = local_time - cycle * span
                if mode == "pingpong" and cycle % 2:
                    phase = span - phase
                local_time = phase
            sampled = {
                track["property"]: (track, _sample_v2(track, local_time))
                for track in clip["tracks"]
            }
            sample_cache[cache_key] = sampled
            return sampled

        for instance in spec["instances"]:
            sampled = sample_instance(instance["id"], timestamp)
            if sampled is not None:
                grouped.setdefault(instance["object_id"], {}).update(sampled)

        # Transition chains override the temporary clip samples above.
        # All samples, including interruption snapshots, are evaluated from
        # explicit time inputs; no frame-to-frame mutable state is retained.
        chains = {}
        for transition in spec.get("transitions", []):
            chains.setdefault(transition["source"], []).append(transition)

        for source, chain in chains.items():
            chain.sort(key=lambda item: (item["start"], item["id"]))
            oid = by_instance_id[source]["object_id"]
            properties = {track["property"] for track in definitions[
                by_instance_id[source]["clip_id"]]["tracks"]}

            def resolve(index, at_time):
                if index < 0:
                    return sample_instance(source, at_time)
                transition = chain[index]
                if at_time < transition["start"]:
                    return resolve(index - 1, at_time)
                destination = sample_instance(transition["destination"], at_time)
                if destination is None:
                    return None
                if at_time >= transition["start"] + transition["duration"]:
                    return destination
                if transition.get("interruption") == "from_blended_pose":
                    previous = resolve(index - 1, transition["start"])
                else:
                    previous = sample_instance(source, at_time)
                if previous is None:
                    return None
                weight = _transition_weight(transition, at_time)
                return {
                    prop: _blend_transition(previous[prop], destination[prop], weight)
                    for prop in properties
                }

            active_transitions = [
                index for index, transition in enumerate(chain)
                if transition["start"] <= timestamp
            ]
            last_index = active_transitions[-1] if active_transitions else -1
            resolved = resolve(last_index, timestamp)
            output = grouped.setdefault(oid, {})
            for prop in properties:
                output.pop(prop, None)
            if resolved is not None:
                output.update(resolved)
    if active == ANIMATION_V2_KEY and spec.get("layers"):
        for layer in spec["layers"]:
            _compose_layer(grouped, layer, timestamp)
    if active == ANIMATION_V2_KEY and spec.get("drivers"):
        _evaluate_drivers(spec["drivers"], grouped)
    joint_index = {}
    if active == ANIMATION_V2_KEY and spec.get("joints"):
        from .kinematics import validate_joints
        joint_index = validate_joints(spec["joints"], index)
    invisible: set[str] = set()
    for oid, tracks in grouped.items():
        obj = index[oid]
        if "visibility" in tracks and not tracks["visibility"][1]:
            invisible.add(oid)
        transform = obj["transform"]
        if "translation" in tracks:
            transform = compose(transform, from_translation(*tracks["translation"][1]))
        if "rotation_angle" in tracks:
            track, angle = tracks["rotation_angle"]
            transform = compose(transform, from_axis_angle(track["axis"], angle))
        if "rotation_quaternion" in tracks:
            transform = compose(transform, from_quaternion(tracks["rotation_quaternion"][1]))
        if "scale" in tracks:
            transform = compose(transform, from_scale(*tracks["scale"][1]))
        if oid in joint_index:
            from .kinematics import joint_transform
            transform = compose(transform, joint_transform(
                joint_index[oid], tracks["joint"][1] if "joint" in tracks else None))
        obj["transform"] = list(transform)
        parameters = {name.removeprefix("parameter."): value for name, (_, value) in tracks.items()
                      if name.startswith("parameter.")}
        if parameters:
            overrides = {**obj.get("parameters", {}), **parameters}
            obj["geometry"] = generate_geometry(families[obj["family_id"]], overrides)
            obj["parameters"] = overrides
    # Joint defaults apply to untracked joints as well.
    if joint_index:
        from .kinematics import joint_transform
        for oid, joint in joint_index.items():
            if oid not in grouped:
                obj = index[oid]
                obj["transform"] = list(compose(obj["transform"], joint_transform(joint)))
    # Visibility inherits through the hierarchy without mutating object data.
    for oid, obj in index.items():
        parent = obj.get("parent")
        while parent is not None:
            if parent in invisible:
                invisible.add(oid)
                break
            parent = index[parent].get("parent")
    diagnostics = None
    if active == ANIMATION_V2_KEY and spec.get("constraints"):
        active_constraints = [
            item for item in spec["constraints"]
            if item.get("start", 0) <= timestamp <= item.get("end", spec["duration"])
        ]
        diagnostics = solve_animation_constraints(candidate, active_constraints)
        if diagnostics["status"] != "satisfied":
            raise ValidationError("animation constraints could not be satisfied",
                                  context={"constraint_report": diagnostics})
    if active == ANIMATION_V2_KEY and spec.get("skins"):
        _deform_skins(candidate, spec["skins"])
    candidate.validate()
    return EvaluatedScene(timestamp, candidate.revision, candidate, frozenset(invisible), diagnostics)


__all__ = ["ANIMATION_KEY", "ANIMATION_V2_KEY", "ANIMATION_KEYS", "EvaluatedScene",
           "validate_animation", "validate_animation_v2", "evaluate_scene",
           "solve_animation_constraints", "query_animation_events"]

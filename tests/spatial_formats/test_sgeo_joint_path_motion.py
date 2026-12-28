"""Waypoint motion generation: warm-started IK per waypoint, shape-preserving joint curves, every waypoint verified."""
from copy import deepcopy
from math import pi

import pytest

pytest.importorskip("scipy")
pytest.importorskip("numpy")

from src.utils.spatial_formats.common.errors import ValidationError
from src.utils.spatial_formats.common.helpers import cubic_hermite_value
from src.utils.spatial_formats.common.ids import new_id
from src.utils.spatial_formats.common.transforms import from_translation
from src.utils.spatial_formats.sgeo.kinematics import monotone_tangents
from src.utils.spatial_formats.sgeo.scene import Scene


def arm(duration=4, lower=-pi, upper=pi):
    scene = Scene()
    root = scene.add_object(name="shoulder")
    elbow = scene.add_object(name="elbow", parent=root, transform=from_translation(1, 0, 0))
    tip = scene.add_object(name="tool", parent=elbow, transform=from_translation(1, 0, 0))
    joints = [{"id": new_id(), "object_id": oid, "kind": "revolute", "axis": [0, 0, 1], "lower": lower, "upper": upper, "value": 0}
              for oid in (root, elbow)]
    scene.set_animation({"duration": duration, "tracks": [], "joints": joints}, version=2)
    return scene, root, elbow, tip


WAYPOINTS = [{"time": 1, "target": [1.5, 0.5, 0]}, {"time": 2, "target": [1.0, 1.0, 0]}, {"time": 3, "target": [0.5, 1.5, 0]}]


def test_path_motion_is_nonmutating_verified_and_commits_cleanly():
    scene, root, elbow, tip = arm()
    original = deepcopy(scene.as_dict())
    proposal = scene.generate_joint_path_motion(tip, WAYPOINTS, max_iterations=300, tolerance=1e-3)
    assert proposal["status"] == "proposed" and proposal["max_waypoint_error"] <= 1e-3
    assert proposal["waypoint_times"] == [1.0, 2.0, 3.0] and len(proposal["animation"]["tracks"]) == 2
    assert scene.as_dict() == original
    previous = scene.revision
    scene.set_animation(proposal["animation"], version=2)
    assert scene.revision == previous + 1
    for item in WAYPOINTS:  # the committed animation really reaches each waypoint at its time
        pose = scene.evaluate(item["time"]).world_transform(tip)
        assert [pose[3], pose[7], pose[11]] == pytest.approx(item["target"], abs=1e-3)
    # warm starts keep the arm on one branch: no joint swings across its range between neighbouring waypoints
    assert proposal["max_joint_step_between_waypoints"] < pi


def test_generate_joint_path_motion(subtests):
    with subtests.test("every joint curve stays between its keys"):
        scene, root, elbow, tip = arm()
        proposal = scene.generate_joint_path_motion(tip, WAYPOINTS, max_iterations=300, tolerance=1e-3)
        for track in proposal["animation"]["tracks"]:
            keys = track["keyframes"]
            assert keys[0]["time"] == 0 and keys[0]["out_tangent"] == 0 and keys[-1]["out_tangent"] == 0
            for a, b in zip(keys, keys[1:]):
                dt = b["time"] - a["time"]
                low, high = min(a["value"], b["value"]), max(a["value"], b["value"])
                for step in range(41):
                    value = cubic_hermite_value(a["value"], dt * a["out_tangent"], b["value"], dt * b["in_tangent"], step / 40)
                    assert low - 1e-9 <= value <= high + 1e-9
    with subtests.test("an unreachable waypoint is reported with its index"):
        scene, root, elbow, tip = arm()
        result = scene.generate_joint_path_motion(tip, [WAYPOINTS[0], {"time": 2, "target": [9, 0, 0]}, WAYPOINTS[2]], max_iterations=100, tolerance=1e-3)
        assert result["animation"] is None and result["status"] != "solved" and result["status"] != "proposed"
        assert result["failed_waypoint"] == 1 and result["solved_waypoints"] == 1
    with subtests.test("joint limits are respected along the whole path"):
        scene, root, elbow, tip = arm(lower=-0.5, upper=1.6)           # the unconstrained solution needs 1.571 rad at the middle waypoint
        proposal = scene.generate_joint_path_motion(tip, WAYPOINTS, max_iterations=300, tolerance=1e-3)
        assert proposal["status"] == "proposed"
        for track in proposal["animation"]["tracks"]:
            assert all(-0.5 - 1e-9 <= key["value"] <= 1.6 + 1e-9 for key in track["keyframes"])
        tight, root, elbow, tip = arm(lower=-0.5, upper=1.4)           # now the middle waypoint cannot be reached
        refused = tight.generate_joint_path_motion(tip, WAYPOINTS, max_iterations=300, tolerance=1e-3)
        assert refused["animation"] is None and refused["status"] not in {"proposed", "solved"} and refused["failed_waypoint"] >= 1
    with subtests.test("motion longer than the animation is refused and an authored baseline is not overwritten"):
        scene, root, elbow, tip = arm(duration=2)
        with pytest.raises(ValidationError):
            scene.generate_joint_path_motion(tip, [{"time": 5, "target": [1.5, 0.5, 0]}], tolerance=1e-3)
        scene, root, elbow, tip = arm()
        first = scene.generate_joint_path_motion(tip, WAYPOINTS, max_iterations=300, tolerance=1e-3)
        scene.set_animation(first["animation"], version=2)
        with pytest.raises(ValidationError):
            scene.generate_joint_path_motion(tip, WAYPOINTS, max_iterations=300, tolerance=1e-3)
    with subtests.test("revision guard is enforced"):
        from src.utils.spatial_formats.common.errors import ConflictError
        scene, root, elbow, tip = arm()
        with pytest.raises(ConflictError):
            scene.generate_joint_path_motion(tip, WAYPOINTS, expected_revision=scene.revision + 5)


@pytest.mark.parametrize("bad", [
    [], "x", [{"time": 1}], [{"time": 0, "target": [1, 0, 0]}],
    [{"time": 2, "target": [1, 0, 0]}, {"time": 2, "target": [1, 1, 0]}],
    [{"time": 2, "target": [1, 0, 0]}, {"time": 1, "target": [1, 1, 0]}],
    [{"time": 1, "target": [1, 0, 0], "extra": 1}],
])
def test_malformed_waypoints_are_refused(bad):
    scene, root, elbow, tip = arm()
    with pytest.raises(ValidationError):
        scene.generate_joint_path_motion(tip, bad)


def test_ik_start_values_are_validated_and_used():
    scene, root, elbow, tip = arm()
    solved = scene.solve_inverse_kinematics(tip, [1.0, 1.0, 0], max_iterations=300, tolerance=1e-3)
    again = scene.solve_inverse_kinematics(tip, [1.0, 1.0, 0], max_iterations=300, tolerance=1e-3, start=solved["joint_values"])
    assert again["status"] == "solved" and again["joint_values"] == pytest.approx(solved["joint_values"])
    assert again.get("iterations") in (None, 0)  # already at the goal: the start pose is accepted without searching
    with pytest.raises(ValidationError):
        scene.solve_inverse_kinematics(tip, [1.0, 1.0, 0], start={"not-a-joint": 0.0})
    with pytest.raises(ValidationError):
        scene.solve_inverse_kinematics(tip, [1.0, 1.0, 0], start={root: 10.0})


def test_monotone_tangents():
    assert monotone_tangents([0, 1, 2], [0, 1, 2]) == pytest.approx([0.0, 1.0, 0.0])      # at rest at the ends, slope inside
    assert monotone_tangents([0, 1, 2], [0, 1, 0]) == [0.0, 0.0, 0.0]                      # a local extremum comes to rest
    with pytest.raises(ValidationError):
        monotone_tangents([0, 0, 1], [0, 1, 2])
    with pytest.raises(ValidationError):
        monotone_tangents([0], [0])
    import random
    rng = random.Random(1)
    for _ in range(200):
        times = sorted(rng.sample(range(1, 60), 6))
        values = [rng.uniform(-3, 3) for _ in times]
        tangents = monotone_tangents(times, values)
        for k in range(5):
            dt = times[k + 1] - times[k]
            low, high = min(values[k], values[k + 1]), max(values[k], values[k + 1])
            for step in range(21):
                v = cubic_hermite_value(values[k], dt * tangents[k], values[k + 1], dt * tangents[k + 1], step / 20)
                assert low - 1e-9 <= v <= high + 1e-9

"""Motion plausibility and discontinuity analysis: analytic ground truth plus the real AnimationAgent on real SGEO scenes."""
import math

import numpy as np
import pytest

from src.agents.animation_agent import AnimationAgent
from src.agents.animations.motion_analysis import MotionAnalysisError, analyze_motion
from src.agents.animations.utils.animation_errors import AnimationValidationError
from src.utils.spatial_formats.adapters.slai_animation import SGEOAnimationAdapter
from src.utils.spatial_formats.sgeo.scene import Scene


def matrices(positions, angles=None, scale=None):
    """(T, 1, 16) row-major world matrices: translation, rotation about z and optional per-axis scale."""
    out = np.zeros((len(positions), 1, 16))
    for i, p in enumerate(positions):
        a = 0.0 if angles is None else angles[i]
        sx, sy, sz = (1.0, 1.0, 1.0) if scale is None else scale[i]
        c, s = math.cos(a), math.sin(a)
        out[i, 0] = [c * sx, -s * sy, 0, p[0], s * sx, c * sy, 0, p[1], 0, 0, sz, p[2], 0, 0, 0, 1]
    return out


def kinds(report):
    return [f["kind"] for f in report["findings"]]


def test_analyze_motion(subtests):
    with subtests.test("constant velocity has exact speed and no findings"):
        t = np.arange(0, 2.0001, 0.1)
        report = analyze_motion(t, ["a"], matrices([(3 * x, 0, 0) for x in t]))
        peak = report["objects"]["a"]["peak"]["speed"]["value"]
        assert peak == pytest.approx(3.0, rel=1e-9)
        assert report["objects"]["a"]["path_length"] == pytest.approx(6.0, rel=1e-9)
        assert report["findings"] == []
    with subtests.test("constant acceleration is measured on nonuniform times"):
        t = np.cumsum(np.r_[0, np.random.default_rng(3).uniform(0.05, 0.15, 30)])
        report = analyze_motion(t, ["a"], matrices([(0.5 * 4.0 * x * x, 0, 0) for x in t]))      # x = 2 t^2 -> a = 4
        assert report["objects"]["a"]["peak"]["acceleration"]["value"] == pytest.approx(4.0, rel=1e-6)
        assert report["findings"] == []
    with subtests.test("a teleport is localised to its interval"):
        t = np.arange(0, 3.0001, 0.1)
        positions = [(x, 0, 0) if x < 1.5 else (x + 5.0, 0, 0) for x in t]
        report = analyze_motion(t, ["a"], matrices(positions))
        jumps = [f for f in report["findings"] if f["kind"] == "position_discontinuity"]
        assert len(jumps) == 1
        assert jumps[0]["interval"][0] == pytest.approx(1.4) and jumps[0]["interval"][1] == pytest.approx(1.5)
        assert jumps[0]["magnitude"] == pytest.approx(5.1, rel=1e-6) and jumps[0]["state"] == "inferred"
        assert jumps[0]["declared_by_track"] is False
    with subtests.test("a jump from rest is found and a start from rest is not"):
        t = np.arange(0, 1.0001, 0.1)
        still_then_jump = [(0, 0, 0)] * 6 + [(10, 0, 0)] * 5
        assert "position_discontinuity" in kinds(analyze_motion(t, ["a"], matrices(still_then_jump)))
        ramp = [(0, 0, 0)] * 5 + [(0.5 * (x - 0.4) ** 2 * 20, 0, 0) if x > 0.4 else (0, 0, 0) for x in t[5:]]
        assert "position_discontinuity" not in kinds(analyze_motion(t, ["a"], matrices(ramp)))
    with subtests.test("rotation pop is found and smooth spin is not"):
        t = np.arange(0, 2.0001, 0.1)
        smooth = analyze_motion(t, ["a"], matrices([(0, 0, 0)] * len(t), angles=[1.0 * x for x in t]))
        assert smooth["findings"] == [] and smooth["objects"]["a"]["peak"]["angular_speed"]["value"] == pytest.approx(1.0, rel=1e-6)
        pop = [1.0 * x if x < 1.0 else 1.0 * x + 1.2 for x in t]
        found = [f for f in analyze_motion(t, ["a"], matrices([(0, 0, 0)] * len(t), angles=pop))["findings"] if f["kind"] == "rotation_discontinuity"]
        assert len(found) == 1 and found[0]["magnitude_rad"] == pytest.approx(1.3, rel=1e-6)
    with subtests.test("mirroring and degenerate scale are calculated facts"):
        t = np.arange(0, 0.5001, 0.1)
        scales = [(1, 1, 1)] * 3 + [(-1, 1, 1)] * 3
        flip = analyze_motion(t, ["a"], matrices([(0, 0, 0)] * 6, scale=scales))
        assert [f["kind"] for f in flip["findings"]] == ["handedness_flip"] and flip["findings"][0]["state"] == "calculated"
        flat = analyze_motion(t, ["a"], matrices([(0, 0, 0)] * 6, scale=[(1, 1, 0)] * 6))
        assert "degenerate_scale" in kinds(flat)
    with subtests.test("limits come only from the request"):
        t = np.arange(0, 1.0001, 0.1)
        path = matrices([(5 * x, 0, 0) for x in t])
        assert analyze_motion(t, ["a"], path)["findings"] == []
        report = analyze_motion(t, ["a"], path, limits={"max_speed": 4.0})
        violations = [f for f in report["findings"] if f["kind"] == "limit_violation"]
        assert len(violations) == len(t) - 1 and violations[0]["observed"] == pytest.approx(5.0) and violations[0]["allowed"] == 4.0
        with pytest.raises(MotionAnalysisError):
            analyze_motion(t, ["a"], path, limits={"max_jerk": 1})
        with pytest.raises(MotionAnalysisError):
            analyze_motion(t, ["a"], path, limits={"max_speed": -1})
    with subtests.test("declared step tracks are marked not hidden"):
        t = np.arange(0, 1.0001, 0.1)
        positions = [(0, 0, 0)] * 5 + [(4, 0, 0)] * 6
        report = analyze_motion(t, ["a"], matrices(positions), declared_steps={"a": {"translation"}})
        jump = next(f for f in report["findings"] if f["kind"] == "position_discontinuity")
        assert jump["declared_by_track"] is True


def test_analyze_motion_2(subtests):
    with subtests.test("invalid samples are rejected"):
        good = matrices([(0, 0, 0), (1, 0, 0)])
        for times in ([0.0], [0.0, 0.0], [1.0, 0.5], [0.0, float("nan")]):
            with pytest.raises(MotionAnalysisError):
                analyze_motion(times, ["a"], matrices([(0, 0, 0)] * len(times)) if len(times) != 2 else good)
        with pytest.raises(MotionAnalysisError):
            analyze_motion([0, 1], ["a", "b"], good)
    with subtests.test("findings are truncated and reported as such"):
        t = np.arange(0, 5.0001, 0.1)
        path = matrices([(5 * x, 0, 0) for x in t])
        report = analyze_motion(t, ["a"], path, limits={"max_speed": 1.0}, max_findings=10)
        assert len(report["findings"]) == 10 and report["finding_count"] == len(t) - 1 and report["findings_truncated"] is True
        assert report["limits_of_analysis"]
    with subtests.test("results are deterministic"):
        t = np.arange(0, 2.0001, 0.1)
        path = matrices([(x, 0, 0) if x < 1 else (x + 3, 0, 0) for x in t])
        assert analyze_motion(t, ["a"], path) == analyze_motion(t, ["a"], path)


# ----------------------------------------------------------------------------- real agent and scene
def scene_with(tracks_for):
    scene = Scene()
    a, b = scene.add_object(name="a"), scene.add_object(name="b")
    scene.set_animation({"duration": 2, "tracks": tracks_for(a, b)})
    return scene, a, b


def track(oid, keys, interpolation="linear"):
    return {"object_id": oid, "property": "translation", "interpolation": interpolation,
            "keyframes": [{"time": t, "value": v} for t, v in keys]}


def test_sgeoanimation_adapter_agent(subtests):
    with subtests.test("agent analyzes a real scene and flags the undeclared jump"):
        scene, a, b = scene_with(lambda a, b: [track(a, [(0, [0, 0, 0]), (2, [2, 0, 0])]),
                                               track(b, [(0, [0, 0, 0]), (1, [1, 0, 0]), (1.02, [9, 0, 0]), (2, [10, 0, 0])])])
        agent = AnimationAgent()
        scene_id = agent.bind_scene(SGEOAnimationAdapter(scene))
        result = agent.perform_task({"operation": "analyze_motion", "scene_id": scene_id,
                                     "payload": {"start": 0, "end": 2, "step": 0.02}})
        assert result["status"] == "ok" and result["sample_count"] == 101 and result["revision"] == scene.revision
        assert result["objects"][a]["peak"]["speed"]["value"] == pytest.approx(1.0, rel=1e-6)
        flagged = {f["object_id"] for f in result["findings"] if f["kind"] == "position_discontinuity"}
        assert flagged == {b}
        assert "analyze_motion" in agent.perform_task({"operation": "capabilities"})["operations"]
    with subtests.test("agent marks a step track as declared"):
        scene, a, b = scene_with(lambda a, b: [track(a, [(0, [0, 0, 0]), (1, [5, 0, 0])], "step"), track(b, [(0, [0, 0, 0]), (2, [1, 0, 0])])])
        agent = AnimationAgent()
        scene_id = agent.bind_scene(SGEOAnimationAdapter(scene))
        result = agent.perform_task({"operation": "analyze_motion", "scene_id": scene_id, "payload": {"start": 0, "end": 2, "step": 0.1, "object_ids": [a, b]}})
        jumps = [f for f in result["findings"] if f["kind"] == "position_discontinuity"]
        assert jumps and all(f["object_id"] == a and f["declared_by_track"] for f in jumps)
    with subtests.test("agent applies request limits and frame ranges"):
        scene, a, b = scene_with(lambda a, b: [track(a, [(0, [0, 0, 0]), (2, [20, 0, 0])])])
        agent = AnimationAgent()
        scene_id = agent.bind_scene(SGEOAnimationAdapter(scene))
        result = agent.perform_task({"operation": "analyze_motion", "scene_id": scene_id,
                                     "payload": {"start_frame": 0, "end_frame": 48, "fps_num": 24, "fps_den": 1, "limits": {"max_speed": 5.0}}})
        assert result["sample_count"] == 49
        violation = next(f for f in result["findings"] if f["kind"] == "limit_violation")
        assert violation["observed"] == pytest.approx(10.0, rel=1e-6) and violation["allowed"] == 5.0


@pytest.mark.parametrize("payload", [{}, {"start": 0, "end": 1}, {"start": 0, "end": 1, "step": 0}, {"times": [0.0]},
                                     {"times": [0, 1], "object_ids": ["nope"]}, {"times": [0, 1], "limits": {"max_speed": "x"}}])
def test_agent_rejects_bad_requests_with_the_domain_error(payload):
    scene, a, b = scene_with(lambda a, b: [track(a, [(0, [0, 0, 0]), (2, [2, 0, 0])])])
    agent = AnimationAgent()
    scene_id = agent.bind_scene(SGEOAnimationAdapter(scene))
    with pytest.raises(AnimationValidationError):
        agent.perform_task({"operation": "analyze_motion", "scene_id": scene_id, "payload": payload})

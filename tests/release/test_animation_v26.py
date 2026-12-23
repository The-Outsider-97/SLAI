"""Animation against transforms worked out by hand, for both document versions."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.agents.animation_agent import AnimationAgent
from src.utils.spatial_formats.adapters.slai_animation import SGEOAnimationAdapter
from src.utils.spatial_formats.sgeo.scene import Scene


def bound(version):
    scene = Scene()
    target = scene.add_object()
    tracks = [{"object_id": target, "property": "translation", "interpolation": "linear",
               "keyframes": [{"time": 0, "value": [0, 0, 0]}, {"time": 2, "value": [2, 0, 4]}]}]
    if version == 2:     # a quarter turn, stored as the opposite quaternion: the short way round is still 90 degrees
        half = math.sqrt(0.5)
        tracks.append({"object_id": target, "property": "rotation_quaternion", "interpolation": "slerp",
                       "keyframes": [{"time": 0, "value": [1, 0, 0, 0]}, {"time": 2, "value": [-half, 0, 0, -half]}]})
    scene.set_animation({"duration": 2, "tracks": tracks}, version=version)
    agent = AnimationAgent()
    scene_id = agent.bind_scene(SGEOAnimationAdapter(scene))

    def run(operation, payload=None, **more):
        return agent.perform_task({"operation": operation, "scene_id": scene_id, "payload": payload or {}, **more})
    return scene, target, agent, scene_id, run


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("time, share", [(0, 0), (0.5, 0.25), (1, 0.5), (2, 1), (3, 1)])
def test_transforms_between_and_after_keyframes(version, time, share):
    _, target, agent, scene_id, _ = bound(version)
    angle = math.pi / 2 * share if version == 2 else 0
    expected = [[math.cos(angle), -math.sin(angle), 0, 2 * share], [math.sin(angle), math.cos(angle), 0, 0], [0, 0, 1, 4 * share], [0, 0, 0, 1]]
    first = agent.evaluate_state(scene_id, time).world_transform(target)
    assert np.allclose(np.reshape(first, (4, 4)), expected, atol=1e-12)
    assert list(first) == list(agent.evaluate_state(scene_id, time).world_transform(target))


@pytest.mark.parametrize("version", [1, 2])
def test_playback_works_for_both_versions(version):
    *_, run = bound(version)
    run("play")
    assert run("advance", {"elapsed_seconds": 0.5})["time"] == 0.5
    run("set_loop", {"loop": True})
    assert run("advance", {"elapsed_seconds": 3})["time"] == pytest.approx(1.5)
    run("set_playback_rate", {"rate": -1.0})
    assert run("advance", {"elapsed_seconds": 2})["time"] == pytest.approx(1.5)
    run("set_loop", {"loop": False})
    ended = run("advance", {"elapsed_seconds": 9})
    assert ended["time"] == 0 and ended["playing"] is False


def test_playback_survives_an_upgrade_of_the_document():
    scene, *_, run = bound(1)
    run("play")
    run("advance", {"elapsed_seconds": 0.75})
    run("upgrade_animation", expected_revision=scene.revision)
    status = run("playback_status")
    assert status["time"] == 0.75 and status["playing"] is True and status["duration"] == 2


def test_motion_samples_stay_inside_the_requested_range():
    *_, run = bound(1)
    assert run("analyze_motion", {"start": 0, "end": 1.9, "step": 0.75})["time_range"] == [0.0, 1.5]
    assert run("analyze_motion", {"start": 0, "end": 1.2, "step": 0.1})["sample_count"] == 13
    with pytest.raises(Exception):
        run("analyze_motion", {"start": 0, "end": float("inf"), "step": 1})


def test_invented_operations_do_not_fill_the_statistics():
    *_, agent, _, run = bound(1)
    for number in range(50):
        with pytest.raises(Exception):
            agent.perform_task({"operation": f"nonsense-{number}"})
    counts = agent.perform_task({"operation": "status"})["requests_by_operation"]
    assert counts["unknown"] == 50 and len(counts) < 5

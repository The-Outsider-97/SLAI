"""Evaluating an animated scene validates it twice (the live scene before, the animated copy after) and no more, and the matrices and
bounds the evaluation exposes equal the ones the public scene queries compute on the same detached state."""
from __future__ import annotations

import pytest

from src.utils.spatial_formats.common.transforms import from_translation
from src.utils.spatial_formats.sgeo.animation import evaluate_scene
from src.utils.spatial_formats.sgeo.scene import Scene


def chain_scene(length=6):
    scene, parent, tracks = Scene(), None, []
    for index in range(length):
        parent = scene.add_object(name=f"link{index}", parent=parent, transform=from_translation(1, 0, 0),
                                  geometry={"kind": "box", "center": [0, 0, 0], "size": [0.5, 0.5, 0.5]})
        tracks.append({"object_id": parent, "property": "translation", "interpolation": "linear",
                       "keyframes": [{"time": 0, "value": [0, 0, 0]}, {"time": 2, "value": [0, index, 0]}]})
    scene.set_animation({"duration": 2, "tracks": tracks})
    return scene


def test_an_evaluation_validates_the_scene_twice_not_four_times(monkeypatch):
    scene = chain_scene()
    calls = []
    original = Scene.validate

    def counting(self):
        calls.append(id(self))
        return original(self)

    monkeypatch.setattr(Scene, "validate", counting)
    evaluate_scene(scene, 1.0)
    assert len(calls) == 2, "validation of the same scene state must not be repeated by the exposed matrices and bounds"


def test_snapshot_scene(subtests):
    with subtests.test("the exposed matrices and bounds equal the public scene queries"):
        scene = chain_scene()
        evaluated = evaluate_scene(scene, 1.0)
        detached = evaluated.snapshot()
        expected_matrices = detached.world_transforms()
        expected_bounds = detached.bounds_by_object()
        for object_id in evaluated.ids():
            assert evaluated.world_transform(object_id) == expected_matrices[object_id]
        for object_id in evaluated.geometric_ids():
            assert evaluated.world_bounds(object_id) == expected_bounds[object_id]
        last = evaluated.ids()[-1]
        assert evaluated.world_transform(last)[3] == pytest.approx(6.0)             # six links of 1 along x
        assert evaluated.world_transform(last)[7] == pytest.approx(sum(range(6)) / 2)   # y offsets 0..5 at half time
    with subtests.test("the live scene is never changed by an evaluation"):
        scene = chain_scene()
        before = scene.as_dict()
        evaluated = evaluate_scene(scene, 1.5)
        evaluated.snapshot().objects[0]["name"] = "changed in the copy"
        assert scene.as_dict() == before
        assert scene.revision == before["revision"]

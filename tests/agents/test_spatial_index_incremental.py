"""SpatialIndex: applying a change delta must answer exactly like a full rebuild (tie order included)."""
from __future__ import annotations

import numpy as np
import pytest

from src.agents.spatial.spatial_index import SpatialIndex
from src.agents.spatial.spatial_memory import SpatialMemory
from src.agents.spatial.spatial_types import SpatialBounds, SpatialEntity
from src.agents.spatial.utils.spatial_errors import SpatialIndexError


def make_entity(name, position, frame="world", half=None):
    bounds = None
    if half is not None:
        bounds = SpatialBounds(tuple(p - half for p in position), tuple(p + half for p in position), frame)
    return SpatialEntity(name, tuple(float(p) for p in position), frame_id=frame, bounds=bounds)


def snapshot_results(index, frame_id):
    point = (3.0, 4.0, 5.0)
    out = {}
    for k in (1, 5, 40):
        out[f"nn{k}"] = [(e.entity_id, d) for e, d in index.nearest(point, k=k, frame_id=frame_id)]
    out["nn_excl"] = [(e.entity_id, d) for e, d in index.nearest(point, k=6, frame_id=frame_id, exclude_ids={"e1", "e2", "e3"})]
    out["radius"] = [(e.entity_id, d) for e, d in index.within_radius(point, 4.0, frame_id=frame_id)]
    box = SpatialBounds((0.0, 0.0, 0.0), (6.0, 6.0, 6.0))
    out["within"] = [e.entity_id for e in index.within_bounds(box, frame_id=frame_id)]
    out["intersect"] = [e.entity_id for e in index.intersecting_bounds(box, frame_id=frame_id)]
    return out


def populate(memory, count, rng, frames=("world",)):
    for i in range(count):
        position = rng.integers(0, 8, 3)  # integer grid: many exact distance ties
        memory.upsert_entity(make_entity(f"e{i}", position, frame=frames[i % len(frames)], half=0.5 if i % 3 else None))


@pytest.mark.parametrize("frame_id,frames", [(None, ("world",)), (None, ("world", "b")), ("b", ("world", "b"))])
def test_incremental_matches_fresh_rebuild_over_random_edits(frame_id, frames):
    rng = np.random.default_rng(7)
    memory = SpatialMemory()
    populate(memory, 300, rng, frames)
    live = SpatialIndex(memory)
    snapshot_results(live, frame_id)  # the initial full build
    next_id = 300
    for step in range(60):
        for _ in range(int(rng.integers(1, 8))):
            action = int(rng.integers(0, 5))
            names = [e.entity_id for e in memory.list_entities()]
            if action == 0 and names:  # move
                name = names[int(rng.integers(0, len(names)))]
                memory.upsert_entity(memory.require_entity(name).moved(rng.integers(0, 8, 3)))
            elif action == 1:  # add
                memory.upsert_entity(make_entity(f"e{next_id}", rng.integers(0, 8, 3), frame=frames[next_id % len(frames)], half=0.5))
                next_id += 1
            elif action == 2 and names:  # remove
                memory.remove_entity(names[int(rng.integers(0, len(names)))])
            elif action == 3 and names:  # remove then re-add (moves to the end of the insertion order)
                name = names[int(rng.integers(0, len(names)))]
                entity = memory.remove_entity(name)
                memory.upsert_entity(entity.moved(rng.integers(0, 8, 3)))
            elif action == 4 and names and len(frames) > 1:  # change frame
                name = names[int(rng.integers(0, len(names)))]
                entity = memory.require_entity(name)
                memory.upsert_entity(entity.moved(entity.position, frame_id=frames[int(rng.integers(0, len(frames)))]))
        fresh = SpatialIndex(memory)
        assert snapshot_results(live, frame_id) == snapshot_results(fresh, frame_id), f"step {step}"
    assert live.incremental_updates > 10
    assert live.full_rebuilds < 15


def test_snapshot_counts_match_a_fresh_index():
    rng = np.random.default_rng(3)
    memory = SpatialMemory()
    populate(memory, 200, rng)
    live = SpatialIndex(memory)
    live.snapshot()
    for i in range(5):
        memory.upsert_entity(memory.require_entity(f"e{i}").moved((9, 9, 9)))
    memory.remove_entity("e10")
    memory.upsert_entity(make_entity("fresh", (1, 1, 1), half=1.0))
    snap = live.snapshot()
    fresh = SpatialIndex(memory).snapshot()
    assert live.incremental_updates == 1
    assert snap["delta_entries"] == 6 and snap["stale_entries"] == 6
    for key in ("entity_revision", "dimension", "point_entries", "bounded_entries"):
        assert snap[key] == fresh[key]


def test_spatial_memory(subtests):
    with subtests.test("large change sets compact into a full rebuild"):
        rng = np.random.default_rng(4)
        memory = SpatialMemory()
        populate(memory, 200, rng)
        live = SpatialIndex(memory)
        live.snapshot()
        base = live.full_rebuilds
        for i in range(120):  # far above the compaction limit
            memory.upsert_entity(memory.require_entity(f"e{i}").moved(rng.integers(0, 8, 3)))
        results = snapshot_results(live, None)
        assert live.full_rebuilds == base + 1 and live.incremental_updates == 0
        assert results == snapshot_results(SpatialIndex(memory), None)
        assert live.snapshot()["delta_entries"] == 0
    with subtests.test("mixed dimension arriving incrementally raises like a full build"):
        rng = np.random.default_rng(6)
        memory = SpatialMemory()
        populate(memory, 100, rng)
        live = SpatialIndex(memory)
        live.snapshot()
        memory.upsert_entity(SpatialEntity("flat", (1.0, 2.0)))
        with pytest.raises(SpatialIndexError):
            live.snapshot()
        memory.remove_entity("flat")
        assert snapshot_results(live, None) == snapshot_results(SpatialIndex(memory), None)
    with subtests.test("change log reports none when it no longer reaches back"):
        memory = SpatialMemory()
        memory.max_change_log = 4
        from collections import deque
        memory._change_log = deque(maxlen=4)
        for i in range(10):
            memory.upsert_entity(make_entity(f"e{i}", (i, 0, 0)))
        assert memory.entity_changes_since(memory.entity_revision) == (10, {})
        assert memory.entity_changes_since(0) is None
        assert memory.entity_changes_since(5) is None
        revision, changes = memory.entity_changes_since(6)
        assert revision == 10 and sorted(changes) == ["e6", "e7", "e8", "e9"]
        assert memory.entity_changes_since(99) is None and memory.entity_changes_since(-1) is None
    with subtests.test("insertion rank follows list order and resets on readd"):
        memory = SpatialMemory()
        for name in ("a", "b", "c"):
            memory.upsert_entity(make_entity(name, (0, 0, 0)))
        memory.upsert_entity(make_entity("a", (1, 1, 1)))  # update keeps its place
        entity = memory.remove_entity("b")
        memory.upsert_entity(entity)  # re-added: last
        _, ranked = memory.snapshot_entities()
        assert [e.entity_id for e, _ in ranked] == ["a", "c", "b"]
        assert [r for _, r in ranked] == sorted(r for _, r in ranked)


def test_small_indexes_and_disabled_incremental_always_rebuild():
    rng = np.random.default_rng(5)
    memory = SpatialMemory()
    populate(memory, 10, rng)
    small = SpatialIndex(memory)
    small.snapshot()
    memory.upsert_entity(make_entity("x", (1, 1, 1)))
    small.snapshot()
    assert small.incremental_updates == 0 and small.full_rebuilds == 2

    memory = SpatialMemory()
    populate(memory, 200, rng)
    off = SpatialIndex(memory)
    off.incremental = False
    off.snapshot()
    memory.upsert_entity(make_entity("x", (1, 1, 1)))
    off.snapshot()
    assert off.incremental_updates == 0 and off.full_rebuilds == 2

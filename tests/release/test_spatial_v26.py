"""Agent-level spatial behaviour (v2.6 checklist: frame transforms, geometry and topology,
units, collision and occupancy, numeric robustness).

Every expected value below is computed by hand or from the WGS 84 defining constants, so a
changed convention (rotation direction, point versus vector, grid cost) fails these tests.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")

from src.agents.runtime_contracts import RuntimeLifecycle  # noqa: E402
from src.agents.spatial.utils.spatial_errors import (  # noqa: E402
    SpatialFrameError,
    SpatialQueryError,
    SpatialValidationError,
)

WGS84_A = 6378137.0
WGS84_B = WGS84_A * (1.0 - 1.0 / 298.257223563)


@pytest.fixture
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("spatial")
    try:
        yield created
    finally:
        created.shutdown()


def call(agent, operation, **payload):
    result = agent.perform_task({"operation": operation, **payload})
    assert result["status"] == "ok", result
    return result["result"]


@pytest.fixture
def frames(agent):
    """world -> robot (+10 along x) -> sensor (+90 degrees about z, +1 along z)."""
    call(agent, "register_frame", frame_id="robot", parent_id="world",
         transform={"translation": [10.0, 0.0, 0.0]})
    call(agent, "register_frame", frame_id="sensor", parent_id="robot",
         transform={"rotation": [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                    "translation": [0.0, 0.0, 1.0]})
    return agent


@pytest.mark.parametrize(
    "point, source, target, expected",
    [
        ([1.0, 0.0, 0.0], "sensor", "robot", [0.0, 1.0, 1.0]),
        ([1.0, 0.0, 0.0], "sensor", "world", [10.0, 1.0, 1.0]),
        ([10.0, 1.0, 1.0], "world", "sensor", [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], "robot", "world", [10.0, 0.0, 0.0]),
    ],
)
def test_a_point_is_rotated_and_translated_through_the_frame_chain(frames, point, source, target, expected) -> None:
    result = call(frames, "transform_point", point=point, source_frame=source, target_frame=target)

    assert result["point"] == pytest.approx(expected, abs=1e-12)


def test_a_vector_is_rotated_but_never_translated(frames) -> None:
    result = call(frames, "transform_vector", vector=[1.0, 0.0, 0.0], source_frame="sensor", target_frame="world")

    assert result["vector"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)


def test_a_rotation_matrix_must_be_a_rotation(agent) -> None:
    for rotation in ([[1, 0, 0], [0, 2, 0], [0, 0, 1]], [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]):
        with pytest.raises(SpatialFrameError) as raised:
            call(agent, "register_frame", frame_id=f"bad{rotation[1][1]}", parent_id="world",
                 transform={"rotation": rotation, "translation": [0, 0, 0]})
        assert "orthonormal" in str(raised.value)


def test_re_parenting_into_a_cycle_is_refused(agent) -> None:
    call(agent, "register_frame", frame_id="f1", parent_id="world", transform={"translation": [1, 0, 0]})
    call(agent, "register_frame", frame_id="f2", parent_id="f1", transform={"translation": [1, 0, 0]})

    with pytest.raises(SpatialFrameError) as raised:
        call(agent, "set_frame_parent", frame_id="f1", parent_id="f2",
             transform={"source_frame": "f1", "target_frame": "f2", "translation": [0, 0, 0]})

    assert "cycle" in str(raised.value)


@pytest.mark.parametrize(
    "operation, payload, error",
    [
        ("register_frame", {"frame_id": "nanframe", "parent_id": "world",
                            "transform": {"translation": [float("nan"), 0, 0]}}, SpatialValidationError),
        ("distance", {"source": [float("inf"), 0, 0], "target": [0, 0, 0]}, SpatialValidationError),
        ("distance", {"source": [1, 2], "target": [0, 0, 0]}, SpatialValidationError),
        ("transform_point", {"point": [0, 0, 0], "source_frame": "nope", "target_frame": "world"}, SpatialFrameError),
        ("teleport", {}, SpatialQueryError),
    ],
)
def test_malformed_geometry_is_refused_by_name(agent, operation, payload, error) -> None:
    with pytest.raises(error):
        call(agent, operation, **payload)


def test_geodetic_to_geocentric_uses_the_wgs84_ellipsoid(agent) -> None:
    for coordinates, expected in (
        ([0.0, 0.0, 0.0], [WGS84_A, 0.0, 0.0]),
        ([0.0, 90.0, 0.0], [0.0, WGS84_A, 0.0]),
        ([90.0, 0.0, 0.0], [0.0, 0.0, WGS84_B]),
        ([-90.0, 0.0, 0.0], [0.0, 0.0, -WGS84_B]),
        ([0.0, 180.0, 0.0], [-WGS84_A, 0.0, 0.0]),
        ([0.0, 0.0, 1000.0], [WGS84_A + 1000.0, 0.0, 0.0]),
    ):
        result = call(agent, "transform_crs", coordinates=coordinates,
                      source_crs="EPSG:4979", target_crs="EPSG:4978")
        assert result["coordinates"] == pytest.approx(expected, abs=1e-6)


def test_a_geodetic_round_trip_returns_the_same_position(agent) -> None:
    for coordinates in ([52.3676, 4.9041, 12.5], [-33.8688, 151.2093, 58.0]):
        geocentric = call(agent, "transform_crs", coordinates=coordinates,
                          source_crs="EPSG:4979", target_crs="EPSG:4978")["coordinates"]
        back = call(agent, "transform_crs", coordinates=geocentric,
                    source_crs="EPSG:4978", target_crs="EPSG:4979")["coordinates"]
        assert back == pytest.approx(coordinates, abs=1e-7)


def test_an_unregistered_crs_transform_is_refused_not_invented(agent) -> None:
    with pytest.raises(SpatialFrameError) as raised:
        call(agent, "transform_crs", coordinates=[4.9041, 52.3676, 0.0],
             source_crs="EPSG:4326", target_crs="EPSG:28992")

    assert "no registered CRS transform" in str(raised.value)


def _sphere(center, radius):
    return {"type": "sphere", "center": center, "radius": radius}


def _box(minimum, maximum):
    return {"type": "aabb", "minimum": minimum, "maximum": maximum}


@pytest.mark.parametrize(
    "source, target, colliding, distance",
    [
        (_sphere([0, 0, 0], 2), _sphere([5, 0, 0], 2), False, 1.0),
        (_sphere([0, 0, 0], 2), _sphere([4, 0, 0], 2), True, 0.0),
        (_sphere([0, 0, 0], 2), _sphere([3, 0, 0], 2), True, 0.0),
        (_box([0, 0, 0], [1, 1, 1]), _box([2, 0, 0], [3, 1, 1]), False, 1.0),
        (_box([0, 0, 0], [1, 1, 1]), _box([1, 0, 0], [2, 1, 1]), True, 0.0),
        (_sphere([0.5, 0.5, 0.5], 0.1), _box([0, 0, 0], [1, 1, 1]), True, 0.0),
    ],
)
def test_collision_and_separation_distance_are_exact(agent, source, target, colliding, distance) -> None:
    result = call(agent, "collision", source=source, target=target,
                  source_frame="world", target_frame="world")

    assert result["collides"] is colliding
    assert result["distance"] == pytest.approx(distance, abs=1e-12)
    assert result["broad_phase_only"] is False


@pytest.fixture
def free_grid(agent):
    def build(map_id, width=5, height=5):
        call(agent, "register_map", map_id=map_id, frame_id="world",
             representation={"type": "occupancy_grid_2d", "width": width, "height": height,
                             "resolution": 1.0, "origin": [0, 0]})
        for x in range(width):
            for y in range(height):
                call(agent, "occupancy_update", map_id=map_id, index=[x, y], observation_probability=0.05)
        return map_id
    return build


def test_occupancy_updates_fuse_observations_in_log_odds(agent, free_grid) -> None:
    """The cell was seen free (0.05) and then occupied (0.99): the fused probability is the
    log-odds sum, not the last observation."""
    free_grid("states")
    call(agent, "occupancy_update", map_id="states", index=[1, 1], observation_probability=0.99)

    occupied = call(agent, "occupancy_lookup", map_id="states", index=[1, 1])
    free = call(agent, "occupancy_lookup", map_id="states", index=[0, 0])
    odds = math.log(0.05 / 0.95) + math.log(0.99 / 0.01)
    assert occupied["probability"] == pytest.approx(1.0 / (1.0 + math.exp(-odds)), abs=1e-12)
    assert occupied["state"] == "occupied"
    assert free["probability"] == pytest.approx(0.05, abs=1e-12)
    assert free["state"] == "free"


def test_shortest_paths_have_the_hand_computed_cost(agent, free_grid) -> None:
    free_grid("open")

    straight = call(agent, "path_plan", map_id="open", start=[0, 0], goal=[0, 4], connectivity=4)
    diagonal = call(agent, "path_plan", map_id="open", start=[0, 0], goal=[4, 4], connectivity=8)

    assert straight["status"] == "found"
    assert straight["length"] == pytest.approx(4.0, abs=1e-12)
    assert straight["cells"] == [[0, 0], [0, 1], [0, 2], [0, 3], [0, 4]]
    assert diagonal["length"] == pytest.approx(4.0 * math.sqrt(2.0), abs=1e-9)


def test_a_path_goes_around_a_wall_rather_than_through_it(agent, free_grid) -> None:
    free_grid("wall")
    for x in range(4):
        call(agent, "occupancy_update", map_id="wall", index=[x, 2], observation_probability=0.99)

    plan = call(agent, "path_plan", map_id="wall", start=[0, 0], goal=[0, 4], connectivity=4)

    assert plan["status"] == "found"
    assert plan["length"] == pytest.approx(12.0, abs=1e-12)
    assert not any(cell[1] == 2 and cell[0] < 4 for cell in plan["cells"])


def test_an_enclosed_goal_is_reported_unreachable_not_reached(agent, free_grid) -> None:
    free_grid("sealed")
    for x in range(5):
        call(agent, "occupancy_update", map_id="sealed", index=[x, 2], observation_probability=0.99)

    plan = call(agent, "path_plan", map_id="sealed", start=[0, 0], goal=[0, 4], connectivity=8)

    assert plan["status"] == "unreachable"
    assert plan["found"] is False
    assert plan["length"] is None


def test_unknown_cells_block_a_path_unless_they_are_allowed(agent) -> None:
    call(agent, "register_map", map_id="unmapped", frame_id="world",
         representation={"type": "occupancy_grid_2d", "width": 3, "height": 3,
                         "resolution": 1.0, "origin": [0, 0]})

    blocked = call(agent, "path_plan", map_id="unmapped", start=[0, 0], goal=[2, 2])
    allowed = call(agent, "path_plan", map_id="unmapped", start=[0, 0], goal=[2, 2], allow_unknown=True)

    assert blocked["status"] == "start_blocked"
    assert allowed["status"] == "found"
    assert allowed["length"] == pytest.approx(2.0 * math.sqrt(2.0), abs=1e-9)


def test_entity_queries_report_real_distances(agent) -> None:
    for entity_id, position in (("e1", [0, 0, 0]), ("e2", [3, 4, 0]), ("e3", [1, 0, 0])):
        call(agent, "upsert_entity", entity={"entity_id": entity_id, "position": position, "frame_id": "world"})

    assert call(agent, "distance", source="e1", target="e2")["distance"] == pytest.approx(5.0, abs=1e-12)
    nearest = call(agent, "k_nearest", point=[0, 0, 0], k=2)
    assert nearest["entity_ids"] == ["e1", "e3"]
    assert nearest["distances"] == pytest.approx([0.0, 1.0], abs=1e-12)
    radius = call(agent, "within_radius", point=[0, 0, 0], radius=1.5)
    assert set(radius["entity_ids"]) == {"e1", "e3"}


@pytest.mark.parametrize(
    "relation, expected",
    [("near", True), ("far", False), ("left_of", True), ("right_of", False),
     ("above", False), ("below", False), ("disjoint", True), ("equals", False)],
)
def test_topological_relations_agree_with_the_geometry(agent, relation, expected) -> None:
    call(agent, "upsert_entity", entity={"entity_id": "a", "position": [0, 0, 0], "frame_id": "world"})
    call(agent, "upsert_entity", entity={"entity_id": "b", "position": [1, 0, 0], "frame_id": "world"})

    result = call(agent, "relation", relation=relation, source="a", target="b")

    assert result["value"] is expected


def test_the_agent_releases_what_it_holds_when_it_is_shut_down() -> None:
    """SpatialAgent had no shutdown at all, so the factory released the world index, the
    registered maps and the query cache by dropping the reference."""
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("spatial")
    call(created, "upsert_entity", entity={"entity_id": "released", "position": [1, 2, 3], "frame_id": "world"})

    created.shutdown()

    assert created._runtime_status.lifecycle is RuntimeLifecycle.STOPPED
    created.shutdown()
    assert created._runtime_status.lifecycle is RuntimeLifecycle.STOPPED


def test_an_unsupported_relation_lists_the_ones_that_exist(agent) -> None:
    call(agent, "upsert_entity", entity={"entity_id": "a", "position": [0, 0, 0], "frame_id": "world"})
    call(agent, "upsert_entity", entity={"entity_id": "b", "position": [1, 0, 0], "frame_id": "world"})

    with pytest.raises(SpatialQueryError) as raised:
        call(agent, "relation", relation="orbits", source="a", target="b")

    assert "contains" in str(raised.value.context["supported"])

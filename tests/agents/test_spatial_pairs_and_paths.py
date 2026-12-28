"""Spatial Agent operations ``collision_pairs`` and ``path_plan`` and the planner/sweep they use, against independent oracles."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

pytest.importorskip("scipy")
networkx = pytest.importorskip("networkx")

from src.agents.spatial_agent import SpatialAgent  # noqa: E402
from src.agents.spatial.utils.spatial_errors import SpatialValidationError  # noqa: E402
from src.agents.spatial.world.collision import CollisionEngine, aabb_overlap_pairs  # noqa: E402
from src.agents.spatial.world.geometry import AABB, Sphere  # noqa: E402
from src.agents.spatial.world.occupancy import OccupancyGrid2D, VoxelGrid  # noqa: E402
from src.agents.spatial.world.planning import plan_grid_path_2d, plan_grid_path_3d  # noqa: E402


@pytest.fixture()
def agent():
    return SpatialAgent(None, None)


def run(agent, operation, **payload):
    out = agent.perform_task({"operation": operation, **payload})
    assert out["status"] == "ok", out
    return out["result"]


# --- sweep and prune --------------------------------------------------------------------------------------------------

def test_aabb_overlap_pairs_sweep(subtests):
    with subtests.test("sweep and prune equals the all pairs definition"):
        rng = np.random.default_rng(3)
        for dimension in (2, 3):
            centres = rng.uniform(0, 20, size=(300, dimension))
            half = rng.uniform(0.1, 2.0, size=(300, dimension))
            low, high = centres - half, centres + half
            left, right = aabb_overlap_pairs(low, high, chunk_pairs=50)         # tiny chunks exercise the chunking
            found = set(zip(left.tolist(), right.tolist()))
            brute = {(i, j) for i, j in itertools.combinations(range(300), 2) if np.all(low[i] <= high[j]) and np.all(low[j] <= high[i])}
            assert found == brute and len(found) == len(left)
            assert all(i < j for i, j in found)
    with subtests.test("sweep handles touching boxes degenerate input and a single box"):
        low, high = np.array([[0, 0, 0], [1, 0, 0.0]]), np.array([[1, 1, 1], [2, 1, 1.0]])
        assert [p.tolist() for p in aabb_overlap_pairs(low, high)] == [[0], [1]]        # faces touch: in contact
        assert aabb_overlap_pairs(low[:1], high[:1])[0].size == 0
        assert aabb_overlap_pairs(low[:0], high[:0])[0].size == 0


def test_pairs_report_separates_colliding_from_undetermined_and_counts_everything():
    geometries = {
        "a": Sphere(np.array([0.0, 0, 0]), 1.0), "b": Sphere(np.array([1.5, 0, 0]), 1.0), "c": Sphere(np.array([9.0, 0, 0]), 1.0),
        "box": AABB(np.array([0.9, -1, -1.0]), np.array([4.0, 1, 1.0])),
        "corner": Sphere(np.array([2.7, 1.2, 0.0]), 0.5),     # its bounds overlap b's, but the spheres are 1.7 apart centre to centre
    }
    report = CollisionEngine().pairs(geometries)
    pairs = {(p["a"], p["b"]) for p in report["colliding"]}
    assert ("a", "b") in pairs and ("b", "box") in pairs and ("a", "box") in pairs
    assert not any("c" in pair for pair in pairs)
    assert ("b", "corner") not in pairs and report["candidate_pairs"] > report["colliding_count"]
    assert report["colliding_count"] == len(report["colliding"]) and report["truncated"] is False
    assert report["candidate_pairs"] >= report["colliding_count"]
    limited = CollisionEngine().pairs(geometries, max_pairs=1)
    assert limited["truncated"] is True and len(limited["colliding"]) == 1 and limited["colliding_count"] == report["colliding_count"]


# --- agent operation: collision_pairs ----------------------------------------------------------------------------------

def put(agent, entity_id, geometry, position):
    run(agent, "upsert_entity", entity={"entity_id": entity_id, "position": position, "geometry": geometry})


def test_collision_pairs_operation_finds_the_touching_pairs(agent):
    assert "collision_pairs" in agent.capabilities()["operations"]
    put(agent, "s1", {"type": "sphere", "center": [0, 0, 0], "radius": 1.0}, [0, 0, 0])
    put(agent, "s2", {"type": "sphere", "center": [1.5, 0, 0], "radius": 1.0}, [1.5, 0, 0])
    put(agent, "s3", {"type": "sphere", "center": [8, 0, 0], "radius": 1.0}, [8, 0, 0])
    result = run(agent, "collision_pairs")
    assert [(p["a"], p["b"]) for p in result["colliding"]] == [("s1", "s2")]
    assert result["objects"] == 3 and result["undetermined_count"] == 0 and result["exact"] is True
    assert run(agent, "collision_pairs", entity_ids=["s1", "s3"])["colliding_count"] == 0


def test_collision_pairs_rejects_bad_requests(agent):
    put(agent, "s1", {"type": "sphere", "center": [0, 0, 0], "radius": 1.0}, [0, 0, 0])
    for payload in ({"entity_ids": "s1"}, {"entity_ids": ["nope"]}, {"exact": "yes"}):
        with pytest.raises(SpatialValidationError):
            agent.perform_task({"operation": "collision_pairs", **payload})
    agent.max_collision_objects = 2
    put(agent, "s2", {"type": "sphere", "center": [0, 5, 0], "radius": 1.0}, [0, 5, 0])
    put(agent, "s3", {"type": "sphere", "center": [0, 9, 0], "radius": 1.0}, [0, 9, 0])
    with pytest.raises(SpatialValidationError):
        agent.perform_task({"operation": "collision_pairs"})


# --- path planning ----------------------------------------------------------------------------------------------------

def free_grid(width, height, blocked=(), resolution=1.0):
    grid = OccupancyGrid2D(width, height, resolution=resolution)
    for y in range(height):
        for x in range(width):
            grid.set_probability(x, y, 0.05)
    for x, y in blocked:
        grid.set_probability(x, y, 0.95)
    return grid


def oracle_length(grid, start, goal, connectivity):
    """Shortest path length by Dijkstra on a networkx graph built from the grid, with the same no-corner-cutting rule."""
    free = {(x, y) for y in range(grid.height) for x in range(grid.width) if grid.probability(x, y) <= grid.free_threshold}
    graph = networkx.Graph()
    graph.add_nodes_from(free)
    for x, y in free:
        for dx, dy in ((1, 0), (0, 1)) + (((1, 1), (1, -1)) if connectivity == 8 else ()):
            neighbour = (x + dx, y + dy)
            if neighbour not in free:
                continue
            if dx and dy and ((x + dx, y) not in free or (x, y + dy) not in free):
                continue
            graph.add_edge((x, y), neighbour, weight=float(np.hypot(dx, dy)) * grid.resolution)
    try:
        return networkx.dijkstra_path_length(graph, start, goal)
    except networkx.NetworkXNoPath:
        return None


@pytest.mark.parametrize("connectivity", [4, 8])
def test_path_length_equals_dijkstra_on_random_grids(connectivity):
    rng = np.random.default_rng(11 + connectivity)
    reachable = unreachable = 0
    for _ in range(40):
        blocked = [(int(x), int(y)) for x, y in rng.integers(0, 14, size=(int(rng.integers(10, 80)), 2))]
        grid = free_grid(14, 14, blocked, resolution=0.5)
        cells = [(x, y) for y in range(14) for x in range(14) if (x, y) not in set(blocked)]
        if len(cells) < 2:
            continue
        (sx, sy), (gx, gy) = (cells[i] for i in rng.choice(len(cells), 2, replace=False))
        plan = plan_grid_path_2d(grid, grid.grid_to_world(sx, sy), grid.grid_to_world(gx, gy), connectivity=connectivity)
        expected = oracle_length(grid, (sx, sy), (gx, gy), connectivity)
        if expected is None:
            assert plan.status == "unreachable", plan
            unreachable += 1
        else:
            assert plan.status == "found" and plan.length == pytest.approx(expected, rel=1e-9)
            assert plan.cells[0] == (sx, sy) and plan.cells[-1] == (gx, gy)
            for (x0, y0), (x1, y1) in zip(plan.cells, plan.cells[1:]):
                assert max(abs(x1 - x0), abs(y1 - y0)) == 1 and (connectivity == 8 or abs(x1 - x0) + abs(y1 - y0) == 1)
                assert grid.probability(x1, y1) <= grid.free_threshold
            reachable += 1
    assert reachable > 5 and unreachable > 0, "the sample must contain both outcomes"


def test_endpoints_unknown_cells_inflation_and_determinism():
    grid = OccupancyGrid2D(10, 10)
    for y in range(10):
        for x in range(10):
            if x != 5:
                grid.set_probability(x, y, 0.05)
    assert plan_grid_path_2d(grid, (1.5, 1.5), (8.5, 1.5)).status == "unreachable"            # the unknown column blocks
    crossing = plan_grid_path_2d(grid, (1.5, 1.5), (8.5, 1.5), allow_unknown=True)
    assert crossing.found and crossing.length == pytest.approx(7.0)
    assert plan_grid_path_2d(grid, (5.5, 1.5), (8.5, 1.5)).status == "start_blocked"
    assert plan_grid_path_2d(grid, (1.5, 1.5), (5.5, 1.5)).status == "goal_blocked"
    wall = free_grid(10, 10, [(5, y) for y in range(1, 10)])
    gap = plan_grid_path_2d(wall, (1.5, 5.5), (8.5, 5.5))
    assert gap.found and any(abs(w[0] - 5.5) < 1e-9 and w[1] < 1.5 for w in gap.waypoints) or any(c == (5, 0) for c in gap.cells)
    assert plan_grid_path_2d(wall, (1.5, 5.5), (8.5, 5.5), inflate_cells=1).status == "unreachable"
    assert plan_grid_path_2d(wall, (1.5, 5.5), (8.5, 5.5)) == plan_grid_path_2d(wall, (1.5, 5.5), (8.5, 5.5))


def test_budget_deadline_and_cancellation_are_reported_not_mistaken_for_unreachable():
    grid = free_grid(60, 60)
    assert plan_grid_path_2d(grid, (0.5, 0.5), (59.5, 59.5), max_expansions=10).status == "budget_exhausted"
    assert plan_grid_path_2d(grid, (0.5, 0.5), (59.5, 59.5), connectivity=4, should_cancel=lambda: True).status == "cancelled"
    assert plan_grid_path_2d(grid, (0.5, 0.5), (59.5, 59.5), connectivity=4, deadline_seconds=1e-9).status in {"deadline_exceeded", "found"}


def test_a_path_in_a_voxel_grid_goes_around_an_obstacle():
    grid = VoxelGrid(resolution=1.0)
    for x in range(5):
        for y in range(5):
            for z in range(3):
                grid.set_probability((x, y, z), 0.9 if (x, z) == (2, 1) and 0 <= y <= 3 else 0.05)
    plan = plan_grid_path_3d(grid, (0.5, 0.5, 1.5), (4.5, 0.5, 1.5), bounds_min=(0, 0, 0), bounds_max=(4.9, 4.9, 2.9))
    assert plan.found and (2, 0, 1) not in plan.cells and plan.cells[0] == (0, 0, 1) and plan.cells[-1] == (4, 0, 1)
    assert plan.length > 4.0
    with pytest.raises(SpatialValidationError):
        plan_grid_path_3d(grid, (0.5, 0.5, 0.5), (1, 1, 1), bounds_min=(0, 0, 0), bounds_max=(500, 500, 500))


def test_path_plan_operation(agent):
    run(agent, "register_map", map_id="floor", representation={"type": "occupancy_grid_2d", "width": 8, "height": 8})
    for y in range(8):
        for x in range(8):
            run(agent, "occupancy_update", map_id="floor", index=[x, y], observation_probability=0.05)
    for y in range(7):
        run(agent, "occupancy_update", map_id="floor", index=[4, y], observation_probability=0.95)
        run(agent, "occupancy_update", map_id="floor", index=[4, y], observation_probability=0.95)
    result = run(agent, "path_plan", map_id="floor", start=[0.5, 0.5], goal=[7.5, 0.5])
    assert result["found"] is True and result["cells"][0] == [0, 0] and result["cells"][-1] == [7, 0]
    assert any(cell == [4, 7] for cell in result["cells"])        # the only gap is the top row
    assert run(agent, "path_plan", map_id="floor", start=[0.5, 0.5], goal=[7.5, 0.5], inflate_cells=1)["status"] == "unreachable"
    for bad in ({"max_expansions": 0}, {"max_expansions": "10"}, {"connectivity": 5}, {"allow_unknown": 1}, {"deadline_seconds": 1e9}):
        with pytest.raises(SpatialValidationError):
            agent.perform_task({"operation": "path_plan", "map_id": "floor", "start": [0.5, 0.5], "goal": [7.5, 0.5], **bad})
    run(agent, "register_map", map_id="cloud", representation={"type": "esdf"})
    with pytest.raises(SpatialValidationError):
        agent.perform_task({"operation": "path_plan", "map_id": "cloud", "start": [0, 0, 0], "goal": [1, 1, 1]})

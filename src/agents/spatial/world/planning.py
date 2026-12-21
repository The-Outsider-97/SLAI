"""Deterministic grid path planning over the occupancy representations.

A* on ``OccupancyGrid2D`` (4/8-connected) and ``VoxelGrid`` (6/26-connected, within caller-given bounds). The planner reads the
occupancy the agent already holds; it does not perceive, and it never invents free space: a cell is traversable only if its
state is one the caller allowed, and an unknown cell is *not* traversable unless ``allow_unknown`` says so.

What a result can say, and what it cannot:

* ``found`` — a path exists, and with a consistent heuristic (used here) it is a cheapest one on the grid.
* ``unreachable`` — the search exhausted every reachable cell, so no path exists *on this grid with these options*.
* ``budget_exhausted`` / ``deadline_exceeded`` / ``cancelled`` — the search stopped early; nothing is claimed about whether a
  path exists.
* ``start_blocked`` / ``goal_blocked`` — an endpoint itself is not traversable.

Ties between equal-cost nodes are broken by insertion order, so the same inputs always give the same path.
"""
from __future__ import annotations

__version__ = "1.0.0"

import time
import numpy as np # type: ignore

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product
from typing import Any, Callable

from .occupancy import OccupancyGrid2D, VoxelGrid
from ..utils.spatial_errors import SpatialOccupancyError, SpatialValidationError

_CHECK_EVERY = 512
MAX_INFLATION_CELLS = 32
MAX_VOXELS = 4_000_000


@dataclass(frozen=True, slots=True)
class PathPlan:
    status: str
    cells: tuple[tuple[int, ...], ...] = ()
    waypoints: tuple[tuple[float, ...], ...] = ()
    length: float | None = None
    expansions: int = 0
    connectivity: int = 8
    inflate_cells: int = 0

    @property
    def found(self) -> bool:
        return self.status == "found"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status, "found": self.found, "length": self.length, "expansions": self.expansions,
            "connectivity": self.connectivity, "inflate_cells": self.inflate_cells,
            "cells": [list(c) for c in self.cells], "waypoints": [list(w) for w in self.waypoints],
        }


def _offsets(dimension: int, connectivity: int) -> list[tuple[tuple[int, ...], float]]:
    allowed = {2: (4, 8), 3: (6, 18, 26)}[dimension]
    if connectivity not in allowed:
        raise SpatialValidationError("unsupported connectivity", context={"dimension": dimension, "connectivity": connectivity, "allowed": allowed})
    result = []
    for step in product((-1, 0, 1), repeat=dimension):
        nonzero = sum(1 for s in step if s)
        if nonzero == 0 or nonzero > {4: 1, 8: 2, 6: 1, 18: 2, 26: 3}[connectivity]:
            continue
        result.append((step, float(np.sqrt(nonzero))))
    return result


def _inflate(blocked: np.ndarray, radius: int) -> np.ndarray:
    if radius < 0 or radius > MAX_INFLATION_CELLS:
        raise SpatialValidationError("inflate_cells is out of range", context={"inflate_cells": radius, "maximum": MAX_INFLATION_CELLS})
    if radius == 0 or not blocked.any():
        return blocked
    result = blocked.copy()
    dimension = blocked.ndim
    for step in product(range(-radius, radius + 1), repeat=dimension):
        if not any(step) or sum(s * s for s in step) > radius * radius:
            continue
        source = tuple(slice(max(0, -s), blocked.shape[a] - max(0, s)) for a, s in enumerate(step))
        target = tuple(slice(max(0, s), blocked.shape[a] - max(0, -s)) for a, s in enumerate(step))
        result[target] |= blocked[source]
    return result


def _search(blocked: np.ndarray, start: tuple[int, ...], goal: tuple[int, ...], connectivity: int, resolution: float,
            max_expansions: int, deadline_seconds: float | None, should_cancel: Callable[[], bool] | None) -> tuple[str, list[tuple[int, ...]], int, float]:
    shape = blocked.shape
    dimension = len(shape)
    offsets = _offsets(dimension, connectivity)
    strides = [int(np.prod(shape[a + 1:], dtype=np.int64)) for a in range(dimension)]
    flat_blocked = blocked.ravel()

    def flat(cell: tuple[int, ...]) -> int:
        return sum(c * s for c, s in zip(cell, strides))

    goal_cell = goal
    diagonal_moves = connectivity > 2 * dimension

    def heuristic(cell: tuple[int, ...]) -> float:
        deltas = sorted((abs(c - g) for c, g in zip(cell, goal_cell)), reverse=True)
        if not diagonal_moves:
            return float(sum(deltas)) * resolution
        if dimension == 2:                                  # octile distance
            return (deltas[0] - deltas[1] + deltas[1] * 1.4142135623730951) * resolution
        if connectivity == 18:
            return float(np.sqrt(sum(d * d for d in deltas))) * resolution * 0.9999999
        return float(np.sqrt(sum(d * d for d in deltas))) * resolution * 0.9999999

    start_key, goal_key = flat(start), flat(goal)
    best = {start_key: 0.0}
    parent: dict[int, int] = {}
    cells: dict[int, tuple[int, ...]] = {start_key: start}
    counter = 0
    heap = [(heuristic(start), 0, start_key)]
    closed: set[int] = set()
    expansions = 0
    started = time.monotonic()
    while heap:
        _, _, key = heappop(heap)
        if key in closed:
            continue
        if key == goal_key:
            path = [cells[key]]
            while key in parent:
                key = parent[key]
                path.append(cells[key])
            path.reverse()
            return "found", path, expansions, best[goal_key]
        closed.add(key)
        expansions += 1
        if expansions % _CHECK_EVERY == 0:
            if should_cancel is not None and should_cancel():
                return "cancelled", [], expansions, 0.0
            if deadline_seconds is not None and time.monotonic() - started > deadline_seconds:
                return "deadline_exceeded", [], expansions, 0.0
        if expansions > max_expansions:
            return "budget_exhausted", [], expansions, 0.0
        cell = cells[key]
        cost_here = best[key]
        for step, factor in offsets:
            neighbour = tuple(c + s for c, s in zip(cell, step))
            if any(n < 0 or n >= m for n, m in zip(neighbour, shape)):
                continue
            nkey = flat(neighbour)
            if nkey in closed or flat_blocked[nkey]:
                continue
            if sum(1 for s in step if s) > 1:               # no cutting a corner or an edge between blocked cells
                cut = False
                for axis, s in enumerate(step):
                    if s and flat_blocked[flat(tuple(c + (s if a == axis else 0) for a, c in enumerate(cell)))]:
                        cut = True
                        break
                if cut:
                    continue
            cost = cost_here + factor * resolution
            if cost < best.get(nkey, np.inf):
                best[nkey] = cost
                parent[nkey] = key
                cells[nkey] = neighbour
                counter += 1
                heappush(heap, (cost + heuristic(neighbour), counter, nkey))
    return "unreachable", [], expansions, 0.0


def _simplify(cells: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Drop cells that lie on a straight run (lossless: the dropped cells are exactly the interpolation of their neighbours)."""
    if len(cells) <= 2:
        return cells
    kept = [cells[0]]
    for previous, current, following in zip(cells, cells[1:], cells[2:]):
        if tuple(c - p for c, p in zip(current, previous)) != tuple(f - c for f, c in zip(following, current)):
            kept.append(current)
    kept.append(cells[-1])
    return kept


def plan_grid_path_2d(grid: OccupancyGrid2D, start: Any, goal: Any, *, connectivity: int = 8, allow_unknown: bool = False,
                      allow_uncertain: bool = False, inflate_cells: int = 0, max_expansions: int = 500_000,
                      deadline_seconds: float | None = None, should_cancel: Callable[[], bool] | None = None) -> PathPlan:
    """A* between two world points on a 2D occupancy grid; waypoints are cell centres in the grid's frame."""
    start_cell, goal_cell = grid.world_to_grid(start), grid.world_to_grid(goal)
    probability = grid.probability_array()
    unknown = np.isnan(probability)
    with np.errstate(invalid="ignore"):
        occupied = probability >= grid.occupied_threshold
        free = probability <= grid.free_threshold
    uncertain = ~unknown & ~occupied & ~free
    blocked = occupied.copy()
    if not allow_unknown:
        blocked |= unknown
    if not allow_uncertain:
        blocked |= uncertain
    blocked = _inflate(blocked, inflate_cells)
    # (row, column) = (y, x)
    s, g = (start_cell[1], start_cell[0]), (goal_cell[1], goal_cell[0])
    if blocked[s]:
        return PathPlan("start_blocked", connectivity=connectivity, inflate_cells=inflate_cells)
    if blocked[g]:
        return PathPlan("goal_blocked", connectivity=connectivity, inflate_cells=inflate_cells)
    status, path, expansions, length = _search(blocked, s, g, connectivity, grid.resolution, max_expansions, deadline_seconds, should_cancel)
    if status != "found":
        return PathPlan(status, expansions=expansions, connectivity=connectivity, inflate_cells=inflate_cells)
    corners = _simplify(path)
    return PathPlan(
        "found", cells=tuple((c, r) for r, c in path),
        waypoints=tuple(tuple(float(v) for v in grid.grid_to_world(c, r)) for r, c in corners),
        length=float(length), expansions=expansions, connectivity=connectivity, inflate_cells=inflate_cells)


def plan_grid_path_3d(grid: VoxelGrid, start: Any, goal: Any, *, bounds_min: Any, bounds_max: Any, connectivity: int = 26,
                      allow_unknown: bool = False, allow_uncertain: bool = False, inflate_cells: int = 0,
                      max_expansions: int = 500_000, deadline_seconds: float | None = None,
                      should_cancel: Callable[[], bool] | None = None) -> PathPlan:
    """A* between two world points inside the box ``bounds_min .. bounds_max`` of a sparse voxel grid."""
    low, high = grid.world_to_voxel(bounds_min), grid.world_to_voxel(bounds_max)
    if any(h < l for l, h in zip(low, high)):
        raise SpatialValidationError("bounds_max must not be below bounds_min")
    shape = tuple(h - l + 1 for l, h in zip(low, high))
    if int(np.prod(shape, dtype=np.int64)) > MAX_VOXELS:
        raise SpatialValidationError("planning box has too many voxels", context={"voxels": int(np.prod(shape, dtype=np.int64)), "maximum": MAX_VOXELS})
    start_voxel, goal_voxel = grid.world_to_voxel(start), grid.world_to_voxel(goal)
    for name, voxel in (("start", start_voxel), ("goal", goal_voxel)):
        if any(v < l or v > h for v, l, h in zip(voxel, low, high)):
            raise SpatialOccupancyError(f"{name} lies outside the planning bounds", context={name: list(voxel)})
    blocked = np.zeros(shape, dtype=bool) if allow_unknown else np.ones(shape, dtype=bool)
    for index, log_odds in grid._log_odds.items():          # noqa: SLF001 - same package; one pass over the sparse map
        local = tuple(i - l for i, l in zip(index, low))
        if any(v < 0 or v >= m for v, m in zip(local, shape)):
            continue
        state = grid.state(index).value
        blocked[local] = state == "occupied" or (state == "uncertain" and not allow_uncertain) or (state == "unknown" and not allow_unknown)
    blocked = _inflate(blocked, inflate_cells)
    s = tuple(v - l for v, l in zip(start_voxel, low))
    g = tuple(v - l for v, l in zip(goal_voxel, low))
    if blocked[s]:
        return PathPlan("start_blocked", connectivity=connectivity, inflate_cells=inflate_cells)
    if blocked[g]:
        return PathPlan("goal_blocked", connectivity=connectivity, inflate_cells=inflate_cells)
    status, path, expansions, length = _search(blocked, s, g, connectivity, grid.resolution, max_expansions, deadline_seconds, should_cancel)
    if status != "found":
        return PathPlan(status, expansions=expansions, connectivity=connectivity, inflate_cells=inflate_cells)
    world = lambda cell: tuple(int(c + l) for c, l in zip(cell, low))
    corners = _simplify(path)
    return PathPlan(
        "found", cells=tuple(world(c) for c in path),
        waypoints=tuple(tuple(float(v) for v in grid.voxel_to_world(world(c))) for c in corners),
        length=float(length), expansions=expansions, connectivity=connectivity, inflate_cells=inflate_cells)


__all__ = ["PathPlan", "plan_grid_path_2d", "plan_grid_path_3d", "MAX_INFLATION_CELLS", "MAX_VOXELS"]

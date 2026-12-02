"""Shadow Sovereignty's connection to the real SLAI Spatial Agent (``src/agents/spatial_agent.py``), built through SLAI's own ``AgentFactory``.

There is no second implementation behind it: when the agent cannot be loaded every operation that needs it raises ``DependencyMissing`` carrying the real
import error, and the application does not start (``--check`` says why). What the agent is used for:

* **Drawn geometry.** Every river, lake, city, town and tribal territory is checked by ``validate_polygon`` (duplicate and degenerate edges, zero area,
  self-intersections). An open path (river) is checked with the agent's own segment-intersection test on the segment pairs whose boxes overlap.
* **Selection analysis.** Territories are entities in the agent's index: a centre on the unit sphere and the axis-aligned box around their cells. The agent
  answers which boxes touch, overlap or contain one another, how far apart two territories are and whether their boxes collide. A box is conservative, so
  every answer says that it is about boxes; whether two territories really share a border is read from the cell raster and given separately.
* **Nearby territories**: ``within_radius`` around a territory's centre.

The index follows the world: only territories whose cells changed since the last query are re-sent.
"""
from __future__ import annotations

import importlib
import math
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from ..tools.agents import AgentHub, AgentSpec
from ..tools.errors import BadRequest, DependencyMissing
from . import geometry as G
from .world import TERRITORY, World

SPEC = AgentSpec("spatial", "Spatial Agent", "spatial_agent", "SpatialAgent",
                 "Validates drawn geometry and answers distance, contact and overlap questions about territories")
HUB = AgentHub([SPEC])
RELATIONS = ("touches", "overlaps", "contains", "inside", "intersects")
NOTE = ("The SLAI Spatial Agent compares axis-aligned boxes around each territory on the unit sphere, so for scattered or curved territories the boxes can "
        "touch or overlap where the land does not. Shared borders are read from the map cells and listed separately.")
MAX_ANALYSED = 40


def _build(module: Any) -> Any:
    """Create the agent the way every SLAI application does: ``AgentFactory().create(name, shared_memory=...)``."""
    from src.agents.agent_factory import AgentFactory                       # imported here so a broken factory is reported as the agent's reason
    return AgentFactory().create("spatial", shared_memory=HUB.shared_memory())


HUB.register_factory("spatial", _build)


def chord(degrees: float) -> float:
    return 2.0 * math.sin(math.radians(degrees) / 2.0)


def angle(chord_length: float) -> float:
    return math.degrees(2.0 * math.asin(min(1.0, max(0.0, chord_length / 2.0))))


class SpatialBridge:
    def __init__(self, hub: AgentHub = HUB) -> None:
        self.hub = hub
        self._lock = threading.RLock()
        self._indexed: set[int] = set()
        self._world: int | None = None

    # ------------------------------------------------------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        ok = self.hub.available("spatial")
        out: dict[str, Any] = {"available": ok, "label": SPEC.label, "purpose": SPEC.purpose}
        if ok:
            out["operations"] = list(self.hub.require("spatial").capabilities().get("operations", []))
        else:
            out["reason"] = self.hub.reason("spatial")
        return out

    def task(self, payload: Mapping[str, Any]) -> Any:
        return self.hub.call("spatial", payload)

    # ------------------------------------------------------------------------------------------------------------------ drawn geometry
    def validate(self, kind: str, points: Sequence[Sequence[float]]) -> dict[str, Any]:
        """The agent's verdict on a drawn outline (``points`` already unwrapped across the date line). Raises BadRequest with its findings."""
        self.hub.require("spatial")
        if kind != "river":
            result = self.task({"operation": "validate_polygon", "vertices": [[float(x), float(y)] for x, y in points]})
            findings = list(result.get("findings", []))
        else:
            findings = self._open_path_findings(points)
            result = {"valid": not findings, "findings": findings}
        if findings:
            raise BadRequest(self.describe(findings), details={"agent": SPEC.label, "findings": findings[:20]},
                             hint="Redraw the shape so its edges do not cross, and keep every corner distinct.")
        return result

    @staticmethod
    def describe(findings: Sequence[Mapping[str, Any]]) -> str:
        kinds = {f["kind"] for f in findings}
        parts = []
        if "self_intersection" in kinds:
            first = next(f for f in findings if f["kind"] == "self_intersection")
            parts.append(f"The outline crosses itself ({sum(f['kind'] == 'self_intersection' for f in findings)} crossing(s), first between edges "
                         f"{first['edges'][0] + 1} and {first['edges'][1] + 1}).")
        if "degenerate_edge" in kinds:
            parts.append("Two neighbouring corners coincide.")
        if "zero_signed_area" in kinds:
            parts.append("The outline encloses no area.")
        return "The Spatial Agent rejected the shape: " + " ".join(parts or ["it is not a valid outline."])

    def _open_path_findings(self, points: Sequence[Sequence[float]]) -> list[dict[str, Any]]:
        """Self-crossing of an open path: candidate segment pairs by box overlap, each decided by SLAI's own ``segment_intersection_2d``."""
        self.hub.require("spatial")
        try:
            geo = importlib.import_module("src.agents.spatial.world.geometry")
        except Exception as exc:       # a broken dependency of SLAI raises more than ImportError (the real reason is passed on, never swallowed)
            raise DependencyMissing("The Spatial Agent's geometry module could not be imported.", details={"reason": f"{type(exc).__name__}: {exc}"}) from exc
        p = np.asarray(points, dtype=float)
        a, b = p[:-1], p[1:]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        n = len(a)
        findings: list[dict[str, Any]] = []
        for i in range(n - 2):
            j = np.arange(i + 2, n)
            near = j[np.all((lo[i] <= hi[j]) & (hi[i] >= lo[j]), axis=1)]
            for k in near.tolist():
                if geo.segment_intersection_2d(geo.Segment(a[i], b[i]), geo.Segment(a[k], b[k])):
                    findings.append({"kind": "self_intersection", "edges": [i, k]})
        return findings

    # ------------------------------------------------------------------------------------------------------------------ the territory index
    def sync(self, world: World) -> set[int]:
        """Bring the agent's entity index up to date with the world; returns the ids that are indexed."""
        self.hub.require("spatial")
        with self._lock:
            if self._world != id(world):                                   # a different world (restore, tests): start the index again
                for gone in list(self._indexed):
                    self.task({"operation": "remove_entity", "entity_id": f"t{gone}"})
                self._indexed, self._world = set(), id(world)
                world.touched = set(world.features)
            touched = world.take_touched()
            counts = world.counts()
            wanted = {i for i in touched if i in world.features and world.features[i]["type"] in TERRITORY and world.is_active(world.features[i], counts)}
            gone = {i for i in touched if i in self._indexed and i not in wanted and not (i in world.features and world.is_active(world.features[i], counts))}
            for i in gone:
                self.task({"operation": "remove_entity", "entity_id": f"t{i}"})
                self._indexed.discard(i)
            if wanted:
                for i, s in world.stats(sorted(wanted)).items():
                    lo, hi = s["box"]
                    self.task({"operation": "upsert_entity", "entity": {
                        "entity_id": f"t{i}", "position": s["vector"], "bounds": {"minimum": lo, "maximum": hi},
                        "geometry": {"type": "aabb", "minimum": lo, "maximum": hi}, "metadata": {"type": world.features[i]["type"]}}})
                    self._indexed.add(i)
            return set(self._indexed)

    @staticmethod
    def _eid(i: int) -> str:
        return f"t{i}"

    @staticmethod
    def _id(entity: str) -> int:
        return int(entity[1:])

    # ------------------------------------------------------------------------------------------------------------------ questions
    def analyse(self, world: World, ids: Sequence[int]) -> dict[str, Any]:
        """For a selection: the agent's pairwise answers on the boxes, and the exact adjacency from the map."""
        fs = world.territories(ids, minimum=1)
        ids = [f["id"] for f in fs]
        if len(ids) > MAX_ANALYSED:
            raise BadRequest(f"Select at most {MAX_ANALYSED} territories to analyse.")
        self.sync(world)
        stats = world.stats(ids)
        edges = G.adjacency(world.owners, ids, world.w, world.h)
        pairs = []
        for k, a in enumerate(ids):
            for b in ids[k + 1:]:
                distance = self.task({"operation": "distance", "source": self._eid(a), "target": self._eid(b)})
                collision = self.task({"operation": "collision", "source": self._eid(a), "target": self._eid(b)})
                relations = self.task({"operation": "relation", "relation": "all", "source": self._eid(a), "target": self._eid(b)})["relationships"]
                pairs.append({"a": a, "b": b, "centreAngle": round(angle(float(distance["distance"])), 3), "boxGapAngle": round(angle(float(collision["distance"])), 3),
                              "boxesCollide": bool(collision["collides"]), "borderShared": b in edges.get(a, set()),
                              "relations": sorted(str(r["relation"].value if hasattr(r["relation"], "value") else r["relation"]) for r in relations if r["value"] is True)})
        parts = {i: len(world.parts(i)) for i in ids}
        rows = [{"id": i, "name": world.name(i), "cells": stats[i]["cells"], "area": stats[i]["area"], "centroid": stats[i]["centroid"], "parts": parts[i],
                 "landmasses": len(world.continents_of(i))} for i in ids]
        return {"agent": SPEC.label, "revision": world.revision, "territories": rows, "pairs": pairs, "connected": G.connected(edges) if len(ids) > 1 else True,
                "basis": "boxes on the unit sphere (angles in degrees)", "note": NOTE}

    def nearby(self, world: World, fid: int, radius_degrees: float) -> dict[str, Any]:
        (f,) = world.territories([fid])
        if isinstance(radius_degrees, bool) or not isinstance(radius_degrees, (int, float)) or not 0 < radius_degrees <= 180:
            raise BadRequest("The radius is between 0 and 180 degrees.")
        self.sync(world)
        centre = self.task({"operation": "get_entity", "entity_id": self._eid(f["id"])})["entity"]["position"]
        result = self.task({"operation": "within_radius", "point": centre, "radius": chord(float(radius_degrees))})
        rows = []
        for entity, d in zip(result["entity_ids"], result["distances"]):
            other = self._id(entity)
            if other != f["id"] and other in world.features:
                rows.append({"id": other, "name": world.name(other), "type": world.features[other]["type"], "angle": round(angle(float(d)), 3)})
        return {"agent": SPEC.label, "id": f["id"], "name": world.name(f["id"]), "radius": radius_degrees, "revision": world.revision,
                "territories": sorted(rows, key=lambda r: r["angle"])[:200], "basis": "centre of the territory to the box of each other territory", "note": NOTE}

    def connected(self, world: World, fid: int) -> dict[str, Any]:
        """Territories whose boxes touch, overlap, contain or lie inside the box of ``fid`` (agent), and those that share a border cell with it (the map)."""
        (f,) = world.territories([fid])
        self.sync(world)
        found: dict[int, list[str]] = {}
        for relation in RELATIONS:
            result = self.task({"operation": "relation_query", "entity": self._eid(f["id"]), "relation": relation})
            for entity in result["entity_ids"]:
                other = self._id(entity)
                if other != f["id"]:
                    found.setdefault(other, []).append(relation)
        owners, w, h = world.owners, world.w, world.h
        grid = owners.reshape(h, w)
        mask = grid == f["id"]
        ring = np.zeros_like(mask)
        ring[:, 1:] |= mask[:, :-1]
        ring[:, :-1] |= mask[:, 1:]
        ring[1:, :] |= mask[:-1, :]
        ring[:-1, :] |= mask[1:, :]
        ring[:, 0] |= mask[:, -1]
        ring[:, -1] |= mask[:, 0]
        neighbours = sorted(int(i) for i in np.unique(grid[ring & ~mask]) if int(i) in world.features and world.features[int(i)]["type"] in TERRITORY)
        return {"agent": SPEC.label, "id": f["id"], "name": world.name(f["id"]), "revision": world.revision,
                "boxes": [{"id": o, "name": world.name(o), "relations": sorted(r)} for o, r in sorted(found.items()) if o in world.features],
                "borders": [{"id": o, "name": world.name(o)} for o in neighbours], "basis": "boxes on the unit sphere", "note": NOTE}


BRIDGE = SpatialBridge()

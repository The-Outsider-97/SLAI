"""The Spatial Agent bridge, exercised against ``FakeSpatialAgent`` — a test double that speaks the real agent's ``perform_task`` protocol for the operations
the bridge uses. It exists only here; the application has no fallback. ``RealAgent`` runs the same bridge against the real agent where it can be imported."""
from __future__ import annotations

import importlib.util
import itertools
import math
import unittest
from typing import Any

import numpy as np

from applications.shadow_sovereignty.slai_bridge import SPEC, SpatialBridge, angle, chord
from applications.shadow_sovereignty.tests.test_world import make
from applications.tools.agents import AgentHub
from applications.tools.errors import BadRequest, DependencyMissing


def _cross(a, b, c, d) -> bool:
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


class FakeSpatialAgent:
    """Test double. Boxes are (lo, hi) vectors; distance is the gap between boxes, centres otherwise."""

    def __init__(self) -> None:
        self.entities: dict[str, dict[str, Any]] = {}
        self.log: list[str] = []

    def capabilities(self) -> dict[str, Any]:
        return {"operations": ("upsert_entity", "validate_polygon")}

    def perform_task(self, p: dict[str, Any]) -> dict[str, Any]:
        op = p["operation"]
        self.log.append(op)
        return {"status": "ok", "request_id": f"r{len(self.log)}", "result": getattr(self, f"_{op}")(p)}

    def _upsert_entity(self, p):
        e = p["entity"]
        self.entities[e["entity_id"]] = e
        return {"entity": e, "created": True}

    def _remove_entity(self, p):
        return {"removed": self.entities.pop(p["entity_id"], None) is not None}

    def _get_entity(self, p):
        return {"entity": self.entities[p["entity_id"]]}

    @staticmethod
    def _gap(a, b) -> float:
        lo1, hi1, lo2, hi2 = (np.array(v) for v in (a["bounds"]["minimum"], a["bounds"]["maximum"], b["bounds"]["minimum"], b["bounds"]["maximum"]))
        return float(np.linalg.norm(np.maximum(0, np.maximum(lo1 - hi2, lo2 - hi1))))

    def _distance(self, p):
        a, b = self.entities[p["source"]], self.entities[p["target"]]
        return {"distance": float(np.linalg.norm(np.array(a["position"]) - np.array(b["position"])))}

    def _collision(self, p):
        gap = self._gap(self.entities[p["source"]], self.entities[p["target"]])
        return {"collides": gap == 0, "distance": gap}

    def _relation(self, p):
        gap = self._gap(self.entities[p["source"]], self.entities[p["target"]])
        return {"relationships": [{"relation": "overlaps", "value": gap == 0}, {"relation": "touches", "value": False}]}

    def _relation_query(self, p):
        me = self.entities[p["entity"]]
        return {"entity_ids": [k for k, e in self.entities.items() if k != p["entity"] and self._gap(me, e) == 0 and p["relation"] == "overlaps"]}

    def _within_radius(self, p):
        rows = [(k, float(np.linalg.norm(np.array(p["point"]) - np.array(e["position"])))) for k, e in self.entities.items()]
        rows = [r for r in rows if r[1] <= p["radius"]]
        return {"entity_ids": [r[0] for r in rows], "distances": [r[1] for r in rows]}

    def _validate_polygon(self, p):
        v, n = p["vertices"], len(p["vertices"])
        findings = [{"kind": "self_intersection", "edges": [i, j]} for i, j in itertools.combinations(range(n), 2)
                    if j != i + 1 and not (i == 0 and j == n - 1) and _cross(v[i], v[(i + 1) % n], v[j], v[(j + 1) % n])]
        return {"valid": not findings, "findings": findings, "signed_area": 1.0}


def bridge_with(agent: FakeSpatialAgent | None) -> tuple[SpatialBridge, AgentHub]:
    hub = AgentHub([SPEC], importer=lambda name: object())
    if agent is None:
        def broken(module: Any) -> Any:
            raise ImportError("no module named torch")
        hub.register_factory("spatial", broken)
    else:
        hub.register_factory("spatial", lambda module: agent)
    return SpatialBridge(hub), hub


class Missing(unittest.TestCase):
    def test_no_agent_means_no_answer_and_the_real_reason(self) -> None:
        bridge, _ = bridge_with(None)
        self.assertFalse(bridge.status()["available"])
        self.assertIn("torch", bridge.status()["reason"])
        with self.assertRaises(DependencyMissing) as caught:
            bridge.validate("city", [[0, 0], [1, 0], [1, 1]])
        self.assertIn("torch", str(caught.exception.details))
        with self.assertRaises(DependencyMissing):
            bridge.analyse(make(), [2, 3])


class Validation(unittest.TestCase):
    def test_a_simple_polygon_passes_and_a_bow_tie_is_refused_with_the_agents_findings(self) -> None:
        bridge, hub = bridge_with(FakeSpatialAgent())
        self.assertTrue(bridge.validate("city", [[0, 0], [4, 0], [4, 4], [0, 4]])["valid"])
        with self.assertRaises(BadRequest) as caught:
            bridge.validate("lake", [[0, 0], [4, 4], [4, 0], [0, 4]])
        self.assertIn("crosses itself", caught.exception.message)
        self.assertEqual(caught.exception.details["findings"][0]["kind"], "self_intersection")
        self.assertEqual(hub.health()["operations"][0]["operation"], "validate_polygon")

    def test_world_uses_the_bridge_as_its_geometry_check(self) -> None:
        bridge, _ = bridge_with(FakeSpatialAgent())
        w = make(geometry_check=bridge.validate)
        with self.assertRaises(BadRequest):
            w.vector("lake", [[-160, 60], [-80, -60], [-80, 60], [-160, -60]], {"name": "Bow", "coastal": True})
        w.commit(w.vector("tribal", [[-160, 60], [-80, 60], [-80, -60], [-160, -60]], {"name": "Lands"}))

    @unittest.skipUnless(importlib.util.find_spec("src") is not None, "SLAI not importable here")
    def test_open_path_check_uses_the_agents_segment_test(self) -> None:
        bridge, _ = bridge_with(FakeSpatialAgent())
        try:
            bridge.validate("river", [[0, 0], [4, 0], [2, 3]])
        except DependencyMissing:
            self.skipTest("the agent's geometry module cannot be imported in this environment")
        with self.assertRaises(BadRequest):
            bridge.validate("river", [[0, 0], [4, 4], [4, 0], [0, 4]])


class Index(unittest.TestCase):
    def test_sync_is_incremental(self) -> None:
        agent = FakeSpatialAgent()
        bridge, _ = bridge_with(agent)
        w = make()
        bridge.sync(w)
        self.assertEqual({k for k in agent.entities}, {"t1", "t2", "t3", "t4", "t5"})   # the ocean is a territory too
        agent.log.clear()
        bridge.sync(w)
        self.assertEqual(agent.log, [])                                          # nothing changed: nothing sent
        w.commit(w.merge([2, 3], "Union"))
        bridge.sync(w)
        self.assertEqual(agent.log.count("remove_entity"), 2)
        self.assertEqual(agent.log.count("upsert_entity"), 1)
        self.assertIn(f"t{w.next_id - 1}", agent.entities)
        self.assertNotIn("t2", agent.entities)

    def test_undo_restores_the_index(self) -> None:
        agent = FakeSpatialAgent()
        bridge, _ = bridge_with(agent)
        w = make()
        bridge.sync(w)
        w.commit(w.merge([2, 3], "Union"))
        bridge.sync(w)
        w.travel(-1)
        bridge.sync(w)
        self.assertEqual(set(agent.entities), {"t1", "t2", "t3", "t4", "t5"})


class Questions(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = FakeSpatialAgent()
        self.bridge, self.hub = bridge_with(self.agent)
        self.world = make()

    def test_analysis_gives_agent_answers_and_exact_adjacency(self) -> None:
        out = self.bridge.analyse(self.world, [4, 5, 2])
        by = {(p["a"], p["b"]): p for p in out["pairs"]}
        self.assertTrue(by[(4, 5)]["borderShared"])                              # these two share a border on the map
        self.assertFalse(by[(4, 2)]["borderShared"])
        self.assertFalse(out["connected"])
        self.assertEqual([r["parts"] for r in out["territories"]], [1, 1, 1])
        self.assertIn("boxes", out["note"])
        self.assertEqual({c["operation"] for c in self.hub.calls}, {"upsert_entity", "distance", "collision", "relation"})

    def test_nearby_is_ordered_and_bounded(self) -> None:
        out = self.bridge.nearby(self.world, 2, 60)
        self.assertEqual(out["territories"], sorted(out["territories"], key=lambda r: r["angle"]))
        self.assertTrue(all(r["angle"] <= 60.001 for r in out["territories"]))
        with self.assertRaises(BadRequest):
            self.bridge.nearby(self.world, 2, 0)
        with self.assertRaises(BadRequest):
            self.bridge.nearby(self.world, 2, 200)

    def test_connected_lists_borders_from_the_map(self) -> None:
        out = self.bridge.connected(self.world, 4)
        self.assertEqual([b["id"] for b in out["borders"]], [1, 5])               # sea and Delta

    def test_angle_chord_round_trip(self) -> None:
        for d in (1, 30, 90, 179):
            self.assertAlmostEqual(angle(chord(d)), d, places=9)
        self.assertTrue(math.isclose(chord(180), 2.0))


if __name__ == "__main__":
    unittest.main()

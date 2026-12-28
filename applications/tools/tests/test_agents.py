"""Tests for the shared agent hub: lazy loading, honest reasons, recorded calls, and the agent's own refusals."""
from __future__ import annotations

import types
import unittest

from applications.tools.agents import AgentHub, AgentSpec
from applications.tools.errors import BadRequest, DependencyMissing

SPEC = AgentSpec("spatial", "Spatial Agent", "spatial_agent", "SpatialAgent", "geometry")
BROKEN = AgentSpec("broken", "Broken Agent", "broken_agent", "BrokenAgent")


class AgentFault(Exception):
    __module__ = "src.agents.fake"           # how the hub recognises an agent's own refusal


class Memory:
    pass


class Good:
    def __init__(self, memory, factory=None) -> None:
        self.memory, self.seen = memory, []

    def perform_task(self, payload):
        self.seen.append(payload)
        if payload.get("operation") == "refuse":
            raise AgentFault("not allowed")
        if payload.get("operation") == "crash":
            raise RuntimeError("server fault")
        if payload.get("operation") == "disabled":
            return {"status": "disabled", "result": None}
        return {"status": "ok", "request_id": "r1", "result": {"echo": payload.get("operation")}}


def importer(name: str):
    if name == "src.agents.collaborative.shared_memory":
        return types.SimpleNamespace(SharedMemory=Memory)
    if name == "src.agents.spatial_agent":
        return types.SimpleNamespace(SpatialAgent=Good)
    raise ImportError(f"No module named {name!r}")


class HubTests(unittest.TestCase):
    def hub(self) -> AgentHub:
        return AgentHub([SPEC, BROKEN], importer=importer)

    def test_hub(self) -> None:
        with self.subTest("loads once with shared memory"):
            hub = self.hub()
            a, b = hub.load("spatial"), hub.load("spatial")
            self.assertIs(a, b)
            self.assertIsInstance(a.memory, Memory)
            self.assertTrue(hub.available("spatial"))
        with self.subTest("missing agent reports its real reason and is never replaced"):
            hub = self.hub()
            self.assertFalse(hub.available("broken"))
            self.assertIn("ImportError", hub.reason("broken") or "")
            with self.assertRaises(DependencyMissing) as caught:
                hub.require("broken")
            self.assertIn("Broken Agent", caught.exception.message)
            self.assertIn("ImportError", caught.exception.details["reason"])
            with self.assertRaises(DependencyMissing):
                hub.call("broken", {"operation": "anything"})
        with self.subTest("factory builds the agent with its own configuration"):
            hub = self.hub()
            hub.register_factory("spatial", lambda module: module.SpatialAgent(Memory(), None))
            self.assertIsInstance(hub.load("spatial"), Good)
        with self.subTest("call returns the result and records it"):
            hub = self.hub()
            self.assertEqual(hub.call("spatial", {"operation": "bounds"}), {"echo": "bounds"})
            row = hub.calls[-1]
            self.assertEqual((row["agent"], row["operation"], row["ok"], row["request_id"]), ("Spatial Agent", "bounds", True, "r1"))
            self.assertIn("ms", row)
        with self.subTest("the agents refusal is a bad request not a fault"):
            hub = self.hub()
            with self.assertRaises(BadRequest) as caught:
                hub.call("spatial", {"operation": "refuse"})
            self.assertEqual(caught.exception.details["error"], "AgentFault")
            self.assertFalse(hub.calls[-1]["ok"])
        with self.subTest("a real fault is not disguised"):
            with self.assertRaises(RuntimeError):
                self.hub().call("spatial", {"operation": "crash"})
        with self.subTest("a non ok answer is refused"):
            with self.assertRaises(BadRequest):
                self.hub().call("spatial", {"operation": "disabled"})
        with self.subTest("health and status"):
            hub = self.hub()
            for _ in range(3):
                hub.call("spatial", {"operation": "bounds"})
            health = hub.health()
            self.assertEqual(health["calls"], 3)
            self.assertEqual(health["operations"][0]["calls"], 3)
            self.assertEqual(health["operations"][0]["failures"], 0)
            status = {row["key"]: row for row in hub.status()}
            self.assertTrue(status["spatial"]["available"])
            self.assertFalse(status["broken"]["available"])
            self.assertIn("reason", status["broken"])

    def test_probe_reports_what_the_import_did_and_builds_nothing(self) -> None:
        built = []

        class Counting(Good):
            def __init__(self, memory, factory=None) -> None:
                built.append(1)
                super().__init__(memory, factory)

        def counting_importer(name: str):
            if name == "src.agents.spatial_agent":
                return types.SimpleNamespace(SpatialAgent=Counting)
            return importer(name)

        hub = AgentHub([SPEC, BROKEN], importer=counting_importer)
        self.assertEqual(hub.probe("spatial"), {"importable": True, "error": None})
        self.assertEqual(built, [])                                   # the module was imported, the agent was not constructed
        bad = hub.probe("broken")
        self.assertFalse(bad["importable"])
        self.assertIn("ImportError", bad["error"])
        self.assertEqual(hub.probe("broken"), bad)                    # observed once, then remembered

    def test_timed_records_one_call_with_its_outcome(self) -> None:
        hub = self.hub()
        with hub.timed("Optimization Agent", "optimize") as call:
            call["request_id"] = "run-7"
        row = hub.calls[-1]
        self.assertEqual((row["agent"], row["operation"], row["request_id"], row["ok"]), ("Optimization Agent", "optimize", "run-7", True))
        self.assertIn("ms", row)
        with self.assertRaises(RuntimeError):
            with hub.timed("Optimization Agent", "optimize"):
                raise RuntimeError("solver fault")
        self.assertFalse(hub.calls[-1]["ok"])                         # the failure is recorded and still propagates
        with hub.timed("Optimization Agent", "optimize") as call:
            call["ok"] = False                                        # a refusal the caller turns into its own error
        self.assertFalse(hub.calls[-1]["ok"])
        self.assertEqual(len(hub.calls), 3)

    def test_hub_2(self) -> None:
        with self.subTest("health counts the timed calls"):
            hub = self.hub()
            hub.record("Spatial Agent", "bounds", None, 2.0)
            hub.record("Spatial Agent", "bounds", None)                   # recorded without a time
            row = hub.health()["operations"][0]
            self.assertEqual((row["calls"], row["timed"]), (2, 1))
        with self.subTest("the call log is bounded"):
            hub = self.hub()
            for _ in range(250):
                hub.record("Spatial Agent", "bounds", None, 1.0)
            self.assertEqual(len(hub.calls), 200)


if __name__ == "__main__":
    unittest.main()

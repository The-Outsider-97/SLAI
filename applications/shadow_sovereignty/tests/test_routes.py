"""The HTTP API end to end: a real ``LocalServer`` on a loopback port, a small synthetic atlas and ``FakeSpatialAgent`` standing in for the agent (see
test_bridge). Everything between the socket and the world is the production code."""
from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from applications.shadow_sovereignty.app import Settings, build_server
from applications.shadow_sovereignty.atlas import Atlas
from applications.shadow_sovereignty.tests.test_bridge import FakeSpatialAgent, bridge_with
from applications.shadow_sovereignty.tests.test_world import GRID, H, LANDMASS, W

TOKEN = "t" * 40


def small_atlas() -> Atlas:
    feats = [{"id": 1, "key": "ocean-1", "type": "ocean", "originalName": "Sea"}]
    names = {2: "Alpha", 3: "Beta", 4: "Gamma", 5: "Delta"}
    feats += [{"id": i, "key": f"region-{i}", "type": "region", "originalName": n} for i, n in names.items()]
    feats += [{"id": 6, "key": "island-6", "type": "island", "originalName": "Isle A", "anchor": [0.1, 0.2], "pixels": 4},
              {"id": 7, "key": "island-7", "type": "island", "originalName": "Isle B", "anchor": [0.3, 0.2], "pixels": 4},
              {"id": 8, "key": "continent-8", "type": "continent", "originalName": "Mainland", "anchor": [0.6, 0.2], "pixels": 8}]
    grid = np.array(GRID, dtype=np.uint32).ravel()
    lm = np.array(LANDMASS, dtype=np.uint32).ravel()
    lm = np.where(lm == 1, 6, np.where(lm == 2, 7, np.where(lm == 3, 8, 0))).astype(np.uint32)
    return Atlas("synthetic", W, H, {"features": feats, "dataset": "synthetic", "width": W, "height": H}, [], grid, np.where(lm == 8, 0, lm), np.where(lm == 8, 8, 0).astype(np.uint32), 1)


class Client:
    def __init__(self, port: int) -> None:
        self.port, self.cookie = port, None

    def call(self, method: str, path: str, body: Any = None, *, marker: bool = True, raw: bool = False) -> tuple[int, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if self.cookie:
            headers["Cookie"] = self.cookie
        if marker:
            headers["X-SLAI-shadow_sovereignty"] = "1"
        data = json.dumps(body).encode() if body is not None else None
        if data:
            headers["Content-Type"] = "application/json"
        conn.request(method, path, data, headers)
        resp = conn.getresponse()
        payload = resp.read()
        if resp.status == 302:
            self.cookie = resp.getheader("Set-Cookie", "").split(";")[0]
        conn.close()
        if raw:
            return resp.status, payload
        try:
            return resp.status, json.loads(payload)
        except ValueError:
            return resp.status, payload

    def data(self, method: str, path: str, body: Any = None) -> Any:
        status, out = self.call(method, path, body)
        assert status < 300 and out["ok"], (status, out)
        return out["data"]


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.agent = FakeSpatialAgent()
        bridge, _ = bridge_with(cls.agent)
        settings = Settings(port=0, max_request_bytes=8 * 1024 * 1024, undo_depth=50, max_polygon_vertices=50, proposals_kept=4, backups_kept=2, backup_every_commits=0,
                            data_dir=base / "data", map_dir=base / "map", config_path=base / "none.yaml")
        client_dir = base / "dist"
        client_dir.mkdir()
        (client_dir / "index.html").write_text("<!doctype html><title>x</title>")
        cls.server, cls.app = build_server(settings, TOKEN, root=None, client_dir=client_dir, bridge=bridge, atlas=small_atlas())
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()
        cls.c = Client(cls.server.port)
        status, _ = cls.c.call("GET", f"/?token={TOKEN}")
        assert status == 302

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.app.close()
        cls.tmp.cleanup()

    def setUp(self) -> None:                                                   # every test starts from the original world
        with self.app.lock:
            while self.app.world.cursor > 0:
                self.app.world.travel(-1)
            self.app.world.history.clear()
            self.app.world.cursor = 0
            self.app.proposals.clear()

    # ------------------------------------------------------------------------------------------------------------------ reading
    def test_requires_the_token_and_the_marker(self) -> None:
        anon = Client(self.server.port)
        self.assertEqual(anon.call("GET", "/api/bootstrap")[0], 401)
        self.assertEqual(self.c.call("POST", "/api/history/undo", {}, marker=False)[0], 401)

    def test_bootstrap_world_and_rasters(self) -> None:
        boot = self.c.data("GET", "/api/bootstrap")
        self.assertTrue(boot["agent"]["available"])
        self.assertIn("merge", boot["operations"])
        world = self.c.data("GET", "/api/world")
        self.assertEqual((world["width"], world["height"]), (W, H))
        self.assertEqual({f["id"] for f in world["features"]}, {1, 2, 3, 4, 5})
        self.assertEqual(world["stats"]["2"]["cells"], 4)
        status, raw = self.c.call("GET", "/api/world/owners", raw=True)
        pairs = np.frombuffer(raw, dtype="<u4").reshape(-1, 2)
        self.assertEqual(np.repeat(pairs[:, 1], pairs[:, 0]).tolist(), np.array(GRID).ravel().tolist())
        lm = self.c.data("GET", "/api/atlas/landmasses")
        self.assertEqual({r["id"]: r["cells"] for r in lm}, {6: 4, 7: 4, 8: 8})

    def test_parts_and_selection(self) -> None:
        out = self.c.data("POST", "/api/select", {"points": [[-170, 80], [0, 80], [170, 80], [170, -80], [0, -80], [-170, -80]]})
        self.assertEqual({t["id"] for t in out["territories"]}, {1, 2, 3, 4, 5})
        self.assertEqual({m["id"] for m in out["landmasses"]}, {6, 7, 8})
        self.assertEqual(self.c.data("GET", "/api/feature/2/parts")["parts"][0]["cells"], 4)

    # ------------------------------------------------------------------------------------------------------------------ editing
    def test_merge_islands_preview_commit_undo_redo(self) -> None:
        revision = self.c.data("GET", "/api/world")["revision"]
        preview = self.c.data("POST", "/api/ops/merge", {"ids": [2, 3], "name": "Archipelago"})
        self.assertFalse(preview["info"]["contiguous"])
        self.assertEqual(self.c.data("GET", "/api/world")["revision"], revision)  # a preview changes nothing
        done = self.c.data("POST", "/api/commit", {"token": preview["token"]})
        self.assertTrue(done["committed"])
        target = done["info"]["target"]
        world = self.c.data("GET", "/api/world")
        self.assertEqual(world["stats"][str(target)]["cells"], 8)
        self.assertTrue(world["canUndo"] and not world["canRedo"])
        undone = self.c.data("POST", "/api/history/undo", {})
        self.assertIn(str(target), undone["records"])
        self.assertIsNone(undone["records"][str(target)])
        self.assertTrue(undone["world"]["canRedo"])
        self.c.data("POST", "/api/history/redo", {})
        self.assertEqual(self.c.data("GET", "/api/world")["stats"][str(target)]["cells"], 8)

    def test_one_step_commit_assign_detach(self) -> None:
        done = self.c.data("POST", "/api/ops/assign", {"landmasses": [6, 7], "target": 4, "commit": True})
        self.assertTrue(done["committed"])
        self.assertEqual(done["stats"]["4"]["cells"], 12)                           # the client is told the new size of every territory that changed
        self.assertEqual(sorted(done["gone"]), [2, 3])                             # ... and which ones no longer exist
        self.assertEqual(self.c.data("GET", "/api/world")["stats"]["4"]["cells"], 12)
        parts = self.c.data("GET", "/api/feature/4/parts")["parts"]
        self.assertEqual(len(parts), 3)
        cells = [p["cell"] for p in parts if p["cells"] == 4][:1]
        out = self.c.data("POST", "/api/ops/detach", {"id": 4, "cells": cells, "name": "Split off", "commit": True})
        self.assertTrue(out["committed"])

    def test_refusals_are_plain_errors(self) -> None:
        for path, body in (("/api/ops/nonsense", {}), ("/api/ops/merge", {"ids": [2]}), ("/api/ops/merge", {"ids": "x"}), ("/api/ops/assign", {"landmasses": [6], "target": 1}),
                           ("/api/ops/properties", {"id": 2, "meta": {"color": "red"}})):
            status, out = self.c.call("POST", path, body)
            self.assertEqual(status, 400, (path, out))
            self.assertFalse(out["ok"])
            self.assertTrue(out["error"]["message"])
        self.assertEqual(self.c.call("POST", "/api/commit", {"token": "nope"})[0], 409)
        self.assertEqual(self.c.call("POST", "/api/history/undo", {})[0], 400)    # nothing to undo

    def test_properties_and_persistence_of_each_commit(self) -> None:
        self.c.data("POST", "/api/ops/properties", {"id": 2, "meta": {"name": "Alphaland"}, "commit": True})
        saved = self.app.store.db.scalar("SELECT COUNT(*) FROM history")
        self.assertGreaterEqual(saved, 1)
        self.assertEqual(self.app.world.feature(2)["name"], "Alphaland")

    def test_drawn_geometry_is_checked_by_the_agent(self) -> None:
        good = [[-160, 60], [-80, 60], [-80, -60], [-160, -60]]
        out = self.c.data("POST", "/api/ops/vector", {"type": "tribal", "points": good, "meta": {"name": "Lands"}, "commit": True})
        self.assertTrue(out["committed"])
        self.assertIn("validate_polygon", self.agent.log)
        status, err = self.c.call("POST", "/api/ops/vector", {"type": "lake", "points": [[-160, 60], [-80, -60], [-80, 60], [-160, -60]], "meta": {"coastal": True}})
        self.assertEqual(status, 400)
        self.assertIn("crosses itself", err["error"]["message"])

    def test_reset_and_project_round_trip(self) -> None:
        self.c.data("POST", "/api/ops/merge", {"ids": [2, 3], "name": "U", "commit": True})
        status, project = self.c.call("GET", "/api/export", raw=True)
        self.assertEqual(status, 200)
        reset = self.c.data("POST", "/api/ops/reset", {"commit": True})
        self.assertTrue(reset["reload"])
        self.assertEqual({f["id"] for f in self.c.data("GET", "/api/world")["features"] if not f["deleted"] and f["id"] < 6}, {1, 2, 3, 4, 5})
        back = self.c.data("POST", "/api/ops/import", {"project": json.loads(project), "commit": True})
        self.assertTrue(back["reload"])
        self.assertEqual(self.c.data("GET", "/api/world")["stats"][str(6)]["cells"], 8)

    # ------------------------------------------------------------------------------------------------------------------ the agent
    def test_agent_questions_and_status(self) -> None:
        out = self.c.data("GET", "/api/analyse?ids=4,5,2")
        self.assertEqual(len(out["pairs"]), 3)
        self.assertEqual(self.c.data("GET", "/api/connected?id=4")["borders"][0]["id"], 1)
        self.assertTrue(self.c.data("GET", "/api/nearby?id=2&degrees=90")["territories"])
        status = self.c.data("GET", "/api/agent")
        self.assertTrue(status["available"])
        self.assertTrue(status["health"]["operations"])
        self.assertEqual(self.c.call("GET", "/api/analyse?ids=x")[0], 400)

    def test_prefs_and_backup(self) -> None:
        self.assertEqual(self.c.data("PUT", "/api/prefs", {"theme": "dark"})["theme"], "dark")
        self.assertEqual(self.c.call("PUT", "/api/prefs", {"theme": "neon"})[0], 400)
        self.assertEqual(self.c.call("PUT", "/api/prefs", {"nonsense": 1})[0], 400)
        self.assertEqual(self.c.data("PUT", "/api/prefs", {"map": "colours", "opacity": 0.8})["map"], "colours")
        self.assertEqual(self.c.call("PUT", "/api/prefs", {"map": "sepia"})[0], 400)
        self.assertEqual(self.c.call("PUT", "/api/prefs", {"opacity": 5})[0], 400)
        self.assertEqual(self.c.call("PUT", "/api/prefs", {"lighting": 1})[0], 400)       # a setting nothing reads is not offered
        self.assertTrue(self.c.data("POST", "/api/backups", {})["name"].endswith(".sqlite3"))


if __name__ == "__main__":
    unittest.main()

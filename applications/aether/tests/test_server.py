"""The HTTP API on a real loopback socket. The bridge is real with every agent switched off (see ``test_slai_player``)."""
from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from applications.aether.app import build_server, load_settings
from applications.aether.bridge import SlaiBridge
from applications.tools import slai

TOKEN = "aether-test-token"


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name) / "data"
        client = Path(cls.tmp.name) / "client"
        client.mkdir()
        (client / "index.html").write_text("<!doctype html><title>Aether</title>", encoding="utf-8")
        cls.client = client
        cls.root = slai.activate(slai.find_slai_root(None))
        cls.start()

    @classmethod
    def start(cls) -> None:
        settings = load_settings(data_dir=str(cls.data))
        settings.port = 0
        cls.server, cls.app = build_server(settings, TOKEN, root=cls.root, client_dir=cls.client, bridge=SlaiBridge(enabled=(), data_dir=cls.data))
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()

    @classmethod
    def stop(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.app.close()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stop()
        cls.tmp.cleanup()

    def setUp(self) -> None:
        self.call("PUT", "/api/prefs", {"think": "quick", "learning": "train"})

    def raw(self, method: str, path: str, body: object = None, *, cookie: bool = True, marker: bool = True, headers: dict[str, str] | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=60)
        send = dict(headers or {})
        if cookie:
            send["Cookie"] = f"slai_aether_token={TOKEN}"
        if marker and method != "GET":
            send["X-SLAI-Aether"] = "1"
        payload = None if body is None else json.dumps(body).encode()
        if payload is not None:
            send["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=send)
        response = conn.getresponse()
        out = response.status, dict(response.getheaders()), response.read()
        conn.close()
        return out

    def call(self, method: str, path: str, body: object = None, *, status: int = 200, **kwargs):
        got, _, data = self.raw(method, path, body if body is not None or method == "GET" else {}, **kwargs)
        doc = json.loads(data)
        self.assertIn(got, (status, 201) if status == 200 else (status,), doc)
        return doc.get("data") if doc.get("ok") else doc["error"]

    def new(self, mode: str, **extra) -> dict:
        return self.call("POST", "/api/matches", {"mode": mode, "side": 1, "first": 1, "npcLevel": "rookie", **extra})["match"]

    # ------------------------------------------------------------------------------------------------------------------ access
    def test_nothing_is_served_without_the_token(self) -> None:
        self.assertEqual(self.raw("GET", "/api/bootstrap", cookie=False)[0], 401)
        self.assertEqual(self.raw("GET", "/", cookie=False)[0], 403)
        status, headers, _ = self.raw("GET", f"/?token={TOKEN}", cookie=False)
        self.assertEqual(status, 302)
        self.assertIn("HttpOnly", headers["Set-Cookie"])

    def test_a_change_needs_the_marker_and_the_same_origin(self) -> None:
        self.assertEqual(self.raw("POST", "/api/matches", {}, marker=False)[0], 401)
        self.assertEqual(self.raw("POST", "/api/matches", {}, headers={"Origin": "http://evil.example"})[0], 401)

    # ------------------------------------------------------------------------------------------------------------------ the modes
    def test_bootstrap_offers_the_three_modes(self) -> None:
        data = self.call("GET", "/api/bootstrap")
        self.assertEqual([m["label"] for m in data["modes"]], ["Player v. SLAI", "NPC v. SLAI", "Player v. NPC"])
        self.assertTrue(data["slai"]["available"])

    def test_player_v_npc_a_person_acts_and_the_npc_answers(self) -> None:
        match = self.new("player-npc")
        url = f"/api/matches/{match['id']}"
        self.assertEqual(match["toMove"], "player")
        self.assertIn("It is a person's turn", self.call("POST", f"{url}/step", status=409)["message"])
        for _ in range(2):
            match = self.call("POST", f"{url}/action", {"kind": "PLACE" if match["targets"]["PLACE"] else "ROTATE",
                                                        "arg": (match["targets"]["PLACE"] or match["targets"]["ROTATE"])[0]})["match"]
        self.assertEqual((match["toMove"], match["active"]), ("npc", 2))
        played = self.call("POST", f"{url}/step")
        self.assertEqual((played["played"]["side"], played["played"]["decided"]), (2, True))
        ended = self.call("POST", f"{url}/resign")["match"]
        self.assertEqual((ended["over"], ended["reason"], ended["winner"]), (True, "resign", 2))
        self.assertEqual(self.call("GET", "/api/matches")["history"][0]["id"], match["id"])

    def test_player_v_slai_advice_then_the_slai_turn_with_its_reasons(self) -> None:
        match = self.new("player-slai", first=2)
        url = f"/api/matches/{match['id']}"
        self.assertEqual(match["toMove"], "slai")
        while match["toMove"] == "slai":
            match = self.call("POST", f"{url}/step")["match"]
        self.assertTrue(match["thought"]["stages"]["search"].startswith("real"))
        if not match["over"]:
            advice = self.call("POST", f"{url}/advice")
            self.assertEqual(len(advice["actions"]), len(advice["text"]))
            self.assertIsNone(action_error_now(self.app, match["id"], advice["actions"][0]))
            self.call("POST", f"{url}/resign")

    def test_npc_v_slai_plays_itself_to_the_end(self) -> None:
        match = self.new("npc-slai")
        url = f"/api/matches/{match['id']}"
        for _ in range(60):
            match = self.call("POST", f"{url}/auto", {"turns": 4})["match"]
            if match["over"]:
                break
        self.assertTrue(match["over"])
        self.assertIsNotNone(match["learning"]["2"]["learner"]["status"])

    # ------------------------------------------------------------------------------------------------------------------ input and storage
    def test_bad_requests_are_explained(self) -> None:
        self.assertEqual(self.raw("POST", "/api/matches", {"mode": "pvp"})[0], 400)
        self.assertEqual(self.raw("POST", "/api/matches", {"side": True})[0], 400)
        self.assertEqual(self.raw("PUT", "/api/learning", {"mode": "sometimes"})[0], 400)
        self.assertEqual(self.raw("GET", "/api/matches/nothing")[0], 404)
        match = self.new("player-npc")
        url = f"/api/matches/{match['id']}"
        self.assertEqual(self.call("POST", f"{url}/action", {"kind": "PLACE", "arg": 99}, status=400)["details"]["rule"], "illegal")
        self.call("POST", f"{url}/action", {"kind": "PLACE", "arg": "one"}, status=400)
        self.call("POST", f"{url}/auto", {"turns": 1}, status=409)
        self.call("DELETE", url)
        self.assertEqual(self.raw("GET", url)[0], 404)

    def test_export_is_a_download_of_the_whole_match(self) -> None:
        match = self.new("player-npc")
        status, headers, body = self.raw("GET", f"/api/matches/{match['id']}/export")
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers["Content-Disposition"])
        self.assertEqual(json.loads(body)["match"]["id"], match["id"])

    def test_an_unfinished_match_is_there_after_a_restart(self) -> None:
        match = self.new("player-npc")
        url = f"/api/matches/{match['id']}"
        self.call("POST", f"{url}/action", {"kind": "PLACE", "arg": match["targets"]["PLACE"][0]})
        before = self.call("GET", url)["match"]
        type(self).stop()
        type(self).start()
        after = self.call("GET", "/api/matches/current")["match"]
        self.assertEqual((after["id"], after["board"], after["actionsLeft"]), (before["id"], before["board"], 1))
        self.assertIn("Restored", self.call("GET", "/api/bootstrap")["restored"])

    def test_status_learning_models_and_backup(self) -> None:
        self.assertTrue(self.call("GET", "/api/slai")["available"])
        self.assertEqual(self.call("PUT", "/api/learning", {"mode": "off"})["mode"], "off")
        self.assertEqual(self.call("PUT", "/api/learning", {"mode": "train"})["mode"], "train")
        self.assertIn("flushed", self.call("POST", "/api/learning/flush"))
        self.call("GET", "/api/learning/audit")
        self.assertTrue(self.call("DELETE", "/api/opponents")["reset"])
        self.assertEqual(self.call("GET", "/api/opponents")["models"], {})
        self.assertTrue(self.call("POST", "/api/backups")["name"].endswith(".sqlite3"))


def action_error_now(app, match_id: str, action: dict) -> str | None:
    from applications.aether import rules as R

    return R.action_error(app.get(match_id).state, (action["kind"], action["arg"]))


if __name__ == "__main__":
    unittest.main()

"""The HTTP API end to end: a real ``LocalServer`` on a loopback port and the production application behind it. The SLAI player runs for real except for the agents
that need packages this machine may lack (the bridge is built with no agents enabled, so Planning and Collaborative report ``lite``)."""
from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from applications.chronos import rules as R
from applications.chronos.app import Settings, build_server
from applications.chronos.bridge import SlaiBridge
from applications.chronos.npc import Npc
from applications.chronos.tests.support import ROOT

TOKEN = "t" * 40


class Client:
    def __init__(self, port: int) -> None:
        self.port, self.cookie = port, None

    def call(self, method: str, path: str, body: Any = None, *, marker: bool = True, raw: bool = False) -> tuple[int, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if self.cookie:
            headers["Cookie"] = self.cookie
        if marker:
            headers["X-SLAI-chronos"] = "1"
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

    def error(self, method: str, path: str, body: Any = None, status: int | None = None) -> dict[str, Any]:
        code, out = self.call(method, path, body)
        assert code >= 400 and not out["ok"], (code, out)
        if status is not None:
            assert code == status, (code, out)
        return out["error"]


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        settings = Settings(port=0, max_request_bytes=1024 * 1024, games_kept=40, max_auto_turns=60, max_turns=40, moves_per_turn=5, win_points=5, backups_kept=3, seed=7,
                            slai={"samples": 8, "per_style": 2, "style_bonus": 0.07, "override_margin": 0.12, "learning_min_episodes": 1, "learning_max_episodes": 2},
                            data_dir=base / "data", config_path=base / "none.yaml")
        client_dir = base / "dist"
        client_dir.mkdir()
        (client_dir / "index.html").write_text("<!doctype html><title>x</title>")
        cls.server, cls.app = build_server(settings, TOKEN, root=ROOT, client_dir=client_dir, bridge=SlaiBridge(enabled=()))
        if cls.app.brain is not None:
            cls.app.brain.config.think_ms = 150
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

    # ------------------------------------------------------------------------------------------------------------------ helpers
    def start_game(self, body: dict[str, Any]) -> dict[str, Any]:
        made = self.c.data("POST", "/api/matches", body)
        view = made["match"]
        if view["viewer"] is not None:
            self.assertEqual(view["phase"], "deployment")
            side = view["viewer"]
            self.assertTrue(all(p["tile"] < 0 for p in view["board"]["pieces"] if p["side"] != side))
            return self.c.data("POST", f"/api/matches/{view['id']}/deployment", {"side": side, "formation": "classic", "confirmed": True})
        return made

    def rookie_plan(self, match_id: str, side: int) -> list[dict[str, Any]]:
        with self.app.lock:
            m = self.app.get(match_id)
            return R.plan_view(m.rules, Npc("rookie", 1).plan(m.state, side))

    def play_out(self, mid: str, side: int, limit: int = 60) -> dict[str, Any]:
        view = self.c.data("GET", f"/api/matches/{mid}")["match"]
        for _ in range(limit):
            if view["phase"] == "over":
                break
            if view["phase"] == "choice":
                if view["needsChoice"][side]:
                    view = self.c.data("POST", f"/api/matches/{mid}/choice", {"side": side, "choice": "continue"})["match"]
                else:
                    view = self.c.data("GET", f"/api/matches/{mid}")["match"]
                continue
            view = self.c.data("POST", f"/api/matches/{mid}/plan", {"side": side, "plan": self.rookie_plan(mid, side)})["match"]
        return view

    # ------------------------------------------------------------------------------------------------------------------ access
    def test_requires_the_token_and_the_marker(self) -> None:
        anon = Client(self.server.port)
        self.assertEqual(anon.call("GET", "/api/bootstrap")[0], 401)
        self.assertEqual(self.c.call("POST", "/api/matches", {}, marker=False)[0], 401)

    def test_bootstrap_describes_the_game_and_the_modes(self) -> None:
        boot = self.c.data("GET", "/api/bootstrap")
        modes = {m["key"] for m in boot["modes"]}
        self.assertEqual(modes, {"player-slai", "npc-slai", "player-npc", "slai-slai"})
        self.assertEqual(boot["rules"]["movesPerTurn"], 5)
        self.assertEqual(boot["rules"]["classicArmy"], [6, 0])
        self.assertEqual(boot["rules"]["scoreValues"], [1, 2, 3, 0])
        self.assertEqual([(b["size"], b["capacity"], b["rows"], b["cavalry"]) for b in boot["boards"]], [(9, 9, 1, False), (11, 11, 1, False), (13, 13, 1, True), (15, 30, 2, True)])
        self.assertEqual(boot["sizes"], [9, 11, 13, 15])
        self.assertTrue(boot["slai"]["available"])

    # ------------------------------------------------------------------------------------------------------------------ 3D models and view preferences
    def test_bootstrap_says_which_models_are_there_and_the_view_defaults(self) -> None:
        boot = self.c.data("GET", "/api/bootstrap")
        self.assertEqual([s["key"] for s in boot["models"]["styles"]], ["rulebook", "dark"])
        self.assertIsInstance(boot["models"]["available"], bool)
        self.assertEqual((boot["prefs"]["view"], boot["prefs"]["board_style"], boot["prefs"]["piece_labels"]), ("2d", "dark", True))

    def test_the_models_are_served_as_packs_and_cached(self) -> None:
        info = self.c.data("GET", "/api/models")
        self.assertEqual(info["sizes"], [9, 11, 13, 15])
        board = self.c.data("GET", "/api/models/rulebook/board/9")
        self.assertEqual((board["kind"], board["style"], board["size"], len(board["tiles"])), ("board", "rulebook", 9, 81))
        pieces = self.c.data("GET", "/api/models/dark/pieces")
        self.assertEqual(len(pieces["pieces"]), 8)
        self.assertEqual(self.c.data("GET", "/api/models/rulebook/board/9")["parts"], board["parts"])

    def test_an_unknown_style_or_size_is_a_plain_client_error(self) -> None:
        for path in ("/api/models/neon/board/9", "/api/models/dark/board/10", "/api/models/dark/board/x", "/api/models/neon/pieces"):
            status, body = self.c.call("GET", path)
            self.assertIn(status, (400, 404, 422), path)
            self.assertFalse(body["ok"], path)

    def test_view_preferences_are_saved_and_checked(self) -> None:
        saved = self.c.data("PUT", "/api/prefs", {"view": "3d", "board_style": "rulebook", "piece_labels": False})
        self.assertEqual((saved["view"], saved["board_style"], saved["piece_labels"]), ("3d", "rulebook", False))
        status, _ = self.c.call("PUT", "/api/prefs", {"view": "4d"})
        self.assertEqual(status, 400)
        self.assertEqual(self.c.data("GET", "/api/prefs")["view"], "3d")

    # ------------------------------------------------------------------------------------------------------------------ player v. SLAI
    def test_player_v_slai_a_full_game_over_http(self) -> None:
        made = self.start_game({"mode": "player-slai", "side": 0, "size": 9})["match"]
        mid = made["id"]
        self.assertEqual((made["mode"], made["phase"], made["viewer"]), ("player-slai", "planning", 0))
        self.assertEqual(made["planned"], [False, False])
        first = self.c.data("POST", f"/api/matches/{mid}/plan", {"side": 0, "plan": self.rookie_plan(mid, 0)})
        self.assertEqual(first["turnsPlayed"], 1)
        rec = first["match"]["history"][-1]
        self.assertEqual(rec["turn"], 1)
        self.assertEqual(first["match"]["planned"], [False, False])
        for key in ("explanation", "pending", "plans"):
            self.assertNotIn(key, first["match"])
        final = self.play_out(mid, 0)
        self.assertEqual(final["phase"], "over")
        self.assertIn(final["outcome"]["kind"], ("win", "draw"))
        self.assertGreaterEqual(self.c.data("GET", "/api/matches")["scoreboard"]["games"], 1)

    def test_a_plan_is_checked_by_the_rules_and_the_error_names_the_rule(self) -> None:
        mid = self.start_game({"mode": "player-slai", "side": 0})["match"]["id"]
        err = self.c.error("POST", f"/api/matches/{mid}/plan", {"side": 0, "plan": []}, 400)
        self.assertIn("rule", err.get("details", {}))
        err = self.c.error("POST", f"/api/matches/{mid}/plan", {"side": 0, "plan": [{"piece": "A1", "to": [8, 8]}]}, 400)
        self.assertIn("rule", err.get("details", {}))
        self.c.error("POST", f"/api/matches/{mid}/plan", {"side": 0, "plan": "nonsense"}, 400)
        self.c.error("POST", f"/api/matches/{mid}/plan", {"side": 1, "plan": self.rookie_plan(mid, 0)}, 409)    # that seat is the SLAI player's
        self.assertEqual(self.c.data("GET", f"/api/matches/{mid}")["match"]["history"], [])             # nothing was played by the failed attempts

    def test_the_slai_player_never_shows_a_plan_before_the_turn_is_played(self) -> None:
        mid = self.start_game({"mode": "player-slai", "side": 1})["match"]["id"]
        # SLAI is Player 1 and moves first in the table; the person is Player 2. Before the person plans nothing about SLAI's plan is public.
        view = self.c.data("GET", f"/api/matches/{mid}")["match"]
        self.assertEqual(view["planned"], [False, False])
        self.assertEqual(view["history"], [])
        self.assertNotIn("plans", view)
        status, raw = self.c.call("GET", f"/api/matches/{mid}/export", raw=True)
        self.assertEqual(status, 409)
        self.assertNotIn(b'"plans"', raw)                                                               # an export holds played turns, never a pending plan

    def test_advice_uses_public_information_and_changes_nothing(self) -> None:
        mid = self.start_game({"mode": "player-slai", "side": 0})["match"]["id"]
        out = self.c.data("POST", f"/api/matches/{mid}/advice", {"side": 0})
        self.assertIn("plan", out)
        R.validate_plan(self.app.get(mid).state, 0, R.parse_plan(self.app.get(mid).state, 0, out["plan"]))
        self.assertEqual(self.c.data("GET", f"/api/matches/{mid}")["match"]["planned"], [False, False])

    class Scripted:
        """An NPC that plays a fixed plan and a fixed secret choice, so the two Strategoi can be made to meet."""
        def __init__(self, plan: list[tuple[str, int, int]], choice: str) -> None:
            self.moves, self.pick = plan, choice

        def plan(self, state: Any, side: int) -> list[R.Move]:
            return [(R.piece_from_id(p, 9), r * 9 + c) for p, r, c in self.moves]

        def choose(self, state: Any, side: int) -> str:
            return self.pick

    def strategoi_meet(self, npc_choice: str) -> str:
        """A player-v-NPC game on an open board where my A5 and the NPC's B5 both step onto the same tile in slot 1 (both fall)."""
        mid = self.start_game({"mode": "player-npc", "side": 0, "npcLevel": "veteran"})["match"]["id"]
        pos = [-1] * 18
        for p, (r, c) in {"A1": (0, 0), "A2": (0, 1), "A3": (0, 2), "A4": (0, 3), "A5": (3, 4), "B1": (8, 0), "B2": (8, 1), "B3": (8, 2), "B4": (8, 3), "B5": (5, 4)}.items():
            pos[R.piece_from_id(p, 9)] = r * 9 + c
        with self.app.lock:
            m = self.app.get(mid)
            m.state = R.State(m.rules, pos, turn=1)
            self.app.npcs[(mid, 1)] = self.Scripted([("B5", 4, 4)], npc_choice)               # type: ignore[assignment]
        return mid

    def test_the_secret_choice_both_continue(self) -> None:
        mid = self.strategoi_meet("continue")
        out = self.c.data("POST", f"/api/matches/{mid}/plan", {"side": 0, "plan": [{"piece": "A5", "to": [4, 4]}]})
        view = out["match"]
        self.assertEqual(view["phase"], "choice")
        self.assertEqual(view["needsChoice"], [True, False])                                      # the NPC has chosen; the person is asked
        self.assertNotIn("stop", json.dumps(view["history"][-1]["choices"]))
        self.assertIsNone(view["history"][-1]["choices"])                                          # nothing is revealed until both have chosen
        self.c.error("POST", f"/api/matches/{mid}/plan", {"side": 0, "plan": [{"piece": "A1", "to": [1, 0]}]}, 400)    # no new plan while a choice is pending
        done = self.c.data("POST", f"/api/matches/{mid}/choice", {"side": 0, "choice": "continue"})["match"]
        self.assertEqual(done["history"][-1]["choices"], ["continue", "continue"])
        self.assertEqual(done["phase"], "planning")                                                 # both continue: the game goes on
        self.assertTrue(done["board"]["strategoiGone"])
        self.c.error("POST", f"/api/matches/{mid}/choice", {"side": 0, "choice": "continue"}, 400)  # a choice is made once

    def test_the_secret_choice_one_stops_and_the_other_wins(self) -> None:
        mid = self.strategoi_meet("continue")
        self.c.data("POST", f"/api/matches/{mid}/plan", {"side": 0, "plan": [{"piece": "A5", "to": [4, 4]}]})
        done = self.c.data("POST", f"/api/matches/{mid}/choice", {"side": 0, "choice": "stop"})["match"]
        self.assertEqual((done["phase"], done["outcome"]["kind"], done["outcome"]["winner"]), ("over", "win", 1))      # the continuing side wins

    def test_the_secret_choice_both_stop_is_a_draw(self) -> None:
        mid = self.strategoi_meet("stop")
        self.c.data("POST", f"/api/matches/{mid}/plan", {"side": 0, "plan": [{"piece": "A5", "to": [4, 4]}]})
        done = self.c.data("POST", f"/api/matches/{mid}/choice", {"side": 0, "choice": "stop"})["match"]
        self.assertEqual((done["phase"], done["outcome"]["kind"]), ("over", "draw"))

    def test_choosing_when_there_is_nothing_to_choose(self) -> None:
        mid = self.start_game({"mode": "player-npc", "side": 0, "npcLevel": "veteran"})["match"]["id"]
        err = self.c.error("POST", f"/api/matches/{mid}/choice", {"side": 0, "choice": "continue"}, 400)
        self.assertIn("rule", err.get("details", {}))
        self.c.error("POST", f"/api/matches/{mid}/choice", {"side": 0, "choice": 7}, 400)

    # ------------------------------------------------------------------------------------------------------------------ NPC v. SLAI
    def test_npc_v_slai_runs_by_itself(self) -> None:
        made = self.start_game({"mode": "npc-slai", "side": 0, "npcLevel": "rookie"})["match"]
        mid = made["id"]
        self.assertIsNone(made["viewer"])
        out = self.c.data("POST", f"/api/matches/{mid}/step", {})
        self.assertEqual(out["turnsPlayed"], 1)
        out = self.c.data("POST", f"/api/matches/{mid}/auto", {"turns": 60})
        self.assertEqual(out["match"]["phase"], "over")
        self.assertIsNotNone(out["match"]["outcome"])
        self.c.error("POST", f"/api/matches/{mid}/auto", {"turns": 0}, 400)

    def test_a_person_cannot_step_a_game_with_a_person_in_it(self) -> None:
        mid = self.start_game({"mode": "player-npc", "side": 0})["match"]["id"]
        self.c.error("POST", f"/api/matches/{mid}/step", {}, 409)
        self.c.error("POST", f"/api/matches/{mid}/auto", {"turns": 2}, 409)

    # ------------------------------------------------------------------------------------------------------------------ player v. NPC
    def test_player_v_npc_game_and_resigning(self) -> None:
        made = self.start_game({"mode": "player-npc", "side": 1, "npcLevel": "veteran"})["match"]
        mid = made["id"]
        self.assertEqual(made["viewer"], 1)
        self.assertEqual([s["kind"] for s in made["seats"]], ["npc", "player"])
        out = self.c.data("POST", f"/api/matches/{mid}/plan", {"side": 1, "plan": self.rookie_plan(mid, 1)})
        self.assertEqual(out["turnsPlayed"], 1)
        done = self.c.data("POST", f"/api/matches/{mid}/resign", {"side": 1})["match"]
        self.assertEqual((done["phase"], done["outcome"]["winner"]), ("over", 0))
        self.c.error("POST", f"/api/matches/{mid}/plan", {"side": 1, "plan": self.rookie_plan(mid, 1)}, None)

    def test_board_sizes_and_bad_arguments(self) -> None:
        for size in (11, 13):
            made = self.start_game({"mode": "player-npc", "size": size})["match"]
            self.assertEqual(made["rules"]["size"], size)
        self.c.error("POST", "/api/matches", {"mode": "chess"}, 400)
        self.c.error("POST", "/api/matches", {"mode": "player-npc", "size": 4}, 400)
        self.c.error("POST", "/api/matches", {"mode": "player-npc", "npcLevel": "god"}, 400)
        self.c.error("GET", "/api/matches/nope", None, 404)

    # ------------------------------------------------------------------------------------------------------------------ history, export, selection
    def test_games_are_listed_selected_exported_and_deleted(self) -> None:
        mid = self.start_game({"mode": "npc-slai", "npcLevel": "rookie"})["match"]["id"]
        self.c.data("POST", f"/api/matches/{mid}/auto", {"turns": 2})
        listing = self.c.data("GET", "/api/matches")
        self.assertIn(mid, [g["id"] for g in listing["matches"]])
        self.c.data("POST", f"/api/matches/{mid}/auto", {"turns": 60})
        status, raw = self.c.call("GET", f"/api/matches/{mid}/export", raw=True)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["format"], "chronos.game.v1")
        other = self.start_game({"mode": "player-npc"})["match"]["id"]
        self.assertEqual(self.c.data("GET", "/api/matches/current")["match"]["id"], other)
        self.assertEqual(self.c.data("POST", f"/api/matches/{mid}/select", {})["match"]["id"], mid)
        self.assertEqual(self.c.data("GET", "/api/matches/current")["match"]["id"], mid)
        self.c.data("DELETE", f"/api/matches/{other}")
        self.c.error("GET", f"/api/matches/{other}", None, 404)

    def test_a_game_survives_a_restart(self) -> None:
        mid = self.start_game({"mode": "player-npc", "side": 0})["match"]["id"]
        self.c.data("POST", f"/api/matches/{mid}/plan", {"side": 0, "plan": self.rookie_plan(mid, 0)})
        before = self.c.data("GET", f"/api/matches/{mid}")["match"]
        with self.app.lock:
            self.app.matches.pop(mid)
        after = self.c.data("GET", f"/api/matches/{mid}")["match"]                                 # loaded again from the store
        self.assertEqual((after["board"], after["turns"], after["phase"]), (before["board"], before["turns"], before["phase"]))

    # ------------------------------------------------------------------------------------------------------------------ SLAI, learning, preferences
    @unittest.skipIf(ROOT is None, "needs the SLAI checkout")
    def test_slai_status_learning_modes_and_opponent_memory(self) -> None:
        st = self.c.data("GET", "/api/slai")
        self.assertTrue(st["available"])
        self.assertIn("stages", json.dumps(st))
        self.c.error("PUT", "/api/learning", {"mode": "turbo"}, 400)
        lrn = self.c.data("PUT", "/api/learning", {"mode": "train"})
        self.assertEqual(lrn["mode"], "train")
        mid = self.start_game({"mode": "npc-slai", "npcLevel": "rookie"})["match"]["id"]
        self.c.data("POST", f"/api/matches/{mid}/auto", {"turns": 60})
        flushed = self.c.data("POST", "/api/learning/flush", {})
        self.assertIn("status", flushed)
        pipe = self.c.data("GET", "/api/slai")["learning"]["pipeline"]
        self.assertGreaterEqual(pipe["episodesFinished"], 1)
        models = self.c.data("GET", "/api/opponents")["models"]
        self.assertTrue(any(k.startswith("npc") for k in models), models.keys())
        self.c.data("DELETE", "/api/opponents")
        self.assertEqual(self.c.data("GET", "/api/opponents")["models"], {})
        self.c.data("PUT", "/api/learning", {"mode": "off"})

    def test_preferences_are_validated_and_remembered(self) -> None:
        prefs = self.c.data("GET", "/api/prefs")
        self.assertIn("mode", prefs)
        saved = self.c.data("PUT", "/api/prefs", {"npc_level": "rookie"})
        self.assertEqual(saved["npc_level"], "rookie")
        self.c.error("PUT", "/api/prefs", {"npc_level": "nonsense"}, 400)
        self.assertEqual(self.c.data("GET", "/api/prefs")["npc_level"], "rookie")

    def test_backups(self) -> None:
        out = self.c.data("POST", "/api/backups", {})
        self.assertTrue(out)
        self.assertTrue(self.c.data("GET", "/api/backups"))


if __name__ == "__main__":
    unittest.main()

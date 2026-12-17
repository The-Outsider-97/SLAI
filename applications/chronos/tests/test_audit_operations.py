"""Regression tests for the operational findings of the Chronos audit: telemetry and health (F07/F08), learner counters (F09), readiness checks (F12),
evaluation isolation (F14), and the learner ledger (F16)."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from applications.chronos import bridge as B
from applications.chronos import learner as L
from applications.chronos import startup
from applications.chronos.bridge import PENDING_MAX, HEALTH_WINDOW, FLUSH_AT, SlaiBridge
from applications.chronos.heur import STYLES, situation
from applications.chronos.learner import ChronosLearner, feature_vector, schema_fingerprint
from applications.chronos.opponent import OpponentModel
from applications.chronos.rules import Rules, State
from applications.chronos.training import BatchConfig, run_batch
from applications.chronos.brain import BrainConfig, OPPONENT_LEARNING, SlaiBrain
from applications.chronos.tests.support import make_brain


class FakeObservability:
    """Stands in for the Observability agent: records what it is sent."""

    def __init__(self, fail: bool = False) -> None:
        self.payloads, self.fail = [], fail

    def perform_task(self, payload):
        if self.fail:
            raise RuntimeError("down")
        self.payloads.append(payload)
        return {"status": "ok"}


class FakeEvaluation:
    def __init__(self) -> None:
        self.states = []

    def predict(self, state):
        self.states.append(state)
        return {"status": "ok", "confidence": 0.5, "prediction": {"health_forecast": {"status": "stable"}}}


def decision(turn: int, degraded: bool = False) -> dict:
    return {"turn": turn, "ms": 1.0, "degraded": degraded, "stages": {"planning": "fallback" if degraded else "real"}}


class TelemetryAndHealth(unittest.TestCase):
    """F07/F08: health is computed from decisions, not from what telemetry managed to send, and the queue is bounded."""

    def test_the_queue_is_bounded_when_no_agent_can_receive_telemetry(self):
        bridge = SlaiBridge(enabled=())                                  # nothing is enabled: flush can never send
        for i in range(PENDING_MAX + 100):
            bridge.record(decision(i))
        self.assertEqual(len(bridge.pending), PENDING_MAX)
        self.assertEqual(bridge.telemetry_dropped, 100)
        self.assertEqual(bridge.pending[0]["turn"], 100)                  # the oldest were dropped, the newest kept
        telemetry = bridge.status()["telemetry"]
        self.assertEqual((telemetry["pending"], telemetry["pendingMax"], telemetry["dropped"]), (PENDING_MAX, PENDING_MAX, 100))
        bridge.close()

    def test_health_window_and_fallback_rate_ignore_telemetry_delivery(self):
        bridge = SlaiBridge(enabled=())
        self.assertIsNone(bridge.fallback_rate())
        for i in range(HEALTH_WINDOW):
            bridge.record(decision(i, degraded=True))
        self.assertEqual(bridge.fallback_rate(), 1.0)
        for i in range(HEALTH_WINDOW):                                    # the window slides: sixty healthy decisions replace sixty degraded ones
            bridge.record(decision(i, degraded=False))
        self.assertEqual(bridge.fallback_rate(), 0.0)
        self.assertEqual(bridge.status()["telemetry"]["healthWindow"], HEALTH_WINDOW)
        bridge.close()

    def test_rate_is_over_the_decisions_made_so_far_not_over_a_full_window(self):
        bridge = SlaiBridge(enabled=())
        for i in range(10):
            bridge.record(decision(i, degraded=i < 5))
        self.assertAlmostEqual(bridge.fallback_rate(), 0.5)
        bridge.close()

    def test_forecast_is_sent_with_the_real_rate_even_while_telemetry_cannot_flush(self):
        bridge = SlaiBridge(enabled=("evaluation",))
        evaluation = FakeEvaluation()
        bridge.inject("evaluation", evaluation)
        for i in range(HEALTH_WINDOW):
            bridge.record(decision(i, degraded=True))
        bridge.executor.shutdown(wait=True)
        self.assertTrue(evaluation.states)
        metrics = evaluation.states[-1]["agent_performance_metrics"]
        self.assertEqual((metrics["fallback_rate"], metrics["decisions"]), (1.0, HEALTH_WINDOW))

    def test_a_busy_agent_keeps_the_batch_without_unbounded_growth(self):
        bridge = SlaiBridge(enabled=("observability",))
        bridge.inject("observability", FakeObservability())
        st = bridge.stages["observability"]
        st.run_lock.acquire()                                             # the agent is busy with an earlier batch
        try:
            for i in range(FLUSH_AT * 3):
                bridge.record(decision(i))
            self.assertEqual(len(bridge.pending), FLUSH_AT * 3)           # nothing lost while the agent is busy and the queue has room
            self.assertLessEqual(len(bridge.pending), PENDING_MAX)
        finally:
            st.run_lock.release()
        bridge.close()

    def test_delivered_telemetry_leaves_the_queue(self):
        bridge = SlaiBridge(enabled=("observability",))
        agent = FakeObservability()
        bridge.inject("observability", agent)
        for i in range(FLUSH_AT):
            bridge.record(decision(i))
        bridge.executor.shutdown(wait=True)
        self.assertEqual(len(agent.payloads), 1)
        self.assertEqual(agent.payloads[0]["throughput"][0]["count"], FLUSH_AT)
        self.assertEqual(len(bridge.pending), 0)
        self.assertEqual(bridge.sent, 1)


class LearnerCounters(unittest.TestCase):
    """F09: the pipeline's optimizer-step count is the shared service's own count of applied updates."""

    def test_optimizer_steps_follow_the_service(self):
        with tempfile.TemporaryDirectory() as d:
            learner = ChronosLearner("train", Path(d) / "l", min_episodes=2, max_episodes=4)
            self.assertTrue(learner.available, learner.error)
            sit = situation(State.initial(Rules()), 0)
            x = feature_vector(sit, OpponentModel("x").features())
            for g in range(6):
                key = (f"m{g}", 0)
                for turn in (1, 2):
                    live = learner.begin_turn(key, turn, sit)
                    learner.choose(live, turn, x, set(STYLES), dict.fromkeys(STYLES, 0.0))
                learner.finish(key, g % 2)
            status = learner.status()
            applied = status["pipeline"]["optimizerSteps"]
            self.assertGreaterEqual(applied, 1)
            self.assertEqual(applied, learner.c["updates_applied"])
            self.assertEqual(status["pipeline"]["episodesFinished"], 6)


def tiny_ledger_rec(i: int, fingerprint: str) -> dict:
    return {"token": f"t{i}", "schema": fingerprint, "rules": "r", "at": float(i), "mode": "train", "winner": 0, "terminal": 1.0, "truncated": False, "decisions": i}


class LedgerRotation(unittest.TestCase):
    """F16: start-up reads only the tail, rotation keeps the whole history, a crash between the renames is recovered, and the durable receipts are untouched."""

    def write(self, path: Path, n: int, fingerprint: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps(tiny_ledger_rec(i, fingerprint)) + "\n")

    def test_tail_reads_only_what_it_needs(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "episodes.jsonl"
            self.write(path, 5000, "fp")
            tail = ChronosLearner._tail_lines(str(path), 100)
            self.assertEqual(len(tail), 100)
            self.assertEqual(json.loads(tail[0])["token"], "t4900")
            self.assertEqual(json.loads(tail[-1])["token"], "t4999")
            self.assertEqual(len(ChronosLearner._tail_lines(str(path), 10 ** 6)), 5000)

    def test_a_torn_last_line_is_ignored_and_the_cut_first_line_is_never_parsed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "episodes.jsonl"
            self.write(path, 3000, schema_fingerprint())
            with open(path, "a", encoding="utf-8") as f:
                f.write('{"token":"torn","sche')                        # an interrupted write
            learner = ChronosLearner("off", Path(d))
            self.assertIn("t2999", learner.ledger)
            self.assertNotIn("torn", learner.ledger)
            self.assertLessEqual(len(learner.ledger), L.LEDGER_KEEP)

    def test_oversized_ledger_is_rotated_with_the_full_history_archived(self):
        with tempfile.TemporaryDirectory() as d, patch.object(L, "LEDGER_COMPACT_BYTES", 10_000):
            path = Path(d) / "episodes.jsonl"
            self.write(path, 6000, schema_fingerprint())
            original = path.read_text()
            learner = ChronosLearner("off", Path(d))
            archives = sorted(Path(d).glob("episodes.jsonl.*.archive"))
            self.assertEqual(len(archives), 1)
            self.assertEqual(archives[0].read_text(), original)                      # nothing is lost
            self.assertEqual(len(path.read_text().splitlines()), L.LEDGER_KEEP)       # the active file holds the tail only
            self.assertIn("t5999", learner.ledger)
            self.assertFalse(Path(str(path) + ".rotating").exists())

    def test_interrupted_rotation_is_recovered(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "episodes.jsonl"
            self.write(Path(str(path) + ".rotating"), 50, schema_fingerprint())         # the crash happened after the archive rename, before the final one
            self.assertFalse(path.exists())
            learner = ChronosLearner("off", Path(d))
            self.assertTrue(path.exists())
            self.assertIn("t49", learner.ledger)

    def test_ledger_records_of_another_schema_are_not_loaded(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(Path(d) / "episodes.jsonl", 20, "some-other-schema")
            self.assertEqual(ChronosLearner("off", Path(d)).ledger, {})

    def test_durable_receipts_survive_rotation(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "l"
            learner = ChronosLearner("train", state, min_episodes=1, max_episodes=2)
            self.assertTrue(learner.available, learner.error)
            sit = situation(State.initial(Rules()), 0)
            x = feature_vector(sit, OpponentModel("x").features())
            live = learner.begin_turn(("g", 0), 1, sit)
            learner.choose(live, 1, x, set(STYLES), dict.fromkeys(STYLES, 0.0))
            self.assertEqual(learner.finish(("g", 0), 0)["status"], "finished")
            learner.close()
            (state / "episodes.jsonl").unlink()                                       # the ledger file is gone entirely
            again = ChronosLearner("train", state, min_episodes=1, max_episodes=2)
            self.assertEqual(again.finish(("g", 0), 0)["status"], "duplicate")        # the SQLite receipt still pays a game once
            again.close()


class ReadinessChecks(unittest.TestCase):
    """F12: readiness exercises initialisation, the schema binding and the durable path of the learner, and reports them separately."""

    def test_healthy_path(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(startup.check_learner_binding().status, "ok")
            findings = startup.check_learner_persistence(Path(d))
            self.assertEqual([(f.name, f.status) for f in findings], [("SLAI learner persistence", "ok"), ("SLAI learner restore", "ok")])
            self.assertEqual(list(Path(d).iterdir()), [])                              # the probe directory is removed

    def test_dispatcher_that_drops_the_schema_fingerprint_is_flagged(self):
        from src.agents.learning import external_dispatch as real

        original = real.dispatch

        def dropping(services, payload):
            return original(services, {k: v for k, v in payload.items() if k != "schema_fingerprint"})

        with patch.object(real, "dispatch", dropping):
            finding = startup.check_learner_binding()
        self.assertEqual(finding.status, "warn")
        self.assertIn("fingerprint", finding.detail)

    def test_unusable_data_directory_is_a_warning_not_a_crash(self):
        with tempfile.TemporaryDirectory() as d:
            blocker = Path(d) / "file"
            blocker.write_text("not a directory")
            findings = startup.check_learner_persistence(blocker / "child")
            self.assertEqual([f.status for f in findings], ["warn", "warn"])
            self.assertEqual([f.name for f in findings], ["SLAI learner persistence", "SLAI learner restore"])
        self.assertEqual([f.status for f in startup.check_learner_persistence(None)], ["warn", "warn"])

    def test_a_failing_checkpoint_is_reported_as_a_persistence_failure(self):
        from src.agents.learning import external_dispatch as real
        original = real.dispatch

        def refusing(services, payload):
            if payload.get("op") == "checkpoint":
                return {"status": "error", "code": "io_error", "message": "permission denied"}
            return original(services, payload)

        with tempfile.TemporaryDirectory() as d, patch.object(real, "dispatch", refusing):
            findings = startup.check_learner_persistence(Path(d))
        self.assertEqual(findings[0].status, "warn")
        self.assertIn("permission denied", findings[0].detail)
        self.assertEqual(findings[1].detail, "not tested")


class EvaluationIsolation(unittest.TestCase):
    """F14: an evaluation never writes opponent models; each namespace and mode has its own store."""

    def config(self, **changes) -> BatchConfig:
        base = dict(games=2, sizes=(9,), opponents=("rookie",), mode="evaluate", samples=4, per_style=1, max_turns=4, think_ms=30000, memory_policy=True)
        return BatchConfig(**{**base, **changes})

    def opponents(self, store_dir: Path) -> int:
        db = store_dir / "chronos.sqlite3"
        if not db.exists():
            return 0
        con = sqlite3.connect(db)
        try:
            return con.execute("SELECT COUNT(*) FROM opponents").fetchone()[0]
        finally:
            con.close()

    def test_frozen_evaluation_leaves_opponent_models_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            report = run_batch(self.config(), Path(d))
            self.assertEqual(self.opponents(Path(d) / "default" / "evaluate"), 0)
            self.assertIn("frozen", report["evaluationScope"])
            self.assertEqual(report["config"]["opponent_adaptation"], None)          # the default is resolved by BatchConfig.adaptation(), not stored
            self.assertEqual(self.config().adaptation(), "frozen")

    def test_namespaces_are_isolated_and_change_the_run_identity(self):
        with tempfile.TemporaryDirectory() as d:
            a = run_batch(self.config(), Path(d))
            b = run_batch(self.config(namespace="other"), Path(d))
            self.assertNotEqual(a["runId"], b["runId"])
            self.assertTrue((Path(d) / "default" / "evaluate").is_dir())
            self.assertTrue((Path(d) / "other" / "evaluate").is_dir())

    def test_session_adaptation_adapts_in_memory_only(self):
        with tempfile.TemporaryDirectory() as d:
            report = run_batch(self.config(opponent_adaptation="session"), Path(d))
            self.assertIn("adapt in memory", report["evaluationScope"])
            self.assertEqual(self.opponents(Path(d) / "default" / "evaluate"), 0)

    def test_invalid_adaptation_and_namespaces_are_refused(self):
        for changes in ({"opponent_adaptation": "persist"}, {"opponent_adaptation": "nope"}, {"namespace": "../x"}, {"namespace": ""}, {"namespace": "a/b"}):
            with self.subTest(changes), self.assertRaises(ValueError):
                self.config(**changes).validate()
        self.config(mode="train", opponent_adaptation="persist").validate()
        self.assertEqual(self.config(mode="train").adaptation(), "persist")
        self.assertEqual(self.config(mode="off").brain_learning(), "off")

    def test_brain_config_knows_the_three_modes(self):
        self.assertEqual(tuple(OPPONENT_LEARNING), ("persist", "session", "off"))
        with tempfile.TemporaryDirectory() as d:
            brain, _ = make_brain(Path(d))
            self.assertEqual(brain.config.opponent_learning, "persist")
            with self.assertRaises(ValueError):
                SlaiBrain(brain.bridge, brain.learner, brain.tactics, brain.book, BrainConfig(opponent_learning="sometimes"))


class ApplicationRestore(unittest.TestCase):
    """F04 at the application: start-up and later lookups never trust a corrupt saved game, and never delete it."""

    def settings(self, base: Path):
        from applications.chronos.app import Settings
        return Settings(port=0, max_request_bytes=1024 * 1024, games_kept=40, max_auto_turns=60, max_turns=40, moves_per_turn=5, win_points=5, backups_kept=3, seed=7,
                        slai={"samples": 4, "per_style": 1, "style_bonus": 0.07, "override_margin": 0.12, "learning_min_episodes": 1, "learning_max_episodes": 2},
                        data_dir=base / "data", config_path=base / "none.yaml")

    def seed_games(self, data_dir: Path) -> None:
        from applications.chronos import rules as R
        from applications.chronos.match import Match, seats_for
        from applications.chronos.npc import Npc
        from applications.chronos.store import Store
        store = Store(data_dir)
        for mid in ("older-good", "newer-bad"):
            m = Match(mid, "player-npc", R.Rules(), seats_for("player-npc"))
            m.submit_plan(0, Npc("rookie", 1).plan(m.state, 0))
            store.save_match(m)
        bad = store.db.row("SELECT doc FROM matches WHERE id = 'newer-bad'")["doc"]
        doc = json.loads(bad)
        doc["pos"] = doc["pos"][:7]
        store.db.execute("UPDATE matches SET doc = ?, updated = updated + 100 WHERE id = 'newer-bad'", (json.dumps(doc),))
        store.close()

    def test_corrupt_newest_game_is_quarantined_and_the_next_one_restored(self):
        from applications.chronos.app import ChronosApp
        from applications.chronos.tests.support import ROOT
        with tempfile.TemporaryDirectory() as d:
            settings = self.settings(Path(d))
            settings.data_dir.mkdir(parents=True)
            self.seed_games(settings.data_dir)
            app = ChronosApp(settings, ROOT, bridge=SlaiBridge(enabled=()), start_agents=False)
            try:
                self.assertEqual(app.current, "older-good")
                self.assertEqual([q["id"] for q in app.quarantined], ["newer-bad"])
                self.assertIn("moved aside, not deleted", app.restored)
                self.assertEqual([r["key"] for r in app.store.quarantined("match")], ["newer-bad"])
                self.assertIsNotNone(app.current_match())
            finally:
                app.close()

    def test_opening_a_corrupt_game_by_id_quarantines_it_and_explains(self):
        from applications.chronos.app import ChronosApp, BadRequest, NotFound
        from applications.chronos.tests.support import ROOT
        with tempfile.TemporaryDirectory() as d:
            settings = self.settings(Path(d))
            settings.data_dir.mkdir(parents=True)
            app = ChronosApp(settings, ROOT, bridge=SlaiBridge(enabled=()), start_agents=False)
            try:
                self.assertIsNone(app.current)
                from applications.chronos import rules as R
                from applications.chronos.match import Match, seats_for
                good = Match("damaged", "player-npc", R.Rules(), seats_for("player-npc"))
                app.store.save_match(good)
                doc = good.to_json()
                doc["pos"][0] = doc["pos"][1]                                      # two pieces on one tile
                app.store.db.execute("UPDATE matches SET doc = ? WHERE id = 'damaged'", (json.dumps(doc),))
                with self.assertRaises(BadRequest) as ctx:
                    app.get("damaged")
                self.assertIn("moved aside", str(ctx.exception))
                self.assertEqual([r["key"] for r in app.store.quarantined("match")], ["damaged"])
                with self.assertRaises(NotFound):                                  # it cannot be opened again by mistake
                    app.get("damaged")
            finally:
                app.close()


if __name__ == "__main__":
    unittest.main()

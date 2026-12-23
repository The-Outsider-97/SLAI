"""Checklist pillar 5: jumps in level, forecasts that outlive the process, and scores that say what they leave out."""
from __future__ import annotations

import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.base.modules.forecast_journal import ForecastJournal
from src.agents.prediction import prediction_evaluation as pe
from src.agents.prediction.prediction_engine import PredictionEngine
from src.agents.prediction.utils.prediction_errors import ForecastNotFoundError, OutcomeConflictError, PredictionPersistenceError

ROOT = Path(__file__).resolve().parents[2]
START, STEP = 1_600_000_000.0, 3600.0


class Clock:
    now = START

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def request(values, model="ar_ridge", steps=1, target="load"):
    return {"target": {"target_id": target, "type": "continuous", "unit": "u"}, "horizon": {"steps": steps, "step_seconds": STEP},
            "data": {"observations": [{"observed_at": START + i * STEP, "value": float(v)} for i, v in enumerate(values)]},
            "model": {"id": model}}


def ask(engine, clock, values, **kw):
    clock.now = START + (len(values) - 1) * STEP
    return engine.predict("t", request(values, **kw))


def answer(engine, clock, forecast, value, revision=0):
    clock.now += STEP
    return engine.submit_outcome("t", {"forecast_id": forecast["forecast_id"], "target_id": "load", "observed_at": clock.now, "value": value,
                                       "revision": revision})


# ------------------------------------------------------------------ level shifts
@pytest.mark.parametrize("seed", range(5))
def test_a_lasting_jump_is_recognised_measured_and_followed(clock, seed):
    values = np.random.default_rng(seed).normal(10, 1, 110)
    values[100:] += 6
    out = ask(PredictionEngine(clock=clock), clock, values, model="auto")
    shift = out["diagnostics"]["level_shift"]
    assert abs(shift["size"] - 6) < 1.5
    assert shift["points_since"] in (9, 10, 11)
    assert abs(out["forecasts"][0]["point"] - 16) < 1.5
    assert any("jumped" in w for w in out["warnings"])


def test_a_single_outlier_a_trend_and_a_season_are_not_jumps(clock):
    rng, t = np.random.default_rng(3), np.arange(140)
    noise = rng.normal(0, 1, 140)
    outlier = 10 + noise
    outlier[130] += 15
    for values in (outlier, 10 + 0.5 * t + noise, 10 + 5 * np.sin(2 * np.pi * t / 12) + noise):
        assert "level_shift" not in ask(PredictionEngine(clock=clock), clock, values, model="auto")["diagnostics"]


def test_aligning_the_level_moves_history_and_backtest_targets_together():
    values = np.concatenate([np.zeros(6), np.full(4, 5.0)])
    lengths = (4, 5, 7)
    actuals = np.array([[0.0, 0.0, 5.0], [0.0, 5.0, 5.0], [5.0, 5.0, 5.0]])
    origins = pe.Origins(tuple(values[:n] for n in lengths), lengths, np.zeros(3), actuals, True)
    moved, aligned = pe.align_level(origins, values, pe.LevelShift(6, 5.0, 4))
    assert np.all(aligned == 5.0) and np.all(moved.actuals == 5.0) and all(np.all(h == 5.0) for h in moved.histories)
    assert np.all(origins.actuals[0, :2] == 0.0)


def test_health_reports_a_recent_jump(clock):
    engine, rng = PredictionEngine(clock=clock), np.random.default_rng(1)
    values = list(rng.normal(10, 1, 90))
    seen = []
    for i in range(60):
        forecast = ask(engine, clock, values)
        values.append(float(rng.normal(10, 1)) + (6 if i >= 30 else 0))
        answer(engine, clock, forecast, values[-1])
        seen.append(engine.get_predictive_health("t")["targets"][0]["alerts"])
    assert not any(seen[:30])
    assert any("level_shift" in alerts for alerts in seen[30:40])


# ------------------------------------------------------------------ journal
def test_health_outcomes_and_approved_calibrations_survive_a_restart(clock, tmp_path):
    path, rng = tmp_path / "journal.sqlite3", np.random.default_rng(0)
    values = list(rng.normal(10, 1, 80))
    engine = PredictionEngine(clock=clock, journal=ForecastJournal(path))
    for _ in range(25):
        forecast = ask(engine, clock, values)
        values.append(float(rng.normal(10, 1)))
        answer(engine, clock, forecast, values[-1])
    open_forecast = ask(engine, clock, values)
    calibration = engine.calibrate("t", request(values))["calibration"]
    engine.approve_calibration("t", calibration["artifact_id"], "reviewer")
    health = engine.get_predictive_health("t")
    engine.close()

    again = PredictionEngine(clock=clock, journal=ForecastJournal(path))
    assert again.get_predictive_health("t") == health
    assert again.get_prediction("t", {"forecast_id": forecast["forecast_id"]})["prediction"] == forecast
    assert answer(again, clock, open_forecast, 10.0)["state"] == "reconciled"
    clock.now -= STEP
    assert again.predict("t", {**request(values), "calibration_id": calibration["artifact_id"]})["status"] == "issued"
    again.close()


def test_a_killed_process_loses_nothing_it_had_answered(tmp_path):
    path = tmp_path / "journal.sqlite3"
    child = textwrap.dedent(f"""
        import os, time
        from src.agents.base.modules.forecast_journal import ForecastJournal
        from src.agents.prediction.prediction_engine import PredictionEngine
        engine, now = PredictionEngine(journal=ForecastJournal({str(path)!r})), time.time()
        out = engine.predict("t", {{"target": {{"target_id": "load", "type": "continuous", "unit": "u"}}, "horizon": {{"steps": 1, "step_seconds": 60}},
            "data": {{"observations": [{{"observed_at": now - (59 - i) * 60, "value": float(i % 7)}} for i in range(60)]}}, "model": {{"id": "naive"}}}})
        print("ID", out["forecast_id"], flush=True)
        os._exit(9)
    """)
    done = subprocess.run([sys.executable, "-c", child], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 9, done.stderr
    forecast_id = next(line.split()[1] for line in done.stdout.splitlines() if line.startswith("ID "))
    engine = PredictionEngine(journal=ForecastJournal(path))
    assert engine.get_prediction("t", {"forecast_id": forecast_id})["state"] == "pending"
    engine.close()


def test_an_issued_forecast_cannot_be_rewritten_and_tampering_is_noticed(clock, tmp_path):
    path = tmp_path / "journal.sqlite3"
    engine = PredictionEngine(clock=clock, journal=ForecastJournal(path))
    forecast = ask(engine, clock, np.random.default_rng(0).normal(10, 1, 60))
    engine.close()
    with sqlite3.connect(path) as db:
        with pytest.raises(sqlite3.DatabaseError, match="cannot be changed"):
            db.execute("UPDATE forecasts SET body='{}'")
        db.execute("DROP TRIGGER forecasts_frozen")
        db.execute("UPDATE forecasts SET body=replace(body, '\"load\"', '\"other\"')")
    again = PredictionEngine(clock=clock, journal=ForecastJournal(path))
    assert again.stats()["journal"]["damaged_rows"] == 1
    with pytest.raises(PredictionPersistenceError):
        again.get_prediction("t", {"forecast_id": forecast["forecast_id"]})
    again.close()


def test_a_corrected_outcome_is_a_new_revision_and_both_are_kept(clock, tmp_path):
    path = tmp_path / "journal.sqlite3"
    engine = PredictionEngine(clock=clock, journal=ForecastJournal(path))
    forecast = ask(engine, clock, np.random.default_rng(0).normal(10, 1, 60))
    answer(engine, clock, forecast, 10.0)
    clock.now -= STEP
    with pytest.raises(OutcomeConflictError):
        answer(engine, clock, forecast, 11.0)
    clock.now -= STEP
    assert answer(engine, clock, forecast, 11.0, revision=1)["result"] == "corrected"
    engine.close()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM outcomes").fetchone() == (2,)


def test_deletion_and_retention_remove_the_content(clock, tmp_path):
    path = tmp_path / "journal.sqlite3"
    engine = PredictionEngine(clock=clock, journal=ForecastJournal(path))
    values = np.random.default_rng(0).normal(10, 1, 60)
    first, second = ask(engine, clock, values), ask(engine, clock, values)
    engine.delete_prediction("t", {"forecast_id": first["forecast_id"]})
    engine.close()
    clock.now += engine.settings.persistence["ttl_seconds"] + 1
    again = PredictionEngine(clock=clock, journal=ForecastJournal(path))
    for forecast in (first, second):
        with pytest.raises(ForecastNotFoundError):
            again.get_prediction("t", {"forecast_id": forecast["forecast_id"]})
    again.close()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM forecasts").fetchone() == (0,)
        assert db.execute("SELECT forecast_id FROM deletions").fetchall() == [(first["forecast_id"],)]


def test_another_tenant_cannot_read_a_journalled_forecast(clock, tmp_path):
    engine = PredictionEngine(clock=clock, journal=ForecastJournal(tmp_path / "j.sqlite3"))
    forecast = ask(engine, clock, np.random.default_rng(0).normal(10, 1, 60))
    with pytest.raises(ForecastNotFoundError):
        engine.get_prediction("other", {"forecast_id": forecast["forecast_id"]})
    assert engine.get_predictive_health("other")["accounting"] == {}
    engine.close()


def test_scores_say_what_they_leave_out(clock):
    engine = PredictionEngine(clock=clock)
    values = np.random.default_rng(0).normal(10, 1, 60)
    forecast = ask(engine, clock, values, steps=3)
    ask(engine, clock, values[:3])  # too short: abstains
    clock.now = START + 60 * STEP
    engine.submit_outcome("t", {"forecast_id": forecast["forecast_id"], "target_id": "load", "observed_at": clock.now, "value": 10.0})
    clock.now += STEP + 1
    row = engine.get_predictive_health("t")["accounting"]["load"]
    assert (row["forecasts"], row["abstained"], row["steps_scored"], row["steps_overdue"], row["steps_not_due"]) == (2, 1, 1, 1, 1)


def test_the_agent_keeps_its_journal_where_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("SLAI_PREDICTION_JOURNAL", str(tmp_path / "agent.sqlite3"))
    factory = AgentFactory()
    try:
        agent = factory.create("prediction")
        import time
        now = time.time()
        body = {"target": {"target_id": "load", "type": "continuous", "unit": "u"}, "horizon": {"steps": 1, "step_seconds": 60},
                "data": {"observations": [{"observed_at": now - (59 - i) * 60, "value": float(i % 5)} for i in range(60)]}}
        assert agent.execute({"operation": "predict", "payload": body})["status"] == "success"
    finally:
        factory.shutdown()
    with sqlite3.connect(tmp_path / "agent.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM forecasts").fetchone() == (1,)

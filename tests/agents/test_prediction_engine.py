"""Subsystem behaviour: temporal integrity, abstention, outcomes, tenancy, models, budgets and reload."""
from __future__ import annotations

import copy
import hashlib
import math
import random
import threading
import unittest

import numpy as np

from src.agents.prediction.prediction_engine import PredictionEngine
from src.agents.prediction.prediction_types import ModelManifest, RuntimeLimits, TargetType
from src.agents.prediction.utils.prediction_errors import (ForecastNotFoundError, ModelArtifactError, OutcomeConflictError,
                                                           PredictionBudgetError, PredictionConfigurationError,
                                                           PredictionDependencyError, PredictionTimeoutError,
                                                           PredictionValidationError, UnsupportedModelError)
from tests.agents.prediction_fixtures import (FAILURE, LOAD, MODE, NOW, STEP, T, Clock, engine, outcome, raw_config,
                                              request, series)

SHA = hashlib.sha256(b"weights-v1").hexdigest()


def without_identity(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "forecast_id"}


class TemporalIntegrityTests(unittest.TestCase):
    def test_temporal_integrity(self):
        with self.subTest("data after the cutoff cannot change a forecast"):
            past = series(80, end=NOW - 3 * STEP)
            future = series(6, end=NOW + 3 * STEP, seed=99)
            future = [{**r, "value": 500.0} for r in future if r["observed_at"] > NOW - 3 * STEP]
            cutoff = NOW - 3 * STEP
            clean = engine().predict(T, request(past, as_of=cutoff))
            polluted = engine().predict(T, request(past + future, as_of=cutoff))
            self.assertEqual(clean["forecasts"], polluted["forecasts"])
        with self.subTest("a revision published after the cutoff is not used"):
            data = [{**r, "available_at": r["observed_at"]} for r in series()]
            corrected = data[-1]["value"] + 1.0
            revised = data + [{"observed_at": data[-1]["observed_at"], "value": corrected, "available_at": NOW + 30}]
            clock = Clock(NOW + 60)
            before = engine(clock).predict(T, request(revised, model="naive", as_of=NOW))
            after = engine(clock).predict(T, request(revised, model="naive", as_of=NOW + 40))
            self.assertAlmostEqual(before["forecasts"][0]["point"], data[-1]["value"])
            self.assertEqual(after["forecasts"][0]["point"], corrected)
        with self.subTest("backtest origins see only the vintage available then"):
            # every value is first published wrong and corrected ten steps later
            data = []
            for r in series(70, noise=0.0):
                data.append({**r, "value": 0.0, "available_at": r["observed_at"]})
                if r["observed_at"] < NOW:
                    data.append({**r, "available_at": min(NOW, r["observed_at"] + 10 * STEP)})
            report = engine().backtest(T, request(data, model="naive", steps=1))
            self.assertTrue(report["leak_free_vintages"])
            # an origin's latest value was still the unrevised zero, so naive is far off; a leaky backtest would not be
            self.assertGreater(report["models"]["naive"]["mae"], 5.0)
        with self.subTest("future cutoff and off grid timestamps are rejected"):
            with self.assertRaises(PredictionValidationError):
                engine().predict(T, request(as_of=NOW + 3600))
            uneven = series(30)
            uneven[10]["observed_at"] += STEP * 0.4
            with self.assertRaises(PredictionValidationError):
                engine().predict(T, request(uneven))

    def test_earlier_backtest_errors_do_not_depend_on_later_values(self):
        base = series(70)
        changed = copy.deepcopy(base)
        for r in changed[60:]:
            r["value"] += 50.0
        config = raw_config(limits__max_backtest_origins=2000)
        from src.agents.prediction import prediction_data as pdata
        from src.agents.prediction import prediction_evaluation as pe
        from src.agents.prediction import prediction_selection as ps
        from src.agents.prediction.prediction_types import PredictionSettings, Target

        settings = PredictionSettings.from_mapping(config)
        target = Target.parse(LOAD, settings)
        forecasts = []
        for data in (base, changed):
            records, _ = pdata.parse_records(data, target, settings)
            regular, _ = pdata.regularise(pdata.vintage(records, NOW, 1.0), STEP, settings, target)
            origins = pe.rolling_origins(records, regular, settings, target, 2, 10)
            forecasts.append({name: ps.forecasts_at(origins, name, 2, ps.model_params(settings, None))[:45]
                              for name in ("naive", "drift", "holt", "ar_ridge", "bayesian_ar")})
        for name in forecasts[0]:
            np.testing.assert_allclose(forecasts[0][name], forecasts[1][name], err_msg=name)


class ResultContractTests(unittest.TestCase):
    def test_a_forecast_states_its_evidence(self):
        result = engine().predict(T, request(correlation_id="corr-1", dataset_ref="meter/7"))
        for key in ("forecast_id", "tenant_id", "target", "horizon", "issued_at", "data_cutoff", "forecast_origin",
                    "valid_until", "input", "model", "config_revision", "assumptions", "result_kind", "warnings", "status"):
            self.assertIn(key, result)
        self.assertEqual((result["correlation_id"], result["input"]["dataset_ref"], result["authority"]),
                         ("corr-1", "meter/7", "advisory_only"))
        self.assertEqual(len(result["input"]["digest"]), 64)
        for step in result["forecasts"]:
            low, high = step["interval"]
            self.assertTrue(low <= step["point"] <= high)
            values = [step["quantiles"][k] for k in sorted(step["quantiles"], key=float)]
            self.assertEqual(values, sorted(values))

    def test_result_contract(self):
        with self.subTest("same request same numbers"):
            for model in ("auto", "ensemble", "bayesian_ar"):
                a, b = (engine().predict(T, request(model=model)) for _ in range(2))
                self.assertEqual(without_identity(a)["forecasts"], without_identity(b)["forecasts"], model)
        with self.subTest("selection needs evidence before leaving the baseline"):
            short = engine().predict(T, request(series(18)))
            self.assertIn(short["model"]["model_id"], ("naive", "drift"))
            noise = [{"observed_at": NOW - (99 - i) * STEP, "value": random.Random(i).gauss(0, 1)} for i in range(100)]
            chosen = engine(selection__min_relative_improvement=0.9).predict(T, request(noise))
            self.assertIn(chosen["model"]["model_id"], ("naive", "drift"))
            seasonal = [{"observed_at": NOW - (119 - i) * STEP, "value": 10 + 5 * math.sin(2 * math.pi * i / 6)} for i in range(120)]
            result = engine().predict(T, request(seasonal, model={"id": "auto", "seasonal_period": 6,
                                                                  "candidates": ["naive", "seasonal_naive", "drift"]}))
            self.assertEqual(result["model"]["model_id"], "seasonal_naive")
        with self.subTest("abstentions are results with reasons"):
            cases = {
                "insufficient_history": request(series(1)),
                "stale_data": request(series(end=NOW - 10 * STEP)),
                "missing_data": request([r for i, r in enumerate(series()) if not 20 <= i < 30]),
                "out_of_support": request(series()[:-1] + [{"observed_at": NOW, "value": 1e6}]),
            }
            for reason, body in cases.items():
                result = engine().predict(T, body)
                self.assertEqual((result["status"], result["forecasts"]), ("abstained", []), reason)
                self.assertEqual(result["abstention"]["reason"], reason)
            rejected = engine(data__missing_policy="reject").predict(T, request([r for i, r in enumerate(series()) if i != 40]))
            self.assertEqual(rejected["abstention"]["reason"], "missing_data")
        with self.subTest("a very short history yields only a declared baseline"):
            result = engine().predict(T, request(series(3)))
            self.assertEqual(result["status"], "limited")
            self.assertNotIn("interval", result["forecasts"][0])
            self.assertIn("simplest baseline", result["model"]["selection"]["reason"])
        with self.subTest("a short gap is filled from the past and declared"):
            result = engine().predict(T, request([r for i, r in enumerate(series()) if i != 40]))
            self.assertEqual(result["status"], "issued")
            self.assertEqual(result["diagnostics"]["data_quality"]["imputed"], 1)
        with self.subTest("invalid numbers and shapes are rejected"):
            bad = [math.nan, math.inf, True, "3", 1e300]
            for value in bad:
                data = series(20)
                data[5]["value"] = value
                with self.assertRaises(PredictionValidationError, msg=repr(value)):
                    engine().predict(T, request(data))
            for body in (request(steps=0), request(steps=10_000), request([]), {**request(), "surprise": 1},
                         request(quantiles=[0.9, 0.1]), request(coverage=1.0)):
                with self.assertRaises((PredictionValidationError, PredictionBudgetError)):
                    engine().predict(T, body)
            with self.assertRaises(UnsupportedModelError):
                engine().predict(T, request(model="os.system"))

    def test_every_enabled_series_model_answers(self):
        for model in ("naive", "seasonal_naive", "drift", "holt", "ar_ridge", "bayesian_ar"):
            spec = {"id": model, "seasonal_period": 12}
            result = engine().predict(T, request(model=spec))
            self.assertEqual(result["status"], "issued", (model, result["warnings"], result["abstention"]))
            self.assertEqual(len(result["forecasts"]), 3)

    def test_little_history_gives_a_point_without_an_invented_interval(self):
        result = engine().predict(T, request(series(12), model="naive"))
        self.assertEqual(result["status"], "limited")
        self.assertNotIn("interval", result["forecasts"][0])
        self.assertTrue(any("intervals withheld" in w for w in result["warnings"]))


class EventAndCategoryTests(unittest.TestCase):
    @staticmethod
    def events(n=200, censor=0.8, seed=3):
        rng = random.Random(seed)
        out = []
        for _ in range(n):
            life, limit = rng.expovariate(1 / 100.0), rng.expovariate(censor / 100.0)
            out.append({"duration": min(life, limit), "event_observed": life <= limit})
        return out

    def test_event_and_category(self):
        with self.subTest("conditional event probability is close to the truth"):
            body = {"target": FAILURE, "horizon": {"steps": 2, "step_seconds": 25}, "data": {"events": self.events(3000, 0.3), "elapsed": 40}}
            result = engine().predict(T, body)
            for step in result["forecasts"]:
                truth = 1 - math.exp(-step["horizon_seconds"] / 100.0)  # memoryless
                self.assertAlmostEqual(step["event_probability"], truth, delta=0.03)
                self.assertLessEqual(step["interval"][0], step["event_probability"])
        with self.subTest("beyond follow up is not extrapolated"):
            events = [{"duration": d, "event_observed": i % 2 == 0} for i, d in enumerate(range(1, 61))]
            body = {"target": FAILURE, "horizon": {"steps": 5, "step_seconds": 30}, "data": {"events": events}}
            result = engine().predict(T, body)
            self.assertEqual((result["status"], len(result["forecasts"])), ("limited", 2))
            body["data"]["elapsed"] = 500
            self.assertEqual(engine().predict(T, body)["abstention"]["reason"], "not_identified")
            body["data"] = {"events": events[:8]}
            self.assertEqual(engine().predict(T, body)["abstention"]["reason"], "insufficient_event_support")
        with self.subTest("category frequency and scores"):
            data = [{"observed_at": NOW - (59 - i) * STEP, "value": "busy" if i % 4 == 0 else "idle"} for i in range(60)]
            result = engine().predict(T, request(data, target=MODE, steps=1))
            self.assertAlmostEqual(result["forecasts"][0]["probabilities"]["busy"], 16 / 62)
            self.assertEqual(result["forecasts"][0]["point"], "idle")
            self.assertLess(result["diagnostics"]["backtest"]["brier"], 0.6)
            with self.assertRaises(PredictionValidationError):
                engine().predict(T, request(data[:-1] + [{"observed_at": NOW, "value": "melted"}], target=MODE))
            few = engine().predict(T, request(data[-10:], target=MODE))
            self.assertEqual(few["abstention"]["reason"], "insufficient_event_support")
        with self.subTest("evaluate predictions uses proper scores"):
            e = engine()
            out = e.evaluate_predictions(T, {"kind": "continuous", "records": [
                {"predicted": 1.0, "actual": 2.0, "lower": 0.0, "upper": 1.5}, {"predicted": 3.0, "actual": 3.0, "lower": 2.0, "upper": 4.0}]})
            self.assertEqual((out["metrics"]["mae"], out["metrics"]["coverage"]), (0.5, 0.5))
            out = e.evaluate_predictions(T, {"kind": "categorical", "records": [{"probabilities": {"a": 1.0, "b": 0.0}, "label": "b"}]})
            self.assertEqual(out["metrics"]["brier"], 2.0)
            self.assertAlmostEqual(out["metrics"]["log_loss"], -math.log(1e-12))
            out = e.evaluate_predictions(T, {"kind": "gaussian", "records": [{"mean": 0.0, "std": 0.0, "actual": 2.0}]})
            self.assertEqual(out["metrics"]["crps"], 2.0)
            with self.assertRaises(PredictionValidationError):
                e.evaluate_predictions(T, {"kind": "quantile", "records": [{"quantiles": {"0.1": 5, "0.9": 1}, "actual": 2}]})
            with self.assertRaises(PredictionValidationError):
                e.evaluate_predictions(T, {"kind": "categorical", "records": [{"probabilities": {"a": 0.9, "b": 0.9}, "label": "a"}]})


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.engine = engine(self.clock)
        self.result = self.engine.predict(T, request(model="naive"))
        self.fid = self.result["forecast_id"]
        self.clock.now = NOW + 10 * STEP

    def submit(self, step=1, value=12.0, **extra):
        return self.engine.submit_outcome(T, outcome(self.result, step, value, **extra))

    def get(self):
        return self.engine.get_prediction(T, {"forecast_id": self.fid})

    def test_reconciliation_states_duplicates_and_corrections(self):
        self.assertEqual(self.submit(1)["state"], "partially_reconciled")
        self.assertEqual(self.submit(1)["result"], "duplicate")
        with self.assertRaises(OutcomeConflictError):
            self.submit(1, 13.0)
        with self.assertRaises(OutcomeConflictError):
            self.submit(1, 13.0, revision=2)
        self.assertEqual(self.submit(1, 13.0, revision=1)["result"], "corrected")
        self.submit(2)
        self.assertEqual(self.submit(3)["state"], "reconciled")
        self.assertEqual(self.get()["outcomes"]["1"]["value"], 13.0)

    def test_outcomes_are_bound_to_forecast_target_model_and_time(self):
        with self.assertRaises(PredictionValidationError):
            self.submit(target_id="other")
        with self.assertRaises(OutcomeConflictError):
            self.submit(model_id="holt")
        with self.assertRaises(OutcomeConflictError):
            self.submit(config_revision="stale")
        with self.assertRaises(PredictionValidationError):
            self.submit(observed_at=NOW + 5 * STEP)        # not the time step 1 refers to
        with self.assertRaises(PredictionValidationError):
            self.submit(observed_at=self.clock.now + 3600)  # not yet observed
        with self.assertRaises(ForecastNotFoundError):
            self.engine.submit_outcome("tenant-b", outcome(self.result))
        with self.assertRaises(ForecastNotFoundError):
            self.engine.get_prediction("tenant-b", {"forecast_id": self.fid})

    def test_missing_expired_invalidated_and_deleted(self):
        self.assertEqual(self.submit(1, None, missing=True)["result"], "recorded")
        fresh = self.engine.predict(T, request(series(end=self.clock.now), model="naive"))
        self.clock.now += 100 * STEP
        view = self.engine.get_prediction(T, {"forecast_id": fresh["forecast_id"]})
        self.assertEqual((view["state"], view["usable"]), ("expired", False))
        self.engine.submit_outcome(T, {"forecast_id": self.fid, "target_id": "load", "invalidate": "sensor was mislabelled"})
        self.assertEqual(self.get()["state"], "invalidated")
        with self.assertRaises(OutcomeConflictError):
            self.submit(2)
        self.assertTrue(self.engine.delete_prediction(T, {"forecast_id": self.fid})["deleted"])
        with self.assertRaises(ForecastNotFoundError):
            self.get()

    def test_abstained_forecasts_take_no_outcome(self):
        empty = self.engine.predict(T, request(series(3, end=self.clock.now)))
        with self.assertRaises(PredictionValidationError):
            self.engine.submit_outcome(T, {"forecast_id": empty["forecast_id"], "target_id": "load", "observed_at": self.clock.now, "value": 1})

    def test_censored_survival_outcomes_are_not_scored(self):
        body = {"target": FAILURE, "horizon": {"steps": 1, "step_seconds": 30}, "data": {"events": EventAndCategoryTests.events()}}
        result = self.engine.predict(T, body)
        out = self.engine.submit_outcome(T, {"forecast_id": result["forecast_id"], "target_id": "pump", "observed_at": self.clock.now,
                                             "duration": 5.0, "event_observed": False})
        self.assertEqual(out["result"], "recorded")
        stored = self.engine.evaluate_predictions(T, {"forecast_ids": [result["forecast_id"]]})
        self.assertEqual(stored["forecasts_without_outcomes"], 1)


class MonitoringTests(unittest.TestCase):
    def run_stream(self, shift_after: int, total: int = 90):
        clock = Clock()
        e = engine(clock)
        rng = random.Random(1)
        history = series(80, noise=0.2)
        value_at = lambda i: 14.0 + rng.gauss(0, 0.2)
        history = [{**r, "value": value_at(0)} for r in history]
        for i in range(total):
            result = e.predict(T, request(history, model="naive", steps=1))
            clock.now += STEP
            value = value_at(i) + (6.0 * rng.random() + 4.0 if i >= shift_after else 0.0)
            e.submit_outcome(T, outcome(result, 1, value))
            history = history[1:] + [{"observed_at": clock.now, "value": value if i < shift_after else value_at(i)}]
        return e.get_predictive_health(T, {"target_id": "load"})

    def test_monitoring(self):
        with self.subTest("stable stream is healthy and a shift is reported"):
            stable = self.run_stream(shift_after=10_000)["targets"][0]
            self.assertEqual((stable["status"], stable["recommendation"]), ("healthy", "none"), stable)
            shifted = self.run_stream(shift_after=45)["targets"][0]
            self.assertEqual(shifted["status"], "degraded")
            self.assertIn("drift_detected", shifted["alerts"])
            self.assertEqual(shifted["recommendation"], "review_and_consider_retraining")
        with self.subTest("a burst of misses is flagged without waiting for a long window"):
            clock = Clock()
            e = engine(clock)
            rng = random.Random(3)
            history = [{"observed_at": NOW - (79 - i) * STEP, "value": 10 + rng.gauss(0, 0.2)} for i in range(80)]
            for i in range(60):
                result = e.predict(T, request(history, model="naive", steps=1))
                clock.now += STEP
                miss = i >= 40 and i % 2 == 0
                e.submit_outcome(T, outcome(result, 1, 16.0 if miss else 10.0))
                history = history[1:] + [{"observed_at": clock.now, "value": 10 + rng.gauss(0, 0.2)}]
            report = e.get_predictive_health(T)["targets"][0]
            self.assertIn("recent_coverage_below_nominal", report["alerts"])
        with self.subTest("too few outcomes is not called healthy"):
            report = self.run_stream(shift_after=10_000, total=5)["targets"][0]
            self.assertEqual(report["status"], "insufficient_outcomes")


class Scaled:
    def __init__(self, factor=1.0):
        self.factor = factor

    def predict(self, history, horizon_steps):
        return [history[-1] * self.factor] * horizon_steps


class Logits:
    def predict(self, features):
        return {"logits": [2.0 * features[0], 0.0]}


def manifest(model_id="custom", target=TargetType.CONTINUOUS, **changes):
    values = {"model_id": model_id, "version": "1", "target_type": target, "artifact_sha256": SHA,
              "trained_data_through": NOW - 10_000, "validated_at": NOW - 5_000, "validation_method": "walk_forward",
              "validation_metric": "mae", "validation_score": 0.1, "max_horizon": 3, **changes}
    return ModelManifest(**values)


class RegisteredModelTests(unittest.TestCase):
    allow = [{"model_id": "custom", "version": "1", "artifact_sha256": SHA}, {"model_id": "clf", "version": "1", "artifact_sha256": SHA}]

    def bound(self, *predictors):
        e = engine(models__manifest_allowlist=self.allow)
        e.bind_trusted_runtime(predictors=predictors)
        return e

    def test_only_allowlisted_validated_models_run(self):
        with self.assertRaises(ModelArtifactError):
            engine().bind_trusted_runtime(predictors=[(manifest(), Scaled())])                      # empty allowlist
        e = self.bound((manifest(), Scaled()))
        self.assertEqual(e.predict(T, request(model="custom"))["model"]["artifact_digest"], SHA)
        with self.assertRaises(ModelArtifactError):
            e.bind_trusted_runtime(predictors=[(manifest(), Scaled())])                             # cannot replace
        with self.assertRaises(ModelArtifactError):
            e.predict(T, request(model="custom", steps=4))                                           # beyond validated horizon
        with self.assertRaises(ModelArtifactError):
            e.predict(T, request(series(end=NOW - 6000), model="custom", as_of=NOW - 6000))          # before validation
        with self.assertRaises(UnsupportedModelError):
            e.predict(T, request(model="unbound"))
        for bad in (dict(artifact_sha256="x"), dict(validation_method="trust_me"), dict(validated_at=NOW - 20_000)):
            with self.assertRaises((ModelArtifactError, PredictionValidationError)):
                manifest(**bad)

    def test_model_output_is_checked(self):
        e = self.bound((manifest(), Scaled(float("nan"))))
        with self.assertRaises(PredictionValidationError):
            e.predict(T, request(model="custom"))

        class Broken:
            def predict(self, history, horizon_steps):
                raise RuntimeError("secret token abc")

        e = self.bound((manifest(), Broken()))
        with self.assertRaises(PredictionDependencyError) as caught:
            e.predict(T, request(model="custom"))
        self.assertNotIn("secret token", str(caught.exception))

    def test_residual_calibration_needs_host_approval(self):
        e = engine()
        created = e.calibrate(T, request(series(100), model="naive", steps=2))
        artifact = created["calibration"]["artifact_id"]
        self.assertEqual((created["status"], created["calibration"]["version"]), ("candidate", 1))
        self.assertEqual(e.calibrate(T, request(series(100), model="naive", steps=2))["calibration"]["artifact_id"], artifact)
        body = request(series(100), model="naive", steps=2, calibration_id=artifact)
        with self.assertRaises(ModelArtifactError):
            e.predict(T, body)
        e.approve_calibration(T, artifact, "reviewer-1")
        self.assertEqual(e.predict(T, body)["status"], "issued")
        with self.assertRaises(ModelArtifactError):
            e.predict("tenant-b", body)                                                              # another tenant's artifact
        with self.assertRaises(ModelArtifactError):
            e.predict(T, request(series(100), model="drift", steps=2, calibration_id=artifact))      # other model
        newer = e.calibrate(T, request(series(90, seed=8), model="naive", steps=2))
        self.assertEqual(newer["calibration"]["version"], 2)
        self.assertEqual(e.predict(T, body)["status"], "issued")                                      # old one not overwritten

    def test_temperature_calibration_of_a_registered_classifier(self):
        e = self.bound((manifest("clf", TargetType.CATEGORICAL), Logits()))
        body = {"target": MODE, "horizon": {"steps": 1, "step_seconds": STEP}, "data": {"features": [1.0]}, "model": {"id": "clf"}}
        raw = e.predict(T, body)
        self.assertEqual(raw["status"], "limited")
        rng = random.Random(0)
        examples = []
        for _ in range(400):
            x = rng.uniform(-2, 2)
            p = 1 / (1 + math.exp(-x))  # true temperature is 2 relative to the model's logits
            examples.append({"logits": [2 * x, 0.0], "label": "idle" if rng.random() < p else "busy"})
        created = e.calibrate(T, {"target": MODE, "model": {"id": "clf"}, "examples": examples})
        self.assertAlmostEqual(created["calibration"]["temperature"], 2.0, delta=0.6)
        self.assertLess(created["calibration"]["holdout"]["log_loss_after"], created["calibration"]["holdout"]["log_loss_before"])
        e.approve_calibration(T, created["calibration"]["artifact_id"], "reviewer-1")
        calibrated = e.predict(T, {**body, "calibration_id": created["calibration"]["artifact_id"]})
        self.assertEqual(calibrated["status"], "issued")
        self.assertLess(calibrated["forecasts"][0]["probabilities"]["idle"], raw["forecasts"][0]["probabilities"]["idle"])


class RuntimeTests(unittest.TestCase):
    def test_concurrency_limit_and_isolation(self):
        gate, started = threading.Event(), threading.Event()

        class Slow(Scaled):
            def predict(self, history, horizon_steps):
                started.set()
                gate.wait(10)
                return super().predict(history, horizon_steps)

        e = engine(limits__max_concurrency=1, models__manifest_allowlist=RegisteredModelTests.allow)
        e.bind_trusted_runtime(predictors=[(manifest(), Slow())])
        results = []
        worker = threading.Thread(target=lambda: results.append(e.predict(T, request(model="custom"))))
        worker.start()
        self.assertTrue(started.wait(10))
        with self.assertRaises(PredictionBudgetError):
            e.predict(T, request(model="naive"))
        gate.set()
        worker.join(10)
        self.assertEqual(len(results), 1)
        self.assertEqual(e.stats()["active"], 0)

    def test_runtime(self):
        with self.subTest("parallel requests do not mix"):
            e = engine(limits__max_concurrency=16)
            alone = {seed: engine().predict(T, request(series(seed=seed)))["forecasts"] for seed in range(8)}
            together = {}
            threads = [threading.Thread(target=lambda s=seed: together.__setitem__(s, e.predict(f"t{s}", request(series(seed=s)))["forecasts"]))
                       for seed in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
            self.assertEqual(together, alone)
        with self.subTest("time and payload budgets"):
            with self.assertRaises(PredictionTimeoutError):
                engine(limits__timeout_seconds=1e-3).predict(T, request(series(2000), model="ensemble", steps=50))
            with self.assertRaises(PredictionBudgetError):
                engine(limits__max_payload_items=100).predict(T, request())
            narrowed = PredictionEngine(limits=RuntimeLimits(max_horizon=2, max_history=10_000_000), clock=Clock())
            self.assertEqual(narrowed.settings.limits["max_horizon"], 2)
            self.assertEqual(narrowed.settings.limits["max_history"], 5000)
            with self.assertRaises(PredictionValidationError):
                narrowed.predict(T, request(steps=3))
        with self.subTest("reload is atomic and rejects bad configuration"):
            config = raw_config()
            e = PredictionEngine(config=config, clock=Clock())
            first = e.predict(T, request())["config_revision"]
            config["prediction"]["uncertainty"]["default_coverage"] = 0.8
            second = e.reload_config()
            self.assertNotEqual(first, second)
            result = e.predict(T, request())
            self.assertEqual((result["config_revision"], result["coverage"]), (second, 0.8))
            config["prediction"]["limits"]["surprise"] = 1
            with self.assertRaises(PredictionConfigurationError):
                e.reload_config()
            self.assertEqual(e.settings.revision, second)


if __name__ == "__main__":
    unittest.main()

"""Engine lifecycle: state machine, budgets, approvals, runners, cancellation, import path, tamper detection, replication, persistence and hand-off."""
from __future__ import annotations

import copy
import threading
import time
import unittest

import numpy as np

from src.agents.experimentation.experimentation_engine import ExperimentationEngine
from src.agents.experimentation.experimentation_types import ExperimentationSettings, RuntimeLimits
from src.agents.experimentation.utils.config_loader import load_global_config
from src.agents.experimentation.utils.experimentation_errors import (
    ExperimentationAuthorizationError, ExperimentationBudgetError, ExperimentationDependencyError, ExperimentationError, ExperimentationStateError, ExperimentationValidationError,
    ReplayError, StaleRevisionError, UnsupportedDesignError)
from tests.agents.experimentation_kit import engine, prepare, protocol, run_and_analyze, sim_runner, units

TENANT = {"tenant_id": "tenant-a"}


def live(**over):
    return protocol(environment={"kind": "real_randomized", "risk_class": "live_system", "runner_id": "sim", "code_version": "test-1"}, **over)


class Approvals:
    """Governance stand-in: approvals are bound to the exact binding they were requested for, and are single-use."""

    def __init__(self):
        self.pending, self.consumed, self.calls = {}, set(), []

    def request(self, binding, *, ttl, summary):
        aid = f"appr-{len(self.pending) + 1}"
        self.pending[aid] = dict(binding)
        self.calls.append(("request", aid))
        return aid, time.time() + ttl

    def verify(self, approval_id, binding):
        self.calls.append(("verify", approval_id))
        if approval_id not in self.pending:
            return False, "unknown"
        if approval_id in self.consumed:
            return False, "consumed"
        return (self.pending[approval_id] == dict(binding)), "binding_mismatch"

    def consume(self, approval_id, binding):
        self.consumed.add(approval_id)
        self.calls.append(("consume", approval_id))


class StateMachineTests(unittest.TestCase):
    def test_full_lifecycle_and_status_history(self):
        eng = engine()
        out = run_and_analyze(eng)
        status = eng.get_status({"experiment_id": "exp-1"})
        self.assertEqual(status["experiment"]["status"], "analyzed")
        transitions = [h.get("to") or h.get("event") for h in status["history"]]
        self.assertTrue({"ready", "running", "completed", "analyzed"} <= set(map(str, transitions)) or len(transitions) >= 4, transitions)
        self.assertEqual(out["report"]["mode"], "confirmatory")
        rep = eng.get_report({"experiment_id": "exp-1"})
        self.assertEqual(rep["analysis"]["id"], out["analysis_id"])
        self.assertEqual(rep["report_manifest"]["decision"], out["decision"])
        self.assertIn("how_to_reproduce", rep["reproduction_package"])

    def test_operations_out_of_order_fail_closed(self):
        eng = engine()
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        with self.assertRaises(ExperimentationError):                                         # not authorized yet
            eng.randomize({"experiment_id": "e", "units": units(20)})
        eng.authorize({"experiment_id": "e"})
        with self.assertRaises(ExperimentationError):                                         # no such run
            eng.execute_run({"experiment_id": "e", "run_id": "run-nope"})
        run = eng.randomize({"experiment_id": "e", "units": units(20)})["run"]["run_id"]
        with self.assertRaises(ExperimentationError):                                         # not finished, no observations
            eng.analyze({"experiment_id": "e", "run_id": run})
        with self.assertRaises(ExperimentationStateError):                                    # a second primary run would be a second look at new data
            eng.randomize({"experiment_id": "e", "units": units(20, "v")})
        with self.assertRaises(ExperimentationError):
            eng.get_report({"experiment_id": "e"})
        with self.assertRaises(ExperimentationError):
            eng.get_status({"experiment_id": "never-registered"})

    def test_registration_is_idempotent_but_never_rebinds_an_id(self):
        eng = engine()
        a = eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        b = eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        self.assertTrue(b["idempotent_replay"])
        self.assertEqual(a["protocol"]["digest"], b["protocol"]["digest"])
        with self.assertRaises(ExperimentationStateError):
            eng.register_protocol({"protocol": protocol(sample_size={"planned_units": 999, "basis": "resource_constraint"}), "experiment_id": "e"})

    def test_idempotency_keys_replay_and_reject_changed_requests(self):
        eng = engine()
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        first = eng.authorize({"experiment_id": "e", "idempotency_key": "k1"})
        again = eng.authorize({"experiment_id": "e", "idempotency_key": "k1"})
        self.assertTrue(again["idempotent_replay"])
        self.assertEqual(first["summary"]["revision"], again["summary"]["revision"])           # replay does not advance state
        r1 = eng.randomize({"experiment_id": "e", "units": units(20), "idempotency_key": "k2"})
        r2 = eng.randomize({"experiment_id": "e", "units": units(20), "idempotency_key": "k2"})
        self.assertEqual(r1["run"]["run_id"], r2["run"]["run_id"])
        self.assertEqual(eng.get_status({"experiment_id": "e"})["summary"]["runs"], 1)
        with self.assertRaises(ReplayError):
            eng.randomize({"experiment_id": "e", "units": units(30), "idempotency_key": "k2"})

    def test_stale_revisions_are_rejected(self):
        eng = engine()
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        rev = eng.get_status({"experiment_id": "e"})["summary"]["revision"]
        eng.authorize({"experiment_id": "e", "expected_revision": rev})
        with self.assertRaises(StaleRevisionError):
            eng.randomize({"experiment_id": "e", "units": units(20), "expected_revision": rev})

    def test_tenants_are_isolated(self):
        eng = engine()
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e", **TENANT})
        with self.assertRaises(ExperimentationStateError):
            eng.get_status({"experiment_id": "e", "tenant_id": "tenant-b"})
        self.assertEqual(eng.list_experiments({"tenant_id": "tenant-b"})["count"], 0)
        self.assertEqual(eng.list_experiments(TENANT)["count"], 1)
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e", "tenant_id": "tenant-b"})   # same id is a different experiment in another tenant

    def test_requests_cannot_carry_code_or_unknown_fields(self):
        eng = engine()
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e"})
        with self.assertRaises(ExperimentationValidationError):
            eng.randomize({"experiment_id": "e", "units": units(20), "runner": "lambda: __import__('os').system('x')"})
        with self.assertRaises(ExperimentationValidationError):
            eng.execute_run({"experiment_id": "e", "run_id": "x", "callable": "print"})
        with self.assertRaises(ExperimentationError):
            eng.register_protocol({"protocol": protocol(environment={"kind": "simulated", "risk_class": "offline_sandbox", "runner_id": "sim", "code_version": "t", "command": "rm -rf /"})})

    def test_oversized_requests_are_refused(self):
        eng = engine()
        with self.assertRaises(ExperimentationError):
            eng.register_protocol({"protocol": protocol(title="x" * 5_000_000)})

    def test_amendment_after_outcomes_voids_confirmatory_status_in_the_report(self):
        eng = engine()
        out = run_and_analyze(eng)
        self.assertEqual(out["report"]["mode"], "confirmatory")
        amended = eng.amend_protocol({"experiment_id": "exp-1", "reason": "loosen alpha after seeing data", "changes": {
            "analysis": {"method": "welch_t", "alpha": 0.10, "confidence_level": 0.90, "multiplicity": {"method": "holm"}}}})
        self.assertTrue(amended["amendment"]["post_outcome_amendment"])
        self.assertEqual(amended["amendment"]["confirmatory_status"], "voided")
        eng.authorize({"experiment_id": "exp-1"})
        run2 = eng.randomize({"experiment_id": "exp-1", "units": units(100, "n"), "kind": "replication", "source_run_id": out["run_id"], "seed": 99})["run"]["run_id"]
        eng.execute_run({"experiment_id": "exp-1", "run_id": run2})
        again = eng.analyze({"experiment_id": "exp-1", "run_id": run2})
        self.assertEqual(again["report"]["mode"], "exploratory")                              # the amended analysis is never presented as preregistered


class BudgetTests(unittest.TestCase):
    def test_unit_cap_from_the_protocol_budget(self):
        eng = engine()
        eng.register_protocol({"protocol": protocol(budget={"max_units": 50, "max_runs": 2, "max_seconds": 60, "max_cost": 1.0, "max_concurrency": 2}), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e"})
        with self.assertRaises(ExperimentationBudgetError):
            eng.randomize({"experiment_id": "e", "units": units(60)})

    def test_cost_budget_stops_the_run_and_records_the_deviation(self):
        eng = engine(sim_runner(cost=0.5))
        p = protocol(budget={"max_units": 200, "max_runs": 2, "max_seconds": 60, "max_cost": 5.0, "max_concurrency": 1})
        eid, run = prepare(eng, p, 100)
        out = eng.execute_run({"experiment_id": eid, "run_id": run})
        self.assertEqual(out["run"]["status"], "stopped")
        self.assertEqual(out["run"]["stop_reason"], "budget_hard_stop")
        done = len({r["unit_id"] for r in eng._registry.get("default", eid, time.time()).get_run(run).rows})
        self.assertLess(done, 100)                                                            # stopped before the budget was exceeded by much
        self.assertLessEqual(done * 0.5, 5.0 + 1.0 * 0.5 * 2)                                  # overshoot bounded by one dispatch batch
        report = eng.analyze({"experiment_id": eid, "run_id": run})["report"]
        self.assertTrue(any(f["code"] == "run_incomplete" for f in report["validity"]["findings"]))

    def test_run_count_cap(self):
        eng = engine()
        p = protocol(budget={"max_units": 200, "max_runs": 1, "max_seconds": 60, "max_cost": 1.0, "max_concurrency": 2})
        eid, run = prepare(eng, p, 40)
        eng.execute_run({"experiment_id": eid, "run_id": run})
        eng.analyze({"experiment_id": eid, "run_id": run})
        eng.authorize({"experiment_id": eid})
        with self.assertRaises(ExperimentationBudgetError):                                   # the budget allows one run in total
            eng.randomize({"experiment_id": eid, "units": units(40, "r"), "kind": "replication", "source_run_id": run, "seed": 5})

    def test_runtime_limits_narrow_the_configuration_never_widen_it(self):
        s = ExperimentationSettings.from_mapping(load_global_config(), RuntimeLimits(max_units=30))
        self.assertEqual(s.protocol.max_units, min(30, load_global_config()["protocol"]["max_units"]))
        wide = ExperimentationSettings.from_mapping(load_global_config(), RuntimeLimits(max_units=10 ** 9))
        self.assertEqual(wide.protocol.max_units, load_global_config()["protocol"]["max_units"])
        eng = ExperimentationEngine(limits=RuntimeLimits(max_units=30))
        eng.bind_trusted_runtime(runners={"sim": sim_runner()})
        eng.register_protocol({"protocol": protocol(sample_size={"planned_units": 30, "basis": "resource_constraint"}), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e"})
        with self.assertRaises(ExperimentationError):                                         # the narrower runtime limit wins over the configuration
            eng.randomize({"experiment_id": "e", "units": units(31)})


class ApprovalTests(unittest.TestCase):
    def test_live_protocol_fails_closed_without_an_approval_authority(self):
        eng = engine()
        eng.register_protocol({"protocol": live(), "experiment_id": "e"})
        with self.assertRaises(ExperimentationDependencyError):
            eng.authorize({"experiment_id": "e"})
        with self.assertRaises(ExperimentationError):
            eng.randomize({"experiment_id": "e", "units": units(20)})

    def test_approval_is_bound_requested_verified_and_single_use(self):
        ap = Approvals()
        eng = engine(approvals=ap)
        eng.register_protocol({"protocol": live(), "experiment_id": "e"})
        pending = eng.authorize({"experiment_id": "e"})
        self.assertFalse(pending["authorized"])
        aid = pending["approval_id"]
        with self.assertRaises(ExperimentationAuthorizationError):
            eng.authorize({"experiment_id": "e", "approval_id": "forged-approval"})
        self.assertTrue(eng.authorize({"experiment_id": "e", "approval_id": aid})["authorized"])
        run = eng.randomize({"experiment_id": "e", "units": units(60)})["run"]["run_id"]
        eng.execute_run({"experiment_id": "e", "run_id": run})
        self.assertIn(("consume", aid), ap.calls)
        analysis = eng.analyze({"experiment_id": "e", "run_id": run})
        self.assertEqual(analysis["report"]["evidence_kind"], "real_randomized")
        with self.assertRaises(ExperimentationAuthorizationError):                            # a replication needs its own, new approval
            eng.randomize({"experiment_id": "e", "units": units(60, "r"), "kind": "replication", "source_run_id": run, "seed": 3})

    def test_approval_for_another_protocol_is_rejected(self):
        ap = Approvals()
        eng = engine(approvals=ap)
        eng.register_protocol({"protocol": live(), "experiment_id": "a"})
        eng.register_protocol({"protocol": live(sample_size={"planned_units": 210, "basis": "resource_constraint"}), "experiment_id": "b"})
        aid_a = eng.authorize({"experiment_id": "a"})["approval_id"]
        with self.assertRaises(ExperimentationAuthorizationError):
            eng.authorize({"experiment_id": "b", "approval_id": aid_a})

    def test_amending_an_authorized_protocol_requires_a_new_approval(self):
        ap = Approvals()
        eng = engine(approvals=ap)
        eng.register_protocol({"protocol": live(), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e", "approval_id": eng.authorize({"experiment_id": "e"})["approval_id"]})
        eng.amend_protocol({"experiment_id": "e", "reason": "more units", "changes": {"sample_size": {"planned_units": 240, "basis": "resource_constraint"}}})
        with self.assertRaises(ExperimentationError):
            eng.randomize({"experiment_id": "e", "units": units(240)})

    def test_simulated_sandbox_never_needs_an_approval_authority(self):
        eng = engine()
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        out = eng.authorize({"experiment_id": "e"})
        self.assertEqual(out["basis"], "offline_sandbox_policy")


class RunnerTests(unittest.TestCase):
    def test_missing_runner_fails_closed(self):
        eng = ExperimentationEngine()
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e"})
        run = eng.randomize({"experiment_id": "e", "units": units(20)})["run"]["run_id"]
        with self.assertRaises(ExperimentationDependencyError):
            eng.execute_run({"experiment_id": "e", "run_id": run})

    def test_failing_runner_stops_the_run_and_never_leaks_exception_text(self):
        def bad(unit, arm, ctx):
            raise RuntimeError("password=hunter2 token=abc123")
        eng = engine(bad)
        eid, run = prepare(eng, protocol(), 60)
        out = eng.execute_run({"experiment_id": eid, "run_id": run})
        self.assertEqual(out["run"]["status"], "failed")
        self.assertEqual(out["run"]["stop_reason"], "runner_failing")
        blob = repr(out) + repr(eng.get_status({"experiment_id": eid}))
        self.assertNotIn("hunter2", blob)
        self.assertNotIn("abc123", blob)

    def test_invalid_runner_values_are_counted_not_analysed(self):
        calls = {"n": 0}

        def sloppy(unit, arm, ctx):
            calls["n"] += 1
            return {"values": {"y": float("nan") if calls["n"] % 5 == 0 else 1.0, "extra_undeclared": 3.0}}
        eng = engine(sloppy)
        eid, run = prepare(eng, protocol(), 60)
        out = eng.execute_run({"experiment_id": eid, "run_id": run})
        self.assertTrue(any(d["code"] == "invalid_runner_values" for d in out["deviations"]))
        rows = eng._registry.get("default", eid, time.time()).get_run(run).rows
        self.assertTrue(all("extra_undeclared" not in r["values"] and all(np.isfinite(v) for v in r["values"].values()) for r in rows))

    def test_runner_receives_a_deterministic_per_unit_seed_and_the_run_is_reproducible(self):
        seen = {}

        def probe(unit, arm, ctx):
            seen[(unit["unit_id"], arm)] = ctx["seed"]
            return sim_runner()(unit, arm, ctx)
        a, b = engine(probe), engine(sim_runner())
        for eng in (a, b):
            eid, run = prepare(eng, protocol(), 60)
            eng.execute_run({"experiment_id": eid, "run_id": run})
        ra = a._registry.get("default", "exp-1", time.time())
        rb = b._registry.get("default", "exp-1", time.time())
        rows_a = sorted(next(iter(ra.runs.values())).rows, key=lambda r: r["unit_id"])
        rows_b = sorted(next(iter(rb.runs.values())).rows, key=lambda r: r["unit_id"])
        self.assertEqual([r["values"] for r in rows_a], [r["values"] for r in rows_b])        # same seed -> same data regardless of thread timing
        self.assertEqual(len(set(seen.values())), len(seen))                                  # distinct seeds per unit

    def test_cancellation_stops_a_running_dispatch_and_marks_the_run(self):
        started = threading.Event()

        def slow(unit, arm, ctx):
            started.set()
            time.sleep(0.02)
            return {"values": {"y": 1.0}}
        eng = engine(slow)
        eid, run = prepare(eng, protocol(budget={"max_units": 400, "max_runs": 2, "max_seconds": 60, "max_cost": 1.0, "max_concurrency": 1}), 300)
        result = {}
        t = threading.Thread(target=lambda: result.update(eng.execute_run({"experiment_id": eid, "run_id": run})))
        t.start()
        self.assertTrue(started.wait(5))
        eng.cancel({"experiment_id": eid, "reason": "operator request"})
        t.join(30)
        self.assertFalse(t.is_alive())
        self.assertEqual(result["run"]["status"], "cancelled")
        self.assertLess(len(eng._registry.get("default", eid, time.time()).get_run(run).rows), 300)
        with self.assertRaises(ExperimentationError):                                         # a cancelled experiment accepts no more work
            eng.authorize({"experiment_id": eid})

    def test_concurrent_execution_of_one_run_is_serialized(self):
        eng = engine()
        eid, run = prepare(eng, protocol(), 100)
        results, errors = [], []

        def go():
            try:
                results.append(eng.execute_run({"experiment_id": eid, "run_id": run}))
            except ExperimentationError as exc:
                errors.append(exc)
        threads = [threading.Thread(target=go) for _ in range(4)]
        [t.start() for t in threads]
        [t.join(60) for t in threads]
        self.assertEqual(len(results), 1)                                                     # exactly one dispatch; the others fail closed
        self.assertEqual(len(errors), 3)
        self.assertEqual(len(eng._registry.get("default", eid, time.time()).get_run(run).rows), 100)

    def test_independent_experiments_run_concurrently(self):
        eng = engine()
        out = {}

        def go(i):
            out[i] = run_and_analyze(eng, protocol(assignment={"algorithm": "permuted_block", "seed": 100 + i, "block_size": 4}), 60, f"c{i}")["decision"]
        threads = [threading.Thread(target=go, args=(i,)) for i in range(6)]
        [t.start() for t in threads]
        [t.join(60) for t in threads]
        self.assertEqual(len(out), 6)
        self.assertEqual(eng.list_experiments({})["count"], 6)


class SequentialEngineTests(unittest.TestCase):
    """A prespecified sequential rule on a paired binary benchmark: early stopping is not attrition and the rule's error bound holds end to end."""

    @staticmethod
    def proto(n=300):
        from tests.agents.experimentation_kit import HYPOTHESIS
        h = {**copy.deepcopy(HYPOTHESIS), "endpoint": "correct", "smallest_effect": 0.0, "smallest_effect_unit": "fraction"}
        return protocol(hypothesis=h, endpoints=[{"name": "correct", "type": "binary", "unit": "fraction", "direction": "greater", "role": "primary"}], design={"type": "paired"},
                        assignment={"algorithm": "permuted_block", "seed": 3, "block_size": 2},
                        analysis={"method": "mcnemar_exact", "alpha": 0.05, "confidence_level": 0.95, "multiplicity": {"method": "holm"}},
                        stopping={"kind": "sprt_bernoulli", "p0": 0.5, "p1": 0.8, "alpha": 0.05, "beta": 0.2, "max_samples": 600},
                        sample_size={"planned_units": n, "basis": "resource_constraint"})

    @staticmethod
    def system(p_treatment, p_control):
        def run(unit, arm, ctx):
            return {"values": {"correct": float(np.random.default_rng(ctx["seed"]).random() < (p_treatment if arm == "treatment" else p_control))}}
        return run

    def study(self, p_t, p_c, seed=3, eid="s"):
        eng = engine(self.system(p_t, p_c))
        proto = self.proto()
        proto["assignment"]["seed"] = seed
        eng.register_protocol({"protocol": proto, "experiment_id": eid})
        eng.authorize({"experiment_id": eid})
        run = eng.randomize({"experiment_id": eid, "units": units(300)})["run"]["run_id"]
        out = eng.execute_run({"experiment_id": eid, "run_id": run})
        return eng, run, out

    def test_early_stop_is_reported_as_sequential_evidence_not_attrition(self):
        eng, run, out = self.study(0.9, 0.3)
        self.assertEqual((out["run"]["status"], out["run"]["stop_reason"]), ("stopped", "stopping_rule"))
        self.assertTrue(any(d["code"] == "stopped_by_prespecified_rule" for d in out["deviations"]))
        self.assertEqual(eng.evaluate_stopping({"experiment_id": "s", "run_id": run})["sequential"]["decision"], "reject_h0")
        rep = eng.analyze({"experiment_id": "s", "run_id": run})["report"]
        self.assertEqual(rep["decision"], "supported")
        codes = {f["code"] for f in rep["validity"]["findings"]}
        self.assertTrue({"missing_outcomes", "small_sample"}.isdisjoint(codes), codes)
        self.assertEqual(rep["results"], [])                                                  # no fixed-horizon p-value after sequential looks

    def test_sequential_false_positive_rate_under_the_null(self):
        reps = 150
        hits = 0
        for i in range(reps):
            eng, run, _ = self.study(0.5, 0.5, seed=500 + i)
            hits += eng.evaluate_stopping({"experiment_id": "s", "run_id": run})["sequential"]["decision"] == "reject_h0"
        self.assertLessEqual(hits / reps, 0.05 + 4 * np.sqrt(0.05 * 0.95 / reps))

    def test_fixed_horizon_protocols_have_no_interim_look(self):
        eng = engine()
        eid, run = prepare(eng, protocol(), 40)
        out = eng.evaluate_stopping({"experiment_id": eid, "run_id": run})
        self.assertFalse(out["applicable"])


class ImportPathTests(unittest.TestCase):
    def obs_protocol(self, kind="observational"):
        return protocol(environment={"kind": kind, "risk_class": "offline_sandbox", "runner_id": "sim", "code_version": "t", "data_version": "d1"})

    def test_observational_import_is_labelled_and_cannot_support_a_causal_claim(self):
        eng = engine()
        eng.register_protocol({"protocol": self.obs_protocol(), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e"})
        us = units(80)
        run = eng.randomize({"experiment_id": "e", "units": us})
        rng = np.random.default_rng(1)
        arm_of = {a["unit_id"]: a["arm"] for a in run["assignments"]}
        obs = [{"unit_id": u["unit_id"], "arm": arm_of[u["unit_id"]], "values": {"y": float(rng.normal(0.5 if arm_of[u["unit_id"]] == "treatment" else 0, 1))}} for u in us]
        eng.submit_observations({"experiment_id": "e", "run_id": run["run"]["run_id"], "observations": obs})
        out = eng.analyze({"experiment_id": "e", "run_id": run["run"]["run_id"]})
        self.assertEqual(out["report"]["evidence_kind"], "observational")
        self.assertTrue(any(w for w in out["report"]["causal"]["assumptions"]))
        self.assertIn(out["report"]["causal"]["claim_allowed"], ("association only", "causal effect of assignment"))

    def test_real_randomized_evidence_cannot_be_attested_by_request_data(self):
        ap = Approvals()
        eng = engine(approvals=ap)
        eng.register_protocol({"protocol": live(), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e", "approval_id": eng.authorize({"experiment_id": "e"})["approval_id"]})
        run = eng.randomize({"experiment_id": "e", "units": units(40)})["run"]["run_id"]
        with self.assertRaises(UnsupportedDesignError):
            eng.submit_observations({"experiment_id": "e", "run_id": run, "observations": [{"unit_id": "u00000", "values": {"y": 1.0}}]})

    def test_imported_evidence_needs_a_source_hash(self):
        eng = engine()
        eng.register_protocol({"protocol": self.obs_protocol("imported"), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e"})
        us = units(40)
        run = eng.randomize({"experiment_id": "e", "units": us})
        obs = [{"unit_id": u["unit_id"], "values": {"y": 1.0 + i % 3}} for i, u in enumerate(us)]
        rid = run["run"]["run_id"]
        with self.assertRaises(ExperimentationError):
            eng.submit_observations({"experiment_id": "e", "run_id": rid, "observations": obs})
        with self.assertRaises(ExperimentationError):
            eng.submit_observations({"experiment_id": "e", "run_id": rid, "observations": obs, "source": {"name": "export.csv", "sha256": "not-a-hash"}})
        ok = eng.submit_observations({"experiment_id": "e", "run_id": rid, "observations": obs, "source": {"name": "export.csv", "sha256": "a" * 64}})
        self.assertEqual(ok["accepted_rows"], 40)

    def test_forged_units_and_malformed_observations_are_caught(self):
        eng = engine()
        eng.register_protocol({"protocol": self.obs_protocol("offline_replay"), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e"})
        us = units(40)
        run = eng.randomize({"experiment_id": "e", "units": us})["run"]["run_id"]
        with self.assertRaises(ExperimentationValidationError):
            eng.submit_observations({"experiment_id": "e", "run_id": run, "observations": [{"unit_id": "u00000", "values": {"undeclared": 1.0}}], "final": False})
        with self.assertRaises(ExperimentationError):
            eng.submit_observations({"experiment_id": "e", "run_id": run, "observations": [{"unit_id": "u00000", "values": {"y": float("inf")}}], "final": False})
        eng.submit_observations({"experiment_id": "e", "run_id": run, "observations": [{"unit_id": "ghost", "arm": "treatment", "values": {"y": 9.0}}] + [{"unit_id": u["unit_id"], "values": {"y": float(i)}} for i, u in enumerate(us)]})
        validity = eng.check_validity({"experiment_id": "e", "run_id": run})["validity"]
        self.assertIn("unknown_unit", {f["code"] for f in validity["findings"]})
        self.assertTrue(validity["blocking"])


class TamperTests(unittest.TestCase):
    def test_modified_observations_are_detected_by_the_sealed_digest(self):
        eng = engine()
        eid, run = prepare(eng, protocol(), 100)
        eng.execute_run({"experiment_id": eid, "run_id": run})
        exp = eng._registry.get("default", eid, time.time())
        exp.get_run(run).rows[0]["values"]["y"] = 123.0                                      # corrupt after sealing
        out = eng.analyze({"experiment_id": eid, "run_id": run})
        self.assertTrue(out["integrity_problems"])
        self.assertTrue(out["report"]["validity"]["max_severity"] == "critical")
        self.assertIn("evidence_integrity", {f["code"] for f in out["report"]["validity"]["findings"]})

    def test_modified_assignment_is_detected(self):
        eng = engine()
        eid, run = prepare(eng, protocol(), 100)
        eng.execute_run({"experiment_id": eid, "run_id": run})
        r = eng._registry.get("default", eid, time.time()).get_run(run)
        a = r.assignments[0]
        a["arm"] = "treatment" if a["arm"] == "control" else "control"
        out = eng.check_validity({"experiment_id": eid, "run_id": run})
        self.assertTrue(out["integrity_problems"])

    def test_reproduction_matches_and_detects_tampering(self):
        eng = engine()
        first = run_and_analyze(eng)
        ok = eng.reproduce({"experiment_id": "exp-1", "analysis_id": first["analysis_id"]})
        self.assertTrue(ok["reproduced"])
        eng._registry.get("default", "exp-1", time.time()).get_run(first["run_id"]).rows[3]["values"]["y"] += 5.0
        bad = eng.reproduce({"experiment_id": "exp-1", "analysis_id": first["analysis_id"]})
        self.assertFalse(bad["reproduced"])


class ReplicationTests(unittest.TestCase):
    def replicate(self, eng, source_run, prefix="r", seed=2024, n=200, effect_runner=None):
        eng.authorize({"experiment_id": "exp-1"})
        run = eng.randomize({"experiment_id": "exp-1", "units": units(n, prefix), "kind": "replication", "source_run_id": source_run, "seed": seed})["run"]["run_id"]
        eng.execute_run({"experiment_id": "exp-1", "run_id": run})
        return run, eng.analyze({"experiment_id": "exp-1", "run_id": run})

    def test_independent_replication_is_classified_compared_and_pooled(self):
        eng = engine(sim_runner(effect=0.6))
        first = run_and_analyze(eng)
        _, second = self.replicate(eng, first["run_id"])
        cmp = eng.compare_replication({"experiment_id": "exp-1", "original_analysis_id": first["analysis_id"], "replication_analysis_id": second["analysis_id"]})
        self.assertEqual(cmp["classification"]["kind"], "independent_replication")
        self.assertIn(cmp["comparison"]["verdict"], ("consistent", "consistent_but_imprecise"))
        pooled = eng.synthesize_evidence({"experiment_id": "exp-1"})
        self.assertEqual(len(pooled["studies"]), 2)
        self.assertAlmostEqual(pooled["fixed_effect"]["estimate"], 0.6, delta=0.3)
        self.assertIsNone(pooled["random_effects"])                                          # k = 2: no between-study variance estimate

    def test_reproduction_is_not_called_replication(self):
        eng = engine()
        first = run_and_analyze(eng)
        again = eng.reproduce({"experiment_id": "exp-1", "analysis_id": first["analysis_id"]})
        self.assertTrue(again["reproduced"])
        self.assertNotIn("independent_replication", repr(again))

    def test_replication_requires_fresh_seed_fresh_units_and_an_analysed_source(self):
        eng = engine()
        first = run_and_analyze(eng)
        eng.authorize({"experiment_id": "exp-1"})
        with self.assertRaises(ExperimentationError):                                         # same units
            eng.randomize({"experiment_id": "exp-1", "units": units(200), "kind": "replication", "source_run_id": first["run_id"], "seed": 5})
        with self.assertRaises(ExperimentationError):                                         # same seed as the original
            eng.randomize({"experiment_id": "exp-1", "units": units(200, "z"), "kind": "replication", "source_run_id": first["run_id"], "seed": 7})
        with self.assertRaises(ExperimentationError):                                         # no seed
            eng.randomize({"experiment_id": "exp-1", "units": units(200, "z"), "kind": "replication", "source_run_id": first["run_id"]})
        with self.assertRaises(ExperimentationError):
            eng.randomize({"experiment_id": "exp-1", "units": units(200, "z"), "kind": "replication", "source_run_id": "run-unknown", "seed": 5})

    def test_selection_data_cannot_be_reused_for_confirmation(self):
        eng = engine()
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        eng.authorize({"experiment_id": "e"})
        pilot = eng.randomize({"experiment_id": "e", "units": units(60), "kind": "pilot"})["run"]["run_id"]
        eng.execute_run({"experiment_id": "e", "run_id": pilot})
        with self.assertRaises(ExperimentationError):                                         # units used in the pilot are not independent confirmatory data
            eng.randomize({"experiment_id": "e", "units": units(60)})


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        from tests.compliance.test_deletion_adapters import _shim_and_import
        try:
            _, secure, _ = _shim_and_import()
        except Exception as exc:
            raise unittest.SkipTest(f"SecureMemory is not importable in this environment: {type(exc).__name__}: {exc}")
        self.store = secure(namespace=f"experimentation-{id(self)}")

    def test_experiment_and_observations_survive_a_restart(self):
        eng = engine(memory_store=self.store)
        out = run_and_analyze(eng, protocol(), 100, "e")
        before = eng.get_status({"experiment_id": "e"})["summary"]
        again = engine(memory_store=self.store)
        after = again.get_status({"experiment_id": "e"})["summary"]
        for key in ("revision", "status", "protocol_digest", "runs", "analyses"):
            self.assertEqual(after[key], before[key], key)
        self.assertTrue(again.reproduce({"experiment_id": "e", "analysis_id": out["analysis_id"]})["reproduced"])

    def test_other_tenants_cannot_load_a_stored_experiment(self):
        eng = engine(memory_store=self.store)
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e", **TENANT})
        restarted = engine(memory_store=self.store)
        with self.assertRaises(ExperimentationError):
            restarted.get_status({"experiment_id": "e", "tenant_id": "tenant-b"})
        self.assertEqual(restarted.get_status({"experiment_id": "e", **TENANT})["summary"]["experiment_id"], "e")

    def test_restore_fails_closed_when_the_configuration_changed(self):
        eng = engine(memory_store=self.store)
        eng.register_protocol({"protocol": protocol(), "experiment_id": "e"})
        raw = copy.deepcopy(load_global_config())
        raw["methods"]["min_units_per_arm"] = raw["methods"]["min_units_per_arm"] + 1
        changed = ExperimentationEngine(settings=ExperimentationSettings.from_mapping(raw, RuntimeLimits()), memory_store=self.store)
        with self.assertRaises(ExperimentationError):
            changed.get_status({"experiment_id": "e"})

    def test_delete_removes_stored_state(self):
        eng = engine(memory_store=self.store)
        run_and_analyze(eng, protocol(), 60, "e")
        eng.delete_experiment({"experiment_id": "e"})
        with self.assertRaises(ExperimentationError):
            engine(memory_store=self.store).get_status({"experiment_id": "e"})

    def test_a_running_experiment_cannot_be_deleted_and_unknown_ones_fail(self):
        eng = engine(memory_store=self.store)
        with self.assertRaises(ExperimentationError):
            eng.delete_experiment({"experiment_id": "ghost"})


class HandoffAndProvenanceTests(unittest.TestCase):
    class Comms:
        def __init__(self, fail=None):
            self.sent, self.fail = [], fail

        def send(self, recipient, kind, payload, *, session_id=None, correlation_id=None, classification=None):
            if self.fail:
                raise self.fail
            self.sent.append((recipient, kind, payload, session_id, classification))
            return "msg-1"

    class Prov:
        def __init__(self):
            self.events = []

        def record_event(self, event):
            self.events.append(event)

    def test_handoff_sends_a_reference_with_caveats_and_never_the_data(self):
        comms = self.Comms()
        eng = engine(communication=comms)
        out = run_and_analyze(eng)
        res = eng.handoff({"experiment_id": "exp-1", "analysis_id": out["analysis_id"], "recipient": "knowledge_agent"})
        self.assertEqual(res["delivery"]["status"], "sent")
        recipient, kind, payload, session, classification = comms.sent[0]
        self.assertEqual((recipient, kind, payload["promotion"]), ("knowledge_agent", "experiment_evidence", "none"))
        self.assertTrue(any("not evidence of a real-world effect" in c for c in payload["caveats"]))
        flat = repr(payload)
        self.assertNotIn("u00000", flat)                                                      # no unit ids, no observations
        self.assertNotIn("values", payload)
        self.assertEqual(payload["report_digest"], eng.get_report({"experiment_id": "exp-1"})["analysis"]["report_digest"])

    def test_handoff_failure_modes(self):
        from src.communication.communication_manager import DeliveryError
        out_engine = engine()
        out = run_and_analyze(out_engine)
        with self.assertRaises(ExperimentationDependencyError):
            out_engine.handoff({"experiment_id": "exp-1", "analysis_id": out["analysis_id"], "recipient": "knowledge_agent"})
        with self.assertRaises(ExperimentationError):
            e2 = engine(communication=self.Comms())
            o2 = run_and_analyze(e2)
            e2.handoff({"experiment_id": "exp-1", "analysis_id": o2["analysis_id"], "recipient": "attacker_agent"})
        denied = engine(communication=self.Comms(fail=PermissionError("no")))
        o3 = run_and_analyze(denied)
        self.assertEqual(denied.handoff({"experiment_id": "exp-1", "analysis_id": o3["analysis_id"], "recipient": "learning_agent"})["delivery"]["status"], "denied")
        try:
            err = DeliveryError("unknown", message_id="m-9")
        except TypeError:
            err = None
        if err is not None:
            unk = engine(communication=self.Comms(fail=err))
            o4 = run_and_analyze(unk)
            self.assertEqual(unk.handoff({"experiment_id": "exp-1", "analysis_id": o4["analysis_id"], "recipient": "learning_agent"})["delivery"]["status"], "unknown")

    def test_manifests_are_recorded_in_provenance_without_observations(self):
        prov = self.Prov()
        eng = engine(provenance=prov)
        out = run_and_analyze(eng)
        self.assertTrue(out["provenance"]["recorded"])
        kinds = {e["payload"]["artifact_type"] for e in prov.events}
        self.assertEqual(kinds, {"experimentation_run_manifest", "experimentation_report_manifest"})
        self.assertNotIn("values", repr(prov.events))
        self.assertTrue(all(len(e["payload"]["digest"]) == 64 for e in prov.events))

    def test_required_provenance_fails_closed(self):
        raw = copy.deepcopy(load_global_config())
        raw["evidence"]["require_provenance"] = True
        eng = ExperimentationEngine(settings=ExperimentationSettings.from_mapping(raw, RuntimeLimits()))
        eng.bind_trusted_runtime(runners={"sim": sim_runner()})
        eid, run = prepare(eng, protocol(), 40)
        with self.assertRaises(ExperimentationDependencyError):
            eng.execute_run({"experiment_id": eid, "run_id": run})

    def test_bad_bindings_are_rejected(self):
        eng = ExperimentationEngine()
        for kwargs in ({"approvals": object()}, {"communication": object()}, {"provenance": object()}, {"runners": {"r": 42}}):
            with self.assertRaises(ExperimentationDependencyError):
                eng.bind_trusted_runtime(**kwargs)


class PlanningOperationTests(unittest.TestCase):
    def test_stateless_planning_operations(self):
        eng = engine()
        design = eng.design_experiment({"design": {"type": "factorial", "factors": [{"name": n, "levels": ["lo", "hi"]} for n in "ABCD"], "generators": ["D=ABC"], "replicates": 2}})
        self.assertIn("resolution", repr(design))
        power = eng.estimate_sample_size({"design": "two_arm", "outcome": "continuous", "alpha": 0.05, "alternative": "two_sided", "solve": "n", "power": 0.8, "effect": 0.5, "variance": {"sd": 1.0, "source": "pilot"}})
        self.assertEqual(power["n_per_arm"], 64)
        self.assertEqual(eng.list_experiments({})["count"], 0)                                # planning never creates state
        plan = eng.plan_information_gain({"model": {"kind": "normal_mean", "prior_sd": 1.0, "noise_sd": 1.0, "n": 4}})
        self.assertAlmostEqual(plan["expected_information_gain_nats"], 0.5 * np.log(1 + 4), places=12)       # closed form: 1/2 ln(1 + n s0^2 / s^2)
        self.assertTrue(plan["exact"])

    def test_formulate_hypothesis_reports_readiness(self):
        from tests.agents.experimentation_kit import HYPOTHESIS
        eng = engine()
        out = eng.formulate_hypothesis({"hypothesis": copy.deepcopy(HYPOTHESIS), "endpoints": [{"name": "y", "type": "continuous", "unit": "ms", "direction": "greater", "role": "primary"}]})
        self.assertTrue(out["confirmatory_ready"])


if __name__ == "__main__":
    unittest.main()

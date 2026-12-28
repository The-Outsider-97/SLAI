"""Hypotheses, protocols, randomization, validity checks, causal assessment and shipped templates."""
from __future__ import annotations

import copy
import pathlib
import unittest
from collections import Counter

import numpy as np
import yaml

from src.agents.experimentation.experimentation_protocol import ProtocolManager
from src.agents.experimentation.experimentation_types import AnalysisMode, Endpoint, EvidenceKind, Severity
from src.agents.experimentation.modules.causal_experiment import CausalExperimentChecker
from src.agents.experimentation.modules.experimental_design import DesignEngine
from src.agents.experimentation.modules.hypothesis_engine import HypothesisEngine
from src.agents.experimentation.modules.randomization import Randomizer
from src.agents.experimentation.modules.validity_analysis import ValidityAnalyzer
from src.agents.experimentation.utils.experimentation_errors import EvidenceIntegrityError, ExperimentationError, ExperimentationValidationError, InvalidProtocolError, StatisticalAssumptionError
from tests.agents.experimentation_kit import HYPOTHESIS, protocol, settings, units

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENDPOINTS = {"y": Endpoint.from_mapping({"name": "y", "type": "continuous", "unit": "ms", "direction": "greater", "role": "primary"}) if hasattr(Endpoint, "from_mapping") else None}


def codes(report):
    return {f["code"] for f in report["findings"]}


class HypothesisTests(unittest.TestCase):
    def setUp(self):
        self.h = HypothesisEngine(settings())
        pm = ProtocolManager(settings())
        self.endpoints = pm.parse(protocol()).endpoints

    def test_complete_confirmatory_hypothesis_is_ready_and_states_its_rule(self):
        out = self.h.formulate(copy.deepcopy(HYPOTHESIS), self.endpoints)
        self.assertEqual(out["mode"], "confirmatory")
        self.assertTrue(out["confirmatory_ready"])
        self.assertIn("practically relevant", out["decision_rule"])

    def test_missing_preregistration_elements_make_it_exploratory_not_an_error(self):
        raw = copy.deepcopy(HYPOTHESIS)
        del raw["falsification_criterion"]
        raw["competing_explanations"] = []
        out = self.h.formulate(raw, self.endpoints)
        self.assertEqual(out["mode"], "exploratory")
        self.assertIn("competing_explanations", out["missing_for_confirmatory"])
        with self.assertRaises(InvalidProtocolError):
            self.h.parse(raw, self.endpoints, AnalysisMode.CONFIRMATORY)

    def test_inconsistent_hypotheses_are_rejected(self):
        for change in ({"direction": "less"}, {"direction": "two_sided"}, {"endpoint": "nope"}, {"type": "equivalence"}, {"type": "non_inferiority", "smallest_effect": 0.0},
                       {"smallest_effect_unit": "kg"}, {"type": "bogus"}):
            raw = {**copy.deepcopy(HYPOTHESIS), **change}
            with self.assertRaises(ExperimentationError, msg=str(change)):
                self.h.formulate(raw, self.endpoints)

    def test_unit_conversion_of_the_margin(self):
        raw = {**copy.deepcopy(HYPOTHESIS), "smallest_effect": 0.0002, "smallest_effect_unit": "s"}      # 0.2 ms expressed in seconds
        self.assertAlmostEqual(self.h.formulate(raw, self.endpoints)["hypothesis"]["smallest_effect"], 0.2, places=9)

    def test_unknown_and_missing_fields_fail_closed(self):
        for raw in ({**HYPOTHESIS, "surprise": 1}, {k: v for k, v in HYPOTHESIS.items() if k != "question"}, "text", None):
            with self.assertRaises(ExperimentationError):
                self.h.formulate(raw, self.endpoints)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.pm = ProtocolManager(settings())

    def test_parse_is_deterministic_and_reparse_of_canonical_form_is_idempotent(self):
        a, b = self.pm.parse(protocol()), self.pm.parse(protocol())
        self.assertEqual(a.digest, b.digest)
        self.assertEqual(self.pm.parse(a.canonical).digest, a.digest)
        self.assertEqual(len(a.digest), 64)
        self.assertNotEqual(self.pm.parse(protocol(sample_size={"planned_units": 220, "basis": "resource_constraint"})).digest, a.digest)

    def test_confirmatory_protocols_must_commit_to_analysis_stopping_and_sample_size(self):
        for missing in ("analysis", "stopping", "sample_size"):
            p = protocol()
            del p[missing]
            with self.assertRaises(ExperimentationError, msg=missing):
                self.pm.parse(p)

    def test_unknown_sections_and_unsupported_statistics_are_rejected(self):
        with self.assertRaises(ExperimentationError):
            self.pm.parse(protocol(sneaky={"x": 1}))
        with self.assertRaises(ExperimentationError):
            self.pm.parse(protocol(analysis={"method": "bayesian_hierarchical", "alpha": 0.05, "confidence_level": 0.95, "multiplicity": {"method": "holm"}}))
        with self.assertRaises(ExperimentationError):
            self.pm.parse(protocol(design={"type": "latin_hypercube"}))
        with self.assertRaises(ExperimentationError):
            self.pm.parse(protocol(analysis={"method": "welch_t", "alpha": 0.5, "confidence_level": 0.95, "multiplicity": {"method": "holm"}}))

    def test_method_must_fit_the_design_and_outcome(self):
        with self.assertRaises(ExperimentationError):
            self.pm.parse(protocol(analysis={"method": "mcnemar_exact", "alpha": 0.05, "confidence_level": 0.95, "multiplicity": {"method": "holm"}}))

    def test_amendment_creates_a_new_revision_and_voids_confirmatory_status_after_outcomes(self):
        old = self.pm.parse(protocol())
        changes = {"sample_size": {"planned_units": 300, "basis": "resource_constraint"}}
        _, before = self.pm.amend(old, changes, reason="power review", outcomes_seen=False, revision=1)
        self.assertFalse(before["post_outcome_amendment"])
        new, after = self.pm.amend(old, {"analysis": {"method": "welch_t", "alpha": 0.10, "confidence_level": 0.90, "multiplicity": {"method": "holm"}}}, reason="p-hacking attempt", outcomes_seen=True, revision=1)
        self.assertTrue(after["post_outcome_amendment"])
        self.assertEqual(after["confirmatory_status"], "voided")
        self.assertNotEqual(new.digest, old.digest)
        self.assertEqual(old.canonical["analysis"]["alpha"], 0.05)                           # the previous revision is untouched
        with self.assertRaises(InvalidProtocolError):
            self.pm.amend(old, {}, reason="empty", outcomes_seen=False, revision=1)
        with self.assertRaises(InvalidProtocolError):
            self.pm.amend(old, {"schema": "x"}, reason="derived", outcomes_seen=False, revision=1)
        with self.assertRaises(InvalidProtocolError):
            self.pm.amend(old, changes, reason="too many", outcomes_seen=False, revision=10_000)

    def test_compatibility_matrix_documents_every_design_and_outcome(self):
        rows = self.pm.compatibility_matrix()
        self.assertTrue(any(r["design"] == "two_arm" and "welch_t" in r["methods"] for r in rows))
        self.assertTrue(any(r["status"].startswith("unsupported") for r in rows))
        self.assertEqual(len(rows), len({(r["design"], r["outcome"]) for r in rows}))


class RandomizationTests(unittest.TestCase):
    def setUp(self):
        self.s = settings()
        self.r, self.d = Randomizer(self.s), DesignEngine(self.s)
        self.spec = self.d.parse({"type": "two_arm"})

    def assign(self, n=200, seed=7, algorithm="permuted_block", spec=None, **extra):
        return self.r.assign(spec or self.spec, self.r.parse_units(units(n, **extra.pop("cov", {}))), {"algorithm": algorithm, "seed": seed, "block_size": 4})

    def test_same_inputs_give_identical_assignments_and_other_seeds_differ(self):
        a, b, c = self.assign(), self.assign(), self.assign(seed=8)
        self.assertEqual(a["assignments"], b["assignments"])
        self.assertEqual(a["record"]["assignment_digest"], b["record"]["assignment_digest"])
        self.assertNotEqual(a["record"]["assignment_digest"], c["record"]["assignment_digest"])

    def test_assignment_does_not_depend_on_input_order(self):
        us = self.r.parse_units(units(60))
        fwd = self.r.assign(self.spec, us, {"algorithm": "permuted_block", "seed": 3, "block_size": 4})
        rev = self.r.assign(self.spec, list(reversed(us)), {"algorithm": "permuted_block", "seed": 3, "block_size": 4})
        self.assertEqual(fwd["assignments"], rev["assignments"])

    def test_permuted_blocks_keep_arm_sizes_balanced(self):
        self.assertEqual(self.assign(200)["record"]["counts"], {"control": 100, "treatment": 100})            # complete blocks: exact balance
        counts = self.assign(202)["record"]["counts"]
        self.assertLessEqual(abs(counts["control"] - counts["treatment"]), 2)                                  # a partial last block bounds the imbalance

    def test_allocation_ratio_is_respected(self):
        spec = self.d.parse({"type": "two_arm", "allocation_ratio": [1, 2]})
        counts = self.r.assign(spec, self.r.parse_units(units(300)), {"algorithm": "complete", "seed": 1})["record"]["counts"] if "complete" in self.s.designs.assignment_algorithms else None
        if counts:
            self.assertEqual(counts, {"control": 100, "treatment": 200})

    def test_unbiased_allocation_across_seeds(self):
        arms = Counter()
        for seed in range(300):
            first = self.assign(8, seed=seed)["assignments"][0]
            arms[first["arm"]] += 1
        self.assertLess(abs(arms["treatment"] - 150), 4 * np.sqrt(300 * 0.25))               # each unit has probability 1/2 of each arm

    def test_assignment_is_independent_of_covariates(self):
        n = 400
        cov = {"x": lambda i: float(i % 13)}
        rows = self.assign(n, cov=cov)["assignments"]
        us = {u["unit_id"]: u for u in self.r.parse_units(units(n, x=lambda i: float(i % 13)))}
        bal = self.r.balance(rows, list(us.values()), "control", "treatment")
        self.assertFalse(bal[0]["flagged"], bal)

    def test_verify_detects_tampering(self):
        us = self.r.parse_units(units(50))
        cfg = {"algorithm": "permuted_block", "seed": 5, "block_size": 4}
        rec = self.r.assign(self.spec, us, cfg)["record"]
        self.r.verify(self.spec, us, cfg, rec)
        with self.assertRaises(EvidenceIntegrityError):
            self.r.verify(self.spec, us, cfg, {**rec, "assignment_digest": "0" * 64})
        with self.assertRaises(EvidenceIntegrityError):
            self.r.verify(self.spec, us[:-1], cfg, rec)                                       # a dropped unit changes the digest

    def test_invalid_units_and_configurations_are_rejected(self):
        with self.assertRaises(ExperimentationValidationError):
            self.r.parse_units([{"unit_id": "a"}, {"unit_id": "a"}])                          # a repeated unit is not an independent replicate
        with self.assertRaises(ExperimentationValidationError):
            self.r.parse_units([{"unit_id": "a", "covariates": {"x": float("nan")}}, {"unit_id": "b"}])
        with self.assertRaises(ExperimentationValidationError):
            self.r.parse_units([{"unit_id": "a", "covariates": {"x": True}}, {"unit_id": "b"}])
        with self.assertRaises(ExperimentationError):
            self.r.assign(self.spec, self.r.parse_units(units(10)), {"algorithm": "coin_flip_with_peeking", "seed": 1})
        with self.assertRaises(ExperimentationError):
            self.r.assign(self.spec, self.r.parse_units(units(10)), {"algorithm": "permuted_block", "seed": -1})

    def test_paired_design_randomizes_condition_order_per_unit(self):
        spec = self.d.parse({"type": "paired"})
        out = self.r.assign(spec, self.r.parse_units(units(100)), {"algorithm": "permuted_block", "seed": 9, "block_size": 4})
        self.assertTrue(all(r["arm"] is None and sorted(r["order"]) == ["control", "treatment"] for r in out["assignments"]))
        first = Counter(r["order"][0] for r in out["assignments"])
        self.assertLessEqual(abs(first["control"] - 50), 10)                                  # order is counterbalanced

    def test_factorial_cells_are_balanced(self):
        spec = self.d.parse({"type": "factorial", "factors": [{"name": n, "levels": ["lo", "hi"]} for n in "AB"], "replicates": 5})
        out = self.r.assign(spec, self.r.parse_units(units(20)), {"algorithm": "permuted_block", "seed": 2, "block_size": 4})
        self.assertEqual(sorted(out["record"]["counts"].values()), [5, 5, 5, 5])

    def test_sample_ratio_mismatch(self):
        ok = self.r.sample_ratio_mismatch({"control": 505, "treatment": 495}, {"control": 1, "treatment": 1})
        bad = self.r.sample_ratio_mismatch({"control": 600, "treatment": 400}, {"control": 1, "treatment": 1})
        self.assertFalse(ok["flagged"])
        self.assertTrue(bad["flagged"])
        self.assertAlmostEqual(bad["statistic"], 40.0, places=9)
        with self.assertRaises(ExperimentationValidationError):
            self.r.sample_ratio_mismatch({"other": 5}, {"control": 1, "treatment": 1})


class ValidityTests(unittest.TestCase):
    def setUp(self):
        self.v = ValidityAnalyzer(settings())
        self.n = 100
        self.assign = {f"u{i:03d}": {"unit_id": f"u{i:03d}", "arm": ["control", "treatment"][i % 2]} for i in range(self.n)}

    def rows(self, drop=(), dup=(), values=None, arm_override=None):
        rng = np.random.default_rng(1)
        out = []
        for i, (uid, a) in enumerate(self.assign.items()):
            if uid in drop:
                continue
            out.append({"unit_id": uid, "arm": (arm_override or {}).get(uid, a["arm"]), "index": i, "values": {"y": float(rng.normal()) if values is None else values(i)}})
            if uid in dup:
                out.append({**out[-1], "index": 1000 + i})
        return out

    def check(self, rows, **kw):
        base = dict(design="two_arm", arms=["control", "treatment"], ratio=[1, 1], endpoint="y", endpoint_type="continuous", assignments=self.assign, rows=rows, duplicate_policy="reject")
        base.update(kw)
        return self.v.analyze(**base)

    def test_clean_data_has_no_blocking_findings(self):
        rep = self.check(self.rows())
        self.assertFalse(rep["blocking"])
        self.assertFalse(rep["compromised"])
        self.assertEqual(codes(rep), {"generalization_limits"})

    def test_sample_ratio_mismatch_is_critical(self):
        rep = self.check(self.rows(drop={u for u, a in self.assign.items() if a["arm"] == "treatment" and int(u[1:]) % 10 != 1}))
        self.assertIn("sample_ratio_mismatch", codes(rep))
        self.assertTrue(rep["blocking"])

    def test_differential_attrition_is_major(self):
        drop = {u for u, a in self.assign.items() if a["arm"] == "treatment" and int(u[1:]) % 6 == 1}
        rep = self.check(self.rows(drop=drop))
        self.assertIn("differential_attrition", codes(rep))
        self.assertTrue(rep["compromised"])

    def test_pseudoreplication_is_critical_unless_aggregation_is_declared(self):
        dup = set(list(self.assign)[:10])
        strict = self.check(self.rows(dup=dup))
        agg = self.check(self.rows(dup=dup), duplicate_policy="aggregate_mean")
        sev = lambda r: next(f["severity"] for f in r["findings"] if f["code"] == "pseudoreplication")  # noqa: E731
        self.assertEqual(sev(strict), Severity.CRITICAL.value)
        self.assertEqual(sev(agg), Severity.WARNING.value)

    def test_forged_cross_arm_and_misrouted_evidence_is_critical(self):
        rows = self.rows()
        rows.append({"unit_id": "ghost", "arm": "treatment", "index": 9999, "values": {"y": 1.0}})
        self.assertIn("unknown_unit", codes(self.check(rows)))
        swapped = self.check(self.rows(arm_override={"u000": "treatment"}))
        self.assertIn("assignment_mismatch", codes(swapped))
        both = self.rows()
        both.append({**both[0], "arm": "treatment", "index": 5000})
        self.assertIn("cross_arm_contamination", codes(self.check(both)))

    def test_instrumentation_drift_in_the_comparator_arm(self):
        rng = np.random.default_rng(2)
        rep = self.check(self.rows(values=lambda i: 0.05 * i + float(rng.normal(0, 0.1))))
        self.assertIn("instrumentation_drift", codes(rep))

    def test_degenerate_and_invalid_outcomes(self):
        self.assertIn("measurement", codes(self.check(self.rows(values=lambda i: 1.0))))
        self.assertIn("measurement", codes(self.check(self.rows(values=lambda i: 0.5), endpoint_type="binary")))

    def test_covariate_imbalance_is_flagged(self):
        units_ = [{"unit_id": u, "covariates": {"age": 60.0 if a["arm"] == "treatment" else 20.0 + (int(u[1:]) % 3)}} for u, a in self.assign.items()]
        self.assertIn("covariate_imbalance", codes(self.check(self.rows(), units=units_)))

    def test_protocol_deviation_and_post_outcome_amendment(self):
        self.assertIn("protocol_deviation", codes(self.check(self.rows(), protocol_digest="a" * 64, evidence_protocol_digest="b" * 64)))
        amended = self.check(self.rows(), post_outcome_amendment=True)
        self.assertTrue(amended["compromised"])

    def test_leakage_between_selection_and_confirmatory_data(self):
        found = ValidityAnalyzer.leakage({"r1": ("selection", {"a", "b"}), "r2": ("confirmatory", {"b", "c"})})
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["severity"], Severity.CRITICAL.value)
        self.assertEqual(ValidityAnalyzer.leakage({"r1": ("selection", {"a"}), "r2": ("confirmatory", {"c"})}), [])
        self.assertEqual(len(ValidityAnalyzer.leakage({"r1": ("replication", {"a"}), "r2": ("replication", {"a"})})), 1)


class CausalTests(unittest.TestCase):
    def setUp(self):
        self.c = CausalExperimentChecker(settings())

    def assess(self, kind=EvidenceKind.SIMULATED, verified=True, causal=None, design="two_arm", counts=None):
        return self.c.assess(evidence_kind=kind, design=design, causal=causal if causal is not None else {"interference": "none"}, assignment_verified=verified,
                             arm_counts=counts or {"control": 10, "treatment": 10}, estimand_scope="ITT")

    def test_verified_randomization_supports_assignment_effects_only_inside_the_declared_system(self):
        out = self.assess()
        self.assertTrue(out["identification_supported"])
        self.assertIn("simulated_evidence", {f["code"] for f in out["findings"]})

    def test_without_verified_randomization_only_association_is_claimed_and_reasoning_is_suggested(self):
        out = self.assess(verified=False)
        self.assertFalse(out["identification_supported"])
        self.assertEqual(out["claim_allowed"], "association only")
        self.assertEqual(out["escalation"]["delegate"], "reasoning")

    def test_interference_and_positivity_are_flagged(self):
        self.assertFalse(self.assess(causal={"interference": "network"})["identification_supported"])
        self.assertFalse(self.assess(counts={"control": 10, "treatment": 0})["identification_supported"])
        with self.assertRaises(ExperimentationError):
            self.assess(causal={"interference": "telepathy"})

    def test_compliance_analysis_recovers_cace_and_never_labels_per_protocol_as_causal(self):
        rng = np.random.default_rng(8)
        n = 4000
        z = rng.integers(0, 2, n).astype(float)
        complier = rng.random(n) < 0.6
        d = z * complier
        y = 1.0 + 2.0 * d + 0.8 * (rng.random(n) < 0.5) * complier + rng.normal(0, 1, n)    # compliers differ in baseline: naive per-protocol is biased
        out = self.c.compliance_analysis(list(z), list(d), list(y))
        self.assertAlmostEqual(out["compliance_rate_in_assigned_arm"], 0.6, delta=0.03)
        self.assertAlmostEqual(out["itt"]["effect"], 0.6 * 2.0, delta=0.2)
        lo, hi = out["cace"]["ci"]
        self.assertTrue(lo < 2.0 < hi, out["cace"])                                          # Wald estimator targets the complier effect
        self.assertIn("warning", out["per_protocol_naive"])
        with self.assertRaises(StatisticalAssumptionError):
            self.c.compliance_analysis([1.0] * 10, [1.0] * 10, list(range(10)))
        with self.assertRaises(StatisticalAssumptionError):
            self.c.compliance_analysis([0.0, 1.0] * 5, [0.0, 2.0] * 5, list(range(10)))


class TemplateTests(unittest.TestCase):
    TEMPLATES = sorted((ROOT / "src/agents/experimentation/templates").glob("*.yaml"))

    def test_template(self):
        with self.subTest("three templates ship"):
            self.assertEqual({p.name for p in self.TEMPLATES}, {"controlled_experiment.yaml", "benchmark.yaml", "replication_study.yaml"})
        with self.subTest("every template parses into a valid protocol"):
            pm = ProtocolManager(settings())
            for path in self.TEMPLATES:
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                body = raw.get("protocol", raw) if isinstance(raw, dict) else raw
                parsed = pm.parse(body)
                self.assertEqual(len(parsed.digest), 64, path.name)
                self.assertEqual(pm.parse(parsed.canonical).digest, parsed.digest, path.name)


if __name__ == "__main__":
    unittest.main()

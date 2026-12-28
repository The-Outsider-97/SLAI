"""The independent re-check: recomputation, gates fixed in configuration, and no pass on missing evidence."""
from __future__ import annotations

import ast
import math
import unittest
from pathlib import Path

import numpy as np

from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.evaluators.comparative_evaluator import ComparativeEvaluator
from src.agents.evaluators.utils.evaluation_errors import ValidationFailureError
from src.agents.evaluation_agent import EvaluationAgent

ROOT = Path(__file__).resolve().parents[2]


def forecast_records(candidate_noise=0.5, baseline_noise=1.0, blocks=10, per_block=20, half_width=1.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for block in range(blocks):
        for _ in range(per_block):
            truth = float(rng.normal())
            candidate = truth + float(rng.normal(0, candidate_noise))
            out.append({"block": block, "reference": truth, "candidate": candidate,
                        "baseline": truth + float(rng.normal(0, baseline_noise)),
                        "interval": [candidate - half_width, candidate + half_width]})
    return out


def control_records(candidate_gain=0.5, violation=False):
    out = []
    for block in range(8):
        for step in range(20):
            x = [math.exp(-step / 5) * (1 + block / 10), 0.1]
            out.append({"block": block, "reference": [0.0, 0.0], "candidate": [candidate_gain * v for v in x], "baseline": x,
                        "checked": {"values": [3.0 if violation and step == 0 else 0.1], "lower": [-1.0], "upper": [1.0]}})
    return out


class ComparativeEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = ComparativeEvaluator()

    def test_metrics_are_recomputed_from_the_raw_values(self):
        records = [{"block": "a", "reference": [1.0, 1.0], "candidate": [2.0, 1.0], "baseline": [3.0, 3.0]},
                   {"block": "b", "reference": 0.0, "candidate": 0.0, "baseline": 4.0, "interval": [-1, 1]}]
        absolute = self.evaluator.evaluate(records, profile="forecast")["metrics"]
        self.assertEqual((absolute["candidate_error"], absolute["baseline_error"], absolute["error_ratio"]), (0.25, 3.0, 0.25 / 3.0))
        self.assertEqual((absolute["coverage"], absolute["coverage_cases"]), (1.0, 1))
        squared = self.evaluator.evaluate(records, profile="control")["metrics"]
        self.assertEqual((squared["candidate_error"], squared["baseline_error"]), (0.5, 12.0))

    def test_verdicts_follow_the_configured_gates(self):
        good = self.evaluator.evaluate(forecast_records(), profile="forecast")
        self.assertEqual(good["verdict"], "meets_gates", good)
        self.assertEqual(self.evaluator.evaluate(forecast_records(1.5), profile="forecast")["verdict"], "does_not_meet_gates")
        narrow = self.evaluator.evaluate(forecast_records(half_width=0.1), profile="forecast")
        self.assertEqual(narrow["verdict"], "does_not_meet_gates")
        self.assertEqual([g["gate"] for g in narrow["gates"] if g["passed"] is False], ["min_coverage"])
        self.assertEqual(self.evaluator.evaluate(control_records(), profile="control")["verdict"], "meets_gates")
        self.assertEqual(self.evaluator.evaluate(control_records(violation=True), profile="control")["verdict"], "does_not_meet_gates")
        self.assertEqual(self.evaluator.evaluate(control_records(1.2), profile="control")["verdict"], "does_not_meet_gates")

    def test_too_little_or_partial_evidence_is_not_a_pass(self):
        few = self.evaluator.evaluate(forecast_records(blocks=3), profile="forecast")
        self.assertEqual(few["verdict"], "insufficient_evidence")
        silent = forecast_records()
        for record in silent[50:]:
            del record["interval"]  # keeping only convenient intervals must not satisfy the coverage gate
        self.assertEqual(self.evaluator.evaluate(silent, profile="forecast")["verdict"], "insufficient_evidence")
        perfect_baseline = [{"block": i % 10, "reference": 1.0, "candidate": 1.0, "baseline": 1.0, "interval": [0, 2]} for i in range(200)]
        self.assertEqual(self.evaluator.evaluate(perfect_baseline, profile="forecast")["verdict"], "insufficient_evidence")

    def test_missing_or_malformed_evidence_raises(self):
        base = forecast_records()
        bad = [[], None, base + [{"block": 1, "reference": 1.0, "candidate": 1.0}], base + [{**base[0], "candidate": float("nan")}],
               base + [{**base[0], "candidate": None}], base + [{**base[0], "candidate": True}],
               base + [{**base[0], "candidate": [1.0, 2.0]}], base + [{**base[0], "interval": [2, 1]}],
               base + [{**base[0], "surprise": 1}]]
        for records in bad:
            with self.assertRaises(ValidationFailureError):
                self.evaluator.evaluate(records, profile="forecast")
        with self.assertRaises(ValidationFailureError):
            self.evaluator.evaluate(base, profile="lenient")

    def test_claims_that_do_not_match_fail_the_check(self):
        truth = self.evaluator.evaluate(forecast_records(), profile="forecast")["metrics"]
        honest = self.evaluator.evaluate(forecast_records(), profile="forecast",
                                         claims={"candidate_error": truth["candidate_error"], "coverage": truth["coverage"]})
        self.assertEqual(honest["verdict"], "meets_gates")
        inflated = self.evaluator.evaluate(forecast_records(), profile="forecast",
                                           claims={"candidate_error": truth["candidate_error"] * 0.9})
        self.assertEqual(inflated["verdict"], "claim_mismatch")
        self.assertEqual(inflated["claim_mismatches"][0]["metric"], "candidate_error")

    def test_same_records_give_the_same_report(self):
        first = self.evaluator.evaluate(forecast_records(), profile="forecast")
        self.assertEqual(first, ComparativeEvaluator().evaluate(forecast_records(), profile="forecast"))

    def test_it_shares_no_metric_code_with_what_it_checks(self):
        source = (ROOT / "src" / "agents" / "evaluators" / "comparative_evaluator.py").read_text(encoding="utf-8")
        modules = [n.module or "" for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom)]
        self.assertFalse([m for m in modules if "prediction" in m or "control" in m], modules)


class EvaluationAgentComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.memory = SharedMemory()
        cls.agent = EvaluationAgent(shared_memory=cls.memory, agent_factory=None)

    def test_evaluation_agent_comparison(self):
        with self.subTest("the agent runs the check through execute and shares only the verdict"):
            records = forecast_records()
            records[0]["reference"] = 0.123456789
            out = self.agent.evaluate_independently(records, profile="forecast")
            self.assertEqual(out["status"], "success", out)
            report = out["report"]
            shared = self.memory.get(f"evaluation_agent.comparison:{report['data_digest'][:24]}")
            self.assertEqual(set(shared), {"profile", "verdict", "cases", "data_digest", "timestamp"})
            self.assertNotIn("0.123456789", str(shared))
        with self.subTest("bad evidence is a failed task never a success"):
            for payload in ({"records": [], "profile": "forecast"}, {"records": forecast_records(), "profile": "nope"}, None):
                out = self.agent.execute({"operation": "independent_comparison", "payload": payload})
                self.assertNotEqual(out.get("status"), "success", out)
                self.assertNotIn("report", out)

    def test_other_tasks_keep_the_previous_dispatch(self):
        seen = []
        self.agent.predict = lambda state=None: seen.append(state) or {"ok": True}
        try:
            self.agent.perform_task({"operation": "predict", "payload": {"a": 1}})
        finally:
            del self.agent.predict
        self.assertEqual(seen, [{"a": 1}])


if __name__ == "__main__":
    unittest.main()

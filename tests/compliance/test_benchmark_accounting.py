"""GOV-034: no attempted outcome disappears from a benchmark, and one that failed unexpectedly invalidates the experiment."""
from __future__ import annotations

import tempfile
import threading
import unittest

from collections import Counter
from unittest import mock

from src.agents.governance.adaptive import AdaptiveGovernance
from src.agents.governance.core import GovernanceCore
from tests.compliance._fixtures import GovernanceTestCase
from tests.compliance.benchmarks import bench_quality as bench


class RecorderTests(GovernanceTestCase):
    def setUp(self):
        super().setUp()
        self.reviewer = self.human("rev-1")
        self.recorder = bench.OutcomeRecorder(self.core)

    def request(self, i):
        return self.core.engine.resolve(self.ctx(resource=f"r-{i}"))

    def record(self, i, who=None, label="routine"):
        return self.recorder.record(self.request(i), label, who or self.reviewer, source="reviewer")

    def test_accepted_and_expected_rejections_are_told_apart(self):
        self.core.adaptive._cfg["rate"] = 3
        self.assertTrue(self.record(0))
        self.assertFalse(self.recorder.record(self.request(0), "routine", self.reviewer, source="reviewer"))  # the same request again
        for i in (1, 2, 3, 4):
            self.record(i)
        report = self.recorder.report()
        self.assertEqual((report["attempted"], report["accepted"], report["rejected"], report["errors"]), (6, 3, 3, 0))
        self.assertEqual(report["rejected_by_reason"], {"duplicate": 1, "rate_limited": 2})
        self.assertTrue(report["valid"])

    def test_an_unexpected_failure_is_kept_and_invalidates(self):
        self.record(0)
        with mock.patch.object(self.core.adaptive, "_bucket_of", side_effect=OSError("disk full")):
            self.record(1)
        self.record(2)
        report = self.recorder.report()
        self.assertEqual((report["attempted"], report["accepted"], report["errors"]), (3, 2, 1))
        self.assertEqual(report["error_details"], [{"attempt": 2, "source": "reviewer", "error": "OSError", "message": "disk full"}])
        self.assertEqual((report["valid"], report["problems"]), (False, ["unexpected_recording_errors"]))

    def test_a_refusal_nobody_planned_for_is_an_error_not_a_rejection(self):
        self.record(0, who=self.human("intern", roles=("visitor",)))
        report = self.recorder.report()
        self.assertEqual((report["rejected"], report["errors"], report["valid"]), (0, 1, False))

    def test_an_outcome_that_was_accepted_but_not_stored_is_noticed(self):
        with mock.patch.object(self.core, "record_outcome", return_value=True):
            self.record(0)
        self.assertEqual(self.recorder.report()["problems"], ["stored_outcomes_differ_from_accepted"])

    def test_totals_hold_with_parallel_writers(self):
        requests = [self.request(i) for i in range(40)]

        def write():
            for ctx in requests:  # all eight write the same requests: one wins each, seven are duplicates
                self.recorder.record(ctx, "routine", self.reviewer, source="reviewer")

        threads = [threading.Thread(target=write) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        report = self.recorder.report()
        self.assertEqual((report["attempted"], report["accepted"], report["rejected_by_reason"]), (320, 40, {"duplicate": 280}))
        self.assertTrue(report["valid"], report)

    def test_a_lost_attempt_is_noticed(self):
        self.assertEqual(bench.accounting(Counter(a=3), Counter(a=2), Counter(), [], 2)["problems"], ["observations_unaccounted_for"])


class ExperimentTests(unittest.TestCase):
    def tearDown(self):
        GovernanceCore.reset_shared()

    def run_once(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            return bench.adaptive_eval(tmp, 200, 100, bench.SEED, **kwargs)

    def test_the_same_seed_gives_the_same_experiment_and_every_part_is_accounted_for(self):
        first, second = self.run_once(), self.run_once()
        self.assertEqual(first, second)
        self.assertTrue(first["valid"])
        self.assertEqual(first["outcome_accounting"]["attempted"], 200)
        self.assertEqual(first["poisoning_with_defences"]["outcome_accounting"]["accepted_by_source"]["reviewer"], 200)

    def test_an_experiment_with_a_failed_write_reports_no_figures(self):
        original, calls = AdaptiveGovernance.record_outcome, []

        def failing(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 50:
                raise RuntimeError("injected")
            return original(self, *args, **kwargs)

        with mock.patch.object(AdaptiveGovernance, "record_outcome", failing):
            result = self.run_once(poisoning=False)
        self.assertFalse(result["valid"])
        self.assertEqual(result["outcome_accounting"]["errors"], 1)
        self.assertNotIn("after_adaptive_enforce", result)


if __name__ == "__main__":
    unittest.main()

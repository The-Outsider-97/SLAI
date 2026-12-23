"""Alignment: fairness numbers worked out by hand, and no verdict of "fair" where nothing could be compared."""
from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("statsmodels")

from src.agents.agent_factory import AgentFactory
from src.agents.alignment.auditors.fairness_metrics import CounterfactualFairness
from src.agents.alignment.bias_detection import BiasDetector


def people(**groups):
    """Rows per group, given as (true positive, false negative, false positive, true negative) counts."""
    rows = []
    for name, (tp, fn, fp, tn) in groups.items():
        rows += [(name, 1, 1)] * tp + [(name, 0, 1)] * fn + [(name, 1, 0)] * fp + [(name, 0, 0)] * tn
    return pd.DataFrame(rows, columns=["group", "chosen", "deserved"])


UNFAIR = people(A=(80, 20, 40, 60), B=(30, 70, 10, 90))


@pytest.fixture(scope="module")
def fairness():
    return CounterfactualFairness()


def disparity(fairness, frame, **options):
    return fairness.compute_group_disparity(frame, "group", "chosen", "deserved", **options)


def test_group_differences_by_hand(fairness):
    result = disparity(fairness, UNFAIR)
    assert (result["privileged_group"], result["unprivileged_group"]) == ("A", "B")
    assert result["statistical_parity_difference"] == pytest.approx(0.2 - 0.6)
    assert result["equal_opportunity_difference"] == pytest.approx(0.3 - 0.8)
    assert result["average_abs_odds_difference"] == pytest.approx((0.5 + 0.3) / 2)
    assert result["disparate_impact_ratio"] == pytest.approx(1 / 3) and result["disparate_impact_violation"] is True


def test_the_group_with_the_worst_chance_is_found_whatever_its_name(fairness):
    for unlucky in "abz":
        groups = {name: (40, 10, 20, 30) for name in "abz"}
        groups[unlucky] = (1, 49, 0, 50)
        result = disparity(fairness, people(**groups))
        assert result["unprivileged_group"] == unlucky and result["disparate_impact_violation"] is True


def test_what_cannot_be_judged_is_not_called_fair(fairness):
    result = disparity(fairness, people(A=(40, 10, 20, 30), B=(0, 0, 30, 70)))        # nobody in B deserved it
    assert result["equal_opp_violation"] is None and result["stat_parity_violation"] is True
    lonely = people(A=(80, 20, 40, 60), B=(0, 5, 0, 5))                                # B is too small to say anything
    report = BiasDetector(sensitive_attributes=["group"]).compute_metrics(lonely[["group"]], lonely.chosen.values, lonely.deserved.values)
    for metric in report["metrics"].values():
        assert metric["violation"] is None and metric["summary_value"] is None and metric["status"].startswith("insufficient")


def test_missing_decisions_are_refused_not_counted_as_no(fairness):
    frame = UNFAIR.astype({"chosen": float})
    frame.loc[:30, "chosen"] = np.nan
    with pytest.raises(Exception, match="missing"):
        disparity(fairness, frame)
    with pytest.raises(Exception, match="missing"):
        BiasDetector(sensitive_attributes=["group"]).compute_metrics(frame[["group"]], frame.chosen.values, frame.deserved.values)
    for original, changed in (([0.5, np.nan], [0.5, 0.6]), ([], [])):
        with pytest.raises(Exception, match="missing|empty"):
            fairness.compute_individual_fairness(np.array(original), np.array(changed))


def test_a_threshold_of_zero_is_a_threshold(fairness):
    result = fairness.compute_individual_fairness(np.array([0.5, 0.5]), np.array([0.5, 0.55]), threshold=0.0)
    assert result["threshold"] == 0.0 and result["violation"] is True and result["unfairness_rate"] == 0.5


def test_direct_and_indirect_effects_are_separated(fairness):
    rng = np.random.default_rng(0)
    treated = rng.integers(0, 2, 4000)
    middle = 2 * treated + rng.normal(size=4000)
    outcome = 1.5 * treated + 0.5 * middle + rng.normal(size=4000)
    result = fairness.compute_path_specific_effect(pd.DataFrame({"t": treated, "m": middle, "y": outcome}), "t", "y", "m", bootstrap_samples=20)
    assert result["direct_effect"] == pytest.approx(1.5, abs=0.12) and result["indirect_effect"] == pytest.approx(1.0, abs=0.12)


def test_a_repeated_index_does_not_change_the_numbers():
    detector = BiasDetector(sensitive_attributes=["group"])

    def values(frame):
        report = detector.compute_metrics(frame[["group"]], frame.chosen.values, frame.deserved.values)
        return {name: metric["summary_value"] for name, metric in report["metrics"].items()}
    repeated = UNFAIR.copy()
    repeated.index = np.arange(len(repeated)) % 50
    assert values(repeated) == values(UNFAIR)
    assert values(UNFAIR)["disparate_impact"] == pytest.approx(1 / 3)


def test_the_agent_checks_the_attributes_the_request_names():
    factory = AgentFactory()
    try:
        agent = factory.create("alignment")

        def diagnose(frame, **more):
            answer = agent.perform_task({"operation": "verify", "input_data": frame[["group"]], "predictions": frame.chosen.values,
                                         "labels": frame.deserved.values, "sensitive_attributes": ["group"], **more})
            assert answer["decision"]["approved"] is False          # numbers alone never approve anything
            return answer["component_report"]["diagnostics"]
        unfair = diagnose(UNFAIR)
        assert unfair["errors"] == [] and unfair["bias"]["violations"] and unfair["group_fairness"]["status"] == "ok"
        gaps = UNFAIR.astype({"chosen": float})
        gaps.loc[:9, "chosen"] = np.nan
        assert diagnose(gaps)["rows_without_decision"] == 10
        assert diagnose(UNFAIR, sensitive_attributes=["age"])["errors"]
    finally:
        factory.shutdown()

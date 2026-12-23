"""Agent-level experimentation behaviour (v2.6 checklist: real power analysis, authorization
before randomization, data that belongs to the run, honest decisions).

Sample sizes below are the published values for a two-sample t-test and a two-proportion
normal approximation, so an invented power formula fails these tests.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from tests.agents.experimentation_kit import protocol  # noqa: E402

from src.agents.experimentation.utils.experimentation_errors import (  # noqa: E402
    ExperimentationStateError,
    ExperimentationValidationError,
)

VARIANCE = {"source": "literature", "sd": 1.0, "reference": "release check"}


@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("experimentation")
    try:
        yield created
    finally:
        created.shutdown()


def call(agent, operation, **payload):
    return agent.perform_task({"operation": operation, "payload": payload})["data"]


def sample_size(agent, **extra):
    request = {
        "design": "two_arm",
        "outcome": "continuous",
        "alpha": 0.05,
        "alternative": "two_sided",
        "solve": "n",
        "power": 0.8,
        "variance": VARIANCE,
    }
    request.update(extra)
    return call(agent, "estimate_sample_size", **request)


@pytest.mark.parametrize(
    "effect, expected_n",
    [(0.2, 394), (0.5, 64), (0.8, 26), (1.0, 17)],
)
def test_two_sample_t_test_sample_sizes_match_the_published_values(agent, effect, expected_n) -> None:
    result = sample_size(agent, effect=effect)

    assert result["n_per_arm"] == expected_n
    assert result["method"] == "two_sample_t_noncentral"
    assert result["achieved_power"] >= 0.8


def test_power_and_alternative_change_the_sample_size_as_expected(agent) -> None:
    assert sample_size(agent, effect=0.5, power=0.9)["n_per_arm"] == 86
    assert sample_size(agent, effect=0.5, alternative="one_sided")["n_per_arm"] == 51


def test_a_two_proportion_sample_size_matches_the_normal_approximation(agent) -> None:
    result = sample_size(agent, outcome="binary", baseline_rate=0.5, effect=0.1, variance=None)

    assert result["n_per_arm"] == 388
    assert result["method"] == "two_proportions_normal_approximation"


def test_power_for_a_fixed_sample_size_is_reported_not_assumed(agent) -> None:
    result = sample_size(agent, solve="power", n_per_arm=64, effect=0.5)

    assert result["achieved_power"] == pytest.approx(0.8015, abs=5e-4)
    assert result["justification"] == "power_for_fixed_n"


def test_the_variance_source_must_be_stated_and_is_reported(agent) -> None:
    result = sample_size(agent, effect=0.5)

    assert any("literature" in note for note in result["assumptions"])

    with pytest.raises(Exception):
        call(
            agent,
            "estimate_sample_size",
            design="two_arm",
            outcome="continuous",
            alpha=0.05,
            alternative="two_sided",
            solve="n",
            power=0.8,
            effect=0.5,
        )


def _ready_run(agent, experiment_id, units=10):
    call(agent, "register_protocol", protocol=protocol(), experiment_id=experiment_id)
    call(agent, "authorize", experiment_id=experiment_id)
    randomized = call(
        agent,
        "randomize",
        experiment_id=experiment_id,
        units=[{"unit_id": f"u{index:03d}"} for index in range(units)],
    )
    return randomized["run"]["run_id"], randomized["assignments"]


def test_randomization_requires_authorization(agent) -> None:
    call(agent, "register_protocol", protocol=protocol(), experiment_id="release_unauthorized")

    with pytest.raises(ExperimentationStateError):
        call(
            agent,
            "randomize",
            experiment_id="release_unauthorized",
            units=[{"unit_id": f"u{index:03d}"} for index in range(4)],
        )


def test_assignment_is_balanced_and_reproducible(agent) -> None:
    _, first = _ready_run(agent, "release_seed_a", units=12)
    _, second = _ready_run(agent, "release_seed_b", units=12)

    assert [(row["unit_id"], row["arm"]) for row in first] == [(row["unit_id"], row["arm"]) for row in second]
    arms = {row["arm"] for row in first}
    assert arms == {"control", "treatment"}
    assert all(sum(1 for row in first if row["arm"] == arm) == 6 for arm in arms)


def test_observations_for_units_outside_the_run_block_the_conclusion(agent) -> None:
    """Forged or misrouted evidence is kept and reported, not quietly dropped: the validity
    analysis raises a critical unknown_unit finding and the result is blocking."""
    run_id, assignments = _ready_run(agent, "release_ghost")
    observations = [{"unit_id": "never_randomized", "arm": "treatment", "values": {"y": 9.0}}] + [
        {"unit_id": row["unit_id"], "values": {"y": float(index)}}
        for index, row in enumerate(assignments)
    ]

    call(
        agent,
        "submit_observations",
        experiment_id="release_ghost",
        run_id=run_id,
        observations=observations,
        final=True,
    )
    validity = call(agent, "check_validity", experiment_id="release_ghost", run_id=run_id)["validity"]

    findings = {finding["code"]: finding for finding in validity["findings"]}
    assert "unknown_unit" in findings
    assert findings["unknown_unit"]["severity"] == "critical"
    assert validity["blocking"] is True


def test_a_malformed_import_does_not_start_the_run(agent) -> None:
    """A payload that is refused must not consume the run: it stays ready for a correct import."""
    run_id, _ = _ready_run(agent, "release_bad_payload")

    with pytest.raises(ExperimentationValidationError):
        call(
            agent,
            "submit_observations",
            experiment_id="release_bad_payload",
            run_id=run_id,
            observations=[{"unit_id": "u000", "values": {"undeclared_endpoint": 1.0}}],
            final=False,
        )

    run = call(agent, "get_status", experiment_id="release_bad_payload")["experiment"]["runs"][0]
    assert run["n_rows"] == 0
    assert run["status"] == "ready"


def test_a_run_cannot_be_analysed_before_it_finishes(agent) -> None:
    run_id, _ = _ready_run(agent, "release_early_analysis")

    with pytest.raises(ExperimentationStateError):
        call(agent, "analyze", experiment_id="release_early_analysis", run_id=run_id)


def test_a_known_dataset_produces_the_hand_computed_inference(agent) -> None:
    """Control 1..5 (mean 3) against treatment 3..7 (mean 5): difference 2, pooled SE 1,
    t(8) critical value 2.306, and the protocol tests against a smallest effect of 0.2."""
    run_id, assignments = _ready_run(agent, "release_known_data")
    arms: dict[str, list[str]] = {}
    for row in assignments:
        arms.setdefault(row["arm"], []).append(row["unit_id"])
    observations = [
        {"unit_id": unit, "values": {"y": float(value)}}
        for unit, value in zip(sorted(arms["control"])[:5], [1, 2, 3, 4, 5])
    ] + [
        {"unit_id": unit, "values": {"y": float(value)}}
        for unit, value in zip(sorted(arms["treatment"])[:5], [3, 4, 5, 6, 7])
    ]
    call(
        agent,
        "submit_observations",
        experiment_id="release_known_data",
        run_id=run_id,
        observations=observations,
        final=True,
    )

    primary = call(agent, "analyze", experiment_id="release_known_data", run_id=run_id)["report"]["primary"]

    assert primary["effect"] == pytest.approx(2.0, abs=1e-12)
    assert primary["standard_error"] == pytest.approx(1.0, abs=1e-12)
    assert primary["ci"][0] == pytest.approx(2.0 - 2.306004135, abs=1e-6)
    assert primary["ci"][1] == pytest.approx(2.0 + 2.306004135, abs=1e-6)
    # One-sided test of the oriented effect against the smallest meaningful effect of 0.2.
    assert primary["p_value"] == pytest.approx(0.0547765043, abs=1e-9)
    assert primary["effect_size"]["name"] == "hedges_g"
    assert primary["effect_size"]["value"] == pytest.approx(1.1425003159, abs=1e-9)
    # Significant against zero, but the interval does not clear the practical threshold.
    assert primary["decision"] == "significant_practically_uncertain"


def test_a_report_never_claims_the_null_was_accepted(agent) -> None:
    run_id, assignments = _ready_run(agent, "release_null_language")
    call(
        agent,
        "submit_observations",
        experiment_id="release_null_language",
        run_id=run_id,
        observations=[{"unit_id": row["unit_id"], "values": {"y": 1.0 + index * 0.01}}
                      for index, row in enumerate(assignments)],
        final=True,
    )

    report = call(agent, "analyze", experiment_id="release_null_language", run_id=run_id)["report"]

    assert "never reported as acceptance" in report["not_accepting_null"]
    assert report["decision"] in {
        "supported",
        "significant_practically_uncertain",
        "evidence_against_meaningful_effect",
        "inconclusive",
        "invalid",
        "unsupported",
        "non_inferior",
        "equivalent",
    }

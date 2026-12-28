from __future__ import annotations

import copy
import csv
import json

import numpy as np
import pytest

import domain_helpers as h
from src.agents.stem.modules.domain_contracts import (ReferenceAdapter, TargetContract, check_contract_against_adapter,
                                                      get_reference_adapter, parse_json_object,
                                                      register_reference_adapter, unregister_reference_adapter,
                                                      validate_identifier)
from src.agents.stem.utils.stem_errors import STEMError
from src.training.domain_models.dataset import (assign_splits, generate_records, load_dataset, prepare_dataset,
                                                validate_record, verify_no_leakage)
from src.training.domain_models.settings import load_settings
from src.training.utils.training_errors import DomainBudgetError, DomainDatasetError, DomainModelTrainingError


@pytest.fixture()
def toy(tmp_path, toy_adapter):
    settings = load_settings(h.write_config(tmp_path / "config.yaml"))
    return settings, settings.plan(h.TOY_TARGET)


@pytest.fixture()
def sample(toy):
    settings, plan = toy
    records, failures, _ = generate_records(plan, settings, seed=7, interior=300)
    assert not failures
    return records


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


# -- contracts and units -----------------------------------------------------
def test_units_are_canonicalized_and_incompatible_units_rejected(toy):
    contract = toy[1].contract
    units = {"distance": "cm", "duration": "s", "mode": "1"}
    x = contract.canonicalize({"distance": 250.0, "duration": 2.0, "mode": "boosted"}, units)
    assert x.tolist() == [2.5, 2.0, 1.0]
    for bad_units in ({**units, "distance": "s"}, {**units, "distance": "furlong_x"}):
        with pytest.raises(STEMError):
            contract.canonicalize({"distance": 1.0, "duration": 2.0, "mode": "plain"}, bad_units)


@pytest.mark.parametrize("values", [
    {"distance": 1.0, "duration": 2.0},
    {"distance": 1.0, "duration": 2.0, "mode": "plain", "extra": 1},
    {"distance": float("nan"), "duration": 2.0, "mode": "plain"},
    {"distance": True, "duration": 2.0, "mode": "plain"},
    {"distance": "__import__('os')", "duration": 2.0, "mode": "plain"},
    {"distance": 1.0, "duration": 2.0, "mode": "unseen"},
])
def test_invalid_features_are_rejected(toy, values):
    units = {name: "m" if name == "distance" else "s" if name == "duration" else "1" for name in values}
    with pytest.raises(STEMError):
        toy[1].contract.canonicalize(values, units)


def test_load_settings(subtests):
    with subtests.test("domain bounds and joint constraints"):
        settings = load_settings()
        contract = settings.plan("stem.beam_deflection_ss_udl").contract
        assert contract.domain_violations(np.array([4.0, 1000.0, 1e-4, 2e11])) == []
        assert "out_of_bounds:span" in contract.domain_violations(np.array([40.0, 1000.0, 1e-4, 2e11]))
        assert "constraint:small-deflection" in contract.domain_violations(np.array([12.0, 50000.0, 1e-6, 8e9]))
        assert TargetContract.from_dict(contract.to_dict()).digest == contract.digest
    with subtests.test("default configuration is experimental without thresholds"):
        settings = load_settings()
        assert settings.values["status"] == "experimental"
        for target_id in settings.target_ids:
            plan = settings.plan(target_id)
            assert plan.contract.tolerance_absolute is None and plan.contract.tolerance_relative is None
            assert all(value is None for value in plan.gates.values())
        with pytest.raises(DomainModelTrainingError):
            settings.plan("unknown.target")


def test_builtin_adapters_match_independent_analysis():
    values = {"conductivity": 1.1, "area": 8.0, "delta_temperature": 12.0, "length": 0.2}
    assert get_reference_adapter("engineering_analysis.heat_conduction_1d").run(values) == pytest.approx(
        1.1 * 8.0 * 12.0 / 0.2)
    beam = {"span": 5.0, "load": 2000.0, "second_moment": 5e-5, "youngs_modulus": 2.0e11}
    assert get_reference_adapter("engineering_analysis.beam_deflection_ss_udl").run(beam) == pytest.approx(
        5 * 2000.0 * 5.0 ** 4 / (384 * 2.0e11 * 5e-5))


def test_unregistered_adapter_and_changed_reference_are_rejected(toy):
    with pytest.raises(STEMError):
        get_reference_adapter("os.system")
    scale = {"value": 2.0}
    adapter = ReferenceAdapter(adapter_id="test.mutable", version="1", inputs=(("a", "m"),), output_unit="J",
                               cost_class="numerical", evaluate=lambda v: scale["value"] * v["a"],
                               probes=({"a": 1.0},))
    register_reference_adapter(adapter)
    try:
        payload = toy[1].contract.to_dict()
        payload.update(adapter_id="test.mutable", reference_version=adapter.reference_version(),
                       features=[{"name": "a", "unit": "m", "lower": 0.0, "upper": 1.0}],
                       preprocessing={"feature_transforms": ["identity"], "target_transform": "identity",
                                      "missing_values": "reject"})
        contract = TargetContract.from_dict(payload)
        check_contract_against_adapter(contract)
        scale["value"] = 2.5  # silently changed formula without a version bump
        with pytest.raises(STEMError):
            check_contract_against_adapter(contract)
        with pytest.raises(STEMError):
            register_reference_adapter(adapter)
    finally:
        unregister_reference_adapter("test.mutable")


@pytest.mark.parametrize("text", ['{"a": NaN}', '{"a": 1e999}', '{"a": 1, "a": 2}', "[1]", "{", '{"a": Infinity}'])
def test_strict_json(text):
    with pytest.raises(STEMError):
        parse_json_object(text)


@pytest.mark.parametrize("value", ["..", "../x", "a/b", "a\\b", "", "A", "x" * 97, "a..b", ".hidden"])
def test_identifiers_block_path_traversal(value):
    with pytest.raises(STEMError):
        validate_identifier(value, "id")


# -- configuration -----------------------------------------------------------


def test_configuration_rejects_unknown_keys_and_unregistered_callables(tmp_path, toy_adapter):
    for mutate in (lambda c: c.update(surprise=1),
                   lambda c: c["targets"][h.TOY_TARGET].update(adapter_id="subprocess.run"),
                   lambda c: c.update(status="production")):
        config = h.config_dict()
        mutate(config)
        with pytest.raises(DomainModelTrainingError):
            load_settings(h.write_config(tmp_path / "bad.yaml", config)).plan(h.TOY_TARGET)


# -- records -----------------------------------------------------------------
@pytest.mark.parametrize("change,reason", [
    ({"target_value": float("nan")}, "non_finite_or_missing_number"),
    ({"target_value": None}, "non_finite_or_missing_number"),
    ({"target_unit": "m"}, "invalid_target_unit"),
    ({"target_value": -1.0}, "non_physical_target"),
    ({"reference_version": "old"}, "reference_version_mismatch"),
    ({"fidelity": "guess"}, "fidelity_mismatch"),
    ({"target_id": "other"}, "target_mismatch"),
    ({"reference_status": "failed"}, "reference_failed"),
    ({"sample_id": ""}, "invalid_sample_id"),
    ({"password": "x"}, "unknown_field"),
    ({"source_kind": "telemetry"}, "missing_governance_metadata"),
    ({"features": {"distance": 99.0, "duration": 1.0, "mode": "plain"}}, "outside_domain"),
])
def test_record_rejection_reasons(toy, sample, change, reason):
    record = {**sample[0], **change}
    assert validate_record(record, toy[1].contract) == (None, reason)


def test_missing_required_field_is_not_imputed(toy, sample):
    record = dict(sample[0])
    del record["group_id"]
    assert validate_record(record, toy[1].contract) == (None, "missing_field")


def test_governed_telemetry_is_accepted(toy, sample):
    record = {**sample[0], "source_kind": "telemetry", "authorization": "ticket-1", "source_version": "1",
              "collected_at": "2026-01-01T00:00:00Z", "privacy_classification": "internal", "retention": "90d"}
    row, reason = validate_record(record, toy[1].contract)
    assert reason is None and row.source_kind == "telemetry"


# -- preparation, splits and ingestion ---------------------------------------
def test_preparation_is_deterministic_and_isolated(tmp_path, toy):
    settings, plan = toy
    first = prepare_dataset(plan, settings, tmp_path / "a", seed=11)
    second = prepare_dataset(plan, settings, tmp_path / "b", seed=11)
    other = prepare_dataset(plan, settings, None, seed=12)
    assert first["content_digest"] == second["content_digest"] != other["content_digest"]
    dataset = load_dataset(tmp_path / "a", settings)
    names = ("train", "validation", "calibration", "test", "stress")
    ids = [{r.sample_id for r in dataset.partitions[n].rows} for n in names]
    assert sum(map(len, ids)) == len(set().union(*ids))
    assert all(r.design != "boundary" for n in names[1:] for r in dataset.partitions[n].rows)
    assert all(plan.contract.domain_violations(x) for x in dataset.partitions["stress"].x)
    with pytest.raises(DomainModelTrainingError):
        prepare_dataset(plan, settings, tmp_path / "a", seed=11)  # never overwrites


def test_groups_and_near_duplicates_never_cross_partitions(toy, sample):
    settings, plan = toy
    rows = [validate_record(r, plan.contract)[0] for r in sample]
    rows = [r.__class__(**{**r.__dict__, "group_id": f"project-{i % 25}"}) for i, r in enumerate(rows)
            if r.design == "interior"]
    assignment, _ = assign_splits(plan.contract, rows, settings.section("split"), 3)
    owner = {}
    for row in rows:
        assert owner.setdefault(row.group_id, assignment[row.sample_id]) == assignment[row.sample_id]
    verify_no_leakage(plan.contract, rows, assignment, 1e-4)
    broken = dict(assignment)
    broken[rows[0].sample_id] = "test" if broken[rows[0].sample_id] != "test" else "train"
    with pytest.raises(DomainDatasetError):
        verify_no_leakage(plan.contract, rows, broken, 1e-4)
    near = rows[0].__class__(**{**rows[0].__dict__, "sample_id": "near", "group_id": "lonely",
                                "x": (rows[0].x[0] + 1e-9, rows[0].x[1], rows[0].x[2])})
    assignment, clusters = assign_splits(plan.contract, rows + [near], settings.section("split"), 3)
    assert assignment["near"] == assignment[rows[0].sample_id] and clusters["near"] == clusters[rows[0].sample_id]


def test_chronological_split_runs_forward_in_time(toy, sample):
    settings, plan = toy
    rows = []
    for index, record in enumerate(r for r in sample if r["design"] == "interior"):
        stamp = f"2026-01-{1 + index // 20:02d}T00:00:{index % 20:02d}Z"
        rows.append(validate_record({**record, "event_time": stamp}, plan.contract)[0])
    split = {**settings.section("split"), "strategy": "chronological"}
    assignment, _ = assign_splits(plan.contract, rows, split, 0)
    times = {n: [r.event_time for r in rows if assignment[r.sample_id] == n]
             for n in ("train", "validation", "calibration", "test")}
    assert max(times["train"]) <= min(times["validation"]) and max(times["calibration"]) <= min(times["test"])


def test_jsonl_and_csv_ingestion(tmp_path, toy, sample):
    settings, plan = toy
    usable = [r for r in sample if r["design"] != "stress"]
    summary = prepare_dataset(plan, settings, tmp_path / "j", seed=5,
                              source=write_jsonl(tmp_path / "r.jsonl", usable))
    assert summary["source"]["mode"] == "imported" and summary["rejected_count"] == 0
    path = tmp_path / "r.csv"
    plain = [k for k in usable[0] if k not in ("features", "feature_units")]
    names = ["distance", "duration", "mode"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(plain + [f"feature:{n}" for n in names] + [f"unit:{n}" for n in names])
        for r in usable:
            writer.writerow([r[k] for k in plain] + [r["features"][n] for n in names]
                            + [r["feature_units"][n] for n in names])
    again = prepare_dataset(plan, settings, tmp_path / "c", seed=5, source=path)
    assert again["content_digest"] == summary["content_digest"]


def test_bad_inputs_fail_closed(tmp_path, toy, sample):
    settings, plan = toy
    usable = [r for r in sample if r["design"] != "stress"]
    cases = {
        "empty": [],
        "contradiction": usable + [{**usable[0], "sample_id": "dup", "target_value": usable[0]["target_value"] + 1}],
        "duplicate_id": usable + [usable[0]],
        "one_bad": usable + [{**usable[0], "sample_id": "bad", "target_unit": "m"}],
        "wrong_label": [{**r, "target_value": r["target_value"] * 1.01} for r in usable],
    }
    for name, records in cases.items():
        with pytest.raises(DomainDatasetError):
            prepare_dataset(plan, settings, tmp_path / name, seed=5,
                            source=write_jsonl(tmp_path / f"{name}.jsonl", records))
        assert not (tmp_path / name).exists()
    garbage = tmp_path / "garbage.jsonl"
    garbage.write_text("{not json\n" * 3, encoding="utf-8")
    with pytest.raises(DomainDatasetError):
        prepare_dataset(plan, settings, None, seed=5, source=garbage)
    with pytest.raises(DomainDatasetError):
        prepare_dataset(plan, settings, None, seed=5, source=tmp_path / "missing.parquet")


def test_reference_failures_are_recorded_not_fitted(tmp_path, toy_adapter):
    def flaky(values):
        if values["a"] > 0.8:
            raise RuntimeError("did not converge")
        return 1.0 + values["a"]

    register_reference_adapter(ReferenceAdapter(
        adapter_id="test.flaky", version="1", inputs=(("a", "m"),), output_unit="J", cost_class="numerical",
        evaluate=flaky, probes=({"a": 0.1},)))
    try:
        config = h.config_dict()
        target = copy.deepcopy(config["targets"][h.TOY_TARGET])
        target.update(adapter_id="test.flaky", features=[{"name": "a", "unit": "m", "lower": 0.0, "upper": 1.0}],
                      preprocessing={"feature_transforms": ["identity"], "target_transform": "identity",
                                     "missing_values": "reject"})
        config["targets"] = {"test.flaky_target": target}
        settings = load_settings(h.write_config(tmp_path / "c.yaml", config))
        summary = prepare_dataset(settings.plan("test.flaky_target"), settings, tmp_path / "d", seed=1)
        assert summary["failed_reference_count"] > 0 and 0 < summary["failed_reference_rate"] < 0.5
        dataset = load_dataset(tmp_path / "d", settings)
        assert all(r.x[0] <= 0.8 for m in dataset.partitions.values() for r in m.rows)
        assert (tmp_path / "d" / "failures.jsonl").read_text().strip()
    finally:
        unregister_reference_adapter("test.flaky")


def test_dataset_tampering_is_detected(tmp_path, workspace):
    copy_dir = workspace.copy_dataset(tmp_path / "data")
    records = copy_dir / "records.jsonl"
    records.write_bytes(records.read_bytes().replace(b'"reference_status":"ok"', b'"reference_status":"ok" ', 1))
    with pytest.raises(DomainDatasetError):
        load_dataset(copy_dir, workspace.settings())


def test_time_budget_and_sample_budget(toy):
    settings, plan = toy
    with pytest.raises(DomainBudgetError):
        prepare_dataset(plan, settings, None, seed=1, deadline=0.0)
    with pytest.raises(DomainDatasetError):
        generate_records(plan, settings, seed=1, interior=10_000_000)

from __future__ import annotations

import copy
import json
import shutil
import threading

import numpy as np
import pytest

import domain_helpers as h
from src.agents.stem.modules import domain_bundle as bundle
from src.agents.stem.modules.domain_surrogate import DomainSurrogate, TreeEnsembleRegressor, load_regressor
from src.agents.stem.modules.domain_uncertainty import (BASELINE, LEARNED, absolute_scores, apply_residual,
                                                        conformal_correction, conformal_rank, cqr_scores,
                                                        interval_score, order_endpoints, pinball_loss, residuals)
from src.agents.stem.utils.stem_errors import STEMError
from src.training.domain_models import artifacts
from src.training.domain_models.artifacts import Checkpoints
from src.training.domain_models.dataset import load_dataset
from src.training.domain_models.evaluation import combine, proportion, wilson_interval
from src.training.domain_models.fit import (Objective, fit_boosting, fit_linear, fit_surrogate, fit_uncertainty,
                                            group_folds)
from src.training.utils.training_errors import DomainDatasetError, DomainModelTrainingError


@pytest.fixture(scope="module")
def trained(workspace):
    settings = workspace.settings()
    dataset = load_dataset(workspace.dataset, settings)
    return settings, dataset, settings.plan(h.TOY_TARGET), workspace.pair()


# -- conformal arithmetic -----------------------------------------------------
@pytest.mark.parametrize("n,alpha,k", [(19, 0.05, 19), (18, 0.05, 19), (9, 0.1, 9), (99, 0.1, 90),
                                       (999, 0.05, 950), (0, 0.1, 1)])
def test_conformal_rank_is_exact(n, alpha, k):
    assert conformal_rank(n, alpha) == k


def test_insufficient_calibration_yields_no_interval():
    assert conformal_correction(np.arange(18.0), 0.05) == (None, 19, 18)
    assert conformal_correction(np.arange(19.0), 0.05) == (18.0, 19, 19)
    assert conformal_correction([1.0, np.nan] * 20, 0.1)[0] is None
    assert conformal_correction([], 0.1)[0] is None
    assert conformal_correction([5.0, 1.0, 3.0, 2.0, 4.0], 0.5)[0] == 3.0  # order statistic, not interpolation


def test_scores_crossing_and_interval_metrics():
    y = np.array([0.0, 5.0, 10.0])
    assert absolute_scores(y, np.array([1.0, 5.0, 7.0])).tolist() == [1.0, 0.0, 3.0]
    assert cqr_scores(y, np.full(3, 2.0), np.full(3, 8.0)).tolist() == [2.0, 0.0, 2.0]  # never negative
    low, high, crossed = order_endpoints(np.array([1.0, 3.0]), np.array([2.0, -1.0]))
    assert low.tolist() == [1.0, -1.0] and high.tolist() == [2.0, 3.0] and crossed.tolist() == [False, True]
    assert interval_score(y, np.full(3, 2.0), np.full(3, 8.0), 0.2).tolist() == [26.0, 6.0, 26.0]
    assert pinball_loss(np.array([2.0, -2.0]), np.zeros(2), 0.9).tolist() == pytest.approx([1.8, 0.2])


def test_wilson_and_cluster_intervals():
    low, high = wilson_interval(95, 100)
    assert low == pytest.approx(0.888, abs=1e-3) and high == pytest.approx(0.978, abs=1e-3)
    assert wilson_interval(0, 0) == (None, None)
    grouped = proportion(np.array([True] * 50 + [False] * 50), ["a"] * 50 + ["b"] * 50, 1)
    assert grouped["interval"] == "cluster_bootstrap" and grouped["lower_95"] == 0.0
    assert combine([{"status": "passed"}, {"status": "inconclusive"}]) == "inconclusive"
    assert combine([{"status": "inconclusive"}, {"status": "failed"}]) == "failed"
    assert combine([]) == "inconclusive"


# -- fitting ------------------------------------------------------------------
def test_linear_baseline_recovers_known_function(trained):
    contract = trained[2].contract
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.uniform(0, 10, 200), rng.uniform(0, 5, 200), rng.integers(0, 2, 200)])
    y = 4.0 + 2.0 * x[:, 0] - x[:, 1] + 3.0 * x[:, 2]
    model = fit_linear(x, y, contract, 1e-10)
    assert np.allclose(model.predict(x), y, atol=1e-6)


@pytest.mark.parametrize("objective", [Objective("squared"), Objective("absolute"), Objective("quantile", 0.9)])
def test_boosting_is_deterministic_and_export_is_exact(trained, objective):
    contract = trained[2].contract
    rng = np.random.default_rng(1)
    x = np.column_stack([rng.uniform(0, 10, 300), rng.uniform(0, 5, 300), rng.integers(0, 2, 300)])
    y = np.sin(x[:, 0]) * x[:, 1] + x[:, 2]
    config = {"trees": 40, "depth": 3, "learning_rate": 0.1, "min_leaf": 5}
    first, rounds, fitted = fit_boosting(x, y, objective, config, max_bins=64)
    second, _, _ = fit_boosting(x, y, objective, config, max_bins=64)
    assert rounds == 40 and first.to_payload() == second.to_payload()
    reloaded = load_regressor(json.loads(json.dumps(first.to_payload())), contract)
    assert np.array_equal(reloaded.predict(x), fitted)
    assert np.array_equal(reloaded.predict(x[:7]), fitted[:7])  # batch size independent
    assert objective.loss(y, fitted) < objective.loss(y, np.full(y.size, first.base))


def test_malformed_trees_are_rejected(trained):
    contract = trained[2].contract
    good = {"feature": [0, -1, -1], "threshold": [1.0, 0, 0], "left": [1, -1, -1], "right": [2, -1, -1],
            "value": [0, 1.0, 2.0]}
    payload = {"kind": "tree_ensemble", "base": 0.0, "learning_rate": 0.1, "trees": [good]}
    TreeEnsembleRegressor.from_payload(payload, contract)
    for change in ({"left": [0, -1, -1]}, {"left": [2, -1, -1]}, {"right": [9, -1, -1]}, {"feature": [7, -1, -1]},
                   {"value": [0, float("inf"), 0]}, {"threshold": [1.0]}):
        with pytest.raises(STEMError):
            TreeEnsembleRegressor.from_payload({**payload, "trees": [{**good, **change}]}, contract)
    with pytest.raises(STEMError):
        TreeEnsembleRegressor.from_payload({**payload, "trees": [good] * 2001}, contract)
    chain = {"feature": [0] * 10 + [-1] * 11, "threshold": [0.0] * 21,
             "left": list(range(1, 11)) + [-1] * 11, "right": list(range(11, 21)) + [-1] * 11, "value": [0.0] * 21}
    with pytest.raises(STEMError):
        TreeEnsembleRegressor.from_payload({**payload, "trees": [chain]}, contract)
    with pytest.raises(STEMError):
        load_regressor({"kind": "pickle", "data": "x"}, contract)


def test_group_folds_keep_groups_together():
    clusters = [f"g{i // 5}" for i in range(100)]
    folds = group_folds(clusters, 4, 9)
    assert set(folds) == {0, 1, 2, 3}
    assert all(len({folds[i] for i in range(100) if clusters[i] == c}) == 1 for c in set(clusters))
    with pytest.raises(DomainDatasetError):
        group_folds(["a", "b"], 4, 0)


def test_calibration_labels_only_change_corrections(trained):
    """DS and quantile regressors must never see the calibration or test labels."""
    settings, dataset, plan, _ = trained
    seed = 5
    surrogate, report = fit_surrogate(dataset, plan, settings, seed=seed)
    first, _ = fit_uncertainty(dataset, plan, settings, surrogate, "digest", report["selection"], seed=seed)
    partitions = dict(dataset.partitions)
    for name in ("calibration", "test"):
        original = partitions[name]
        partitions[name] = original.__class__(original.x, original.y * 3.0, original.rows, original.clusters)
    poisoned = dataset.__class__(dataset.contract, dataset.manifest, dataset.directory, partitions)
    again, again_report = fit_surrogate(poisoned, plan, settings, seed=seed)
    second, _ = fit_uncertainty(poisoned, plan, settings, again, "digest", again_report["selection"], seed=seed)
    assert again.to_payload() == surrogate.to_payload()
    assert second.lower.to_payload() == first.lower.to_payload()
    assert second.upper.to_payload() == first.upper.to_payload()
    assert second.calibration[BASELINE]["correction"] > first.calibration[BASELINE]["correction"]


def test_out_of_fold_residuals_are_not_in_sample(trained):
    settings, dataset, plan, pair = trained
    report = artifacts.read_json(dataset.directory.parent / "run" / "training_report.json")["uncertainty"]
    train = dataset.partitions["train"]
    in_sample = np.mean(np.abs(residuals(pair.contract, train.y, pair.surrogate.predict(train.x))))
    assert report["out_of_fold_count"] == len(train)
    assert report["out_of_fold_residual"]["mean_absolute"] > in_sample


def test_interval_contains_calibration_share(trained):
    _, dataset, _, pair = trained
    calibration = dataset.partitions["calibration"]
    point = pair.surrogate.predict(calibration.x)
    for method in (LEARNED, BASELINE):
        low, high = pair.uncertainty.interval(calibration.x, point, method)
        record = pair.uncertainty.calibration[method]
        assert np.sum((calibration.y >= low - 1e-9) & (calibration.y <= high + 1e-9)) >= record["rank"]


def test_log_target_residuals_are_multiplicative():
    from src.training.domain_models.settings import load_settings

    contract = load_settings().plan("stem.beam_deflection_ss_udl").contract
    r = residuals(contract, np.array([2e-3]), np.array([1e-3]))
    assert r[0] == pytest.approx(np.log(2.0))
    assert apply_residual(contract, np.array([1e-3]), r)[0] == pytest.approx(2e-3)
    assert np.isnan(residuals(contract, np.array([1.0]), np.array([-1.0]))[0])


# -- artifacts ----------------------------------------------------------------
def test_round_trip_and_repeatable_predictions(trained):
    _, dataset, _, pair = trained
    x = dataset.partitions["test"].x
    first = pair.surrogate.predict(x)
    assert np.array_equal(first, bundle.load_pair(pair.directory).surrogate.predict(x))
    assert np.array_equal(first, DomainSurrogate.from_payload(pair.surrogate.to_payload()).predict(x))


@pytest.mark.parametrize("name", bundle.PAIR_FILES)
def test_tampering_any_pair_file_is_detected(tmp_path, workspace, name):
    copy_dir = tmp_path / "pair"
    shutil.copytree(workspace.bundle, copy_dir)
    original = (copy_dir / name).read_bytes()
    if name == bundle.PAIR_FILE:
        manifest = json.loads(original)
        manifest["adapter_id"] = "engineering_analysis.heat_conduction_1d"
        (copy_dir / name).write_text(json.dumps(manifest), encoding="utf-8")
    else:
        (copy_dir / name).write_bytes(original.replace(b"1", b"2", 1))
    with pytest.raises(STEMError):
        bundle.load_pair(copy_dir)


def test_missing_oversized_and_mismatched_pairs_fail(tmp_path, workspace, monkeypatch):
    copy_dir = tmp_path / "pair"
    shutil.copytree(workspace.bundle, copy_dir)
    (copy_dir / bundle.UNCERTAINTY_FILE).unlink()
    with pytest.raises(STEMError):
        bundle.load_pair(copy_dir)
    monkeypatch.setattr(bundle, "MAX_MODEL_BYTES", 100)
    with pytest.raises(STEMError):
        bundle.load_pair(workspace.bundle)


def test_dum_cannot_be_paired_with_another_surrogate(tmp_path, trained):
    pair = trained[3]
    other = copy.deepcopy(pair.surrogate)
    other.support.threshold += 1.0
    with pytest.raises(DomainModelTrainingError):
        artifacts.export_pair_bundle(tmp_path / "x", other, pair.uncertainty, {})
    assert not (tmp_path / "x").exists() and list(tmp_path.iterdir()) == []


def test_publication_is_atomic_and_never_overwrites(tmp_path, trained, monkeypatch):
    pair = trained[3]
    target = tmp_path / "bundle"
    real = artifacts.write_json
    calls = {"n": 0}

    def failing(path, payload):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk full")
        return real(path, payload)

    monkeypatch.setattr(artifacts, "write_json", failing)
    with pytest.raises(OSError):
        artifacts.export_pair_bundle(target, pair.surrogate, pair.uncertainty, {})
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(artifacts, "write_json", real)
    outcomes = []

    def publish():
        try:
            artifacts.export_pair_bundle(target, pair.surrogate, pair.uncertainty, {})
            outcomes.append("ok")
        except DomainModelTrainingError:
            outcomes.append("refused")

    threads = [threading.Thread(target=publish) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == 1 and outcomes.count("refused") == 5
    assert [p.name for p in tmp_path.iterdir()] == ["bundle"]
    bundle.load_pair(target)
    with pytest.raises(DomainModelTrainingError):
        artifacts.export_pair_bundle(target, pair.surrogate, pair.uncertainty, {})


def test_checkpoints_verify_identity_and_content(tmp_path):
    store = Checkpoints(tmp_path)
    store.put("fit-a", {"v": 1})
    assert store.get("fit-a") == {"v": 1} and store.get("fit-b") is None and store.reused == 1
    path = next(tmp_path.glob("*.json"))
    path.write_text(path.read_text().replace('"v":1', '"v":2'))
    with pytest.raises(DomainModelTrainingError):
        store.get("fit-a")

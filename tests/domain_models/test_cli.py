from __future__ import annotations

import shutil
import subprocess
import sys

from pathlib import Path

import pytest

import domain_helpers as h
from src.agents.stem.modules.domain_bundle import load_pair, load_surrogate_bundle
from src.training.domain_models import trainer
from src.training.domain_models.artifacts import read_json

ROOT = Path(__file__).resolve().parents[2]


def train(work, model, run, *extra, dataset=None, config=None):
    return h.cli("train", "--config", config or work.config, "--model", model, "--dataset", dataset or work.dataset,
                 "--run-dir", run, *extra)


def test_end_to_end_pipeline_to_safe_runtime_decision(workspace, tmp_path):
    """prepare -> train both -> calibrate -> export -> reload -> evaluate -> benchmark -> promote -> decide."""
    data = workspace.copy_dataset(tmp_path / "data")
    code, out, err = train(workspace, "both", tmp_path / "run", "--require-gates", dataset=data)
    assert code == trainer.EXIT_OK, err
    assert out["verdict"] == "passed" and out["content_digest"] == workspace.pair().manifest["content_digest"]
    bundle = tmp_path / "run" / "bundle"
    pair = load_pair(bundle)
    for command in ("evaluate", "benchmark"):
        code, out, err = h.cli(command, "--config", workspace.config, "--bundle", bundle, "--dataset", data,
                               "--require-gates")
        assert code == trainer.EXIT_OK, (out, err)
        report = read_json(Path(out["report"]))
        assert report["pair_digest"] == pair.pair_digest
    assert report["end_to_end"]["count"] == 40 and report["artifact_bytes"] > 0
    code, out, err = h.cli("promote", "--config", workspace.config, "--bundle", bundle, "--dataset", data,
                           "--approver", "reviewer", "--confirm-digest", pair.pair_digest, "--valid-days", "7",
                           "--artifact-root", tmp_path / "root")
    assert code == trainer.EXIT_OK, err
    decision = h.advisor(tmp_path / "root", pair.version).estimate(h.TOY_TARGET, h.request())
    assert decision.status == "estimate" and decision.pair_digest == pair.pair_digest
    code, _, _ = h.cli("promote", "--config", workspace.config, "--bundle", bundle, "--dataset", data,
                       "--approver", "reviewer", "--confirm-digest", pair.pair_digest, "--valid-days", "7",
                       "--artifact-root", tmp_path / "root")
    assert code == trainer.EXIT_PROMOTION  # an approval is never overwritten


def test_two_stage_training_matches_combined_run(workspace, tmp_path):
    code, _, err = train(workspace, "surrogate", tmp_path / "s")
    assert code == 0, err
    surrogate = load_surrogate_bundle(tmp_path / "s" / "surrogate")
    code, _, err = train(workspace, "uncertainty", tmp_path / "u", "--surrogate", tmp_path / "s" / "surrogate")
    assert code == 0, err
    pair = load_pair(tmp_path / "u" / "bundle")
    assert pair.surrogate_digest == surrogate.surrogate_digest
    assert pair.manifest["content_digest"] == workspace.pair().manifest["content_digest"]  # reproducible


def test_uncertainty_rejects_incompatible_surrogate(workspace, tmp_path):
    assert train(workspace, "surrogate", tmp_path / "s")[0] == 0
    other = tmp_path / "other"
    assert h.cli("prepare", "--config", workspace.config, "--target", h.TOY_TARGET, "--run-dir", other,
                 "--seed", "99")[0] == 0
    code, _, err = train(workspace, "uncertainty", tmp_path / "u", "--surrogate", tmp_path / "s" / "surrogate",
                         "--seed", "99", dataset=other)
    assert code == trainer.EXIT_INVALID and "different dataset" in err["message"]
    heat = tmp_path / "heat"
    config = h.config_dict()
    config["targets"][h.HEAT_TARGET]["loss"] = "squared"
    path = h.write_config(tmp_path / "c.yaml", config)
    assert h.cli("prepare", "--config", path, "--target", h.HEAT_TARGET, "--run-dir", heat)[0] == 0
    code, _, err = train(workspace, "uncertainty", tmp_path / "u2", "--surrogate", tmp_path / "s" / "surrogate",
                         dataset=heat, config=path)
    assert code == trainer.EXIT_INVALID and "contract" in err["message"]
    assert not (tmp_path / "u").exists() and not (tmp_path / "u2").exists()


def test_runs_are_never_overwritten_and_resume_checks_identity(workspace, tmp_path):
    run = tmp_path / "run"
    assert train(workspace, "both", run)[0] == 0
    assert train(workspace, "both", run)[0] == trainer.EXIT_INVALID
    code, out, _ = train(workspace, "both", run, "--resume")
    assert code == 0 and out["already_complete"]
    assert train(workspace, "both", run, "--resume", "--seed", "4")[0] == trainer.EXIT_INVALID
    assert train(workspace, "surrogate", run, "--resume")[0] == trainer.EXIT_INVALID
    shutil.rmtree(run / "bundle")  # an interrupted publication resumes from verified checkpoints
    code, out, err = train(workspace, "both", run, "--resume")
    assert code == 0, err
    assert out["checkpoints_reused"] > 0
    assert out["content_digest"] == workspace.pair().manifest["content_digest"]


def test_budget_exhaustion_publishes_nothing(workspace, tmp_path):
    code, _, err = train(workspace, "both", tmp_path / "run", "--timeout", "0.000001")
    assert code == trainer.EXIT_RUNTIME and err["error"] == "DomainBudgetError"
    assert not (tmp_path / "run" / "bundle").exists()


def test_dry_run_writes_nothing(workspace, tmp_path):
    before = sorted(p.name for p in workspace.dataset.iterdir())
    code, out, err = train(workspace, "both", tmp_path / "run", "--dry-run")
    assert code == 0 and out["dry_run"], err
    code, out, err = h.cli("prepare", "--config", workspace.config, "--target", h.TOY_TARGET,
                           "--run-dir", tmp_path / "data", "--dry-run")
    assert code == 0, err
    assert list(tmp_path.iterdir()) == [] and sorted(p.name for p in workspace.dataset.iterdir()) == before


@pytest.mark.parametrize("extra", [("--workers", "999"), ("--timeout", "1e9"), ("--max-samples", "5"),
                                   ("--seed", "-1"), ("--target", "other.target")])
def test_caps_are_enforced(workspace, tmp_path, extra):
    assert train(workspace, "both", tmp_path / "run", *extra)[0] == trainer.EXIT_INVALID
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("gates,expected,code", [
    ({"max_mae": 1e-12}, "failed", trainer.EXIT_GATES_FAILED),
    ({"max_mae": None}, "inconclusive", trainer.EXIT_INCONCLUSIVE),
])
def test_failed_and_missing_gates(tmp_path, toy_adapter, gates, expected, code):
    config = h.config_dict()
    config["targets"][h.TOY_TARGET]["gates"].update(gates)
    path = h.write_config(tmp_path / "c.yaml", config)
    assert h.cli("prepare", "--config", path, "--target", h.TOY_TARGET, "--run-dir", tmp_path / "d")[0] == 0
    result, out, err = h.cli("train", "--config", path, "--model", "both", "--dataset", tmp_path / "d",
                             "--run-dir", tmp_path / "r", "--require-gates")
    assert result == code and out["verdict"] == expected, err
    pair = load_pair(tmp_path / "r" / "bundle")
    result, _, err = h.cli("promote", "--config", path, "--bundle", tmp_path / "r" / "bundle", "--dataset",
                           tmp_path / "d", "--approver", "x", "--confirm-digest", pair.pair_digest,
                           "--valid-days", "1", "--artifact-root", tmp_path / "root")
    assert result == trainer.EXIT_PROMOTION and not (tmp_path / "root").exists()


def test_reusing_the_test_split_is_inconclusive(tmp_path, toy_adapter):
    config = h.config_dict()
    path = h.write_config(tmp_path / "c.yaml", config)
    assert h.cli("prepare", "--config", path, "--target", h.TOY_TARGET, "--run-dir", tmp_path / "d")[0] == 0
    assert h.cli("train", "--config", path, "--model", "both", "--dataset", tmp_path / "d",
                 "--run-dir", tmp_path / "r1")[0] == 0
    config["support"]["inflation"] = 2.0  # a different candidate scored on the same test rows
    h.write_config(path, config)
    code, out, err = h.cli("train", "--config", path, "--model", "both", "--dataset", tmp_path / "d",
                           "--run-dir", tmp_path / "r2", "--require-gates")
    assert code == trainer.EXIT_INCONCLUSIVE, err
    report = read_json(tmp_path / "r2" / "evaluation.json")
    assert report["test_ledger"]["reused"]


def test_thresholds_edited_after_training_cannot_release(workspace, tmp_path):
    config = h.config_dict()
    config["targets"][h.TOY_TARGET]["gates"]["max_mae"] = 100.0
    path = h.write_config(tmp_path / "c.yaml", config)
    pair = workspace.pair()
    code, out, err = h.cli("evaluate", "--config", path, "--bundle", workspace.bundle, "--dataset",
                           workspace.dataset, "--run-dir", tmp_path, "--require-gates")
    assert code == trainer.EXIT_INCONCLUSIVE, err
    assert [g["reason"] for g in out["unmet_gates"]] == ["configuration_changed"]
    code, _, _ = h.cli("promote", "--config", path, "--bundle", workspace.bundle, "--dataset", workspace.dataset,
                       "--approver", "x", "--confirm-digest", pair.pair_digest, "--valid-days", "1",
                       "--artifact-root", tmp_path / "root")
    assert code == trainer.EXIT_PROMOTION and not (tmp_path / "root").exists()


def test_resumed_run_keeps_its_verdict(tmp_path, toy_adapter):
    config = h.config_dict()
    config["targets"][h.TOY_TARGET]["gates"]["max_mae"] = 1e-12
    path = h.write_config(tmp_path / "c.yaml", config)
    assert h.cli("prepare", "--config", path, "--target", h.TOY_TARGET, "--run-dir", tmp_path / "d")[0] == 0
    command = ("train", "--config", path, "--model", "both", "--dataset", tmp_path / "d", "--run-dir",
               tmp_path / "r", "--require-gates")
    assert h.cli(*command)[0] == trainer.EXIT_GATES_FAILED
    code, out, _ = h.cli(*command, "--resume")
    assert code == trainer.EXIT_GATES_FAILED and out["already_complete"] and out["verdict"] == "failed"


def test_promotion_needs_exact_digest(workspace, tmp_path):
    code, _, _ = h.cli("promote", "--config", workspace.config, "--bundle", workspace.bundle, "--dataset",
                       workspace.dataset, "--approver", "x", "--confirm-digest", "0" * 64, "--valid-days", "1",
                       "--artifact-root", tmp_path / "root")
    assert code == trainer.EXIT_PROMOTION and not (tmp_path / "root").exists()


def test_analytical_fixtures_are_never_promoted(tmp_path, toy_adapter):
    config = h.config_dict()
    config["targets"][h.HEAT_TARGET]["gates"] = h.passing_gates()
    path = h.write_config(tmp_path / "c.yaml", config)
    assert h.cli("prepare", "--config", path, "--target", h.HEAT_TARGET, "--run-dir", tmp_path / "d")[0] == 0
    code, _, err = h.cli("train", "--config", path, "--model", "both", "--dataset", tmp_path / "d",
                         "--run-dir", tmp_path / "r")
    assert code == 0, err
    pair = load_pair(tmp_path / "r" / "bundle")
    code, _, err = h.cli("promote", "--config", path, "--bundle", tmp_path / "r" / "bundle", "--dataset",
                         tmp_path / "d", "--approver", "x", "--confirm-digest", pair.pair_digest,
                         "--valid-days", "1", "--artifact-root", tmp_path / "root")
    assert code == trainer.EXIT_PROMOTION and "fixtures" in err["message"]


def test_invalid_invocations(tmp_path):
    assert h.cli("train", "--model", "both")[0] == trainer.EXIT_INVALID
    assert h.cli("prepare", "--target", "nope", "--run-dir", tmp_path / "d")[0] == trainer.EXIT_INVALID
    assert h.cli("evaluate", "--dataset", tmp_path, "--bundle", tmp_path)[0] == trainer.EXIT_INVALID


def test_entry_point_and_imports_have_no_side_effects(tmp_path):
    done = subprocess.run([sys.executable, str(ROOT / "train_domain_models.py"), "--help"], capture_output=True,
                          text=True, cwd=ROOT, timeout=120)
    assert done.returncode == 0 and "promote" in done.stdout
    script = ("import sys; sys.path.insert(0, sys.argv[1]);"
              "import src.training.domain_models.trainer; import src.agents.stem.modules.domain_runtime;"
              "print('torch' in sys.modules, 'sklearn' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", script, str(ROOT)], capture_output=True, text=True,
                          cwd=tmp_path, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[-2:] == ["False", "False"]
    assert list(tmp_path.iterdir()) == []

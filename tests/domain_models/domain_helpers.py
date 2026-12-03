"""Test-only toy reference, configuration builder and workspace."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import shutil

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.agents.stem.modules.domain_bundle import load_pair
from src.agents.stem.modules.domain_contracts import (ReferenceAdapter, get_reference_adapter,
                                                      register_reference_adapter, registered_reference_adapters)
from src.agents.stem.modules.domain_runtime import DomainModelAdvisor, DomainModelSettings
from src.training.domain_models.settings import DEFAULT_CONFIG_PATH, load_settings
from src.training.domain_models.trainer import main

TOY_ID = "test.numerical_toy"
TOY_TARGET = "test.toy"
HEAT_TARGET = "stem.heat_conduction_1d"
MANDATORY = ["compliance", "safety", "structural_adequacy", "legal_interpretation", "financial_decision",
             "exact_geometry"]


def toy_function(values):
    if values["mode"] not in ("plain", "boosted"):
        raise ValueError("unsupported mode")
    bonus = 5.0 if values["mode"] == "boosted" else 0.0
    return 10.0 + 3.0 * values["distance"] + 2.0 * values["duration"] ** 2 + bonus


def register_toy():
    if TOY_ID not in registered_reference_adapters():
        register_reference_adapter(ReferenceAdapter(
            adapter_id=TOY_ID, version="1",
            inputs=(("distance", "m"), ("duration", "s"), ("mode", "1")), output_unit="J",
            cost_class="numerical", evaluate=toy_function,
            probes=({"distance": 1.0, "duration": 2.0, "mode": "plain"},), thread_safe=True,
            description="test-only toy"))
    return get_reference_adapter(TOY_ID)


def passing_gates():
    return {"min_train_count": 100, "min_calibration_count": 50, "min_test_count": 40, "max_mae": 5.0,
            "max_p99_absolute_error": 20.0, "max_tolerance_violation_rate": 0.2,
            "min_coverage_lower_confidence": 0.6, "max_median_interval_width": 30.0,
            "max_unsafe_acceptance_upper_confidence": 0.3, "min_acceptance_rate": 0.3,
            "min_baseline_mae_improvement": 0.5, "min_net_speedup": 0.0, "allow_baseline_interval": True}


def config_dict():
    base = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))["domain_models_training"]
    config = copy.deepcopy(base)
    config["sampling"] = {"interior": 900, "boundary": 24, "stress": 40, "stress_margin": 0.2, "repeat_checks": 5}
    config["surrogate"]["tree_grid"] = [{"trees": 150, "depth": 4, "learning_rate": 0.1, "min_leaf": 5}]
    config["surrogate"]["linear_l2"] = [1.0e-8]
    config["uncertainty"]["folds"] = 4
    config["uncertainty"]["tree_grid"] = [{"trees": 60, "depth": 2, "learning_rate": 0.1, "min_leaf": 20}]
    config["support"]["max_points"] = 400
    config["benchmark"] = {"repeats": 1, "max_cases": 40, "shadow_every": 10}
    config["targets"][TOY_TARGET] = {
        "adapter_id": TOY_ID,
        "features": [{"name": "distance", "unit": "m", "lower": 0.0, "upper": 10.0},
                     {"name": "duration", "unit": "s", "lower": 0.0, "upper": 5.0},
                     {"name": "mode", "unit": "1", "kind": "categorical", "categories": ["plain", "boosted"]}],
        "constraints": [],
        "target": {"name": "energy", "unit": "J", "lower": 0.0},
        "preprocessing": {"feature_transforms": ["identity"] * 3, "target_transform": "identity",
                          "missing_values": "reject"},
        "fidelity": "test_toy",
        "tolerance": {"absolute": 8.0, "relative": None, "relative_floor": 1.0},
        "uses": {"eligible": ["exploratory"], "mandatory_reference": MANDATORY},
        "loss": "squared",
        "gates": passing_gates(),
    }
    return config


def write_config(path: Path, config=None) -> Path:
    path.write_text(yaml.safe_dump({"domain_models_training": config or config_dict()}, sort_keys=False),
                    encoding="utf-8")
    return path


def cli(*argv):
    """Run the CLI in process; returns (exit_code, parsed stdout, parsed stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(item) for item in argv])

    def parsed(stream):
        text = stream.getvalue()
        start = text.find("{\n")
        return json.loads(text[start:]) if start >= 0 else None

    return code, parsed(out), parsed(err)


@dataclass
class Workspace:
    root: Path
    config: Path
    dataset: Path
    run: Path

    @property
    def bundle(self) -> Path:
        return self.run / "bundle"

    def settings(self):
        return load_settings(self.config)

    def pair(self):
        return load_pair(self.bundle)

    def copy_dataset(self, target: Path) -> Path:
        shutil.copytree(self.dataset, target)
        (target / "test_ledger.jsonl").unlink(missing_ok=True)
        return target


def build_workspace(root: Path) -> Workspace:
    work = Workspace(root, write_config(root / "config.yaml"), root / "data", root / "run")
    code, _, err = cli("prepare", "--config", work.config, "--target", TOY_TARGET, "--run-dir", work.dataset)
    assert code == 0, err
    code, _, err = cli("train", "--config", work.config, "--model", "both", "--dataset", work.dataset,
                       "--run-dir", work.run, "--require-gates")
    assert code == 0, (err, (work.run / "evaluation.json").read_text() if (work.run / "evaluation.json").exists()
                       else None)
    return work


def request(distance=4.0, duration=2.0, mode="plain", distance_unit="m"):
    return {"distance": {"value": distance, "unit": distance_unit}, "duration": {"value": duration, "unit": "s"},
            "mode": {"value": mode, "unit": "1"}}


def approve(work: Workspace, artifact_root: Path):
    pair = work.pair()
    code, out, err = cli("promote", "--config", work.config, "--bundle", work.bundle, "--dataset", work.dataset,
                         "--approver", "test-reviewer", "--confirm-digest", pair.pair_digest,
                         "--valid-days", "30", "--artifact-root", artifact_root)
    assert code == 0, err
    return pair, Path(out["approval"])


def advisor(artifact_root: Path, version: str, **overrides):
    mapping = {"enabled": True, "artifact_root": str(artifact_root), "shadow_every": 0,
               "targets": {TOY_TARGET: {"adapter_id": TOY_ID, "version": version}}}
    clock = overrides.pop("clock", None)
    telemetry = overrides.pop("telemetry", None)
    mapping.update(overrides)
    kwargs = {}
    if clock:
        kwargs["clock"] = clock
    if telemetry:
        kwargs["telemetry"] = telemetry
    return DomainModelAdvisor(DomainModelSettings.from_mapping(mapping), **kwargs)

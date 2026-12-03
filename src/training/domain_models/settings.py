"""Private configuration of the domain-model training pipeline."""
from __future__ import annotations

import math

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from src.agents.stem.modules.domain_contracts import (CONTRACT_SCHEMA, TargetContract, digest_payload,
                                                      get_reference_adapter, validate_identifier)
from src.agents.stem.utils.stem_errors import STEMError
from src.utils.configuration import bind_config  # pyright: ignore[reportMissingImports]

from ..utils.training_errors import DomainModelTrainingError

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPOSITORY_ROOT / "src/training/configs/domain_models_config.yaml"
ROOT_KEY = "domain_models_training"
TRAINING_SCHEMA = "slai.domain.training/1"
PARTITIONS = ("train", "validation", "calibration", "test")

_BINDING = bind_config(DEFAULT_CONFIG_PATH)

#: Every gate must be declared before a candidate can receive a verdict.
GATE_KEYS = (
    "min_train_count", "min_calibration_count", "min_test_count", "max_mae", "max_p99_absolute_error",
    "max_tolerance_violation_rate", "min_coverage_lower_confidence", "max_median_interval_width",
    "max_unsafe_acceptance_upper_confidence", "min_acceptance_rate", "min_baseline_mae_improvement",
    "min_net_speedup", "allow_baseline_interval",
)

_SECTIONS: Dict[str, Tuple[str, ...]] = {
    "budgets": ("max_samples", "max_input_bytes", "timeout_seconds", "max_workers", "max_versions_per_target"),
    "split": ("strategy", "fractions", "seed", "near_duplicate_resolution"),
    "sampling": ("interior", "boundary", "stress", "stress_margin", "repeat_checks"),
    "ingestion": ("max_rejected_fraction", "reference_check_fraction", "reference_check_rtol"),
    "surrogate": ("tree_grid", "linear_l2", "parsimony", "tail_weight", "max_bins"),
    "uncertainty": ("alpha", "folds", "tree_grid", "min_method_improvement"),
    "support": ("max_points", "quantile", "inflation"),
    "benchmark": ("repeats", "max_cases", "shadow_every"),
}


def _fail(message: str, **context: Any) -> DomainModelTrainingError:
    return DomainModelTrainingError(message, code="domain_config_error", context=context)


def _number(value: Any, name: str, low: float, high: float, *, integer: bool = False) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not low <= value <= high or (integer and not isinstance(value, int)):
        raise _fail(f"{name} must be {'an integer' if integer else 'a number'} in [{low}, {high}]", field=name)
    return value


def _tree_grid(value: Any, name: str) -> None:
    if not isinstance(value, list) or not 1 <= len(value) <= 64:
        raise _fail(f"{name} must list 1-64 tree configurations")
    for item in value:
        if not isinstance(item, Mapping) or set(item) != {"trees", "depth", "learning_rate", "min_leaf"}:
            raise _fail(f"{name} entries need trees, depth, learning_rate and min_leaf")
        _number(item["trees"], f"{name}.trees", 1, 2000, integer=True)
        _number(item["depth"], f"{name}.depth", 1, 8, integer=True)
        _number(item["learning_rate"], f"{name}.learning_rate", 1e-4, 1.0)
        _number(item["min_leaf"], f"{name}.min_leaf", 1, 100000, integer=True)


@dataclass(frozen=True)
class TargetPlan:
    """Everything declared for one target before any data is fitted."""

    contract: TargetContract
    loss: str
    alpha: float
    gates: Optional[Mapping[str, Any]]


@dataclass(frozen=True)
class TrainingSettings:
    values: Mapping[str, Any]
    path: Path

    def section(self, name: str) -> Dict[str, Any]:
        return dict(self.values[name])

    @property
    def target_ids(self) -> Tuple[str, ...]:
        return tuple(sorted(self.values["targets"]))

    def target_digest(self, target_id: str) -> str:
        """Identity of every setting that can influence this target's run."""
        shared = {key: value for key, value in self.values.items() if key != "targets"}
        return digest_payload({"shared": shared, "target": self.values["targets"][target_id]})

    def plan(self, target_id: str) -> TargetPlan:
        raw = self.values["targets"].get(target_id)
        if raw is None:
            raise _fail("Unknown target; register it in the training configuration", target_id=str(target_id))
        required = {"adapter_id", "features", "target", "preprocessing", "fidelity", "tolerance", "uses", "loss"}
        optional = {"constraints", "alpha", "gates", "reference_version", "description"}
        if not isinstance(raw, Mapping) or required - set(raw) or set(raw) - required - optional:
            raise _fail("Target definition has missing or unknown keys", target_id=target_id,
                        missing=sorted(required - set(raw or {})),
                        unknown=sorted(set(raw or {}) - required - optional))
        try:
            adapter = get_reference_adapter(raw["adapter_id"])
            live = adapter.reference_version()
            pinned = raw.get("reference_version")
            if pinned is not None and pinned != live:
                raise _fail("Pinned reference_version differs from the live reference", target_id=target_id,
                            pinned=pinned, live=live)
            contract = TargetContract.from_dict({
                "schema": CONTRACT_SCHEMA, "target_id": target_id, "adapter_id": raw["adapter_id"],
                "reference_version": live, "features": raw["features"],
                "constraints": raw.get("constraints") or [], "target": raw["target"],
                "preprocessing": raw["preprocessing"], "fidelity": raw["fidelity"],
                "tolerance": raw["tolerance"], "uses": raw["uses"]})
            declared = {spec.name: spec.unit for spec in contract.features}
            if declared != dict(adapter.inputs) or contract.target_unit != adapter.output_unit:
                raise _fail("Target features/units must match the reference adapter", target_id=target_id)
        except STEMError as exc:
            raise _fail("Invalid target contract", target_id=target_id, reason=str(exc)) from exc
        loss = raw["loss"]
        if loss not in ("squared", "absolute"):
            raise _fail("loss must be 'squared' or 'absolute'", target_id=target_id)
        alpha = _number(raw.get("alpha", self.values["uncertainty"]["alpha"]), "alpha", 1e-4, 0.5)
        gates = raw.get("gates")
        if gates is not None:
            if not isinstance(gates, Mapping) or set(gates) - set(GATE_KEYS):
                raise _fail("gates contains unknown keys", target_id=target_id)
            for key, value in gates.items():
                if key == "allow_baseline_interval":
                    if value is not None and not isinstance(value, bool):
                        raise _fail("allow_baseline_interval must be boolean or null")
                elif value is not None:
                    _number(value, f"gates.{key}", -1e300, 1e300)
        return TargetPlan(contract, loss, float(alpha), None if gates is None else dict(gates))


def parse_settings(values: Mapping[str, Any], path: Path) -> TrainingSettings:
    if not isinstance(values, Mapping) or values.get("schema_version") != TRAINING_SCHEMA:
        raise _fail("Unsupported or missing training schema_version")
    expected = {"schema_version", "status", "targets", *_SECTIONS}
    if set(values) != expected:
        raise _fail("Training configuration has missing or unknown sections",
                    missing=sorted(expected - set(values)), unknown=sorted(set(values) - expected))
    if values["status"] != "experimental":
        raise _fail("The configuration status must remain 'experimental'; release is decided per pair")
    for name, keys in _SECTIONS.items():
        if not isinstance(values[name], Mapping) or set(values[name]) != set(keys):
            raise _fail(f"{name} must declare exactly {list(keys)}", section=name)
    budgets = values["budgets"]
    _number(budgets["max_samples"], "max_samples", 100, 2_000_000, integer=True)
    _number(budgets["max_input_bytes"], "max_input_bytes", 1024, 2_000_000_000, integer=True)
    _number(budgets["timeout_seconds"], "timeout_seconds", 1, 604800)
    _number(budgets["max_workers"], "max_workers", 1, 64, integer=True)
    _number(budgets["max_versions_per_target"], "max_versions_per_target", 1, 1000, integer=True)
    split = values["split"]
    if split["strategy"] not in ("group", "chronological"):
        raise _fail("split.strategy must be 'group' or 'chronological'")
    fractions = split["fractions"]
    if not isinstance(fractions, Mapping) or set(fractions) != set(PARTITIONS):
        raise _fail("split.fractions must cover train/validation/calibration/test")
    for name in PARTITIONS:
        _number(fractions[name], f"fractions.{name}", 0.01, 0.95)
    if not math.isclose(sum(fractions.values()), 1.0, abs_tol=1e-9):
        raise _fail("split fractions must sum to 1")
    _number(split["seed"], "split.seed", 0, 2**31 - 1, integer=True)
    _number(split["near_duplicate_resolution"], "near_duplicate_resolution", 1e-12, 0.1)
    sampling = values["sampling"]
    for key in ("interior", "boundary", "stress", "repeat_checks"):
        _number(sampling[key], f"sampling.{key}", 0, 2_000_000, integer=True)
    _number(sampling["stress_margin"], "stress_margin", 0.0, 5.0)
    ingestion = values["ingestion"]
    _number(ingestion["max_rejected_fraction"], "max_rejected_fraction", 0.0, 1.0)
    _number(ingestion["reference_check_fraction"], "reference_check_fraction", 0.0, 1.0)
    _number(ingestion["reference_check_rtol"], "reference_check_rtol", 0.0, 1.0)
    surrogate = values["surrogate"]
    _tree_grid(surrogate["tree_grid"], "surrogate.tree_grid")
    if not isinstance(surrogate["linear_l2"], list) or not surrogate["linear_l2"]:
        raise _fail("linear_l2 must be a non-empty list")
    for item in surrogate["linear_l2"]:
        _number(item, "linear_l2", 0.0, 1e12)
    _number(surrogate["parsimony"], "parsimony", 0.0, 1.0)
    _number(surrogate["tail_weight"], "tail_weight", 0.0, 100.0)
    _number(surrogate["max_bins"], "max_bins", 4, 1024, integer=True)
    uncertainty = values["uncertainty"]
    _number(uncertainty["alpha"], "alpha", 1e-4, 0.5)
    _number(uncertainty["folds"], "folds", 2, 20, integer=True)
    _tree_grid(uncertainty["tree_grid"], "uncertainty.tree_grid")
    _number(uncertainty["min_method_improvement"], "min_method_improvement", 0.0, 1.0)
    support = values["support"]
    _number(support["max_points"], "support.max_points", 10, 2000, integer=True)
    _number(support["quantile"], "support.quantile", 0.5, 1.0)
    _number(support["inflation"], "support.inflation", 1.0, 10.0)
    benchmark = values["benchmark"]
    _number(benchmark["repeats"], "benchmark.repeats", 1, 100, integer=True)
    _number(benchmark["max_cases"], "benchmark.max_cases", 1, 100000, integer=True)
    _number(benchmark["shadow_every"], "benchmark.shadow_every", 0, 100000, integer=True)
    targets = values["targets"]
    if not isinstance(targets, Mapping) or not targets:
        raise _fail("At least one target must be declared")
    for target_id in targets:
        validate_identifier(target_id, "target_id")
    return TrainingSettings(dict(values), path)


def load_settings(config_path: Optional[Path | str] = None) -> TrainingSettings:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    try:
        loaded = _BINDING.load(path, force_reload=True)
    except Exception as exc:
        raise _fail("Unable to read the training configuration", path=str(path), reason=type(exc).__name__) from exc
    section = loaded.get(ROOT_KEY)
    if not isinstance(section, Mapping):
        raise _fail(f"Configuration needs a '{ROOT_KEY}' mapping", path=str(path))
    return parse_settings(section, path.resolve())


__all__ = ["REPOSITORY_ROOT", "DEFAULT_CONFIG_PATH", "ROOT_KEY", "TRAINING_SCHEMA", "PARTITIONS", "GATE_KEYS",
           "TargetPlan", "TrainingSettings", "parse_settings", "load_settings"]

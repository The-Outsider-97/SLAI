"""Bounded, deterministic NumPy fitting for DomainSurrogate and its DUM.

No new dependency is introduced: the tree learner is a small histogram CART
gradient booster that supports squared, absolute (leaf medians) and pinball
(leaf quantiles) objectives and exports exactly the JSON representation the
runtime evaluates.

Data roles are fixed: ``train`` fits, ``validation`` selects, ``calibration``
only sets conformal corrections and ``test`` is never read here.
"""
from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np  # type: ignore

from src.agents.stem.modules.domain_contracts import TargetContract, digest_bytes, digest_payload
from src.agents.stem.modules.domain_surrogate import (ConstantRegressor, DomainSurrogate, LinearRegressor,
                                                      SupportRegion, TreeEnsembleRegressor, linear_design,
                                                      load_regressor, transform_features)
from src.agents.stem.modules.domain_uncertainty import (BASELINE, LEARNED, DomainUncertaintyModel,
                                                        absolute_scores, conformal_correction, cqr_scores,
                                                        interval_score, order_endpoints, pinball_loss,
                                                        quantile_levels, residuals)

from ..utils.training_errors import DomainDatasetError, DomainModelTrainingError
from .artifacts import Checkpoints
from .dataset import Dataset, Matrix, check_deadline
from .settings import TargetPlan, TrainingSettings

EARLY_STOP_PATIENCE = 60
_FAMILY_ORDER = {"constant": 0, "linear": 1, "tree": 2}


# ---------------------------------------------------------------------------
# Histogram gradient boosting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Objective:
    """``squared``, ``absolute`` or ``quantile`` (with level ``tau``)."""

    name: str
    tau: float = 0.5

    def leaf(self, residual: np.ndarray) -> float:
        if self.name == "squared":
            return float(np.mean(residual))
        return float(np.quantile(residual, self.tau if self.name == "quantile" else 0.5))

    def gradient(self, residual: np.ndarray) -> np.ndarray:
        if self.name == "squared":
            return residual
        if self.name == "absolute":
            return np.sign(residual)
        return np.where(residual > 0, self.tau, self.tau - 1.0)

    def loss(self, target: np.ndarray, prediction: np.ndarray) -> float:
        if self.name == "squared":
            return float(np.mean((target - prediction) ** 2))
        if self.name == "absolute":
            return float(np.mean(np.abs(target - prediction)))
        return float(np.mean(pinball_loss(target, prediction, self.tau)))


def bin_edges(z: np.ndarray, max_bins: int) -> List[np.ndarray]:
    edges: List[np.ndarray] = []
    for column in z.T:
        unique = np.unique(column)
        if unique.size <= max_bins:
            edges.append((unique[:-1] + unique[1:]) / 2.0)
        else:
            edges.append(np.unique(np.quantile(column, np.linspace(0.0, 1.0, max_bins + 1)[1:-1])))
    return edges


def binned(z: np.ndarray, edges: Sequence[np.ndarray]) -> np.ndarray:
    """``bin <= k`` is exactly ``z <= edges[k]``, the runtime comparison."""
    return np.column_stack([np.searchsorted(edge, z[:, i], side="left") for i, edge in enumerate(edges)])


def _grow(codes: np.ndarray, edges: Sequence[np.ndarray], gradient: np.ndarray, depth: int, min_leaf: int
          ) -> Tuple[Dict[str, List[Any]], np.ndarray]:
    rows, width = codes.shape
    bins = max(edge.size for edge in edges) + 1
    valid = np.arange(bins)[None, :] < np.array([edge.size for edge in edges])[:, None]
    tree: Dict[str, List[Any]] = {"feature": [-1], "threshold": [0.0], "left": [-1], "right": [-1], "value": [0.0]}
    node_of = np.zeros(rows, dtype=np.intp)
    frontier = [0]
    offsets = np.arange(width) * bins
    for _ in range(depth):
        if not frontier:
            break
        slot_of_node = np.full(len(tree["feature"]), -1, dtype=np.intp)
        slot_of_node[frontier] = np.arange(len(frontier))
        slots = slot_of_node[node_of]
        active = np.nonzero(slots >= 0)[0]
        code = (slots[active][:, None] * (width * bins) + offsets[None, :] + codes[active]).ravel()
        size = len(frontier) * width * bins
        counts = np.bincount(code, minlength=size).reshape(len(frontier), width, bins).astype(np.float64)
        sums = np.bincount(code, weights=np.repeat(gradient[active], width),
                           minlength=size).reshape(len(frontier), width, bins)
        squares = np.bincount(slots[active], weights=gradient[active] ** 2, minlength=len(frontier))
        left_n, left_s = np.cumsum(counts, axis=2), np.cumsum(sums, axis=2)
        total_n, total_s = left_n[:, :, -1:], left_s[:, :, -1:]
        right_n, right_s = total_n - left_n, total_s - left_s
        allowed = valid[None, :, :] & (left_n >= min_leaf) & (right_n >= min_leaf)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = left_s ** 2 / left_n + right_s ** 2 / right_n - total_s ** 2 / total_n
        gain = np.where(allowed, gain, -np.inf).reshape(len(frontier), -1)
        best = np.argmax(gain, axis=1)
        next_frontier: List[int] = []
        for slot, node in enumerate(frontier):
            if not gain[slot, best[slot]] > 1e-12 * squares[slot]:
                continue
            feature, cut = divmod(int(best[slot]), bins)
            left, right = len(tree["feature"]), len(tree["feature"]) + 1
            for key, value in (("feature", -1), ("threshold", 0.0), ("left", -1), ("right", -1), ("value", 0.0)):
                tree[key].extend([value, value])
            tree["feature"][node], tree["threshold"][node] = feature, float(edges[feature][cut])
            tree["left"][node], tree["right"][node] = left, right
            members = np.nonzero(node_of == node)[0]
            goes_left = codes[members, feature] <= cut
            node_of[members[goes_left]] = left
            node_of[members[~goes_left]] = right
            next_frontier.extend([left, right])
        frontier = next_frontier
    return tree, node_of


def _route(tree: Mapping[str, Sequence[Any]], codes: np.ndarray, edges: Sequence[np.ndarray]) -> np.ndarray:
    node_of = np.zeros(codes.shape[0], dtype=np.intp)
    for node, feature in enumerate(tree["feature"]):
        if feature < 0:
            continue
        members = np.nonzero(node_of == node)[0]
        cut = int(np.searchsorted(edges[feature], tree["threshold"][node], side="left"))
        goes_left = codes[members, feature] <= cut
        node_of[members[goes_left]] = tree["left"][node]
        node_of[members[~goes_left]] = tree["right"][node]
    return node_of


def fit_boosting(z: np.ndarray, target: np.ndarray, objective: Objective, config: Mapping[str, Any], *,
                 max_bins: int, validation: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                 deadline: Optional[float] = None) -> Tuple[TreeEnsembleRegressor, int, np.ndarray]:
    """Return ``(model, rounds, training_predictions)``.

    With ``validation`` the ensemble is truncated at the best validation round
    (possibly zero).  Without it exactly ``config['trees']`` rounds are fitted.
    """
    rate, depth, min_leaf = float(config["learning_rate"]), int(config["depth"]), int(config["min_leaf"])
    edges = bin_edges(z, max_bins)
    codes = binned(z, edges)
    base = objective.leaf(target)
    prediction = np.full(target.size, base, dtype=np.float64)
    if validation is not None:
        held_codes = binned(validation[0], edges)
        held = np.full(validation[1].size, base, dtype=np.float64)
        best_loss, best_round = objective.loss(validation[1], held), 0
    history = [prediction.copy()] if validation is not None else []
    trees: List[Dict[str, List[Any]]] = []
    for round_index in range(1, int(config["trees"]) + 1):
        check_deadline(deadline)
        residual = target - prediction
        tree, node_of = _grow(codes, edges, objective.gradient(residual), depth, min_leaf)
        order = np.argsort(node_of, kind="stable")
        present, starts = np.unique(node_of[order], return_index=True)
        for node, start, stop in zip(present, starts, [*starts[1:], order.size]):
            tree["value"][int(node)] = objective.leaf(residual[order[start:stop]])
        values = np.asarray(tree["value"])
        prediction = prediction + rate * values[node_of]
        trees.append(tree)
        if validation is not None:
            held = held + rate * values[_route(tree, held_codes, edges)]
            loss = objective.loss(validation[1], held)
            if loss < best_loss:
                best_loss, best_round, history = loss, round_index, [prediction.copy()]
            elif round_index - best_round >= EARLY_STOP_PATIENCE:
                break
    rounds = len(trees) if validation is None else best_round
    model = TreeEnsembleRegressor(z.shape[1], base, rate, trees[:rounds])
    return model, rounds, prediction if validation is None else history[0]


def fit_linear(z: np.ndarray, target: np.ndarray, contract: TargetContract, l2: float) -> LinearRegressor:
    design = linear_design(z, contract)
    mean = design.mean(axis=0)
    scale = design.std(axis=0)
    scale[scale <= 0] = 1.0
    standardized = (design - mean) / scale
    intercept = float(target.mean())
    # Ridge as an augmented least-squares problem: stable when columns are collinear.
    augmented = np.vstack([standardized, math.sqrt(l2) * np.eye(standardized.shape[1])])
    response = np.concatenate([target - intercept, np.zeros(standardized.shape[1])])
    coefficients = np.linalg.lstsq(augmented, response, rcond=None)[0]
    return LinearRegressor(contract, mean, scale, coefficients, intercept)


# ---------------------------------------------------------------------------
# DomainSurrogate
# ---------------------------------------------------------------------------
def transform_target(contract: TargetContract, y: np.ndarray) -> np.ndarray:
    if contract.target_transform != "log":
        return np.asarray(y, dtype=np.float64)
    if not np.all(y > 0):
        raise DomainDatasetError("A log target transform requires strictly positive targets")
    return np.log(y)


def surrogate_candidates(plan: TargetPlan, settings: TrainingSettings) -> List[Dict[str, Any]]:
    options = settings.section("surrogate")
    specs: List[Dict[str, Any]] = [{"family": "constant"}]
    specs += [{"family": "linear", "l2": float(l2)} for l2 in options["linear_l2"]]
    specs += [{"family": "tree", "loss": plan.loss, "config": dict(config)} for config in options["tree_grid"]]
    return specs


def fit_candidate(spec: Mapping[str, Any], contract: TargetContract, x: np.ndarray, y: np.ndarray, *,
                  max_bins: int, validation: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                  deadline: Optional[float] = None) -> Tuple[Any, Dict[str, Any]]:
    """Fit one DS candidate.  All preprocessing statistics come from ``x, y``."""
    z = transform_features(contract, x)
    target = transform_target(contract, y)
    if spec["family"] == "constant":
        return ConstantRegressor(float(np.median(target))), dict(spec)
    if spec["family"] == "linear":
        return fit_linear(z, target, contract, spec["l2"]), dict(spec)
    objective = Objective(spec["loss"])
    config = dict(spec["config"])
    held = None
    if validation is not None:
        held = (transform_features(contract, validation[0]), transform_target(contract, validation[1]))
    model, rounds, trained = fit_boosting(z, target, objective, config, max_bins=max_bins,
                                          validation=held, deadline=deadline)
    # Export parity: the loaded representation must reproduce the trainer exactly.
    reloaded = load_regressor(model.to_payload(), contract).predict(z)
    if not np.array_equal(reloaded, trained):
        raise DomainModelTrainingError("Exported tree ensemble differs from the fitted model",
                                       code="domain_export_parity",
                                       context={"max_difference": float(np.max(np.abs(reloaded - trained)))})
    selected = {**dict(spec), "config": {**config, "trees": max(rounds, 1)}, "rounds": rounds}
    return model, selected


def point_predictions(contract: TargetContract, regressor: Any, x: np.ndarray) -> np.ndarray:
    raw = regressor.predict(transform_features(contract, x))
    if contract.target_transform == "log":
        with np.errstate(over="ignore"):
            raw = np.exp(raw)
    return raw


def selection_score(contract: TargetContract, y: np.ndarray, point: np.ndarray, tail_weight: float
                    ) -> Dict[str, float]:
    valid = contract.valid_output(point)
    error = np.abs(point[valid] - y[valid])
    if error.size == 0:
        return {"invalid_rate": 1.0, "mae": float("inf"), "p95": float("inf"), "score": float("inf")}
    mae, p95 = float(error.mean()), float(np.quantile(error, 0.95))
    return {"invalid_rate": float(1.0 - valid.mean()), "mae": mae, "p95": p95,
            "score": mae + tail_weight * p95}


def build_support(contract: TargetContract, train: Matrix, validation: Matrix, options: Mapping[str, Any],
                  seed: int) -> SupportRegion:
    count = min(int(options["max_points"]), len(train))
    chosen = np.sort(np.random.default_rng(seed).permutation(len(train))[:count])
    region = SupportRegion(contract, SupportRegion.normalize(contract, train.x[chosen]), 0.0)
    distances = region.distances(validation.x)
    region.threshold = float(np.quantile(distances, options["quantile"]) * options["inflation"])
    return region


def _checkpoint_key(dataset: Dataset, settings: TrainingSettings, seed: int, stage: str, spec: Any) -> str:
    return digest_payload({"dataset": dataset.content_digest, "seed": seed, "stage": stage, "spec": spec,
                           "config": settings.target_digest(dataset.contract.target_id)})


def _simplicity(entry: Mapping[str, Any]) -> Tuple[int, int, float]:
    spec = entry["spec"]
    config = spec.get("config") or {}
    return (_FAMILY_ORDER[spec["family"]], int(config.get("trees", 0)) * 2 ** int(config.get("depth", 0)),
            -float(spec.get("l2", 0.0)))


def fit_surrogate(dataset: Dataset, plan: TargetPlan, settings: TrainingSettings, *, seed: int,
                  checkpoints: Optional[Checkpoints] = None, deadline: Optional[float] = None
                  ) -> Tuple[DomainSurrogate, Dict[str, Any]]:
    contract = dataset.contract
    checkpoints = checkpoints or Checkpoints(None)
    options = settings.section("surrogate")
    train, validation = dataset.partitions["train"], dataset.partitions["validation"]
    if len(train) < settings.section("uncertainty")["folds"] or len(validation) == 0:
        raise DomainDatasetError("Training and validation partitions are too small")
    results: List[Dict[str, Any]] = []
    for spec in surrogate_candidates(plan, settings):
        check_deadline(deadline)
        key = _checkpoint_key(dataset, settings, seed, "surrogate", spec)
        saved = checkpoints.get(key)
        if saved is None:
            model, selected = fit_candidate(spec, contract, train.x, train.y, max_bins=options["max_bins"],
                                            validation=(validation.x, validation.y), deadline=deadline)
            metrics = selection_score(contract, validation.y,
                                      point_predictions(contract, model, validation.x), options["tail_weight"])
            saved = {"model": model.to_payload(), "spec": selected,
                     "validation": {k: (v if math.isfinite(v) else None) for k, v in metrics.items()}}
            checkpoints.put(key, saved)
        results.append(saved)
    usable = [r for r in results if r["validation"]["score"] is not None]
    if not usable:
        raise DomainModelTrainingError("No candidate produced a valid validation prediction",
                                       code="domain_no_candidate")
    lowest_invalid = min(r["validation"]["invalid_rate"] for r in usable)
    usable = [r for r in usable if r["validation"]["invalid_rate"] <= lowest_invalid + 1e-12]
    best = min(r["validation"]["score"] for r in usable)
    # Parsimony: the simplest candidate within the declared slack of the best.
    chosen = min((r for r in usable if r["validation"]["score"] <= best * (1.0 + options["parsimony"]) + 1e-300),
                 key=_simplicity)
    surrogate = DomainSurrogate(contract, load_regressor(chosen["model"], contract),
                                build_support(contract, train, validation, settings.section("support"), seed))
    report = {"selection": chosen["spec"], "validation": chosen["validation"],
              "candidates": [{"spec": r["spec"], "validation": r["validation"]} for r in results],
              "support_threshold": surrogate.support.threshold, "support_points": len(surrogate.support.points),
              "train_count": len(train), "validation_count": len(validation)}
    return surrogate, report


# ---------------------------------------------------------------------------
# DomainUncertaintyModel
# ---------------------------------------------------------------------------
def group_folds(clusters: Sequence[str], folds: int, seed: int) -> np.ndarray:
    """Assign whole isolation clusters to folds."""
    unique = sorted(set(clusters), key=lambda c: digest_bytes(f"fold|{seed}|{c}".encode()))
    if len(unique) < folds:
        raise DomainDatasetError("Fewer independent groups than out-of-fold folds",
                                 context={"groups": len(unique), "folds": folds})
    owner = {cluster: index % folds for index, cluster in enumerate(unique)}
    return np.array([owner[c] for c in clusters])


def out_of_fold_residuals(dataset: Dataset, selection: Mapping[str, Any], settings: TrainingSettings, *,
                          seed: int, checkpoints: Checkpoints, deadline: Optional[float]
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """Residuals of DS refits on rows (and their groups) they never saw."""
    contract = dataset.contract
    train = dataset.partitions["train"]
    options = settings.section("uncertainty")
    assignment = group_folds(train.clusters, options["folds"], seed)
    spec = {key: value for key, value in selection.items() if key != "rounds"}
    zero_rounds = selection.get("rounds") == 0
    predictions = np.empty(len(train))
    for fold in range(options["folds"]):
        held = assignment == fold
        key = _checkpoint_key(dataset, settings, seed, f"oof{fold}", dict(selection))
        saved = checkpoints.get(key)
        if saved is None:
            if zero_rounds:
                target = transform_target(contract, train.y[~held])
                leaf = Objective(selection["loss"]).leaf(target)
                model: Any = ConstantRegressor(leaf)
            else:
                model, _ = fit_candidate(spec, contract, train.x[~held], train.y[~held],
                                         max_bins=settings.section("surrogate")["max_bins"], deadline=deadline)
            saved = {"predictions": [float(v) for v in point_predictions(contract, model, train.x[held])]}
            checkpoints.put(key, saved)
        predictions[held] = saved["predictions"]
    values = residuals(contract, train.y, predictions)
    if not np.all(np.isfinite(values)):
        raise DomainModelTrainingError("Out-of-fold residuals are not finite",
                                       code="domain_invalid_residuals",
                                       context={"count": int(np.sum(~np.isfinite(values)))})
    return values, assignment


def fit_uncertainty(dataset: Dataset, plan: TargetPlan, settings: TrainingSettings, surrogate: DomainSurrogate,
                    surrogate_digest: str, selection: Mapping[str, Any], *, seed: int,
                    checkpoints: Optional[Checkpoints] = None, deadline: Optional[float] = None
                    ) -> Tuple[DomainUncertaintyModel, Dict[str, Any]]:
    contract = dataset.contract
    if surrogate.contract.digest != contract.digest:
        raise DomainModelTrainingError("The surrogate was built for a different contract",
                                       code="domain_pair_mismatch")
    checkpoints = checkpoints or Checkpoints(None)
    options = settings.section("uncertainty")
    train, validation = dataset.partitions["train"], dataset.partitions["validation"]
    calibration = dataset.partitions["calibration"]
    oof, assignment = out_of_fold_residuals(dataset, selection, settings, seed=seed,
                                            checkpoints=checkpoints, deadline=deadline)
    held_point = surrogate.predict(validation.x)
    held_residual = residuals(contract, validation.y, held_point)
    finite_held = np.isfinite(held_residual)
    z, held_z = transform_features(contract, train.x), transform_features(contract, validation.x[finite_held])
    levels = quantile_levels(plan.alpha)
    models: List[Any] = []
    tuning: List[Dict[str, Any]] = []
    for tau in levels:
        objective = Objective("quantile", tau)
        best: Optional[Dict[str, Any]] = None
        for config in options["tree_grid"]:
            check_deadline(deadline)
            key = _checkpoint_key(dataset, settings, seed, "quantile",
                                  {"tau": tau, "config": config, "surrogate": surrogate_digest})
            saved = checkpoints.get(key)
            if saved is None:
                model, rounds, _ = fit_boosting(
                    z, oof, objective, config, max_bins=settings.section("surrogate")["max_bins"],
                    validation=(held_z, held_residual[finite_held]), deadline=deadline)
                saved = {"model": model.to_payload(), "rounds": rounds, "config": dict(config),
                         "pinball": objective.loss(held_residual[finite_held], model.predict(held_z))}
                checkpoints.put(key, saved)
            if best is None or saved["pinball"] < best["pinball"]:
                best = saved
        assert best is not None
        models.append(load_regressor(best["model"], contract))
        tuning.append({"tau": tau, "config": best["config"], "rounds": best["rounds"],
                       "validation_pinball": best["pinball"]})
    cal_point = surrogate.predict(calibration.x)
    cal_residual = residuals(contract, calibration.y, cal_point)
    cal_z = transform_features(contract, calibration.x)
    low, high, crossed = order_endpoints(models[0].predict(cal_z), models[1].predict(cal_z))
    records: Dict[str, Dict[str, Any]] = {}
    for name, scores in ((LEARNED, cqr_scores(cal_residual, low, high)),
                         (BASELINE, absolute_scores(cal_residual, np.zeros_like(cal_residual)))):
        correction, rank, count = conformal_correction(scores, plan.alpha)
        records[name] = {"correction": correction, "rank": rank, "count": count}
    basis = "empirical_only" if dataset.manifest["split"]["strategy"] == "chronological" \
        else "conformal_marginal_exchangeable"
    uncertainty = DomainUncertaintyModel(
        contract, surrogate_digest, plan.alpha, models[0], models[1], records,
        dataset.split_digest("calibration"), BASELINE, basis)
    # The construction is chosen on validation so the test partition stays untouched.
    comparison: Dict[str, Optional[float]] = {}
    for name in (LEARNED, BASELINE):
        if not uncertainty.usable(name):
            comparison[name] = None
            continue
        lower, upper = uncertainty.residual_bounds(validation.x[finite_held], name)
        comparison[name] = float(np.mean(interval_score(held_residual[finite_held], lower, upper, plan.alpha)))
    if comparison[LEARNED] is not None and (
            comparison[BASELINE] is None
            or comparison[LEARNED] < comparison[BASELINE] * (1.0 - options["min_method_improvement"])):
        uncertainty.active_method = LEARNED
    report = {"alpha": plan.alpha, "nominal_coverage": uncertainty.nominal_coverage,
              "quantile_levels": list(levels), "tuning": tuning, "calibration": records,
              "calibration_count": len(calibration), "validation_interval_score": comparison,
              "active_method": uncertainty.active_method, "coverage_basis": basis,
              "calibration_crossing_rate": float(np.mean(crossed)) if crossed.size else 0.0,
              "folds": options["folds"], "out_of_fold_count": int(oof.size),
              "fold_sizes": [int(np.sum(assignment == f)) for f in range(options["folds"])],
              "out_of_fold_residual": {"mean": float(np.mean(oof)), "mean_absolute": float(np.mean(np.abs(oof)))}}
    return uncertainty, report


__all__ = ["EARLY_STOP_PATIENCE", "Objective", "bin_edges", "binned", "fit_boosting", "fit_linear",
           "transform_target", "surrogate_candidates", "fit_candidate", "point_predictions", "selection_score",
           "build_support", "fit_surrogate", "group_folds", "out_of_fold_residuals", "fit_uncertainty"]

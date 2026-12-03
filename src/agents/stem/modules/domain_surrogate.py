"""DomainSurrogate: deterministic, validated point inference in pure NumPy.

Three bounded regressor representations are supported (constant, linear and a
tree ensemble).  All are strict JSON: no pickle, no executable content, bounded
sizes and finite numbers.  Fitting lives in ``src.training.domain_models``.
"""
from __future__ import annotations

import math

from typing import Any, Dict, List, Mapping, Sequence

import numpy as np  # type: ignore

from ..utils.stem_errors import STEMModelArtifactError
from .domain_contracts import TargetContract, finite, require_keys

SURROGATE_SCHEMA = "slai.domain.surrogate/1"

MAX_TREES = 2000
MAX_DEPTH = 8
MAX_NODES = 2 ** (MAX_DEPTH + 1) - 1
MAX_SUPPORT_POINTS = 2000

_Error = STEMModelArtifactError


def _vector(value: Any, length: int, name: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != length:
        raise _Error(f"{name} must be a list of length {length}")
    return np.array([finite(item, name, error_cls=_Error) for item in value], dtype=np.float64)


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _Error(f"{name} must be an integer in [{low}, {high}]")
    return value


class ConstantRegressor:
    kind = "constant"

    def __init__(self, value: float) -> None:
        self.value = float(value)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], contract: TargetContract) -> "ConstantRegressor":
        data = require_keys(payload, ("kind", "value"), "constant model", error_cls=_Error)
        return cls(finite(data["value"], "value", error_cls=_Error))

    def to_payload(self) -> Dict[str, Any]:
        return {"kind": self.kind, "value": self.value}

    def predict(self, z: np.ndarray) -> np.ndarray:
        return np.full(z.shape[0], self.value, dtype=np.float64)


def linear_design(z: np.ndarray, contract: TargetContract) -> np.ndarray:
    """Numeric columns pass through; categorical columns are one-hot encoded."""
    columns: List[np.ndarray] = []
    for index, spec in enumerate(contract.features):
        if spec.kind == "categorical":
            for code in range(len(spec.categories)):
                columns.append((z[:, index] == code).astype(np.float64))
        else:
            columns.append(z[:, index])
    return np.column_stack(columns)


class LinearRegressor:
    kind = "linear"

    def __init__(self, contract: TargetContract, mean: np.ndarray, scale: np.ndarray,
                 coefficients: np.ndarray, intercept: float) -> None:
        self.contract = contract
        self.mean, self.scale, self.coefficients = mean, scale, coefficients
        self.intercept = float(intercept)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], contract: TargetContract) -> "LinearRegressor":
        data = require_keys(payload, ("kind", "mean", "scale", "coefficients", "intercept"),
                            "linear model", error_cls=_Error)
        width = sum(len(f.categories) if f.kind == "categorical" else 1 for f in contract.features)
        scale = _vector(data["scale"], width, "scale")
        if not np.all(scale > 0):
            raise _Error("linear scale must be positive")
        return cls(contract, _vector(data["mean"], width, "mean"), scale,
                   _vector(data["coefficients"], width, "coefficients"),
                   finite(data["intercept"], "intercept", error_cls=_Error))

    def to_payload(self) -> Dict[str, Any]:
        return {"kind": self.kind, "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "coefficients": self.coefficients.tolist(), "intercept": self.intercept}

    def predict(self, z: np.ndarray) -> np.ndarray:
        design = (linear_design(z, self.contract) - self.mean) / self.scale
        return design @ self.coefficients + self.intercept


class TreeEnsembleRegressor:
    """``base + learning_rate * sum(leaf values)`` over axis-aligned trees.

    Every internal node's children have larger indices than the node itself, so
    a loaded tree cannot contain a cycle.  Rows go left when ``x <= threshold``.
    """

    kind = "tree_ensemble"

    def __init__(self, n_features: int, base: float, learning_rate: float,
                 trees: Sequence[Mapping[str, Sequence[float]]]) -> None:
        self.n_features = n_features
        self.base = float(base)
        self.learning_rate = float(learning_rate)
        self.trees = [{key: list(tree[key]) for key in ("feature", "threshold", "left", "right", "value")}
                      for tree in trees]
        self._compile()

    def _compile(self) -> None:
        feature: List[int] = []
        threshold: List[float] = []
        left: List[int] = []
        right: List[int] = []
        value: List[float] = []
        roots: List[int] = []
        deepest = 0
        for tree in self.trees:
            offset = len(feature)
            roots.append(offset)
            size = len(tree["feature"])
            depth = [0] * size
            for node in range(size):
                split = tree["feature"][node]
                if split < 0:
                    feature.append(0)
                    threshold.append(math.inf)
                    left.append(offset + node)
                    right.append(offset + node)
                else:
                    feature.append(split)
                    threshold.append(tree["threshold"][node])
                    left.append(offset + tree["left"][node])
                    right.append(offset + tree["right"][node])
                    depth[tree["left"][node]] = depth[tree["right"][node]] = depth[node] + 1
                value.append(tree["value"][node])
            deepest = max(deepest, max(depth))
        self._feature = np.asarray(feature, dtype=np.intp)
        self._threshold = np.asarray(threshold, dtype=np.float64)
        self._left = np.asarray(left, dtype=np.intp)
        self._right = np.asarray(right, dtype=np.intp)
        self._value = np.asarray(value, dtype=np.float64)
        self._roots = np.asarray(roots, dtype=np.intp)
        self.depth = deepest

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], contract: TargetContract) -> "TreeEnsembleRegressor":
        data = require_keys(payload, ("kind", "base", "learning_rate", "trees"), "tree ensemble",
                            error_cls=_Error)
        trees = data["trees"]
        if not isinstance(trees, list) or len(trees) > MAX_TREES:
            raise _Error("tree count exceeds the limit")
        n_features = len(contract.features)
        for tree in trees:
            require_keys(tree, ("feature", "threshold", "left", "right", "value"), "tree", error_cls=_Error)
            size = len(tree["feature"]) if isinstance(tree["feature"], list) else 0
            if not 1 <= size <= MAX_NODES:
                raise _Error("tree node count is outside the limit")
            for key in ("threshold", "value"):
                _vector(tree[key], size, key)
            for key in ("feature", "left", "right"):
                if not isinstance(tree[key], list) or len(tree[key]) != size:
                    raise _Error(f"tree {key} has the wrong length")
            depth = [0] * size
            parents = [0] * size
            for node in range(size):
                split = _integer(tree["feature"][node], "feature", -1, n_features - 1)
                children = (tree["left"][node], tree["right"][node])
                if split < 0:
                    for child in children:
                        _integer(child, "leaf child", -1, -1)
                    continue
                for child in children:
                    _integer(child, "child", node + 1, size - 1)
                    parents[child] += 1
                    depth[child] = depth[node] + 1
                    if depth[child] > MAX_DEPTH:
                        raise _Error("tree depth exceeds the limit")
            if any(count != 1 for count in parents[1:]):
                raise _Error("tree nodes must each have exactly one parent")
        rate = finite(data["learning_rate"], "learning_rate", error_cls=_Error)
        if not 0 < rate <= 1:
            raise _Error("learning_rate must be in (0, 1]")
        return cls(n_features, finite(data["base"], "base", error_cls=_Error), rate, trees)

    def to_payload(self) -> Dict[str, Any]:
        return {"kind": self.kind, "base": self.base, "learning_rate": self.learning_rate, "trees": self.trees}

    def predict(self, z: np.ndarray) -> np.ndarray:
        rows = z.shape[0]
        if not self.trees:
            return np.full(rows, self.base, dtype=np.float64)
        node = np.broadcast_to(self._roots, (rows, self._roots.size)).copy()
        row = np.arange(rows)[:, None]
        for _ in range(self.depth):
            go_left = z[row, self._feature[node]] <= self._threshold[node]
            node = np.where(go_left, self._left[node], self._right[node])
        # cumsum adds strictly left-to-right starting at the base value, which is
        # the trainer's accumulation order; the batch size cannot change results.
        terms = np.concatenate(
            [np.full((rows, 1), self.base), self.learning_rate * self._value[node]], axis=1)
        return np.cumsum(terms, axis=1)[:, -1]


_REGRESSORS = {cls.kind: cls for cls in (ConstantRegressor, LinearRegressor, TreeEnsembleRegressor)}


def load_regressor(payload: Any, contract: TargetContract) -> Any:
    kind = payload.get("kind") if isinstance(payload, Mapping) else None
    cls = _REGRESSORS.get(kind)
    if cls is None:
        raise _Error("Unknown regressor kind", context={"kind": str(kind)[:40]})
    return cls.from_payload(payload, contract)


def transform_features(contract: TargetContract, x: np.ndarray) -> np.ndarray:
    z = np.array(x, dtype=np.float64, copy=True)
    if z.ndim != 2 or z.shape[1] != len(contract.features):
        raise _Error("feature matrix has the wrong shape")
    for index, transform in enumerate(contract.feature_transforms):
        if transform == "log":
            if not np.all(z[:, index] > 0):
                raise _Error("log-transformed feature must be positive")
            z[:, index] = np.log(z[:, index])
    return z


class SupportRegion:
    """Nearest-training-neighbour distance used to detect joint-domain gaps.

    Per-feature bounds cannot see an empty region inside the bounding box.  The
    reference points are a bounded subsample of the training partition and the
    threshold is set on validation data, never calibration or test data.
    """

    def __init__(self, contract: TargetContract, points: np.ndarray, threshold: float) -> None:
        self.contract = contract
        self.points = points
        self.threshold = float(threshold)

    @staticmethod
    def normalize(contract: TargetContract, x: np.ndarray) -> np.ndarray:
        z = np.empty_like(x, dtype=np.float64)
        for index, spec in enumerate(contract.features):
            low, high, column = spec.lower, spec.upper, x[:, index]
            if contract.feature_transforms[index] == "log":
                low, high, column = math.log(low), math.log(high), np.log(np.maximum(column, 1e-300))
            if spec.kind == "categorical":
                # A category change is treated as a full-range step.
                z[:, index] = column
            else:
                z[:, index] = (column - low) / (high - low)
        return z

    def distances(self, x: np.ndarray) -> np.ndarray:
        z = self.normalize(self.contract, x)
        result = np.empty(z.shape[0], dtype=np.float64)
        for start in range(0, z.shape[0], 256):
            block = z[start:start + 256, None, :] - self.points[None, :, :]
            result[start:start + 256] = np.sqrt(np.min(np.sum(block * block, axis=2), axis=1))
        return result

    def contains(self, x: np.ndarray) -> np.ndarray:
        return self.distances(x) <= self.threshold

    def to_payload(self) -> Dict[str, Any]:
        return {"kind": "nearest_neighbour", "threshold": self.threshold, "points": self.points.tolist()}

    @classmethod
    def from_payload(cls, payload: Any, contract: TargetContract) -> "SupportRegion":
        data = require_keys(payload, ("kind", "threshold", "points"), "support", error_cls=_Error)
        points = data["points"]
        if data["kind"] != "nearest_neighbour" or not isinstance(points, list) \
                or not 1 <= len(points) <= MAX_SUPPORT_POINTS:
            raise _Error("invalid support region")
        width = len(contract.features)
        matrix = np.vstack([_vector(row, width, "support point") for row in points])
        threshold = finite(data["threshold"], "support threshold", error_cls=_Error)
        if threshold < 0:
            raise _Error("support threshold must be non-negative")
        return cls(contract, matrix, threshold)


class DomainSurrogate:
    """A frozen point approximation of one contract's reference calculation."""

    def __init__(self, contract: TargetContract, regressor: Any, support: SupportRegion) -> None:
        self.contract = contract
        self.regressor = regressor
        self.support = support

    @classmethod
    def from_payload(cls, payload: Any) -> "DomainSurrogate":
        data = require_keys(payload, ("schema", "contract", "contract_digest", "model", "support"),
                            "surrogate", error_cls=_Error)
        if data["schema"] != SURROGATE_SCHEMA:
            raise _Error("Unsupported surrogate schema")
        contract = TargetContract.from_dict(data["contract"])
        if contract.digest != data["contract_digest"]:
            raise _Error("Surrogate contract digest mismatch")
        return cls(contract, load_regressor(data["model"], contract),
                   SupportRegion.from_payload(data["support"], contract))

    def to_payload(self) -> Dict[str, Any]:
        return {"schema": SURROGATE_SCHEMA, "contract": self.contract.to_dict(),
                "contract_digest": self.contract.digest, "model": self.regressor.to_payload(),
                "support": self.support.to_payload()}

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict in target units.  Non-physical values are returned unclipped.

        Callers must apply :meth:`TargetContract.valid_output` and fall back;
        silently clipping would hide an invalid approximation.
        """
        z = transform_features(self.contract, x)
        raw = self.regressor.predict(z)
        if self.contract.target_transform == "log":
            with np.errstate(over="ignore"):
                raw = np.exp(raw)
        return raw


__all__ = [
    "SURROGATE_SCHEMA", "MAX_TREES", "MAX_DEPTH", "MAX_NODES", "MAX_SUPPORT_POINTS", "ConstantRegressor",
    "LinearRegressor", "TreeEnsembleRegressor", "SupportRegion", "DomainSurrogate", "linear_design",
    "load_regressor", "transform_features",
]

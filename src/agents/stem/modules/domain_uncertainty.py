"""DomainUncertaintyModel: conformalized residual intervals around a frozen DS.

Two interval constructions are stored for every pair:

* ``absolute_residual``: split conformal ``DS(x) +/- q`` (required baseline).
* ``learned_cqr``: learned lower/upper residual quantiles, widened by a
  non-shrinking conformal correction (Romano, Patterson & Candes, 2019).

Residuals live in the contract's target space: ``y - DS(x)`` for identity
targets and ``log(y) - log(DS(x))`` for log targets, so multiplicative targets
get intervals proportional to their magnitude.

Coverage is marginal and assumes calibration and deployment cases are
exchangeable.  It is not conditional, per-case, subgroup or drift-proof
coverage, and an interval is never a hard error bound.  Measurement and
numerical-uncertainty propagation stay in :mod:`src.agents.stem.uncertainty`.
"""
from __future__ import annotations


from fractions import Fraction
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np  # type: ignore

from ..utils.stem_errors import STEMModelArtifactError, STEMUncertaintyError
from .domain_contracts import TargetContract, finite, require_keys
from .domain_surrogate import DomainSurrogate, load_regressor, transform_features

UNCERTAINTY_SCHEMA = "slai.domain.uncertainty/1"
LEARNED = "learned_cqr"
BASELINE = "absolute_residual"
INTERVAL_METHODS = (LEARNED, BASELINE)
COVERAGE_BASES = ("conformal_marginal_exchangeable", "empirical_only")

_Error = STEMModelArtifactError


RESIDUAL_SPACES = ("difference", "log_ratio")


def residual_space(contract: TargetContract) -> str:
    return "log_ratio" if contract.target_transform == "log" else "difference"


def residuals(contract: TargetContract, y: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Signed residual of the reference around the point prediction.

    A non-positive or non-finite value in log space yields NaN, which removes
    any finite calibrated interval instead of being silently dropped.
    """
    y = np.asarray(y, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    if residual_space(contract) == "difference":
        return y - point
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(y) - np.log(point)


def apply_residual(contract: TargetContract, point: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Map a residual-space offset back around the point prediction."""
    if residual_space(contract) == "difference":
        return point + offset
    with np.errstate(over="ignore", invalid="ignore"):
        return point * np.exp(offset)


def conformal_rank(n: int, alpha: float) -> int:
    """``k = ceil((n + 1) * (1 - alpha))`` in exact decimal arithmetic.

    Floating-point products such as ``(n + 1) * 0.9`` can land just above an
    integer and silently select the next order statistic, so ``alpha`` is
    converted through its shortest decimal representation.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise STEMUncertaintyError("calibration count must be a non-negative integer")
    level = finite(alpha, "alpha", error_cls=STEMUncertaintyError)
    if not 0.0 < level < 1.0:
        raise STEMUncertaintyError("alpha must lie strictly between 0 and 1")
    exact = (int(n) + 1) * (1 - Fraction(repr(level)))
    return -(-exact.numerator // exact.denominator)


def conformal_correction(scores: Sequence[float], alpha: float) -> Tuple[Optional[float], int, int]:
    """Return ``(q, k, n)``; ``q`` is the k-th smallest score or ``None``.

    ``None`` means there is no finite calibrated interval: too few observations
    (``k > n``) or an invalid score.
    """
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = int(values.size)
    k = conformal_rank(n, alpha)
    if n == 0 or k > n or not np.all(np.isfinite(values)) or np.any(values < 0):
        return None, k, n
    return float(np.sort(values, kind="stable")[k - 1]), k, n


def absolute_scores(y: np.ndarray, point: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(y, dtype=np.float64) - np.asarray(point, dtype=np.float64))


def cqr_scores(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Conservative CQR score: never negative, so calibration never shrinks."""
    y = np.asarray(y, dtype=np.float64)
    return np.maximum(np.maximum(lower - y, y - upper), 0.0)


def order_endpoints(lower: np.ndarray, upper: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve quantile crossing by ordering the raw endpoints.

    This one function is used during fitting, calibration and inference, so the
    calibrated object and the deployed object are the same.
    """
    crossed = lower > upper
    return np.minimum(lower, upper), np.maximum(lower, upper), crossed


def _calibration_record(payload: Any, name: str) -> Dict[str, Any]:
    data = require_keys(payload, ("correction", "rank", "count"), name, error_cls=_Error)
    count, rank = data["count"], data["rank"]
    for value in (count, rank):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise _Error(f"{name} rank/count must be non-negative integers")
    correction = data["correction"]
    if correction is not None:
        correction = finite(correction, f"{name}.correction", error_cls=_Error)
        if correction < 0 or rank > count or count == 0:
            raise _Error(f"{name} declares an impossible finite correction")
    return {"correction": correction, "rank": rank, "count": count}


class DomainUncertaintyModel:
    """Frozen residual quantiles plus conformal corrections for one exact DS."""

    def __init__(self, contract: TargetContract, surrogate_digest: str, alpha: float, lower: Any, upper: Any,
                 calibration: Mapping[str, Mapping[str, Any]], calibration_split_digest: str,
                 active_method: str, coverage_basis: str) -> None:
        self.contract = contract
        self.surrogate_digest = surrogate_digest
        self.alpha = float(alpha)
        self.lower = lower
        self.upper = upper
        self.calibration = {key: dict(value) for key, value in calibration.items()}
        self.calibration_split_digest = calibration_split_digest
        self.active_method = active_method
        self.coverage_basis = coverage_basis

    @property
    def nominal_coverage(self) -> float:
        return float(1 - Fraction(repr(self.alpha)))

    def usable(self, method: Optional[str] = None) -> bool:
        return self.calibration[method or self.active_method]["correction"] is not None

    def residual_quantiles(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ordered learned residual quantiles and the crossing indicator."""
        z = transform_features(self.contract, x)
        return order_endpoints(self.lower.predict(z), self.upper.predict(z))

    def residual_bounds(self, x: np.ndarray, method: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        selected = method or self.active_method
        if selected not in INTERVAL_METHODS:
            raise STEMUncertaintyError("Unknown interval method")
        correction = self.calibration[selected]["correction"]
        if correction is None:
            raise STEMUncertaintyError("No finite calibrated interval is available",
                                       context={"method": selected})
        if selected == BASELINE:
            edge = np.full(x.shape[0], correction, dtype=np.float64)
            return -edge, edge
        low, high, _ = self.residual_quantiles(x)
        return low - correction, high + correction

    def interval(self, x: np.ndarray, point: np.ndarray, method: Optional[str] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """Calibrated interval in target units."""
        low, high = self.residual_bounds(x, method)
        return apply_residual(self.contract, point, low), apply_residual(self.contract, point, high)

    def to_payload(self) -> Dict[str, Any]:
        return {
            "schema": UNCERTAINTY_SCHEMA,
            "contract_digest": self.contract.digest,
            "surrogate_digest": self.surrogate_digest,
            "residual_space": residual_space(self.contract),
            "alpha": self.alpha,
            "quantile_levels": list(quantile_levels(self.alpha)),
            "crossing_policy": "order_endpoints",
            "lower": self.lower.to_payload(),
            "upper": self.upper.to_payload(),
            "calibration": self.calibration,
            "calibration_split_digest": self.calibration_split_digest,
            "active_method": self.active_method,
            "coverage_basis": self.coverage_basis,
        }

    @classmethod
    def from_payload(cls, payload: Any, surrogate: DomainSurrogate, surrogate_digest: str
                     ) -> "DomainUncertaintyModel":
        data = require_keys(
            payload,
            ("schema", "contract_digest", "surrogate_digest", "residual_space", "alpha", "quantile_levels",
             "crossing_policy",
             "lower", "upper", "calibration", "calibration_split_digest", "active_method", "coverage_basis"),
            "uncertainty", error_cls=_Error)
        if data["schema"] != UNCERTAINTY_SCHEMA:
            raise _Error("Unsupported uncertainty schema")
        if data["surrogate_digest"] != surrogate_digest:
            raise _Error("Uncertainty model was built for a different DomainSurrogate")
        if data["contract_digest"] != surrogate.contract.digest:
            raise _Error("Uncertainty model contract mismatch")
        if data["residual_space"] != residual_space(surrogate.contract):
            raise _Error("Residual space does not match the target transform")
        alpha = finite(data["alpha"], "alpha", error_cls=_Error)
        if not 0 < alpha < 1 or list(quantile_levels(alpha)) != data["quantile_levels"]:
            raise _Error("Invalid alpha or quantile levels")
        if data["crossing_policy"] != "order_endpoints" or data["active_method"] not in INTERVAL_METHODS \
                or data["coverage_basis"] not in COVERAGE_BASES:
            raise _Error("Unsupported interval policy")
        if not isinstance(data["calibration_split_digest"], str):
            raise _Error("calibration_split_digest must be a string")
        records = require_keys(data["calibration"], INTERVAL_METHODS, "calibration", error_cls=_Error)
        calibration = {name: _calibration_record(records[name], name) for name in INTERVAL_METHODS}
        for name, record in calibration.items():
            if record["correction"] is not None and record["rank"] != conformal_rank(record["count"], alpha):
                raise _Error("Stored conformal rank does not match count and alpha", context={"method": name})
        return cls(surrogate.contract, surrogate_digest, alpha,
                   load_regressor(data["lower"], surrogate.contract),
                   load_regressor(data["upper"], surrogate.contract),
                   calibration, data["calibration_split_digest"], data["active_method"], data["coverage_basis"])


def quantile_levels(alpha: float) -> Tuple[float, float]:
    half = Fraction(repr(float(alpha))) / 2
    return float(half), float(1 - half)


def interval_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> np.ndarray:
    """Gneiting & Raftery (2007) interval score; lower is better."""
    y = np.asarray(y, dtype=np.float64)
    penalty = 2.0 / alpha
    return (upper - lower) + penalty * np.maximum(lower - y, 0.0) + penalty * np.maximum(y - upper, 0.0)


def pinball_loss(residual: np.ndarray, prediction: np.ndarray, tau: float) -> np.ndarray:
    difference = np.asarray(residual, dtype=np.float64) - np.asarray(prediction, dtype=np.float64)
    return np.where(difference >= 0, tau * difference, (tau - 1.0) * difference)


__all__ = [
    "UNCERTAINTY_SCHEMA", "LEARNED", "BASELINE", "INTERVAL_METHODS", "COVERAGE_BASES", "conformal_rank",
    "conformal_correction", "absolute_scores", "cqr_scores", "order_endpoints", "quantile_levels",
    "interval_score", "pinball_loss", "RESIDUAL_SPACES", "residual_space", "residuals", "apply_residual",
    "DomainUncertaintyModel",
]

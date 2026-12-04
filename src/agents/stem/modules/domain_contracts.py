"""Target contracts and the whitelisted reference registry for domain models.

A model pair is only meaningful for one ``target_id``: one reference operation,
one ordered feature schema in declared units, one scalar output and one
supported input domain.  This module owns those contracts, the strict JSON and
digest helpers shared by training and inference, and the explicit registry of
reference adapters.

Nothing here evaluates expressions, imports callables named by data, or
deserializes executable formats.  A new reference adapter can only be added by
Python code calling :func:`register_reference_adapter`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np  # type: ignore

from ..parametric import ParametricMath
from ..stem_types import Unit
from ..units.unit_system import UnitSystem
from ..utils.stem_errors import STEMError, STEMModelArtifactError, STEMSurrogateError

CONTRACT_SCHEMA = "slai.domain.contract/1"

EXPLORATORY_USE = "exploratory"
#: Uses that always require the reference calculation.  Configuration may add
#: to this set but can never remove from it.
MANDATORY_REFERENCE_USES = frozenset(
    {
        "compliance",
        "safety",
        "structural_adequacy",
        "legal_interpretation",
        "financial_decision",
        "exact_geometry",
    }
)

MAX_FEATURES = 64
MAX_CATEGORIES = 256
MAX_CONSTRAINTS = 32
COST_CLASSES = ("analytical_fixture", "numerical")
TRANSFORMS = ("identity", "log")

_IDENTIFIER = re.compile(r"^[a-z0-9](?:[a-z0-9_.\-]{0,94}[a-z0-9])?$")


# ---------------------------------------------------------------------------
# Strict JSON, digests and identifiers
# ---------------------------------------------------------------------------
def canonical_bytes(payload: Any) -> bytes:
    """Deterministic UTF-8 JSON.  Non-finite numbers are an error, never text."""
    try:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise STEMModelArtifactError("Payload is not strict finite JSON", cause=exc) from exc
    return text.encode("utf-8")


def digest_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _unique_object(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {text!r}")
    return value


def parse_json_object(data: bytes | str, *, source: str = "json") -> Dict[str, Any]:
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        value = json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float,
                           object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise STEMModelArtifactError("Invalid strict JSON", context={"source": source}, cause=exc) from exc
    if not isinstance(value, dict):
        raise STEMModelArtifactError("JSON root must be an object", context={"source": source})
    return value


def read_bounded_bytes(path: Path, max_bytes: int) -> bytes:
    """Read a regular, non-symlinked file no larger than ``max_bytes``."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise STEMModelArtifactError("Artifact is missing or not a regular file",
                                     context={"file": path.name})
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise STEMModelArtifactError("Artifact exceeds the size limit",
                                     context={"file": path.name, "max_bytes": max_bytes})
    return data


def validate_identifier(value: Any, name: str) -> str:
    """Identifiers are also path segments, so the alphabet is deliberately small."""
    if not isinstance(value, str) or not _IDENTIFIER.match(value) or ".." in value:
        raise STEMSurrogateError(f"{name} must be a safe lower-case identifier",
                                 context={"field": name})
    return value


def finite(value: Any, name: str, *, error_cls: type = STEMSurrogateError) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise error_cls(f"{name} must be a number", context={"field": name})
    result = float(value)
    if not math.isfinite(result):
        raise error_cls(f"{name} must be finite", context={"field": name})
    return result


def require_keys(payload: Any, required: Sequence[str], name: str, *, optional: Sequence[str] = (),
                 error_cls: type = STEMSurrogateError) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise error_cls(f"{name} must be a mapping", context={"field": name})
    missing = sorted(set(required) - set(payload))
    unknown = sorted(str(key) for key in set(payload) - set(required) - set(optional))
    if missing or unknown:
        raise error_cls(f"{name} has an invalid key set",
                        context={"field": name, "missing": missing, "unknown": unknown})
    return payload


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------
class UnitResolver:
    """Resolve unit symbols with the existing STEM unit system and safe parser."""

    def __init__(self) -> None:
        self._units: Optional[UnitSystem] = None
        self._parser: Optional[ParametricMath] = None
        self._cache: Dict[str, Unit] = {}
        self._lock = threading.RLock()

    def resolve(self, symbol: Any) -> Unit:
        if not isinstance(symbol, str) or not symbol.strip() or len(symbol) > 64:
            raise STEMSurrogateError("Unit symbol must be a short non-empty string")
        with self._lock:
            cached = self._cache.get(symbol)
            if cached is not None:
                return cached
            if self._units is None:
                self._units = UnitSystem()
                self._parser = ParametricMath(units=self._units)
            try:
                if symbol == "1":
                    unit = self._parser.one  # type: ignore[union-attr]
                else:
                    try:
                        unit = self._units.lookup(symbol)
                    except STEMError:
                        quantity = self._parser.evaluate_expression(symbol)  # type: ignore[union-attr]
                        if not math.isclose(quantity.magnitude, 1.0, rel_tol=0.0, abs_tol=1e-14):
                            raise STEMSurrogateError("Unit expression cannot contain numeric multipliers",
                                                     context={"unit": symbol}) from None
                        unit = quantity.unit
            except STEMSurrogateError:
                raise
            except STEMError as exc:
                raise STEMSurrogateError("Unknown or invalid unit", context={"unit": symbol}, cause=exc) from exc
            if len(self._cache) < 512:
                self._cache[symbol] = unit
            return unit

    def convert(self, value: float, source: str, target: str, *, allow_affine: bool = False) -> float:
        src, dst = self.resolve(source), self.resolve(target)
        if src.dimension != dst.dimension:
            raise STEMSurrogateError("Incompatible units",
                                     context={"received": source, "expected": target})
        if source == target:
            return float(value)
        if src.is_affine and not allow_affine:
            raise STEMSurrogateError("Affine units are not accepted for this quantity",
                                     context={"received": source, "expected": target})
        return finite(dst.from_base(src.to_base(float(value))), "converted value")


UNITS = UnitResolver()


# ---------------------------------------------------------------------------
# Contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureSpec:
    name: str
    unit: str
    lower: float
    upper: float
    kind: str = "numeric"
    categories: Tuple[str, ...] = ()
    allow_affine: bool = False

    @classmethod
    def from_dict(cls, payload: Any) -> "FeatureSpec":
        data = require_keys(payload, ("name", "unit"), "feature",
                            optional=("lower", "upper", "kind", "categories", "allow_affine"))
        name = validate_identifier(data["name"], "feature.name")
        kind = data.get("kind", "numeric")
        if kind == "categorical":
            raw = data.get("categories")
            if (not isinstance(raw, (list, tuple)) or not 1 <= len(raw) <= MAX_CATEGORIES
                    or any(not isinstance(item, str) or not item or len(item) > 64 for item in raw)
                    or len(set(raw)) != len(raw)):
                raise STEMSurrogateError("categorical features need unique string categories",
                                         context={"feature": name})
            if data["unit"] != "1":
                raise STEMSurrogateError("categorical features use unit '1'", context={"feature": name})
            return cls(name, "1", 0.0, float(len(raw) - 1), "categorical", tuple(raw), False)
        if kind != "numeric":
            raise STEMSurrogateError("Unsupported feature kind", context={"feature": name, "kind": kind})
        if data.get("categories"):
            raise STEMSurrogateError("numeric features cannot declare categories", context={"feature": name})
        lower = finite(data.get("lower"), f"{name}.lower")
        upper = finite(data.get("upper"), f"{name}.upper")
        if not lower < upper:
            raise STEMSurrogateError("feature bounds must satisfy lower < upper", context={"feature": name})
        allow_affine = data.get("allow_affine", False)
        if not isinstance(allow_affine, bool):
            raise STEMSurrogateError("allow_affine must be boolean", context={"feature": name})
        UNITS.resolve(data["unit"])
        return cls(name, str(data["unit"]), lower, upper, "numeric", (), allow_affine)

    def to_dict(self) -> Dict[str, Any]:
        base: Dict[str, Any] = {"name": self.name, "unit": self.unit, "kind": self.kind}
        if self.kind == "categorical":
            base["categories"] = list(self.categories)
        else:
            base.update(lower=self.lower, upper=self.upper, allow_affine=self.allow_affine)
        return base


@dataclass(frozen=True)
class MonomialConstraint:
    """Joint feasibility rule ``minimum <= prod(x_i ** e_i) <= maximum``.

    A declarative form that covers dimensionless-group limits (for example a
    small-deflection condition) without evaluating any user expression.
    """

    name: str
    exponents: Tuple[Tuple[str, float], ...]
    minimum: Optional[float] = None
    maximum: Optional[float] = None

    @classmethod
    def from_dict(cls, payload: Any) -> "MonomialConstraint":
        data = require_keys(payload, ("name", "exponents"), "constraint", optional=("minimum", "maximum"))
        name = validate_identifier(data["name"], "constraint.name")
        exponents = data["exponents"]
        if not isinstance(exponents, Mapping) or not exponents:
            raise STEMSurrogateError("constraint exponents must be a non-empty mapping", context={"constraint": name})
        pairs = tuple(sorted((str(key), finite(value, f"{name}.{key}")) for key, value in exponents.items()))
        low = data.get("minimum")
        high = data.get("maximum")
        low = None if low is None else finite(low, f"{name}.minimum")
        high = None if high is None else finite(high, f"{name}.maximum")
        if low is None and high is None:
            raise STEMSurrogateError("constraint needs a minimum or a maximum", context={"constraint": name})
        return cls(name, pairs, low, high)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "exponents": dict(self.exponents),
                "minimum": self.minimum, "maximum": self.maximum}


@dataclass(frozen=True)
class TargetContract:
    target_id: str
    adapter_id: str
    reference_version: str
    features: Tuple[FeatureSpec, ...]
    constraints: Tuple[MonomialConstraint, ...]
    target_name: str
    target_unit: str
    target_lower: Optional[float]
    target_upper: Optional[float]
    feature_transforms: Tuple[str, ...]
    target_transform: str
    fidelity: str
    tolerance_absolute: Optional[float]
    tolerance_relative: Optional[float]
    relative_floor: float
    eligible_uses: Tuple[str, ...] = (EXPLORATORY_USE,)
    mandatory_reference_uses: Tuple[str, ...] = tuple(sorted(MANDATORY_REFERENCE_USES))

    _KEYS = ("schema", "target_id", "adapter_id", "reference_version", "features", "constraints",
             "target", "preprocessing", "fidelity", "tolerance", "uses")

    @property
    def feature_names(self) -> Tuple[str, ...]:
        return tuple(item.name for item in self.features)

    @property
    def digest(self) -> str:
        return digest_payload(self.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": CONTRACT_SCHEMA,
            "target_id": self.target_id,
            "adapter_id": self.adapter_id,
            "reference_version": self.reference_version,
            "features": [item.to_dict() for item in self.features],
            "constraints": [item.to_dict() for item in self.constraints],
            "target": {"name": self.target_name, "unit": self.target_unit,
                       "lower": self.target_lower, "upper": self.target_upper},
            "preprocessing": {"feature_transforms": list(self.feature_transforms),
                              "target_transform": self.target_transform, "missing_values": "reject"},
            "fidelity": self.fidelity,
            "tolerance": {"absolute": self.tolerance_absolute, "relative": self.tolerance_relative,
                          "relative_floor": self.relative_floor},
            "uses": {"eligible": list(self.eligible_uses),
                     "mandatory_reference": list(self.mandatory_reference_uses)},
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "TargetContract":
        data = require_keys(payload, cls._KEYS, "contract")
        if data["schema"] != CONTRACT_SCHEMA:
            raise STEMSurrogateError("Unsupported contract schema", context={"schema": data["schema"]})
        target_id = validate_identifier(data["target_id"], "target_id")
        raw_features = data["features"]
        if not isinstance(raw_features, (list, tuple)) or not 1 <= len(raw_features) <= MAX_FEATURES:
            raise STEMSurrogateError("contract needs between 1 and 64 features")
        features = tuple(FeatureSpec.from_dict(item) for item in raw_features)
        names = [item.name for item in features]
        if len(set(names)) != len(names):
            raise STEMSurrogateError("feature names must be unique")
        raw_constraints = data["constraints"]
        if not isinstance(raw_constraints, (list, tuple)) or len(raw_constraints) > MAX_CONSTRAINTS:
            raise STEMSurrogateError("constraints must be a bounded list")
        constraints = tuple(MonomialConstraint.from_dict(item) for item in raw_constraints)
        numeric = {item.name for item in features if item.kind == "numeric"}
        for rule in constraints:
            if any(name not in numeric for name, _ in rule.exponents):
                raise STEMSurrogateError("constraint references an unknown numeric feature",
                                         context={"constraint": rule.name})
        target = require_keys(data["target"], ("name", "unit"), "target", optional=("lower", "upper"))
        UNITS.resolve(target["unit"])
        lower = target.get("lower")
        upper = target.get("upper")
        lower = None if lower is None else finite(lower, "target.lower")
        upper = None if upper is None else finite(upper, "target.upper")
        if lower is not None and upper is not None and not lower < upper:
            raise STEMSurrogateError("target bounds must satisfy lower < upper")
        prep = require_keys(data["preprocessing"], ("feature_transforms", "target_transform"), "preprocessing",
                            optional=("missing_values",))
        if prep.get("missing_values", "reject") != "reject":
            raise STEMSurrogateError("Only the 'reject' missing-value policy is supported")
        transforms = tuple(prep["feature_transforms"])
        if len(transforms) != len(features) or any(item not in TRANSFORMS for item in transforms):
            raise STEMSurrogateError("feature_transforms must list identity/log for every feature")
        for spec, transform in zip(features, transforms):
            if transform == "log" and (spec.kind != "numeric" or spec.lower <= 0):
                raise STEMSurrogateError("log transform needs a strictly positive numeric feature",
                                         context={"feature": spec.name})
        target_transform = prep["target_transform"]
        if target_transform not in TRANSFORMS:
            raise STEMSurrogateError("target_transform must be identity or log")
        if target_transform == "log" and (lower is None or lower < 0):
            raise STEMSurrogateError("log target transform needs a declared non-negative physical lower bound")
        tolerance = require_keys(data["tolerance"], ("absolute", "relative", "relative_floor"), "tolerance")
        absolute = tolerance["absolute"]
        relative = tolerance["relative"]
        absolute = None if absolute is None else finite(absolute, "tolerance.absolute")
        relative = None if relative is None else finite(relative, "tolerance.relative")
        floor = finite(tolerance["relative_floor"], "tolerance.relative_floor")
        if (absolute is not None and absolute <= 0) or (relative is not None and relative <= 0) or floor <= 0:
            raise STEMSurrogateError("tolerances and the relative floor must be positive")
        uses = require_keys(data["uses"], ("eligible", "mandatory_reference"), "uses")
        eligible = tuple(sorted({validate_identifier(item, "use") for item in uses["eligible"]}))
        mandatory = tuple(sorted({validate_identifier(item, "use") for item in uses["mandatory_reference"]}
                                 | MANDATORY_REFERENCE_USES))
        if set(eligible) & set(mandatory):
            raise STEMSurrogateError("a use cannot be both eligible and mandatory-reference",
                                     context={"uses": sorted(set(eligible) & set(mandatory))})
        reference_version = data["reference_version"]
        fidelity = data["fidelity"]
        if not isinstance(reference_version, str) or not 1 <= len(reference_version) <= 200:
            raise STEMSurrogateError("reference_version must be a non-empty string")
        if not isinstance(fidelity, str) or not 1 <= len(fidelity) <= 100:
            raise STEMSurrogateError("fidelity must be a non-empty string")
        return cls(target_id, validate_identifier(data["adapter_id"], "adapter_id"), reference_version,
                   features, constraints, validate_identifier(target["name"], "target.name"),
                   str(target["unit"]), lower, upper, transforms, target_transform, fidelity,
                   absolute, relative, floor, eligible, mandatory)

    # -- inputs --------------------------------------------------------------
    def canonicalize(self, values: Any, units: Any) -> np.ndarray:
        """Return the ordered feature vector in contract units.

        Shape, names, units, types and categories are validated here.  Domain
        bounds are *not*: see :meth:`domain_violations`, because an in-unit but
        unsupported input may still be answered by the reference.
        """
        if not isinstance(values, Mapping) or not isinstance(units, Mapping):
            raise STEMSurrogateError("features and feature_units must be mappings")
        expected = set(self.feature_names)
        if set(values) != expected or set(units) != expected:
            raise STEMSurrogateError(
                "features must match the target schema exactly",
                context={"missing": sorted(expected - set(values)),
                         "unknown": sorted(str(k) for k in set(values) - expected)})
        result = np.empty(len(self.features), dtype=np.float64)
        for index, spec in enumerate(self.features):
            raw = values[spec.name]
            if spec.kind == "categorical":
                if units[spec.name] != "1" or raw not in spec.categories:
                    raise STEMSurrogateError("Unseen category or invalid categorical unit",
                                             context={"feature": spec.name})
                result[index] = float(spec.categories.index(raw))
                continue
            number = finite(raw, spec.name)
            result[index] = UNITS.convert(number, units[spec.name], spec.unit, allow_affine=spec.allow_affine)
        return result

    def feature_mapping(self, x: np.ndarray) -> Dict[str, Any]:
        mapping: Dict[str, Any] = {}
        for index, spec in enumerate(self.features):
            value = float(x[index])
            mapping[spec.name] = spec.categories[int(value)] if spec.kind == "categorical" else value
        return mapping

    def domain_violations(self, x: np.ndarray) -> List[str]:
        reasons: List[str] = []
        for index, spec in enumerate(self.features):
            value = float(x[index])
            slack = 1e-12 * max(abs(spec.lower), abs(spec.upper), 1e-300)
            if not math.isfinite(value) or value < spec.lower - slack or value > spec.upper + slack:
                reasons.append(f"out_of_bounds:{spec.name}")
        positions = {name: index for index, name in enumerate(self.feature_names)}
        for rule in self.constraints:
            product = 1.0
            try:
                for name, exponent in rule.exponents:
                    product *= math.pow(float(x[positions[name]]), exponent)
            except (ValueError, OverflowError, ZeroDivisionError):
                reasons.append(f"constraint:{rule.name}")
                continue
            if (not math.isfinite(product)
                    or (rule.minimum is not None and product < rule.minimum)
                    or (rule.maximum is not None and product > rule.maximum)):
                reasons.append(f"constraint:{rule.name}")
        return reasons

    def valid_output(self, values: np.ndarray) -> np.ndarray:
        mask = np.isfinite(values)
        if self.target_lower is not None:
            mask &= values >= self.target_lower
        if self.target_upper is not None:
            mask &= values <= self.target_upper
        return mask


def feature_key(x: Sequence[float]) -> str:
    """Canonical identity of a feature vector, stable under unit round-off."""
    return digest_bytes("|".join(f"{float(value):.12g}" for value in x).encode("ascii"))


# ---------------------------------------------------------------------------
# Reference registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReferenceAdapter:
    """One explicitly approved reference calculation.

    ``evaluate`` receives values already expressed in the declared input units
    and returns one finite scalar in ``output_unit``.
    """

    adapter_id: str
    version: str
    inputs: Tuple[Tuple[str, str], ...]
    output_unit: str
    cost_class: str
    evaluate: Callable[[Mapping[str, Any]], float] = field(compare=False)
    probes: Tuple[Mapping[str, Any], ...] = field(compare=False, default=())
    thread_safe: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        validate_identifier(self.adapter_id, "adapter_id")
        if self.cost_class not in COST_CLASSES:
            raise STEMSurrogateError("Unknown reference cost class")
        if not self.inputs or not callable(self.evaluate) or not self.probes:
            raise STEMSurrogateError("Reference adapters need inputs, a callable and probe cases")

    def run(self, values: Mapping[str, Any]) -> float:
        result = self.evaluate(dict(values))
        return finite(result, f"{self.adapter_id} result")

    def reference_version(self) -> str:
        """Declared version plus a digest of live outputs on fixed probe cases.

        A changed formula, constant or unit therefore invalidates dependent
        artifacts even when nobody remembered to bump ``version``.
        """
        outputs = [f"{self.run(case):.12g}" for case in self.probes]
        fingerprint = digest_payload({"inputs": list(self.inputs), "unit": self.output_unit,
                                      "probes": [dict(case) for case in self.probes], "outputs": outputs})
        return f"{self.adapter_id}@{self.version}+{fingerprint[:16]}"


_ADAPTERS: Dict[str, ReferenceAdapter] = {}
_ADAPTER_LOCK = threading.RLock()


def register_reference_adapter(adapter: ReferenceAdapter) -> ReferenceAdapter:
    if not isinstance(adapter, ReferenceAdapter):
        raise STEMSurrogateError("Only ReferenceAdapter instances can be registered")
    with _ADAPTER_LOCK:
        if adapter.adapter_id in _ADAPTERS:
            raise STEMSurrogateError("Reference adapter is already registered",
                                     context={"adapter_id": adapter.adapter_id})
        _ADAPTERS[adapter.adapter_id] = adapter
    return adapter


def unregister_reference_adapter(adapter_id: str) -> None:
    """Remove a programmatically registered adapter (used by test isolation)."""
    with _ADAPTER_LOCK:
        if adapter_id in _BUILTIN_IDS:
            raise STEMSurrogateError("Built-in adapters cannot be removed")
        _ADAPTERS.pop(adapter_id, None)


def get_reference_adapter(adapter_id: Any) -> ReferenceAdapter:
    with _ADAPTER_LOCK:
        adapter = _ADAPTERS.get(adapter_id) if isinstance(adapter_id, str) else None
    if adapter is None:
        raise STEMSurrogateError("Unregistered reference adapter",
                                 context={"adapter_id": str(adapter_id)[:100]})
    return adapter


def registered_reference_adapters() -> Tuple[str, ...]:
    with _ADAPTER_LOCK:
        return tuple(sorted(_ADAPTERS))


def check_contract_against_adapter(contract: TargetContract) -> ReferenceAdapter:
    """The contract must describe exactly the adapter it names, at its live version."""
    adapter = get_reference_adapter(contract.adapter_id)
    declared = {spec.name: spec.unit for spec in contract.features}
    if declared != dict(adapter.inputs):
        raise STEMSurrogateError("Contract features/units do not match the reference adapter",
                                 context={"target_id": contract.target_id, "adapter_id": adapter.adapter_id})
    if contract.target_unit != adapter.output_unit:
        raise STEMSurrogateError("Contract target unit does not match the reference adapter",
                                 context={"target_id": contract.target_id})
    live = adapter.reference_version()
    if contract.reference_version != live:
        raise STEMSurrogateError("Reference implementation/version mismatch",
                                 context={"target_id": contract.target_id,
                                          "contract": contract.reference_version, "live": live})
    return adapter


# -- built-in adapters over existing STEM analysis (integration fixtures) -----
_ANALYSIS_LOCK = threading.RLock()
_ANALYSIS: Any = None


def _analysis() -> Any:
    global _ANALYSIS
    if _ANALYSIS is None:
        from ..engineering_analysis import EngineeringAnalysis

        _ANALYSIS = EngineeringAnalysis()
    return _ANALYSIS


def _si(values: Mapping[str, Any], name: str, unit: str) -> Dict[str, Any]:
    return {"value": float(values[name]), "unit": unit}


def _heat_conduction(values: Mapping[str, Any]) -> float:
    with _ANALYSIS_LOCK:
        result = _analysis().heat_conduction_1d(
            _si(values, "conductivity", "W/(m*K)"), _si(values, "area", "m**2"),
            _si(values, "delta_temperature", "K"), _si(values, "length", "m"))
    return float(result.value)


def _beam_deflection(values: Mapping[str, Any]) -> float:
    with _ANALYSIS_LOCK:
        result = _analysis().beam_response(
            _si(values, "span", "m"), _si(values, "load", "N/m"),
            _si(values, "second_moment", "m**4"), _si(values, "youngs_modulus", "Pa"),
            support="simply_supported", load_type="udl")
    return float(result["outputs"]["max_deflection_m"]["value"])


register_reference_adapter(ReferenceAdapter(
    adapter_id="engineering_analysis.heat_conduction_1d", version="1",
    inputs=(("conductivity", "W/(m*K)"), ("area", "m**2"), ("delta_temperature", "K"), ("length", "m")),
    output_unit="W", cost_class="analytical_fixture", evaluate=_heat_conduction,
    probes=({"conductivity": 0.8, "area": 12.0, "delta_temperature": 18.0, "length": 0.25},
            {"conductivity": 1.7, "area": 6.5, "delta_temperature": 7.5, "length": 0.12}),
    description="Steady one-dimensional slab conduction (EngineeringAnalysis.heat_conduction_1d)"))

register_reference_adapter(ReferenceAdapter(
    adapter_id="engineering_analysis.beam_deflection_ss_udl", version="1",
    inputs=(("span", "m"), ("load", "N/m"), ("second_moment", "m**4"), ("youngs_modulus", "Pa")),
    output_unit="m", cost_class="analytical_fixture", evaluate=_beam_deflection,
    probes=({"span": 4.0, "load": 1000.0, "second_moment": 1.0e-5, "youngs_modulus": 2.0e11},
            {"span": 6.5, "load": 4200.0, "second_moment": 8.0e-5, "youngs_modulus": 7.0e10}),
    description="Simply supported beam, uniform load, maximum deflection (EngineeringAnalysis.beam_response)"))

_BUILTIN_IDS = frozenset(_ADAPTERS)


__all__ = [
    "CONTRACT_SCHEMA", "EXPLORATORY_USE", "MANDATORY_REFERENCE_USES", "FeatureSpec", "MonomialConstraint",
    "TargetContract", "ReferenceAdapter", "UnitResolver", "UNITS", "canonical_bytes", "digest_payload",
    "digest_bytes", "parse_json_object", "read_bounded_bytes", "validate_identifier", "finite",
    "require_keys", "feature_key", "register_reference_adapter", "unregister_reference_adapter",
    "get_reference_adapter", "registered_reference_adapters", "check_contract_against_adapter",
]

"""Fail-closed advisory runtime for approved DomainSurrogate/DUM pairs.

Every request ends in exactly one typed :class:`DomainEstimate`:

``estimate``      the surrogate value, with its interval, passed every check;
``reference``     the authoritative calculation was used instead;
``needs_review``  no value may be returned without a human or caller decision;
``unavailable``   the input is invalid, the target unknown or the reference failed.

The module never trains, mutates a model, promotes an artifact or acts on the
outside world.  With ``enabled: false`` (the default) it only ever runs the
reference.
"""
from __future__ import annotations

import math
import threading
import time

from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Mapping, Optional, Tuple

import numpy as np  # type: ignore

from ..utils.config_loader import get_config_section, load_global_config
from ..utils.stem_errors import STEMConfigurationError, STEMError, STEMModelArtifactError, STEMSurrogateError
from .domain_bundle import (PAIR_FILES, LoadedPair, approval_path, approval_problem, load_pair, pair_directory,
                            read_approval)
from .domain_contracts import (EXPLORATORY_USE, MANDATORY_REFERENCE_USES, UNITS, ReferenceAdapter, feature_key,
                               finite, get_reference_adapter, validate_identifier)
from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

logger = get_logger("STEM Domain Models")
printer = PrettyPrinter()

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
CONFIG_SECTION = "stem_domain_models"
ARTIFACT_SOURCES = ("local", "model_hub")
HUB_PREFIX = "stem/domain_pairs"


@dataclass(frozen=True)
class Assessment:
    eligible: bool
    reason: str
    envelope: Optional[float]
    tolerance: Optional[float]


def assess_interval(point: float, lower: float, upper: float, *, tolerance_absolute: Optional[float],
                    tolerance_relative: Optional[float], relative_floor: float,
                    threshold: Optional[float] = None) -> Assessment:
    """The single gating rule, shared by runtime and selective-use evaluation.

    ``b = max(|L - y|, |U - y|)`` must satisfy every declared tolerance.  ``b``
    is an estimated predictive envelope, not a bound on this case's error.
    """
    if not all(math.isfinite(v) for v in (point, lower, upper)) or lower > upper:
        return Assessment(False, "invalid_prediction", None, None)
    envelope = max(abs(lower - point), abs(upper - point))
    limits = []
    if tolerance_absolute is not None:
        limits.append(tolerance_absolute)
    if tolerance_relative is not None:
        limits.append(tolerance_relative * max(abs(point), relative_floor))
    if not limits:
        return Assessment(False, "unknown_tolerance", envelope, None)
    limit = min(limits)
    if threshold is not None and lower <= threshold <= upper:
        return Assessment(False, "threshold_straddle", envelope, limit)
    if envelope > limit:
        return Assessment(False, "interval_exceeds_tolerance", envelope, limit)
    return Assessment(True, "within_tolerance", envelope, limit)


def tighten(first: Optional[float], second: Optional[float]) -> Optional[float]:
    """A request may tighten a contract tolerance, never relax it."""
    values = [value for value in (first, second) if value is not None]
    return min(values) if values else None


@dataclass(frozen=True)
class DriftPolicy:
    window: int = 200
    min_samples: int = 30
    coverage_margin: float = 0.05
    max_tolerance_violation_rate: float = 0.05
    max_out_of_domain_rate: float = 0.5


@dataclass(frozen=True)
class TargetBinding:
    adapter_id: str
    version: Optional[str] = None


@dataclass(frozen=True)
class DomainModelSettings:
    enabled: bool = False
    artifact_root: Path = REPOSITORY_ROOT / "src/agents/stem/models/domain_pairs"
    artifact_source: str = "local"
    allow_reference_fallback: bool = True
    permitted_estimate_uses: Tuple[str, ...] = (EXPLORATORY_USE,)
    cache_entries: int = 256
    shadow_every: int = 20
    drift: DriftPolicy = field(default_factory=DriftPolicy)
    targets: Mapping[str, TargetBinding] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, payload: Optional[Mapping[str, Any]]) -> "DomainModelSettings":
        data = dict(payload or {})
        allowed = {"enabled", "artifact_root", "artifact_source", "allow_reference_fallback",
                   "permitted_estimate_uses", "cache_entries", "shadow_every", "drift", "targets"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise STEMConfigurationError("Unknown stem_domain_models settings", context={"unknown": unknown})
        defaults = cls()
        try:
            enabled = data.get("enabled", False)
            fallback = data.get("allow_reference_fallback", True)
            if not isinstance(enabled, bool) or not isinstance(fallback, bool):
                raise STEMConfigurationError("enabled/allow_reference_fallback must be booleans")
            source = data.get("artifact_source", "local")
            if source not in ARTIFACT_SOURCES:
                raise STEMConfigurationError("artifact_source must be 'local' or 'model_hub'")
            root = Path(str(data.get("artifact_root") or defaults.artifact_root)).expanduser()
            if not root.is_absolute():
                root = REPOSITORY_ROOT / root
            permitted = tuple(validate_identifier(item, "use") for item in
                              data.get("permitted_estimate_uses", [EXPLORATORY_USE]))
            if set(permitted) & MANDATORY_REFERENCE_USES:
                raise STEMConfigurationError("Mandatory-reference uses can never be permitted for estimates")
            cache_entries = int(data.get("cache_entries", 256))
            shadow_every = int(data.get("shadow_every", 20))
            if not 0 <= cache_entries <= 100_000 or shadow_every < 0:
                raise STEMConfigurationError("cache_entries/shadow_every are out of range")
            drift = DriftPolicy(**dict(data.get("drift") or {}))
            if not (1 <= drift.min_samples <= drift.window <= 100_000):
                raise STEMConfigurationError("drift window settings are inconsistent")
            targets: Dict[str, TargetBinding] = {}
            for target_id, entry in dict(data.get("targets") or {}).items():
                validate_identifier(target_id, "target_id")
                binding = TargetBinding(**dict(entry))
                validate_identifier(binding.adapter_id, "adapter_id")
                if binding.version is not None:
                    validate_identifier(binding.version, "version")
                targets[target_id] = binding
        except (TypeError, ValueError) as exc:
            raise STEMConfigurationError("Invalid stem_domain_models settings", cause=exc) from exc
        except STEMSurrogateError as exc:
            raise STEMConfigurationError("Invalid stem_domain_models identifier", cause=exc) from exc
        return cls(enabled, root, source, fallback, permitted, cache_entries, shadow_every, drift, targets)


@dataclass(frozen=True)
class DomainEstimate:
    target_id: str
    status: str
    source: str
    reason_code: str
    use: str
    value: Optional[float] = None
    unit: Optional[str] = None
    estimate_eligible: bool = False
    point_prediction: Optional[float] = None
    interval_lower: Optional[float] = None
    interval_upper: Optional[float] = None
    nominal_coverage: Optional[float] = None
    coverage_basis: Optional[str] = None
    interval_method: Optional[str] = None
    error_envelope: Optional[float] = None
    tolerance: Optional[float] = None
    in_domain: Optional[bool] = None
    model_version: Optional[str] = None
    pair_digest: Optional[str] = None
    surrogate_digest: Optional[str] = None
    reference_version: Optional[str] = None
    release_state: Optional[str] = None
    cached: bool = False
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _PairHealth:
    def __init__(self, window: int) -> None:
        self.shadow: Deque[Tuple[bool, bool]] = deque(maxlen=window)
        self.domain: Deque[bool] = deque(maxlen=window)
        self.accepted = 0
        self.disabled_reason: Optional[str] = None


class DomainModelAdvisor:
    """Thread-safe, lazily loading consumer of approved pair bundles."""

    def __init__(self, settings: Optional[DomainModelSettings] = None, *,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 telemetry: Optional[Callable[[Mapping[str, Any]], None]] = None) -> None:
        self.settings = settings or DomainModelSettings()
        self._clock = clock
        self._telemetry = telemetry
        self._lock = threading.RLock()
        self._pairs: Dict[str, Tuple[Tuple[Any, ...], LoadedPair]] = {}
        self._cache: "OrderedDict[Tuple[str, str], Tuple[float, float, float]]" = OrderedDict()
        self._health: Dict[str, _PairHealth] = {}
        self._disabled_targets: Dict[str, str] = {}
        self._counts: Dict[str, int] = {}
        self._pinned: Dict[str, LoadedPair] = {}

    @classmethod
    def from_stem_config(cls, config: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> "DomainModelAdvisor":
        section = get_config_section(CONFIG_SECTION, config=config or load_global_config())
        return cls(DomainModelSettings.from_mapping(section), **kwargs)

    @classmethod
    def for_evaluation(cls, pair: LoadedPair, *, shadow_every: int = 0, cache_entries: int = 0,
                       **kwargs: Any) -> "DomainModelAdvisor":
        """Measure an unapproved candidate offline.  Results are labelled as such."""
        contract = pair.contract
        settings = DomainModelSettings(
            enabled=True, shadow_every=shadow_every, cache_entries=cache_entries,
            targets={contract.target_id: TargetBinding(contract.adapter_id, pair.version)})
        advisor = cls(settings, **kwargs)
        advisor._pinned[contract.target_id] = pair
        return advisor

    # -- operations ----------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.settings.enabled,
                "targets": {name: {"adapter_id": item.adapter_id, "version": item.version,
                                   "disabled_reason": self._disabled_targets.get(name)}
                            for name, item in self.settings.targets.items()},
                "pair_health": {digest[:16]: {"shadow_samples": len(health.shadow),
                                              "disabled_reason": health.disabled_reason}
                                for digest, health in self._health.items()},
                "decisions": dict(self._counts),
                "cache_entries": len(self._cache),
            }

    def disable(self, target_id: str, reason: str = "operator_disabled") -> None:
        with self._lock:
            self._disabled_targets[target_id] = reason
            self._cache.clear()

    def estimate(self, target_id: str, features: Mapping[str, Any], use: str = EXPLORATORY_USE, *,
                 tolerance: Optional[Mapping[str, Any]] = None, relative_tolerance: Optional[float] = None,
                 threshold: Optional[Mapping[str, Any]] = None, require_reference: bool = False) -> DomainEstimate:
        started = time.perf_counter()

        def label(text: Any) -> str:
            # Caller text is echoed (and logged) only when it is a plain identifier.
            try:
                return validate_identifier(text, "label")
            except STEMSurrogateError:
                return "invalid"

        def finish(status: str, source: str, reason: str, **values: Any) -> DomainEstimate:
            result = DomainEstimate(target_id=label(target_id), status=status, source=source,
                                    reason_code=reason, use=label(use),
                                    elapsed_ms=(time.perf_counter() - started) * 1000.0, **values)
            self._emit(result)
            return result

        binding = self.settings.targets.get(target_id) if isinstance(target_id, str) else None
        if binding is None:
            return finish("unavailable", "unavailable", "unknown_target")
        try:
            adapter = get_reference_adapter(binding.adapter_id)
            validate_identifier(use, "use")
            if not isinstance(require_reference, bool):
                raise STEMSurrogateError("require_reference must be boolean")
            inputs = self._adapter_inputs(adapter, features)
            requested_absolute = self._difference(tolerance, adapter.output_unit, "tolerance", positive=True)
            requested_threshold = self._quantity(threshold, adapter.output_unit, "threshold")
            if relative_tolerance is not None:
                relative_tolerance = finite(relative_tolerance, "relative_tolerance")
                if relative_tolerance <= 0:
                    raise STEMSurrogateError("relative_tolerance must be positive")
        except STEMError:
            return finish("unavailable", "unavailable", "invalid_input")

        context: Dict[str, Any] = {"unit": adapter.output_unit}

        def fallback(reason: str) -> DomainEstimate:
            if not self.settings.allow_reference_fallback:
                return finish("needs_review", "unavailable", reason, **context)
            try:
                value = adapter.run(inputs)
            except Exception as exc:  # reference failures must stay typed
                logger.warning("Reference evaluation failed | target=%s | error=%s", target_id, type(exc).__name__)
                return finish("unavailable", "unavailable", "reference_failed", **context)
            return finish("reference", "reference", reason, value=value, **context)

        if require_reference:
            return fallback("reference_requested")
        if use in MANDATORY_REFERENCE_USES:
            return fallback("mandatory_reference_use")
        if not self.settings.enabled:
            return fallback("models_disabled")
        if use not in self.settings.permitted_estimate_uses:
            return fallback("use_not_permitted")
        if target_id in self._disabled_targets:
            return fallback("target_disabled")
        if binding.version is None:
            return fallback("no_pair_configured")

        try:
            pair, approval = self._resolve(target_id, binding)
        except STEMModelArtifactError as exc:
            logger.warning("Domain model pair rejected | target=%s | reason=%s", target_id, exc)
            return fallback("pair_invalid_or_missing")
        except STEMSurrogateError:
            return fallback("approval_invalid")
        contract = pair.contract
        context.update(model_version=pair.version, pair_digest=pair.pair_digest,
                       surrogate_digest=pair.surrogate_digest, reference_version=contract.reference_version,
                       release_state="evaluation_candidate" if approval is None else "approved")
        if contract.target_id != target_id or contract.adapter_id != adapter.adapter_id:
            return fallback("pair_incompatible")
        if approval is not None:
            problem = approval_problem(approval, pair, self._clock())
            if problem:
                return fallback(problem)
            if use not in approval["permitted_uses"]:
                return fallback("use_not_permitted")
        if use in contract.mandatory_reference_uses:
            return fallback("mandatory_reference_use")
        if use not in contract.eligible_uses:
            return fallback("use_not_permitted")

        health = self._health_for(pair.pair_digest)
        if health.disabled_reason:
            return fallback(health.disabled_reason)

        try:
            x = np.array([contract.canonicalize(inputs, {name: unit for name, unit in adapter.inputs})])
        except STEMSurrogateError:
            self._observe_domain(health, False)
            context["in_domain"] = False
            return fallback("out_of_domain")
        if contract.domain_violations(x[0]):
            self._observe_domain(health, False)
            context["in_domain"] = False
            return fallback("out_of_domain")
        if not bool(pair.surrogate.support.contains(x)[0]):
            self._observe_domain(health, False)
            context["in_domain"] = False
            return fallback("joint_domain_gap")
        self._observe_domain(health, True)
        context["in_domain"] = True
        if health.disabled_reason:
            return fallback(health.disabled_reason)

        uncertainty = pair.uncertainty
        if not uncertainty.usable():
            return fallback("uncalibrated_interval")
        try:
            point, lower, upper, cached = self._predict(pair, x)
        except STEMError:
            return fallback("inference_failed")
        if not bool(contract.valid_output(np.array([point]))[0]):
            return fallback("invalid_prediction")
        context.update(point_prediction=point, interval_lower=lower, interval_upper=upper,
                       nominal_coverage=uncertainty.nominal_coverage, coverage_basis=uncertainty.coverage_basis,
                       interval_method=uncertainty.active_method, cached=cached)
        assessment = assess_interval(
            point, lower, upper,
            tolerance_absolute=tighten(contract.tolerance_absolute, requested_absolute),
            tolerance_relative=tighten(contract.tolerance_relative, relative_tolerance),
            relative_floor=contract.relative_floor, threshold=requested_threshold)
        context.update(error_envelope=assessment.envelope, tolerance=assessment.tolerance)
        if not assessment.eligible:
            return fallback(assessment.reason)

        if self._shadow_due(health):
            try:
                truth = adapter.run(inputs)
            except Exception:
                return finish("needs_review", "unavailable", "shadow_reference_failed", **context)
            self._record_shadow(pair, health, lower <= truth <= upper, abs(truth - point) <= assessment.tolerance)
            return finish("reference", "reference", "shadow_check", value=truth, **context)
        return finish("estimate", "surrogate", "within_tolerance", value=point, estimate_eligible=True, **context)

    def record_reference_observation(self, target_id: str, covered: bool, within_tolerance: bool) -> None:
        """Feed an authorized exact result back into drift monitoring (no retraining)."""
        with self._lock:
            entry = self._pairs.get(target_id)
            pair = self._pinned.get(target_id) or (entry[1] if entry else None)
        if pair is not None:
            self._record_shadow(pair, self._health_for(pair.pair_digest), bool(covered), bool(within_tolerance))

    # -- internals -----------------------------------------------------------
    @staticmethod
    def _adapter_inputs(adapter: ReferenceAdapter, features: Any) -> Dict[str, Any]:
        declared = dict(adapter.inputs)
        if not isinstance(features, Mapping) or set(features) != set(declared):
            raise STEMSurrogateError("features must match the reference inputs exactly")
        result: Dict[str, Any] = {}
        for name, unit in declared.items():
            item = features[name]
            if not isinstance(item, Mapping) or set(item) != {"value", "unit"}:
                raise STEMSurrogateError("each feature must be a {value, unit} mapping")
            if unit == "1" and isinstance(item["value"], str):
                if item["unit"] != "1":
                    raise STEMSurrogateError("categorical features use unit '1'")
                result[name] = item["value"]
            else:
                result[name] = UNITS.convert(finite(item["value"], name), item["unit"], unit)
        return result

    @staticmethod
    def _quantity(item: Any, unit: str, name: str) -> Optional[float]:
        if item is None:
            return None
        if not isinstance(item, Mapping) or set(item) != {"value", "unit"}:
            raise STEMSurrogateError(f"{name} must be a {{value, unit}} mapping")
        return UNITS.convert(finite(item["value"], name), item["unit"], unit)

    @classmethod
    def _difference(cls, item: Any, unit: str, name: str, *, positive: bool) -> Optional[float]:
        value = cls._quantity(item, unit, name)
        if value is not None and positive and value <= 0:
            raise STEMSurrogateError(f"{name} must be positive")
        return value

    def _resolve(self, target_id: str, binding: TargetBinding) -> Tuple[LoadedPair, Optional[Mapping[str, Any]]]:
        pinned = self._pinned.get(target_id)
        if pinned is not None:
            return pinned, None
        assert binding.version is not None
        # Approval is read on every request so revocation takes effect at once.
        record_path = approval_path(self.settings.artifact_root, target_id, binding.version)
        if not record_path.is_file():
            raise STEMSurrogateError("Pair has no approval record")
        approval = read_approval(record_path)
        directory = self._bundle_directory(target_id, binding.version)
        try:
            signature = tuple((path.stat().st_mtime_ns, path.stat().st_size)
                              for path in (directory / name for name in PAIR_FILES))
        except OSError as exc:
            raise STEMModelArtifactError("Pair files are missing", cause=exc) from exc
        key = (str(directory), signature)
        with self._lock:
            entry = self._pairs.get(target_id)
            if entry is None or entry[0] != key:
                pair = load_pair(directory)
                if pair.version != binding.version:
                    raise STEMModelArtifactError("Pair version does not match its configured directory")
                self._pairs[target_id] = (key, pair)
                self._cache.clear()
            return self._pairs[target_id][1], approval

    def _bundle_directory(self, target_id: str, version: str) -> Path:
        local = pair_directory(self.settings.artifact_root, target_id, version)
        if self.settings.artifact_source == "local":
            return local
        from ...model_hub import ModelHubError, resolve_model_bundle

        try:
            # Honors SLAI_MODEL_SOURCE / SLAI_MODEL_OFFLINE.  The locally held
            # approval digest still decides whether the resolved bytes are used.
            return resolve_model_bundle(local, f"{HUB_PREFIX}/{target_id}/{version}", PAIR_FILES)
        except (ModelHubError, ValueError) as exc:
            raise STEMModelArtifactError("Model hub could not resolve the pair", cause=exc) from exc

    def _predict(self, pair: LoadedPair, x: np.ndarray) -> Tuple[float, float, float, bool]:
        key = (pair.pair_digest, feature_key(x[0]))
        if self.settings.cache_entries:
            with self._lock:
                found = self._cache.get(key)
                if found is not None:
                    self._cache.move_to_end(key)
                    return found[0], found[1], found[2], True
        point = pair.surrogate.predict(x)
        lower, upper = pair.uncertainty.interval(x, point)
        values = (float(point[0]), float(lower[0]), float(upper[0]))
        if self.settings.cache_entries and all(math.isfinite(v) for v in values):
            with self._lock:
                self._cache[key] = values
                while len(self._cache) > self.settings.cache_entries:
                    self._cache.popitem(last=False)
        return values[0], values[1], values[2], False

    def _health_for(self, pair_digest: str) -> _PairHealth:
        with self._lock:
            if pair_digest not in self._health:
                self._health[pair_digest] = _PairHealth(self.settings.drift.window)
            return self._health[pair_digest]

    def _shadow_due(self, health: _PairHealth) -> bool:
        if not self.settings.shadow_every:
            return False
        with self._lock:
            health.accepted += 1
            return health.accepted % self.settings.shadow_every == 0

    def _observe_domain(self, health: _PairHealth, inside: bool) -> None:
        policy = self.settings.drift
        with self._lock:
            health.domain.append(inside)
            if len(health.domain) >= policy.window and \
                    health.domain.count(False) / len(health.domain) > policy.max_out_of_domain_rate:
                health.disabled_reason = health.disabled_reason or "input_drift"

    def _record_shadow(self, pair: LoadedPair, health: _PairHealth, covered: bool, within: bool) -> None:
        policy = self.settings.drift
        with self._lock:
            health.shadow.append((covered, within))
            n = len(health.shadow)
            if n < policy.min_samples or health.disabled_reason:
                return
            coverage = sum(item[0] for item in health.shadow) / n
            violations = sum(not item[1] for item in health.shadow) / n
            if coverage < pair.uncertainty.nominal_coverage - policy.coverage_margin:
                health.disabled_reason = "coverage_deterioration"
            elif violations > policy.max_tolerance_violation_rate:
                health.disabled_reason = "tolerance_violations"
            if health.disabled_reason:
                self._cache.clear()
                logger.warning("Domain approximation disabled; review and requalify offline | target=%s | reason=%s",
                               pair.contract.target_id, health.disabled_reason)

    def _emit(self, result: DomainEstimate) -> None:
        """Structured, redacted telemetry: no features, values or tolerances."""
        event = {"event": "stem.domain_model.decision", "target_id": result.target_id, "status": result.status,
                 "source": result.source, "reason_code": result.reason_code, "use": result.use,
                 "pair": None if result.pair_digest is None else result.pair_digest[:16],
                 "cached": result.cached, "elapsed_ms": round(result.elapsed_ms, 3)}
        with self._lock:
            key = f"{result.status}:{result.reason_code}"
            self._counts[key] = self._counts.get(key, 0) + 1
        logger.debug("domain model decision | %s", event)
        if self._telemetry is not None:
            try:
                self._telemetry(event)
            except Exception as exc:  # telemetry can never change a decision
                logger.warning("Domain model telemetry failed | error=%s", type(exc).__name__)


__all__ = [
    "CONFIG_SECTION", "Assessment", "assess_interval", "tighten", "DriftPolicy", "TargetBinding",
    "DomainModelSettings", "DomainEstimate", "DomainModelAdvisor",
]

"""Independent re-check of another component's results from its raw per-case records.

The evaluator recomputes every number from ``reference`` (the truth or the setpoint), ``candidate``
and ``baseline`` values.  It deliberately imports nothing from the components it checks (no Control or
Prediction metric code), so an error in their own reporting cannot carry through.  Figures a component
claims about itself are compared with the recomputed ones and a disagreement is a failed verdict.

Acceptance gates come from ``comparative_evaluator`` in ``evaluator_config.yaml`` and are fixed before
the data is looked at; a request chooses a profile and cannot relax it.  Cases are dependent within a
``block`` (one seed, plant or series), so uncertainty of the error ratio is bootstrapped over blocks.
Missing or malformed evidence raises; too little evidence is reported as such, never as a pass.
"""
from __future__ import annotations

import hashlib
import json
import math

from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional

import numpy as np

from .utils.config_loader import get_config_section, load_global_config
from .utils.evaluation_errors import ValidationFailureError
from logs.logger import get_logger, PrettyPrinter # pyright: ignore[reportMissingImports]

logger = get_logger("Comparative Evaluator")
printer = PrettyPrinter()

MODULE_VERSION = "2.4.0"
_PROFILE_KEYS = {"error", "min_cases", "min_blocks", "max_error_ratio", "max_error_ratio_upper", "min_coverage", "max_violations"}
_RECORD_KEYS = {"block", "reference", "candidate", "baseline", "interval", "checked"}
_CLAIMS = ("candidate_error", "baseline_error", "error_ratio", "coverage", "violations", "cases")


def _fail(rule: str, detail: str, expected: str) -> ValidationFailureError:
    # details describe the problem; evaluated data is never copied into an error
    return ValidationFailureError(rule, detail, expected)


def _vector(value: Any, rule: str, size: Optional[int] = None) -> np.ndarray:
    items = value if isinstance(value, (list, tuple)) else [value]
    if not items or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in items):
        raise _fail(rule, "a value is missing, non-numeric or not finite", "finite numbers")
    if size is not None and len(items) != size:
        raise _fail(rule, f"{len(items)} values", f"{size} values")
    return np.asarray(items, dtype=float)


class ComparativeEvaluator:
    """Paired candidate-versus-baseline verdicts with pre-declared gates."""

    def __init__(self, section: Optional[Mapping[str, Any]] = None) -> None:
        if section is None:
            load_global_config()
            section = get_config_section("comparative_evaluator")
        self.section = dict(section or {})
        try:
            self.confidence_level = float(self.section["confidence_level"])
            self.repetitions = int(self.section["bootstrap_repetitions"])
            self.seed = int(self.section["seed"])
            self.max_cases = int(self.section["max_cases"])
            self.claim_tolerance = float(self.section["claim_tolerance"])
            self.profiles = {name: dict(profile) for name, profile in self.section["profiles"].items()}
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise _fail("comparative_config", "comparative_evaluator section is missing or malformed", "a complete section") from exc
        if not 0.5 <= self.confidence_level < 1 or self.repetitions < 200 or self.max_cases < 1 or self.claim_tolerance < 0:
            raise _fail("comparative_config", "a setting is out of range", "confidence in [0.5,1), at least 200 repetitions")
        for name, profile in self.profiles.items():
            if set(profile) != _PROFILE_KEYS or profile["error"] not in ("absolute", "squared"):
                raise _fail("comparative_config", f"profile {name} is incomplete", "error and all gates")

    def evaluate(self, records: Sequence[Mapping[str, Any]], *, profile: str,
                 claims: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        if profile not in self.profiles:
            raise _fail("comparative_profile", "unknown profile", ", ".join(sorted(self.profiles)))
        gates = self.profiles[profile]
        if not isinstance(records, (list, tuple)) or not records:
            raise _fail("comparative_records", "no records", "a non-empty list of per-case records")
        if len(records) > self.max_cases:
            raise _fail("comparative_records", "too many records", f"at most {self.max_cases}")

        squared = gates["error"] == "squared"
        blocks: Dict[str, List[float]] = {}
        covered: List[bool] = []
        violations = 0
        canonical = []
        for record in records:
            if not isinstance(record, Mapping) or not set(record) <= _RECORD_KEYS or not {"block", "reference", "candidate", "baseline"} <= set(record):
                raise _fail("comparative_record", "unexpected or missing fields", "block, reference, candidate, baseline[, interval, checked]")
            reference = _vector(record["reference"], "comparative_reference")
            errors = []
            for role in ("candidate", "baseline"):
                difference = _vector(record[role], f"comparative_{role}", len(reference)) - reference
                errors.append(float(difference @ difference) if squared else float(np.abs(difference).mean()))
            if record.get("interval") is not None:
                low, high = _vector(record["interval"], "comparative_interval", 2)
                if len(reference) != 1 or low > high:
                    raise _fail("comparative_interval", "an interval needs a scalar case and ordered bounds", "[low, high]")
                covered.append(bool(low <= reference[0] <= high))
            if record.get("checked") is not None:
                checked = record["checked"]
                if not isinstance(checked, Mapping) or set(checked) != {"values", "lower", "upper"}:
                    raise _fail("comparative_checked", "malformed bound check", "values, lower, upper")
                values = _vector(checked["values"], "comparative_checked")
                lower = _vector(checked["lower"], "comparative_checked", len(values))
                upper = _vector(checked["upper"], "comparative_checked", len(values))
                violations += int(np.any((values < lower - 1e-9) | (values > upper + 1e-9)))
            total = blocks.setdefault(str(record["block"]), [0.0, 0.0, 0.0])
            total[0] += errors[0]
            total[1] += errors[1]
            total[2] += 1.0
            canonical.append([str(record["block"]), errors, record.get("interval"), record.get("checked")])

        sums = np.asarray(list(blocks.values()), dtype=float)
        cases = int(sums[:, 2].sum())
        candidate_error, baseline_error = float(sums[:, 0].sum() / cases), float(sums[:, 1].sum() / cases)
        metrics: Dict[str, Any] = {
            "cases": cases, "blocks": len(blocks), "error": gates["error"], "candidate_error": candidate_error,
            "baseline_error": baseline_error, "error_ratio": None, "error_ratio_interval": None,
            "coverage": float(np.mean(covered)) if covered else None, "coverage_cases": len(covered), "violations": violations,
        }
        if baseline_error > 0:
            metrics["error_ratio"] = candidate_error / baseline_error
            if len(blocks) >= 2:
                rng = np.random.default_rng(self.seed)
                picks = rng.integers(0, len(blocks), size=(self.repetitions, len(blocks)))
                denominator = sums[picks, 1].sum(axis=1)
                ratios = np.where(denominator > 0, sums[picks, 0].sum(axis=1) / np.maximum(denominator, 1e-300), np.inf)
                tail = (1.0 - self.confidence_level) / 2.0
                metrics["error_ratio_interval"] = [float(np.quantile(ratios, tail, method="lower")),
                                                   float(np.quantile(ratios, 1.0 - tail, method="higher"))]

        mismatches = self._check_claims(claims, metrics)
        checks = self._gates(gates, metrics)
        insufficient = [c["gate"] for c in checks if c["passed"] is None]
        if mismatches:
            verdict = "claim_mismatch"
        elif any(c["passed"] is False for c in checks):
            verdict = "does_not_meet_gates"
        elif insufficient:
            verdict = "insufficient_evidence"
        else:
            verdict = "meets_gates"
        payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        logger.info("Comparative evaluation | profile=%s cases=%d verdict=%s", profile, cases, verdict)
        return {
            "profile": profile, "verdict": verdict, "metrics": metrics, "gates": checks, "claim_mismatches": mismatches,
            "data_digest": hashlib.sha256(payload).hexdigest(), "evaluator_version": MODULE_VERSION,
            "scope": "These records only. It is not evidence about other data, workloads or physical equipment.",
        }

    def _check_claims(self, claims: Optional[Mapping[str, Any]], metrics: Mapping[str, Any]) -> List[Dict[str, Any]]:
        if claims is None:
            return []
        if not isinstance(claims, Mapping) or not set(claims) <= set(_CLAIMS):
            raise _fail("comparative_claims", "unknown claim", ", ".join(_CLAIMS))
        out = []
        for name, claimed in claims.items():
            value = _vector(claimed, "comparative_claims", 1)[0]
            actual = metrics[name]
            if actual is None or abs(actual - value) > self.claim_tolerance * max(1.0, abs(actual)):
                out.append({"metric": name, "claimed": float(value), "recomputed": actual})
        return out

    @staticmethod
    def _gates(gates: Mapping[str, Any], metrics: Mapping[str, Any]) -> List[Dict[str, Any]]:
        checks: List[Dict[str, Any]] = []

        def add(name: str, value: Any, limit: Any, passed: Optional[bool]) -> None:
            checks.append({"gate": name, "value": value, "limit": limit, "passed": passed})

        for key, metric in (("min_cases", "cases"), ("min_blocks", "blocks")):
            add(key, metrics[metric], gates[key], True if metrics[metric] >= gates[key] else None)
        enough = all(c["passed"] for c in checks)
        ratio, interval = metrics["error_ratio"], metrics["error_ratio_interval"]
        if gates["max_error_ratio"] is not None:
            add("max_error_ratio", ratio, gates["max_error_ratio"],
                None if ratio is None or not enough else ratio <= gates["max_error_ratio"])
        if gates["max_error_ratio_upper"] is not None:
            upper = None if interval is None else interval[1]
            add("max_error_ratio_upper", upper, gates["max_error_ratio_upper"],
                None if upper is None or not enough else upper <= gates["max_error_ratio_upper"])
        if gates["min_coverage"] is not None:
            coverage = metrics["coverage"]
            # a coverage gate cannot be met by simply reporting no intervals
            add("min_coverage", coverage, gates["min_coverage"],
                None if coverage is None or metrics["coverage_cases"] < metrics["cases"] * 0.9 or not enough
                else coverage >= gates["min_coverage"])
        if gates["max_violations"] is not None:
            add("max_violations", metrics["violations"], gates["max_violations"], metrics["violations"] <= gates["max_violations"])
        return checks


__all__ = ["ComparativeEvaluator", "MODULE_VERSION"]

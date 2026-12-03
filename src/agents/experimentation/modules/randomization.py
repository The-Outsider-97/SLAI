"""Deterministic, reproducible random assignment at the correct experimental unit.

* Assignments are a pure function of ``(seed, algorithm version, unit ids, strata)``: no global RNG is read or mutated,
  every stratum/purpose has its own independent stream (``derive_seed`` -> Simulation ``make_rng``), and the recorded
  implementation version lets a later reader recompute and verify the exact assignment.
* ``hash_simple`` assigns each unit independently from a hash of ``(seed, unit id)``: stable under re-ordering and under
  adding or removing other units, but not exactly balanced.  ``permuted_block`` and ``stratified_permuted_block`` give
  exact balance within blocks/strata.
* For a cluster design the ``unit_id`` *is* the cluster id: individuals inside a cluster are not randomized separately.
* Allocation is generated before any outcome exists and does not depend on outcomes or covariate values other than the
  declared stratum.

Diagnostics: sample-ratio mismatch (chi-square goodness of fit against the planned ratio, a *flag* with a deliberately
small threshold), covariate balance as standardized mean differences, and assignment-digest verification.
"""
from __future__ import annotations

__version__ = "2.5.0"

import math

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.agents.stem.math.statistics import Statistics

from ..experimentation_types import ExperimentationSettings
from ..utils.experimentation_errors import EvidenceIntegrityError, ExperimentationValidationError, InvalidProtocolError
from ..utils.experimentation_helpers import digest, fields, identifier, integer, one_of, sequence, stream, uniform_from_hash
from .experimental_design import DesignEngine, DesignSpec

ALGORITHM_VERSION = "slai.experimentation.randomization.v1"
_STATS: Statistics | None = None


def _stats() -> Statistics:
    global _STATS
    if _STATS is None:
        _STATS = Statistics()
    return _STATS


class Randomizer:
    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings
        self._designs = DesignEngine(settings)

    # ------------------------------------------------------------------ units
    def parse_units(self, raw: Any) -> list[dict[str, Any]]:
        units = sequence(raw, 2, self._s.protocol.max_units, "units")
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for item in units:
            u = fields(item, ["unit_id"], ["stratum", "covariates"], "unit")
            uid = identifier(u["unit_id"], "unit_id")
            if uid in seen:
                raise ExperimentationValidationError("Unit identifiers must be unique: a repeated unit is not an independent replicate")
            seen.add(uid)
            cov = u.get("covariates", {})
            if not isinstance(cov, Mapping) or len(cov) > 32:
                raise ExperimentationValidationError("covariates must be a small mapping")
            clean = {}
            for k, v in cov.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise ExperimentationValidationError("Covariates must be finite numbers (pre-treatment)")
                clean[str(k)] = float(v)
            out.append({"unit_id": uid, "stratum": str(u["stratum"])[:96] if u.get("stratum") is not None else None, "covariates": clean})
        return out

    # ------------------------------------------------------------------ assignment
    def assign(self, spec: DesignSpec, units: Sequence[Mapping[str, Any]], assignment: Mapping[str, Any]) -> dict[str, Any]:
        """Return ``{"assignments": [...], "record": {...}}``; deterministic for the same inputs."""
        cfg = fields(assignment, ["algorithm", "seed"], ["block_size"], "assignment")
        algorithm = one_of(cfg["algorithm"], self._s.designs.assignment_algorithms, "assignment.algorithm")
        seed = integer(cfg["seed"], 0, 2**63 - 1, "assignment.seed")
        n = len(units)
        if n > self._s.protocol.max_units:
            raise InvalidProtocolError("Too many units", context={"units": n})
        ordered = sorted(units, key=lambda u: u["unit_id"])
        if spec.kind == "factorial":
            result = self._factorial(spec, ordered, seed)
        elif spec.kind == "paired":
            result = self._paired(spec, ordered, seed, algorithm, cfg.get("block_size"))
        else:
            result = self._two_arm(spec, ordered, seed, algorithm, cfg.get("block_size"))
        rows = sorted(result, key=lambda r: r["unit_id"])
        record = {
            "algorithm": algorithm, "implementation": ALGORITHM_VERSION, "seed": seed, "design": spec.kind, "n_units": n,
            "ratio": list(spec.ratio), "assignment_digest": self.assignment_digest(rows, algorithm, seed),
            "counts": self.counts(rows),
        }
        return {"assignments": rows, "record": record}

    @staticmethod
    def assignment_digest(rows: Sequence[Mapping[str, Any]], algorithm: str, seed: int) -> str:
        return digest({"v": ALGORITHM_VERSION, "algorithm": algorithm, "seed": seed,
                       "rows": [[r["unit_id"], r.get("arm"), r.get("order"), r.get("stratum")] for r in rows]})

    @staticmethod
    def counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for r in rows:
            c[str(r.get("arm") if r.get("arm") is not None else "|".join(r["order"]))] += 1
        return dict(sorted(c.items()))

    def _two_arm(self, spec: DesignSpec, ordered: Sequence[Mapping[str, Any]], seed: int, algorithm: str, block_size: Any) -> list[dict[str, Any]]:
        if spec.kind == "blocked" and algorithm == "hash_simple":
            raise InvalidProtocolError("A blocked design needs a blocked algorithm (stratified_permuted_block)")
        if spec.kind == "blocked" and any(u.get("stratum") is None for u in ordered):
            raise InvalidProtocolError("Every unit of a blocked design needs its pre-treatment block (stratum)")
        weight = sum(spec.ratio)
        if algorithm == "hash_simple":
            cut = spec.ratio[0] / weight
            return [{"unit_id": u["unit_id"], "arm": spec.arms[0] if uniform_from_hash(seed, "arm", u["unit_id"]) < cut else spec.arms[1],
                     "stratum": u.get("stratum")} for u in ordered]
        size = integer(block_size if block_size is not None else weight * 2, weight, self._s.designs.max_block_size, "assignment.block_size")
        if size % weight:
            raise InvalidProtocolError("Block size must be a multiple of the allocation-ratio total", context={"block_size": size})
        groups: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
        for u in ordered:
            groups[u.get("stratum") if algorithm == "stratified_permuted_block" else None].append(u)
        if len(groups) > self._s.designs.max_strata:
            raise InvalidProtocolError("Too many strata", context={"strata": len(groups)})
        template = [spec.arms[0]] * (size // weight * spec.ratio[0]) + [spec.arms[1]] * (size // weight * spec.ratio[1])
        out: list[dict[str, Any]] = []
        for key in sorted(groups, key=lambda k: "" if k is None else str(k)):
            rng = stream(seed, "block", "" if key is None else key)
            members = sorted(groups[key], key=lambda u: uniform_from_hash(seed, "order", key, u["unit_id"]))
            for start in range(0, len(members), size):
                perm = list(template)
                rng.shuffle(perm)
                for unit, arm in zip(members[start:start + size], perm):
                    out.append({"unit_id": unit["unit_id"], "arm": arm, "stratum": unit.get("stratum")})
        return out

    def _paired(self, spec: DesignSpec, ordered: Sequence[Mapping[str, Any]], seed: int, algorithm: str, block_size: Any) -> list[dict[str, Any]]:
        """Each unit receives both conditions; the *order* is randomized (balanced in blocks of two)."""
        a, b = spec.arms
        rng = stream(seed, "paired-order")
        members = sorted(ordered, key=lambda u: uniform_from_hash(seed, "order", u["unit_id"]))
        out = []
        for start in range(0, len(members), 2):
            pair = [(a, b), (b, a)]
            rng.shuffle(pair)
            for unit, order in zip(members[start:start + 2], pair):
                out.append({"unit_id": unit["unit_id"], "arm": None, "order": list(order), "stratum": unit.get("stratum")})
        return out

    def _factorial(self, spec: DesignSpec, ordered: Sequence[Mapping[str, Any]], seed: int) -> list[dict[str, Any]]:
        f = spec.factorial
        assert f is not None
        if len(ordered) != f.cells * f.replicates:
            raise InvalidProtocolError("A factorial design needs exactly cells x replicates units", context={"required": f.cells * f.replicates, "given": len(ordered)})
        cells = list(spec.arms) * f.replicates
        order = list(range(len(cells)))
        stream(seed, "factorial-cells").shuffle(order)
        members = sorted(ordered, key=lambda u: u["unit_id"])
        return [{"unit_id": u["unit_id"], "arm": cells[order[i]], "stratum": u.get("stratum")} for i, u in enumerate(members)]

    # ------------------------------------------------------------------ verification and diagnostics
    def verify(self, spec: DesignSpec, units: Sequence[Mapping[str, Any]], assignment: Mapping[str, Any], record: Mapping[str, Any]) -> None:
        """Recompute the assignment and compare digests; a mismatch means a corrupted or substituted allocation."""
        again = self.assign(spec, units, assignment)["record"]
        if again["assignment_digest"] != record.get("assignment_digest") or record.get("implementation") != ALGORITHM_VERSION:
            raise EvidenceIntegrityError("Assignment does not reproduce from its seed, algorithm and unit set")

    def sample_ratio_mismatch(self, observed: Mapping[str, int], ratio: Mapping[str, int]) -> dict[str, Any]:
        """Chi-square goodness of fit of observed arm counts against the planned ratio (diagnostic flag, not a decision test)."""
        total = sum(observed.values())
        weight = sum(ratio.values())
        if total <= 0 or set(observed) - set(ratio):
            raise ExperimentationValidationError("Observed arms must be a subset of the planned arms and non-empty")
        stat = sum((observed.get(arm, 0) - total * r / weight) ** 2 / (total * r / weight) for arm, r in ratio.items())
        df = len(ratio) - 1
        p = 1.0 - _stats().chi_square_cdf(stat, df) if df > 0 else 1.0
        return {"statistic": stat, "df": df, "p_value": max(0.0, min(1.0, p)), "flagged": p < self._s.validity.srm_alpha,
                "threshold": self._s.validity.srm_alpha, "observed": dict(observed), "planned_ratio": dict(ratio)}

    def balance(self, rows: Sequence[Mapping[str, Any]], units: Sequence[Mapping[str, Any]], comparator: str, treatment: str) -> list[dict[str, Any]]:
        """Standardized mean differences of pre-treatment covariates between the two arms."""
        arm_of = {r["unit_id"]: r.get("arm") for r in rows}
        names = sorted({k for u in units for k in u.get("covariates", {})})
        out = []
        for name in names:
            x = [u["covariates"][name] for u in units if name in u.get("covariates", {}) and arm_of.get(u["unit_id"]) == comparator]
            y = [u["covariates"][name] for u in units if name in u.get("covariates", {}) and arm_of.get(u["unit_id"]) == treatment]
            if len(x) < 2 or len(y) < 2:
                out.append({"covariate": name, "smd": None, "flagged": False, "reason": "fewer than two units per arm"})
                continue
            pooled = math.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2.0)
            smd = 0.0 if pooled == 0 else float((np.mean(y) - np.mean(x)) / pooled)
            out.append({"covariate": name, "smd": smd, "flagged": abs(smd) > self._s.validity.smd_imbalance_threshold})
        return out


__all__ = ["ALGORITHM_VERSION", "Randomizer"]

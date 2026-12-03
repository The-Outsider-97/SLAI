"""Reference sampling, strict ingestion, leakage-safe splits and dataset manifests.

Generated rows are labelled ``reference_generated``: they are outputs of the
registered reference implementation, not measurements.  Nothing is imputed and
no rejected row disappears without a reason code in ``rejections.json``.
"""
from __future__ import annotations

import csv
import io
import itertools
import math
import time

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np  # type: ignore

from src.agents.simulation.modules.monte_carlo import MonteCarlo
from src.agents.stem.modules.domain_contracts import (ReferenceAdapter, TargetContract, canonical_bytes,
                                                      check_contract_against_adapter, digest_bytes,
                                                      digest_payload, feature_key, parse_json_object,
                                                      read_bounded_bytes)
from src.agents.stem.modules.domain_surrogate import SupportRegion
from src.agents.stem.utils.stem_errors import STEMError

from ..utils.training_errors import DomainBudgetError, DomainDatasetError
from .artifacts import read_json, staged_directory, timestamp, write_bytes_atomic, write_json
from .settings import PARTITIONS, TargetPlan, TrainingSettings

DATASET_SCHEMA = "slai.domain.dataset/1"
SOURCE_KINDS = ("reference_generated", "approved_dataset", "telemetry")
DESIGNS = ("interior", "boundary", "stress")
REQUIRED_FIELDS = ("sample_id", "target_id", "source_kind", "source_ref", "group_id", "features",
                   "feature_units", "target_value", "target_unit", "reference_version", "reference_status",
                   "fidelity", "created_at", "reference_elapsed_ms", "config_digest")
GOVERNANCE_FIELDS = ("authorization", "source_version", "collected_at", "privacy_classification", "retention")
OPTIONAL_FIELDS = ("design", "family", "event_time", *GOVERNANCE_FIELDS)
ALL_PARTITIONS = (*PARTITIONS, "stress")
MAX_CORNER_DIMENSIONS = 10


@dataclass(frozen=True)
class Row:
    sample_id: str
    group_id: str
    x: Tuple[float, ...]
    y: float
    design: str
    source_kind: str
    family: str
    event_time: Optional[str]
    reference_elapsed_ms: float


@dataclass(frozen=True)
class Matrix:
    x: np.ndarray
    y: np.ndarray
    rows: Tuple[Row, ...]
    clusters: Tuple[str, ...]

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class Dataset:
    contract: TargetContract
    manifest: Mapping[str, Any]
    directory: Path
    partitions: Mapping[str, Matrix]

    @property
    def content_digest(self) -> str:
        return str(self.manifest["content_digest"])

    def split_digest(self, partition: str) -> str:
        return str(self.manifest["split_digests"][partition])


def _error(message: str, **context: Any) -> DomainDatasetError:
    return DomainDatasetError(message, context=context)


def check_deadline(deadline: Optional[float]) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise DomainBudgetError("The declared time budget was exhausted")


# ---------------------------------------------------------------------------
# Reference generation
# ---------------------------------------------------------------------------
def _latin_hypercube(contract: TargetContract, count: int, seed: int,
                     bounds: Optional[Mapping[str, Tuple[float, float]]] = None) -> np.ndarray:
    """Seeded stratified design reusing the Simulation subsystem's LHS."""
    unit = {spec.name: (0.0, 1.0) for spec in contract.features}
    samples, _ = MonteCarlo.latin_hypercube(unit, count, seed=seed)
    result = np.empty((count, len(contract.features)))
    for column, spec in enumerate(contract.features):
        u = np.array([sample[spec.name] for sample in samples])
        if spec.kind == "categorical":
            result[:, column] = np.minimum(np.floor(u * len(spec.categories)), len(spec.categories) - 1)
            continue
        low, high = (bounds or {}).get(spec.name, (spec.lower, spec.upper))
        if contract.feature_transforms[column] == "log":
            result[:, column] = np.exp(math.log(low) + u * (math.log(high) - math.log(low)))
        else:
            result[:, column] = low + u * (high - low)
    return result


def _boundary_cases(contract: TargetContract, count: int, seed: int) -> np.ndarray:
    """Feasible corners first, then interior points pinned to one face each."""
    cases: List[np.ndarray] = []
    if len(contract.features) <= MAX_CORNER_DIMENSIONS:
        edges = [(spec.lower, spec.upper) for spec in contract.features]
        cases = [np.array(corner, dtype=float) for corner in itertools.product(*edges)]
    faces = _latin_hypercube(contract, max(count, 1), seed + 1)
    for index, row in enumerate(faces):
        column = index % len(contract.features)
        spec = contract.features[column]
        row = row.copy()
        row[column] = spec.lower if (index // len(contract.features)) % 2 == 0 else spec.upper
        cases.append(row)
    feasible = [case for case in cases if not contract.domain_violations(case)]
    unique = {feature_key(case): case for case in feasible}
    return np.array(list(unique.values())[:count]).reshape(-1, len(contract.features))


def _stress_cases(contract: TargetContract, count: int, margin: float, seed: int) -> np.ndarray:
    """Physically meaningful inputs outside the supported domain; never fitted."""
    if count == 0 or margin <= 0:
        return np.empty((0, len(contract.features)))
    widened: Dict[str, Tuple[float, float]] = {}
    for spec in contract.features:
        if spec.kind != "numeric":
            continue
        span = spec.upper - spec.lower
        low, high = spec.lower - margin * span, spec.upper + margin * span
        if spec.lower > 0:
            low = max(low, spec.lower * max(1.0 - margin, 0.05))
        elif spec.lower == 0:
            low = 0.0
        widened[spec.name] = (low, high)
    pool = _latin_hypercube(contract, count * 4, seed + 2, widened)
    outside = [row for row in pool if contract.domain_violations(row)]
    return np.array(outside[:count]).reshape(-1, len(contract.features))


def _interior_cases(contract: TargetContract, count: int, seed: int) -> Tuple[np.ndarray, int]:
    kept: List[np.ndarray] = []
    rejected = 0
    for round_index in range(20):
        needed = count - len(kept)
        if needed <= 0:
            break
        pool = _latin_hypercube(contract, count if round_index == 0 else needed * 2, seed + 1000 * round_index)
        for row in pool:
            if contract.domain_violations(row):
                rejected += 1
            elif len(kept) < count:
                kept.append(row)
    if len(kept) < count:
        raise _error("The feasible region is too small for the requested sample count",
                     requested=count, obtained=len(kept))
    return np.array(kept).reshape(-1, len(contract.features)), rejected


def generate_records(plan: TargetPlan, settings: TrainingSettings, *, seed: int, interior: Optional[int] = None,
                     workers: int = 1, deadline: Optional[float] = None
                     ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    contract = plan.contract
    adapter = check_contract_against_adapter(contract)
    sampling = settings.section("sampling")
    maximum = settings.section("budgets")["max_samples"]
    interior = sampling["interior"] if interior is None else interior
    total = interior + sampling["boundary"] + sampling["stress"]
    if total > maximum or interior < 1:
        raise _error("Requested samples exceed budgets.max_samples", requested=total, max_samples=maximum)
    inside, infeasible = _interior_cases(contract, interior, seed)
    designs = [("interior", inside), ("boundary", _boundary_cases(contract, sampling["boundary"], seed)),
               ("stress", _stress_cases(contract, sampling["stress"], sampling["stress_margin"], seed))]
    tasks = [(design, index, row) for design, matrix in designs for index, row in enumerate(matrix)]
    config_digest = settings.target_digest(contract.target_id)
    created = timestamp()

    def evaluate(task: Tuple[str, int, np.ndarray]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        design, index, row = task
        check_deadline(deadline)
        values = contract.feature_mapping(row)
        started = time.perf_counter()
        try:
            label = adapter.run(values)
        except Exception as exc:
            label, failure = None, type(exc).__name__
        elapsed = (time.perf_counter() - started) * 1000.0
        sample_id = f"gen-{seed}-{design}-{index:07d}"
        record = {
            "sample_id": sample_id, "target_id": contract.target_id, "source_kind": "reference_generated",
            "source_ref": f"{adapter.adapter_id}:seed={seed}", "group_id": sample_id, "features": values,
            "feature_units": {spec.name: spec.unit for spec in contract.features},
            "target_value": label, "target_unit": contract.target_unit,
            "reference_version": contract.reference_version,
            "reference_status": "ok" if label is not None else "failed", "fidelity": contract.fidelity,
            "created_at": created, "reference_elapsed_ms": elapsed, "config_digest": config_digest,
            "design": design, "family": design}
        if label is None:
            return None, {**record, "failure": failure}
        return record, None

    effective = workers if adapter.thread_safe else 1
    if effective > 1:
        with ThreadPoolExecutor(max_workers=effective) as pool:
            outcomes = list(pool.map(evaluate, tasks))
    else:
        outcomes = [evaluate(task) for task in tasks]
    records = [record for record, _ in outcomes if record is not None]
    failures = [failure for _, failure in outcomes if failure is not None]
    report = {"requested": total, "evaluated": len(tasks), "failed": len(failures),
              "failure_rate": len(failures) / max(len(tasks), 1), "infeasible_draws": infeasible,
              "workers_used": effective, "seed": seed}
    return records, failures, report


# ---------------------------------------------------------------------------
# Ingestion and validation
# ---------------------------------------------------------------------------
def _parse_csv(text: str, contract: TargetContract) -> List[Tuple[int, Any]]:
    """CSV layout: record fields plus ``feature:<name>`` and ``unit:<name>`` columns."""
    reader = csv.DictReader(io.StringIO(text))
    results: List[Tuple[int, Any]] = []
    categorical = {spec.name for spec in contract.features if spec.kind == "categorical"}
    for line, row in enumerate(reader, start=2):
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("column count mismatch")
            record: Dict[str, Any] = {"features": {}, "feature_units": {}}
            for key, value in row.items():
                if key.startswith("feature:"):
                    name = key[len("feature:"):]
                    record["features"][name] = value if name in categorical else float(value)
                elif key.startswith("unit:"):
                    record["feature_units"][key[len("unit:"):]] = value
                elif value != "":
                    record[key] = float(value) if key in ("target_value", "reference_elapsed_ms") else value
            record.setdefault("target_value", None)
            results.append((line, record))
        except (ValueError, TypeError):
            results.append((line, None))
    return results


def read_records(path: Path, contract: TargetContract, *, max_bytes: int, max_records: int
                 ) -> List[Tuple[int, Any]]:
    """Return ``(line_number, record-or-None)``; ``None`` marks an unparseable line."""
    path = Path(path)
    try:
        text = read_bounded_bytes(path, max_bytes).decode("utf-8-sig")
    except (STEMError, UnicodeDecodeError) as exc:
        raise _error("Input file is missing, too large or not UTF-8", file=path.name) from exc
    suffix = path.suffix.lower()
    if suffix == ".csv":
        parsed = _parse_csv(text, contract)
    elif suffix == ".jsonl":
        parsed = []
        for line, content in enumerate(text.split("\n"), start=1):
            if not content.strip():
                continue
            try:
                parsed.append((line, parse_json_object(content.rstrip("\r"), source=f"line {line}")))
            except STEMError:
                parsed.append((line, None))
    else:
        raise _error("Only .jsonl and .csv sources are supported", file=path.name)
    if not parsed:
        raise _error("The input contains no records", file=path.name)
    if len(parsed) > max_records:
        raise _error("The input exceeds the record budget", records=len(parsed), max_records=max_records)
    return parsed


def validate_record(record: Any, contract: TargetContract) -> Tuple[Optional[Row], Optional[str]]:
    """Return a canonical row, or ``None`` with a stable reason code."""
    if not isinstance(record, Mapping):
        return None, "unparseable"
    if set(REQUIRED_FIELDS) - set(record):
        return None, "missing_field"
    if set(record) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS):
        return None, "unknown_field"
    for key in ("sample_id", "group_id", "source_ref", "fidelity", "created_at", "config_digest"):
        if not isinstance(record[key], str) or not record[key].strip() or len(record[key]) > 300:
            return None, f"invalid_{key}"
    if record["target_id"] != contract.target_id:
        return None, "target_mismatch"
    if record["source_kind"] not in SOURCE_KINDS:
        return None, "invalid_source_kind"
    if record["source_kind"] != "reference_generated" and any(
            not isinstance(record.get(key), str) or not record[key].strip() for key in GOVERNANCE_FIELDS):
        return None, "missing_governance_metadata"
    if record["reference_version"] != contract.reference_version:
        return None, "reference_version_mismatch"
    if record["fidelity"] != contract.fidelity:
        return None, "fidelity_mismatch"
    if record["reference_status"] != "ok":
        return None, "reference_failed" if record["reference_status"] == "failed" else "invalid_reference_status"
    design = record.get("design", "interior")
    if design not in DESIGNS:
        return None, "invalid_design"
    try:
        x = contract.canonicalize(record["features"], record["feature_units"])
    except STEMError:
        return None, "invalid_features"
    violations = contract.domain_violations(x)
    if violations and design != "stress":
        return None, "outside_domain"
    value, elapsed = record["target_value"], record["reference_elapsed_ms"]
    for number in (value, elapsed):
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            return None, "non_finite_or_missing_number"
    if elapsed < 0:
        return None, "negative_elapsed"
    try:
        from src.agents.stem.modules.domain_contracts import UNITS

        y = UNITS.convert(float(value), record["target_unit"], contract.target_unit)
    except STEMError:
        return None, "invalid_target_unit"
    if design != "stress" and not bool(contract.valid_output(np.array([y]))[0]):
        return None, "non_physical_target"
    event_time = record.get("event_time")
    if event_time is not None:
        from src.agents.stem.modules.domain_bundle import parse_timestamp

        try:
            event_time = parse_timestamp(event_time, "event_time").isoformat()
        except STEMError:
            return None, "invalid_event_time"
    return Row(record["sample_id"], record["group_id"], tuple(float(v) for v in x), float(y), design,
               record["source_kind"], str(record.get("family") or "unspecified")[:100], event_time,
               float(elapsed)), None


def resolve_duplicates(rows: Sequence[Row]) -> Tuple[List[Row], List[Dict[str, Any]]]:
    """Reject repeated IDs, repeated inputs and contradictory labels."""
    rejected: List[Dict[str, Any]] = []
    seen_ids: Dict[str, Row] = {}
    unique: List[Row] = []
    for row in rows:
        if row.sample_id in seen_ids:
            rejected.append({"sample_id": row.sample_id, "reason": "duplicate_sample_id"})
        else:
            seen_ids[row.sample_id] = row
            unique.append(row)
    by_input: Dict[str, List[Row]] = {}
    for row in unique:
        by_input.setdefault(feature_key(row.x), []).append(row)
    drop: Dict[str, str] = {}
    for group in by_input.values():
        if len(group) == 1:
            continue
        first = group[0]
        if any(not math.isclose(item.y, first.y, rel_tol=1e-9, abs_tol=1e-12) for item in group[1:]):
            drop.update({item.sample_id: "contradictory_target" for item in group})
        else:
            drop.update({item.sample_id: "duplicate_input" for item in group[1:]})
    rejected.extend({"sample_id": key, "reason": value} for key, value in sorted(drop.items()))
    return [row for row in unique if row.sample_id not in drop], rejected


def reference_spot_check(rows: Sequence[Row], contract: TargetContract, adapter: ReferenceAdapter, *,
                         fraction: float, rtol: float, seed: int, minimum: int = 0,
                         deadline: Optional[float] = None) -> Dict[str, Any]:
    """Recompute a seeded subset of labels; catches stale or approximate labels."""
    eligible = [row for row in rows if row.design != "stress"]
    count = min(len(eligible), max(minimum, int(math.ceil(fraction * len(eligible)))))
    picked = np.random.default_rng(seed).permutation(len(eligible))[:count]
    mismatched: List[str] = []
    for index in picked:
        check_deadline(deadline)
        row = eligible[int(index)]
        truth = adapter.run(contract.feature_mapping(np.array(row.x)))
        if not math.isclose(truth, row.y, rel_tol=rtol, abs_tol=1e-12):
            mismatched.append(row.sample_id)
    return {"checked": int(count), "mismatched": sorted(mismatched)[:100], "mismatch_count": len(mismatched),
            "rtol": rtol}


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
class _Union:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def _cells(contract: TargetContract, rows: Sequence[Row], resolution: float) -> List[Tuple[str, str]]:
    normalized = SupportRegion.normalize(contract, np.array([row.x for row in rows]))
    return [(",".join(str(v) for v in np.floor(z / resolution).astype(np.int64)),
             ",".join(str(v) for v in np.floor(z / resolution + 0.5).astype(np.int64))) for z in normalized]


def isolation_clusters(contract: TargetContract, rows: Sequence[Row], resolution: float) -> List[str]:
    """Merge rows sharing a declared group or lying in the same near-duplicate cell."""
    union = _Union(len(rows))
    seen: Dict[Tuple[str, str], int] = {}
    for index, (row, cells) in enumerate(zip(rows, _cells(contract, rows, resolution))):
        for key in (("group", row.group_id), ("cell", cells[0]), ("offset", cells[1])):
            if key in seen:
                union.join(index, seen[key])
            else:
                seen[key] = index
    names: Dict[int, str] = {}
    for index, row in enumerate(rows):
        root = union.find(index)
        names[root] = min(names.get(root, row.group_id), row.group_id)
    return [names[union.find(index)] for index in range(len(rows))]


def assign_splits(contract: TargetContract, rows: Sequence[Row], split: Mapping[str, Any], seed: int
                  ) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return ``sample_id -> partition`` and ``sample_id -> isolation cluster``.

    Boundary designs are deliberate, non-exchangeable cases and only train.
    Stress rows are held in their own partition and never calibrate.
    """
    fitted = [row for row in rows if row.design != "stress"]
    if not fitted:
        raise _error("No non-stress rows are available")
    clusters = isolation_clusters(contract, fitted, split["near_duplicate_resolution"])
    members: Dict[str, List[Row]] = {}
    for row, cluster in zip(fitted, clusters):
        members.setdefault(cluster, []).append(row)
    assignment: Dict[str, str] = {}
    free: List[str] = []
    for cluster, group in members.items():
        if any(row.design == "boundary" for row in group):
            assignment.update({row.sample_id: "train" for row in group})
        else:
            free.append(cluster)
    chronological = split["strategy"] == "chronological"
    if chronological:
        if any(row.event_time is None for cluster in free for row in members[cluster]):
            raise _error("Chronological splitting needs event_time on every non-stress row")
        free.sort(key=lambda c: (max(r.event_time for r in members[c]), c))
    else:
        free.sort(key=lambda c: digest_bytes(f"{seed}|{c}".encode()))
    total = sum(len(members[c]) for c in free)
    edges = np.cumsum([split["fractions"][name] for name in PARTITIONS]) * total
    position = 0
    for cluster in free:
        midpoint = position + len(members[cluster]) / 2.0
        partition = PARTITIONS[min(int(np.searchsorted(edges, midpoint, side="right")), len(PARTITIONS) - 1)]
        assignment.update({row.sample_id: partition for row in members[cluster]})
        position += len(members[cluster])
    if chronological:
        previous_end: Optional[str] = None
        for name in PARTITIONS:
            times = [row.event_time for cluster in free for row in members[cluster]
                     if assignment[row.sample_id] == name]
            if not times:
                continue
            if previous_end is not None and min(times) < previous_end:
                raise _error("Groups overlap in time across chronological partitions", partition=name)
            previous_end = max(times)
    cluster_of = {row.sample_id: cluster for row, cluster in zip(fitted, clusters)}
    for row in rows:
        if row.design == "stress":
            assignment[row.sample_id] = "stress"
            cluster_of[row.sample_id] = row.group_id
    return assignment, cluster_of


def verify_no_leakage(contract: TargetContract, rows: Sequence[Row], assignment: Mapping[str, str],
                      resolution: float) -> Dict[str, int]:
    """Raise if any ID, input, group or near-duplicate cell spans two partitions."""
    if set(assignment) != {row.sample_id for row in rows} or len(assignment) != len(rows):
        raise _error("Split assignment does not cover every sample exactly once")
    fitted = [row for row in rows if assignment[row.sample_id] != "stress"]
    stress = [row for row in rows if assignment[row.sample_id] == "stress"]
    if any(row.design == "stress" for row in fitted) or any(row.design != "stress" for row in stress):
        raise _error("Stress rows must stay in the stress partition only")
    owners: Dict[Tuple[str, str], str] = {}
    for row, cells in zip(fitted, _cells(contract, fitted, resolution)):
        partition = assignment[row.sample_id]
        if row.design == "boundary" and partition != "train":
            raise _error("Boundary designs may only train", sample_id=row.sample_id)
        for key in (("group", row.group_id), ("input", feature_key(row.x)), ("cell", cells[0]),
                    ("offset", cells[1])):
            if owners.setdefault(key, partition) != partition:
                raise _error("Leakage across partitions", kind=key[0], sample_id=row.sample_id)
    fitted_inputs = {feature_key(row.x) for row in fitted}
    if any(feature_key(row.x) in fitted_inputs for row in stress):
        raise _error("A stress input duplicates a fitted input")
    return {name: sum(assignment[row.sample_id] == name for row in rows) for name in ALL_PARTITIONS}


def _split_digest(rows: Iterable[Row], assignment: Mapping[str, str], partition: str) -> str:
    return digest_payload(sorted(f"{row.sample_id}|{feature_key(row.x)}|{row.y!r}"
                                 for row in rows if assignment[row.sample_id] == partition))


# ---------------------------------------------------------------------------
# Dataset build, publish and load
# ---------------------------------------------------------------------------
def _jsonl(records: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical_bytes(record) + b"\n" for record in records)


def prepare_dataset(plan: TargetPlan, settings: TrainingSettings, run_dir: Optional[Path], *, seed: int,
                    source: Optional[Path] = None, max_samples: Optional[int] = None, workers: int = 1,
                    deadline: Optional[float] = None) -> Dict[str, Any]:
    """Generate or ingest, validate, split and publish one immutable dataset.

    ``run_dir=None`` performs the same validation without writing anything.
    """
    contract = plan.contract
    adapter = check_contract_against_adapter(contract)
    budgets, ingestion, split = (settings.section(n) for n in ("budgets", "ingestion", "split"))
    limit = min(budgets["max_samples"], max_samples or budgets["max_samples"])
    rejections: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    if source is None:
        sampling = settings.section("sampling")
        interior = sampling["interior"]
        if max_samples is not None:
            interior = min(interior, max_samples - sampling["boundary"] - sampling["stress"])
        records, failures, generation = generate_records(
            plan, settings, seed=seed, interior=interior, workers=workers, deadline=deadline)
        numbered: List[Tuple[int, Any]] = list(enumerate(records, start=1))
        source_digest = None
    else:
        numbered = read_records(source, contract, max_bytes=budgets["max_input_bytes"], max_records=limit)
        source_digest = digest_bytes(Path(source).read_bytes())
        generation = None
    rows: List[Row] = []
    accepted: Dict[str, Mapping[str, Any]] = {}
    for line, record in numbered:
        row, reason = validate_record(record, contract)
        if row is None:
            sample = record.get("sample_id") if isinstance(record, Mapping) else None
            if reason == "reference_failed":
                failures.append(dict(record))
            else:
                rejections.append({"line": line, "sample_id": str(sample)[:300], "reason": reason})
        else:
            rows.append(row)
            accepted.setdefault(row.sample_id, record)
    rows, duplicate_rejections = resolve_duplicates(rows)
    rejections.extend(duplicate_rejections)
    # Stress rows that coincide with a fitted input carry no independent evidence.
    fitted_inputs = {feature_key(row.x) for row in rows if row.design != "stress"}
    rows = [row for row in rows if row.design != "stress" or feature_key(row.x) not in fitted_inputs]
    rejected_fraction = len(rejections) / max(len(numbered), 1)
    if source is not None and rejected_fraction > ingestion["max_rejected_fraction"]:
        reasons: Dict[str, int] = {}
        for item in rejections:
            reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
        raise _error("Rejected records exceed ingestion.max_rejected_fraction", rejected=len(rejections),
                     reasons=reasons)
    spot = reference_spot_check(rows, contract, adapter, fraction=ingestion["reference_check_fraction"],
                                rtol=ingestion["reference_check_rtol"], seed=seed,
                                minimum=settings.section("sampling")["repeat_checks"], deadline=deadline)
    if spot["mismatch_count"]:
        raise _error("Labels disagree with the reference implementation", mismatches=spot["mismatch_count"])
    assignment, _ = assign_splits(contract, rows, split, seed)
    counts = verify_no_leakage(contract, rows, assignment, split["near_duplicate_resolution"])
    if counts["train"] < 30 or counts["validation"] < 10 or counts["calibration"] < 1 or counts["test"] < 1:
        raise _error("Not enough independent groups for the four partitions", counts=counts)
    rows.sort(key=lambda row: row.sample_id)
    digests = {name: _split_digest(rows, assignment, name) for name in ALL_PARTITIONS}
    summary = {
        "schema": DATASET_SCHEMA, "target_id": contract.target_id, "contract": contract.to_dict(),
        "contract_digest": contract.digest, "config_digest": settings.target_digest(contract.target_id),
        "content_digest": digest_payload({"contract": contract.digest, "splits": digests}),
        "split": {**split, "seed": seed}, "split_digests": digests, "counts": counts,
        "source": {"mode": "generated" if source is None else "imported", "sha256": source_digest,
                   "kinds": sorted({row.source_kind for row in rows})},
        "generation": generation, "rejected_count": len(rejections), "failed_reference_count": len(failures),
        "failed_reference_rate": len(failures) / max(len(rows) + len(failures), 1),
        "reference_check": spot,
        "reference_total_elapsed_ms": float(sum(row.reference_elapsed_ms for row in rows)),
        "created_at": timestamp()}
    if run_dir is None:
        return summary
    kept = [accepted[row.sample_id] for row in rows]
    with staged_directory(run_dir) as stage:
        files = {
            "records.jsonl": write_bytes_atomic(stage / "records.jsonl", _jsonl(kept)),
            "failures.jsonl": write_bytes_atomic(stage / "failures.jsonl", _jsonl(failures)),
            "rejections.json": write_json(stage / "rejections.json", {"rejections": rejections}),
            "splits.json": write_json(stage / "splits.json", {"assignment": assignment})}
        summary["files"] = files
        write_json(stage / "manifest.json", summary)
    return summary


def load_dataset(location: Path | str, settings: TrainingSettings) -> Dataset:
    """Load a published dataset, re-verifying hashes, records and isolation."""
    path = Path(location).expanduser()
    directory = path.parent if path.name == "manifest.json" else path
    try:
        manifest = read_json(directory / "manifest.json")
        if manifest.get("schema") != DATASET_SCHEMA:
            raise _error("Unsupported dataset schema")
        contract = TargetContract.from_dict(manifest["contract"])
        check_contract_against_adapter(contract)
        plan = settings.plan(contract.target_id)
        if plan.contract.digest != contract.digest or manifest["contract_digest"] != contract.digest:
            raise _error("Dataset contract differs from the configured target; prepare a new dataset")
        blobs = {}
        for name, expected in manifest["files"].items():
            if name not in ("records.jsonl", "failures.jsonl", "rejections.json", "splits.json"):
                raise _error("Unexpected dataset file in manifest", file=str(name)[:100])
            data = read_bounded_bytes(directory / name, settings.section("budgets")["max_input_bytes"])
            if digest_bytes(data) != expected:
                raise _error("Dataset file checksum mismatch", file=name)
            blobs[name] = data
        assignment = parse_json_object(blobs["splits.json"])["assignment"]
        rows = []
        for line in blobs["records.jsonl"].split(b"\n"):
            if not line:
                continue
            row, reason = validate_record(parse_json_object(line), contract)
            if row is None:
                raise _error("A published record no longer validates", reason=reason)
            rows.append(row)
        resolution = manifest["split"]["near_duplicate_resolution"]
        verify_no_leakage(contract, rows, assignment, resolution)
        digests = {name: _split_digest(rows, assignment, name) for name in ALL_PARTITIONS}
        if digests != manifest["split_digests"] or manifest["content_digest"] != digest_payload(
                {"contract": contract.digest, "splits": digests}):
            raise _error("Split fingerprints do not match the records")
    except (STEMError, KeyError, TypeError, AttributeError) as exc:
        raise _error("Dataset is missing, malformed or incompatible", reason=str(exc)[:300]) from exc
    partitions: Dict[str, Matrix] = {}
    for name in ALL_PARTITIONS:
        chosen = tuple(row for row in rows if assignment[row.sample_id] == name)
        clusters = tuple(isolation_clusters(contract, chosen, resolution)) if chosen else ()
        partitions[name] = Matrix(
            np.array([row.x for row in chosen], dtype=float).reshape(len(chosen), len(contract.features)),
            np.array([row.y for row in chosen], dtype=float), chosen, clusters)
    return Dataset(contract, manifest, directory.resolve(), partitions)


__all__ = ["DATASET_SCHEMA", "SOURCE_KINDS", "DESIGNS", "REQUIRED_FIELDS", "OPTIONAL_FIELDS", "ALL_PARTITIONS",
           "Row", "Matrix", "Dataset", "check_deadline", "generate_records", "read_records", "validate_record",
           "resolve_duplicates", "reference_spot_check", "isolation_clusters", "assign_splits",
           "verify_no_leakage", "prepare_dataset", "load_dataset"]

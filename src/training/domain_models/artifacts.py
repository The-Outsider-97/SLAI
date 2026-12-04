"""Transactional, immutable artifacts for domain-model runs and candidate bundles.

Follows the staging discipline of ``src.tuning.tuning_artifacts``: write into a
private sibling directory, verify, then publish by one directory rename.  A
failed run leaves no published bundle and an existing one is never overwritten.
``atomic_write_json`` from the tuning helpers is not used for model payloads
because it bounds collection sizes and would truncate trees and split lists.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional

import numpy as np  # type: ignore

from src.agents.stem.modules.domain_bundle import (APPROVAL_SCHEMA, CANDIDATE_STATUS, PAIR_FILE, PAIR_FILES,
                                                   PAIR_SCHEMA, SURROGATE_FILE, SURROGATE_MANIFEST_FILE,
                                                   SURROGATE_MANIFEST_SCHEMA, UNCERTAINTY_FILE, LoadedPair,
                                                   approval_path, content_digest, load_pair, load_surrogate_bundle,
                                                   pair_directory, read_approval)
from src.agents.stem.modules.domain_contracts import (MANDATORY_REFERENCE_USES, canonical_bytes, digest_bytes,
                                                      digest_payload, get_reference_adapter, parse_json_object,
                                                      read_bounded_bytes, validate_identifier)
from src.agents.stem.modules.domain_surrogate import DomainSurrogate
from src.agents.stem.modules.domain_uncertainty import DomainUncertaintyModel

from ..utils.training_errors import DomainModelTrainingError, DomainPromotionError
from .settings import REPOSITORY_ROOT

BACKEND_VERSION = "slai-domain-gbt/1"
MAX_REPORT_BYTES = 64_000_000

LIMITATIONS = (
    "Predictions approximate the named reference implementation, not physical truth.",
    "Interval coverage is marginal under exchangeability; it is not conditional, per-case or drift-proof.",
    "Reference model-form, discretization and measurement uncertainty are not included.",
    "Integrity relies on a trusted artifact root; approval records are not cryptographically signed.",
)

_CODE_FILES = (
    "src/agents/stem/modules/domain_contracts.py", "src/agents/stem/modules/domain_surrogate.py",
    "src/agents/stem/modules/domain_uncertainty.py", "src/agents/stem/modules/domain_bundle.py",
    "src/agents/stem/modules/domain_runtime.py", "src/training/domain_models/settings.py",
    "src/training/domain_models/dataset.py", "src/training/domain_models/fit.py",
    "src/training/domain_models/evaluation.py", "src/training/domain_models/artifacts.py",
    "src/training/domain_models/trainer.py",
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def timestamp(value: Optional[datetime] = None) -> str:
    return (value or utc_now()).astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def write_bytes_atomic(path: Path, data: bytes) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return digest_bytes(data)


def write_json(path: Path, payload: Any) -> str:
    """Strict, canonical, LF-terminated JSON; returns the SHA-256 of the bytes."""
    return write_bytes_atomic(path, canonical_bytes(payload) + b"\n")


def read_json(path: Path, max_bytes: int = MAX_REPORT_BYTES) -> Dict[str, Any]:
    return parse_json_object(read_bounded_bytes(Path(path), max_bytes), source=Path(path).name)


@contextmanager
def staged_directory(target: Path) -> Iterator[Path]:
    """Yield a private staging directory published to ``target`` only on success."""
    target = Path(target).expanduser().resolve()
    if target.exists():
        raise DomainModelTrainingError("Output already exists; runs and bundles are immutable",
                                       code="domain_output_exists", context={"path": str(target)})
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".staging", dir=target.parent))
    try:
        yield stage
        if target.exists():
            raise DomainModelTrainingError("Output appeared during publication; nothing was overwritten",
                                           code="domain_output_exists", context={"path": str(target)})
        try:
            os.rename(stage, target)
        except OSError as exc:
            raise DomainModelTrainingError("Atomic publication failed", code="domain_publish_failed",
                                           context={"path": str(target)}, cause=exc) from exc
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def source_commit(root: Path = REPOSITORY_ROOT) -> Optional[str]:
    """Read HEAD from the git directory without spawning processes."""
    git = root / ".git"
    try:
        if git.is_file():
            git = (root / git.read_text(encoding="utf-8").split(":", 1)[1].strip()).resolve()
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head
        reference = head.split(":", 1)[1].strip()
        common = git
        if (git / "commondir").is_file():
            common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
        if (common / reference).is_file():
            return (common / reference).read_text(encoding="utf-8").strip()
        for line in (common / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + reference):
                return line.split(" ", 1)[0]
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    return None


def code_digest(root: Path = REPOSITORY_ROOT) -> str:
    """Digest of the pipeline sources (line endings normalized), commit-independent."""
    digest = hashlib.sha256()
    for relative in _CODE_FILES:
        path = root / relative
        content = path.read_bytes().replace(b"\r\n", b"\n") if path.is_file() else b""
        digest.update(relative.encode() + b"\0" + content + b"\0")
    return digest.hexdigest()


def backend_versions() -> Dict[str, str]:
    return {"backend": BACKEND_VERSION, "python": platform.python_version(), "numpy": np.__version__}


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
class Checkpoints:
    """Completed candidate fits of one run, each verified before reuse."""

    def __init__(self, directory: Optional[Path]) -> None:
        self.directory = None if directory is None else Path(directory)
        self.reused = 0

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if self.directory is None:
            return None
        path = self.directory / f"{digest_bytes(key.encode())[:32]}.json"
        if not path.is_file():
            return None
        record = read_json(path)
        if record.get("key") != key or record.get("digest") != digest_payload(record.get("value")):
            raise DomainModelTrainingError("Checkpoint is corrupt or belongs to another fit",
                                           code="domain_checkpoint_mismatch", context={"file": path.name})
        self.reused += 1
        return record["value"]

    def put(self, key: str, value: Mapping[str, Any]) -> None:
        if self.directory is not None:
            write_json(self.directory / f"{digest_bytes(key.encode())[:32]}.json",
                       {"key": key, "digest": digest_payload(value), "value": value})


# ---------------------------------------------------------------------------
# Candidate bundles
# ---------------------------------------------------------------------------
def export_surrogate_bundle(target: Path, surrogate: DomainSurrogate, provenance: Mapping[str, Any]) -> Path:
    contract = surrogate.contract
    with staged_directory(target) as stage:
        digest = write_json(stage / SURROGATE_FILE, surrogate.to_payload())
        write_json(stage / SURROGATE_MANIFEST_FILE, {
            "schema": SURROGATE_MANIFEST_SCHEMA, "target_id": contract.target_id,
            "release_status": CANDIDATE_STATUS, "contract_digest": contract.digest,
            "files": {SURROGATE_FILE: digest}, "provenance": dict(provenance)})
        load_surrogate_bundle(stage)
    return Path(target).expanduser().resolve()


def export_pair_bundle(target: Path, surrogate: DomainSurrogate, uncertainty: DomainUncertaintyModel,
                       provenance: Mapping[str, Any]) -> Path:
    contract = surrogate.contract
    if uncertainty.contract.digest != contract.digest:
        raise DomainModelTrainingError("DS and DUM contracts differ", code="domain_pair_mismatch")
    adapter = get_reference_adapter(contract.adapter_id)
    with staged_directory(target) as stage:
        files = {SURROGATE_FILE: write_json(stage / SURROGATE_FILE, surrogate.to_payload())}
        if uncertainty.surrogate_digest != files[SURROGATE_FILE]:
            raise DomainModelTrainingError("DUM was fitted against a different surrogate",
                                           code="domain_pair_mismatch")
        files[UNCERTAINTY_FILE] = write_json(stage / UNCERTAINTY_FILE, uncertainty.to_payload())
        identity = content_digest(contract.digest, files)
        created = utc_now()
        write_json(stage / PAIR_FILE, {
            "schema": PAIR_SCHEMA, "target_id": contract.target_id,
            "version": f"v{created.strftime('%Y%m%dt%H%M%Sz')}-{identity[:12]}",
            "release_status": CANDIDATE_STATUS, "contract_digest": contract.digest,
            "adapter_id": contract.adapter_id, "reference_version": contract.reference_version,
            "reference_cost_class": adapter.cost_class, "files": files, "content_digest": identity,
            "provenance": {**dict(provenance), "created_at": timestamp(created)},
            "supported_uses": list(contract.eligible_uses),
            "mandatory_reference_uses": sorted(set(contract.mandatory_reference_uses) | MANDATORY_REFERENCE_USES),
            "tolerance": {"absolute": contract.tolerance_absolute, "relative": contract.tolerance_relative,
                          "relative_floor": contract.relative_floor, "unit": contract.target_unit},
            "ood_policy": {"bounds": "reject", "constraints": "reject",
                           "support": "nearest_neighbour_distance", "threshold": surrogate.support.threshold},
            "calibration": {"alpha": uncertainty.alpha, "active_method": uncertainty.active_method,
                            "coverage_basis": uncertainty.coverage_basis,
                            "split_digest": uncertainty.calibration_split_digest,
                            "records": uncertainty.calibration},
            "limitations": list(LIMITATIONS)})
        load_pair(stage)
    return Path(target).expanduser().resolve()


# ---------------------------------------------------------------------------
# Promotion and rollback
# ---------------------------------------------------------------------------
def publish_approved_pair(pair: LoadedPair, artifact_root: Path, *, approver: str, valid_days: int,
                          evaluation_report: Mapping[str, Any], benchmark_report: Mapping[str, Any],
                          max_versions: int) -> Path:
    """Copy a pair that already passed every gate and record the approval.

    Gate checks belong to the caller (``trainer.promote``), which recomputes
    them rather than trusting report files.
    """
    if not approver.strip() or not 1 <= valid_days <= 3650:
        raise DomainPromotionError("An approver and a validity of 1-3650 days are required")
    root = Path(artifact_root).expanduser().resolve()
    target = pair_directory(root, pair.contract.target_id, pair.version)
    record = approval_path(root, pair.contract.target_id, pair.version)
    if record.exists():
        raise DomainPromotionError("This version already has an approval record")
    existing = [item for item in target.parent.glob("*") if item.is_dir() and not item.name.startswith(".")]
    if len(existing) >= max_versions:
        raise DomainPromotionError("Retention limit reached; archive an old version explicitly",
                                   context={"max_versions_per_target": max_versions})
    with staged_directory(target) as stage:
        for name in PAIR_FILES:
            shutil.copyfile(pair.directory / name, stage / name)
        if load_pair(stage).pair_digest != pair.pair_digest:
            raise DomainPromotionError("Bundle changed while it was being promoted")
    evidence = {
        "evaluation_sha256": write_json(target.parent / f"{pair.version}.evaluation.json", evaluation_report),
        "benchmark_sha256": write_json(target.parent / f"{pair.version}.benchmark.json", benchmark_report)}
    now = utc_now()
    # The approval is written last: without it the copied pair is never loaded.
    write_json(record, {
        "schema": APPROVAL_SCHEMA, "target_id": pair.contract.target_id, "version": pair.version,
        "pair_digest": pair.pair_digest, "approved_by": approver.strip(), "approved_at": timestamp(now),
        "expires_at": timestamp(now + timedelta(days=valid_days)), "revoked": False,
        "revocation_reason": None, "evidence": evidence,
        "permitted_uses": list(pair.contract.eligible_uses)})
    return record


def revoke_pair(artifact_root: Path, target_id: str, version: str, reason: str) -> Path:
    validate_identifier(target_id, "target_id")
    validate_identifier(version, "version")
    if not reason.strip():
        raise DomainPromotionError("A revocation reason is required")
    path = approval_path(Path(artifact_root).expanduser(), target_id, version)
    record = read_approval(path)
    record.update(revoked=True, revocation_reason=reason.strip()[:500])
    write_json(path, record)
    return path


def dumps_pretty(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)


__all__ = ["BACKEND_VERSION", "LIMITATIONS", "utc_now", "timestamp", "write_bytes_atomic", "write_json",
           "read_json", "staged_directory", "source_commit", "code_digest", "backend_versions", "Checkpoints",
           "export_surrogate_bundle", "export_pair_bundle", "publish_approved_pair", "revoke_pair",
           "dumps_pretty"]

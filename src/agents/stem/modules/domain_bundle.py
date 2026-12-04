"""Strict loading and approval checks for domain-model bundles.

A pair bundle is one immutable directory holding exactly ``surrogate.json``,
``uncertainty.json`` and ``pair.json``.  Keeping the three together means a DS
can never be replaced without its DUM.  A surrogate-only candidate holds
``surrogate.json`` and ``surrogate_manifest.json`` and is never loadable at
runtime.

Checksums establish integrity only relative to a trusted manifest.  Trust comes
from the approval record, a sidecar written by the explicit promotion command in
the operator-controlled artifact root; a bundle cannot approve itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from ..utils.stem_errors import STEMModelArtifactError, STEMSurrogateError
from .domain_contracts import (TargetContract, check_contract_against_adapter, digest_bytes, parse_json_object,
                               read_bounded_bytes, require_keys, validate_identifier)
from .domain_surrogate import DomainSurrogate
from .domain_uncertainty import DomainUncertaintyModel

PAIR_SCHEMA = "slai.domain.pair/1"
SURROGATE_MANIFEST_SCHEMA = "slai.domain.surrogate_manifest/1"
APPROVAL_SCHEMA = "slai.domain.approval/1"
CANDIDATE_STATUS = "candidate_experimental"

SURROGATE_FILE = "surrogate.json"
UNCERTAINTY_FILE = "uncertainty.json"
PAIR_FILE = "pair.json"
SURROGATE_MANIFEST_FILE = "surrogate_manifest.json"
PAIR_FILES = (SURROGATE_FILE, UNCERTAINTY_FILE, PAIR_FILE)

MAX_MODEL_BYTES = 16_000_000
MAX_MANIFEST_BYTES = 512_000

PAIR_KEYS = ("schema", "target_id", "version", "release_status", "contract_digest", "adapter_id",
             "reference_version", "reference_cost_class", "files", "content_digest", "provenance",
             "supported_uses", "mandatory_reference_uses", "tolerance", "ood_policy", "calibration",
             "limitations")

_Error = STEMModelArtifactError


def content_digest(contract_digest: str, files: Mapping[str, str]) -> str:
    """Identity of the model content, independent of timestamps and versions."""
    joined = contract_digest + "".join(f"|{name}:{files[name]}" for name in sorted(files))
    return digest_bytes(joined.encode("ascii"))


@dataclass(frozen=True)
class LoadedSurrogate:
    surrogate: DomainSurrogate
    surrogate_digest: str
    manifest: Mapping[str, Any]
    directory: Path


@dataclass(frozen=True)
class LoadedPair:
    surrogate: DomainSurrogate
    uncertainty: DomainUncertaintyModel
    manifest: Mapping[str, Any]
    pair_digest: str
    surrogate_digest: str
    directory: Path

    @property
    def contract(self) -> TargetContract:
        return self.surrogate.contract

    @property
    def version(self) -> str:
        return str(self.manifest["version"])


def _directory(path: Path | str) -> Path:
    directory = Path(path)
    if directory.is_symlink() or not directory.is_dir():
        raise _Error("Model bundle directory is missing", context={"directory": directory.name})
    return directory


def _checked_bytes(directory: Path, name: str, expected: Any) -> bytes:
    data = read_bounded_bytes(directory / name, MAX_MODEL_BYTES)
    if digest_bytes(data) != expected:
        raise _Error("Artifact checksum mismatch", context={"file": name})
    return data


def _verify_reference(contract: TargetContract) -> None:
    try:
        check_contract_against_adapter(contract)
    except STEMSurrogateError as exc:
        raise _Error("Bundle is incompatible with the live reference implementation",
                     context={"target_id": contract.target_id}, cause=exc) from exc


def load_surrogate_bundle(directory: Path | str, *, verify_reference: bool = True) -> LoadedSurrogate:
    root = _directory(directory)
    manifest = parse_json_object(read_bounded_bytes(root / SURROGATE_MANIFEST_FILE, MAX_MANIFEST_BYTES),
                                 source=SURROGATE_MANIFEST_FILE)
    if manifest.get("schema") != SURROGATE_MANIFEST_SCHEMA:
        raise _Error("Unsupported surrogate manifest schema")
    files = require_keys(manifest.get("files"), (SURROGATE_FILE,), "files", error_cls=_Error)
    data = _checked_bytes(root, SURROGATE_FILE, files[SURROGATE_FILE])
    surrogate = DomainSurrogate.from_payload(parse_json_object(data, source=SURROGATE_FILE))
    if manifest.get("contract_digest") != surrogate.contract.digest \
            or manifest.get("target_id") != surrogate.contract.target_id:
        raise _Error("Surrogate manifest does not describe its model")
    if verify_reference:
        _verify_reference(surrogate.contract)
    return LoadedSurrogate(surrogate, files[SURROGATE_FILE], manifest, root)


def load_pair(directory: Path | str, *, verify_reference: bool = True) -> LoadedPair:
    root = _directory(directory)
    raw_manifest = read_bounded_bytes(root / PAIR_FILE, MAX_MANIFEST_BYTES)
    manifest = parse_json_object(raw_manifest, source=PAIR_FILE)
    require_keys(manifest, PAIR_KEYS, "pair manifest", error_cls=_Error)
    if manifest["schema"] != PAIR_SCHEMA:
        raise _Error("Unsupported pair manifest schema")
    validate_identifier(manifest["target_id"], "target_id")
    validate_identifier(manifest["version"], "version")
    files = require_keys(manifest["files"], (SURROGATE_FILE, UNCERTAINTY_FILE), "files", error_cls=_Error)
    surrogate_bytes = _checked_bytes(root, SURROGATE_FILE, files[SURROGATE_FILE])
    uncertainty_bytes = _checked_bytes(root, UNCERTAINTY_FILE, files[UNCERTAINTY_FILE])
    surrogate = DomainSurrogate.from_payload(parse_json_object(surrogate_bytes, source=SURROGATE_FILE))
    uncertainty = DomainUncertaintyModel.from_payload(
        parse_json_object(uncertainty_bytes, source=UNCERTAINTY_FILE), surrogate, files[SURROGATE_FILE])
    contract = surrogate.contract
    if (manifest["contract_digest"] != contract.digest or manifest["target_id"] != contract.target_id
            or manifest["adapter_id"] != contract.adapter_id
            or manifest["reference_version"] != contract.reference_version
            or manifest["content_digest"] != content_digest(contract.digest, files)):
        raise _Error("Pair manifest does not describe its models")
    if verify_reference:
        _verify_reference(contract)
    return LoadedPair(surrogate, uncertainty, manifest, digest_bytes(raw_manifest), files[SURROGATE_FILE], root)


# ---------------------------------------------------------------------------
# Approval sidecar
# ---------------------------------------------------------------------------
APPROVAL_KEYS = ("schema", "target_id", "version", "pair_digest", "approved_by", "approved_at",
                 "expires_at", "revoked", "revocation_reason", "evidence", "permitted_uses")


def parse_timestamp(value: Any, name: str) -> datetime:
    if not isinstance(value, str):
        raise _Error(f"{name} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise _Error(f"{name} is not a valid timestamp", cause=exc) from exc
    if parsed.tzinfo is None:
        raise _Error(f"{name} must carry a time zone")
    return parsed.astimezone(timezone.utc)


def approval_path(artifact_root: Path | str, target_id: str, version: str) -> Path:
    return Path(artifact_root) / validate_identifier(target_id, "target_id") / (
        validate_identifier(version, "version") + ".approval.json")


def pair_directory(artifact_root: Path | str, target_id: str, version: str) -> Path:
    return Path(artifact_root) / validate_identifier(target_id, "target_id") / validate_identifier(version, "version")


def read_approval(path: Path | str) -> Dict[str, Any]:
    record = parse_json_object(read_bounded_bytes(Path(path), MAX_MANIFEST_BYTES), source="approval")
    require_keys(record, APPROVAL_KEYS, "approval", error_cls=_Error)
    if record["schema"] != APPROVAL_SCHEMA or not isinstance(record["revoked"], bool) \
            or not isinstance(record["approved_by"], str) or not record["approved_by"].strip() \
            or not isinstance(record["permitted_uses"], list):
        raise _Error("Invalid approval record")
    parse_timestamp(record["approved_at"], "approved_at")
    parse_timestamp(record["expires_at"], "expires_at")
    return record


def approval_problem(record: Mapping[str, Any], pair: LoadedPair, now: datetime) -> Optional[str]:
    """Return a stable reason code, or ``None`` when the approval is current."""
    if (record["pair_digest"] != pair.pair_digest or record["target_id"] != pair.contract.target_id
            or record["version"] != pair.version):
        return "approval_mismatch"
    if record["revoked"]:
        return "pair_revoked"
    if now >= parse_timestamp(record["expires_at"], "expires_at"):
        return "approval_expired"
    if now < parse_timestamp(record["approved_at"], "approved_at"):
        return "approval_not_yet_valid"
    return None


__all__ = [
    "PAIR_SCHEMA", "SURROGATE_MANIFEST_SCHEMA", "APPROVAL_SCHEMA", "CANDIDATE_STATUS", "SURROGATE_FILE",
    "UNCERTAINTY_FILE", "PAIR_FILE", "SURROGATE_MANIFEST_FILE", "PAIR_FILES", "PAIR_KEYS", "APPROVAL_KEYS",
    "MAX_MODEL_BYTES", "MAX_MANIFEST_BYTES", "LoadedPair", "LoadedSurrogate", "content_digest", "load_pair",
    "load_surrogate_bundle", "parse_timestamp", "approval_path", "pair_directory", "read_approval",
    "approval_problem",
]

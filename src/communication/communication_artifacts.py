"""Versioned authorized artifact references carried inside protected SLDC records.

This is metadata, never an access grant or alternate ledger. The existing
communication service remains authoritative for protection, authorization,
delivery, retention and auditing.
"""
from __future__ import annotations

import re

from .communication_types import CLASSIFICATIONS, identifier

SCHEMA = "slai.communication.artifact-reference.v1"
FORMATS = frozenset({"spt", "sldc", "sdrw", "sgeo"})
SPT_SCOPES = frozenset({"read", "edit", "comment", "present", "export", "share"})
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def artifact_reference(*, artifact_id, format_name, format_version, revision, digest,
                       retrieval_ref, classification, audience, purpose, scopes=("read",)):
    value = {"schema": SCHEMA, "artifact_id": artifact_id, "format": format_name,
             "format_version": format_version, "revision": revision, "digest": digest,
             "retrieval_ref": retrieval_ref, "classification": classification,
             "audience": list(audience), "purpose": purpose, "scopes": list(scopes)}
    return validate_artifact_reference(value)


def validate_artifact_reference(value):
    required = {"schema", "artifact_id", "format", "format_version", "revision", "digest",
                "retrieval_ref", "classification", "audience", "purpose", "scopes"}
    if not isinstance(value, dict) or set(value) != required or value["schema"] != SCHEMA:
        raise ValueError("unsupported artifact reference schema")
    identifier(value["artifact_id"]); identifier(value["retrieval_ref"]); identifier(value["purpose"])
    if value["format"] not in FORMATS or not isinstance(value["format_version"], str):
        raise ValueError("unsupported artifact format")
    if type(value["revision"]) is not int or value["revision"] < 1:
        raise ValueError("artifact revision must be positive")
    if not isinstance(value["digest"], str) or not _DIGEST.fullmatch(value["digest"]):
        raise ValueError("artifact digest must be lowercase SHA-256")
    if value["classification"] not in CLASSIFICATIONS:
        raise ValueError("unsupported artifact classification")
    if not isinstance(value["audience"], list) or not value["audience"]:
        raise ValueError("artifact audience is required")
    for member in value["audience"]: identifier(member)
    if len(set(value["audience"])) != len(value["audience"]): raise ValueError("duplicate artifact audience")
    if not isinstance(value["scopes"], list) or not value["scopes"] or set(value["scopes"]) - SPT_SCOPES:
        raise ValueError("invalid artifact scopes")
    if len(set(value["scopes"])) != len(value["scopes"]): raise ValueError("duplicate artifact scope")
    return {**value, "audience": list(value["audience"]), "scopes": list(value["scopes"])}

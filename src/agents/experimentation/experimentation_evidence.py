"""Run and report manifests, integrity verification and optional provenance recording.

A **run manifest** binds everything needed to audit or reproduce one run: protocol digest, assignment algorithm,
seed and digest, observation data digest, code/data/model/config versions, runner identity, resource usage, stop
reason, deviations and (bounded, hash-only) artifact references.  A **report manifest** binds an analysis report to the
run manifests and protocol it came from.  Manifests carry digests and counts, never observations or secrets.

Provenance is recorded through an optional port (the existing ProvenanceAgent ``record_event``); there is no second
ledger here.  When ``evidence.require_provenance`` is true and no port is bound, completion fails closed.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping, Sequence
from typing import Any

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from .experimentation_protocol import ParsedProtocol
from .experimentation_session import Run
from .modules.randomization import Randomizer
from .experimentation_types import ExperimentationSettings
from .utils.experimentation_errors import EvidenceIntegrityError, ExperimentationDependencyError, ExperimentationValidationError
from .utils.experimentation_helpers import canonical_json, digest, environment_info, json_safe, text

logger = get_logger("Experimentation Evidence")
printer = PrettyPrinter()

MANIFEST_SCHEMA = "slai.experimentation.run_manifest.v1"
REPORT_SCHEMA = "slai.experimentation.report_manifest.v1"


class EvidenceManager:
    def __init__(self, settings: ExperimentationSettings, provenance: Any = None) -> None:
        self._s = settings
        if provenance is not None and not callable(getattr(provenance, "record_event", None)):
            raise ExperimentationDependencyError("Provenance binding lacks record_event()")
        self._provenance = provenance

    @property
    def provenance_bound(self) -> bool:
        return self._provenance is not None

    # ------------------------------------------------------------------ manifests
    def artifact_refs(self, raw: Any) -> list[dict[str, str]]:
        """Bounded hash-only references (e.g. log files, model checkpoints); contents are never embedded."""
        if raw in (None, []):
            return []
        if not isinstance(raw, (list, tuple)) or len(raw) > self._s.protocol.max_artifacts:
            raise ExperimentationValidationError("Too many artifact references", context={"maximum": self._s.protocol.max_artifacts})
        out = []
        for item in raw:
            if not isinstance(item, Mapping) or set(item) - {"name", "sha256", "kind"}:
                raise ExperimentationValidationError("Artifact reference must contain only name, sha256 and kind")
            sha = text(item.get("sha256"), "artifact.sha256", 64)
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ExperimentationValidationError("Artifact sha256 must be 64 lowercase hex characters")
            out.append({"name": text(item.get("name"), "artifact.name", 128), "sha256": sha, "kind": text(item.get("kind", "file"), "artifact.kind", 32)})
        return out

    def run_manifest(self, *, experiment_id: str, run: Run, protocol: ParsedProtocol, deviations: Sequence[Mapping[str, Any]] = (), artifacts: Sequence[Mapping[str, str]] = (),
                     now: float) -> dict[str, Any]:
        if run.data_digest is None:
            raise EvidenceIntegrityError("A run must be sealed before a manifest can be produced")
        env = protocol.environment
        body = {
            "schema": MANIFEST_SCHEMA, "experiment_id": experiment_id, "run_id": run.run_id, "run_kind": run.kind, "parent_run_id": run.parent_run_id,
            "protocol_digest": protocol.digest, "settings_revision": self._s.revision, "evidence_kind": run.evidence_kind,
            "assignment": {"algorithm": run.assignment_record.get("algorithm"), "implementation": run.assignment_record.get("implementation"),
                           "seed": run.seed, "digest": run.assignment_record.get("assignment_digest"), "counts": run.assignment_record.get("counts")},
            "data_digest": run.data_digest, "n_units": len(run.units), "n_rows": len(run.rows), "unit_ids_digest": digest(list(run.unit_ids)),
            "environment": {**env.to_dict(), "platform": environment_info()}, "usage": dict(run.usage), "stop_reason": run.stop_reason, "status": run.status.value,
            "deviations": [dict(d) for d in deviations], "artifacts": list(artifacts), "created_at": now,
        }
        body = json_safe(body)
        return {**body, "manifest_digest": digest(body)}

    def verify_run(self, manifest: Mapping[str, Any], run: Run, protocol: ParsedProtocol) -> list[str]:
        """Return a list of integrity problems (empty when the manifest, run and protocol agree)."""
        problems: list[str] = []
        body = {k: v for k, v in manifest.items() if k != "manifest_digest"}
        if digest(body) != manifest.get("manifest_digest"):
            problems.append("manifest digest does not match its content")
        if manifest.get("protocol_digest") != protocol.digest:
            problems.append("manifest protocol digest differs from the protocol being analysed")
        if manifest.get("run_id") != run.run_id:
            problems.append("manifest belongs to a different run")
        probe = Run(run_id=run.run_id, kind=run.kind, protocol_digest=run.protocol_digest, evidence_kind=run.evidence_kind, seed=run.seed, parent_run_id=run.parent_run_id,
                    units=run.units, assignments=run.assignments, assignment_record=run.assignment_record, now=run.created_at)
        probe.rows = run.rows
        if probe.seal() != manifest.get("data_digest"):
            problems.append("observation data does not match the sealed data digest")
        if digest(list(run.unit_ids)) != manifest.get("unit_ids_digest"):
            problems.append("unit identifier set differs from the manifest")
        # The stored assignment rows must hash to the digest that was sealed with the run (a swapped arm changes it).
        sealed = (manifest.get("assignment") or {}).get("digest")
        stored = Randomizer.assignment_digest(run.assignments, str(run.assignment_record.get("algorithm")), int(run.seed))
        if stored != sealed or stored != run.assignment_record.get("assignment_digest"):
            problems.append("stored assignments differ from the sealed assignment digest")
        return problems

    def report_manifest(self, *, experiment_id: str, report: Mapping[str, Any], protocol: ParsedProtocol, run_manifests: Sequence[Mapping[str, Any]], now: float) -> dict[str, Any]:
        size = len(canonical_json(report))
        if size > self._s.evidence.max_report_bytes:
            raise EvidenceIntegrityError("Report exceeds the configured size limit", context={"bytes": size})
        body = {"schema": REPORT_SCHEMA, "experiment_id": experiment_id, "protocol_digest": protocol.digest, "report_digest": digest(report),
                "decision": report.get("decision"), "mode": report.get("mode"), "evidence_kind": report.get("evidence_kind"),
                "run_manifest_digests": [m["manifest_digest"] for m in run_manifests], "created_at": now}
        return {**body, "manifest_digest": digest(body)}

    # ------------------------------------------------------------------ provenance
    def record(self, manifest: Mapping[str, Any], *, label: str, kind: str, parents: Sequence[str] = ()) -> dict[str, Any]:
        """Register the manifest as an artifact in the existing provenance ledger. Never records observations."""
        if self._provenance is None:
            if self._s.evidence.require_provenance:
                raise ExperimentationDependencyError("Provenance is required by configuration but no provenance port is bound")
            return {"recorded": False, "reason": "no_provenance_port"}
        artifact_id = f"experimentation:{kind}:{manifest['manifest_digest'][:32]}"
        try:
            self._provenance.record_event({"event_type": "artifact", "payload": {
                "artifact_id": artifact_id, "artifact_type": f"experimentation_{kind}", "label": label[:120], "digest": manifest["manifest_digest"],
                "metadata": {"experiment_id": manifest.get("experiment_id"), "protocol_digest": manifest.get("protocol_digest"), "parents": list(parents)[:16]}}})
        except Exception as exc:
            if self._s.evidence.require_provenance:
                raise ExperimentationDependencyError("Provenance could not be recorded", cause=exc) from exc
            logger.warning("Provenance recording failed | type=%s", type(exc).__name__)
            return {"recorded": False, "reason": "provenance_error"}
        return {"recorded": True, "artifact_id": artifact_id}

    # ------------------------------------------------------------------ reproducibility package
    def reproduction_package(self, experiment_id: str, protocol: ParsedProtocol, manifests: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return json_safe({
            "experiment_id": experiment_id, "protocol": protocol.canonical, "protocol_digest": protocol.digest, "settings_revision": self._s.revision,
            "platform": environment_info(), "runs": [{"run_id": m["run_id"], "seed": m["assignment"]["seed"], "assignment_digest": m["assignment"]["digest"],
                                                      "data_digest": m["data_digest"], "manifest_digest": m["manifest_digest"]} for m in manifests],
            "how_to_reproduce": ["Re-register the protocol (digest must match).", "Re-run randomization with the recorded seed and algorithm and compare the assignment digest.",
                                 "Re-analyse the sealed observations; statistics must agree within evidence.numeric_tolerance."],
        })


__all__ = ["EvidenceManager", "MANIFEST_SCHEMA", "REPORT_SCHEMA"]

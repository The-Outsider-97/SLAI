"""Narrow adapters to existing SLAI services: source retrieval through Knowledge and records in Provenance."""
from __future__ import annotations

__version__ = "2.5.0"

import json

from collections.abc import Mapping
from typing import Any, Protocol

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from .legal_types import Authority, LegalSettings
from .utils.legal_errors import LegalDependencyError, LegalError

logger = get_logger("Legal Integrations")
printer = PrettyPrinter()


class SourcePort(Protocol):
    def find(self, query: str, jurisdiction: str, limit: int) -> list[Mapping[str, Any]]: ...


class KnowledgeSourcePort:
    """Legal sources from the Knowledge agent's public index.

    A document counts as a legal source only when its metadata holds ``legal_authority``: the description that
    ``Authority`` needs, without texts.  The provisions are cut from the indexed document itself by the offsets stated there,
    so a description cannot put words into a source.
    """

    def __init__(self, knowledge: Any) -> None:
        if not callable(getattr(knowledge, "retrieve", None)):
            raise LegalDependencyError("Knowledge binding lacks retrieve()")
        self._knowledge = knowledge

    def find(self, query: str, jurisdiction: str, limit: int) -> list[Mapping[str, Any]]:
        out = []
        for _, doc in self._knowledge.retrieve(query, k=limit):
            described = (doc.get("metadata") or {}).get("legal_authority")
            if isinstance(described, str):
                try:
                    described = json.loads(described)
                except ValueError:
                    described = None
            if not isinstance(described, Mapping) or described.get("jurisdiction") != jurisdiction:
                continue
            text = str(doc.get("text", ""))
            version = dict(described.get("version") or {})
            spans = version.pop("provision_offsets", None)
            if not isinstance(spans, Mapping):
                continue
            try:
                version.update(text=text, provisions={k: text[int(a):int(b)] for k, (a, b) in spans.items()})
            except (TypeError, ValueError):
                logger.warning("A legal source has unusable offsets and was left out")
                continue
            out.append({**{k: v for k, v in described.items() if k != "version"}, "versions": [version]})
        return out


def retrieved(port: SourcePort, query: str, jurisdiction: str, settings: LegalSettings, known: set[str]) -> tuple[list[Authority], int]:
    """Parsed sources and how many were unusable. A source that was supplied directly is never replaced."""
    rows, rejected = [], 0
    try:
        found = port.find(query, jurisdiction, settings.limits.max_authorities)
    except Exception as exc:
        raise LegalDependencyError("Source retrieval failed", cause=exc) from exc
    for raw in found:
        try:
            authority = Authority.from_mapping(raw, settings.limits.max_document_chars)
        except LegalError:
            rejected += 1
            continue
        if authority.authority_id not in known:
            known.add(authority.authority_id)
            rows.append(authority)
    return rows, rejected


def record_assessment(provenance: Any, assessment_id: str, digest: str, sources: list[Mapping[str, Any]], settings_revision: str) -> dict[str, Any]:
    """Register digest and source digests with Provenance; never facts, parties or text."""
    if provenance is None:
        return {"recorded": False, "reason": "no provenance service is bound"}
    try:
        provenance.record_event({"event_type": "artifact", "payload": {
            "artifact_id": f"legal:assessment:{assessment_id}", "artifact_type": "legal_assessment", "label": "Advisory legal assessment", "digest": digest,
            "metadata": {"settings_revision": settings_revision, "source_digests": {s["authority_id"]: s["versions"] for s in sources}}}})
    except Exception as exc:
        logger.warning("Provenance recording failed | type=%s", type(exc).__name__)
        return {"recorded": False, "reason": "the provenance service refused the record"}
    return {"recorded": True, "artifact_id": f"legal:assessment:{assessment_id}"}


__all__ = ["KnowledgeSourcePort", "SourcePort", "record_assessment", "retrieved"]

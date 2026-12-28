"""Deterministic exports of one draft or baseline.

* ``contract``: versioned JSON with the content, its digest and its approval state.
* ``markdown``: the same content for reading.
* ``tasks``: one payload per requirement in dependency order, validated by Collaborative's ``TaskContract``.
* ``formal``: bounded criteria as declarative property candidates that load into Verification's ``FormalSpecification``.

The same content and settings always give the same bytes: an export holds no timestamps of its own.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Mapping, Sequence
from typing import Any

from .modules.acceptance_criteria import CriteriaBuilder
from .specification_types import BINDING_KINDS, Content, Criterion, Requirement, SpecificationSettings
from .utils.specification_errors import SpecificationLimitError, SpecificationStateError
from .utils.specification_helpers import canonical_json, digest

CONTRACT_SCHEMA = "slai.specification.v1"
FORMATS = ("contract", "markdown", "tasks", "formal")
TASK_TYPE = "implement_requirement"


class Exporter:
    def __init__(self, settings: SpecificationSettings, criteria: CriteriaBuilder) -> None:
        self._s, self._criteria = settings, criteria

    def export(self, form: str, content: Content, meta: Mapping[str, Any]) -> dict[str, Any]:
        """``meta`` names specification, project, baseline (``None`` for a draft) and status."""
        body: Any = getattr(self, f"_{form}")(content, meta)
        size = len(body.encode("utf-8")) if isinstance(body, str) else len(canonical_json(body))
        if size > self._s.limits.max_export_bytes:
            raise SpecificationLimitError("The export exceeds its size limit", context={"bytes": size})
        return {"format": form, "schema": CONTRACT_SCHEMA, "content_digest": content.digest, "export_digest": digest(body), "body": body}

    @staticmethod
    def _contract(content: Content, meta: Mapping[str, Any]) -> dict[str, Any]:
        return {"schema": CONTRACT_SCHEMA, **meta, "content_digest": content.digest, "content": content.to_dict()}

    # ------------------------------------------------------------------ tasks
    def _tasks(self, content: Content, meta: Mapping[str, Any]) -> dict[str, Any]:
        if meta["status"] != "approved":
            raise SpecificationStateError("Only an approved baseline can be handed to Planning or Collaborative")
        contract = task_contract()
        criteria: dict[str, list[Criterion]] = {}
        for c in content.criteria:
            criteria.setdefault(c.requirement_id, []).append(c)
        tasks = []
        for req in ordered(content.requirements):
            payload = {"specification_id": meta["spec_id"], "baseline": meta["baseline"], "content_digest": content.digest, "requirement_id": req.id, "statement": req.statement,
                       "category": req.category, "priority": req.priority or "unset", "depends_on": sorted(d for d in req.depends_on), "acceptance_criteria": [c.text for c in criteria.get(req.id, [])],
                       "open_questions": sorted({u for c in criteria.get(req.id, []) for u in c.unresolved})}
            contract.validate_or_raise(dict(payload))
            tasks.append({"task_type": TASK_TYPE, "payload": payload})
        return {"specification_id": meta["spec_id"], "baseline": meta["baseline"], "tasks": tasks}

    # ------------------------------------------------------------------ formal
    def _formal(self, content: Content, meta: Mapping[str, Any]) -> dict[str, Any]:
        active = {r.id for r in content.requirements if r.info_status != "rejected"}
        properties, skipped = self._criteria.formal_properties(c for c in content.criteria if c.requirement_id in active)
        return {"specification_id": meta["spec_id"], "baseline": meta["baseline"], "content_digest": content.digest, "properties": properties, "not_formalised": skipped}

    # ------------------------------------------------------------------ markdown
    @staticmethod
    def _markdown(content: Content, meta: Mapping[str, Any]) -> str:
        label = f"baseline {meta['baseline']} (approved)" if meta["baseline"] else "draft, not approved"
        out = [f"# {_md(content.title)}", "", f"Specification `{meta['spec_id']}`, project `{meta['project_id']}`, {label}.", "", f"Content SHA-256: `{content.digest}`", ""]
        if content.goals:
            out += ["## Goals", ""]
            for g in content.goals:
                split = f" ({g.refinement.upper()} of {', '.join(g.children)})" if g.refinement else ""
                out.append(f"- **{g.id}** {_md(g.statement)}{split}")
            out.append("")
        criteria: dict[str, list[Criterion]] = {}
        for c in content.criteria:
            criteria.setdefault(c.requirement_id, []).append(c)
        for heading, chosen in (("Requirements", [r for r in content.requirements if r.kind in BINDING_KINDS]), ("Other statements", [r for r in content.requirements if r.kind not in BINDING_KINDS])):
            if chosen:
                out += [f"## {heading}", ""]
            for r in chosen:
                out += [f"### {r.id}", "", _md(r.statement), "", f"- Kind: {r.kind}; category: {r.category}; information: {r.info_status}; priority: {r.priority or 'not set'}"]
                for s in r.sources:
                    place = f"characters {s.start} to {s.end}" if s.start is not None else s.location
                    out.append(f"- Source: {_md(s.document_id)}, {place}" + (f", {_md(s.authority)}" if s.authority else ""))
                if r.depends_on:
                    out.append(f"- Depends on: {', '.join(r.depends_on)}")
                for c in criteria.get(r.id, []):
                    out.append(f"- Criterion {c.id} ({c.method}): {_md(c.text)}")
                    out += [f"  - Open: {_md(u)}" for u in c.unresolved]
                out.append("")
        if content.constraints:
            out += ["## Constraints", "", "| Id | Constraint | Kind |", "|---|---|---|"]
            sign = {"le": "<=", "ge": ">=", "lt": "<", "gt": ">", "eq": "="}
            for k in content.constraints:
                left = " + ".join(m if v == 1 else f"{v:g} * {m}" for m, v in k.terms)
                out.append(f"| {k.id} | {left} {sign[k.relation]} {k.value:g} {_md(k.unit or '')} | {'hard' if k.hard else 'soft'} |")
            out.append("")
        if content.documents:
            out += ["## Sources", ""] + [f"- **{d['document_id']}** {_md(d['title'])}, version {_md(d['version'])}, SHA-256 `{d['sha256']}`" for d in content.documents] + [""]
        return "\n".join(out)


def ordered(requirements: Sequence[Requirement]) -> list[Requirement]:
    """Binding requirements, prerequisites first and otherwise by id; members of a dependency cycle keep id order."""
    active = {r.id: r for r in requirements if r.kind in BINDING_KINDS and r.info_status != "rejected"}
    out: list[Requirement] = []
    waiting = sorted(active)
    placed: set[str] = set()
    while waiting:
        ready = [i for i in waiting if all(d in placed or d not in active for d in active[i].depends_on)]
        batch = ready or waiting[:1]
        out += [active[i] for i in batch]
        placed.update(batch)
        waiting = [i for i in waiting if i not in placed]
    return out


def task_contract() -> Any:
    """Collaborative's contract type for the ``tasks`` export; a host registers it with its ``TaskContractRegistry``."""
    from src.agents.collaborative.task_contracts import TaskContract

    return TaskContract(task_type=TASK_TYPE, required_fields=["specification_id", "baseline", "content_digest", "requirement_id", "statement", "depends_on", "acceptance_criteria"],
                        optional_fields=["category", "priority", "open_questions"], allow_unknown_fields=False, version=1, description="Implement one requirement of an approved baseline",
                        field_types={"specification_id": (str,), "baseline": (int,), "content_digest": (str,), "requirement_id": (str,), "statement": (str,), "depends_on": (list,),
                                     "acceptance_criteria": (list,), "category": (str,), "priority": (str,), "open_questions": (list,)})


def _md(text: str) -> str:
    """Source text inside Markdown: one line, no HTML and no table or code delimiters that change the document."""
    return re.sub(r"([|`<>\\])", r"\\\1", re.sub(r"\s+", " ", text).strip())


__all__ = ["CONTRACT_SCHEMA", "Exporter", "FORMATS", "TASK_TYPE", "ordered", "task_contract"]

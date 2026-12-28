"""Single entry point of the Specification subsystem: typed operations over dictionaries.

The engine loads and validates the subsystem's own configuration, composes the domain modules and serialises changes per
specification.  Every mutation works on a copy of the record, is stored, and only then becomes current, so a failure leaves
the previous state.  Trusted services come from ``bind_trusted_runtime``; a missing one is reported as unavailable.
"""
from __future__ import annotations

__version__ = "2.5.0"

import copy
import time

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from threading import RLock
from typing import Any, Optional, Protocol

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]
from src.agents.base.modules.trusted_scope import AccessResolver, ScopeResolver, TrustedScope

from .modules.acceptance_criteria import CriteriaBuilder
from .modules.goal_constraint_model import GoalConstraintModel
from .modules.requirements_elicitation import Elicitor
from .modules.requirements_quality import QualityChecker, blocking
from .specification_baseline import ApprovalPort, BaselineManager
from .specification_changes import ChangeManager
from .specification_export import FORMATS, Exporter
from .specification_memory import SpecificationMemory
from .specification_traceability import EvidencePort, Traceability
from .specification_types import Content, RuntimeLimits, SourceDocument, SpecificationSettings
from .utils.config_loader import load_global_config
from .utils.specification_errors import (SpecificationAuthorizationError, SpecificationDependencyError, SpecificationLimitError, SpecificationStateError,
                                         SpecificationValidationError)
from .utils.specification_helpers import check, digest

logger = get_logger("Specification Engine")
printer = PrettyPrinter()

_HANDOFF_RECIPIENTS = ("planning_agent", "collaborative_agent", "verification_agent", "quality_agent", "evaluation_agent", "negotiation_agent")
_BASE = ("spec_id", "project_id")
_MUTATION = ("tenant_id", "expected_revision", "idempotency_key")


class NegotiationPort(Protocol):
    """Read access to finished negotiations of one tenant."""

    def outcome(self, tenant_id: str, session_id: str) -> Mapping[str, Any]: ...


class NegotiationAgentPort:
    """Reads the public status of a negotiation session through the governed ``NegotiationAgent``."""

    def __init__(self, agent: Any) -> None:
        if not callable(getattr(agent, "execute", None)):
            raise SpecificationDependencyError("Negotiation binding lacks execute()")
        self._agent = agent

    def outcome(self, tenant_id: str, session_id: str) -> Mapping[str, Any]:
        reply = self._agent.execute({"operation": "get_status", "payload": {"tenant_id": tenant_id, "session_id": session_id}})
        if not isinstance(reply, Mapping) or reply.get("ok") is not True:
            raise SpecificationDependencyError("The negotiation session could not be read")
        session = reply["data"]["session"]
        offer = session.get("current_offer") or {}
        return {"agreed": session["status"] == "agreed", "terms": offer.get("terms"), "offer_digest": offer.get("digest"), "accepted_by": session.get("accepted_by", [])}


class SpecificationEngine:
    def __init__(self, *, limits: Optional[RuntimeLimits] = None, settings: Optional[SpecificationSettings] = None, memory_store: Any = None,
                 clock: Callable[[], float] = time.time) -> None:
        """``settings`` is for hosts and tests that hold a validated snapshot; by default the subsystem loads its own file."""
        self._s = settings or SpecificationSettings.from_mapping(load_global_config(), limits)
        self._clock, self._lock = clock, RLock()
        self._records: dict[tuple[str, str], dict[str, Any]] = {}
        self._locks: dict[tuple[str, str], RLock] = {}
        self._elicitor, self._goals, self._criteria = Elicitor(self._s), GoalConstraintModel(self._s), CriteriaBuilder()
        self._exporter = Exporter(self._s, self._criteria)
        self._approvals: Optional[ApprovalPort] = None
        self._evidence: Optional[EvidencePort] = None
        self._language = self._negotiation = self._communication = None
        self._access, self._memory = AccessResolver(), SpecificationMemory(self._s, memory_store)
        self._compose()
        logger.info("Specification engine ready | config=%s | persistence=%s", self._s.revision, self._memory.enabled)

    def _compose(self) -> None:
        self._quality = QualityChecker(self._s, self._language)
        self._trace = Traceability(self._s, self._evidence)
        self._baselines = BaselineManager(self._s, self._approvals, self._clock)
        self._changes = ChangeManager(self._s, self._baselines, self._trace, self._clock, self._elicitor.reread)

    # ------------------------------------------------------------------ trusted runtime
    def bind_trusted_runtime(self, *, memory_store: Any = None, approvals: Optional[ApprovalPort] = None, evidence: Optional[EvidencePort] = None, language: Any = None,
                             negotiation: Optional[NegotiationPort] = None, communication: Any = None, access: Optional[ScopeResolver] = None) -> None:
        """Called by the composition root only. A service that is not given keeps its current binding."""
        for name, port, methods in (("approvals", approvals, ("request", "verify", "consume")), ("evidence", evidence, ("lookup",)), ("language", language, ("analyze_text",)),
                                    ("negotiation", negotiation, ("outcome",)), ("communication", communication, ("send",))):
            if port is not None and not all(callable(getattr(port, m, None)) for m in methods):
                raise SpecificationDependencyError("A bound service lacks the required interface", context={"service": name})
        with self._lock:
            self._approvals, self._evidence = approvals or self._approvals, evidence or self._evidence
            self._language, self._negotiation = language or self._language, negotiation or self._negotiation
            self._communication = communication or self._communication
            if access is not None:
                self._access = AccessResolver(access)
            if memory_store is not None:
                self._memory = SpecificationMemory(self._s, memory_store)
            self._compose()

    @property
    def settings(self) -> SpecificationSettings:
        return self._s

    # ------------------------------------------------------------------ access
    def _request(self, request: Any, required: Iterable[str], optional: Iterable[str]) -> dict[str, Any]:
        check.canonical(request, "request", self._s.limits.max_request_bytes)
        return check.fields(request, required, optional, "request")

    def _actor(self, operation: str, tenant: str) -> Optional[TrustedScope]:
        try:
            actor = self._access.resolve(operation, tenant)
        except PermissionError as exc:
            raise SpecificationAuthorizationError("The verified identity does not belong to this tenant", cause=exc) from exc
        if actor is None and self._s.lifecycle.require_verified_identity:
            raise SpecificationAuthorizationError("This operation needs a verified identity")
        return actor

    def _open(self, operation: str, d: Mapping[str, Any]) -> tuple[tuple[str, str], RLock, Optional[TrustedScope]]:
        """Key and lock of a specification of this tenant and project; anything else looks unknown."""
        tenant, spec_id = check.identifier(d.get("tenant_id"), "tenant_id"), check.identifier(d["spec_id"], "spec_id")
        project, key = check.identifier(d["project_id"], "project_id"), (tenant, spec_id)
        actor = self._actor(operation, tenant)
        with self._lock:
            record = self._records.get(key)
            if record is None:
                record = self._memory.load(tenant, spec_id)
                if record is not None:
                    self._records[key] = record
            if record is None or record["project_id"] != project:
                raise SpecificationStateError("Unknown specification")
            return key, self._locks.setdefault(key, RLock()), actor

    def _read(self, operation: str, d: Mapping[str, Any]) -> dict[str, Any]:
        key, lock, _ = self._open(operation, d)
        with lock:
            return copy.deepcopy(self._current(key))

    def _current(self, key: tuple[str, str]) -> dict[str, Any]:
        record = self._records.get(key)
        if record is None:
            raise SpecificationStateError("Unknown specification")
        return record

    def _mutate(self, operation: str, d: Mapping[str, Any], action: Callable[[dict[str, Any], Optional[TrustedScope]], dict[str, Any]]) -> dict[str, Any]:
        """One change: replay check, revision check, action on a copy, store, publish."""
        key, lock, actor = self._open(operation, d)
        idem = None if d.get("idempotency_key") is None else check.text(d["idempotency_key"], "idempotency_key", 128)
        fingerprint = digest([operation, {k: v for k, v in d.items() if k not in ("idempotency_key", "expected_revision")}])
        with lock:
            current = self._current(key)
            reply = self._baselines.replayed(current, idem, fingerprint)
            if reply is not None:
                return reply
            self._baselines.check_revision(current, check.integer(d["expected_revision"], 1, 2 ** 53, "expected_revision"))
            record = copy.deepcopy(current)
            result = action(record, actor)
            record["revision"], record["updated_at"] = current["revision"] + 1, self._clock()
            result = {**result, "summary": self._summary(record), "persisted": self._memory.enabled}
            self._baselines.remember(record, idem, fingerprint, result)
            self._memory.save(record)
            self._records[key] = record
            return copy.deepcopy(result)

    @staticmethod
    def _summary(record: Mapping[str, Any]) -> dict[str, Any]:
        base = record["baselines"][-1] if record["baselines"] else None
        content = record["draft"] if record["draft"] is not None else base["content"]
        return {"spec_id": record["spec_id"], "status": record["status"], "revision": record["revision"], "baseline": None if base is None else base["number"],
                "requirements": len(content["requirements"]), "criteria": len(content["criteria"])}

    # ------------------------------------------------------------------ analysis
    def _deadline(self) -> Callable[[str], None]:
        end = time.monotonic() + self._s.limits.timeout_seconds

        def expired(stage: str) -> None:
            if time.monotonic() > end:
                raise SpecificationLimitError("The operation exceeded its time limit", context={"stage": stage})
        return expired

    def _analyse(self, content: Content, earlier: Iterable[Mapping[str, Any]] = (), decisions: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        tick = self._deadline()
        findings = [dict(f) for f in earlier] + self._quality.check(content.requirements)
        tick("quality")
        goals, more = self._goals.goals(content)
        findings += more + self._trace.check(content)
        tick("traceability")
        feasibility, more = self._goals.feasibility(content)
        findings += more
        tick("feasibility")
        findings = list({f["id"]: f for f in findings}.values())
        decided = set(decisions or ())
        stops = blocking(findings, self._s.quality.blocking_codes, decided)
        active = [f for f in findings if f["id"] not in decided or f["definitive"]]
        questions = list(dict.fromkeys((f["subject"], f["question"]) for f in active if f["question"] and f["severity"] in ("blocking", "major")))
        conflict = any(f["code"] in ("contradiction", "conflicting_measures", "constraint_conflict") for f in stops)
        return {"disposition": "conflict" if conflict else "needs_clarification" if stops or questions else "complete", "findings": active, "blocking": [f["id"] for f in stops],
                "questions": [{"subject": s, "question": q} for s, q in questions], "goals": goals, "feasibility": feasibility,
                "dependencies": {"language": "bound" if self._language is not None else "not_bound", "solver": feasibility.get("reason", "available") if feasibility["status"] == "unknown" else "available"}}

    def _extract(self, d: Mapping[str, Any]) -> dict[str, Any]:
        lim = self._s.limits
        documents = [SourceDocument.from_mapping(x, lim.max_document_chars) for x in check.sequence(d.get("documents", ()), 0, lim.max_documents, "documents")]
        items = check.sequence(d.get("items", ()), 0, lim.max_requirements, "items")
        if not documents and not items:
            raise SpecificationValidationError("Provide documents or items")
        return self._elicitor.extract(documents, items)

    def _with_criteria(self, content: Content, findings: Iterable[Mapping[str, Any]], touched: Optional[set[str]], keep: Iterable[str] = (), used: Iterable[str] = ()) -> Content:
        """Derive criteria for the touched requirements (all of them for ``None``); criteria named in ``keep`` stay as written."""
        kept = set(keep)
        written = {c.requirement_id for c in content.criteria if c.id in kept}
        stay = [c for c in content.criteria if (touched is not None and c.requirement_id not in touched) or c.id in kept or c.requirement_id in written]
        replaced: dict[str, list[str]] = {}
        for c in content.criteria:
            if c not in stay:
                replaced.setdefault(c.requirement_id, []).append(c.id)
        chosen = [r for r in content.requirements if (touched is None or r.id in touched) and r.id not in written]
        quality = [*findings, *self._quality.check(chosen)]
        derived = self._criteria.derive(chosen, quality, {*used, *(c.id for c in content.criteria)})
        fresh = []
        for c in derived:                                # a criterion that is only re-worded keeps its identifier
            old = replaced.get(c.requirement_id)
            fresh.append(replace(c, id=old.pop(0)) if old else c)
        data = content.to_dict()
        data["criteria"] = sorted([c.to_dict() for c in (*stay, *fresh)], key=lambda c: c["id"])
        return Content.from_mapping(data, self._s)

    def _edited(self, content: Content, edits: Any, record: Mapping[str, Any], actor: Optional[TrustedScope]) -> tuple[Content, set[str]]:
        new = self._changes.edit(content, edits, record["used_ids"], actor)
        difference = self._changes.difference(content, new)["requirements"]
        touched = {m["id"] for m in difference["modified"] if m["changes_meaning"] or "category" in m["fields"]} | set(difference["added"])
        before = {c.id: c for c in content.criteria}
        written = [c.id for c in new.criteria if before.get(c.id) != c]
        return self._with_criteria(new, (), touched, written, record["used_ids"]), touched

    # ------------------------------------------------------------------ operations without a stored specification
    def extract_requirements(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Requirement candidates with exact source anchors, and the findings of reading them. Stores nothing."""
        d = self._request(request, (), ("documents", "items", "tenant_id"))
        found = self._extract(d)
        undetermined = any(f["code"] == "undetermined_language" for f in found["findings"])
        questions = [{"subject": f["subject"], "question": f["question"]} for f in found["findings"] if f["question"]]
        return {"disposition": "partial" if undetermined else "needs_clarification" if questions else "complete", "requirements": [r.to_dict() for r in found["requirements"]],
                "goals": [g.to_dict() for g in found["goals"]], "documents": found["documents"], "findings": found["findings"], "questions": questions, "statistics": found["statistics"],
                "note": "Candidates read from wording; a sentence without a recognised obligation is not listed."}

    def analyze_specification(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Quality, consistency, goals, feasibility and traceability of given content or of a stored specification."""
        if isinstance(request, Mapping) and "spec_id" in request:
            d = self._request(request, _BASE, ("tenant_id", "baseline"))
            record = self._read("analyze_specification", d)
            content = self._baselines.content(record, d.get("baseline"))
            return {**self._analyse(content, self._earlier(record, content), record["decisions"]), "content_digest": content.digest, "summary": self._summary(record)}
        d = self._request(request, ("content",), ("tenant_id",))
        content = Content.from_mapping(d["content"], self._s)
        return {**self._analyse(content), "content_digest": content.digest}

    @staticmethod
    def _earlier(record: Mapping[str, Any], content: Content) -> list[dict[str, Any]]:
        """Findings of the first reading that still concern this content; those of edited requirements are dropped on the edit."""
        rows = {r.id for r in content.requirements}
        return [f for f in record["findings"] if not str(f["subject"]).startswith("REQ-") or f["subject"] in rows]

    # ------------------------------------------------------------------ drafts
    def create_draft(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """A new specification from documents, items or complete content, with derived acceptance criteria."""
        d = self._request(request, ("project_id", "title", "tenant_id"), ("documents", "items", "content", "goals", "constraints"))
        tenant, project = check.identifier(d["tenant_id"], "tenant_id"), check.identifier(d["project_id"], "project_id")
        actor = self._actor("create_draft", tenant)
        findings: list[dict[str, Any]] = []
        if "content" in d:
            if {"documents", "items", "goals", "constraints"} & set(d):
                raise SpecificationValidationError("Give either complete content or sources")
            content = Content.from_mapping({**check.fields(d["content"], (), ("title", "requirements", "goals", "constraints", "criteria", "links", "documents"), "content"), "title": d["title"]}, self._s)
            missing = {r.id for r in content.requirements} - {c.requirement_id for c in content.criteria}
            content = self._with_criteria(content, (), missing)
        else:
            found = self._extract(d)
            findings = found["findings"]
            goals = [g.to_dict() for g in found["goals"]] + check.sequence(d.get("goals", ()), 0, self._s.limits.max_goals, "goals")
            content = Content.from_mapping({"title": d["title"], "requirements": [r.to_dict() for r in found["requirements"]], "goals": goals, "constraints": d.get("constraints", ()),
                                            "documents": found["documents"]}, self._s)
            content = self._with_criteria(content, findings, None)
        analysis = self._analyse(content, findings)
        record = self._baselines.new_record(tenant, project, content, findings, actor)
        key = (tenant, record["spec_id"])
        with self._lock:
            if len(self._records) >= self._s.limits.max_specifications:
                if not self._memory.enabled:
                    raise SpecificationLimitError("Too many specifications; delete one or bind a protected store")
                self._records.pop(min(self._records, key=lambda k: self._records[k]["updated_at"]))
            self._memory.save(record)
            self._records[key], self._locks[key] = record, RLock()
        return {"spec_id": record["spec_id"], "content": content.to_dict(), "analysis": analysis, "disposition": analysis["disposition"], "persisted": self._memory.enabled,
                "summary": self._summary(record)}

    def revise_draft(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, (*_BASE, "edits", "expected_revision"), _MUTATION)

        def act(record: dict[str, Any], actor: Optional[TrustedScope]) -> dict[str, Any]:
            self._baselines.require(record, "draft")
            old = self._baselines.draft(record)
            new, touched = self._edited(old, d["edits"], record, actor)
            record["findings"] = [f for f in record["findings"] if f["subject"] not in touched]
            record["draft"] = new.to_dict()
            record["used_ids"] = sorted(set(record["used_ids"]) | {x.id for g in (new.requirements, new.goals, new.constraints, new.criteria) for x in g})
            self._baselines.log(record, "draft_revised", actor, content_digest=new.digest)
            analysis = self._analyse(new, self._earlier(record, new), record["decisions"])
            return {"difference": self._changes.difference(old, new), "analysis": analysis, "disposition": analysis["disposition"]}
        return self._mutate("revise_draft", d, act)

    def record_decision(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Close one open finding with a decision. A proven defect cannot be decided away; it has to be repaired."""
        d = self._request(request, (*_BASE, "finding_id", "decision", "expected_revision"), (*_MUTATION, "negotiation_session_id"))

        def act(record: dict[str, Any], actor: Optional[TrustedScope]) -> dict[str, Any]:
            content = self._baselines.content(record)
            analysis = self._analyse(content, self._earlier(record, content), record["decisions"])
            item = next((f for f in analysis["findings"] if f["id"] == d["finding_id"]), None)
            if item is None:
                raise SpecificationStateError("There is no open finding with that identifier")
            decision: dict[str, Any] = {"finding": {k: item[k] for k in ("code", "subject", "related", "message")}, "decision": check.text(d["decision"], "decision", 4000),
                                        "decided_by": None if actor is None else actor.principal_id, "at": self._clock(), "negotiation": None}
            if "negotiation_session_id" in d:
                if self._negotiation is None:
                    raise SpecificationDependencyError("No negotiation service is bound, so its outcome cannot be confirmed")
                session = check.identifier(d["negotiation_session_id"], "negotiation_session_id")
                outcome = self._negotiation.outcome(record["tenant_id"], session)
                if not outcome.get("agreed"):
                    raise SpecificationStateError("The negotiation has not ended in agreement")
                decision["negotiation"] = {"session_id": session, "offer_digest": outcome.get("offer_digest"), "terms": outcome.get("terms"), "accepted_by": outcome.get("accepted_by")}
            record["decisions"] = {**record["decisions"], item["id"]: decision}
            self._baselines.log(record, "decision_recorded", actor, finding_id=item["id"], code=item["code"])
            return {"decision": decision, "closes_finding": not item["definitive"]}
        return self._mutate("record_decision", d, act)

    # ------------------------------------------------------------------ review and baseline
    def submit_for_review(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, (*_BASE, "expected_revision"), _MUTATION)

        def act(record: dict[str, Any], actor: Optional[TrustedScope]) -> dict[str, Any]:
            content = self._baselines.draft(record)
            analysis = self._analyse(content, self._earlier(record, content), record["decisions"])
            stops = [f for f in analysis["findings"] if f["id"] in analysis["blocking"]]
            return {"approval": self._baselines.submit(record, stops, actor)}
        return self._mutate("submit_for_review", d, act)

    def withdraw_review(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, (*_BASE, "reason", "expected_revision"), _MUTATION)
        return self._mutate("withdraw_review", d, lambda r, a: self._baselines.withdraw(r, check.text(d["reason"], "reason", 1000), a) or {})

    def approve_baseline(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Turn the reviewed draft into a baseline with an approval that the authority granted for exactly this content."""
        d = self._request(request, (*_BASE, "approval_id", "expected_revision"), _MUTATION)
        approval = check.text(d["approval_id"], "approval_id", 200)
        return self._mutate("approve_baseline", d, lambda r, a: {"baseline": _public(self._baselines.approve(r, approval, a))})

    # ------------------------------------------------------------------ change control
    def propose_change(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Edits against the current baseline, or the restoration of an earlier one, with impact and an approval request."""
        d = self._request(request, (*_BASE, "base_baseline", "reason", "expected_revision"), (*_MUTATION, "edits", "restore_baseline"))
        if ("edits" in d) == ("restore_baseline" in d):
            raise SpecificationValidationError("Give either edits or restore_baseline")

        def act(record: dict[str, Any], actor: Optional[TrustedScope]) -> dict[str, Any]:
            change = self._changes.propose(record, check.integer(d["base_baseline"], 1, 2 ** 31, "base_baseline"), lambda old: self._edited(old, d["edits"], record, actor)[0],
                                           d.get("restore_baseline"), check.text(d["reason"], "reason", 2000), actor)
            content = Content.from_mapping(change["content"], self._s)
            analysis = self._analyse(content, (), record["decisions"])
            return {"change": _public(change), "analysis": analysis, "disposition": analysis["disposition"]}
        return self._mutate("propose_change", d, act)

    def analyze_impact(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Impact of a proposed change or of edits that are only being considered. Changes nothing."""
        d = self._request(request, _BASE, ("tenant_id", "change_id", "edits"))
        if ("edits" in d) == ("change_id" in d):
            raise SpecificationValidationError("Give either change_id or edits")
        record = self._read("analyze_impact", d)
        if "change_id" in d:
            change = self._changes.get(record, d["change_id"])
            return {"change_id": d["change_id"], "status": change["status"], "impact": change["impact"], "summary": self._summary(record)}
        old = self._baselines.content(record)
        return {"impact": self._changes.impact(old, self._edited(old, d["edits"], record, None)[0], record["evidence"]), "summary": self._summary(record)}

    def apply_change(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, (*_BASE, "change_id", "approval_id", "expected_revision"), _MUTATION)

        def act(record: dict[str, Any], actor: Optional[TrustedScope]) -> dict[str, Any]:
            change = self._changes.get(record, d["change_id"])
            content = Content.from_mapping(change["content"], self._s) if "content" in change else None
            if content is not None:
                analysis = self._analyse(content, (), record["decisions"])
                if analysis["blocking"]:
                    raise SpecificationStateError("The change has unresolved blocking findings", context={"count": len(analysis["blocking"])})
            record["findings"] = [f for f in record["findings"] if f["subject"] not in change["impact"]["direct"]]
            baseline = self._changes.apply(record, d["change_id"], check.text(d["approval_id"], "approval_id", 200), actor)
            return {"baseline": _public(baseline), "invalidated_evidence": change["impact"]["invalidated_evidence"]}
        return self._mutate("apply_change", d, act)

    def reject_change(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, (*_BASE, "change_id", "reason", "expected_revision"), _MUTATION)
        return self._mutate("reject_change", d, lambda r, a: self._changes.reject(r, d["change_id"], check.text(d["reason"], "reason", 1000), a) or {})

    # ------------------------------------------------------------------ evidence and trace
    def link_evidence(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Point a criterion to an artifact in the evidence store. The link itself proves nothing."""
        d = self._request(request, (*_BASE, "criterion_id", "artifact_id", "expected_revision"), _MUTATION)

        def act(record: dict[str, Any], actor: Optional[TrustedScope]) -> dict[str, Any]:
            content = self._baselines.content(record)
            criterion = next((c for c in content.criteria if c.id == d["criterion_id"]), None)
            if criterion is None:
                raise SpecificationValidationError("Unknown criterion", context={"criterion_id": d["criterion_id"]})
            if len(record["evidence"]) >= self._s.limits.max_evidence:
                raise SpecificationLimitError("Too many evidence links")
            row = {"criterion_id": criterion.id, "artifact_id": check.text(d["artifact_id"], "artifact_id", 300), "linked_at": self._clock(), "linked_by": None if actor is None else actor.principal_id}
            if not any(e["criterion_id"] == row["criterion_id"] and e["artifact_id"] == row["artifact_id"] for e in record["evidence"]):
                record["evidence"] = [*record["evidence"], row]
            requirement = next(r for r in content.requirements if r.id == criterion.requirement_id)
            self._baselines.log(record, "evidence_linked", actor, criterion_id=criterion.id)
            return {"assessment": self._trace.assess(criterion, requirement, record["evidence"])}
        return self._mutate("link_evidence", d, act)

    def trace_item(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, (*_BASE, "item_id"), ("tenant_id", "direction", "depth", "baseline"))
        record = self._read("trace_item", d)
        depth = None if d.get("depth") is None else check.integer(d["depth"], 1, 1000, "depth")
        content = self._baselines.content(record, d.get("baseline"))
        return {**self._trace.trace(content, check.identifier(d["item_id"], "item_id"), check.one_of(d.get("direction", "downstream"), ("upstream", "downstream"), "direction"), depth, record["evidence"]),
                "summary": self._summary(record)}

    def assess_coverage(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, _BASE, ("tenant_id", "baseline"))
        record = self._read("assess_coverage", d)
        return {**self._trace.coverage(self._baselines.content(record, d.get("baseline")), record["evidence"]), "summary": self._summary(record)}

    # ------------------------------------------------------------------ reading, export, removal
    def get_specification(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, _BASE, ("tenant_id", "baseline"))
        record = self._read("get_specification", d)
        content = self._baselines.content(record, d.get("baseline"))
        return {"content": content.to_dict(), "content_digest": content.digest, "review": record["review"], "baselines": [_public(b) for b in record["baselines"]],
                "changes": [_public(c) for c in record["changes"].values()], "decisions": record["decisions"], "history": record["history"][-50:], "summary": self._summary(record)}

    def list_specifications(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, ("tenant_id", "project_id"), ())
        tenant, project = check.identifier(d["tenant_id"], "tenant_id"), check.identifier(d["project_id"], "project_id")
        self._actor("list_specifications", tenant)
        with self._lock:
            rows = {r["spec_id"]: r for r in self._memory.list(tenant, self._s.limits.max_specifications)}
            rows.update({k[1]: r for k, r in self._records.items() if k[0] == tenant})
        mine = sorted((r for r in rows.values() if r["project_id"] == project), key=lambda r: r["created_at"])
        return {"specifications": [self._summary(r) for r in mine], "count": len(mine)}

    def export_specification(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, (*_BASE, "format"), ("tenant_id", "baseline"))
        record = self._read("export_specification", d)
        return {**self._exporter.export(check.one_of(d["format"], FORMATS, "format"), self._baselines.content(record, d.get("baseline")), self._meta(record, d.get("baseline"))),
                "summary": self._summary(record)}

    @staticmethod
    def _meta(record: Mapping[str, Any], baseline: Optional[int]) -> dict[str, Any]:
        current = record["baselines"][-1]["number"] if record["baselines"] else None
        number = baseline if baseline is not None else current
        return {"spec_id": record["spec_id"], "project_id": record["project_id"], "baseline": number, "status": "draft" if number is None else "approved" if number == current else "superseded"}

    def handoff(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Send a reference to an approved baseline to another agent. The content stays here and is read with its digest."""
        d = self._request(request, (*_BASE, "recipient", "expected_revision"), _MUTATION)

        def act(record: dict[str, Any], actor: Optional[TrustedScope]) -> dict[str, Any]:
            if self._communication is None:
                raise SpecificationDependencyError("No communication runtime is bound")
            base = self._baselines.current(record)
            if base is None:
                raise SpecificationStateError("Only an approved baseline can be handed over")
            from src.communication.communication_manager import DeliveryError

            recipient = check.one_of(d["recipient"], _HANDOFF_RECIPIENTS, "recipient")
            payload = {"type": "specification_baseline_reference", "spec_id": record["spec_id"], "project_id": record["project_id"], "baseline": base["number"],
                       "content_digest": base["content_digest"], "requirements": len(base["content"]["requirements"])}
            try:
                result = {"status": "sent", "message_id": self._communication.send(recipient, "event", payload, session_id=record["spec_id"], classification=self._s.memory.classification)}
            except DeliveryError as exc:
                result = {"status": "unknown", "message_id": exc.message_id}
            except PermissionError:
                result = {"status": "denied"}
            self._baselines.log(record, "handed_over", actor, recipient=recipient, status=result["status"])
            return {"delivery": result, "reference": payload}
        return self._mutate("handoff", d, act)

    def delete_specification(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Remove the record with all its baselines from this engine and the protected store."""
        d = self._request(request, (*_BASE, "expected_revision"), ("tenant_id",))
        key, lock, _ = self._open("delete_specification", d)
        with lock, self._lock:
            self._baselines.check_revision(self._current(key), check.integer(d["expected_revision"], 1, 2 ** 53, "expected_revision"))
            removed = self._memory.delete(*key)
            if self._memory.enabled and not removed:
                raise SpecificationStateError("The stored copy could not be removed")
            self._records.pop(key, None)
            self._locks.pop(key, None)
        return {"deleted": True, "spec_id": key[1], "persisted_copy_removed": removed}

    def stats(self) -> dict[str, Any]:
        bound = {"approvals": self._approvals, "evidence": self._evidence, "language": self._language, "negotiation": self._negotiation, "communication": self._communication}
        return {"config_revision": self._s.revision, "persistence": self._memory.enabled, "specifications": len(self._records), "bound": sorted(k for k, v in bound.items() if v is not None)}


def _public(item: Mapping[str, Any]) -> dict[str, Any]:
    """A baseline or change without its full content; that is read with ``get_specification`` or ``export_specification``."""
    return {k: v for k, v in item.items() if k != "content"}


__all__ = ["NegotiationAgentPort", "NegotiationPort", "SpecificationEngine"]

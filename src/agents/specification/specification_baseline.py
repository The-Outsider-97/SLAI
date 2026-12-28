"""Draft, review and baseline lifecycle of one specification record.

A record is JSON data.  Approved revisions are immutable: each keeps its content, digest and approval, and is only ever
followed by a new revision.  Approval comes from an injected authority and is bound to the exact content digest, the base
revision and the operation; a caller cannot state that something is approved.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional, Protocol

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]
from src.agents.base.modules.trusted_scope import TrustedScope

from .specification_types import Content, SpecificationSettings
from .utils.specification_errors import (ReplayError, SpecificationAuthorizationError, SpecificationDependencyError, SpecificationLimitError, SpecificationStateError,
                                         StaleRevisionError)
from .utils.specification_helpers import digest, new_id

logger = get_logger("Specification Baseline")
printer = PrettyPrinter()

SCHEMA = "slai.specification.record.v1"


# --------------------------------------------------------------------------- approval
class ApprovalPort(Protocol):
    """Human approval bound to one exact binding; single use."""

    def request(self, binding: Mapping[str, Any], *, ttl: int, summary: Mapping[str, Any]) -> tuple[str, float]: ...
    def verify(self, approval_id: str, binding: Mapping[str, Any]) -> tuple[bool, str]: ...
    def consume(self, approval_id: str, binding: Mapping[str, Any]) -> None: ...


class OversightApprovalPort:
    """Approvals through Governance's ``OversightManager``.

    The manager authenticates requester and reviewer, refuses self-approval, and reports ``material_change`` when any bound
    field differs.  The requester identity is supplied by the host, not by a request.
    """

    def __init__(self, manager: Any, requester: Any, *, agent_id: str = "specification") -> None:
        for name in ("request_approval", "verify", "consume"):
            if not callable(getattr(manager, name, None)):
                raise SpecificationDependencyError("Approval manager lacks the required interface", context={"missing": name})
        self._manager, self._requester, self._agent = manager, requester, agent_id

    def _context(self, binding: Mapping[str, Any]) -> Any:
        from src.agents.governance.processing_context import Confidentiality, DataClass, Operation, ProcessingContext

        return ProcessingContext(operation=Operation.EXECUTE, purpose="specification_approval", data_class=DataClass.UNCLASSIFIED, confidentiality=Confidentiality.CONFIDENTIAL,
                                 tenant_id=binding["tenant_id"], resource=f"specification:{binding['spec_id']}", capability="specification.approve_baseline", identity=self._requester,
                                 agent_id=self._agent, significant_effect=True, attributes={"binding_digest": digest(dict(binding)), "operation": binding["operation"]})

    def request(self, binding: Mapping[str, Any], *, ttl: int, summary: Mapping[str, Any]) -> tuple[str, float]:
        import time

        from src.agents.governance.human_oversight import DecisionDossier

        dossier = DecisionDossier(
            summary=f"{binding['operation']} of specification {binding['spec_id']} in project {binding['project_id']}",
            evidence_refs=(f"content:{binding['content_digest']}", f"base-revision:{binding['base_revision']}"),
            uncertainty="Wording checks are review aids; a requirement can be wrong without any finding.",
            alternatives=("request changes", "reject"), risks=("downstream work follows the approved text",),
            limitations=("no statement that the requirements are complete", "no legal or safety certification"), explanation=str(summary.get("explanation", ""))[:400])
        approval_id = self._manager.request_approval(self._context(binding), dossier, self._requester, ttl=float(ttl))
        return approval_id, time.time() + min(float(ttl), float(getattr(self._manager, "max_approval_ttl", ttl)))

    def verify(self, approval_id: str, binding: Mapping[str, Any]) -> tuple[bool, str]:
        return self._manager.verify(approval_id, self._context(binding))

    def consume(self, approval_id: str, binding: Mapping[str, Any]) -> None:
        self._manager.consume(approval_id, self._context(binding))


# --------------------------------------------------------------------------- lifecycle
class BaselineManager:
    def __init__(self, settings: SpecificationSettings, approvals: Optional[ApprovalPort], clock: Callable[[], float]) -> None:
        self._s, self._approvals, self._clock = settings, approvals, clock

    def new_record(self, tenant: str, project: str, content: Content, findings: Sequence[Mapping[str, Any]], actor: Optional[TrustedScope]) -> dict[str, Any]:
        now = self._clock()
        record = {"schema": SCHEMA, "spec_id": new_id("spec"), "tenant_id": tenant, "project_id": project, "status": "draft", "revision": 1, "created_at": now, "updated_at": now,
                  "draft": content.to_dict(), "findings": [dict(f) for f in findings], "baselines": [], "changes": {}, "evidence": [], "decisions": {}, "review": None,
                  "history": [], "replies": {}, "used_ids": sorted(_all_ids(content))}
        self.log(record, "created", actor)
        return record

    def log(self, record: dict[str, Any], event: str, actor: Optional[TrustedScope], **details: Any) -> None:
        """Append-only history up to its limit; the actor is a verified principal or explicitly nobody."""
        entry = {"at": self._clock(), "event": event, "actor": None if actor is None else actor.principal_id, "verified": actor is not None, **details}
        record["history"] = [*record["history"], entry][-self._s.lifecycle.max_history:]

    @staticmethod
    def current(record: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        return record["baselines"][-1] if record["baselines"] else None

    @staticmethod
    def baseline(record: Mapping[str, Any], number: int) -> dict[str, Any]:
        found = next((b for b in record["baselines"] if b["number"] == number), None)
        if found is None:
            raise SpecificationStateError("This baseline does not exist", context={"baseline": number})
        return found

    # ------------------------------------------------------------------ approval binding
    def binding(self, record: Mapping[str, Any], operation: str, content_digest: str) -> dict[str, Any]:
        base = self.current(record)
        return {"tenant_id": record["tenant_id"], "project_id": record["project_id"], "spec_id": record["spec_id"], "operation": operation, "content_digest": content_digest,
                "base_revision": 0 if base is None else base["number"], "settings": self._s.revision}

    def request_approval(self, record: Mapping[str, Any], operation: str, content_digest: str, explanation: str) -> dict[str, Any]:
        """Ask for approval, or say plainly that no authority is bound."""
        if self._approvals is None:
            return {"status": "unavailable", "reason": "no approval authority is bound", "content_digest": content_digest}
        approval_id, expires = self._approvals.request(self.binding(record, operation, content_digest), ttl=self._s.lifecycle.approval_ttl_seconds, summary={"explanation": explanation})
        return {"status": "pending", "approval_id": approval_id, "expires_at": expires, "content_digest": content_digest}

    def spend_approval(self, record: Mapping[str, Any], operation: str, content_digest: str, approval_id: str) -> None:
        """Re-check the approval against the current state, then consume it. Any difference refuses the operation."""
        if self._approvals is None:
            raise SpecificationDependencyError("No approval authority is bound; nothing can be approved")
        binding = self.binding(record, operation, content_digest)
        ok, reason = self._approvals.verify(approval_id, binding)
        if not ok:
            raise SpecificationAuthorizationError("The approval does not cover this exact content and baseline", context={"reason": str(reason)[:64]})
        try:
            self._approvals.consume(approval_id, binding)
        except PermissionError as exc:
            raise SpecificationAuthorizationError("The approval could not be used", cause=exc) from exc

    # ------------------------------------------------------------------ transitions
    def submit(self, record: dict[str, Any], open_findings: Sequence[Mapping[str, Any]], actor: Optional[TrustedScope]) -> dict[str, Any]:
        self.require(record, "draft")
        content = self.draft(record)
        if not content.requirements:
            raise SpecificationStateError("An empty draft cannot be reviewed")
        if open_findings:
            raise SpecificationStateError("The draft has unresolved blocking findings", context={"count": len(open_findings), "first": open_findings[0]["code"]})
        approval = self.request_approval(record, "approve_baseline", content.digest, f"First baseline with {len(content.requirements)} requirements")
        record["status"], record["review"] = "in_review", {"content_digest": content.digest, **approval}
        self.log(record, "submitted", actor, content_digest=content.digest)
        return approval

    def approve(self, record: dict[str, Any], approval_id: str, actor: Optional[TrustedScope]) -> dict[str, Any]:
        self.require(record, "in_review")
        content = self.draft(record)
        if content.digest != record["review"]["content_digest"]:
            raise StaleRevisionError("The draft changed after it was submitted")
        self.spend_approval(record, "approve_baseline", content.digest, approval_id)
        return self.add_baseline(record, content, approval_id, "approved", actor)

    def add_baseline(self, record: dict[str, Any], content: Content, approval_id: str, event: str, actor: Optional[TrustedScope], **details: Any) -> dict[str, Any]:
        if len(record["baselines"]) >= self._s.limits.max_revisions:
            raise SpecificationLimitError("The specification has reached its number of baselines")
        previous = self.current(record)
        baseline = {"number": 1 if previous is None else previous["number"] + 1, "content": content.to_dict(), "content_digest": content.digest, "approval_id": approval_id,
                    "approved_at": self._clock(), "supersedes": None if previous is None else previous["number"], **details}
        record["baselines"] = [*record["baselines"], baseline]
        record["status"], record["review"], record["draft"] = "approved", None, None
        record["used_ids"] = sorted(set(record["used_ids"]) | _all_ids(content))
        self.log(record, event, actor, baseline=baseline["number"], content_digest=content.digest)
        logger.info("Baseline stored | spec=%s | baseline=%d", record["spec_id"], baseline["number"])
        return baseline

    def withdraw(self, record: dict[str, Any], reason: str, actor: Optional[TrustedScope]) -> None:
        self.require(record, "in_review")
        record["status"], record["review"] = "draft", None
        self.log(record, "review_withdrawn", actor, reason=reason)

    def draft(self, record: Mapping[str, Any]) -> Content:
        return Content.from_mapping(record["draft"], self._s)

    def content(self, record: Mapping[str, Any], number: Optional[int] = None) -> Content:
        """The requested baseline, else the current one, else the draft."""
        if number is not None:
            data = self.baseline(record, number)["content"]
        else:
            base = self.current(record)
            data = record["draft"] if base is None else base["content"]
        return Content.from_mapping(data, self._s)

    @staticmethod
    def require(record: Mapping[str, Any], status: str) -> None:
        if record["status"] != status:
            raise SpecificationStateError("Operation is not possible in this state", context={"status": record["status"], "required": status})

    # ------------------------------------------------------------------ concurrency and replay
    @staticmethod
    def check_revision(record: Mapping[str, Any], expected: int) -> None:
        if expected != record["revision"]:
            raise StaleRevisionError("The specification has changed since it was read", context={"expected": expected, "current": record["revision"]})

    @staticmethod
    def replayed(record: Mapping[str, Any], key: Optional[str], request_digest: str) -> Optional[dict[str, Any]]:
        held = record["replies"].get(key) if key is not None else None
        if held is None:
            return None
        if held["request"] != request_digest:
            raise ReplayError("This idempotency key was used for a different request")
        return {**held["result"], "idempotent_replay": True}

    def remember(self, record: dict[str, Any], key: Optional[str], request_digest: str, result: Mapping[str, Any]) -> None:
        if key is not None:
            replies = {**record["replies"], key: {"request": request_digest, "result": dict(result)}}
            record["replies"] = dict(list(replies.items())[-self._s.lifecycle.max_idempotency_keys:])


def _all_ids(content: Content) -> set[str]:
    return {x.id for group in (content.requirements, content.goals, content.constraints, content.criteria) for x in group}


__all__ = ["ApprovalPort", "BaselineManager", "OversightApprovalPort", "SCHEMA"]

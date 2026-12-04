"""Agreement records and the commitment lifecycle.

Lifecycle (every arrow is validated; terminal states never change)::

    proposed -> party_accepted -> pending_approval -> authorized -> committed
                                                         |-> commit_unknown -> committed | party_accepted
    any live state -> rejected | expired | withdrawn | revoked

This module records *what was agreed and what authority stands behind it*.  It owns no authority:

* party acceptances are those recorded by the protocol and are checked here against the exact offer
  digest;
* approval and revocation are performed by Governance (``OversightManager``) behind the
  :class:`ApprovalPort`; the approval is bound to the *exact agreement binding* -- parties, terms,
  conditions, revision, session, configuration revision, expiry -- so any material change makes the
  stored approval fail verification;
* a verified delegated mandate (:class:`MandatePort`) is the only substitute for human approval, and
  only when ``agreement.allow_delegated_mandate`` is enabled;
* external effects go through :class:`CommitPort` (an Execution ``CommandGateway`` adapter is
  provided).  Approval is re-verified and consumed immediately before the effect; a definitive
  failure returns the agreement to ``party_accepted`` (the consumed approval is spent -- a new one is
  needed); an unknown outcome is ``commit_unknown`` and is never retried automatically.

It makes no legal determination: an agreement is a record of exact terms plus authorisation evidence.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .negotiation_types import AcceptanceRecord, AgreementState, ApprovalRef, NegotiationSettings, Offer
from .utils.negotiation_errors import (
    NegotiationAgreementError,
    NegotiationAuthorizationError,
    NegotiationDependencyError,
    NegotiationError,
)
from .utils.negotiation_helpers import digest, identifier, new_id, terms_projection

_HISTORY = 32
_TERMINAL = {AgreementState.COMMITTED, AgreementState.REJECTED, AgreementState.EXPIRED, AgreementState.WITHDRAWN, AgreementState.REVOKED}
_LIVE = set(AgreementState) - _TERMINAL
_TRANSITIONS: dict[AgreementState, set[AgreementState]] = {
    AgreementState.PROPOSED: {AgreementState.PARTY_ACCEPTED, AgreementState.REJECTED, AgreementState.EXPIRED, AgreementState.WITHDRAWN},
    AgreementState.PARTY_ACCEPTED: {
        AgreementState.PENDING_APPROVAL, AgreementState.AUTHORIZED, AgreementState.REJECTED,
        AgreementState.EXPIRED, AgreementState.WITHDRAWN, AgreementState.REVOKED,
    },
    AgreementState.PENDING_APPROVAL: {
        AgreementState.AUTHORIZED, AgreementState.PARTY_ACCEPTED, AgreementState.REJECTED,
        AgreementState.EXPIRED, AgreementState.WITHDRAWN, AgreementState.REVOKED,
    },
    AgreementState.AUTHORIZED: {
        AgreementState.COMMITTED, AgreementState.COMMIT_UNKNOWN, AgreementState.PARTY_ACCEPTED,
        AgreementState.EXPIRED, AgreementState.WITHDRAWN, AgreementState.REVOKED,
    },
    AgreementState.COMMIT_UNKNOWN: {AgreementState.COMMITTED, AgreementState.PARTY_ACCEPTED},
}


# --------------------------------------------------------------------------- ports
@dataclass(frozen=True)
class CommitReceipt:
    outcome: str                      # committed | failed | unknown
    reference: str | None = None
    detail: str = ""


class ApprovalPort(Protocol):
    """Governance approval for one exact agreement binding."""

    def request(self, binding: Mapping[str, Any], *, ttl: int, summary: Mapping[str, Any]) -> tuple[str, float]: ...
    def verify(self, approval_id: str, binding: Mapping[str, Any]) -> tuple[bool, str]: ...
    def consume(self, approval_id: str, binding: Mapping[str, Any]) -> None: ...


class MandatePort(Protocol):
    """Verified delegated authority to commit without a per-agreement human approval."""

    def verify(self, binding: Mapping[str, Any]) -> tuple[bool, str, str | None]: ...


class CommitPort(Protocol):
    """The existing authorised effect boundary. Never invoked without verified authority."""

    def commit(self, binding: Mapping[str, Any], *, approval_id: str | None, idempotency_key: str) -> CommitReceipt: ...
    def inspect(self, agreement_id: str, idempotency_key: str) -> str | None: ...


# --------------------------------------------------------------------------- record
class Agreement:
    """Mutable record; all mutation goes through :class:`AgreementManager` under the session lock."""

    def __init__(
        self,
        *,
        agreement_id: str,
        session_id: str,
        tenant_id: str,
        revision: int,
        offer: Mapping[str, Any],
        parties: Sequence[str],
        mode: str,
        config_fingerprint: str,
        created_at: float,
        expires_at: float,
    ) -> None:
        self.agreement_id = agreement_id
        self.session_id = session_id
        self.tenant_id = tenant_id
        self.revision = revision
        self.offer = dict(offer)                       # frozen Offer.projection() at creation
        self.parties = tuple(sorted(parties))
        self.mode = mode
        self.config_fingerprint = config_fingerprint
        self.created_at = created_at
        self.expires_at = expires_at
        self.state = AgreementState.PROPOSED
        self.acceptances: dict[str, dict[str, Any]] = {}
        self.satisfied: set[str] = set()
        self.approval: ApprovalRef | None = None
        self.authority: dict[str, Any] | None = None   # how authority was established (approval | mandate)
        self.commit_reference: str | None = None
        self.history: list[dict[str, Any]] = []

    # ---- content
    @property
    def conditions(self) -> tuple[str, ...]:
        return tuple(self.offer["conditions"])

    @property
    def outstanding(self) -> tuple[str, ...]:
        return tuple(self.offer.get("outstanding", ()))

    @property
    def kind(self) -> str:
        if self.outstanding:
            return "partial"
        return "conditional" if set(self.conditions) - self.satisfied else "complete"

    def binding(self) -> dict[str, Any]:
        """Everything an approval, mandate or commitment is bound to; any change alters :meth:`digest`."""
        return {
            "agreement_id": self.agreement_id,
            "revision": self.revision,
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "offer_digest": self.offer["digest"],
            "terms": self.offer["terms"],
            "conditions": sorted(self.conditions),
            "satisfied_conditions": sorted(self.satisfied),
            "outstanding": sorted(self.outstanding),
            "parties": list(self.parties),
            "mode": self.mode,
            "config_fingerprint": self.config_fingerprint,
            "expires_at": self.expires_at,
        }

    @property
    def digest(self) -> str:
        return digest(self.binding())

    def projection(self) -> dict[str, Any]:
        return {
            "agreement_id": self.agreement_id,
            "session_id": self.session_id,
            "revision": self.revision,
            "state": self.state.value,
            "kind": self.kind,
            "binding": self.binding(),
            "digest": self.digest,
            "accepted_by": sorted(self.acceptances),
            "approval": None if self.approval is None else {
                "approval_id": self.approval.approval_id,
                "requested_at": self.approval.requested_at,
                "expires_at": self.approval.expires_at,
            },
            "authority": dict(self.authority) if self.authority else None,
            "commit_reference": self.commit_reference,
            "history": list(self.history),
            "legal_effect": "none_determined",
        }

    # ---- persistence
    def snapshot(self) -> dict[str, Any]:
        return {
            "agreement_id": self.agreement_id, "session_id": self.session_id, "tenant_id": self.tenant_id,
            "revision": self.revision, "offer": self.offer, "parties": list(self.parties), "mode": self.mode,
            "config_fingerprint": self.config_fingerprint, "created_at": self.created_at, "expires_at": self.expires_at,
            "state": self.state.value, "acceptances": self.acceptances, "satisfied": sorted(self.satisfied),
            "approval": None if self.approval is None else {
                "approval_id": self.approval.approval_id, "agreement_id": self.approval.agreement_id,
                "agreement_revision": self.approval.agreement_revision, "binding_digest": self.approval.binding_digest,
                "requested_at": self.approval.requested_at, "expires_at": self.approval.expires_at,
            },
            "authority": self.authority, "commit_reference": self.commit_reference, "history": self.history,
        }

    @classmethod
    def from_snapshot(cls, raw: Mapping[str, Any]) -> "Agreement":
        item = cls(
            agreement_id=raw["agreement_id"], session_id=raw["session_id"], tenant_id=raw["tenant_id"],
            revision=int(raw["revision"]), offer=raw["offer"], parties=raw["parties"], mode=raw["mode"],
            config_fingerprint=raw["config_fingerprint"], created_at=float(raw["created_at"]), expires_at=float(raw["expires_at"]),
        )
        item.state = AgreementState(raw["state"])
        item.acceptances = {k: dict(v) for k, v in raw["acceptances"].items()}
        item.satisfied = set(raw["satisfied"])
        approval = raw.get("approval")
        item.approval = ApprovalRef(**approval) if approval else None
        item.authority = dict(raw["authority"]) if raw.get("authority") else None
        item.commit_reference = raw.get("commit_reference")
        item.history = list(raw.get("history", []))
        return item


# --------------------------------------------------------------------------- manager
class AgreementManager:
    def __init__(
        self,
        settings: NegotiationSettings,
        *,
        approvals: ApprovalPort | None = None,
        committer: CommitPort | None = None,
        mandates: MandatePort | None = None,
    ) -> None:
        self._cfg = settings.agreement
        self._approvals = approvals
        self._committer = committer
        self._mandates = mandates

    # ------------------------------------------------------------------ lifecycle helpers
    @staticmethod
    def _move(agreement: Agreement, target: AgreementState, now: float, **info: Any) -> None:
        if target not in _TRANSITIONS.get(agreement.state, set()):
            raise NegotiationAgreementError("Invalid agreement transition", context={"from": agreement.state.value, "to": target.value})
        agreement.history.append({"from": agreement.state.value, "to": target.value, "at": now, **info})
        del agreement.history[:-_HISTORY]
        agreement.state = target

    def _stale(self, agreement: Agreement, now: float) -> None:
        """Expire a live agreement past its expiry; an expired approval returns it to ``party_accepted``."""
        if agreement.state in _LIVE and now >= agreement.expires_at:
            self._move(agreement, AgreementState.EXPIRED, now, reason="agreement_expired")
            raise NegotiationAgreementError("Agreement expired", code="NEG-1401")
        ref = agreement.approval
        if agreement.state in (AgreementState.PENDING_APPROVAL, AgreementState.AUTHORIZED) and ref is not None and now >= ref.expires_at:
            self._move(agreement, AgreementState.PARTY_ACCEPTED, now, reason="approval_expired")
            agreement.approval = None
            agreement.authority = None

    # ------------------------------------------------------------------ creation and party acceptance
    def create(
        self,
        *,
        session_id: str,
        tenant_id: str,
        offer: Offer,
        parties: Sequence[str],
        mode: str,
        config_fingerprint: str,
        revision: int,
        now: float,
    ) -> Agreement:
        horizon = self._cfg.approval_ttl_seconds
        expires = offer.expires_at if offer.expires_at is not None else now + horizon
        agreement = Agreement(
            agreement_id=new_id("agr"), session_id=session_id, tenant_id=tenant_id, revision=revision, offer=offer.projection(),
            parties=parties, mode=mode, config_fingerprint=config_fingerprint, created_at=now, expires_at=float(expires),
        )
        agreement.history.append({"from": None, "to": AgreementState.PROPOSED.value, "at": now})
        return agreement

    def confirm_acceptances(self, agreement: Agreement, records: Mapping[str, AcceptanceRecord], proposer: str, now: float) -> list[str]:
        """Move to ``party_accepted`` once every party other than the proposer accepted this exact offer.

        Returns the parties still missing; a record for another offer, version or digest is rejected, not ignored.
        """
        self._stale(agreement, now)
        required = [p for p in agreement.parties if p != proposer]
        for party, record in records.items():
            if record.offer_digest != agreement.offer["digest"] or record.offer_version != agreement.offer["version"] or record.offer_id != agreement.offer["offer_id"]:
                raise NegotiationAgreementError("Acceptance does not match the exact agreement terms", context={"party": party})
            agreement.acceptances[party] = {
                "offer_digest": record.offer_digest, "accepted_at": record.accepted_at, "identity_ref": record.identity_ref,
            }
        missing = [p for p in required if p not in agreement.acceptances]
        if not missing and agreement.state is AgreementState.PROPOSED:
            self._move(agreement, AgreementState.PARTY_ACCEPTED, now)
        return missing

    def satisfy_condition(self, agreement: Agreement, condition: str, now: float) -> None:
        """Record a condition as met. This changes the binding, so any earlier approval no longer verifies."""
        self._stale(agreement, now)
        if condition not in agreement.conditions:
            raise NegotiationAgreementError("Unknown condition")
        if agreement.state in (AgreementState.PENDING_APPROVAL, AgreementState.AUTHORIZED):
            raise NegotiationAgreementError("Conditions cannot change while approval is in progress; revoke first")
        agreement.satisfied.add(condition)
        agreement.history.append({"event": "condition_satisfied", "at": now})

    # ------------------------------------------------------------------ authorisation
    def _require_ready(self, agreement: Agreement) -> None:
        if agreement.outstanding:
            raise NegotiationAgreementError("Agreement is partial; unresolved issues remain", context={"outstanding": ",".join(agreement.outstanding)[:60]})
        if set(agreement.conditions) - agreement.satisfied:
            raise NegotiationAgreementError("Agreement has unsatisfied conditions")

    def request_authorization(self, agreement: Agreement, *, now: float, summary: Mapping[str, Any]) -> Agreement:
        self._stale(agreement, now)
        if agreement.state is not AgreementState.PARTY_ACCEPTED:
            raise NegotiationAgreementError("Authorization requires every party to have accepted", context={"state": agreement.state.value})
        self._require_ready(agreement)
        if self._cfg.allow_delegated_mandate and self._mandates is not None:
            ok, reason, ref = self._mandates.verify(agreement.binding())
            if ok:
                agreement.authority = {"type": "delegated_mandate", "reference": ref, "digest": agreement.digest}
                self._move(agreement, AgreementState.AUTHORIZED, now, reason="mandate_verified")
                return agreement
        if self._approvals is None:
            raise NegotiationDependencyError("No Governance approval authority is bound; human approval cannot be requested")
        approval_id, expires = self._approvals.request(agreement.binding(), ttl=self._cfg.approval_ttl_seconds, summary=summary)
        agreement.approval = ApprovalRef(approval_id, agreement.agreement_id, agreement.revision, agreement.digest, now, float(expires))
        self._move(agreement, AgreementState.PENDING_APPROVAL, now, approval=approval_id)
        return agreement

    def authorize(self, agreement: Agreement, *, now: float) -> tuple[Agreement, str]:
        """Check the approval; ``(agreement, reason)`` -- the agreement only advances when it verifies."""
        self._stale(agreement, now)
        if agreement.state is AgreementState.AUTHORIZED:
            return agreement, "ok"
        if agreement.state is not AgreementState.PENDING_APPROVAL or agreement.approval is None or self._approvals is None:
            raise NegotiationAgreementError("No approval is pending for this agreement", context={"state": agreement.state.value})
        ref = agreement.approval
        ok, reason = self._approvals.verify(ref.approval_id, agreement.binding())
        if ok and ref.binding_digest == agreement.digest:
            agreement.authority = {"type": "human_approval", "reference": ref.approval_id, "digest": agreement.digest}
            self._move(agreement, AgreementState.AUTHORIZED, now, approval=ref.approval_id)
            return agreement, "ok"
        if ok:
            reason = "material_change"
        if reason == "approval_pending":
            return agreement, reason
        target = AgreementState.REJECTED if reason == "approval_rejected" else AgreementState.PARTY_ACCEPTED
        self._move(agreement, target, now, reason=reason[:48])
        agreement.approval, agreement.authority = None, None
        return agreement, reason

    # ------------------------------------------------------------------ commitment
    def commit(self, agreement: Agreement, *, now: float) -> Agreement:
        """Reassess, spend the authority and call the effect boundary; never retried automatically."""
        self._stale(agreement, now)
        if agreement.state is not AgreementState.AUTHORIZED or agreement.authority is None:
            raise NegotiationAuthorizationError("Agreement is not authorized for commitment", context={"state": agreement.state.value})
        if self._committer is None:
            raise NegotiationDependencyError("No execution boundary is bound; the agreement cannot be committed externally")
        self._require_ready(agreement)
        binding = agreement.binding()
        if agreement.authority["digest"] != agreement.digest:
            self._move(agreement, AgreementState.PARTY_ACCEPTED, now, reason="material_change")
            agreement.approval, agreement.authority = None, None
            raise NegotiationAuthorizationError("Agreement changed after authorization")
        approval_id = None
        if agreement.authority["type"] == "human_approval":
            approval_id = agreement.authority["reference"]
            ok, reason = self._approvals.verify(approval_id, binding) if self._approvals else (False, "no_approval_port")
            if not ok:
                self._move(agreement, AgreementState.PARTY_ACCEPTED, now, reason=reason[:48])
                agreement.approval, agreement.authority = None, None
                raise NegotiationAuthorizationError("Approval no longer valid", context={"reason": reason[:48]})
            self._approvals.consume(approval_id, binding)
        else:
            ok, reason, _ = self._mandates.verify(binding) if self._mandates else (False, "no_mandate_port", None)
            if not ok:
                self._move(agreement, AgreementState.PARTY_ACCEPTED, now, reason=reason[:48])
                agreement.authority = None
                raise NegotiationAuthorizationError("Mandate no longer valid", context={"reason": reason[:48]})
        key = self.idempotency_key(agreement)
        try:
            receipt = self._committer.commit(binding, approval_id=approval_id, idempotency_key=key)
        except NegotiationError:
            raise
        except Exception as exc:  # the effect may or may not have happened
            self._move(agreement, AgreementState.COMMIT_UNKNOWN, now, reason="dispatch_exception")
            raise NegotiationAuthorizationError("Commitment outcome is unknown; reconcile before any retry", code="NEG-1411", cause=exc) from exc
        if receipt.outcome == "committed":
            agreement.commit_reference = receipt.reference
            self._move(agreement, AgreementState.COMMITTED, now, reference=receipt.reference)
        elif receipt.outcome == "failed":
            self._move(agreement, AgreementState.PARTY_ACCEPTED, now, reason="commit_failed")
            agreement.approval, agreement.authority = None, None
        else:
            self._move(agreement, AgreementState.COMMIT_UNKNOWN, now, reason="outcome_unknown")
        return agreement

    @staticmethod
    def idempotency_key(agreement: Agreement) -> str:
        return identifier(f"neg-commit-{agreement.digest[:40]}", "idempotency_key")

    def reconcile(self, agreement: Agreement, *, now: float) -> Agreement:
        """Resolve ``commit_unknown`` from the execution journal; without evidence nothing changes."""
        if agreement.state is not AgreementState.COMMIT_UNKNOWN:
            raise NegotiationAgreementError("Only an unknown commitment can be reconciled", context={"state": agreement.state.value})
        if self._committer is None:
            raise NegotiationDependencyError("No execution boundary is bound")
        observed = self._committer.inspect(agreement.agreement_id, self.idempotency_key(agreement))
        if observed == "committed":
            self._move(agreement, AgreementState.COMMITTED, now, reason="reconciled")
        elif observed == "failed":
            self._move(agreement, AgreementState.PARTY_ACCEPTED, now, reason="reconciled_failed")
            agreement.approval, agreement.authority = None, None
        return agreement

    # ------------------------------------------------------------------ terminal exits
    def close(self, agreement: Agreement, target: AgreementState, *, now: float, reason: str) -> Agreement:
        """Reject, withdraw or revoke; revoking an issued approval is Governance's act and is not performed here."""
        if target not in (AgreementState.REJECTED, AgreementState.WITHDRAWN, AgreementState.REVOKED, AgreementState.EXPIRED):
            raise NegotiationAgreementError("Not a closing state")
        self._move(agreement, target, now, reason=reason[:48])
        agreement.authority = None
        return agreement


# --------------------------------------------------------------------------- Governance / Execution adapters
class OversightApprovalPort:
    """Binds a human approval to one exact agreement through the existing ``OversightManager``.

    The approval is bound to a ``ProcessingContext`` whose attributes carry the agreement digest, so
    ``OversightManager.verify`` fails with ``material_change`` if any bound field differs.  The
    requester identity is supplied by the trusted runtime; this adapter never authenticates anyone.
    """

    def __init__(self, manager: Any, requester: Any, *, tenant_id: str | None = None, agent_id: str | None = None) -> None:
        for name in ("request_approval", "verify", "consume"):
            if not callable(getattr(manager, name, None)):
                raise NegotiationDependencyError("Approval manager lacks the required interface", context={"missing": name})
        self._manager, self._requester, self._tenant, self._agent = manager, requester, tenant_id, agent_id

    def _context(self, binding: Mapping[str, Any]) -> Any:
        from src.agents.governance.processing_context import Confidentiality, DataClass, Operation, ProcessingContext

        return ProcessingContext(
            operation=Operation.EXECUTE,
            purpose="negotiation_agreement_commitment",
            data_class=DataClass.UNCLASSIFIED,
            confidentiality=Confidentiality.CONFIDENTIAL,
            tenant_id=binding["tenant_id"],
            resource=f"negotiation:agreement:{binding['agreement_id']}",
            capability="negotiation.commit_agreement",
            recipients=tuple(binding["parties"]),
            identity=self._requester,
            agent_id=self._agent,
            significant_effect=True,
            attributes={"agreement_digest": digest(binding), "agreement_revision": binding["revision"], "offer_digest": binding["offer_digest"]},
        )

    def request(self, binding: Mapping[str, Any], *, ttl: int, summary: Mapping[str, Any]) -> tuple[str, float]:
        from src.agents.governance.human_oversight import DecisionDossier
        import time

        dossier = DecisionDossier(
            summary=f"Binding negotiated agreement {binding['agreement_id']} between {', '.join(binding['parties'])}",
            evidence_refs=(f"offer:{binding['offer_digest']}", f"session:{binding['session_id']}", f"config:{binding['config_fingerprint'][:16]}"),
            uncertainty="Utility estimates and counterpart beliefs are uncertain; only the stated terms are exact.",
            alternatives=("decline to commit", "continue negotiating", "request changes"),
            risks=("binding external commitment", "terms cannot be changed after commitment"),
            limitations=("no legal review performed", "analysis is advisory", f"terms: {sorted(binding['terms'].items())}"[:240]),
            explanation=str(summary.get("explanation", ""))[:400],
        )
        approval_id = self._manager.request_approval(self._context(binding), dossier, self._requester, ttl=float(ttl))
        return approval_id, time.time() + min(float(ttl), float(getattr(self._manager, "max_approval_ttl", ttl)))

    def verify(self, approval_id: str, binding: Mapping[str, Any]) -> tuple[bool, str]:
        return self._manager.verify(approval_id, self._context(binding))

    def consume(self, approval_id: str, binding: Mapping[str, Any]) -> None:
        self._manager.consume(approval_id, self._context(binding))


class GatewayCommitPort:
    """Commits through the existing Execution ``CommandGateway`` (durable idempotent journal, INDETERMINATE outcome)."""

    def __init__(self, gateway: Any, request_context: Any, *, operation: str, principal: str) -> None:
        if not callable(getattr(gateway, "execute", None)) or not callable(getattr(gateway, "inspect", None)):
            raise NegotiationDependencyError("Command gateway lacks the required interface")
        self._gateway, self._context, self._operation, self._principal = gateway, request_context, operation, identifier(principal, "principal")

    def commit(self, binding: Mapping[str, Any], *, approval_id: str | None, idempotency_key: str) -> CommitReceipt:
        from src.agents.execution.command_gateway import Command, Outcome

        resource = f"negotiation:agreement:{binding['agreement_id']}"
        command = Command(
            command_id=new_id("cmd"), idempotency_key=idempotency_key, operation=self._operation, resource=resource,
            parameters={"binding": dict(binding), "approval_id": approval_id}, trace_id=binding["session_id"],
        )
        result = self._gateway.execute(command, request_context=self._context)
        if result.status in (Outcome.SUCCEEDED, Outcome.COMMITTED):
            return CommitReceipt("committed", result.command_id, result.reason)
        if result.status in (Outcome.DENIED, Outcome.REJECTED, Outcome.FAILED):
            return CommitReceipt("failed", result.command_id, result.reason_code or result.reason)
        return CommitReceipt("unknown", result.command_id, result.status.value)

    def inspect(self, agreement_id: str, idempotency_key: str) -> str | None:
        from src.agents.execution.command_gateway import Outcome

        status = self._gateway.inspect(self._principal, f"negotiation:agreement:{agreement_id}", idempotency_key)
        if status in (Outcome.SUCCEEDED, Outcome.COMMITTED):
            return "committed"
        return "failed" if status in (Outcome.FAILED, Outcome.DENIED, Outcome.REJECTED) else None


__all__ = [
    "Agreement", "AgreementManager", "ApprovalPort", "CommitPort", "CommitReceipt", "GatewayCommitPort", "MandatePort",
    "OversightApprovalPort",
]

"""Domain message semantics: who may do what, when, to which exact offer.

Pure state-transition rules over :class:`NegotiationSession`; no transport, no cryptography, no
persistence.  Inbound offers and messages are *untrusted data*: this module validates them against
the session's domain, membership, turn, version, expiry and exact content digest, and never
interprets free text as an instruction.

Rules
-----
* **Membership and roles** -- only listed parties propose, accept or decline; a neutral mediator may
  propose packages to all parties but can never accept for anyone.  The proposer is never a
  recipient of its own offer and cannot accept it.
* **Turn** -- with exactly two parties offers alternate (any party may open); with more parties any
  member may propose to any non-empty subset of the others (default: all others).
* **Versions** -- each offer gets version ``current + 1``; ``expected_version`` must match, otherwise
  the request is stale.  A new offer supersedes the previous one and clears its acceptances.
* **Exactness** -- an acceptance must reproduce the offer id, version *and* canonical digest.
  Offers may be partial (unassigned issues are listed as ``outstanding``) and conditional.
* **Idempotency** -- a repeated ``idempotency_key`` with the same request returns the stored outcome;
  with a different request it is a replay violation.
* **Unanimity** -- the session is ``agreed`` only when *every* recipient of a complete offer accepted
  it; nothing is inferred from silence.
* **No deal** -- exhausting the rounds, a final rejection and withdrawal are valid outcomes, not errors.
* **Identity** -- in ``represented_party`` and ``neutral_mediator`` modes an acceptance needs an
  ``identity_ref`` bound by the trusted host; callers cannot supply it for themselves.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Sequence
from typing import Any

from .negotiation_session import NegotiationSession, offer_from_dict, offer_to_dict
from .negotiation_types import AcceptanceRecord, NegotiationMode, NegotiationSettings, Offer, SessionStatus
from .utils.negotiation_errors import (
    NegotiationAuthorizationError,
    NegotiationProtocolError,
    NegotiationStaleRevisionError,
    NegotiationValidationError,
)
from .utils.negotiation_helpers import canonical_json, digest, identifier, integer, new_id, sequence

_IDENTITY_MODES = (NegotiationMode.REPRESENTED_PARTY, NegotiationMode.NEUTRAL_MEDIATOR)
_AGREEMENT_PENDING = "Close the pending agreement before changing terms"


class NegotiationProtocol:
    def __init__(self, settings: NegotiationSettings) -> None:
        self._cfg = settings.protocol

    # ------------------------------------------------------------------ envelope checks
    def check_size(self, payload: Any, limit: int | None = None) -> None:
        bound = min(limit or self._cfg.max_message_bytes, self._cfg.max_message_bytes)
        if len(canonical_json(payload)) > bound:
            raise NegotiationValidationError("Message exceeds the maximum size", context={"maximum": bound})

    @staticmethod
    def _guard_agreement(session: NegotiationSession) -> None:
        agreement = session.agreement
        if agreement is not None and agreement.state.value not in {"rejected", "expired", "withdrawn", "revoked"}:
            raise NegotiationProtocolError(_AGREEMENT_PENDING, context={"state": agreement.state.value})

    # ------------------------------------------------------------------ propose
    def propose(
        self,
        session: NegotiationSession,
        proposer: str,
        terms: Any,
        *,
        now: float,
        recipients: Sequence[str] | None = None,
        conditions: Sequence[str] = (),
        ttl: int | None = None,
        idempotency_key: str | None = None,
        expected_version: int | None = None,
        correlation_id: str | None = None,
    ) -> tuple[Offer | None, bool]:
        """Record a new offer. Returns ``(offer, replayed)``; ``offer`` is ``None`` when the rounds ran out (no deal)."""
        session.require_open(now)
        proposer = session.require_member(proposer)
        key = identifier(idempotency_key, "idempotency_key") if idempotency_key is not None else None
        request = {
            "op": "propose", "proposer": proposer, "terms": terms, "recipients": sorted(recipients) if recipients is not None else None,
            "conditions": list(conditions), "ttl": ttl, "expected_version": expected_version,
        }
        self.check_size(request)
        request_digest = digest(request)
        stored = session.replayed(key, request_digest)
        if stored is not None:
            return offer_from_dict(stored["offer"], session.domain), True
        session.admit(proposer, now)
        if expected_version is not None and integer(expected_version, 0, 10**9, "expected_version") != session.version:
            raise NegotiationStaleRevisionError("Offer was made against a superseded version", context={"expected": expected_version, "current": session.version})
        is_mediator = proposer == session.mediator
        if is_mediator and session.mode is not NegotiationMode.NEUTRAL_MEDIATOR:
            raise NegotiationProtocolError("Only a neutral mediator session accepts mediator proposals")
        if len(session.parties) == 2 and session.turn is not None and not is_mediator and proposer != session.turn:
            raise NegotiationProtocolError("It is not this party's turn", context={"party": proposer})
        self._guard_agreement(session)
        if session.round >= session.max_rounds:
            session.close(SessionStatus.NO_DEAL, now, "rounds_exhausted")
            session.bump()
            return None, False
        targets = self._recipients(session, proposer, recipients, is_mediator)
        checked = session.domain.terms(terms, partial=True)
        violated = session.domain.violations(checked)
        if violated:
            raise NegotiationValidationError("Offer violates domain constraints", context={"constraints": ",".join(violated)[:60]})
        notes = tuple(identifier(c, "condition") for c in sequence(list(conditions), 0, self._cfg.max_conditions, "conditions"))
        if len(set(notes)) != len(notes):
            raise NegotiationValidationError("Duplicate condition")
        lifetime = integer(ttl if ttl is not None else self._cfg.max_offer_ttl_seconds, 1, self._cfg.max_offer_ttl_seconds, "ttl")
        expires = min(now + lifetime, session.expires_at)
        offer = Offer(
            offer_id=new_id("off"), session_id=session.session_id, version=session.version + 1, proposer=proposer, recipients=targets,
            terms=checked, conditions=notes, outstanding=tuple(n for n in session.domain.names if n not in checked), expires_at=expires,
            idempotency_key=key, correlation_id=correlation_id,
        )
        session.version, session.round = offer.version, session.round + 1
        session.current_offer = offer
        session.acceptances.clear()
        session.declined.clear()
        session.turn = None if len(session.parties) != 2 or is_mediator else next(p for p in session.parties if p != proposer)
        session.offer_log.append({"version": offer.version, "proposer": proposer, "digest": offer.digest, "round": session.round, "terms": dict(offer.terms)})
        session.bump()
        session.record("offer", proposer, now, version=offer.version, digest=offer.digest)
        session.remember(key, request_digest, {"offer": offer_to_dict(offer)})
        return offer, False

    @staticmethod
    def _recipients(session: NegotiationSession, proposer: str, recipients: Sequence[str] | None, is_mediator: bool) -> tuple[str, ...]:
        everyone = tuple(p for p in session.parties if p != proposer)
        if recipients is None:
            return everyone
        if is_mediator:
            raise NegotiationProtocolError("A mediator proposal goes to every party")
        chosen = tuple(sorted({identifier(r, "recipient") for r in sequence(list(recipients), 1, len(everyone), "recipients")}))
        if not set(chosen) <= set(everyone):
            raise NegotiationProtocolError("Recipients must be other parties of the session")
        return chosen

    # ------------------------------------------------------------------ accept / reject / withdraw
    def _current(self, session: NegotiationSession, offer_id: str, version: int) -> Offer:
        offer = session.current_offer
        if offer is None:
            raise NegotiationProtocolError("There is no offer to respond to")
        if offer.offer_id != offer_id or offer.version != version:
            raise NegotiationStaleRevisionError("Response refers to a superseded or unknown offer", context={"current": offer.version})
        return offer

    def accept(
        self,
        session: NegotiationSession,
        party: str,
        *,
        offer_id: str,
        version: int,
        offer_digest: str,
        now: float,
        identity_ref: str | None = None,
    ) -> tuple[AcceptanceRecord, bool]:
        """Record a party's acceptance of the exact current offer. Returns ``(record, newly_recorded)``."""
        session.require_open(now)
        party = session.require_member(party)
        session.admit(party, now)
        offer = self._current(session, identifier(offer_id, "offer_id"), integer(version, 1, 10**9, "version"))
        if party == session.mediator:
            raise NegotiationProtocolError("A mediator cannot accept on behalf of a party")
        if party not in offer.recipients:
            raise NegotiationProtocolError("Only a recipient of the offer can accept it", context={"party": party})
        if offer.expires_at is not None and now >= offer.expires_at:
            raise NegotiationProtocolError("Offer has expired")
        if offer_digest != offer.digest:
            raise NegotiationProtocolError("Acceptance does not match the exact offer content")
        if session.declined.get(party) == offer.version:
            raise NegotiationProtocolError("Party already declined this offer version")
        if session.mode in _IDENTITY_MODES and not identity_ref:
            raise NegotiationAuthorizationError("Acceptance requires an identity bound by the trusted host")
        existing = session.acceptances.get(party)
        if existing is not None:
            return existing, False
        record = AcceptanceRecord(party, offer.offer_id, offer.version, offer.digest, now, identity_ref)
        session.acceptances[party] = record
        session.bump()
        session.record("accept", party, now, version=offer.version)
        if offer.complete and set(offer.recipients) <= set(session.acceptances):
            session.close(SessionStatus.AGREED, now, "all_recipients_accepted")
        return record, True

    def reject(self, session: NegotiationSession, party: str, *, offer_id: str, version: int, now: float, final: bool = False) -> None:
        session.require_open(now)
        party = session.require_member(party)
        session.admit(party, now)
        offer = self._current(session, identifier(offer_id, "offer_id"), integer(version, 1, 10**9, "version"))
        if party not in offer.recipients:
            raise NegotiationProtocolError("Only a recipient of the offer can decline it")
        if party in session.acceptances:
            raise NegotiationProtocolError("Party already accepted this offer version")
        session.declined[party] = offer.version
        session.bump()
        session.record("reject", party, now, version=offer.version, final=bool(final))
        if final:
            session.close(SessionStatus.NO_DEAL, now, "rejected_final")

    def withdraw(self, session: NegotiationSession, party: str, *, now: float) -> None:
        session.require_open(now)
        party = session.require_member(party)
        session.close(SessionStatus.WITHDRAWN, now, f"withdrawn_by_{party}"[:64])
        session.bump()

    def cancel(self, session: NegotiationSession, *, now: float, reason: str) -> None:
        """Host-initiated cancellation (not a party act)."""
        session.require_open(now)
        session.close(SessionStatus.CANCELLED, now, reason)
        session.bump()


__all__ = ["NegotiationProtocol"]

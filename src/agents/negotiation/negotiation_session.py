"""Negotiation session state and lifecycle invariants.

A session is the single owner of: its pinned configuration snapshot, membership and roles, issue
domain, deadline, current offer, bounded history, per-party acceptances, own preference profile,
counterpart evidence and (at most one) agreement record.  All mutation happens while holding
``session.lock`` and bumps ``revision`` so callers can detect stale views.  Persistence is delegated
to ``negotiation_memory``; this module only produces and consumes JSON-safe snapshots.

The configuration revision is pinned at creation (the full validated configuration is embedded in
the snapshot), so a configuration reload or an application restart cannot silently change the
semantics of a running negotiation.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import asdict
from threading import RLock
from typing import Any

from .modules.opponent_model import OpponentModel
from .modules.preference_model import PreferenceModel
from .negotiation_agreement import Agreement
from .negotiation_types import (
    AcceptanceRecord,
    IssueDomain,
    NegotiationMode,
    NegotiationSettings,
    Offer,
    RuntimeLimits,
    SessionStatus,
)
from .utils.negotiation_errors import (
    NegotiationBudgetError,
    NegotiationPersistenceError,
    NegotiationProtocolError,
    NegotiationReplayError,
)
from .utils.negotiation_helpers import digest, identifier, terms_projection

SNAPSHOT_SCHEMA = "slai.negotiation.session.v1"
_RATE_WINDOW_SECONDS = 60.0


def offer_to_dict(offer: Offer) -> dict[str, Any]:
    return {
        "offer_id": offer.offer_id, "session_id": offer.session_id, "version": offer.version, "proposer": offer.proposer,
        "recipients": list(offer.recipients), "terms": terms_projection(offer.terms), "conditions": list(offer.conditions),
        "outstanding": list(offer.outstanding), "expires_at": offer.expires_at, "idempotency_key": offer.idempotency_key,
        "correlation_id": offer.correlation_id,
    }


def offer_from_dict(raw: Mapping[str, Any], domain: IssueDomain) -> Offer:
    return Offer(
        offer_id=raw["offer_id"], session_id=raw["session_id"], version=int(raw["version"]), proposer=raw["proposer"],
        recipients=tuple(raw["recipients"]), terms=domain.terms(raw["terms"], partial=True), conditions=tuple(raw["conditions"]),
        outstanding=tuple(raw["outstanding"]), expires_at=raw["expires_at"], idempotency_key=raw.get("idempotency_key"),
        correlation_id=raw.get("correlation_id"),
    )


class NegotiationSession:
    def __init__(
        self,
        *,
        session_id: str,
        tenant_id: str,
        mode: NegotiationMode,
        parties: tuple[str, ...],
        self_party: str | None,
        mediator: str | None,
        domain: IssueDomain,
        settings: NegotiationSettings,
        now: float,
        lifetime: int,
        max_rounds: int,
        seed: int,
        correlation_id: str | None = None,
    ) -> None:
        self.lock = RLock()
        self.session_id, self.tenant_id, self.mode = session_id, tenant_id, mode
        self.parties = tuple(sorted(parties))
        self.self_party, self.mediator = self_party, mediator
        self.domain, self.settings = domain, settings
        self.created_at, self.expires_at = now, now + lifetime
        self.max_rounds, self.seed, self.correlation_id = max_rounds, seed, correlation_id
        self.status = SessionStatus.OPEN
        self.close_reason: str | None = None
        self.revision = 0
        self.round = 0                                   # offers made so far
        self.version = 0                                 # version of the current offer
        self.turn: str | None = None                     # bilateral alternating offers: whose move it is
        self.current_offer: Offer | None = None
        self.acceptances: dict[str, AcceptanceRecord] = {}
        self.declined: dict[str, int] = {}               # party -> offer version it declined
        self.offer_log: deque[dict[str, Any]] = deque(maxlen=settings.protocol.history_limit)
        self.history: deque[dict[str, Any]] = deque(maxlen=settings.protocol.history_limit)
        self.idempotency: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
        self.activity: dict[str, deque[float]] = {}
        self.prefs_raw: dict[str, Any] | None = None
        self.prefs: PreferenceModel | None = None
        self.opponents: dict[str, OpponentModel] = {}
        self.agreement: Agreement | None = None
        self.delivery: dict[str, str] = {}
        self.strategy: dict[str, str] = {}               # per-session overrides: bidding profile / acceptance rule
        self.experience_recorded = False                 # outcome record handed to memory (at most once)

    # ------------------------------------------------------------------ membership
    @property
    def counterparts(self) -> tuple[str, ...]:
        return tuple(p for p in self.parties if p != self.self_party)

    def require_member(self, party: str) -> str:
        party = identifier(party, "party")
        if party not in self.parties and party != self.mediator:
            raise NegotiationProtocolError("Sender is not a participant of this session", context={"party": party})
        return party

    def set_preferences(self, raw: Mapping[str, Any]) -> PreferenceModel:
        model = PreferenceModel.parse(self.domain, raw, self.settings)
        self.prefs_raw, self.prefs = dict(raw), model
        return model

    def opponent(self, party: str) -> OpponentModel:
        if party not in self.opponents:
            self.opponents[party] = OpponentModel(self.domain, self.settings)
        return self.opponents[party]

    # ------------------------------------------------------------------ lifecycle
    def expire_if_due(self, now: float) -> None:
        if self.status is SessionStatus.OPEN and now >= self.expires_at:
            self.close(SessionStatus.EXPIRED, now, "deadline_passed")

    def require_open(self, now: float) -> None:
        self.expire_if_due(now)
        if self.status is not SessionStatus.OPEN:
            raise NegotiationProtocolError("Session is not open", context={"status": self.status.value})

    def close(self, status: SessionStatus, now: float, reason: str) -> None:
        if not status.terminal:
            raise NegotiationProtocolError("Not a closing status")
        if self.status.terminal:
            return
        self.status, self.close_reason = status, reason[:64]
        self.record("closed", None, now, status=status.value, reason=reason[:64])

    def bump(self) -> int:
        self.revision += 1
        return self.revision

    def record(self, event: str, party: str | None, now: float, **info: Any) -> None:
        self.history.append({"seq": self.revision, "event": event, "party": party, "at": now, **info})

    # ------------------------------------------------------------------ admission control
    def admit(self, party: str, now: float) -> None:
        """Per-party event rate limit (sliding one-minute window)."""
        window = self.activity.setdefault(party, deque())
        while window and now - window[0] > _RATE_WINDOW_SECONDS:
            window.popleft()
        if len(window) >= self.settings.protocol.max_events_per_party_per_minute:
            raise NegotiationBudgetError("Event rate limit exceeded", context={"party": party})
        window.append(now)

    def replayed(self, key: str | None, request_digest: str) -> dict[str, Any] | None:
        """Stored result for an already-processed idempotency key; a key reused for a different request is an error."""
        if key is None or key not in self.idempotency:
            return None
        stored_digest, result = self.idempotency[key]
        if stored_digest != request_digest:
            raise NegotiationReplayError("Idempotency key was already used for a different request")
        return result

    def remember(self, key: str | None, request_digest: str, result: dict[str, Any]) -> None:
        if key is None:
            return
        self.idempotency[key] = (request_digest, result)
        while len(self.idempotency) > self.settings.protocol.idempotency_window:
            self.idempotency.popitem(last=False)

    # ------------------------------------------------------------------ views
    def view(self) -> dict[str, Any]:
        """Public status: membership, deadline and offer metadata -- never preferences or beliefs."""
        return {
            "session_id": self.session_id,
            "mode": self.mode.value,
            "status": self.status.value,
            "close_reason": self.close_reason,
            "revision": self.revision,
            "parties": list(self.parties),
            "mediator": self.mediator,
            "round": self.round,
            "max_rounds": self.max_rounds,
            "turn": self.turn,
            "expires_at": self.expires_at,
            "config_revision": self.settings.revision,
            "domain": {"issues": list(self.domain.names), "fingerprint": self.domain.fingerprint},
            "current_offer": None if self.current_offer is None else self.current_offer.projection(),
            "accepted_by": sorted(self.acceptances),
            "agreement": None if self.agreement is None else {"agreement_id": self.agreement.agreement_id, "state": self.agreement.state.value, "kind": self.agreement.kind},
            "preferences_complete": None if self.prefs is None else self.prefs.complete,
            "strategy": dict(self.strategy),
        }

    # ------------------------------------------------------------------ persistence
    def snapshot(self) -> dict[str, Any]:
        """JSON-safe state for protected memory. Contains private preferences: store only in scoped secure memory."""
        limits = asdict(self.settings.limits)
        return {
            "schema": SNAPSHOT_SCHEMA,
            "session_id": self.session_id, "tenant_id": self.tenant_id, "mode": self.mode.value,
            "parties": list(self.parties), "self_party": self.self_party, "mediator": self.mediator,
            "domain": self.domain.spec(), "config": self.settings.values.as_dict(), "limits": limits,
            "config_fingerprint": self.settings.fingerprint,
            "created_at": self.created_at, "expires_at": self.expires_at, "max_rounds": self.max_rounds, "seed": self.seed,
            "correlation_id": self.correlation_id, "status": self.status.value, "close_reason": self.close_reason,
            "revision": self.revision, "round": self.round, "version": self.version, "turn": self.turn,
            "current_offer": None if self.current_offer is None else offer_to_dict(self.current_offer),
            "acceptances": {k: asdict(v) for k, v in self.acceptances.items()},
            "declined": dict(self.declined),
            "offer_log": list(self.offer_log), "history": list(self.history),
            "idempotency": [[k, d, r] for k, (d, r) in self.idempotency.items()],
            "prefs": self.prefs_raw,
            "opponents": {k: v.export() for k, v in self.opponents.items()},
            "agreement": None if self.agreement is None else self.agreement.snapshot(),
            "delivery": dict(self.delivery),
            "strategy": dict(self.strategy),
            "experience_recorded": self.experience_recorded,
        }

    @classmethod
    def restore(cls, raw: Mapping[str, Any]) -> "NegotiationSession":
        """Rebuild a session from its snapshot under the *pinned* configuration; any inconsistency is an error."""
        try:
            if raw.get("schema") != SNAPSHOT_SCHEMA:
                raise NegotiationPersistenceError("Unsupported session snapshot schema")
            settings = NegotiationSettings.from_mapping(raw["config"], RuntimeLimits(**raw["limits"]))
            if settings.fingerprint != raw["config_fingerprint"]:
                raise NegotiationPersistenceError("Pinned configuration does not match its fingerprint")
            domain = IssueDomain.parse(raw["domain"], settings)
            session = cls(
                session_id=raw["session_id"], tenant_id=raw["tenant_id"], mode=NegotiationMode(raw["mode"]),
                parties=tuple(raw["parties"]), self_party=raw["self_party"], mediator=raw["mediator"], domain=domain,
                settings=settings, now=float(raw["created_at"]), lifetime=0, max_rounds=int(raw["max_rounds"]),
                seed=int(raw["seed"]), correlation_id=raw["correlation_id"],
            )
            session.expires_at = float(raw["expires_at"])
            session.status, session.close_reason = SessionStatus(raw["status"]), raw["close_reason"]
            session.revision, session.round, session.version, session.turn = int(raw["revision"]), int(raw["round"]), int(raw["version"]), raw["turn"]
            session.current_offer = None if raw["current_offer"] is None else offer_from_dict(raw["current_offer"], domain)
            session.acceptances = {k: AcceptanceRecord(**v) for k, v in raw["acceptances"].items()}
            session.declined = {k: int(v) for k, v in raw["declined"].items()}
            session.offer_log.extend(raw["offer_log"])
            session.history.extend(raw["history"])
            for key, request_digest, result in raw["idempotency"]:
                session.idempotency[key] = (request_digest, result)
            if raw["prefs"] is not None:
                session.set_preferences(raw["prefs"])
            for party, evidence in raw["opponents"].items():
                session.opponent(party).load(evidence)
            session.agreement = None if raw["agreement"] is None else Agreement.from_snapshot(raw["agreement"])
            session.delivery = dict(raw["delivery"])
            session.strategy = dict(raw["strategy"])
            session.experience_recorded = bool(raw["experience_recorded"])
            return session
        except NegotiationPersistenceError:
            raise
        except Exception as exc:
            raise NegotiationPersistenceError("Session snapshot could not be restored", cause=exc) from exc

    @property
    def fingerprint(self) -> str:
        return digest({"session": self.session_id, "domain": self.domain.fingerprint, "config": self.settings.fingerprint})


__all__ = ["NegotiationSession", "SNAPSHOT_SCHEMA", "offer_from_dict", "offer_to_dict"]

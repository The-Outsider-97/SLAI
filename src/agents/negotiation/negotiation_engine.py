"""Domain façade of the Negotiation subsystem.

Composes the strategy modules, protocol, agreement lifecycle, memory adapter and outcome analysis
behind one typed, dictionary-in/dictionary-out interface.  It loads and validates the subsystem's own
configuration (the agent never sees it), pins the configuration revision per session, serialises each
session's mutations, and orchestrates *one bounded step per call* -- there is no outer loop.

Modes
-----
``advisory`` (default) and ``simulation`` evaluate and recommend; nothing is sent and nothing is
committed.  ``represented_party`` and ``neutral_mediator`` add identity-bound acceptances and (only
when ``external.enabled`` and trusted ports are bound) delivery through the sender-bound
``AgentCommunication``.  Binding commitments are only possible in ``represented_party`` mode through
the Governance approval and Execution boundary ports bound by the trusted runtime; see
``negotiation_agreement``.

Trusted bindings (``bind_trusted_runtime``) come from the host composition root, never from request
data: communication, approval authority, execution boundary, delegated-mandate verifier, identity
resolver and clock.
"""
from __future__ import annotations

__version__ = "2.4.0"

import time

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import RLock
from typing import Any

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from .modules.acceptance_strategy import AcceptanceStrategy
from .modules.bargaining_engine import BargainingEngine
from .modules.bidding_strategy import Bid, BiddingStrategy
from .modules.coalition_engine import CoalitionEngine
from .modules.mediation_engine import MediationEngine
from .modules.preference_model import PreferenceModel
from .negotiation_agreement import AgreementManager, ApprovalPort, CommitPort, MandatePort
from .negotiation_analysis import OutcomeAnalyzer
from .negotiation_memory import NegotiationMemory
from .negotiation_protocol import NegotiationProtocol
from .negotiation_session import NegotiationSession
from .negotiation_types import (
    AgreementState,
    DecisionKind,
    IssueDomain,
    NegotiationMode,
    NegotiationSettings,
    Offer,
    RuntimeLimits,
    SessionStatus,
    StrategyDecision,
)
from .utils.config_loader import load_global_config
from .utils.negotiation_errors import (
    NegotiationAgreementError,
    NegotiationAuthorizationError,
    NegotiationBudgetError,
    NegotiationDependencyError,
    NegotiationError,
    NegotiationProtocolError,
    NegotiationStaleRevisionError,
    NegotiationTimeoutError,
    NegotiationValidationError,
)
from .utils.negotiation_helpers import digest, fields, identifier, integer, new_id, one_of, sequence

logger = get_logger("Negotiation Engine")
printer = PrettyPrinter()

_BIDDING = ("hardline", "linear", "boulware", "conceder", "time_dependent")
_ACCEPTANCE = ("ac_next", "ac_const", "ac_time", "ac_combi")
_DEFAULT_TENANT = "default"
_COMMIT_MODES = (NegotiationMode.REPRESENTED_PARTY,)


@dataclass(frozen=True)
class _Kit:
    """Strategy and lifecycle components built for one pinned configuration revision."""

    protocol: NegotiationProtocol
    bidding: BiddingStrategy
    acceptance: AcceptanceStrategy
    bargaining: BargainingEngine
    mediation: MediationEngine
    coalition: CoalitionEngine
    analyzer: OutcomeAnalyzer
    agreements: AgreementManager


class NegotiationEngine:
    def __init__(
        self,
        *,
        memory_store: Any = None,
        limits: RuntimeLimits | None = None,
        settings: NegotiationSettings | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """``settings`` is for hosts and tests that already hold a validated snapshot; by default the subsystem loads its own."""
        self._limits = limits or RuntimeLimits()
        self._settings = settings or NegotiationSettings.from_mapping(load_global_config(), self._limits)
        self._memory = NegotiationMemory(self._settings, memory_store)
        self._clock = clock
        self._sessions: dict[tuple[str, str], NegotiationSession] = {}
        self._registry_lock = RLock()
        self._kits: dict[str, _Kit] = {}
        self._communication: Any = None
        self._approvals: ApprovalPort | None = None
        self._committer: CommitPort | None = None
        self._mandates: MandatePort | None = None
        self._identity: Callable[[str, str], str | None] | None = None
        logger.info("Negotiation engine ready | config=%s | persistence=%s", self._settings.revision, self._memory.enabled)

    # ------------------------------------------------------------------ trusted runtime
    def bind_trusted_runtime(
        self,
        *,
        communication: Any = None,
        approvals: ApprovalPort | None = None,
        committer: CommitPort | None = None,
        mandates: MandatePort | None = None,
        identity_resolver: Callable[[str, str], str | None] | None = None,
        memory_store: Any = None,
    ) -> None:
        """Called by the composition root only. ``identity_resolver(session_id, party)`` returns the host-verified
        identity reference of the party whose message is being processed, or ``None``. Ports that are not passed keep
        their existing binding."""
        if communication is not None and not callable(getattr(communication, "send", None)):
            raise NegotiationDependencyError("Communication binding lacks send()")
        # Binding is additive: a port that is not supplied keeps its current binding, so a partial re-bind can never
        # silently unbind an approval authority or identity resolver.
        self._communication = communication if communication is not None else self._communication
        self._approvals = approvals if approvals is not None else self._approvals
        self._committer = committer if committer is not None else self._committer
        self._mandates = mandates if mandates is not None else self._mandates
        self._identity = identity_resolver if identity_resolver is not None else self._identity
        if memory_store is not None:
            self._memory = NegotiationMemory(self._settings, memory_store)
        self._kits.clear()

    @property
    def settings(self) -> NegotiationSettings:
        return self._settings

    def reload(self) -> str:
        """Load the subsystem configuration again for *new* sessions; running sessions keep their pinned revision."""
        self._settings = NegotiationSettings.from_mapping(load_global_config(), self._limits)
        self._memory = NegotiationMemory(self._settings, self._memory.store)
        return self._settings.revision

    def _kit(self, settings: NegotiationSettings) -> _Kit:
        kit = self._kits.get(settings.fingerprint)
        if kit is None:
            bargaining = BargainingEngine(settings)
            kit = _Kit(
                NegotiationProtocol(settings), BiddingStrategy(settings), AcceptanceStrategy(settings), bargaining,
                MediationEngine(settings, bargaining), CoalitionEngine(settings), OutcomeAnalyzer(settings, bargaining),
                AgreementManager(settings, approvals=self._approvals, committer=self._committer, mandates=self._mandates),
            )
            self._kits[settings.fingerprint] = kit
        return kit

    # ------------------------------------------------------------------ session access
    @staticmethod
    def _tenant(request: Mapping[str, Any]) -> str:
        return identifier(request.get("tenant_id", _DEFAULT_TENANT), "tenant_id")

    def _lookup(self, tenant: str, session_id: str) -> NegotiationSession:
        key = (tenant, session_id)
        with self._registry_lock:
            session = self._sessions.get(key)
        if session is None:
            session = self._memory.load_session(tenant, session_id)
            if session is None:
                raise NegotiationProtocolError("Unknown session")
            with self._registry_lock:
                session = self._sessions.setdefault(key, session)
        return session

    @contextmanager
    def _session(self, request: Mapping[str, Any], *, mutate: bool = True) -> Iterator[NegotiationSession]:
        tenant = self._tenant(request)
        session = self._lookup(tenant, identifier(request.get("session_id"), "session_id"))
        with session.lock:
            expected = request.get("expected_revision")
            if expected is not None and integer(expected, 0, 10**12, "expected_revision") != session.revision:
                raise NegotiationStaleRevisionError("Request was made against a stale session revision", context={"current": session.revision})
            before = session.revision
            try:
                yield session
            except BaseException:
                if mutate and session.revision != before:  # keep recorded transitions (e.g. an unknown commit outcome) durable
                    try:
                        self._memory.save_session(session)
                    except NegotiationError:
                        logger.error("Session state could not be persisted after a failed operation | id=%s", session.session_id)
                raise
            if mutate and session.revision != before:
                self._memory.save_session(session)

    def _deadline(self, session: NegotiationSession | None = None) -> float | None:
        limit = (session.settings.limits if session is not None else self._limits).timeout_seconds
        return None if limit is None else time.monotonic() + limit

    @staticmethod
    def _check(deadline: float | None, stage: str) -> None:
        if deadline is not None and time.monotonic() > deadline:
            raise NegotiationTimeoutError("Negotiation step exceeded its time budget", context={"stage": stage})

    @staticmethod
    def _summary(session: NegotiationSession) -> dict[str, Any]:
        """Scoped reference safe for shared publication: no terms, preferences or beliefs."""
        agreement = session.agreement
        return {
            "session_id": session.session_id, "status": session.status.value, "revision": session.revision, "round": session.round,
            "parties": len(session.parties), "agreement_state": None if agreement is None else agreement.state.value,
            "mode": session.mode.value, "config_revision": session.settings.revision,
        }

    def _out(self, session: NegotiationSession, **extra: Any) -> dict[str, Any]:
        return {"session": session.view(), "summary": self._summary(session), **extra}

    # ------------------------------------------------------------------ time model
    @staticmethod
    def _t(session: NegotiationSession, index: int) -> float:
        """Normalised time of the ``index``-th offer (0-based): the first offer is at t=0, the last permitted one at t=1."""
        return min(1.0, max(0.0, index / max(1, session.max_rounds - 1)))

    # ------------------------------------------------------------------ create / status
    def create_session(self, request: Mapping[str, Any]) -> dict[str, Any]:
        fields(request, ["parties", "domain"], ["tenant_id", "mode", "self_party", "mediator", "preferences", "rounds", "lifetime_seconds", "seed", "correlation_id", "strategy"], "session request")
        cfg = self._settings
        tenant = self._tenant(request)
        mode = NegotiationMode(one_of(request.get("mode", NegotiationMode.ADVISORY.value), [m.value for m in NegotiationMode], "mode"))
        parties = tuple(sorted(identifier(p, "party") for p in sequence(request["parties"], 2, cfg.protocol.max_parties, "parties")))
        if len(set(parties)) != len(parties):
            raise NegotiationValidationError("Duplicate party")
        self_party = identifier(request["self_party"], "self_party") if request.get("self_party") is not None else None
        mediator = identifier(request["mediator"], "mediator") if request.get("mediator") is not None else None
        if mode is NegotiationMode.NEUTRAL_MEDIATOR:
            if mediator is None or mediator in parties or self_party is not None:
                raise NegotiationProtocolError("A neutral mediator must be a distinct non-party and may not also represent a party")
        else:
            if mediator is not None:
                raise NegotiationProtocolError("A mediator is only valid in neutral_mediator mode")
            if self_party is None or self_party not in parties:
                raise NegotiationProtocolError("self_party must be one of the parties")
        domain = IssueDomain.parse(request["domain"], cfg)
        rounds = integer(request.get("rounds", cfg.protocol.default_rounds), 1, cfg.protocol.max_rounds, "rounds")
        lifetime = integer(request.get("lifetime_seconds", cfg.protocol.default_lifetime_seconds), 1, cfg.protocol.max_lifetime_seconds, "lifetime_seconds")
        strategy = self._strategy_choice(request.get("strategy"))
        session_id = new_id("ses")
        session = NegotiationSession(
            session_id=session_id, tenant_id=tenant, mode=mode, parties=parties, self_party=self_party, mediator=mediator, domain=domain,
            settings=cfg, now=self._clock(), lifetime=lifetime, max_rounds=rounds,
            seed=integer(request["seed"], 0, 2**31 - 1, "seed") if request.get("seed") is not None else int(digest(session_id)[:8], 16),
            correlation_id=identifier(request["correlation_id"], "correlation_id") if request.get("correlation_id") is not None else None,
        )
        session.strategy = strategy
        if request.get("preferences") is not None:
            if self_party is None:
                raise NegotiationProtocolError("A mediator session holds no own preferences")
            session.set_preferences(request["preferences"])
        with self._registry_lock:
            open_all = [s for s in self._sessions.values() if s.status is SessionStatus.OPEN]
            if len(open_all) >= cfg.sessions.max_active or sum(1 for s in open_all if s.tenant_id == tenant) >= cfg.sessions.max_tenant_active:
                raise NegotiationBudgetError("Active session limit reached")
            self._sessions[(tenant, session_id)] = session
        with session.lock:
            session.bump()
            session.record("created", None, session.created_at)
            self._memory.save_session(session)
            logger.info("Session created | id=%s | mode=%s | parties=%d | config=%s", session_id, mode.value, len(parties), cfg.revision)
            return self._out(session, elicitation=self._elicitation(session))

    @staticmethod
    def _strategy_choice(raw: Any) -> dict[str, str]:
        if raw is None:
            return {}
        fields(raw, (), ["bidding", "acceptance"], "strategy")
        out: dict[str, str] = {}
        if "bidding" in raw:
            out["bidding"] = one_of(raw["bidding"], _BIDDING, "bidding")
        if "acceptance" in raw:
            out["acceptance"] = one_of(raw["acceptance"], _ACCEPTANCE, "acceptance")
        return out

    def _elicitation(self, session: NegotiationSession) -> list[dict[str, Any]]:
        if session.self_party is None:
            return []
        if session.prefs is None:
            return [{"item": "preferences", "reason": "own_preferences_not_provided"}]
        return [] if session.prefs.complete else session.prefs.elicitation_requests(session.settings)

    def get_status(self, request: Mapping[str, Any]) -> dict[str, Any]:
        fields(request, ["session_id"], ["tenant_id"], "status request")
        with self._session(request, mutate=False) as session:
            session.expire_if_due(self._clock())
            return self._out(session, elicitation=self._elicitation(session))

    def set_preferences(self, request: Mapping[str, Any]) -> dict[str, Any]:
        fields(request, ["session_id", "preferences"], ["tenant_id", "expected_revision"], "preferences request")
        with self._session(request) as session:
            session.require_open(self._clock())
            if session.self_party is None:
                raise NegotiationProtocolError("A mediator session holds no own preferences")
            if session.agreement is not None and session.agreement.state in (AgreementState.PENDING_APPROVAL, AgreementState.AUTHORIZED):
                raise NegotiationProtocolError("Preferences cannot change while an approval is in progress")
            session.set_preferences(request["preferences"])
            session.bump()
            session.record("preferences_updated", session.self_party, self._clock())
            return self._out(session, elicitation=self._elicitation(session))

    # ------------------------------------------------------------------ decisions
    def _predictor(self, session: NegotiationSession) -> tuple[Callable[[Mapping[str, Any]], float] | None, dict[str, Any] | None]:
        """Opponent estimate for bilateral sessions only; multilateral sessions bid without a counterpart model."""
        if len(session.counterparts) != 1:
            return None, None
        estimate = session.opponent(session.counterparts[0]).estimate()
        return (estimate.predict if estimate.usable else None), estimate.summary()

    def _bid(self, session: NegotiationSession, index: int, kit: _Kit, deadline: float | None) -> tuple[Bid, dict[str, Any] | None]:
        predictor, belief = self._predictor(session)
        bid = kit.bidding.propose(
            session.prefs, self._t(session, index), seed=session.seed + index, profile=session.strategy.get("bidding"), opponent=predictor,
        )
        self._check(deadline, "bidding")
        return bid, belief

    def _decide(self, session: NegotiationSession, terms: Mapping[str, Any], offer_index: int, kit: _Kit, deadline: float | None) -> tuple[StrategyDecision, Bid | None, dict[str, Any] | None]:
        """Recommendation for a received offer. Hard gates come first inside ``AcceptanceStrategy``; this never accepts."""
        prefs = session.prefs
        if prefs is None or not prefs.complete:
            return StrategyDecision(DecisionKind.CLARIFY, ("preferences_incomplete",), None, {"elicitation": self._elicitation(session)}), None, None
        bid, belief = self._bid(session, offer_index + 1, kit, deadline)
        decision = kit.acceptance.decide(
            prefs, terms, self._t(session, offer_index), next_bid_utility=bid.own_utility, best_utility=bid.best_utility,
            rule=session.strategy.get("acceptance"),
        )
        if decision.kind in (DecisionKind.COUNTER, DecisionKind.CLARIFY) and bid.terms is not None:
            decision = replace(decision, terms=bid.terms)
        elif decision.kind is DecisionKind.COUNTER:
            decision = StrategyDecision(DecisionKind.REJECT, ("no_feasible_outcome_above_floor",), None, dict(decision.diagnostics))
        return decision, bid, belief

    def evaluate_offer(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Evaluate a hypothetical complete offer as if it arrived now. Read-only; produces a recommendation, never an acceptance."""
        fields(request, ["session_id", "terms"], ["tenant_id", "expected_revision"], "evaluate request")
        with self._session(request, mutate=False) as session:
            session.require_open(self._clock())
            if session.self_party is None:
                raise NegotiationProtocolError("A mediator session has no own utility to evaluate against")
            kit, deadline = self._kit(session.settings), self._deadline(session)
            terms = session.domain.terms(request["terms"], partial=True)
            decision, bid, belief = self._decide(session, terms, session.round, kit, deadline)
            return self._out(session, decision=decision.projection(), bid=None if bid is None else bid.projection(), counterpart_belief=belief)

    # ------------------------------------------------------------------ step
    def step(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Process exactly one event. Event types: ``offer``, ``propose``, ``accept``, ``reject``, ``withdraw``."""
        fields(request, ["session_id", "event"], ["tenant_id", "expected_revision"], "step request")
        event = request["event"]
        fields(event, ["type"], ["party", "terms", "conditions", "recipients", "ttl", "idempotency_key", "expected_version", "offer_id", "version", "offer_digest", "final"], "event")
        kind = one_of(event["type"], ("offer", "propose", "accept", "reject", "withdraw"), "event type")
        with self._session(request) as session:
            kit, now, deadline = self._kit(session.settings), self._clock(), self._deadline(session)
            kit.protocol.check_size(event)
            handler = {"offer": self._on_offer, "propose": self._on_propose, "accept": self._on_accept, "reject": self._on_reject, "withdraw": self._on_withdraw}[kind]
            return handler(session, event, kit, now, deadline)

    def _party(self, session: NegotiationSession, event: Mapping[str, Any], default: str | None = None) -> str:
        raw = event.get("party", default)
        if raw is None:
            raise NegotiationValidationError("party is required")
        return session.require_member(raw)

    def _on_offer(self, session: NegotiationSession, event: Mapping[str, Any], kit: _Kit, now: float, deadline: float | None) -> dict[str, Any]:
        """An offer made by a participant other than the principal (or any participant in a mediator session)."""
        party = self._party(session, event)
        if party == session.self_party:
            raise NegotiationProtocolError("Use a propose event for the principal's own offers")
        offer, replayed = self._propose(session, party, event, kit, now)
        out: dict[str, Any] = {"event": "offer", "replayed": replayed, "offer": None if offer is None else offer.projection()}
        if offer is None:
            return self._out(session, **out)
        if not replayed and party != session.mediator:
            session.opponent(party).observe(offer.terms, self._t(session, session.round - 1))
        if session.self_party is not None and session.self_party in offer.recipients and session.status is SessionStatus.OPEN:
            decision, bid, belief = self._decide(session, offer.terms, session.round - 1, kit, deadline)
            out.update(decision=decision.projection(), bid=None if bid is None else bid.projection(), counterpart_belief=belief)
        return self._out(session, **out)

    def _on_propose(self, session: NegotiationSession, event: Mapping[str, Any], kit: _Kit, now: float, deadline: float | None) -> dict[str, Any]:
        """The principal's own offer: given terms (checked against its limits) or the strategy's recommended bid."""
        if session.self_party is None:
            raise NegotiationProtocolError("A mediator proposes through offer events")
        party = self._party(session, event, session.self_party)
        if party != session.self_party:
            raise NegotiationProtocolError("A propose event can only be made for the principal")
        prefs = session.prefs
        if prefs is None or not prefs.complete:
            raise NegotiationProtocolError("Own offers need a complete preference profile", context={"missing": ",".join(prefs.missing) if prefs else "preferences"})
        index = session.round
        bid: Bid | None = None
        belief: dict[str, Any] | None = None
        if event.get("terms") is None:
            bid, belief = self._bid(session, index, kit, deadline)
            if bid.terms is None:
                return self._out(session, event="propose", offer=None, decision=StrategyDecision(DecisionKind.WITHDRAW, ("no_feasible_outcome_above_floor",)).projection(), bid=bid.projection())
            chosen = dict(bid.terms)
        else:
            chosen = session.domain.terms(event["terms"], partial=True)
            self._guard_own_offer(session, prefs, chosen, kit)
        offer, replayed = self._propose(session, party, {**event, "terms": chosen}, kit, now)
        out: dict[str, Any] = {"event": "propose", "replayed": replayed, "offer": None if offer is None else offer.projection(),
                               "bid": None if bid is None else bid.projection(), "counterpart_belief": belief}
        if offer is not None and not replayed:
            out["delivery"] = self._deliver(session, offer)
        return self._out(session, **out)

    @staticmethod
    def _guard_own_offer(session: NegotiationSession, prefs: PreferenceModel, terms: Mapping[str, Any], kit: _Kit) -> None:
        """The principal never proposes terms whose *worst* completion lies below its effective floor."""
        floor, source = prefs.floors(respect_batna=session.settings.strategy.acceptance.respect_batna)
        best = prefs.utility_bounds(terms)[1]
        if best + 1e-9 < floor:
            raise NegotiationProtocolError("Offer cannot reach the principal's own acceptance limit", context={"limit": source})

    def _propose(self, session: NegotiationSession, party: str, event: Mapping[str, Any], kit: _Kit, now: float) -> tuple[Offer | None, bool]:
        if "terms" not in event or event["terms"] is None:
            raise NegotiationValidationError("terms are required")
        return kit.protocol.propose(
            session, party, event["terms"], now=now, recipients=event.get("recipients"), conditions=event.get("conditions", ()),
            ttl=event.get("ttl"), idempotency_key=event.get("idempotency_key"), expected_version=event.get("expected_version"),
            correlation_id=session.correlation_id,
        )

    def _identity_ref(self, session: NegotiationSession, party: str) -> str | None:
        if session.mode not in (NegotiationMode.REPRESENTED_PARTY, NegotiationMode.NEUTRAL_MEDIATOR):
            return None
        if self._identity is None:
            raise NegotiationAuthorizationError("No trusted identity resolver is bound for this mode")
        return self._identity(session.session_id, party)

    def _on_accept(self, session: NegotiationSession, event: Mapping[str, Any], kit: _Kit, now: float, deadline: float | None) -> dict[str, Any]:
        party = self._party(session, event)
        for name in ("offer_id", "version", "offer_digest"):
            if event.get(name) is None:
                raise NegotiationValidationError(f"{name} is required for an acceptance")
        if party == session.self_party:
            self._guard_self_acceptance(session, event, kit)
        record, fresh = kit.protocol.accept(
            session, party, offer_id=event["offer_id"], version=event["version"], offer_digest=event["offer_digest"], now=now,
            identity_ref=self._identity_ref(session, party),
        )
        return self._out(session, event="accept", recorded=fresh, accepted_by=sorted(session.acceptances), agreed=session.status is SessionStatus.AGREED)

    def _guard_self_acceptance(self, session: NegotiationSession, event: Mapping[str, Any], kit: _Kit) -> None:
        """Hard limits bind even an explicit instruction: no acceptance below the effective floor or on unverified preferences."""
        offer = session.current_offer
        prefs = session.prefs
        if offer is None or offer.offer_id != event["offer_id"]:
            return  # the protocol reports the stale or unknown offer
        if prefs is None or not prefs.complete:
            raise NegotiationAuthorizationError("Cannot accept without a complete own preference profile")
        floor, source = prefs.floors(respect_batna=session.settings.strategy.acceptance.respect_batna)
        low = prefs.utility_bounds(offer.terms)[0]
        if low + 1e-9 < floor:
            raise NegotiationAuthorizationError("Acceptance would fall below the principal's own acceptance limit", context={"limit": source})
        if session.settings.preferences.unconfirmed_blocks_acceptance and not prefs.confirmed:
            raise NegotiationAuthorizationError("Own preferences are unconfirmed; confirm them before accepting")

    def _on_reject(self, session: NegotiationSession, event: Mapping[str, Any], kit: _Kit, now: float, deadline: float | None) -> dict[str, Any]:
        party = self._party(session, event)
        for name in ("offer_id", "version"):
            if event.get(name) is None:
                raise NegotiationValidationError(f"{name} is required to decline an offer")
        kit.protocol.reject(session, party, offer_id=event["offer_id"], version=event["version"], now=now, final=bool(event.get("final", False)))
        return self._out(session, event="reject", final=bool(event.get("final", False)))

    def _on_withdraw(self, session: NegotiationSession, event: Mapping[str, Any], kit: _Kit, now: float, deadline: float | None) -> dict[str, Any]:
        kit.protocol.withdraw(session, self._party(session, event), now=now)
        return self._out(session, event="withdraw")

    # ------------------------------------------------------------------ external delivery
    def _deliver(self, session: NegotiationSession, offer: Offer) -> dict[str, Any]:
        """Send an offer through the sender-bound communication API when (and only when) external mode is proven and enabled.

        A delivery failure or uncertainty never rolls back the recorded offer and is never retried here.
        """
        ext = session.settings.external
        if not ext.enabled:
            return {"status": "not_sent", "reason": "external_disabled"}
        if session.mode not in (NegotiationMode.REPRESENTED_PARTY, NegotiationMode.NEUTRAL_MEDIATOR):
            return {"status": "not_sent", "reason": "mode_not_external"}
        if self._communication is None:
            raise NegotiationDependencyError("External negotiation is enabled but no communication runtime is bound")
        if ext.require_governance_boundary:
            from src.agents.governance.effect_boundary import installed_effect_boundary

            if installed_effect_boundary() is None:
                raise NegotiationDependencyError("External negotiation requires an installed Governance effect boundary")
        from src.communication.communication_manager import DeliveryError

        payload = {"type": "negotiation_offer", "offer": {k: v for k, v in offer.projection().items() if k != "idempotency_key"}}
        results: dict[str, Any] = {}
        for recipient in offer.recipients:
            try:
                message_id = self._communication.send(
                    recipient, ext.offer_kind, payload, session_id=session.session_id, correlation_id=session.correlation_id,
                    classification=ext.classification,
                )
                results[recipient] = {"status": "sent", "message_id": message_id}
            except DeliveryError as exc:
                results[recipient] = {"status": "unknown", "message_id": exc.message_id}
            except PermissionError:
                results[recipient] = {"status": "denied"}
        session.delivery[str(offer.version)] = "ok" if all(r["status"] == "sent" for r in results.values()) else "attention"
        session.bump()
        return {"status": session.delivery[str(offer.version)], "recipients": results}

    # ------------------------------------------------------------------ mediation, coalitions, analytical references
    def mediate(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Neutral multi-party proposal from consented, disclosed profiles. The mediator may not be one of the parties."""
        fields(request, ["mediator", "domain", "profiles", "consents"], ["seed"], "mediation request")
        cfg, mediator = self._settings, identifier(request["mediator"], "mediator")
        profiles_raw = request["profiles"]
        if not isinstance(profiles_raw, Mapping) or not 2 <= len(profiles_raw) <= cfg.protocol.max_parties:
            raise NegotiationValidationError("profiles must map each party to its disclosed utility profile")
        if mediator in profiles_raw:
            raise NegotiationProtocolError("A mediator cannot also represent a party")
        domain = IssueDomain.parse(request["domain"], cfg)
        profiles = {identifier(p, "party"): PreferenceModel.parse(domain, raw, cfg) for p, raw in profiles_raw.items()}
        kit = self._kit(cfg)
        result = kit.mediation.mediate(profiles, [identifier(c, "party") for c in sequence(request["consents"], 0, cfg.protocol.max_parties, "consents")], seed=integer(request.get("seed", 0), 0, 2**31 - 1, "seed"))
        return {
            "mediation": result.projection(),
            "party_views": {p: result.party_view(p) for p in result.parties} if result.terms is not None else {},
            "profile_origins": {p: m.origin.value for p, m in profiles.items()},
            "config_revision": cfg.revision,
        }

    def evaluate_coalition(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Coalition structure and allocation under a declared value model; every party must have consented."""
        fields(request, ["parties", "coalitions", "consents"], ["rule"], "coalition request")
        cfg = self._settings
        parties = [identifier(p, "party") for p in sequence(request["parties"], 2, cfg.coalition.max_parties, "parties")]
        consents = {identifier(c, "party") for c in sequence(request["consents"], 0, len(parties), "consents")}
        missing = sorted(set(parties) - consents)
        if missing:
            return {"coalition": {"status": "consent_missing", "missing_consent": missing, "recommendation_only": True}}
        result = self._kit(cfg).coalition.form(parties, request["coalitions"], request.get("rule"))
        return {"coalition": {"status": "proposed", **result.projection()}, "config_revision": cfg.revision}

    def analyze_bargaining(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Analytical references: Nash solution, Pareto front (consented profiles) or Rubinstein fixture."""
        fields(request, ["kind"], ["domain", "profiles", "consents", "disagreement", "deltas", "pie", "seed"], "bargaining request")
        cfg, kit = self._settings, self._kit(self._settings)
        kind = one_of(request["kind"], ("nash", "pareto", "rubinstein"), "kind")
        if kind == "rubinstein":
            first, second = (request.get("deltas") or [None, None])
            return {"bargaining": kit.bargaining.rubinstein(first, second, pie=request.get("pie", 1.0))}
        for name in ("domain", "profiles", "consents"):
            if name not in request:
                raise NegotiationValidationError(f"{name} is required")
        domain = IssueDomain.parse(request["domain"], cfg)
        profiles = {identifier(p, "party"): PreferenceModel.parse(domain, raw, cfg) for p, raw in request["profiles"].items()}
        missing = sorted(set(profiles) - {identifier(c, "party") for c in request["consents"]})
        if missing:
            return {"bargaining": {"status": "consent_missing", "missing_consent": missing, "reference_only": True}}
        ordered = [profiles[p] for p in sorted(profiles)]
        seed = integer(request.get("seed", 0), 0, 2**31 - 1, "seed")
        if kind == "nash":
            return {"bargaining": {**kit.bargaining.nash(ordered, seed=seed, disagreement=request.get("disagreement")).projection(), "parties": sorted(profiles)}}
        return {"bargaining": {**kit.bargaining.pareto_front(ordered, seed=seed).projection(), "parties": sorted(profiles), "method": "pareto_front"}}

    # ------------------------------------------------------------------ agreements
    def propose_agreement(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Create the agreement record for the exact current offer once its recipients accepted it."""
        fields(request, ["session_id"], ["tenant_id", "expected_revision"], "agreement request")
        with self._session(request) as session:
            kit, now = self._kit(session.settings), self._clock()
            if session.agreement is not None and session.agreement.state.value not in {"rejected", "expired", "withdrawn", "revoked"}:
                return self._out(session, agreement=session.agreement.projection())
            offer = session.current_offer
            if offer is None:
                raise NegotiationAgreementError("There is no offer to agree on")
            agreement = kit.agreements.create(
                session_id=session.session_id, tenant_id=session.tenant_id, offer=offer, parties=session.parties, mode=session.mode.value,
                config_fingerprint=session.settings.fingerprint, revision=offer.version, now=now,
            )
            missing = kit.agreements.confirm_acceptances(agreement, session.acceptances, offer.proposer, now)
            session.agreement = agreement
            session.bump()
            session.record("agreement_created", None, now, state=agreement.state.value)
            return self._out(session, agreement=agreement.projection(), awaiting_acceptance=missing)

    def _agreement(self, session: NegotiationSession):
        if session.agreement is None:
            raise NegotiationAgreementError("The session has no agreement record")
        return session.agreement

    def satisfy_condition(self, request: Mapping[str, Any]) -> dict[str, Any]:
        fields(request, ["session_id", "condition"], ["tenant_id", "expected_revision"], "condition request")
        with self._session(request) as session:
            now = self._clock()
            self._kit(session.settings).agreements.satisfy_condition(self._agreement(session), identifier(request["condition"], "condition"), now)
            session.bump()
            return self._out(session, agreement=session.agreement.projection())

    def request_authorization(self, request: Mapping[str, Any]) -> dict[str, Any]:
        fields(request, ["session_id"], ["tenant_id", "expected_revision"], "authorization request")
        with self._session(request) as session:
            now = self._clock()
            agreement = self._agreement(session)
            analysis = self._kit(session.settings).analyzer.analyze(session)
            self._kit(session.settings).agreements.request_authorization(agreement, now=now, summary={"explanation": "; ".join(analysis["explanation"])[:400]})
            session.bump()
            session.record("authorization_requested", None, now, state=agreement.state.value)
            return self._out(session, agreement=agreement.projection())

    def authorize_agreement(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Re-check the Governance approval for the exact agreement; advances only when it verifies."""
        fields(request, ["session_id"], ["tenant_id", "expected_revision"], "authorization check")
        with self._session(request) as session:
            now = self._clock()
            agreement, reason = self._kit(session.settings).agreements.authorize(self._agreement(session), now=now)
            session.bump()
            session.record("authorization_checked", None, now, state=agreement.state.value, reason=reason[:48])
            return self._out(session, agreement=agreement.projection(), authorization_reason=reason)

    def commit_agreement(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Reassess authority and perform the commitment through the bound execution boundary (represented-party mode only)."""
        fields(request, ["session_id"], ["tenant_id", "expected_revision"], "commit request")
        with self._session(request) as session:
            if session.mode not in _COMMIT_MODES:
                raise NegotiationAuthorizationError("Binding commitments are not possible in this mode", context={"mode": session.mode.value})
            now = self._clock()
            agreement = self._agreement(session)
            try:
                self._kit(session.settings).agreements.commit(agreement, now=now)
            finally:
                session.bump()
                session.record("commit_attempted", None, now, state=agreement.state.value)
            return self._out(session, agreement=agreement.projection())

    def reconcile_agreement(self, request: Mapping[str, Any]) -> dict[str, Any]:
        fields(request, ["session_id"], ["tenant_id", "expected_revision"], "reconcile request")
        with self._session(request) as session:
            now = self._clock()
            agreement = self._kit(session.settings).agreements.reconcile(self._agreement(session), now=now)
            session.bump()
            session.record("commit_reconciled", None, now, state=agreement.state.value)
            return self._out(session, agreement=agreement.projection())

    # ------------------------------------------------------------------ close / analysis / deletion
    def close_session(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Host-initiated cancellation. A live agreement is withdrawn with it; a committed one is never altered."""
        fields(request, ["session_id"], ["tenant_id", "expected_revision", "reason"], "close request")
        with self._session(request) as session:
            now, kit = self._clock(), self._kit(session.settings)
            reason = str(request.get("reason", "cancelled_by_host"))[:64]
            agreement = session.agreement
            if agreement is not None and agreement.state in (AgreementState.PROPOSED, AgreementState.PARTY_ACCEPTED, AgreementState.PENDING_APPROVAL, AgreementState.AUTHORIZED):
                kit.agreements.close(agreement, AgreementState.WITHDRAWN, now=now, reason="session_cancelled")
            if session.status is SessionStatus.OPEN:
                kit.protocol.cancel(session, now=now, reason=reason)
            return self._out(session, **self._finish(session, kit))

    def _finish(self, session: NegotiationSession, kit: _Kit) -> dict[str, Any]:
        report = kit.analyzer.analyze(session)
        record = kit.analyzer.learning_record(session, report)
        stored = None
        if record is not None and not session.experience_recorded:
            stored = self._memory.record_experience(session.tenant_id, record)
            if stored is not None:
                session.experience_recorded = True
                session.bump()
        return {"analysis": report, "learning_record": record, "experience_stored": stored is not None}

    def analyze_outcome(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Outcome metrics. ``truth`` (counterpart profiles) enables Nash/Pareto gaps and is treated as known ground truth."""
        fields(request, ["session_id"], ["tenant_id", "truth", "record_experience"], "analysis request")
        with self._session(request) as session:
            kit = self._kit(session.settings)
            truth = None
            if request.get("truth") is not None:
                truth = {identifier(p, "party"): PreferenceModel.parse(session.domain, raw, session.settings) for p, raw in request["truth"].items()}
            report = kit.analyzer.analyze(session, truth=truth)
            record = kit.analyzer.learning_record(session, report)
            stored = False
            if request.get("record_experience") and record is not None and not session.experience_recorded:
                stored = self._memory.record_experience(session.tenant_id, record) is not None
                if stored:
                    session.experience_recorded = True
                    session.bump()
            return self._out(session, analysis=report, learning_record=record, experience_stored=stored)

    def delete_session(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Retention control: remove a *closed* session from memory and the registry. Open sessions must be closed first."""
        fields(request, ["session_id"], ["tenant_id"], "delete request")
        tenant, session_id = self._tenant(request), identifier(request["session_id"], "session_id")
        session = self._lookup(tenant, session_id)
        with session.lock:
            if session.status is SessionStatus.OPEN:
                raise NegotiationProtocolError("Close the session before deleting it")
            if session.agreement is not None and session.agreement.state in (AgreementState.COMMIT_UNKNOWN, AgreementState.AUTHORIZED, AgreementState.PENDING_APPROVAL):
                raise NegotiationProtocolError("Resolve the pending agreement before deleting the session")
            removed = self._memory.delete_session(tenant, session_id)
            with self._registry_lock:
                self._sessions.pop((tenant, session_id), None)
        return {"deleted": True, "persisted_copy_removed": removed}

    def stats(self) -> dict[str, Any]:
        with self._registry_lock:
            sessions = list(self._sessions.values())
        return {
            "sessions_held": len(sessions), "sessions_open": sum(1 for s in sessions if s.status is SessionStatus.OPEN),
            "persistence": self._memory.enabled, "config_revision": self._settings.revision,
            "external_enabled": bool(self._settings.external.enabled),
        }


__all__ = ["NegotiationEngine"]

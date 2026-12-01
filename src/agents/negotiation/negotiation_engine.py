"""Bounded in-process simulation façade. Every mutable session is scoped to one engine."""

from hashlib import sha256
import json
from secrets import token_urlsafe
from threading import RLock
from time import monotonic, time

from .modules.acceptance_strategy import recommend
from .modules.bidding_strategy import choose
from .modules.coalition_engine import evaluate_partition, search_partition
from .modules.mediation_engine import mediate
from .modules.opponent_model import hypothesis_affinity
from .modules.preference_model import Preferences
from .negotiation_analysis import outcome
from .negotiation_protocol import transition
from .negotiation_session import Session
from .negotiation_types import Domain
from .utils.config_loader import load_global_config
from .utils.negotiation_errors import NegotiationError, NegotiationUnavailable, ProtocolError
from .utils.negotiation_helpers import fields, identifier, integer, number, sequence


class NegotiationEngine:
    def __init__(self, *, session_cap, clock=monotonic, bidding=choose, acceptance=recommend):
        self._bid = bidding
        self._accept = acceptance
        config = load_global_config()
        config.pop("__config_path__", None)
        fields(config, ["limits", "strategy"])
        limits = fields(config["limits"], ["sessions", "candidates", "rounds", "lifetime_seconds"])
        policy = fields(config["strategy"], ["beta", "discount", "observations", "window"])
        self._capacity = min(integer(limits["sessions"], 1, 1024), integer(session_cap, 1, 1024))
        self._cap = integer(limits["candidates"], 1, 1024)
        self._rounds = integer(limits["rounds"], 1, 256)
        self._ttl = integer(limits["lifetime_seconds"], 1, 86400)
        self._window = integer(policy["window"], 1, 64)
        self._minimum = integer(policy["observations"], 1, self._window)
        self._beta = number(policy["beta"], 0.01, 100)
        self._discount = number(policy["discount"], 0.001, 1)
        self._fingerprint = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        self._sessions = {}
        self._lock = RLock()
        self._clock = clock

    def dispatch(self, operation, payload):
        if not isinstance(operation, str) or not isinstance(payload, dict):
            raise NegotiationError("Invalid negotiation request")
        with self._lock:
            now = self._clock()
            for key, session in list(self._sessions.items()):
                if session.expires <= now:
                    del self._sessions[key]
            if operation == "create_session":
                return self._create(payload, now)
            if operation == "request_commitment":
                raise NegotiationUnavailable(
                    "External commitments require a trusted runtime integration"
                )
            token = identifier(payload.get("session"))
            session = self._sessions.get(token)
            if session is None:
                raise ProtocolError("Unknown or expired simulation")
            if operation == "get_status":
                fields(payload, ["session"])
                return session.summary()
            base = ["session", "revision"]
            revision = integer(payload.get("revision"), 0, 65536)
            if revision != session.revision:
                raise ProtocolError("Stale session revision")
            if operation == "close_session":
                fields(payload, base)
                del self._sessions[token]
                return {"mode": "simulation", "status": "closed"}
            if operation == "analyze_outcome":
                fields(payload, base)
                return outcome(session)
            if operation == "step":
                fields(payload, base + ["event"])
                transition(session, payload["event"], self._window)
                return session.summary()
            if session.status != "open":
                raise ProtocolError("Session has ended")
            if operation == "evaluate_offer":
                fields(payload, base + ["party"], ["preferences", "strategy", "hypotheses"])
                return self._evaluate(session, payload)
            if operation == "mediate":
                fields(payload, base + ["disclosed_profiles"])
                raw = fields(payload["disclosed_profiles"], session.parties)
                profiles = {p: Preferences.parse(session.domain, raw[p]) for p in session.parties}
                terms = mediate(session.domain, profiles, self._cap, session.seed)
                return {"mode": "simulation", "terms": terms, **self._coverage(session)}
            if operation == "evaluate_coalition":
                if "values" in payload:
                    fields(payload, base + ["values", "outside"])
                    return search_partition(
                        session.parties, payload["values"], payload["outside"], self._cap
                    )
                fields(payload, base + ["groups"])
                return evaluate_partition(session.parties, payload["groups"])
            raise NegotiationError("Unsupported negotiation operation")

    def checkpoint_simulation(self, token, archive):
        """Trusted host method. Preferences, tokens and credentials are excluded."""
        with self._lock:
            session = self._sessions.get(identifier(token))
            if session is None:
                raise ProtocolError("Unknown simulation")
            return archive.save(session, session.expires - self._clock())

    def recover_simulation(self, reference, archive):
        """Revalidate and replay an immutable snapshot into a fresh nonbinding simulation."""
        data = archive.read(reference)
        fields(data, ["schema", "expires", "create", "events", "config_revision"])
        if data["schema"] != 1 or data["config_revision"] != self._fingerprint:
            raise ProtocolError("Incompatible checkpoint")
        remaining = number(data["expires"], 0, 1e12) - time()
        if remaining < 1:
            raise ProtocolError("Expired checkpoint")
        events = sequence(data["events"], 0, self._rounds * 8 + 1)
        with self._lock:
            created = self.dispatch(
                "create_session",
                {**data["create"], "lifetime_seconds": min(self._ttl, int(remaining))},
            )
            token = created["session"]
            session = self._sessions[token]
            try:
                for event in events:
                    transition(session, event, self._window)
                return {"session": token, **session.summary()}
            except Exception:
                del self._sessions[token]
                raise

    def _create(self, payload, now):
        fields(payload, ["domain", "parties"], ["seed", "rounds", "lifetime_seconds"])
        if len(self._sessions) >= self._capacity:
            raise ProtocolError("Session capacity exhausted")
        parties = tuple(map(identifier, sequence(payload["parties"], 2, 8)))
        if len(set(parties)) != len(parties):
            raise NegotiationError("Duplicate participant")
        rounds = integer(payload.get("rounds", self._rounds), 1, self._rounds)
        ttl = integer(payload.get("lifetime_seconds", self._ttl), 1, self._ttl)
        seed = integer(payload.get("seed", 0), 0, 2**32 - 1)
        session = Session(
            Domain.parse(payload["domain"]), parties, rounds, now + ttl, seed, self._fingerprint
        )
        token = token_urlsafe(32)
        self._sessions[token] = session
        return {"session": token, **session.summary()}

    def _coverage(self, session):
        size = session.domain.size
        return {"candidates_checked": min(size, self._cap), "exhaustive": size <= self._cap}

    def _evaluate(self, session, payload):
        party = identifier(payload["party"])
        if party not in session.parties:
            raise ProtocolError("Unknown simulated party")
        if payload.get("preferences") is None:
            return {"decision": "clarify", "required": "own_preferences"}
        profile = Preferences.parse(session.domain, payload["preferences"])
        strategy = identifier(payload.get("strategy", "configured"))
        betas = {
            "configured": self._beta,
            "linear": 1.0,
            "hardline": 1.0,
            "boulware": 0.25,
            "conceder": 4.0,
        }
        if strategy not in betas:
            raise NegotiationError("Unknown bidding strategy")
        t = session.proposals / session.rounds
        next_t = min(1.0, (session.proposals + 1) / session.rounds)
        sheet = session.offer if session.proposer != party else None
        if sheet and (sheet.conditions or sheet.outstanding):
            return {"decision": "review", "reason": "conditional_or_partial_terms"}
        current = sheet.terms if sheet else None
        observations = session.observations.get(session.proposer, []) if current is not None else []
        estimate = None
        if "hypotheses" in payload:
            estimate = hypothesis_affinity(session.domain, payload["hypotheses"], observations)
            if len(observations) < self._minimum:
                estimate = None
        bid = None
        if session.proposals < session.rounds:
            bid = self._bid(
                session.domain,
                profile,
                observations,
                cap=self._cap,
                seed=session.seed,
                t=next_t,
                beta=betas[strategy],
                discount=self._discount,
                minimum=self._minimum,
                hardline=strategy == "hardline",
                estimate=estimate,
            )
        decision = self._accept(profile, current, bid, self._discount, t, next_t)
        return {
            "decision": decision,
            "terms": bid if decision == "counter" else None,
            "evidence_count": len(observations),
            "opponent_model": (
                "insufficient_evidence"
                if len(observations) < self._minimum
                else "declared_hypotheses"
                if estimate
                else "recent_frequency"
            ),
            **(
                self._coverage(session)
                if session.proposals < session.rounds
                else {"candidates_checked": 0, "exhaustive": False}
            ),
        }

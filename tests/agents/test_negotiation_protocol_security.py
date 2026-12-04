"""Negotiation protocol, agreement authority and privacy: adversarial and lifecycle tests.

The Governance approval store (``OversightManager``) and the Execution boundary (``CommandGateway``) are the real
production classes; only the idp-style identities come from the repository's own governance fixtures.  The one
test double is a failure-injecting ``CommitPort``, used to reach the "outcome unknown" branch that a healthy
gateway does not produce on demand.
"""
from __future__ import annotations

import contextlib
import io
import logging
import tempfile
import threading
import time
import unittest
from pathlib import Path

from src.agents.execution.command_gateway import Capability, CommandGateway, Decision
from src.agents.governance.human_oversight import OversightError
from src.agents.negotiation.negotiation_agreement import CommitReceipt, GatewayCommitPort, OversightApprovalPort
from src.agents.negotiation.negotiation_engine import NegotiationEngine
from src.agents.negotiation.utils.negotiation_errors import (
    NegotiationAgreementError, NegotiationAuthorizationError, NegotiationError, NegotiationProtocolError, NegotiationStaleRevisionError,
)
from tests.compliance._fixtures import GovernanceTestCase

DOMAIN = {"issues": {"price": {"type": "numeric", "min": 10, "max": 100, "step": 10}, "delivery": ["fast", "standard", "slow"]}}
SECRET_DOMAIN = {"issues": {"price": {"type": "numeric", "min": 10, "max": 100, "step": 10}, "delivery": ["zebra_express", "standard", "slow"]}}


def prefs(reservation: float = 0.3, fast: str = "fast") -> dict:
    return {
        "origin": "confirmed", "reservation": reservation,
        "issues": {"price": {"weight": 0.7, "direction": "decreasing"}, "delivery": {"weight": 0.3, "scores": {fast: 1, "standard": 0.5, "slow": 0}}},
    }


def make_session(engine: NegotiationEngine, **extra) -> str:
    request = {"parties": ["buyer", "seller"], "self_party": "buyer", "domain": DOMAIN, "preferences": prefs(), "seed": 3, "rounds": 8, **extra}
    return engine.create_session(request)["session"]["session_id"]


def accept_event(offer: dict, party: str = "seller", **over) -> dict:
    return {"type": "accept", "party": party, "offer_id": offer["offer_id"], "version": offer["version"], "offer_digest": offer["digest"], **over}


class Clock:
    def __init__(self, start: float = 1_800_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.engine = NegotiationEngine(clock=self.clock)
        self.sid = make_session(self.engine)
        self.offer = self.engine.step({"session_id": self.sid, "event": {"type": "propose"}})["offer"]

    def step(self, event, **extra):
        return self.engine.step({"session_id": self.sid, "event": event, **extra})

    def test_duplicate_acceptance_is_idempotent(self):
        first = self.step(accept_event(self.offer))
        self.assertTrue(first["recorded"])
        self.assertTrue(first["agreed"])
        again = self.engine.get_status({"session_id": self.sid})["session"]["revision"]
        self.assertEqual(again, first["session"]["revision"])

    def test_stale_or_forged_acceptances_are_refused(self):
        for override in ({"offer_digest": "0" * 64}, {"version": self.offer["version"] + 1}, {"offer_id": "off-unknown"}):
            with self.assertRaises(NegotiationProtocolError, msg=str(override)):
                self.step(accept_event(self.offer, **override))
        self.assertEqual(self.engine.get_status({"session_id": self.sid})["session"]["status"], "open")

    def test_only_recipients_can_accept(self):
        with self.assertRaises(NegotiationError):
            self.step(accept_event(self.offer, party="mallory"))
        with self.assertRaises(NegotiationError):
            self.step(accept_event(self.offer, party="buyer"))  # the proposer cannot accept its own offer

    def test_stale_expected_revision_is_rejected(self):
        with self.assertRaises(NegotiationStaleRevisionError):
            self.step(accept_event(self.offer), expected_revision=1)

    def test_tenant_isolation(self):
        with self.assertRaises(NegotiationError):
            self.engine.get_status({"session_id": self.sid, "tenant_id": "other-tenant"})
        with self.assertRaises(NegotiationError):
            self.engine.step({"session_id": self.sid, "tenant_id": "other-tenant", "event": accept_event(self.offer)})

    def test_expired_sessions_accept_nothing(self):
        self.clock.now += 10 * 24 * 3600
        with self.assertRaises(NegotiationError):
            self.step(accept_event(self.offer))
        self.assertIn(self.engine.get_status({"session_id": self.sid})["session"]["status"], {"expired", "no_deal"})

    def test_concurrent_acceptance_records_exactly_once(self):
        outcomes, barrier = [], threading.Barrier(8)

        def worker():
            barrier.wait()
            try:
                outcomes.append(self.step(accept_event(self.offer))["recorded"])
            except NegotiationError as exc:
                outcomes.append(type(exc).__name__)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(outcomes.count(True), 1, outcomes)
        self.assertEqual(self.engine.get_status({"session_id": self.sid})["session"]["status"], "agreed")

    def test_idempotency_key_replays_without_a_new_round(self):
        sid = make_session(self.engine)
        event = {"type": "offer", "party": "seller", "terms": {"price": 90, "delivery": "slow"}, "idempotency_key": "k-1"}
        one = self.engine.step({"session_id": sid, "event": event})
        two = self.engine.step({"session_id": sid, "event": event})
        self.assertFalse(one["replayed"])
        self.assertTrue(two["replayed"])
        self.assertEqual(one["session"]["round"], two["session"]["round"])
        with self.assertRaises(NegotiationError):  # the same key with different content is a conflict
            self.engine.step({"session_id": sid, "event": {**event, "terms": {"price": 80, "delivery": "slow"}}})

    def test_no_new_offers_once_an_agreement_exists(self):
        self.step(accept_event(self.offer))
        self.engine.propose_agreement({"session_id": self.sid})
        with self.assertRaises(NegotiationError):
            self.step({"type": "offer", "party": "seller", "terms": {"price": 50, "delivery": "fast"}})

    def test_own_offers_below_the_limit_are_refused_even_when_explicit(self):
        sid = make_session(self.engine, preferences=prefs(0.6))
        with self.assertRaises(NegotiationError):
            self.engine.step({"session_id": sid, "event": {"type": "propose", "terms": {"price": 100, "delivery": "slow"}}})

    def test_self_acceptance_below_the_limit_is_refused(self):
        sid = make_session(self.engine, preferences=prefs(0.6))
        bad = self.engine.step({"session_id": sid, "event": {"type": "offer", "party": "seller", "terms": {"price": 100, "delivery": "slow"}}})["offer"]
        with self.assertRaises(NegotiationAuthorizationError):
            self.engine.step({"session_id": sid, "event": accept_event(bad, party="buyer")})

    def test_evaluating_an_offer_never_changes_the_session(self):
        before = self.engine.get_status({"session_id": self.sid})["session"]["revision"]
        self.engine.evaluate_offer({"session_id": self.sid, "terms": {"price": 10, "delivery": "fast"}})
        self.assertEqual(self.engine.get_status({"session_id": self.sid})["session"]["revision"], before)

    def test_external_delivery_is_off_by_default(self):
        self.assertEqual(self.engine.stats().get("external_enabled", False), False)
        out = self.engine.step({"session_id": make_session(self.engine), "event": {"type": "propose"}})
        self.assertEqual(out["delivery"]["status"], "not_sent")
        self.assertEqual(out["delivery"]["reason"], "external_disabled")

    def test_advisory_sessions_cannot_commit(self):
        self.step(accept_event(self.offer))
        self.engine.propose_agreement({"session_id": self.sid})
        with self.assertRaises(NegotiationAuthorizationError):
            self.engine.commit_agreement({"session_id": self.sid})

    def test_represented_party_acceptance_needs_a_trusted_identity(self):
        sid = make_session(self.engine, mode="represented_party")
        offer = self.engine.step({"session_id": sid, "event": {"type": "propose"}})["offer"]
        with self.assertRaises(NegotiationAuthorizationError):  # no resolver is bound
            self.engine.step({"session_id": sid, "event": accept_event(offer)})
        self.engine.bind_trusted_runtime(identity_resolver=lambda session_id, party: None)
        with self.assertRaises(NegotiationAuthorizationError):  # the resolver cannot verify the sender
            self.engine.step({"session_id": sid, "event": accept_event(offer)})
        self.engine.bind_trusted_runtime(identity_resolver=lambda session_id, party: f"idp:{party}")
        self.assertTrue(self.engine.step({"session_id": sid, "event": accept_event(offer)})["agreed"])

    def test_mediator_sessions_do_not_expose_one_party_to_another(self):
        engine = NegotiationEngine()
        out = engine.create_session({"parties": ["a", "b"], "mediator": "umpire", "mode": "neutral_mediator", "domain": DOMAIN, "seed": 1})
        self.assertIsNone(out["session"]["preferences_complete"])  # a mediator holds no principal's preferences
        self.assertEqual(out["session"]["strategy"], {})


class PrivacyTests(unittest.TestCase):
    SENTINELS = ("0.4137", "zebra_express")

    def test_private_values_never_reach_logs_or_console(self):
        records: list[str] = []

        class Capture(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        handler = Capture(level=logging.DEBUG)
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                from src.agents.collaborative.shared_memory import SharedMemory
                from src.agents.negotiation_agent import NegotiationAgent

                agent = NegotiationAgent(SharedMemory(), None)
                sid = agent.create_session(parties=["buyer", "seller"], self_party="buyer", domain=SECRET_DOMAIN, preferences=prefs(0.4137, "zebra_express"), seed=1, rounds=6)["data"]["session"]["session_id"]
                agent.step(session_id=sid, event={"type": "offer", "party": "seller", "terms": {"price": 90, "delivery": "slow"}})
                agent.step(session_id=sid, event={"type": "propose"})
                agent.evaluate_offer(session_id=sid, terms={"price": 10, "delivery": "zebra_express"})
                agent.step(session_id=sid, event={"type": "bogus"})  # a failing request must not echo its content either
                agent.shutdown()
        finally:
            root.removeHandler(handler)
            root.setLevel(old_level)
        haystack = "\n".join(records) + stdout.getvalue() + stderr.getvalue()
        for sentinel in self.SENTINELS:
            self.assertNotIn(sentinel, haystack)

    def test_failures_do_not_echo_private_input(self):
        from src.agents.collaborative.shared_memory import SharedMemory
        from src.agents.negotiation_agent import NegotiationAgent

        agent = NegotiationAgent(SharedMemory(), None)
        self.addCleanup(agent.shutdown)
        out = agent.create_session(parties=["buyer", "seller"], self_party="buyer", domain=SECRET_DOMAIN, preferences=prefs(7.4137, "zebra_express"))
        self.assertEqual(out["status"], "failed")
        for sentinel in ("7.4137", "zebra_express"):
            self.assertNotIn(sentinel, repr(out))


class AgreementAuthorityTests(GovernanceTestCase):
    """propose -> accepted -> pending approval -> authorized -> committed, against the real Governance and Execution classes."""

    TENANT = "tenant-a"

    def setUp(self):
        super().setUp()
        self.effects: list[str] = []
        self.fail_next = False
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

        class Authority:
            def authorize(_self, ctx, command, capability):
                return Decision(ctx == "trusted-session", "negotiation-principal")

            def authorize_reconciliation(_self, *args):
                return False

        def handler(command):
            if self.fail_next:
                raise RuntimeError("downstream refused")
            self.effects.append(command.parameters["binding"]["agreement_id"])
            return {"ok": True}

        self.gateway = CommandGateway(Path(self.tmp.name) / "journal.sqlite", Authority())
        self.addCleanup(self.gateway.close)
        self.gateway.register(Capability("negotiation.commit", handler))
        self.requester = self.ident("svc-negotiation")
        self.reviewer = self.human("reviewer-1")
        self.approvals = OversightApprovalPort(self.core.oversight, self.requester, tenant_id=self.TENANT, agent_id="negotiation_agent")
        self.committer = GatewayCommitPort(self.gateway, "trusted-session", operation="negotiation.commit", principal="negotiation-principal")
        self.engine = NegotiationEngine()
        self.engine.bind_trusted_runtime(approvals=self.approvals, committer=self.committer, identity_resolver=lambda sid, party: f"idp:{party}")

    def agreed_session(self) -> str:
        sid = make_session(self.engine, tenant_id=self.TENANT, mode="represented_party")
        offer = self.engine.step({"tenant_id": self.TENANT, "session_id": sid, "event": {"type": "propose"}})["offer"]
        self.assertTrue(self.engine.step({"tenant_id": self.TENANT, "session_id": sid, "event": accept_event(offer)})["agreed"])
        self.assertEqual(self.engine.propose_agreement({"tenant_id": self.TENANT, "session_id": sid})["agreement"]["state"], "party_accepted")
        return sid

    def call(self, op: str, sid: str, **extra):
        return getattr(self.engine, op)({"tenant_id": self.TENANT, "session_id": sid, **extra})

    def request(self, sid: str) -> str:
        out = self.call("request_authorization", sid)
        self.assertEqual(out["agreement"]["state"], "pending_approval")
        return out["agreement"]["approval"]["approval_id"]

    def approve(self, approval_id: str, *, approve: bool = True) -> None:
        om, now = self.core.oversight, time.time()
        digest = om._load(approval_id)[1]["dossier_digest"]
        om.mark_presented(approval_id, self.reviewer, now=now - 30)
        om.decide(approval_id, self.reviewer, approve=approve, rationale="Reviewed exact terms, analysis and alternatives", reviewed_dossier_digest=digest, now=now - 1)

    def test_full_lifecycle_commits_exactly_once(self):
        sid = self.agreed_session()
        self.approve(self.request(sid))
        out = self.call("authorize_agreement", sid)
        self.assertEqual((out["agreement"]["state"], out["authorization_reason"]), ("authorized", "ok"))
        self.assertEqual(self.call("commit_agreement", sid)["agreement"]["state"], "committed")
        self.assertEqual(len(self.effects), 1)
        with self.assertRaises(NegotiationError):  # a second commit can neither re-run the effect nor reuse the approval
            self.call("commit_agreement", sid)
        self.assertEqual(len(self.effects), 1)

    def test_commit_without_authorization_is_refused(self):
        sid = self.agreed_session()
        with self.assertRaises(NegotiationError):
            self.call("commit_agreement", sid)
        self.request(sid)
        with self.assertRaises(NegotiationError):
            self.call("commit_agreement", sid)
        self.assertEqual(self.effects, [])

    def test_pending_and_rejected_approvals_do_not_authorize(self):
        sid = self.agreed_session()
        approval_id = self.request(sid)
        self.assertEqual(self.call("authorize_agreement", sid)["authorization_reason"], "approval_pending")
        self.approve(approval_id, approve=False)
        out = self.call("authorize_agreement", sid)
        self.assertEqual(out["authorization_reason"], "approval_rejected")
        self.assertEqual(out["agreement"]["state"], "rejected")

    def test_revocation_after_approval_blocks_the_commit(self):
        sid = self.agreed_session()
        approval_id = self.request(sid)
        self.approve(approval_id)
        self.assertEqual(self.call("authorize_agreement", sid)["agreement"]["state"], "authorized")
        self.core.oversight.revoke(approval_id, self.reviewer, "terms were not cleared by legal")
        with self.assertRaises(NegotiationAuthorizationError):
            self.call("commit_agreement", sid)
        self.assertEqual(self.effects, [])
        self.assertEqual(self.call("get_status", sid)["session"]["agreement"]["state"], "party_accepted")

    def test_approval_is_bound_to_the_exact_agreement_content(self):
        sid = self.agreed_session()
        approval_id = self.request(sid)
        self.approve(approval_id)
        binding = self.engine._sessions[(self.TENANT, sid)].agreement.binding()
        self.assertEqual(self.approvals.verify(approval_id, binding), (True, "ok"))
        for field, value in (("terms", {**binding["terms"], "price": 999.0}), ("offer_digest", "f" * 64), ("revision", binding["revision"] + 1), ("parties", ["buyer", "mallory"])):
            changed = {**binding, field: value}
            ok, reason = self.approvals.verify(approval_id, changed)
            self.assertFalse(ok, field)
            self.assertTrue(reason.startswith("material_change"), (field, reason))

    def test_approval_is_single_use(self):
        sid = self.agreed_session()
        approval_id = self.request(sid)
        self.approve(approval_id)
        self.call("authorize_agreement", sid)
        self.call("commit_agreement", sid)
        binding = self.engine._sessions[(self.TENANT, sid)].agreement.binding()
        self.assertFalse(self.approvals.verify(approval_id, binding)[0])

    def test_downstream_exception_is_an_unknown_outcome_not_a_failure(self):
        """A handler that raises may or may not have produced its effect, so the gateway reports INDETERMINATE."""
        sid = self.agreed_session()
        self.approve(self.request(sid))
        self.call("authorize_agreement", sid)
        self.fail_next = True
        self.assertEqual(self.call("commit_agreement", sid)["agreement"]["state"], "commit_unknown")
        self.fail_next = False
        with self.assertRaises(NegotiationError):  # no automatic retry
            self.call("commit_agreement", sid)
        self.assertEqual(self.call("reconcile_agreement", sid)["agreement"]["state"], "commit_unknown")  # the journal has no proof either way
        self.assertEqual(self.effects, [])

    def test_unknown_outcome_is_never_retried_automatically(self):
        class Uncertain:
            def __init__(self):
                self.calls = 0
                self.journal: str | None = None

            def commit(self, binding, *, approval_id, idempotency_key):
                self.calls += 1
                raise ConnectionError("link dropped after dispatch")

            def inspect(self, agreement_id, key):
                return self.journal

        uncertain = Uncertain()
        self.engine.bind_trusted_runtime(committer=uncertain)
        sid = self.agreed_session()
        self.approve(self.request(sid))
        self.call("authorize_agreement", sid)
        with self.assertRaises(NegotiationAuthorizationError) as caught:
            self.call("commit_agreement", sid)
        self.assertEqual(caught.exception.code, "NEG-1411")
        self.assertEqual(self.call("get_status", sid)["session"]["agreement"]["state"], "commit_unknown")
        with self.assertRaises(NegotiationError):
            self.call("commit_agreement", sid)
        self.assertEqual(uncertain.calls, 1)
        self.assertEqual(self.call("reconcile_agreement", sid)["agreement"]["state"], "commit_unknown")  # no evidence, no change
        uncertain.journal = "committed"
        self.assertEqual(self.call("reconcile_agreement", sid)["agreement"]["state"], "committed")

    def test_gateway_denial_is_a_definitive_failure_and_spends_the_approval(self):
        denied = GatewayCommitPort(self.gateway, "forged-session", operation="negotiation.commit", principal="negotiation-principal")
        self.engine.bind_trusted_runtime(committer=denied)
        sid = self.agreed_session()
        self.approve(self.request(sid))
        self.call("authorize_agreement", sid)
        self.assertEqual(self.call("commit_agreement", sid)["agreement"]["state"], "party_accepted")
        self.assertEqual(self.effects, [])
        with self.assertRaises(NegotiationError):  # the spent approval cannot be reused; a fresh one is required
            self.call("commit_agreement", sid)

    def test_requester_cannot_approve_its_own_agreement(self):
        sid = self.agreed_session()
        approval_id = self.request(sid)
        digest = self.core.oversight._load(approval_id)[1]["dossier_digest"]
        with self.assertRaises(OversightError):
            self.core.oversight.decide(approval_id, self.human("svc-negotiation"), approve=True, rationale="Self approval attempt of the agreement", reviewed_dossier_digest=digest)


if __name__ == "__main__":
    unittest.main()

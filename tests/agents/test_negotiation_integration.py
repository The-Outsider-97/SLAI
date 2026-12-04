"""NegotiationAgent integration with existing SLAI services (no reimplementation, no mocked services).

* AgentFactory creation and BaseAgent runtime lifecycle.
* SecureMemory persistence, restart recovery, tenant isolation and deletion (real class; the repository's own shim
  stands in for torch only when torch is absent, exactly as the deletion-adapter tests do).
* Sender-bound ``AgentCommunication`` with its native signed journal for external delivery.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.negotiation.negotiation_engine import NegotiationEngine
from src.agents.negotiation.negotiation_types import NegotiationSettings
from src.agents.negotiation.utils.negotiation_errors import NegotiationDependencyError, NegotiationError
from tests.agents.test_negotiation_protocol_security import DOMAIN, accept_event, make_session, prefs
from tests.compliance.test_deletion_adapters import _shim_and_import


class FactoryLifecycleTests(unittest.TestCase):
    def test_factory_builds_the_agent_from_the_registry(self):
        from src.agents.agent_factory import AgentFactory
        from src.agents.negotiation_agent import NegotiationAgent

        factory = AgentFactory()
        agent = factory.create("negotiation_agent", SharedMemory())
        self.addCleanup(agent.shutdown)
        self.assertIsInstance(agent, NegotiationAgent)
        report = factory.get_agent_dependency_report("negotiation")
        self.assertFalse(report.get("torch_required", False))

    def test_runtime_lifecycle_and_shutdown_are_idempotent(self):
        from src.agents.negotiation_agent import NegotiationAgent
        from src.agents.runtime_contracts import RuntimeLifecycle

        agent = NegotiationAgent(SharedMemory(), None)
        self.assertEqual(agent.diagnostics()["enabled"], True)
        agent.shutdown()
        agent.shutdown()
        self.assertEqual(agent._runtime_status.lifecycle, RuntimeLifecycle.STOPPED)

    def test_trusted_binding_is_module_level_and_installs_the_ports(self):
        from src.agents.negotiation_agent import NegotiationAgent, bind_trusted_runtime

        agent = NegotiationAgent(SharedMemory(), None)
        self.addCleanup(agent.shutdown)
        bind_trusted_runtime(agent, identity_resolver=lambda session_id, party: f"idp:{party}")
        self.assertIsNotNone(agent._engine._identity)
        with self.assertRaises(NegotiationError):
            bind_trusted_runtime(object())  # type: ignore[arg-type]


class PersistenceTests(unittest.TestCase):
    TENANT = "tenant-a"

    @classmethod
    def setUpClass(cls):
        try:
            _, cls.SecureMemory, _ = _shim_and_import()
        except Exception as exc:
            raise unittest.SkipTest(f"SecureMemory is not importable in this environment: {type(exc).__name__}: {exc}")

    def setUp(self):
        self.store = self.SecureMemory(namespace=f"negotiation-{id(self)}")
        self.engine = NegotiationEngine(memory_store=self.store)

    def test_session_survives_an_engine_restart(self):
        sid = make_session(self.engine, tenant_id=self.TENANT)
        offer = self.engine.step({"tenant_id": self.TENANT, "session_id": sid, "event": {"type": "propose"}})["offer"]
        before = self.engine.get_status({"tenant_id": self.TENANT, "session_id": sid})["session"]
        restarted = NegotiationEngine(memory_store=self.store)
        after = restarted.get_status({"tenant_id": self.TENANT, "session_id": sid})["session"]
        for key in ("revision", "round", "status", "config_revision", "current_offer"):
            self.assertEqual(after[key], before[key], key)
        out = restarted.step({"tenant_id": self.TENANT, "session_id": sid, "event": accept_event(offer)})
        self.assertTrue(out["agreed"])

    def test_other_tenants_cannot_load_a_session(self):
        sid = make_session(self.engine, tenant_id=self.TENANT)
        restarted = NegotiationEngine(memory_store=self.store)
        with self.assertRaises(NegotiationError):
            restarted.get_status({"tenant_id": "tenant-b", "session_id": sid})

    def test_stored_snapshot_is_pinned_to_its_configuration(self):
        sid = make_session(self.engine, tenant_id=self.TENANT)
        fingerprint = self.engine.get_status({"tenant_id": self.TENANT, "session_id": sid})["session"]["config_revision"]
        raw = self.engine.settings.values.as_dict()
        raw["strategy"]["bidding"]["beta_boulware"] = 0.3  # a different configuration after the session began
        changed = NegotiationEngine(settings=NegotiationSettings.from_mapping(raw), memory_store=self.store)
        self.assertNotEqual(changed.settings.revision, fingerprint)
        restored = changed.get_status({"tenant_id": self.TENANT, "session_id": sid})["session"]
        self.assertEqual(restored["config_revision"], fingerprint)  # the session keeps the configuration it started with

    def test_delete_session_removes_the_stored_entry(self):
        sid = make_session(self.engine, tenant_id=self.TENANT)
        self.engine.close_session({"tenant_id": self.TENANT, "session_id": sid})
        self.engine.delete_session({"tenant_id": self.TENANT, "session_id": sid})
        restarted = NegotiationEngine(memory_store=self.store)
        with self.assertRaises(NegotiationError):
            restarted.get_status({"tenant_id": self.TENANT, "session_id": sid})

    def test_experience_records_hold_no_terms_or_preferences(self):
        sid = make_session(self.engine, tenant_id=self.TENANT)
        offer = self.engine.step({"tenant_id": self.TENANT, "session_id": sid, "event": {"type": "propose"}})["offer"]
        self.engine.step({"tenant_id": self.TENANT, "session_id": sid, "event": accept_event(offer)})
        self.engine.analyze_outcome({"tenant_id": self.TENANT, "session_id": sid, "record_experience": True})
        records = self.engine._memory.experiences(self.TENANT)
        self.assertEqual(len(records), 1)
        blob = repr(records)
        for private in ("reservation", "0.3", "delivery", "buyer", "seller", sid):
            self.assertNotIn(private, blob, private)

    def test_agent_publishes_nothing_but_summaries_when_persistence_is_bound(self):
        from src.agents.negotiation_agent import NegotiationAgent, bind_trusted_runtime

        shared = SharedMemory()
        agent = NegotiationAgent(shared, None)
        self.addCleanup(agent.shutdown)
        bind_trusted_runtime(agent, memory_store=self.store)
        out = agent.create_session(parties=["buyer", "seller"], self_party="buyer", domain=DOMAIN, preferences=prefs(0.4137), seed=1, rounds=6)
        self.assertEqual(out["status"], "success")
        restarted = NegotiationEngine(memory_store=self.store)
        self.assertEqual(restarted.get_status({"session_id": out["data"]["session"]["session_id"]})["session"]["status"], "open")
        self.assertNotIn("0.4137", repr(shared.get("negotiation_agent.latest")))


class ExternalDeliveryTests(unittest.TestCase):
    def setUp(self):
        from src.communication import AgentCommunication
        from src.communication.communication_storage import CommunicationJournal

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        directory = Path(self.tmp.name) / "journal"
        pin = CommunicationJournal.initialize(directory)
        self.journal = CommunicationJournal(directory, pin)
        self.delivered: list[tuple[str, dict]] = []
        self.allow, self.break_link = True, False
        self.AgentCommunication = AgentCommunication

        def deliver(recipient, record):
            if self.break_link:
                raise ConnectionError("link dropped")
            self.delivered.append((recipient, record))

        self.communication = AgentCommunication("negotiation_agent", self.journal, lambda record: self.allow, lambda record: record, deliver)
        raw = NegotiationEngine().settings.values.as_dict()
        raw["external"]["enabled"] = True
        raw["external"]["require_governance_boundary"] = False
        self.engine = NegotiationEngine(settings=NegotiationSettings.from_mapping(raw))
        self.engine.bind_trusted_runtime(communication=self.communication, identity_resolver=lambda sid, party: f"idp:{party}")

    def propose(self):
        sid = make_session(self.engine, mode="represented_party")
        return sid, self.engine.step({"session_id": sid, "event": {"type": "propose"}})

    def test_offer_is_delivered_through_the_sender_bound_api(self):
        sid, out = self.propose()
        self.assertEqual(out["delivery"]["status"], "ok")
        self.assertEqual(out["delivery"]["recipients"]["seller"]["status"], "sent")
        (recipient, record), = self.delivered
        self.assertEqual((recipient, record["sender"], record["kind"], record["session_id"]), ("seller", "negotiation_agent", "request", sid))
        self.assertEqual(record["payload"]["offer"]["terms"], out["offer"]["terms"])
        self.assertNotIn("idempotency_key", record["payload"]["offer"])

    def test_denied_delivery_keeps_the_offer_and_is_reported(self):
        self.allow = False
        _, out = self.propose()
        self.assertEqual(out["delivery"]["recipients"]["seller"]["status"], "denied")
        self.assertEqual(out["delivery"]["status"], "attention")
        self.assertIsNotNone(out["offer"])
        self.assertEqual(self.delivered, [])

    def test_uncertain_delivery_is_reported_with_its_message_id_and_not_retried(self):
        self.break_link = True
        _, out = self.propose()
        seller = out["delivery"]["recipients"]["seller"]
        self.assertEqual(seller["status"], "unknown")
        self.assertTrue(seller["message_id"])
        self.assertEqual(self.delivered, [])

    def test_enabled_without_a_communication_runtime_is_refused(self):
        raw = NegotiationEngine().settings.values.as_dict()
        raw["external"]["enabled"], raw["external"]["require_governance_boundary"] = True, False
        engine = NegotiationEngine(settings=NegotiationSettings.from_mapping(raw))
        sid = make_session(engine, mode="represented_party")
        with self.assertRaises(NegotiationDependencyError):
            engine.step({"session_id": sid, "event": {"type": "propose"}})

    def test_enabled_without_the_governance_boundary_is_refused_by_default(self):
        raw = NegotiationEngine().settings.values.as_dict()
        raw["external"]["enabled"] = True
        engine = NegotiationEngine(settings=NegotiationSettings.from_mapping(raw))
        engine.bind_trusted_runtime(communication=self.communication, identity_resolver=lambda sid, party: f"idp:{party}")
        sid = make_session(engine, mode="represented_party")
        with self.assertRaises(NegotiationDependencyError):
            engine.step({"session_id": sid, "event": {"type": "propose"}})

    def test_advisory_sessions_never_send_even_when_external_mode_is_on(self):
        sid = make_session(self.engine)
        out = self.engine.step({"session_id": sid, "event": {"type": "propose"}})
        self.assertEqual(out["delivery"], {"status": "not_sent", "reason": "mode_not_external"})
        self.assertEqual(self.delivered, [])


if __name__ == "__main__":
    unittest.main()

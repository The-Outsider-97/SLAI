"""Live boundary against the real Governance approval manager and Execution command gateway.

The only doubles are the actuator handler, the protection signal and the gateway authority: SLAI has no
system-specific actuator for Control, which is why live operation is disabled in the shipped configuration.
"""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from src.agents.control.control_engine import ControlEngine
from src.agents.control_agent import ControlAgent
from src.agents.control.control_interface import GatewayEffectPort, OversightApprovalPort
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.execution.command_gateway import Capability, CommandGateway, Decision, Outcome
from src.agents.governance.agent_gate import AgentGate, install_gate
from src.agents.governance.processing_context import GovernanceDenied
from src.agents.provenance.provenance_store import ProvenanceStore
from src.agents.provenance_agent import ProvenanceAgent
from src.agents.safety.secure_memory import SecureMemory
from tests.agents.control_fixtures import LQR1, SCALAR_STABLE, Protection, open_session, settings
from tests.compliance._fixtures import GovernanceTestCase

T = "tenant-a"
PLANT = {**SCALAR_STABLE, "time_base": "unix", "sample_period": 2.0,
         "constraints": {"input_lower": [-5], "input_upper": [5]}}


class Authority:
    permitted = True

    def authorize(self, context, command, capability):
        return Decision(self.permitted and context == "trusted", "control-service")


class RealBoundaryTests(GovernanceTestCase):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.authority, self.actuated = Authority(), []
        self.gateway = CommandGateway(Path(directory.name) / "journal.sqlite", self.authority)
        self.addCleanup(self.gateway.close)
        self.gateway.register(Capability("control.apply", lambda command: self.actuated.append(command.parameters["input"])))
        self.started = time.time() - PLANT["sample_period"]
        self.requester = self.ident("control-service", tenant=T)
        self.reviewer = self.human("operator-1", tenant=T)

    def engine_for(self, **approval_options):
        approvals = OversightApprovalPort(self.core.oversight, self.requester, agent_id="control_agent", **approval_options)
        effects = GatewayEffectPort(self.gateway, "trusted", operation="control.apply", principal="control-service")
        engine = ControlEngine(settings(live__enabled=True, timing__max_clock_skew_seconds=10.0,
                                        timing__max_observation_age_seconds=60.0), memory_store=SecureMemory(namespace=f"control-int-{id(self)}"),
                               approvals=approvals, effects=effects, protection=Protection())
        engine.register_system(T, {"system": PLANT})
        return engine, open_session(engine, PLANT, LQR1, tenant=T, mode="live")

    def approve(self, engine, session_id):
        approval_id = engine.request_dispatch_authorization(T, {"session_id": session_id})["approval_id"]
        pending = self.core.oversight.pending()
        self.assertEqual([item["approval_id"] for item in pending], [approval_id])
        shown_at = time.time()
        self.core.oversight.mark_presented(approval_id, self.reviewer, now=shown_at)
        return approval_id, shown_at

    def decide(self, approval_id, shown_at):
        digest = self.core.oversight._load(approval_id)[1]["dossier_digest"]
        self.core.oversight.decide(approval_id, self.reviewer, approve=True, rationale="Checked envelope and interlock state",
                                   reviewed_dossier_digest=digest, now=shown_at + 10)

    def propose(self, engine, session_id, sequence):
        # backdate so that consecutive observations are exactly one sample period apart without sleeping
        return engine.compute_input(T, {"session_id": session_id, "reference": {"state": [0]}, "observation": {
            "sequence": sequence, "timestamp": self.started + sequence * PLANT["sample_period"], "measurement": [1.0]}})

    def dispatch(self, engine, session_id, proposal, approval_id):
        return engine.dispatch_proposal(T, {"session_id": session_id, "proposal_id": proposal["proposal_id"],
                                            "approval_id": approval_id})

    def test_pending_approval_blocks_and_an_approved_one_actuates_once(self):
        engine, sid = self.engine_for()
        approval_id, shown_at = self.approve(engine, sid)
        proposal = self.propose(engine, sid, 1)
        early = self.dispatch(engine, sid, proposal, approval_id)
        self.assertEqual((early["status"], early["reason"]), ("blocked", "approval_rejected:approval_pending"))
        self.assertEqual(self.actuated, [])
        self.decide(approval_id, shown_at)
        done = self.dispatch(engine, sid, proposal, approval_id)
        self.assertEqual(done["status"], "applied", done)
        self.assertEqual(self.actuated, [proposal["input"]])
        self.assertEqual(self.gateway.inspect("control-service", "control:system:scalar", proposal["proposal_id"]),
                         Outcome.SUCCEEDED)
        self.assertEqual(self.dispatch(engine, sid, proposal, approval_id)["reason"], "proposal_already_used")
        self.assertEqual(len(self.actuated), 1)

    def test_declared_reuse_is_bounded_by_the_approval_manager(self):
        engine, sid = self.engine_for(max_uses=2)
        approval_id, shown_at = self.approve(engine, sid)
        self.decide(approval_id, shown_at)
        outcomes = []
        for sequence in (1, 2, 3):
            proposal = self.propose(engine, sid, sequence)
            outcomes.append(self.dispatch(engine, sid, proposal, approval_id))
        self.assertEqual([o["status"] for o in outcomes], ["applied", "applied", "blocked"], outcomes)
        self.assertEqual(len(self.actuated), 2)

    def test_gateway_denial_is_not_reported_as_applied(self):
        engine, sid = self.engine_for()
        approval_id, shown_at = self.approve(engine, sid)
        self.decide(approval_id, shown_at)
        self.authority.permitted = False
        out = self.dispatch(engine, sid, self.propose(engine, sid, 1), approval_id)
        self.assertEqual((out["status"], out["dispatched"]), ("rejected", False))
        self.assertEqual(self.actuated, [])


class ProvenanceTests(unittest.TestCase):
    def test_revisions_are_recorded_by_the_real_provenance_agent(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        provenance = ProvenanceAgent(SharedMemory(), None, {})
        provenance.provenance_store = ProvenanceStore(Path(directory.name) / "store.json")
        engine = ControlEngine(provenance=provenance)
        recorded = []
        real = provenance.record_event
        provenance.record_event = lambda event: recorded.append(real(event)) or recorded[-1]
        engine.register_system("t1", {"system": SCALAR_STABLE})
        sid = open_session(engine, SCALAR_STABLE, LQR1)
        engine.close_session("t1", {"session_id": sid})
        self.assertEqual([item["label"] for item in recorded], ["system_registered", "session_initialized", "session_closed"])
        stored = provenance.provenance_store.get_entity(recorded[1]["entity_id"])
        self.assertEqual(stored["metadata"]["system_version"], 1)
        self.assertEqual(stored["metadata"]["config_revision"], engine.settings.revision)


class GovernanceGateTests(GovernanceTestCase):
    def test_an_enforcing_gate_stops_direct_and_delegated_calls_before_control_runs(self):
        agent = ControlAgent(SharedMemory(), None)
        self.addCleanup(agent.shutdown)
        install_gate(AgentGate(self.core, mode="enforce", classify_default_inputs=False, internal_service_identity=False))
        self.addCleanup(install_gate, None)
        calls = (lambda: agent.register_system(system=PLANT),                                  # direct capability call
                 lambda: agent.execute({"operation": "register_system", "payload": {"system": PLANT}}),
                 lambda: agent.compute_input(session_id="s", observation={}, reference={}))
        for call in calls:
            with self.assertRaises(GovernanceDenied):
                call()
        self.assertEqual(agent.metrics_snapshot()["requests_total"], 0)                        # perform_task never ran


if __name__ == "__main__":
    unittest.main()

"""Nonbinding negotiation scenarios through the same engine used by AgentFactory."""

import concurrent.futures
from pathlib import Path
import math
import unittest

from src.agents.negotiation.modules.bargaining_engine import nash_score, rubinstein
from src.agents.negotiation.modules.bidding_strategy import candidates
from src.agents.negotiation.negotiation_engine import NegotiationEngine
from src.agents.negotiation.utils.negotiation_errors import NegotiationError, ProtocolError
from src.agents.negotiation.negotiation_types import Domain


def profile(scores, reservation=0):
    return {
        "issues": {"x": {"weight": 1, "scores": scores}},
        "outside": 0,
        "reservation": reservation,
    }


def scenario():
    return {"parties": ["a", "b"], "domain": {"issues": {"x": [0, 1, 2]}}}


class Simulation(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.e = NegotiationEngine(session_cap=2, clock=lambda: self.now)
        self.token = self.e.dispatch("create_session", scenario())["session"]

    def call(self, operation, revision=0, **payload):
        return self.e.dispatch(operation, {"session": self.token, "revision": revision, **payload})

    def offer(self, x, party="a", revision=0):
        return self.call(
            "step", revision, event={"kind": "offer", "party": party, "terms": {"x": x}}
        )

    def test_numeric_type_confusion_and_constraints(self):
        domain = Domain.parse(
            {"issues": {"x": [0, 1], "y": ["yes", "no"]}, "forbidden": [{"x": 1, "y": "no"}]}
        )
        self.assertEqual(len(list(candidates(domain, 16, 1))), 3)
        with self.assertRaises(NegotiationError):
            domain.terms({"x": True, "y": "no"})

    def test_exponential_search_is_unique_seeded_and_bounded(self):
        domain = Domain.parse({"issues": {str(i): list(range(100)) for i in range(16)}})
        first = list(candidates(domain, 17, 100))
        self.assertEqual(first, list(candidates(domain, 17, 100)))
        self.assertEqual(len({tuple(b.values()) for b in first}), 17)

    def test_requires_preferences_and_rejects_nonfinite(self):
        self.assertEqual(self.call("evaluate_offer", party="a")["decision"], "clarify")
        for bad in [math.inf, math.nan, True, -0.5]:
            with self.subTest(bad=bad), self.assertRaises(NegotiationError):
                self.call("evaluate_offer", party="a", preferences=profile([bad, 0, 1]))

    def test_floor_and_deadline(self):
        token = self.e.dispatch("create_session", {**scenario(), "rounds": 1})["session"]
        self.token = token
        self.offer(0)
        self.assertEqual(
            self.call("evaluate_offer", 1, party="b", preferences=profile([0, 0.5, 1], 0.1))[
                "decision"
            ],
            "no_deal",
        )
        self.assertEqual(
            self.call("evaluate_offer", 1, party="b", preferences=profile([1, 0.5, 0]))["decision"],
            "recommend_accept",
        )
        self.assertEqual(self.call("analyze_outcome", 1)["status"], "open")

    def test_exact_agreement_and_replay(self):
        self.offer(0)
        self.offer(2, "b", 1)
        with self.assertRaises(ProtocolError):
            self.call("step", 2, event={"kind": "accept", "party": "a", "offer_revision": 1})
        self.call("step", 2, event={"kind": "accept", "party": "a", "offer_revision": 2})
        outcome = self.call("analyze_outcome", 3)
        self.assertEqual(outcome["agreement"]["terms"], {"x": 2})
        self.assertFalse(outcome["binding"])
        with self.assertRaises(ProtocolError):
            self.offer(1, "a", 3)

    def test_concurrent_competition(self):
        def attempt(x):
            try:
                self.offer(x)
                return True
            except ProtocolError:
                return False

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            self.assertEqual(sum(pool.map(attempt, (1, 2))), 1)

    def test_foreign_party_and_turn(self):
        for party in ("c", "b"):
            with self.assertRaises(ProtocolError):
                self.offer(0, party)
        self.assertEqual(self.offer(2)["revision"], 1)

    def test_expiry_and_isolation(self):
        other = NegotiationEngine(session_cap=1)
        with self.assertRaises(ProtocolError):
            other.dispatch("get_status", {"session": self.token})
        self.now = 901
        with self.assertRaises(ProtocolError):
            self.e.dispatch("get_status", {"session": self.token})

    def test_neutral_nash_on_actual_pareto_front(self):
        result = self.call(
            "mediate", disclosed_profiles={"a": profile([1, 0.6, 0]), "b": profile([0, 0.6, 1])}
        )
        self.assertTrue(result["exhaustive"])
        self.assertEqual(result["terms"], {"x": 1})
        self.assertIsNone(
            self.call(
                "mediate",
                disclosed_profiles={"a": profile([1, 0.6, 0], 0.9), "b": profile([0, 0.6, 1], 0.9)},
            )["terms"]
        )

    def test_allocation_requires_feasibility_and_explicit_consent(self):
        group = {
            "members": ["a", "b"],
            "value": 1,
            "allocation": {"a": 0.4, "b": 0.6},
            "outside": {"a": 0.5, "b": 0},
        }
        result = self.call("evaluate_coalition", groups=[group])
        self.assertFalse(result["individually_rational"])
        self.assertEqual(result["consent"], "unrequested")
        with self.assertRaises(NegotiationError):
            self.call("evaluate_coalition", groups=[{**group, "value": 2}])

    def test_conditional_and_partial(self):
        self.token = self.e.dispatch(
            "create_session",
            {
                "parties": ["a", "b", "c"],
                "domain": {"issues": {"x": [1, 2], "y": ["later", "now"]}},
            },
        )["session"]
        self.call(
            "step",
            event={"kind": "offer", "terms": {"x": 1}, "party": "a", "conditions": ["review"]},
        )
        pref = profile([1, 0])
        pref["issues"]["y"] = {"weight": 0, "scores": [0, 1]}
        self.assertEqual(
            self.call("evaluate_offer", 1, party="b", preferences=pref)["decision"], "review"
        )
        for revision, party in enumerate(("b", "c"), 1):
            self.call(
                "step", revision, event={"kind": "accept", "party": party, "offer_revision": 1}
            )
        agreement = self.call("analyze_outcome", 3)["agreement"]
        self.assertEqual((agreement["outstanding"], agreement["conditions"]), (["y"], ["review"]))

    def test_external_effect_denied(self):
        with self.assertRaises(NegotiationError):
            self.call("request_commitment", approval=True)
        with self.assertRaises(NegotiationError):
            self.e.dispatch("create_session", {**scenario(), "mode": "external"})

    def test_analytical_references(self):
        self.assertIsNone(nash_score([0.1, 0.2], [0.2, 0]))
        self.assertEqual(nash_score([0.2, 0.2], [0.2, 0]), (0, 0))
        self.assertAlmostEqual(rubinstein(0.9, 0.9)[0], 1 / 1.9)


class Architecture(unittest.TestCase):
    def test_loader_and_file_cap(self):
        root = Path(__file__).resolve().parents[2] / "src/agents"
        loader = Path("utils/config_loader.py")
        self.assertEqual(
            (root / "negotiation" / loader).read_text().lower().replace("negotiation", "reasoning"),
            (root / "reasoning" / loader).read_text().lower(),
        )
        self.assertLess(len(list((root / "negotiation").rglob("*.py"))), 25)
        agent = (root / "negotiation_agent.py").read_text()
        self.assertNotIn("negotiation_config", agent)
        self.assertNotIn("negotiation_memory", agent)

    def test_factory_execute_and_privacy(self):
        from src.agents.agent_factory import AgentFactory
        from src.agents.collaborative.shared_memory import SharedMemory

        factory = AgentFactory()
        agent = factory.create("negotiation_agent", SharedMemory())
        result = agent.execute({"operation": "create_session", "payload": scenario()})
        self.assertEqual(result["mode"], "simulation")
        self.assertNotIn(result["session"], str(agent.last_execution))


class InferenceAndDispatch(unittest.TestCase):
    def test_normalization_and_zero_likelihood(self):
        from src.agents.negotiation.modules.opponent_model import hypothesis_affinity

        d = Domain.parse({"issues": {"x": [0, 1]}})
        h = [
            {"prior": 0.5, "likelihoods": {"x": [0.75, 0.25]}},
            {"prior": 0.5, "likelihoods": {"x": [0.25, 0.75]}},
        ]
        score = hypothesis_affinity(d, h, [{"x": 0}])
        self.assertAlmostEqual(score({"x": 0}), 0.625)
        self.assertAlmostEqual(score({"x": 1}), 0.375)
        h = [{"prior": 1, "likelihoods": {"x": [1, 0]}}]
        self.assertIsNone(hypothesis_affinity(d, h, [{"x": 1}]))

    def test_orchestrator_dispatch(self):
        from src.agents.agent_factory import AgentFactory
        from src.agents.collaborative.shared_memory import SharedMemory

        factory = AgentFactory()
        orchestrator = factory.create("orchestrator", SharedMemory())
        task = {"operation": "create_session", "payload": scenario()}
        result = orchestrator.perform_task(
            {"specialty": "negotiation", "action": "execute", "task_data": {"input_data": task}}
        )
        self.assertEqual(result["mode"], "simulation")

    def test_scoped_recovery(self):
        from tests.compliance.test_deletion_adapters import _shim_and_import
        from src.agents.negotiation.negotiation_memory import SimulationArchive

        _, secure, _ = _shim_and_import()
        store = secure(namespace="negotiation-recovery-test")

        def archive(tenant):
            return SimulationArchive(
                store,
                tenant=tenant,
                access_context=store.internal_context(
                    "simulation_recovery", principal="negotiation", tenant_id=tenant
                ),
            )

        source = NegotiationEngine(session_cap=1)
        token = source.dispatch("create_session", scenario())["session"]
        source.dispatch(
            "step",
            {
                "session": token,
                "revision": 0,
                "event": {"kind": "offer", "party": "a", "terms": {"x": 1}},
            },
        )
        reference = source.checkpoint_simulation(token, archive("tenant1"))
        restored = NegotiationEngine(session_cap=1)
        with self.assertRaises(NegotiationError):
            restored.recover_simulation(reference, archive("tenant2"))
        copy = restored.recover_simulation(reference, archive("tenant1"))
        self.assertNotEqual(token, copy["session"])
        self.assertEqual(copy["revision"], 1)

    def test_coalition_bound(self):
        from src.agents.negotiation.modules.coalition_engine import search_partition

        values = [
            {"members": ["a"], "value": 2},
            {"members": ["b"], "value": 3},
            {"members": ["a", "b"], "value": 8},
        ]
        outside = {"a": 2, "b": 3}
        self.assertFalse(search_partition(("a", "b"), values, outside, 1)["exhaustive"])
        result = search_partition(("a", "b"), values, outside, 16)
        self.assertTrue(result["exhaustive"])
        self.assertEqual(result["value"], 8)

    def test_denial_precedes_state_change(self):
        import tempfile
        from src.agents.negotiation_agent import NegotiationAgent
        from src.agents.collaborative.shared_memory import SharedMemory
        from src.agents.governance.agent_gate import install_gate, installed_gate
        from tests.compliance.test_agent_gate import make_gate
        from src.agents.governance.core import GovernanceCore
        from src.agents.governance.processing_context import GovernanceDenied

        agent = NegotiationAgent(SharedMemory(), None)
        with tempfile.TemporaryDirectory() as directory:
            core = GovernanceCore(directory, master_key=b"x" * 32)
            previous = installed_gate()
            try:
                install_gate(make_gate(core, mode="enforce"))
                task = {
                    "operation": "create_session",
                    "payload": scenario(),
                    "governance_context": "untrusted",
                }
                with self.assertRaises(GovernanceDenied):
                    agent.execute(task)
                self.assertEqual(len(agent._engine._sessions), 0)
            finally:
                install_gate(previous)
                core.close()

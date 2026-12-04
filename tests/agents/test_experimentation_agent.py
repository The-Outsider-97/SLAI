"""ExperimentationAgent faÃ§ade: factory, configuration contract, governed envelope, limits, shared-memory hygiene and end-to-end operation."""
from __future__ import annotations

import json
import unittest

from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.experimentation.utils.experimentation_errors import ExperimentationConfigurationError
from tests.agents.experimentation_kit import protocol, sim_runner, units
from tests.compliance.test_deletion_adapters import _shim_and_import


def make_agent(config=None, memory=None, **bind):
    from src.agents.experimentation_agent import ExperimentationAgent, bind_trusted_runtime

    agent = ExperimentationAgent(memory or SharedMemory(), None, config)
    bind_trusted_runtime(agent, runners={"sim": sim_runner(0.5)}, **bind)
    return agent


class FactoryAndConfigTests(unittest.TestCase):
    def test_factory_builds_the_agent_and_reports_its_dependencies(self):
        from src.agents.agent_factory import AgentFactory
        from src.agents.experimentation_agent import ExperimentationAgent

        factory = AgentFactory()
        agent = factory.create("experimentation_agent", SharedMemory())
        self.addCleanup(agent.shutdown)
        self.assertIsInstance(agent, ExperimentationAgent)
        for alias in ("experimentation", "experimentation_agent"):
            self.assertIsNotNone(factory.get_agent_dependency_report(alias))
        self.assertFalse(factory.get_agent_dependency_report("experimentation").get("torch_required", False))

    def test_invalid_agent_configuration_is_rejected(self):
        from src.agents.experimentation_agent import ExperimentationAgent

        for bad in ({"unknown_setting": 1}, {"enabled": "yes"}, {"max_units": 0}, {"max_units": True}, {"timeout_seconds": -1}, {"allowed_operations": ["format_disk"]}, {"allowed_operations": []}):
            with self.assertRaises(ExperimentationConfigurationError, msg=str(bad)):
                ExperimentationAgent(SharedMemory(), None, bad)
        with self.assertRaises(ExperimentationConfigurationError):
            ExperimentationAgent(SharedMemory(), None, ["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_agent_config_carries_no_statistical_parameters(self):
        from src.agents.base.utils.main_config_loader import get_config_section

        section = get_config_section("experimentation_agent")
        self.assertTrue({"enabled", "timeout_seconds"} <= set(section))
        self.assertFalse({"alpha", "power", "methods", "designs", "defaults", "validity"} & set(section))

    def test_disabled_agent_fails_closed(self):
        from src.agents.experimentation_agent import ExperimentationAgent

        agent = ExperimentationAgent(SharedMemory(), None, {"enabled": False})
        self.addCleanup(agent.shutdown)
        out = agent.estimate_sample_size(design="two_arm")
        self.assertEqual(out["status"], "failed")
        self.assertIn("disabled", out["error"])

    def test_allowed_operations_restrict_the_surface(self):
        from src.agents.experimentation_agent import ExperimentationAgent

        agent = ExperimentationAgent(SharedMemory(), None, {"allowed_operations": ["get_status"]})
        self.addCleanup(agent.shutdown)
        self.assertEqual(agent.register_protocol(protocol=protocol())["status"], "failed")

    def test_trusted_binding_is_module_level_not_a_delegable_method(self):
        from src.agents.experimentation_agent import ExperimentationAgent, bind_trusted_runtime

        self.assertFalse(hasattr(ExperimentationAgent, "bind_trusted_runtime"))
        with self.assertRaises(ExperimentationConfigurationError):
            bind_trusted_runtime(object())  # type: ignore[arg-type]


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.agent = make_agent()
        self.addCleanup(self.agent.shutdown)

    def test_success_and_failure_envelopes_are_normalized(self):
        ok = self.agent.estimate_sample_size(design="two_arm", outcome="continuous", alpha=0.05, alternative="two_sided", solve="n", power=0.8, effect=0.5, variance={"sd": 1.0, "source": "pilot"})
        self.assertEqual((ok["status"], ok["ok"], ok["operation"]), ("success", True, "estimate_sample_size"))
        self.assertEqual(ok["data"]["n_per_arm"], 64)
        bad = self.agent.get_status(experiment_id="ghost")
        self.assertEqual(bad["status"], "failed")
        self.assertEqual(bad["error_type"], "ExperimentationStateError")
        self.assertNotIn("Traceback", json.dumps(bad, default=str))

    def test_unknown_operations_fields_and_payloads_are_rejected(self):
        self.assertEqual(self.agent.execute({"operation": "rm_rf", "payload": {}})["status"], "failed")
        self.assertEqual(self.agent.execute({"operation": "get_status", "payload": {"experiment_id": "x"}, "extra": 1})["status"], "failed")
        self.assertEqual(self.agent.execute({"operation": "get_status", "payload": "x"})["status"], "failed")
        self.assertEqual(self.agent.execute("get_status")["status"], "failed")
        self.assertEqual(self.agent.execute({"operation": "get_status", "payload": {"experiment_id": "x", "arbitrary": 1}})["status"], "failed")

    def test_failures_are_not_retried_by_generic_recovery(self):
        out = self.agent.randomize(experiment_id="ghost", units=units(10))
        self.assertEqual(out["status"], "failed")
        self.assertEqual(out["attempts"], 1)
        self.assertEqual(self.agent.metrics_snapshot()["failure_types"], {"EXP-1300": 1})

    def test_metrics_and_diagnostics(self):
        self.agent.get_status(experiment_id="ghost")
        self.agent.list_experiments()
        m = self.agent.metrics_snapshot()
        self.assertEqual((m["requests_total"], m["requests_success"], m["requests_failed"]), (2, 1, 1))
        d = self.agent.diagnostics()
        self.assertTrue(d["enabled"])
        self.assertEqual(d["engine"]["runners"], ["sim"])
        self.assertFalse(d["engine"]["approvals_bound"])

    def test_shutdown_is_idempotent(self):
        from src.agents.runtime_contracts import RuntimeLifecycle

        self.agent.shutdown()
        self.agent.shutdown()
        self.assertEqual(self.agent._runtime_status.lifecycle, RuntimeLifecycle.STOPPED)


class LimitTests(unittest.TestCase):
    def test_agent_limits_narrow_the_subsystem_and_are_enforced_by_the_engine(self):
        agent = make_agent({"max_units": 30})
        self.addCleanup(agent.shutdown)
        agent.register_protocol(protocol=protocol(sample_size={"planned_units": 30, "basis": "resource_constraint"}), experiment_id="e")
        agent.authorize(experiment_id="e")
        self.assertEqual(agent.randomize(experiment_id="e", units=units(31))["status"], "failed")
        self.assertEqual(agent.randomize(experiment_id="e", units=units(30))["status"], "success")

    def test_session_limit(self):
        agent = make_agent({"max_sessions": 2})
        self.addCleanup(agent.shutdown)
        outcomes = [agent.register_protocol(protocol=protocol(), experiment_id=f"e{i}")["status"] for i in range(3)]
        self.assertEqual(outcomes, ["success", "success", "failed"])

    def test_message_size_limit(self):
        agent = make_agent({"max_message_bytes": 2000})
        self.addCleanup(agent.shutdown)
        self.assertEqual(agent.register_protocol(protocol=protocol(title="x" * 5000))["status"], "failed")


class SharedMemoryHygieneTests(unittest.TestCase):
    def test_only_scoped_summaries_are_published(self):
        memory = SharedMemory()
        agent = make_agent(memory=memory)
        self.addCleanup(agent.shutdown)
        agent.register_protocol(protocol=protocol(), experiment_id="e")
        agent.authorize(experiment_id="e")
        run = agent.randomize(experiment_id="e", units=units(60, "secret-user-"))["data"]["run"]["run_id"]
        agent.execute_run(experiment_id="e", run_id=run)
        agent.analyze(experiment_id="e", run_id=run)
        record = memory.get("experimentation_agent.experiment:e")
        self.assertEqual(set(record) - {"operation", "timestamp"}, {"experiment_id", "status", "revision", "protocol_digest", "mode", "runs", "analyses"})
        self.assertEqual(record["status"], "analyzed")
        blob = json.dumps({"rec": record, "latest": memory.get("experimentation_agent.latest")}, default=str)
        self.assertNotIn("secret-user-", blob)

    def test_publication_failure_does_not_fail_the_operation(self):
        agent = make_agent()
        self.addCleanup(agent.shutdown)

        from unittest.mock import patch
        # SharedMemory is a process-wide singleton. Restore its real method
        # after fault injection so subsequent agents retain a working store.
        with patch.object(agent.shared_memory, "set", side_effect=RuntimeError("down")):
            self.assertEqual(agent.register_protocol(protocol=protocol(), experiment_id="e")["status"], "success")
            self.assertGreaterEqual(agent.metrics_snapshot()["shared_publication_failures"], 1)
        recovered = agent.register_protocol(protocol=protocol(), experiment_id="publication-restored")
        self.assertEqual(recovered["status"], "success")
        self.assertEqual(agent.shared_memory.get("experimentation_agent.latest")["experiment_id"], "publication-restored")

    def test_previews_redact_request_content(self):
        from src.agents.experimentation_agent import ExperimentationAgent

        text = ExperimentationAgent._preview({"operation": "randomize", "payload": {"units": [{"unit_id": "secret-user-1"}]}})
        self.assertNotIn("secret-user-1", text)


class EndToEndTests(unittest.TestCase):
    def test_complete_study_through_the_agent_with_approvals_provenance_and_handoff(self):
        from tests.agents.test_experimentation_engine import Approvals, HandoffAndProvenanceTests, live

        comms, prov, ap = HandoffAndProvenanceTests.Comms(), HandoffAndProvenanceTests.Prov(), Approvals()
        agent = make_agent(approvals=ap, provenance=prov, communication=comms)
        self.addCleanup(agent.shutdown)
        agent.register_protocol(protocol=live(), experiment_id="e")
        pending = agent.authorize(experiment_id="e")
        self.assertFalse(pending["data"]["authorized"])
        self.assertTrue(agent.authorize(experiment_id="e", approval_id=pending["data"]["approval_id"])["data"]["authorized"])
        run = agent.randomize(experiment_id="e", units=units(120))["data"]["run"]["run_id"]
        self.assertEqual(agent.execute_run(experiment_id="e", run_id=run)["status"], "success")
        self.assertEqual(agent.check_validity(experiment_id="e", run_id=run)["data"]["validity"]["blocking"], False)
        analysis = agent.analyze(experiment_id="e", run_id=run)
        self.assertIn(analysis["data"]["decision"], {"supported", "significant_practically_uncertain", "inconclusive"})
        aid = analysis["data"]["analysis_id"]
        self.assertTrue(agent.reproduce(experiment_id="e", analysis_id=aid)["data"]["reproduced"])
        self.assertIn("Decision", agent.get_report(experiment_id="e")["data"]["markdown"])
        self.assertEqual(agent.handoff(experiment_id="e", analysis_id=aid, recipient="evaluation_agent")["data"]["delivery"]["status"], "sent")
        self.assertEqual(agent.cancel(experiment_id="e")["status"], "success")
        self.assertEqual(len(prov.events), 2)

    def test_stateless_planning_through_the_agent(self):
        agent = make_agent()
        self.addCleanup(agent.shutdown)
        out = agent.design_experiment(design={"type": "two_arm"}, n_units=100)
        self.assertEqual(out["status"], "success")
        self.assertEqual(agent.list_experiments()["data"]["count"], 0)


class PersistenceThroughTheAgentTests(unittest.TestCase):
    def test_experiments_survive_an_agent_restart_with_secure_memory(self):
        try:
            _, secure, _ = _shim_and_import()
        except Exception as exc:
            raise unittest.SkipTest(f"SecureMemory is not importable in this environment: {type(exc).__name__}: {exc}")
        store = secure(namespace=f"experimentation-agent-{id(self)}")
        first = make_agent(memory_store=store)
        self.addCleanup(first.shutdown)
        first.register_protocol(protocol=protocol(), experiment_id="e")
        first.authorize(experiment_id="e")
        second = make_agent(memory_store=store)
        self.addCleanup(second.shutdown)
        self.assertEqual(second.get_status(experiment_id="e")["data"]["summary"]["status"], "ready")


if __name__ == "__main__":
    unittest.main()

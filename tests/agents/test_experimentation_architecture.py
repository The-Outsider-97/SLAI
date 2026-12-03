"""ExperimentationAgent architecture: layout and file budget, integration boundaries, registration and error contract."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

from src.agents.experimentation.utils import experimentation_errors as errors
from src.agents.experimentation_agent import ExperimentationAgent, bind_trusted_runtime

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "agents" / "experimentation"
AGENT_FILE = ROOT / "src" / "agents" / "experimentation_agent.py"


class LayoutTests(unittest.TestCase):
    EXPECTED = {
        "__init__.py", "experimentation_types.py", "experimentation_memory.py", "experimentation_engine.py", "experimentation_protocol.py", "experimentation_session.py",
        "experimentation_analysis.py", "experimentation_evidence.py",
        "modules/__init__.py", "modules/hypothesis_engine.py", "modules/experimental_design.py", "modules/randomization.py", "modules/power_analysis.py",
        "modules/sequential_testing.py", "modules/information_gain.py", "modules/causal_experiment.py", "modules/replication_engine.py", "modules/validity_analysis.py",
        "utils/__init__.py", "utils/experimentation_errors.py", "utils/experimentation_helpers.py", "utils/config_loader.py",
    }

    def test_file_budget_and_layout(self):
        files = {str(p.relative_to(PACKAGE)).replace("\\", "/") for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts}
        self.assertEqual(files, self.EXPECTED)
        self.assertLess(len(files) + 1, 30)           # plus the façade: hard limit is fewer than 30 Python files
        for rel in ("configs/experimentation_config.yaml", "templates/controlled_experiment.yaml", "templates/benchmark.yaml", "templates/replication_study.yaml", "README.md"):
            self.assertTrue((PACKAGE / rel).is_file(), rel)

    def test_agent_does_not_touch_the_subsystem_configuration_or_memory(self):
        text = AGENT_FILE.read_text(encoding="utf-8")
        modules = []
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
            elif isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
        self.assertFalse([m for m in modules if "experimentation" in m and "config_loader" in m], modules)
        self.assertFalse([m for m in modules if "experimentation_memory" in m or "experimentation_session" in m], modules)
        self.assertNotIn("experimentation_config.yaml", text)
        self.assertIn("main_config_loader", " ".join(modules))

    def test_config_loader_mirrors_the_negotiation_loader(self):
        negotiation = (ROOT / "src" / "agents" / "negotiation" / "utils" / "config_loader.py").read_text(encoding="utf-8")
        ours = (PACKAGE / "utils" / "config_loader.py").read_text(encoding="utf-8")
        expected = negotiation.replace("Negotiation", "Experimentation").replace("negotiation", "experimentation").replace("a Experimentation", "an Experimentation")
        self.assertEqual(expected, ours)
        self.assertRegex(ours, r"from logs\.logger import (get_logger, PrettyPrinter|PrettyPrinter, get_logger)")

    def test_importable_without_torch(self):
        code = "import sys; sys.modules['torch']=None; import src.agents.experimentation_agent as m; assert m.ExperimentationAgent"
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(proc.returncode, 0, proc.stderr[-600:])

    def test_public_capabilities_and_private_trusted_binding(self):
        public = {n for n, v in vars(ExperimentationAgent).items() if callable(v) and not n.startswith("_")}
        capabilities = {"formulate_hypothesis", "design_experiment", "estimate_sample_size", "plan_information_gain", "register_protocol", "amend_protocol", "authorize", "randomize",
                        "execute_run", "submit_observations", "check_validity", "assess_causal", "evaluate_stopping", "analyze", "reproduce", "compare_replication",
                        "synthesize_evidence", "get_report", "get_status", "list_experiments", "cancel", "delete_experiment", "handoff"}
        self.assertTrue(capabilities <= public)
        self.assertEqual(public - capabilities, {"perform_task", "alternative_execute", "metrics_snapshot", "diagnostics", "shutdown"})
        self.assertFalse(any("bind" in n for n in public))
        self.assertTrue(callable(bind_trusted_runtime))

    def test_no_prints_or_secrets_in_the_subsystem(self):
        for path in list(PACKAGE.rglob("*.py")) + [AGENT_FILE]:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print"]
            self.assertFalse(calls, f"print() in {path.name}")
            low = path.read_text(encoding="utf-8").lower()
            for needle in ("api_key =", "password =", "secret ="):
                self.assertNotIn(needle, low, path.name)


class RegistrationTests(unittest.TestCase):
    def test_factory_alias_dependency_profile_and_spec_agree(self):
        from src.agents.agent_factory import AgentFactory

        self.assertEqual(AgentFactory.DEFAULT_ALIASES["experimentation_agent"], "experimentation")
        self.assertEqual(AgentFactory.DEFAULT_AGENT_SPECS["experimentation"]["class_name"], "ExperimentationAgent")
        self.assertFalse(AgentFactory.DEFAULT_DEPENDENCY_PROFILES["experimentation"]["torch_required"])
        cfg = yaml.safe_load((ROOT / "src" / "agents" / "base" / "configs" / "agents_config.yaml").read_text(encoding="utf-8"))
        self.assertTrue(any("experimentation_agent" in str(v) for v in cfg.values() if isinstance(v, dict)))
        section = cfg["experimentation_agent"]
        self.assertTrue(section["enabled"])
        # the agent section carries only enablement, caps and routing -- no statistical settings
        self.assertFalse({"alpha", "power", "methods", "defaults", "designs"} & set(section))
        self.assertTrue(set(section["allowed_operations"]) <= set(__import__("src.agents.experimentation_agent", fromlist=["_OPERATIONS"])._OPERATIONS))

    def test_lazy_package_export(self):
        import src.agents as agents

        self.assertEqual(agents.ExperimentationAgent.__name__, "ExperimentationAgent")


class ErrorContractTests(unittest.TestCase):
    def test_errors_derive_from_base_error_with_stable_codes(self):
        from src.agents.base.utils.base_errors import BaseError

        seen = set()
        for name in dir(errors):
            cls = getattr(errors, name)
            if isinstance(cls, type) and issubclass(cls, errors.ExperimentationError):
                self.assertTrue(issubclass(cls, BaseError))
                self.assertNotIn(cls.default_code, seen, cls)
                seen.add(cls.default_code)
                self.assertTrue(cls.default_code.startswith("EXP-"))
        self.assertGreaterEqual(len(seen), 14)

    def test_error_context_never_carries_private_data(self):
        err = errors.ExperimentationValidationError("bad", context={"observations": [1, 2, 3], "token": "sekret", "field": "alpha", "unit_ids": ["u1"]})
        text = repr(err) + str(getattr(err, "context", ""))
        for leaked in ("sekret", "[1, 2, 3]", "u1"):
            self.assertNotIn(leaked, text)
        self.assertIn("alpha", text)


if __name__ == "__main__":
    unittest.main()

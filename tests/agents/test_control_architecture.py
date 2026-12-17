"""ControlAgent and subsystem: layout, boundaries, configuration isolation and facade contract.

Real SLAI classes are used (BaseAgent, SharedMemory, the governed execution path and AgentFactory).
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents.base.utils.base_errors import BaseError
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.control.control_types import ControlSettings
from src.agents.control.utils.config_loader import load_global_config
from src.agents.control.utils.control_errors import (ControlConfigurationError, ControlError, ControlValidationError,
                                                     safe_error_context)
from src.agents.control_agent import ControlAgent, bind_trusted_runtime
from tests.agents.control_fixtures import LQR1, SCALAR_STABLE, observation

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "agents" / "control"
AGENT_FILE = ROOT / "src" / "agents" / "control_agent.py"

EXPECTED = {
    "__init__.py", "control_types.py", "control_memory.py", "control_engine.py", "control_session.py", "control_registry.py",
    "control_constraints.py", "control_diagnostics.py", "control_interface.py",
    "modules/__init__.py", "modules/pid_controller.py", "modules/state_space_controller.py", "modules/state_estimation.py",
    "modules/predictive_controller.py", "modules/robust_controller.py", "modules/system_identification.py",
    "modules/trajectory_tracking.py", "modules/safety_filter.py",
    "utils/__init__.py", "utils/control_errors.py", "utils/control_helpers.py", "utils/config_loader.py",
}
CAPABILITIES = {
    "register_system", "initialize_controller", "get_status", "estimate_state", "compute_input", "track_trajectory",
    "confirm_applied", "analyze_stability", "identify_system", "evaluate_constraints", "evaluate_controller", "pause_session",
    "reset_session", "close_session", "request_dispatch_authorization", "dispatch_proposal", "reconcile_dispatch",
}


def python_sources() -> list[Path]:
    return [*PACKAGE.rglob("*.py"), AGENT_FILE]


def imported_modules(path: Path) -> list[str]:
    modules: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            modules.append(node.module or "")
        elif isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
    return modules


def run_isolated(code: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env, timeout=600)


class LayoutTests(unittest.TestCase):
    def test_layout_and_module_cap(self):
        files = {p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py")}
        self.assertEqual(files, EXPECTED)
        self.assertLess(len(files), 30)
        self.assertTrue((PACKAGE / "configs" / "control_config.yaml").is_file())
        self.assertTrue((PACKAGE / "README.md").is_file())

    def test_agent_never_touches_subsystem_or_experimentation_configuration(self):
        modules = imported_modules(AGENT_FILE)
        self.assertFalse([m for m in modules if m.startswith("control") and "config_loader" in m], modules)
        self.assertTrue(any(m.endswith("main_config_loader") for m in modules))
        text = AGENT_FILE.read_text(encoding="utf-8")
        for forbidden in ("control_config.yaml\"", "experimentation_config", "load_control_config"):
            self.assertNotIn(forbidden, text)
        for path in python_sources():
            self.assertNotIn("experimentation", path.read_text(encoding="utf-8"), path.name)

    def test_config_loader_mirrors_the_negotiation_loader(self):
        theirs = (ROOT / "src" / "agents" / "negotiation" / "utils" / "config_loader.py").read_text(encoding="utf-8")
        ours = (PACKAGE / "utils" / "config_loader.py").read_text(encoding="utf-8")
        self.assertEqual(theirs.replace("Negotiation", "Control").replace("negotiation", "control"), ours)

    def test_logging_and_no_print_or_import_logger(self):
        for path in python_sources():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            calls = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
            self.assertNotIn("print", calls, path.name)
            self.assertNotIn("logger", imported_modules(path), path.name)

    def test_no_second_autonomy_loop_scheduler_or_transport(self):
        forbidden_roots = {"socket", "requests", "httpx", "urllib", "sched", "asyncio", "multiprocessing", "serial", "sqlite3", "pickle"}
        for path in python_sources():
            roots = {m.split(".")[0] for m in imported_modules(path)}
            self.assertFalse(roots & forbidden_roots, f"{path.name}: {roots & forbidden_roots}")
            self.assertNotIn("Thread(", path.read_text(encoding="utf-8"), path.name)

    def test_import_has_no_threads_files_or_torch(self):
        code = (
            "import sys, threading, importlib.abc\n"
            "class NoTorch(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] == 'torch': raise ImportError('torch is blocked')\n"
            "sys.meta_path.insert(0, NoTorch())\n"
            "import logs.logger\n"
            "import src.agents.control.control_engine as e, src.agents.control.control_interface\n"
            "assert 'src.agents.optimization.solvers.quadratic_solver' not in sys.modules\n"
            "assert 'src.agents.simulation.engine.base_engine' not in sys.modules\n"
            "before = threading.active_count()\n"
            "import src.agents.control_agent as m\n"
            "assert m.ControlAgent\n"
        )
        proc = run_isolated(code)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])

    def test_public_capabilities_are_the_documented_operations(self):
        public = {n for n, v in vars(ControlAgent).items() if callable(v) and not n.startswith("_")}
        self.assertTrue(CAPABILITIES <= public)
        self.assertEqual(public - CAPABILITIES, {"perform_task", "alternative_execute", "metrics_snapshot", "diagnostics", "shutdown"})
        self.assertFalse(any("bind" in n for n in public))
        self.assertTrue(callable(bind_trusted_runtime))

    def test_registration_surfaces(self):
        import src.agents as package
        from src.agents.agent_factory import AgentFactory

        self.assertIs(package.ControlAgent, ControlAgent)
        self.assertEqual(AgentFactory.DEFAULT_AGENT_SPECS["control"]["class_name"], "ControlAgent")
        self.assertEqual(AgentFactory.DEFAULT_ALIASES["control_agent"], "control")
        self.assertFalse(AgentFactory.DEFAULT_DEPENDENCY_PROFILES["control"]["torch_required"])
        agent = AgentFactory().create("control_agent", SharedMemory())
        self.addCleanup(agent.shutdown)
        self.assertIsInstance(agent, ControlAgent)


class ErrorAndConfigurationTests(unittest.TestCase):
    def test_errors_are_base_errors_with_stable_codes_and_redaction(self):
        error = ControlValidationError("bad", context={"field": "x", "state": [1.0, 2.0], "token": "secret-value"})
        self.assertIsInstance(error, ControlError)
        self.assertIsInstance(error, BaseError)
        self.assertTrue(str(error).startswith("[CTL-1200]"))
        rendered = str(error.to_dict() if hasattr(error, "to_dict") else error.__dict__)
        self.assertNotIn("secret-value", rendered)
        self.assertEqual(safe_error_context({"field": "x", "measurement": [1], "api_key": "k"}), {"field": "x"})

    def test_shipped_configuration_is_valid_and_live_is_disabled(self):
        loaded = ControlSettings.from_mapping(load_global_config())
        self.assertFalse(loaded.live_enabled)

    def test_unknown_or_missing_configuration_keys_fail(self):
        import copy

        for mutate in (lambda c: c["limits"].update(surprise=1), lambda c: c["timing"].pop("max_missed_periods"),
                       lambda c: c["live"].update(enabled="yes")):
            raw = {"control": copy.deepcopy(load_global_config()["control"])}
            mutate(raw["control"])
            with self.assertRaises(ControlConfigurationError):
                ControlSettings.from_mapping(raw)


class FacadeTests(unittest.TestCase):
    def setUp(self):
        self.memory = SharedMemory()
        self.agent = ControlAgent(self.memory, None)
        self.addCleanup(self.agent.shutdown)

    def _open(self) -> str:
        self.assertTrue(self.agent.register_system(system=SCALAR_STABLE)["ok"])
        out = self.agent.initialize_controller(system_id="scalar", profile=LQR1, mode="simulation", assume_applied=True)
        return out["data"]["session_id"]

    def test_direct_method_calls_pass_through_governed_execute(self):
        seen = []
        real = self.agent.execute
        with patch.object(self.agent, "execute", side_effect=lambda task, *a, **k: (seen.append(task["operation"]), real(task, *a, **k))[1]):
            session_id = self._open()
            self.agent.compute_input(session_id=session_id, observation=observation(0, [1.0]), reference={"state": [0.0]})
        self.assertEqual(seen, ["register_system", "initialize_controller", "compute_input"])

    def test_compute_returns_a_proposal_and_publishes_only_identifiers(self):
        session_id = self._open()
        out = self.agent.compute_input(session_id=session_id, observation=observation(0, [1.2345678]), reference={"state": [0.0]})
        self.assertTrue(out["ok"])
        self.assertEqual(out["data"]["status"], "proposed")
        record = self.memory.get(f"control_agent.session:{session_id}")
        self.assertEqual(set(record), {"session_id", "operation", "status", "mode", "revision", "timestamp"})
        self.assertNotIn("1.2345678", str(record) + str(self.memory.get("control_agent.latest")))

    def test_dispatch_is_disabled_by_default(self):
        session_id = self._open()
        for call in (self.agent.request_dispatch_authorization, self.agent.dispatch_proposal, self.agent.reconcile_dispatch):
            out = call(session_id=session_id)
            self.assertEqual(out["status"], "failed")
            self.assertEqual(out["error_type"], "ControlValidationError")

    def test_enabling_dispatch_on_the_agent_alone_does_not_enable_live_control(self):
        agent = ControlAgent(SharedMemory(), None, {"allowed_operations": ["register_system", "initialize_controller"]})
        self.addCleanup(agent.shutdown)
        agent.register_system(system={**SCALAR_STABLE, "time_base": "unix"})
        out = agent.initialize_controller(system_id="scalar", profile=LQR1, mode="live")
        self.assertEqual((out["status"], out["error_type"]), ("failed", "ControlAuthorizationError"))

    def test_rejections_are_structured_failures_and_never_replayed(self):
        out = self.agent.execute({"operation": "compute_everything", "payload": {}})
        self.assertEqual(out["status"], "failed")
        self.assertEqual(self.agent.alternative_execute({"operation": "compute_input"}, ValueError())["status"], "failed")
        self.assertEqual(self.agent.metrics_snapshot()["requests_failed"], 1)

    def test_preview_and_diagnostics_never_echo_telemetry(self):
        self.assertEqual(ControlAgent._preview({"operation": "compute_input", "payload": {"secret": 42}}),
                         "[control data redacted: compute_input]")
        session_id = self._open()
        self.agent.compute_input(session_id=session_id, observation=observation(0, [7.654321]), reference={"state": [0.0]})
        self.assertNotIn("7.654321", str(self.agent.diagnostics()))

    def test_runtime_limits_only_narrow(self):
        narrow = ControlAgent(SharedMemory(), None, {"max_horizon": 3, "timeout_seconds": 0.25})
        wide = ControlAgent(SharedMemory(), None, {"max_horizon": 100000, "timeout_seconds": 3600})
        self.addCleanup(narrow.shutdown)
        self.addCleanup(wide.shutdown)
        self.assertEqual(narrow._engine.settings.limits["max_horizon"], 3)
        self.assertEqual(wide._engine.settings.limits["max_horizon"], load_global_config()["control"]["limits"]["max_horizon"])
        self.assertEqual(narrow._engine.settings.timing["solver_time_limit_seconds"], 0.25)
        self.assertEqual(wide._engine.settings.timing["solver_time_limit_seconds"], 1.0)

    def test_disabled_agent_and_unknown_config_keys(self):
        disabled = ControlAgent(SharedMemory(), None, {"enabled": False})
        self.addCleanup(disabled.shutdown)
        self.assertIsNone(disabled._engine)
        self.assertEqual(disabled.execute({"operation": "get_status", "payload": {"session_id": "x"}})["status"], "failed")
        with self.assertRaises(ControlConfigurationError):
            ControlAgent(SharedMemory(), None, {"Q": [[1]]})


if __name__ == "__main__":
    unittest.main()

"""PredictionAgent and subsystem: layout, ownership boundaries, configuration isolation and facade contract."""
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
from src.agents.prediction.prediction_types import PredictionSettings
from src.agents.prediction.utils.config_loader import load_global_config
from src.agents.prediction.utils.prediction_errors import (PredictionConfigurationError, PredictionError,
                                                           PredictionValidationError, safe_error_context)
from src.agents.prediction_agent import PredictionAgent, bind_trusted_runtime
from tests.agents.prediction_fixtures import raw_config, request

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "agents" / "prediction"
AGENT_FILE = ROOT / "src" / "agents" / "prediction_agent.py"

EXPECTED = {
    "__init__.py", "prediction_engine.py", "prediction_types.py", "prediction_data.py", "prediction_registry.py",
    "prediction_selection.py", "prediction_uncertainty.py", "prediction_evaluation.py", "prediction_monitor.py",
    "prediction_memory.py", "models/__init__.py", "models/temporal_models.py", "models/state_models.py",
    "models/event_models.py", "utils/__init__.py", "utils/config_loader.py", "utils/prediction_errors.py",
    "utils/prediction_helpers.py",
}
CAPABILITIES = {
    "predict", "backtest", "evaluate_predictions", "submit_outcome", "get_prediction", "get_model_status",
    "get_predictive_health", "calibrate", "delete_prediction",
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


class LayoutTests(unittest.TestCase):
    def test_layout_and_module_cap(self):
        files = {p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py")}
        self.assertEqual(files, EXPECTED)
        self.assertLess(len(files), 30)
        self.assertTrue((PACKAGE / "configs" / "prediction_config.yaml").is_file())
        self.assertTrue((PACKAGE / "README.md").is_file())

    def test_the_agent_never_touches_subsystem_configuration(self):
        modules = imported_modules(AGENT_FILE)
        self.assertFalse([m for m in modules if m.startswith("prediction") and "config_loader" in m], modules)
        self.assertTrue(any(m.endswith("main_config_loader") for m in modules))
        self.assertNotIn("prediction_config.yaml", AGENT_FILE.read_text(encoding="utf-8"))

    def test_config_loader_mirrors_the_negotiation_loader(self):
        theirs = (ROOT / "src" / "agents" / "negotiation" / "utils" / "config_loader.py").read_text(encoding="utf-8")
        ours = (PACKAGE / "utils" / "config_loader.py").read_text(encoding="utf-8")
        self.assertEqual(theirs.replace("Negotiation", "Prediction").replace("negotiation", "prediction"), ours)

    def test_specialists_are_reached_only_through_adapters(self):
        """Generic prediction code must not depend on specialist agents; only the registry's adapter may."""
        specialists = ("planning", "financial", "control", "adaptive", "learning", "reasoning", "simulation")
        for path in python_sources():
            found = [m for m in imported_modules(path) if any(part in specialists for part in m.split("."))]
            if path.name == "prediction_registry.py":
                self.assertEqual(found, ["financial.financial_types"])
            else:
                self.assertFalse(found, f"{path.name}: {found}")

    def test_no_printing_transport_unsafe_loading_or_import_logger(self):
        forbidden_roots = {"socket", "requests", "httpx", "urllib", "asyncio", "multiprocessing", "sqlite3", "pickle",
                           "joblib", "torch", "importlib", "subprocess"}
        for path in python_sources():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            self.assertFalse(calls & {"print", "eval", "exec", "open", "__import__"}, path.name)
            modules = imported_modules(path)
            self.assertNotIn("logger", modules, path.name)
            self.assertFalse({m.split(".")[0] for m in modules} & forbidden_roots, path.name)
            self.assertFalse(any(a.name == "*" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names), path.name)

    def test_import_has_no_threads_or_torch(self):
        code = (
            "import sys, threading, importlib.abc\n"
            "class NoTorch(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] == 'torch': raise ImportError('torch is blocked')\n"
            "sys.meta_path.insert(0, NoTorch())\n"
            "import logs.logger\n"
            "import src.agents.prediction.prediction_engine\n"
            "assert 'src.agents.planning.plan_success_predictor' not in sys.modules\n"
            "assert 'src.agents.financial.financial_intelligence' not in sys.modules\n"
            "import src.agents.prediction_agent as m\n"
            "assert m.PredictionAgent\n"
        )
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])

    def test_public_capabilities_are_the_documented_operations(self):
        public = {n for n, v in vars(PredictionAgent).items() if callable(v) and not n.startswith("_")}
        self.assertEqual(public - CAPABILITIES, {"perform_task", "alternative_execute", "metrics_snapshot", "diagnostics", "shutdown", "process_heartbeat"})
        self.assertTrue(CAPABILITIES <= public)
        self.assertFalse(any("bind" in n or "approve" in n or "register" in n for n in public))
        self.assertTrue(callable(bind_trusted_runtime))

    def test_registration_surfaces(self):
        import src.agents as package
        from src.agents.agent_factory import AgentFactory

        self.assertIs(package.PredictionAgent, PredictionAgent)
        self.assertEqual(AgentFactory.DEFAULT_AGENT_SPECS["prediction"]["class_name"], "PredictionAgent")
        self.assertEqual(AgentFactory.DEFAULT_ALIASES["prediction_agent"], "prediction")
        self.assertFalse(AgentFactory.DEFAULT_DEPENDENCY_PROFILES["prediction"]["torch_required"])
        agent = AgentFactory().create("prediction_agent", SharedMemory())
        self.addCleanup(agent.shutdown)
        self.assertIsInstance(agent, PredictionAgent)


class ErrorAndConfigurationTests(unittest.TestCase):
    def test_errors_are_base_errors_with_stable_codes_and_redaction(self):
        error = PredictionValidationError("bad", context={"field": "x", "observations": [1.0, 2.0], "token": "secret-value"})
        self.assertIsInstance(error, PredictionError)
        self.assertIsInstance(error, BaseError)
        self.assertTrue(str(error).startswith("[PRD-1200]"))
        rendered = str(error.to_dict() if hasattr(error, "to_dict") else error.__dict__)
        self.assertNotIn("secret-value", rendered)
        self.assertEqual(safe_error_context({"field": "x", "observations": [1], "api_key": "k"}), {"field": "x"})

    def test_shipped_configuration_is_valid_and_ships_no_trusted_models(self):
        settings = PredictionSettings.from_mapping(load_global_config())
        self.assertEqual(settings.models["manifest_allowlist"], frozenset())

    def test_unknown_missing_or_unsafe_configuration_fails(self):
        for mutate in (lambda c: c["limits"].update(surprise=1), lambda c: c["time"].pop("validity_steps"),
                       lambda c: c["models"].update(enabled=["pickle_loader"]),
                       lambda c: c["uncertainty"].update(default_coverage=1.5)):
            raw = raw_config()
            mutate(raw["prediction"])
            with self.assertRaises(PredictionConfigurationError):
                PredictionSettings.from_mapping(raw)


class FacadeTests(unittest.TestCase):
    def setUp(self):
        self.memory = SharedMemory()
        self.agent = PredictionAgent(self.memory, None)
        self.addCleanup(self.agent.shutdown)

    def test_direct_method_calls_pass_through_governed_execute(self):
        seen = []
        real = self.agent.execute
        with patch.object(self.agent, "execute", side_effect=lambda task, *a, **k: (seen.append(task["operation"]), real(task, *a, **k))[1]):
            for name in sorted(CAPABILITIES):
                getattr(self.agent, name)()
        self.assertEqual(seen, sorted(CAPABILITIES))

    def test_delete_is_disabled_by_default(self):
        out = self.agent.delete_prediction(forecast_id="fc-1")
        self.assertEqual((out["status"], out["error_type"]), ("failed", "PredictionValidationError"))

    def test_rejections_are_structured_failures_and_never_replayed(self):
        out = self.agent.execute({"operation": "train_model", "payload": {}})
        self.assertEqual(out["status"], "failed")
        self.assertEqual(self.agent.alternative_execute({"operation": "predict"}, ValueError())["status"], "failed")
        self.assertEqual(self.agent.metrics_snapshot()["requests_failed"], 1)

    def test_preview_and_diagnostics_never_echo_inputs(self):
        self.assertEqual(PredictionAgent._preview({"operation": "predict", "payload": {"secret": 42}}),
                         "[prediction data redacted: predict]")
        import time
        from tests.agents.prediction_fixtures import series

        data = series(40, end=time.time())
        data[-1]["value"] = 7.6543210
        self.assertTrue(self.agent.predict(**request(data, model="naive"))["ok"])
        self.assertNotIn("7.654321", str(self.agent.diagnostics()))

    def test_runtime_limits_only_narrow(self):
        narrow = PredictionAgent(SharedMemory(), None, {"max_horizon": 3, "timeout_seconds": 0.25})
        wide = PredictionAgent(SharedMemory(), None, {"max_horizon": 100000, "timeout_seconds": 3600})
        self.addCleanup(narrow.shutdown)
        self.addCleanup(wide.shutdown)
        shipped = load_global_config()["prediction"]["limits"]
        self.assertEqual((narrow._engine.settings.limits["max_horizon"], narrow._engine.settings.limits["timeout_seconds"]), (3, 0.25))
        self.assertEqual((wide._engine.settings.limits["max_horizon"], wide._engine.settings.limits["timeout_seconds"]),
                         (shipped["max_horizon"], shipped["timeout_seconds"]))

    def test_disabled_agent_and_unknown_config_keys(self):
        disabled = PredictionAgent(SharedMemory(), None, {"enabled": False})
        self.addCleanup(disabled.shutdown)
        self.assertIsNone(disabled._engine)
        self.assertEqual(disabled.execute({"operation": "get_model_status", "payload": {}})["status"], "failed")
        with self.assertRaises(PredictionConfigurationError):
            PredictionAgent(SharedMemory(), None, {"smoothing_alphas": [0.1]})


if __name__ == "__main__":
    unittest.main()

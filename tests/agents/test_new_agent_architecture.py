"""Specification, Legal and Pedagogy: layout, configuration ownership, registration, error contract and privacy of logs."""
from __future__ import annotations

import ast
import importlib
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.agents.agent_factory import AgentFactory
from src.agents.base.utils.base_errors import BaseError
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.governance.agent_manifest import build_manifest, integration_report

ROOT = Path(__file__).resolve().parents[2]
AGENTS = ROOT / "src" / "agents"
KEYS = {"specification": "Specification", "legal": "Legal", "pedagogy": "Pedagogy"}
CODES = {"specification": "SPEC-", "legal": "LEG-", "pedagogy": "PED-"}
FILES = {
    "specification": {"specification_types", "specification_memory", "specification_engine", "specification_baseline", "specification_traceability", "specification_changes", "specification_export",
                      "modules/requirements_elicitation", "modules/requirements_quality", "modules/goal_constraint_model", "modules/acceptance_criteria",
                      "utils/specification_errors", "utils/specification_helpers", "utils/config_loader"},
    "legal": {"legal_types", "legal_memory", "legal_engine", "legal_context", "legal_authorities", "legal_norms", "legal_contracts", "legal_analysis", "legal_report", "legal_integrations",
              "modules/applicability", "modules/argumentation", "modules/case_reasoning", "modules/evidence_validation", "utils/legal_errors", "utils/legal_helpers", "utils/config_loader"},
    "pedagogy": {"pedagogy_types", "pedagogy_memory", "pedagogy_engine", "pedagogy_session", "pedagogy_curriculum", "pedagogy_analysis", "modules/learner_model", "modules/knowledge_tracing",
                 "modules/assessment_engine", "modules/instructional_strategy", "modules/exercise_designer", "modules/review_scheduler", "modules/misconception_analysis",
                 "utils/pedagogy_errors", "utils/pedagogy_helpers", "utils/config_loader"},
}
each = pytest.mark.parametrize("key", sorted(KEYS))


def _module(key):
    return importlib.import_module(f"src.agents.{key}_agent")


@each
def test_layout_matches_the_brief(key):
    package = AGENTS / key
    found = {str(p.relative_to(package).with_suffix("")).replace("\\", "/") for p in package.rglob("*.py")}
    assert found == FILES[key] | {"__init__", "modules/__init__", "utils/__init__"}
    assert len(found) + 1 < 25
    assert (package / "README.md").is_file() and (package / "configs" / f"{key}_config.yaml").is_file()


@each
def test_agent_and_subsystem_each_own_their_configuration(key):
    text = (AGENTS / f"{key}_agent.py").read_text(encoding="utf-8")
    imported = [n.module or "" for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ImportFrom)]
    assert "base.utils.main_config_loader" in imported
    assert not [m for m in imported if m.startswith(key) and ("config_loader" in m or "memory" in m)]
    assert f"{key}_config.yaml" not in text
    section = yaml.safe_load((AGENTS / "base" / "configs" / "agents_config.yaml").read_text(encoding="utf-8"))[f"{key}_agent"]
    own = yaml.safe_load((AGENTS / key / "configs" / f"{key}_config.yaml").read_text(encoding="utf-8"))
    assert not (set(section) - {"timeout_seconds"}) & set(own)


@each
def test_config_loader_mirrors_the_negotiation_loader(key):
    source = (AGENTS / "negotiation" / "utils" / "config_loader.py").read_text(encoding="utf-8")
    assert (AGENTS / key / "utils" / "config_loader.py").read_text(encoding="utf-8") == source.replace("Negotiation", KEYS[key]).replace("negotiation", key)


@each
def test_loader_isolates_copies_and_rejects_duplicate_keys(key, tmp_path):
    loader = importlib.import_module(f"src.agents.{key}.utils.config_loader")
    first = loader.load_global_config()
    first["limits"]["max_request_bytes"] = 1
    assert loader.load_global_config()["limits"]["max_request_bytes"] != 1
    bad = tmp_path / "x.yaml"
    bad.write_text("a: 1\na: 2\n")
    with pytest.raises(Exception, match="(?i)duplicate"):
        loader.load_global_config(bad)


@each
def test_settings_reject_unknown_missing_and_out_of_range(key):
    types = importlib.import_module(f"src.agents.{key}.{key}_types")
    settings = getattr(types, f"{KEYS[key]}Settings")
    raw = importlib.import_module(f"src.agents.{key}.utils.config_loader").load_global_config()
    error = getattr(importlib.import_module(f"src.agents.{key}.utils.{key}_errors"), f"{KEYS[key]}ConfigurationError")
    limits = raw["limits"]
    for broken in ({**raw, "extra": 1}, {k: v for k, v in raw.items() if k != "memory"}, {**raw, "limits": {**limits, "max_request_bytes": -1}}, {**raw, "limits": {**limits, "timeout_seconds": float("nan")}}):
        with pytest.raises(error):
            settings.from_mapping(broken)
    narrowed = settings.from_mapping(raw, types.RuntimeLimits(max_request_bytes=2048))
    assert narrowed.limits.max_request_bytes == 2048
    assert settings.from_mapping(raw, types.RuntimeLimits(max_request_bytes=10 ** 12)).limits.max_request_bytes == limits["max_request_bytes"]


@each
def test_importable_without_torch(key):
    code = f"import sys; sys.modules['torch'] = None; import src.agents.{key}_agent as m; assert m.{KEYS[key]}Agent"
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr[-600:]


@each
def test_public_methods_are_exactly_the_operations(key):
    module = _module(key)
    cls = getattr(module, f"{KEYS[key]}Agent")
    public = {n for n, v in vars(cls).items() if callable(v) and not n.startswith("_")}
    operations = set(module._OPERATIONS)
    assert public - operations == {"perform_task", "alternative_execute", "metrics_snapshot", "diagnostics", "shutdown"}
    engine = getattr(importlib.import_module(f"src.agents.{key}.{key}_engine"), f"{KEYS[key]}Engine")
    assert all(callable(getattr(engine, o, None)) for o in operations)
    assert not any("bind" in n for n in public) and callable(module.bind_trusted_runtime)


@each
def test_registered_everywhere_the_other_agents_are(key):
    assert AgentFactory.DEFAULT_AGENT_SPECS[key] == {"module_path": f"src.agents.{key}_agent", "class_name": f"{KEYS[key]}Agent"}
    assert AgentFactory.DEFAULT_ALIASES[f"{key}_agent"] == key
    assert AgentFactory.DEFAULT_DEPENDENCY_PROFILES[key]["torch_required"] is False
    import src.agents as agents
    assert getattr(agents, f"{KEYS[key]}Agent").__name__ == f"{KEYS[key]}Agent"
    operations = set(_module(key)._OPERATIONS)
    config = yaml.safe_load((AGENTS / "base" / "configs" / "agents_config.yaml").read_text(encoding="utf-8"))
    assert set(config[f"{key}_agent"]["allowed_operations"]) == operations
    assert operations <= set(build_manifest(AGENTS)[key]["actions"])
    assert integration_report(AGENTS)["agents"][key]["covered_by_central_gate"] is True


@each
def test_errors_have_unique_stable_codes_and_hold_no_private_data(key):
    module = importlib.import_module(f"src.agents.{key}.utils.{key}_errors")
    root = getattr(module, f"{KEYS[key]}Error")
    classes = [v for v in vars(module).values() if isinstance(v, type) and issubclass(v, root)]
    codes = [c.default_code for c in classes]
    assert issubclass(root, BaseError) and len(set(codes)) == len(codes) and all(c.startswith(CODES[key]) for c in codes)
    error = root("bad", context={"text": "TOPSECRET", "token": "TOPSECRET", "nested": {"a": "TOPSECRET"}, "field": "x"})
    assert "TOPSECRET" not in repr(error) + str(error.to_dict())


@each
def test_no_print_eval_or_plain_logger(key):
    for path in [*(AGENTS / key).rglob("*.py"), AGENTS / f"{key}_agent.py"]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = {getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert not calls & {"print", "eval", "exec", "compile", "open"}, path.name
        plain = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not plain & {"logging", "logger", "pickle", "subprocess"}, path.name


@each
def test_refusals_leak_nothing_and_are_not_processed_another_way(key, caplog):
    agent = AgentFactory().create(f"{key}_agent", SharedMemory())
    try:
        operation = _module(key)._OPERATIONS[1]
        with caplog.at_level(logging.DEBUG):
            result = agent.execute({"operation": operation, "payload": {"text": "TOPSECRET-VALUE", "junk": "TOPSECRET-VALUE"}})
        assert result["status"] == "failed" and "TOPSECRET-VALUE" not in str(result) + caplog.text
        assert agent.metrics_snapshot()["requests_failed"] >= 1
    finally:
        agent.shutdown()


@each
def test_disabled_agent_and_disabled_operation_refuse(key):
    cls, operations = getattr(_module(key), f"{KEYS[key]}Agent"), _module(key)._OPERATIONS
    off = cls(SharedMemory(), None, config={"enabled": False})
    assert off.execute({"operation": operations[0], "payload": {}})["status"] == "failed"
    narrow = cls(SharedMemory(), None, config={"allowed_operations": [operations[0]]})
    assert "disabled" in narrow.execute({"operation": operations[1], "payload": {}})["error"]
    with pytest.raises(BaseError):
        cls(SharedMemory(), None, config={"unknown_setting": 1})
    for agent in (off, narrow):
        agent.shutdown()

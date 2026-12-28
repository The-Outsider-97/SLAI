"""GOV-033: a change to governance, or to what governance rests on, starts the governance checks on every supported branch.

The workflow files are read and GitHub's documented trigger rules (branch and path filters) are applied to concrete events. This shows
what the files ask for; that GitHub really starts the jobs can only be seen on GitHub."""
from __future__ import annotations

import re
import unittest

from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - the compliance workflow installs it
    yaml = None

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
SUPPORTED = ("main", "SLAI-v.2.5")
GOVERNANCE = ("src/agents/governance_agent.py", "src/agents/governance/effect_boundary.py", "src/agents/base/configs/agents_config.yaml",
              "src/agents/base_agent.py", "src/agents/agent_factory.py", "requirements.txt", "pyproject.toml")


def matches(pattern: str, value: str) -> bool:
    """GitHub filter patterns: ``*`` stays within one path segment, ``**`` crosses them."""
    regex = "".join({"**": ".*", "*": "[^/]*", "?": "."}.get(t, re.escape(t)) for t in re.findall(r"\*\*|\*|\?|[^*?]+", pattern))
    return re.fullmatch(regex, value) is not None


def starts(workflow: dict, event: str, branch: str, changed: str) -> bool:
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads the key ``on`` as a boolean
    if event not in triggers:
        return False
    rules = triggers[event] or {}
    if "branches" in rules and not any(matches(p, branch) for p in rules["branches"]):
        return False
    return "paths" not in rules or any(matches(p, changed) for p in rules["paths"])


@unittest.skipIf(yaml is None, "PyYAML is not installed")
class TriggerTests(unittest.TestCase):
    def workflow(self, name):
        return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))

    def test_governance_changes_start_every_governance_check_on_every_supported_branch(self):
        for name in ("compliance.yml", "communication-native.yml", "ci.yml"):
            workflow = self.workflow(name)
            for event in ("push", "pull_request"):
                for branch in SUPPORTED:
                    for path in GOVERNANCE:
                        with self.subTest(workflow=name, event=event, branch=branch, path=path):
                            self.assertTrue(starts(workflow, event, branch, path))

    def test_the_filter_that_was_audited_is_recognised_as_a_gap(self):
        audited = {"on": {"push": {"branches": ["SLAI-v.2.5"], "paths": ["src/agents/governance/**"]}}}
        self.assertFalse(starts(audited, "push", "main", "src/agents/governance/core.py"))
        self.assertFalse(starts(audited, "push", "SLAI-v.2.5", "src/agents/governance_agent.py"))
        self.assertTrue(starts(audited, "push", "SLAI-v.2.5", "src/agents/governance/utils/store.py"))

    def test_the_python_matrix_covers_what_the_project_supports_on_both_systems(self):
        matrix = self.workflow("compliance.yml")["jobs"]["governance-suite"]["strategy"]["matrix"]
        self.assertEqual(set(matrix["os"]), {"ubuntu-latest", "windows-latest"})
        self.assertEqual(set(matrix["python"]), {"3.10", "3.12"})
        self.assertEqual({row["python"] for row in matrix["include"]}, {"3.13"})

    def test_the_compliance_workflow_installs_what_its_suite_imports(self):
        steps = self.workflow("compliance.yml")["jobs"]["governance-suite"]["steps"]
        commands = [step["run"] for step in steps if "uv run" in step.get("run", "")]
        self.assertEqual(len(commands), 3)
        for command in commands:
            for package in ("cryptography", "colorama", "pyyaml", "numpy", "psutil", "jsonschema"):
                self.assertIn(f"--with {package}", command)

    def test_the_native_communication_job_installs_the_configuration_reader(self):
        steps = self.workflow("communication-native.yml")["jobs"]["native"]["steps"]
        self.assertTrue(any("pip install cryptography pyyaml" in step.get("run", "") for step in steps))


if __name__ == "__main__":
    unittest.main()

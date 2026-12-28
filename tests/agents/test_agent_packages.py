"""Rules every agent package built to the same plan has to keep, checked once for all of them.

Add an agent by adding a line to ``PACKAGES``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

AGENTS = Path(__file__).resolve().parents[2] / "src" / "agents"

# package: (at most this many Python files, agent whose config loader it copies, further files it ships)
PACKAGES = {
    "negotiation": (23, "reasoning", ()),
    "experimentation": (28, "negotiation", ("templates/controlled_experiment.yaml", "templates/benchmark.yaml", "templates/replication_study.yaml")),
    "control": (29, "negotiation", ()),
    "prediction": (29, "negotiation", ()),
}


@pytest.mark.parametrize("name", PACKAGES)
def test_package_stays_small_and_ships_its_configuration_and_readme(name):
    most, _, extra = PACKAGES[name]
    package = AGENTS / name
    assert len(list(package.rglob("*.py"))) <= most
    missing = [rel for rel in (f"configs/{name}_config.yaml", "README.md", *extra) if not (package / rel).is_file()]
    assert not missing, missing


@pytest.mark.parametrize("name", PACKAGES)
def test_config_loader_is_a_renamed_copy(name):
    source = PACKAGES[name][1]
    original = (AGENTS / source / "utils" / "config_loader.py").read_text(encoding="utf-8")
    expected = original.replace(source.capitalize(), name.capitalize()).replace(source, name)
    if name[0] in "aeiou":
        expected = expected.replace(f"a {name.capitalize()}", f"an {name.capitalize()}")
    assert (AGENTS / name / "utils" / "config_loader.py").read_text(encoding="utf-8") == expected

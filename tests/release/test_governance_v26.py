"""Governance enforcement coverage (v2.6 checklist: enforcement coverage, effect boundary).

The conditional-approval, classification-provenance, approval-binding, revocation,
policy-conflict and reassessment checks live in tests/compliance/; this file covers the
boundary between governance and the rest of the code base: every real side effect in
src/agents must have a guard written at the call site, and the boundary must deny an
ungoverned effect once it is switched to enforce.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from src.agents.governance.effect_boundary import EffectBoundary, scan_effect_sites
from src.agents.governance.processing_context import GovernanceDenied

AGENTS_ROOT = Path(__file__).resolve().parents[2] / "src" / "agents"


def test_every_side_effect_site_has_a_guard_written_next_to_it() -> None:
    report = scan_effect_sites(AGENTS_ROOT)
    unguarded = [f"{s['file']}:{s['line']} {s['call']}" for s in report["unguarded"]]
    assert report["summary"]["sites"] > 0
    assert unguarded == []


def test_an_ungoverned_effect_is_denied_once_the_boundary_enforces() -> None:
    boundary = EffectBoundary(None, mode_provider=lambda: "enforce")
    with pytest.raises(GovernanceDenied):
        boundary.guard("network_outbound", "hooks.example.org")
    coverage = boundary.coverage()
    assert coverage["mode"] == "enforce"
    assert coverage["kinds"]["network_outbound"]["denied"] == 1


def test_observing_boundary_records_the_effect_without_blocking_it() -> None:
    boundary = EffectBoundary(None, mode_provider=lambda: "observe")
    permit = boundary.guard("network_outbound", "hooks.example.org")
    assert permit is not None and permit.outcome == "would_block"
    assert boundary.coverage()["kinds"]["network_outbound"]["observed"] == 1


def test_unknown_effect_kinds_are_refused() -> None:
    boundary = EffectBoundary(None, mode_provider=lambda: "observe")
    with pytest.raises(ValueError):
        boundary.guard("teleport", "anywhere")


@pytest.fixture()
def agent():
    pytest.importorskip("cryptography")
    from src.agents.collaborative.shared_memory import SharedMemory
    from src.agents.governance.agent_gate import install_gate
    from src.agents.governance.core import GovernanceCore
    from src.agents.governance.delegation_guard import install_authorizer
    from src.agents.governance_agent import GovernanceAgent

    cwd = os.getcwd()
    tmp = tempfile.TemporaryDirectory()
    os.chdir(tmp.name)  # the governance state directory is relative
    previous = os.environ.get("SLAI_GOVERNANCE_MASTER_KEY")
    os.environ["SLAI_GOVERNANCE_MASTER_KEY"] = "m" * 40
    GovernanceCore.reset_shared()
    created = GovernanceAgent(shared_memory=SharedMemory(), agent_factory=None)
    try:
        yield created
    finally:
        created.shutdown()
        install_gate(None)
        install_authorizer(None)
        GovernanceCore.reset_shared()
        if previous is None:
            os.environ.pop("SLAI_GOVERNANCE_MASTER_KEY", None)
        else:
            os.environ["SLAI_GOVERNANCE_MASTER_KEY"] = previous
        os.chdir(cwd)
        tmp.cleanup()


def test_the_running_agent_reports_its_own_enforcement_state_truthfully(agent) -> None:
    report = agent.integration_report()
    assert report["gate_runtime"]["installed"] is True
    # Recording, with severe cases blocked, is the configured deployment posture.
    assert report["gate_runtime"]["mode"] == "observe"
    assert report["summary"]["not_covered_by_central_gate"] == []
    assert report["summary"]["agents"] == report["summary"]["covered_by_central_gate"]
    assert report["effect_sites_static"]["unguarded"] == []
    assert "runtime observation" in report["effect_boundary_runtime"]["basis"]


def test_a_guarded_effect_reaches_the_installed_boundary(agent) -> None:
    from src.agents.governance.effect_boundary import guard_effect

    guard_effect("network_outbound", "metrics.example.org")
    kinds = agent.core.effects.coverage()["kinds"]
    assert "metrics.example.org" in kinds["network_outbound"]["targets"]

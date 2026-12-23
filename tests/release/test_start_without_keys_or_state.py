"""First start on a machine with no governance key, no Quality database and no LANTRA checkpoint."""
from __future__ import annotations

import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.governance.agent_gate import installed_gate
from src.agents.governance.core import GovernanceCore
from src.agents.governance.delegation_guard import DelegationDenied, check_delegable
from src.agents.governance.effect_boundary import installed_effect_boundary


@pytest.fixture
def keyless(monkeypatch):
    for name in ("SLAI_GOVERNANCE_MASTER_KEY", "SLAI_GOVERNANCE_MASTER_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)


def test_governance_gate_is_installed_without_a_key_and_health_names_the_gap(keyless, tmp_path):
    factory = AgentFactory()
    factory.global_config["governance_agent"] = {**factory.global_config.get("governance_agent", {}), "state_dir": str(tmp_path)}
    try:
        agent = factory.create("governance")
        assert installed_gate() is agent.agent_gate
        assert installed_effect_boundary() is agent.core.effects
        health = agent.health()["governance"]
        assert health["ready"] is False and "identity_authority" in health["problems"]
        assert agent.runtime_status()["health"] == "degraded"
    finally:
        factory.shutdown()


def test_profiles_are_reported_unregistered_without_a_key(tmp_path):
    core = GovernanceCore(tmp_path, master_key=None)
    try:
        assert core.bootstrap_profiles(()) == {"registered": [], "errors": []}
        outcome = core.bootstrap_profiles([{"system_id": "s1"}])
        assert outcome["registered"] == [] and outcome["errors"] == ["identity_signing_key_not_configured"]
    finally:
        core.close()


def _quality_store(tmp_path):
    from src.agents.quality.quality_memory import QualityMemory

    memory = QualityMemory.__new__(QualityMemory)
    memory._sqlite_file = tmp_path / "quality.sqlite3"
    memory._state_file = tmp_path / "state.json"
    memory._journal_file = tmp_path / "journal.jsonl"
    return memory


def test_quality_database_is_created_once_on_a_fresh_install(tmp_path):
    memory = _quality_store(tmp_path)
    store = memory._open_sqlite_store()
    store.set_meta("probe", "kept")
    store.close()
    again = memory._open_sqlite_store()
    assert again.get_meta("probe") == "kept"
    again.close()


def test_quality_never_starts_empty_beside_unmigrated_records(tmp_path):
    memory = _quality_store(tmp_path)
    memory._state_file.write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        memory._open_sqlite_store()
    assert not memory._sqlite_file.exists()


def test_a_heartbeat_cannot_stop_an_agent_and_is_not_delegable():
    factory = AgentFactory()
    try:
        agent = factory.create("prediction")
        agent.process_heartbeat({"lifecycle": "stopping"})
        agent.process_heartbeat({"lifecycle": "failed"})
        agent.process_heartbeat({"lifecycle": "nonsense"})
        assert agent.runtime_status()["lifecycle"] == "active"
        with pytest.raises(DelegationDenied):
            check_delegable(agent, target_name="prediction", action="process_heartbeat")
    finally:
        factory.shutdown()

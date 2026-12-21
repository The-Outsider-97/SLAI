"""Integration regressions for durable assessment state and evidence handling."""
import pytest

from checkpointing.checkpoint_manager import CheckpointManager
from checkpointing.checkpoint_errors import CheckpointError
from src.agents.alignment_agent import AlignmentAgent
from src.agents.alignment.utils.alignment_errors import AlignmentStateError

SCORES = dict(intent_alignment_score=1, task_alignment_score=1, constraint_alignment_score=1)


def agent(owner, manager=None, **config):
    return AlignmentAgent(None, None, checkpoint_manager=manager, config={
        "enable_ethics_check": False,
        "shared_memory": {"enabled": False, "state_key": owner},
        "runtime": {"memory_logging_enabled": False, "run_statistical_diagnostics": False},
        **config,
    })


def test_checkpoint_restart_and_owner_selection(tmp_path):
    with CheckpointManager(tmp_path) as manager:
        original = agent("one", manager)
        decision = original.verify_alignment(SCORES)["decision"]
        assert decision["approved"]
        original.save_checkpoint("first")
        agent("two", manager).save_checkpoint("second")
        restarted = agent("one", manager)
        restarted.restore_checkpoint()
        assert restarted.last_decision == decision
        assert restarted.audit_counter == 1
        assert len(restarted.assessor.tracker.export_state()["history"]) == 1
        with pytest.raises(CheckpointError):
            restarted.restore_checkpoint("second")
        assert restarted.audit_counter == 1
        restarted.reset()
        assert restarted.assessor.tracker.export_state()["history"] == []


@pytest.mark.parametrize("key", ["alignment_evidence", "delegated_evidence"])
@pytest.mark.parametrize("malformed", ["unexpected", [1], 42])
def test_malformed_evidence_requires_review(key, malformed):
    decision = agent("one").verify_alignment({**SCORES, key: malformed})["decision"]
    assert decision["requires_review"]
    assert not decision["approved"]


@pytest.mark.parametrize("method", ["verify_alignment", "act", "align", "predict"])
def test_disabled_agent_rejects_assessments(method):
    disabled = agent("one", enabled=False)
    with pytest.raises(AlignmentStateError):
        getattr(disabled, method)(SCORES)
    assert disabled.audit_counter == 0


def test_fairness_duplicate_rows_exclude_the_query_row():
    from types import SimpleNamespace
    import numpy as np
    from src.agents.alignment.fairness_evaluator import FairnessEvaluator
    evaluator = SimpleNamespace(k_neighbors=3, batch_size=2)
    result = FairnessEvaluator._compute_neighbourhood(evaluator, np.ones((6, 2)), "euclidean")
    indices = result["indices"]
    assert indices.shape == (6, 3)
    assert not (indices == np.arange(6)[:, None]).any()


def test_legacy_failed_model_decode_preserves_memory(tmp_path):
    import hashlib
    from src.agents.alignment.alignment_memory import AlignmentMemory
    from src.agents.alignment.utils.alignment_errors import PersistenceError
    memory = AlignmentMemory()
    checkpoint = memory.save_checkpoint(str(tmp_path / "memory.pkl"))
    model = checkpoint.with_name(checkpoint.stem + memory.checkpoint_model_suffix)
    model.write_bytes(b"invalid model")
    previous_frame, previous_model = memory.alignment_logs, memory.causal_model
    with pytest.raises(PersistenceError):
        memory.load_checkpoint(str(checkpoint),
                               trusted_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                               trusted_model_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    assert memory.alignment_logs is previous_frame
    assert memory.causal_model is previous_model


def test_runtime_false_string_does_not_mark_a_model_ready():
    instance = agent("one", runtime={"value_model_ready": "false"})
    assert not instance.subsystem.value_model_ready


def test_changed_agent_state_is_rejected_after_verification(tmp_path, monkeypatch):
    from checkpointing.codecs.agent_state import AgentStateCodec
    from checkpointing.checkpoint_errors import CheckpointHashMismatchError
    with CheckpointManager(tmp_path) as manager:
        owner = agent("one", manager)
        owner.save_checkpoint("original")
        decode = AgentStateCodec.decode

        def changed_generation(codec, source, *, context):
            source.write_bytes(source.read_bytes() + b" ")
            return decode(codec, source, context=context)

        monkeypatch.setattr(AgentStateCodec, "decode", changed_generation)
        with pytest.raises(CheckpointHashMismatchError):
            owner.restore_checkpoint("original")
        assert owner.audit_counter == 0


def test_dynamic_rule_callable_and_missing_context(tmp_path, monkeypatch):
    from src.agents.alignment.ethical_constraints import EthicalConstraints
    monkeypatch.chdir(tmp_path)
    rules = EthicalConstraints()
    assert any(rules.constitutional_rules_loaded.values())
    rules.add_constraint("consent", lambda data: data.get("consent") is True, "review", 1, 1)
    assert rules._check_dynamic_constraints({"consent": True})["approved"]
    assert not rules._check_dynamic_constraints({})["approved"]
    assert not rules._evaluate_dynamic_constraint({}, {"condition": {"field": None}})
    assert rules._evaluate_dynamic_constraint({"field": None}, {"condition": {"field": None}})


def test_latest_verifies_only_matching_owner_and_reports_integrity_once(tmp_path, monkeypatch):
    from checkpointing import checkpoint_storage
    from checkpointing.checkpoint_errors import CheckpointHashMismatchError

    with CheckpointManager(tmp_path) as manager:
        owner = agent("one", manager)
        saved = owner.save_checkpoint("first")
        agent("two", manager).save_checkpoint("second")
        artifact = saved.record.path / saved.record.manifest.artifacts[0].relative_path
        calls = []
        original = checkpoint_storage.sha256_file

        def counted(path, *args, **kwargs):
            calls.append(path)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(checkpoint_storage, "sha256_file", counted)
        owner.restore_checkpoint()
        assert calls == [artifact]
        data = artifact.read_bytes()
        artifact.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        calls.clear()
        with pytest.raises(CheckpointHashMismatchError):
            owner.restore_checkpoint("first")
        assert calls == [artifact]

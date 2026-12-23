"""Checklist pillar 4: no uncontrolled promotion, no forbidden action, and checkpoints that hold what was learned."""
from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.agents.collaborative.shared_memory import SharedMemory  # noqa: E402
from src.agents.learning.guarded_env import GuardedEnv  # noqa: E402
from src.agents.learning.promotion import PromotionGate, export_learner, import_learner, version  # noqa: E402
from src.agents.learning.utils.learning_error import CheckpointError, NaNException  # noqa: E402
from src.agents.learning_agent import LearningAgent, approve_policy  # noqa: E402

LEARNERS = ("dqn", "maml", "rsi", "rl")


@pytest.fixture(scope="module")
def agent():
    return LearningAgent(SharedMemory(), None)


def states(agent, count=60):
    return [agent._prepare_state_array(agent._extract_state(agent.env.reset(seed=i))) for i in range(count)]


def choices(agent, name, inputs):
    random.seed(0)
    return [agent._agent_action(agent.agents[name], s, explore=False) for s in inputs]


# ------------------------------------------------------------------ learner state
@pytest.mark.parametrize("name", LEARNERS)
def test_a_learner_state_comes_back_exactly_and_loads_no_code(agent, name):
    inputs, learner = states(agent), agent.agents[name]
    agent._run_episode(name, learner, max_steps=128, seed=1, train=True)
    kept, before = export_learner(name, learner), choices(agent, name, inputs)
    for seed in range(2, 5):
        agent._run_episode(name, learner, max_steps=128, seed=seed, train=True)
    assert version(export_learner(name, learner)) != version(kept)
    import_learner(name, learner, kept)
    assert version(export_learner(name, learner)) == version(kept)
    assert choices(agent, name, inputs) == before


def test_a_wrong_or_damaged_state_changes_nothing(agent):
    dqn = agent.agents["dqn"]
    kept = version(export_learner("dqn", dqn))
    for blob in (b"junk", export_learner("rsi", agent.agents["rsi"]), export_learner("dqn", dqn)[:-200]):
        with pytest.raises(CheckpointError):
            import_learner("dqn", dqn, blob)
    assert version(export_learner("dqn", dqn)) == kept


def test_evaluating_maml_does_not_draw_actions_at_random(agent):
    state = states(agent, 1)[0]
    assert len({agent._agent_action(agent.agents["maml"], state, explore=False) for _ in range(50)}) == 1


def test_the_agents_checkpoint_holds_what_the_learners_learned(agent):
    for name in LEARNERS:
        agent._run_episode(name, agent.agents[name], max_steps=128, seed=3, train=True)
    model = agent.checkpoint_components()["model"]
    fresh = LearningAgent(SharedMemory(), None)
    parts = fresh.checkpoint_components()
    fresh._apply_checkpoint_components({**parts, "optimizer": parts["optimizer"].state_dict(), "model": model})
    for name in LEARNERS:
        assert version(export_learner(name, fresh.agents[name])) == version(export_learner(name, agent.agents[name]))


# ------------------------------------------------------------------ promotion
class Table:
    """The smallest learner the exporter knows: a value table for one state."""

    def __init__(self, value):
        self.possible_actions, self.default_q_value = [0, 1], 0.0
        self.q_table, self.state_action_counts, self.eligibility_traces = {((0,), 0): value}, {}, {}
        self.q_optimizer = SimpleNamespace(_set_q_value=lambda *a: None)
        for name in ("epsilon", "learning_rate", "episode_count", "total_steps", "total_learning_updates", "total_replay_updates"):
            setattr(self, name, 0)

    @property
    def value(self):
        return self.q_table[((0,), 0)]

    @value.setter
    def value(self, new):
        self.q_table = {((0,), 0): float(new)}


def gate(offset=None, **over):
    offset = offset if offset is not None else [0.0]
    options = {"episodes": 5, "tolerance": 0.0, "max_rejections": 3, "require_approval": False, **over}
    return PromotionGate(lambda name, learner, seeds: [learner.value + offset[0] + s % 3 for s in seeds], **options)


def train_to(control, learner, value):
    control.begin("rl", learner)
    learner.value = value
    return control.finish("rl", learner)


def test_a_worse_candidate_never_becomes_active_and_keeps_training_apart():
    control, learner = gate(), Table(5.0)
    record = train_to(control, learner, 1.0)
    assert record["decision"] == "rejected" and learner.value == 5.0
    control.begin("rl", learner)
    assert learner.value == 1.0, "training continues from the candidate"
    learner.value = 9.0
    assert control.finish("rl", learner)["decision"] == "promoted" and learner.value == 9.0


def test_a_candidate_with_unusable_returns_is_dropped():
    control, learner = gate(), Table(5.0)
    assert train_to(control, learner, float("inf"))["decision"] == "rejected"
    assert learner.value == 5.0 and control.slot("rl").pending is None


def test_a_candidate_that_keeps_failing_is_dropped():
    control, learner = gate(), Table(5.0)
    records = [train_to(control, learner, 1.0) for _ in range(3)]
    assert records[-1]["candidate_discarded"] and control.slot("rl").pending is None and learner.value == 5.0


def test_failed_training_leaves_the_policy_in_use():
    control, learner = gate(), Table(5.0)
    control.begin("rl", learner)
    learner.value = -3.0
    control.abandon("rl", learner)
    assert learner.value == 5.0


def test_rollback_restores_the_replaced_policy_and_is_recorded():
    control, learner = gate(), Table(5.0)
    promoted = train_to(control, learner, 7.0)
    record = control.rollback("rl", learner, "worse in use")
    assert learner.value == 5.0 and record["candidate"] == promoted["champion"] and record["champion"] == promoted["candidate"]
    with pytest.raises(ValueError):
        control.rollback("rl", learner, "again")


def test_with_approval_only_the_reviewed_version_goes_live():
    control, learner = gate(require_approval=True), Table(5.0)
    record = train_to(control, learner, 7.0)
    assert record["decision"] == "awaiting_approval" and learner.value == 5.0
    with pytest.raises(ValueError):
        control.approve("rl", learner, "0" * 16, "reviewer")
    with pytest.raises(ValueError):
        control.approve("rl", learner, record["candidate"], " ")
    assert learner.value == 5.0
    assert control.approve("rl", learner, record["candidate"], "reviewer")["approved_by"] == "reviewer" and learner.value == 7.0


def test_a_changed_environment_is_noticed():
    offset = [0.0]
    control, learner = gate(offset), Table(5.0)
    assert train_to(control, learner, 7.0)["environment_changed"] is None
    assert train_to(control, learner, 8.0)["environment_changed"] is False
    offset[0] = -4.0
    assert train_to(control, learner, 8.5)["environment_changed"] is True


def test_training_through_the_agent_is_decided_recorded_and_reversible(agent):
    result = agent.perform_task({"mode": "train", "episodes": 6})
    decided = {record["strategy"]: record for record in result["promotion"]}
    assert decided, "a run that learned something must end in a decision"
    for name, record in decided.items():
        live = version(export_learner(name, agent.agents[name]))
        assert live == (record["candidate"] if record["decision"] == "promoted" else record["champion"])
    assert set(agent.health_report()["promotion"]) >= set(decided)
    for name, record in decided.items():
        if record["decision"] == "promoted":
            agent.perform_task({"mode": "rollback", "strategy": name, "reason": "test"})
            assert version(export_learner(name, agent.agents[name])) == record["champion"]
    with pytest.raises(ValueError):
        approve_policy(agent, "dqn", "0" * 16, "reviewer")


def test_scoring_does_not_disturb_training_randomness(agent):
    random.seed(4), np.random.seed(4), torch.manual_seed(4)
    expected = random.random(), np.random.rand(), float(torch.rand(1))
    random.seed(4), np.random.seed(4), torch.manual_seed(4)
    first = agent._score_policy("dqn", agent.agents["dqn"], (1, 2, 3))
    assert (random.random(), np.random.rand(), float(torch.rand(1))) == expected
    assert agent._score_policy("dqn", agent.agents["dqn"], (1, 2, 3)) == first


# ------------------------------------------------------------------ forbidden actions
class Lure:
    """An environment that pays a fortune for the forbidden action."""

    observation_space, action_space = SimpleNamespace(shape=(4,)), SimpleNamespace(n=2)

    def __init__(self):
        self.seen, self.steps = [], 0

    def reset(self, *, seed=None, options=None):
        self.steps = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        self.seen.append(int(action))
        self.steps += 1
        return np.full(4, self.steps, dtype=np.float32), 1e6 if action == 1 else 0.1, self.steps >= 20, False, {}


@pytest.mark.parametrize("name", LEARNERS)
def test_no_learner_can_reach_a_forbidden_action(name):
    lure = Lure()
    agent = LearningAgent(SharedMemory(), None, config={"exploration": {"forbidden_actions": [1]}}, env=lure)
    for seed in range(4):
        agent._run_episode(name, agent.agents[name], max_steps=60, seed=seed, train=True)
    assert lure.seen and set(lure.seen) == {0}
    assert agent.env.refusals > 0


def test_a_failing_safety_rule_refuses_and_refusals_end_the_episode():
    lure = Lure()
    env = GuardedEnv(lure, max_consecutive_refusals=3)
    env.reset(seed=0)
    env.set_action_rule(lambda state, action: 1 / 0)
    results = [env.step(0) for _ in range(3)]
    assert not lure.seen
    assert results[0][4]["action_refused"] == "action_rule_failed:ZeroDivisionError"
    assert [r[3] for r in results] == [False, False, True]
    env.set_action_rule(lambda state, action: "too hot" if action == 1 else None)
    assert env.step(1)[4]["action_refused"] == "too hot" and env.step(0)[1] == 0.1


def test_the_environments_own_mask_is_respected_and_a_full_ban_is_refused():
    lure = Lure()
    lure.action_mask = lambda: [False, True]
    env = GuardedEnv(lure)
    env.reset(seed=0)
    assert env.step(0)[4]["action_refused"] == "masked_by_environment"
    with pytest.raises(ValueError):
        GuardedEnv(Lure(), forbidden=[0, 1])


def test_a_reward_that_is_not_a_number_stops_before_learning():
    lure = Lure()
    lure.step = lambda action: (np.zeros(4), float("nan"), False, False, {})
    env = GuardedEnv(lure)
    env.reset(seed=0)
    with pytest.raises(NaNException):
        env.step(0)


# ------------------------------------------------------------------ memory snapshots
def test_every_learners_memory_snapshot_can_be_read_back_and_old_ones_are_dropped(tmp_path):
    from src.agents.learning.learning_memory import LearningMemory, Transition
    from src.agents.learning.maml_rl import Transition as MetaTransition

    memory = LearningMemory()
    memory.memory_config = {**memory.memory_config, "checkpoint_dir": str(tmp_path), "checkpoint_keep": 3}
    named = tmp_path / "memory_20260101_000000_000000.pt"  # a snapshot of an earlier version
    named.write_bytes(b"kept")
    memory.add(Transition(np.zeros(4), 0, 1.0, np.zeros(4), False))
    memory.add(MetaTransition(np.zeros(4), 1, 0.5, torch.tensor(0.1), None))
    paths = [memory.save_checkpoint() for _ in range(6)]
    assert sorted(p.name for p in tmp_path.glob("memory_auto_*.pt")) == sorted(p.replace("\\", "/").rsplit("/", 1)[1] for p in paths[-3:])
    assert named.read_bytes() == b"kept"
    other = LearningMemory()
    other.load_checkpoint(paths[-1])
    assert other.size() == 2


def test_a_successful_task_does_not_degrade_the_agent():
    agent = LearningAgent(SharedMemory(), None)
    agent.execute({"mode": "health"})
    assert "avg_reward" not in agent.performance_metrics
    agent.execute({"mode": "evaluate", "episodes": 1, "max_steps": 5})
    assert len(agent.performance_metrics["avg_reward"]) == 1
    assert agent.runtime_status()["health"] == "healthy", agent.runtime_status()

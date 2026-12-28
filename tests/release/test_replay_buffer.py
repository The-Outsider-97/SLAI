"""The shared replay buffer: priorities belong to their experience, memory stays bounded, storing is silent."""
from __future__ import annotations

from collections import Counter

import numpy as np

from src.utils.buffer.distributed_replay_buffer import DistributedReplayBuffer


def fill(buffer, count, start=0):
    for i in range(start, start + count):
        buffer.push("a", np.array([i]), 0, float(i), np.array([i]), False, priority=1.0)


def test_distributed_replay_buffer(subtests):
    with subtests.test("priorities follow their experience when old ones leave"):
        buffer = DistributedReplayBuffer({"capacity": 50, "seed": 0})
        fill(buffer, 50)
        buffer.update_priorities([10], [1e9])
        fill(buffer, 5, start=50)  # experience 10 is now at position 5
        drawn = Counter(int(buffer.buffer[i][1][0]) for _ in range(30) for i in buffer._prioritized_sample(1, 0.4)[1])
        assert drawn.most_common(1)[0] == (10, 30)
    with subtests.test("nothing grows beyond the capacity and statistics match the content"):
        buffer = DistributedReplayBuffer({"capacity": 40})
        fill(buffer, 400)
        for _ in range(100):
            buffer.update_priorities(range(40), [2.0] * 40)
        assert len(buffer.buffer) == len(buffer.priorities) == len(buffer.agent_rewards["a"]) == 40
        assert buffer.get_reward_statistics()["mean"] == np.mean(range(360, 400))
    with subtests.test("settings are used whether flat or under the section name"):
        assert DistributedReplayBuffer({"capacity": 7}).capacity == DistributedReplayBuffer({"distributed": {"capacity": 7}}).capacity == 7


def test_learned_priorities_survive_saving(tmp_path):
    buffer = DistributedReplayBuffer({"capacity": 20})
    fill(buffer, 20)
    buffer.update_priorities([3, 7], [50.0, 80.0])
    buffer.save(str(tmp_path / "b.npz"))
    other = DistributedReplayBuffer({"capacity": 20})
    other.load(str(tmp_path / "b.npz"))
    assert list(other.priorities) == list(buffer.priorities)


def test_storing_an_experience_prints_nothing(capsys):
    fill(DistributedReplayBuffer({"capacity": 20}), 5)
    assert "PUSH" not in capsys.readouterr().out


def test_a_seeded_buffer_does_not_reseed_the_process():
    np.random.seed(5)
    expected = np.random.rand(2)
    np.random.seed(5)
    first = np.random.rand()
    DistributedReplayBuffer({"seed": 1})
    assert (first, np.random.rand()) == tuple(expected)

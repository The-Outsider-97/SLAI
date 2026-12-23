"""Each learning strategy must update its parameters, and value learning must beat acting at random."""
from __future__ import annotations

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.agents.learning.modules.neural_network import NeuralNetwork  # noqa: E402
from src.agents.learning.utils.learning_error import CheckpointError  # noqa: E402


@pytest.mark.parametrize("dueling", [True, False])
@pytest.mark.parametrize("loss, output", [("mse", "linear"), ("mse", "tanh"), ("huber", "linear"), ("cross_entropy", "linear")])
@pytest.mark.parametrize("dims", [[5, 7, 6, 3], [5, 3]])
def test_backpropagation_matches_numerical_gradients(dueling, loss, output, dims):
    torch.manual_seed(0)
    net = NeuralNetwork(5, 3, dtype=torch.float64, config={
        "layer_dims": dims, "dueling": dueling, "loss_function": loss, "output_activation": output, "hidden_activation": "tanh",
        "l2_lambda": 0.01, "l1_lambda": 0.0})
    x = torch.randn(9, 5, dtype=torch.float64)
    y = torch.randint(0, 3, (9,)) if loss == "cross_entropy" else torch.randn(9, 3, dtype=torch.float64)

    def value():
        return float(net.compute_loss(net.forward(x), y))

    value()
    net.backward(y)
    gradients = [g.clone() for g in (*net.dWs, *net.dBs)]
    weights, biases = net._trained_parameters()
    for parameter, gradient in zip(weights + biases, gradients):
        flat = parameter.data.view(-1)
        for k in range(flat.numel()):
            kept = float(flat[k])
            flat[k] = kept + 1e-6
            up = value()
            flat[k] = kept - 1e-6
            down = value()
            flat[k] = kept
            assert (up - down) / 2e-6 == pytest.approx(float(gradient.reshape(-1)[k]), abs=1e-7)


def test_dueling_heads_travel_with_the_weights():
    config = {"layer_dims": [4, 8, 2], "dueling": True}
    source, target = NeuralNetwork(4, 2, config=config), NeuralNetwork(4, 2, config=config)
    x = torch.randn(6, 4)
    source.train_step(x, torch.randn(6, 2))
    target.load_checkpoint(source.get_checkpoint())
    assert torch.equal(source.forward(x), target.forward(x))
    assert source.get_config()["dueling"] is True
    headless = {key: value for key, value in source.get_weights().items() if key != "heads"}
    before = target.forward(x).clone()
    with pytest.raises(CheckpointError):
        target.set_weights(headless)
    assert torch.equal(before, target.forward(x)), "a refused checkpoint must not change the network"


@pytest.fixture(scope="module")
def learning_agent():
    from src.agents.agent_factory import AgentFactory

    patch = pytest.MonkeyPatch()
    patch.setenv("SLAI_MODEL_SOURCE", "local")
    patch.setenv("SLAI_MODEL_OFFLINE", "1")
    factory = AgentFactory()
    yield factory.create("learning")
    factory.shutdown()
    patch.undo()


@pytest.mark.parametrize("strategy", ["dqn", "maml", "rsi", "rl"])
def test_every_strategy_updates_through_the_learning_agent(learning_agent, strategy):
    learner = learning_agent.learning_factory.agents[strategy]
    learning_agent.error_history.clear()
    report = learning_agent._run_episode(strategy, learner, max_steps=128, seed=1, train=True)
    assert report["trained"] and report["learner_updates"] > 0
    assert not learning_agent.error_history
    assert np.isfinite(report["avg_loss"])


def test_training_stops_at_its_time_budget_and_says_so(learning_agent):
    result = learning_agent.perform_task({"mode": "train", "episodes": 500, "max_seconds": 1})
    assert result["time_budget_exhausted"] is True
    assert 1 <= result["episodes"] < result["episodes_requested"] == 500
    assert result["elapsed_ms"] < 30_000


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dqn_beats_random_on_a_task_with_a_known_answer(seed):
    """Two actions; the sign of the first feature decides which one pays. Random play earns 0.5 per step."""
    from src.agents.learning.dqn import DQNAgent

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    agent = DQNAgent(agent_id=f"release-{seed}", state_dim=4, action_dim=2)
    for _ in range(700):
        state = rng.normal(size=4).astype(np.float32)
        action = agent.select_action(state, explore=True)
        agent.store_transition(state, action, float(action == int(state[0] > 0)), rng.normal(size=4).astype(np.float32), True)
        agent.train()
    held_out = np.random.default_rng(1000 + seed).normal(size=(500, 4)).astype(np.float32)
    earned = np.mean([agent.select_action(s, explore=False) == int(s[0] > 0) for s in held_out])
    assert earned > 0.8

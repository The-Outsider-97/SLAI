"""What does the promotion gate change for the policy that is in use while learning goes on?

Run from the repository root::

    python -m benchmarks.learning.promotion_gate [--seeds 5] [--rounds 15] [--strategies dqn rl]

The same training (one strategy, two episodes per round, equal seeds) runs with and without the gate.  After every round the
policy in use plays 20 held-out episodes that neither training nor the gate uses.  Reported per strategy: the mean held-out
return over all rounds, the final one, the largest drop from one round to the next, and the training time.  The environment
is SLAI's own small simulator, so this shows how the mechanism behaves, not what it brings on a real task.
"""
from __future__ import annotations

import argparse
import logging
import random
import time

import numpy as np
import torch

HELD_OUT = tuple(range(700_001, 700_021))


def run(strategy: str, seed: int, rounds: int, gated: bool) -> tuple[list[float], float]:
    from src.agents.collaborative.shared_memory import SharedMemory
    from src.agents.learning_agent import LearningAgent

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    agent = LearningAgent(SharedMemory(), None, config={"promotion": {"enabled": gated}})
    learner = agent.agents[strategy]
    scores, spent = [], 0.0
    for index in range(rounds):
        began = time.perf_counter()
        if gated:
            agent.promotion.begin(strategy, learner)
        for episode in range(2):
            agent._run_episode(strategy, learner, max_steps=128, seed=seed * 10_000 + index * 10 + episode, train=True)
        if gated:
            agent.promotion.finish(strategy, learner)
        spent += time.perf_counter() - began
        scores.append(float(np.mean(agent._score_policy(strategy, learner, HELD_OUT))))
    return scores, spent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--strategies", nargs="+", default=["dqn", "rsi", "rl", "maml"])
    options = parser.parse_args()
    logging.disable(logging.CRITICAL)
    print(f"{'strategy':<9}{'gate':<6}{'mean':>9}{'final':>9}{'largest drop':>14}{'seconds':>9}")
    for strategy in options.strategies:
        for gated in (False, True):
            results = [run(strategy, seed, options.rounds, gated) for seed in range(options.seeds)]
            scores = np.array([r[0] for r in results])
            drops = np.max(-np.diff(scores, axis=1), axis=1)
            print(f"{strategy:<9}{'on' if gated else 'off':<6}{scores.mean():>9.2f}{scores[:, -1].mean():>9.2f}"
                  f"{np.maximum(drops, 0).mean():>14.2f}{np.mean([r[1] for r in results]):>9.1f}", flush=True)


if __name__ == "__main__":
    main()

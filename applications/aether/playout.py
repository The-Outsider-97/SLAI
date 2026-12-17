"""The Aether transition model handed to SLAI's Simulation Agent: one step is one whole turn, played by a quick noisy policy.

Playouts start from a candidate turn's resulting position and run a few turns ahead; the share that goes our way is a second opinion on the
search's two-ply value. The model only ever sees the public view (later tiles are a guess).
"""
from __future__ import annotations

import math
from typing import Any

from . import heur as H
from . import rules as R

MODEL_ID = "aether-playout"
MODEL_VERSION = "1"
HORIZON = 6                       # turns played past the candidate
SAMPLE = 7                        # actions looked at for each choice
EXPLORE = 0.12


def quick_value(state: R.State, player: int) -> float:
    if state.winner:
        return H.outcome_value(state, player)
    foe = R.other(player)
    board = state.board
    return (2.0 * H.path_value(H.path_cost(board, player, state.pos[player - 1]))
            - 1.4 * H.path_value(H.path_cost(board, foe, state.pos[foe - 1]))
            + 4.0 * (R.wells_of(state, player) - R.wells_of(state, foe))
            + 0.4 * (12.0 - H.well_distance(state, player)))


def quick_turn(state: R.State, rng: Any) -> R.State:
    """The state after the side to move has played the rest of its turn: best of a few sampled actions, sometimes any."""
    mover, turn = state.active, state.turn
    while not state.winner and state.active == mover and state.turn == turn:
        actions = R.legal_actions(state)
        if float(rng.random()) < EXPLORE:
            state = R.apply(state, actions[int(rng.integers(len(actions)))], check=False)
            continue
        if len(actions) > SAMPLE:
            actions = [actions[int(i)] for i in rng.choice(len(actions), SAMPLE, replace=False)]
        best, best_value = None, -math.inf
        for action in actions:
            after = R.apply(state, action, check=False)
            value = quick_value(after, mover)
            if value > best_value:
                best, best_value = after, value
        state = best
    return state


def position_value(state: R.State, player: int) -> float:
    """A playout's end, in [-1, 1]: the result, or a damped estimate when the match is still going."""
    if state.winner:
        return 0.0 if state.winner == R.DRAW else (1.0 if state.winner == player else -1.0)
    return 0.6 * math.tanh((quick_value(state, player) - quick_value(state, R.other(player))) / 20.0)


class PlayoutModel:
    """Satisfies ``src.agents.simulation.simulation_models.SimulationModel``."""

    model_id = MODEL_ID
    version = MODEL_VERSION
    stochastic = True

    def initialize(self, *, initial_state: Any, parameters: Any, rng: Any) -> R.State:
        return initial_state

    def transition(self, *, state: R.State, action: Any, interventions: Any, parameters: Any, rng: Any, step: int, simulation_time: float, dt: float) -> Any:
        from src.agents.simulation.simulation_types import TransitionOutcome          # type: ignore  (only ever called by the agent)
        after = state if state.winner else quick_turn(state, rng)
        return TransitionOutcome(state=after, terminal=bool(after.winner))

    def observe(self, *, state: R.State) -> dict[str, Any]:
        return {"turn": state.turn, "winner": state.winner}

    def snapshot(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "version": self.version, "rules": R.RULES_VERSION, "horizon": HORIZON, "sample": SAMPLE, "explore": EXPLORE}

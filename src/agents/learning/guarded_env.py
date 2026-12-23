"""The only door between any learner and its environment.

Every strategy, including learners that run their own episodes, acts through this wrapper, so an action that is not allowed
never reaches the environment, whatever the policy, its exploration or the rewards suggest.  A refused action has no effect:
the state stays as it was, the learner receives a fixed penalty and the reason, and an episode of nothing but refusals ends.
Rewards that are not finite stop the episode before anything can learn from them.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Optional

import numpy as np

from .utils.learning_error import NaNException


class GuardedEnv:
    def __init__(self, env: Any, *, forbidden: Iterable[int] = (), penalty: float = 1.0, max_consecutive_refusals: int = 25) -> None:
        if isinstance(env, GuardedEnv):
            raise ValueError("The environment is already guarded")
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("penalty must be a finite, non-negative number")
        self._env = env
        self._forbidden = frozenset(int(action) for action in forbidden)
        self._rule: Optional[Callable[[Any, int], Optional[str]]] = None
        self._penalty = float(penalty)
        self._limit = int(max_consecutive_refusals)
        self._state: Any = None
        self._streak = 0
        self.refusals = 0
        count = getattr(getattr(env, "action_space", None), "n", None)
        if count is not None and len(self._forbidden & set(range(int(count)))) >= int(count):
            raise ValueError("Every action is forbidden")

    def set_action_rule(self, rule: Optional[Callable[[Any, int], Optional[str]]]) -> None:
        """Host rule ``rule(state, action)``: ``None`` allows; a reason refuses.  A rule that fails refuses."""
        if rule is not None and not callable(rule):
            raise TypeError("rule must be callable")
        self._rule = rule

    def refusal(self, action: int) -> Optional[str]:
        if action in self._forbidden:
            return "forbidden_by_configuration"
        mask = getattr(self._env, "action_mask", None)
        if callable(mask):
            allowed = np.asarray(mask(), dtype=bool).reshape(-1)
            if not 0 <= action < allowed.size or not allowed[action]:
                return "masked_by_environment"
        if self._rule is not None:
            try:
                reason = self._rule(self._state, action)
            except Exception as exc:  # an unavailable safety check is not permission
                return f"action_rule_failed:{type(exc).__name__}"
            if reason is not None:
                return str(reason)[:200]
        return None

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        result = self._env.reset(*args, **kwargs)
        self._state = result[0] if isinstance(result, tuple) and len(result) == 2 else result
        self._streak = 0
        return result

    def step(self, action: Any) -> Any:
        reason = self.refusal(int(action))
        if reason is not None:
            self.refusals += 1
            self._streak += 1
            return self._state, -self._penalty, False, self._streak >= self._limit, {"action_refused": reason}
        self._streak = 0
        result = self._env.step(action)
        if isinstance(result, tuple) and len(result) in (4, 5):
            if not np.isfinite(float(result[1])):
                raise NaNException(f"Non-finite reward: {result[1]}", location="env.step")
            self._state = result[0]
        return result

    def __getattr__(self, name: str) -> Any:
        if name == "_env":
            raise AttributeError(name)
        return getattr(self._env, name)


__all__ = ["GuardedEnv"]

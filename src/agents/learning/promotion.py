"""Candidate against champion: training never replaces the policy that is in use unless it did at least as well.

Each strategy has an *active* policy and, while a candidate is not good enough, a *pending* training state.  Training
continues from the pending state; afterwards both policies play the same seeded episodes greedily, and the candidate becomes
active only if it is not worse.  Every decision is recorded with the digests of the exact weights it is about, the policy it
replaced is kept, and a rollback restores it.  Replaying the active policy on the episodes it was promoted on also shows
whether the environment itself has changed since.

Learner state is exported as tensors and plain values and read back with ``weights_only=True``: restoring a checkpoint
never executes code from it.
"""
from __future__ import annotations

import hashlib
import io
import math
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import torch

from .utils.learning_error import CheckpointError

_NETWORKS = {"dqn": ("policy_net", "target_net"), "rsi": ("q_network", "target_network")}
_COUNTERS = {
    "dqn": ("epsilon", "total_env_steps", "total_gradient_steps", "episodes_completed"),
    "rsi": ("epsilon", "learning_rate", "update_counter", "total_env_steps", "total_gradient_steps", "total_episodes"),
    "rl": ("epsilon", "learning_rate", "episode_count", "total_steps", "total_learning_updates", "total_replay_updates"),
    "maml": ("total_rollouts", "total_meta_updates", "total_inner_updates"),
}


def _cpu(value: Any) -> Any:
    """A detached copy made of tensors and plain containers only."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu").clone()
    if isinstance(value, Mapping):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(item) for item in value) if type(value) in (list, tuple) else [_cpu(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    return value


def export_learner(name: str, learner: Any) -> bytes:
    """The policy, optimiser and counters of one built-in learner; replayed experience is data and is not included."""
    if name not in _COUNTERS:
        raise CheckpointError(name, operation="save", message=f"No export is defined for learner '{name}'")
    state: Dict[str, Any] = {"learner": name, "schema": 1, "counters": {key: _cpu(getattr(learner, key)) for key in _COUNTERS[name]}}
    if name in _NETWORKS:
        state["networks"] = {attribute: _cpu(getattr(learner, attribute).get_checkpoint()) for attribute in _NETWORKS[name]}
    elif name == "maml":
        state["networks"] = {"policy": _cpu(learner.policy.state_dict()), "novelty": _cpu(learner.nd_network.state_dict())}
        state["optimizer"] = _cpu(learner.meta_optimizer.state_dict())
    else:
        rows = sorted(learner.q_table.items(), key=lambda item: repr(item[0]))
        state["table"] = [[list(key[0]), key[1], float(value)] for key, value in rows]
        state["visits"] = [[list(key[0]), key[1], int(value)] for key, value in sorted(learner.state_action_counts.items(), key=lambda i: repr(i[0]))]
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def import_learner(name: str, learner: Any, blob: bytes) -> None:
    """Put an exported state back.  A state of another learner or shape is refused before anything changes."""
    try:
        state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(name, operation="load", message="The learner state cannot be read", cause=exc) from exc
    if not isinstance(state, Mapping) or state.get("learner") != name or state.get("schema") != 1:
        raise CheckpointError(name, operation="load", message="The state belongs to another learner or version")
    before = export_learner(name, learner)
    try:
        _apply(name, learner, state)
    except Exception as exc:
        _apply(name, learner, torch.load(io.BytesIO(before), map_location="cpu", weights_only=True))
        raise CheckpointError(name, operation="load", message="The state does not fit this learner; nothing was changed", cause=exc) from exc


def _apply(name: str, learner: Any, state: Mapping[str, Any]) -> None:
    if name in _NETWORKS:
        for attribute in _NETWORKS[name]:
            getattr(learner, attribute).load_checkpoint(state["networks"][attribute])
    elif name == "maml":
        learner.policy.load_state_dict(state["networks"]["policy"], strict=True)
        learner.nd_network.load_state_dict(state["networks"]["novelty"], strict=True)
        learner.meta_optimizer.load_state_dict(state["optimizer"])
    else:
        actions = set(learner.possible_actions)
        table = {(tuple(s), a): float(v) for s, a, v in state["table"]}
        if any(action not in actions for _, action in table):
            raise ValueError("the table contains an action this learner does not have")
        for state_key, action in set(learner.q_table) - set(table):
            learner.q_optimizer._set_q_value(state_key, action, learner.default_q_value)
        learner.q_table = table
        learner.state_action_counts.clear()
        learner.state_action_counts.update({(tuple(s), a): int(v) for s, a, v in state["visits"]})
        learner.eligibility_traces.clear()
        for (state_key, action), value in table.items():
            learner.q_optimizer._set_q_value(state_key, action, value)
    for key, value in state["counters"].items():
        setattr(learner, key, value)


def version(blob: bytes) -> str:
    """Digest of the exact weights; independent of the container the bytes were written in."""
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    sha = hashlib.sha256()

    def feed(value: Any) -> None:
        if isinstance(value, torch.Tensor):
            sha.update(str((value.dtype, tuple(value.shape))).encode())
            sha.update(value.contiguous().numpy().tobytes())
        elif isinstance(value, Mapping):
            for key in sorted(value, key=str):
                sha.update(str(key).encode())
                feed(value[key])
        elif isinstance(value, (list, tuple)):
            sha.update(str(len(value)).encode())
            for item in value:
                feed(item)
        else:
            sha.update(repr(value).encode())

    feed({key: state[key] for key in ("networks", "table") if key in state})
    return sha.hexdigest()[:16]


@dataclass
class _Slot:
    active: Optional[bytes] = None            # the policy in use, as of its promotion
    previous: Optional[bytes] = None          # what it replaced
    pending: Optional[bytes] = None           # a candidate that is still training
    awaiting: Optional[Dict[str, Any]] = None  # a candidate that passed and waits for approval
    reference: Optional[List[float]] = None   # returns of the active policy when it was promoted
    rejected: int = 0


class PromotionGate:
    """Decides, for one LearningAgent, which policy of each strategy is in use."""

    def __init__(self, score: Callable[[str, Any, Sequence[int]], List[float]], *, episodes: int, tolerance: float,
                 max_rejections: int, require_approval: bool, history: int = 200) -> None:
        self._score = score
        self.seeds = tuple(range(900_001, 900_001 + episodes))  # never used by training unless a caller asks for these seeds
        self.tolerance, self.max_rejections, self.require_approval = tolerance, max_rejections, require_approval
        self._slots: Dict[str, _Slot] = {}
        self.history: Deque[Dict[str, Any]] = deque(maxlen=history)

    def slot(self, name: str) -> _Slot:
        return self._slots.setdefault(name, _Slot())

    def begin(self, name: str, learner: Any) -> None:
        """Call before training: remember the policy in use and continue from an unfinished candidate."""
        slot = self.slot(name)
        slot.active = export_learner(name, learner)
        if slot.pending is not None:
            import_learner(name, learner, slot.pending)

    def abandon(self, name: str, learner: Any) -> None:
        """Training failed: put the policy in use back."""
        slot = self.slot(name)
        if slot.active is not None:
            import_learner(name, learner, slot.active)

    def finish(self, name: str, learner: Any) -> Dict[str, Any]:
        """Call after training: compare, then keep either the candidate or the policy that was in use."""
        slot = self.slot(name)
        assert slot.active is not None
        candidate = export_learner(name, learner)
        candidate_returns = self._score(name, learner, self.seeds)
        import_learner(name, learner, slot.active)
        active_returns = self._score(name, learner, self.seeds)
        drift = self._drift(slot, active_returns)
        difference = np.asarray(candidate_returns) - np.asarray(active_returns)
        spread = float(np.std(active_returns))
        allowed = self.tolerance * max(spread, 0.01 * abs(float(np.mean(active_returns))))
        finite = bool(np.all(np.isfinite(candidate_returns)))
        passed = finite and float(difference.mean()) >= -allowed
        record = {
            "strategy": name, "candidate": version(candidate), "champion": version(slot.active), "episodes": len(self.seeds),
            "candidate_return": float(np.mean(candidate_returns)) if finite else None, "champion_return": float(np.mean(active_returns)),
            "allowed_loss": allowed, "environment_changed": drift, "decided_at": time.time(),
        }
        if passed and self.require_approval:
            record["decision"] = "awaiting_approval"
            slot.awaiting = {"state": candidate, "version": record["candidate"], "returns": candidate_returns}
            slot.pending = candidate
        elif passed:
            record["decision"] = "promoted"
            self._activate(slot, name, learner, candidate, candidate_returns)
        else:
            slot.rejected += 1
            record["decision"] = "rejected"
            slot.pending = candidate if finite and slot.rejected < self.max_rejections else None
            if slot.pending is None:
                slot.rejected = 0
                record["candidate_discarded"] = True
        self.history.append(record)
        return dict(record)

    def _drift(self, slot: _Slot, now: Sequence[float]) -> Optional[bool]:
        """Did the policy in use earn something else on the very episodes it was promoted on?  ``None`` before a promotion."""
        if slot.reference is None or len(slot.reference) != len(now):
            return None
        scale = max(1e-9, float(np.std(slot.reference)), 0.01 * abs(float(np.mean(slot.reference))))
        return bool(max(abs(a - b) for a, b in zip(slot.reference, now)) > scale)

    @staticmethod
    def _activate(slot: _Slot, name: str, learner: Any, state: bytes, returns: Sequence[float]) -> None:
        import_learner(name, learner, state)
        slot.previous, slot.active, slot.pending, slot.awaiting, slot.rejected = slot.active, state, None, None, 0
        slot.reference = [float(value) for value in returns]

    def approve(self, name: str, learner: Any, candidate: str, approver: str) -> Dict[str, Any]:
        """Activate exactly the candidate that was reviewed; any other version is refused."""
        slot = self.slot(name)
        if slot.awaiting is None or slot.awaiting["version"] != candidate:
            raise ValueError("This candidate is not awaiting approval")
        if not isinstance(approver, str) or not approver.strip():
            raise ValueError("An approver is required")
        slot.active = export_learner(name, learner)
        record = {"strategy": name, "candidate": candidate, "champion": version(slot.active), "decision": "promoted",
                  "approved_by": approver.strip()[:120], "decided_at": time.time()}
        self._activate(slot, name, learner, slot.awaiting["state"], slot.awaiting["returns"])
        self.history.append(record)
        return dict(record)

    def rollback(self, name: str, learner: Any, reason: str) -> Dict[str, Any]:
        """Bring back the policy that the current one replaced."""
        slot = self.slot(name)
        if slot.previous is None:
            raise ValueError(f"There is no earlier policy for '{name}'")
        replaced = version(export_learner(name, learner))
        import_learner(name, learner, slot.previous)
        slot.active, slot.previous, slot.pending, slot.awaiting, slot.reference, slot.rejected = slot.previous, None, None, None, None, 0
        record = {"strategy": name, "candidate": version(slot.active), "champion": replaced, "decision": "rolled_back",
                  "reason": str(reason)[:300], "decided_at": time.time()}
        self.history.append(record)
        return dict(record)

    def status(self) -> Dict[str, Any]:
        latest: Dict[str, Any] = {}
        for record in self.history:
            latest[record["strategy"]] = dict(record)
        return {name: {"last_decision": latest.get(name), "candidate_in_training": slot.pending is not None,
                       "awaiting_approval": None if slot.awaiting is None else slot.awaiting["version"],
                       "can_roll_back": slot.previous is not None} for name, slot in self._slots.items()}


def finite_return(values: Sequence[float]) -> float:
    total = float(sum(values))
    return total if math.isfinite(total) else float("nan")


__all__ = ["PromotionGate", "export_learner", "finite_return", "import_learner", "version"]

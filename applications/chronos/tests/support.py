"""Shared test helpers: the SLAI checkout, fake guarded agents, and a brain wired like the application's."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from applications.tools import slai
from applications.chronos.bridge import SlaiBridge
from applications.chronos.brain import BrainConfig, ModelBook, SlaiBrain
from applications.chronos.knowledge import TacticStore, load_library
from applications.chronos.learner import ChronosLearner

ROOT = slai.activate(slai.find_slai_root(None))
LIBRARY = Path(__file__).resolve().parents[1] / "data" / "tactics.json"


class FakePlanner:
    """Stands in for the Planning Agent where it cannot load (it needs torch): the two calls Chronos makes, with the real ``Task`` types and the HTN semantics
    (an abstract task is feasible when every primitive of one method has its preconditions met)."""

    def __init__(self) -> None:
        self.tasks: list[Any] = []
        self.world_state: dict[str, Any] = {}

    def register_task(self, task: Any) -> None:
        self.tasks.append(task)

    def decompose_task(self, task: Any, state: dict[str, Any]) -> list[Any] | None:
        for method in task.methods:
            if all(all(pre(state) for pre in t.preconditions) for t in method):
                return list(method)
        return None


class FakeRisk:
    """Stands in for the Collaborative Agent's ``assess_risk``."""

    def __init__(self, action: str = "proceed") -> None:
        self.action, self.calls = action, []

    def assess_risk(self, risk: float, **kw: Any) -> Any:
        self.calls.append((risk, kw))
        return type("Assessment", (), {"recommended_action": self.action})()


def make_brain(tmp: Path, *, learning: str = "off", think_ms: int = 300, samples: int = 12, per_style: int = 3, bridge: SlaiBridge | None = None, seed: int = 1
               ) -> tuple[SlaiBrain, dict[str, Any]]:
    store: dict[str, Any] = {}
    bridge = bridge or SlaiBridge(enabled=())
    learner = ChronosLearner(learning, tmp / "learning", min_episodes=2, max_episodes=4, seed=seed) if ROOT is not None else ChronosLearner("off", None)
    tactics = TacticStore(tmp / "knowledge.sqlite3", load_library(LIBRARY))
    book = ModelBook(store.get, store.__setitem__)
    return SlaiBrain(bridge, learner, tactics, book, BrainConfig(think_ms=think_ms, samples=samples, per_style=per_style), seed=seed), store

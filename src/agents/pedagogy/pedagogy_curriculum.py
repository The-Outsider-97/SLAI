"""Competency graph: prerequisites, order towards the goals, and gaps.

General scheduling belongs to Planning.  ``src/training/curriculum_builder.py`` orders model-training data and has no notion of
prerequisites between human competencies, so nothing is shared with it.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping, Sequence
from typing import Any

from .pedagogy_types import Competency, Exercise, PedagogySettings
from .utils.pedagogy_errors import CurriculumError
from .utils.pedagogy_helpers import check, digest


class Curriculum:
    def __init__(self, competencies: Sequence[Competency], goals: Sequence[str]) -> None:
        self.items = {c.id: c for c in competencies}
        if len(self.items) != len(competencies):
            raise CurriculumError("Competencies need distinct identifiers")
        missing = sorted({p for c in competencies for p in c.prerequisites} - self.items.keys())
        if missing:
            raise CurriculumError("A prerequisite is not part of the curriculum", context={"competency": missing[0], "count": len(missing)})
        unknown = sorted(set(goals) - self.items.keys())
        if unknown or not goals:
            raise CurriculumError("A goal has to name a competency of the curriculum", context={"goal": unknown[0] if unknown else None})
        self.goals = tuple(dict.fromkeys(goals))
        self.order = self._order()
        self.revision = digest([sorted((c.to_dict() for c in competencies), key=lambda c: c["id"]), list(self.goals)])[:16]

    @classmethod
    def parse(cls, raw: Any, settings: PedagogySettings) -> "Curriculum":
        d = check.fields(raw, ("competencies", "goals"), (), "curriculum")
        rows = check.sequence(d["competencies"], 1, settings.limits.max_competencies, "competencies")
        return cls([Competency.from_mapping(c, settings.limits.max_text_chars) for c in rows], check.identifiers(d["goals"], settings.limits.max_competencies, "goals"))

    def _order(self) -> tuple[str, ...]:
        """Everything the goals need, prerequisites first and otherwise by identifier. A circle is an error that names it."""
        needed, queue = set(), list(self.goals)
        while queue:
            cid = queue.pop()
            if cid not in needed:
                needed.add(cid)
                queue.extend(self.items[cid].prerequisites)
        waiting = {cid: set(self.items[cid].prerequisites) for cid in self.items}
        out: list[str] = []
        while waiting:
            ready = sorted(cid for cid, need in waiting.items() if not need)
            if not ready:
                raise CurriculumError("Prerequisites form a circle", context={"competencies": ", ".join(sorted(waiting)[:5])})
            out += ready
            waiting = {cid: need - set(ready) for cid, need in waiting.items() if cid not in ready}
        return tuple(cid for cid in out if cid in needed)

    def ready(self, demonstrated: set[str]) -> set[str]:
        """Competencies whose prerequisites were all shown."""
        return {cid for cid in self.order if set(self.items[cid].prerequisites) <= demonstrated}

    def gaps(self, exercises: Mapping[str, Sequence[Exercise]], needed_items: int) -> list[dict[str, Any]]:
        """Competencies without enough verified, different exercises to ever show mastery."""
        rows = [(cid, len({x.item_id for x in exercises.get(cid, ())})) for cid in self.order]
        return [{"competency_id": cid, "verified_exercises": n, "needed": needed_items} for cid, n in rows if n < needed_items]

    def to_dict(self) -> dict[str, Any]:
        return {"competencies": [c.to_dict() for c in self.items.values()], "goals": list(self.goals)}


__all__ = ["Curriculum"]

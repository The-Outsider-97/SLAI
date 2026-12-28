"""Progress of one learner towards the goals of one curriculum. General evaluation belongs to the Evaluation agent."""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from typing import Any

from .modules.learner_model import LearnerModel
from .pedagogy_curriculum import Curriculum


def progress(curriculum: Curriculum, states: Mapping[str, Mapping[str, Any]], model: LearnerModel) -> dict[str, Any]:
    """Counts per kind of evidence, each with its denominator. There is deliberately no single grade."""
    rows = [model.report(cid, states.get(cid)) for cid in curriculum.order]
    total = len(rows)

    def count(name: str, value: str) -> dict[str, int]:
        return {"count": sum(r[name] == value for r in rows), "of": total}
    shown = {r["competency_id"] for r in rows if r["status"] == "demonstrated"}
    return {"competencies": rows, "summary_counts": {"demonstrated": count("status", "demonstrated"), "retention_shown": count("retention", "shown"), "transfer_shown": count("transfer", "shown"),
                                                      "unknown": count("status", "unknown"), "insufficient_evidence": count("status", "insufficient_evidence")},
            "goals": [{"competency_id": g, "reached": g in shown} for g in curriculum.goals], "assisted_answers": sum(r["assisted"] for r in rows), "independent_answers": sum(r["independent"] for r in rows),
            "note": "Estimates come from a model and describe this evidence only. They are not grades and must not be used for admission, certification or employment."}


__all__ = ["progress"]

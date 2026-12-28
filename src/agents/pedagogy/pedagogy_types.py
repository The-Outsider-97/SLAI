"""Typed domain objects of the Pedagogy subsystem: competencies, exercises, knowledge-tracing parameters and settings."""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from src.agents.base.utils.request_validation import RequestValidator, Section, parse_settings

from .utils.pedagogy_errors import AssessmentError, PedagogyConfigurationError
from .utils.pedagogy_helpers import check, digest, probability

MODES = ("guided_practice", "independent_assessment")
ITEM_TYPES = ("multiple_choice", "numeric", "boolean", "text", "open")
SESSION_STATUS = ("active", "paused", "closed")

_cfg = RequestValidator(PedagogyConfigurationError)

SETTINGS_SPEC: dict[str, Any] = {
    "schema_version": ("int", 1, 1),
    "limits": {"max_request_bytes": ("int", 1024, 67108864), "max_sessions": ("int", 1, 1000000), "max_competencies": ("int", 1, 10000), "max_exercises": ("int", 1, 100000), "max_attempts": ("int", 1, 1000000),
               "max_text_chars": ("int", 100, 1000000), "max_history": ("int", 10, 100000), "max_idempotency_keys": ("int", 1, 100000), "session_lifetime_seconds": ("int", 60, 31536000),
               "timeout_seconds": ("number", 0.05, 3600.0)},
    "knowledge_tracing": {"prior": ("number", 0.0, 1.0), "learn": ("number", 0.0, 1.0), "guess": ("number", 0.0, 1.0), "slip": ("number", 0.0, 1.0), "calibration": ("one", ("provisional", "calibrated")),
                          "calibration_source": lambda v, n: None if v is None else _cfg.text(v, n, 500)},
    "evidence": {"min_independent": ("int", 1, 100), "min_distinct_items": ("int", 1, 100), "recent_window": ("int", 1, 100), "recent_correct": ("int", 1, 100), "mastery_probability": ("number", 0.5, 1.0), "min_grader_reliability": ("number", 0.0, 1.0),
                 "partial_credit": ("one", ("ignore", "threshold")), "partial_correct_from": ("number", 0.5, 1.0), "partial_incorrect_to": ("number", 0.0, 0.5)},
    "tutoring": {"max_hints": ("int", 0, 20), "max_attempts_per_exercise": ("int", 1, 20), "remediation_after_failures": ("int", 1, 20), "fade_after_successes": ("int", 1, 20), "max_teaching_steps": ("int", 1, 20)},
    "review": {"first_interval_days": ("number", 0.01, 365.0), "growth": ("number", 1.0, 10.0), "lapse_factor": ("number", 0.0, 1.0), "max_interval_days": ("number", 0.1, 3650.0), "goal_gap_ratio": ("number", 0.01, 1.0),
               "retention_gap_hours": ("number", 0.1, 8760.0)},
    "memory": {"purpose": ("text", 96), "owner": ("text", 128), "classification": ("one", ("confidential", "restricted")), "ttl_seconds": ("int", 60, 315360000), "max_sessions_per_learner": ("int", 1, 100000)},
}


@dataclass(frozen=True)
class RuntimeLimits:
    """Agent-level caps; each one can only narrow the subsystem limit of the same name."""

    max_request_bytes: Optional[int] = None
    max_sessions: Optional[int] = None
    max_competencies: Optional[int] = None
    timeout_seconds: Optional[float] = None


@dataclass(frozen=True)
class TracingParameters:
    """BKT parameters. ``guess + slip < 1`` keeps a correct answer from lowering the estimate."""

    prior: float
    learn: float
    guess: float
    slip: float

    def __post_init__(self) -> None:
        for name in ("prior", "learn", "guess", "slip"):
            object.__setattr__(self, name, probability(getattr(self, name), name))
        if self.guess + self.slip >= 1.0:
            raise check.fail("guess + slip must be below 1", "guess")


@dataclass(frozen=True)
class PedagogySettings:
    values: Section

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "values":
            raise AttributeError(name)
        return getattr(self.values, name)

    @property
    def revision(self) -> str:
        return digest(self.values.as_dict())[:16]

    @property
    def tracing(self) -> TracingParameters:
        k = self.values.knowledge_tracing
        return TracingParameters(k.prior, k.learn, k.guess, k.slip)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], limits: Optional[RuntimeLimits] = None) -> "PedagogySettings":
        data = parse_settings(raw, SETTINGS_SPEC, _cfg).as_dict()
        k, e, r = data["knowledge_tracing"], data["evidence"], data["review"]
        problems = [text for bad, text in ((k["guess"] + k["slip"] >= 1.0, "guess + slip must be below 1"), ((k["calibration"] == "calibrated") != (k["calibration_source"] is not None), "calibrated parameters need a source"),
                                           (e["min_distinct_items"] > e["min_independent"], "min_distinct_items exceeds min_independent"), (e["recent_correct"] > e["recent_window"], "recent_correct exceeds recent_window"),
                                           (r["first_interval_days"] > r["max_interval_days"], "first_interval_days exceeds max_interval_days")) if bad]
        if problems:
            raise PedagogyConfigurationError("Incompatible configuration", context={"problems": "; ".join(problems)})
        for name, value in asdict(limits or RuntimeLimits()).items():
            if value is not None:
                data["limits"][name] = min(data["limits"][name], value)
        return cls(Section(data))


# --------------------------------------------------------------------------- competencies
@dataclass(frozen=True)
class Competency:
    """An observable ability. ``goal`` completes the sentence "you can ..."."""

    id: str
    goal: str
    prerequisites: tuple[str, ...] = ()
    explanation: Optional[str] = None
    source: Optional[str] = None

    @classmethod
    def from_mapping(cls, raw: Any, max_text: int) -> "Competency":
        d = check.fields(raw, ("id", "goal"), ("prerequisites", "explanation", "source"), "competency")
        return cls(check.identifier(d["id"], "id"), check.text(d["goal"], "goal", 500), tuple(check.identifiers(d.get("prerequisites", ()), 100, "prerequisites")),
                   None if d.get("explanation") is None else check.text(d["explanation"], "explanation", max_text), None if d.get("source") is None else check.text(d["source"], "source", 1000))

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "prerequisites": list(self.prerequisites)}


# --------------------------------------------------------------------------- exercises
_OPTIONAL = ("version", "options", "key", "unit", "tolerance", "hints", "worked_solution", "misconceptions", "difficulty", "context", "attribution", "solution", "rubric", "probes")


@dataclass(frozen=True)
class Exercise:
    """One item. ``key``, hints, solution and misconceptions are never part of what a learner sees before they are due."""

    item_id: str
    competency_ids: tuple[str, ...]
    type: str
    prompt: str
    version: str = "1"
    options: tuple[tuple[str, str], ...] = ()
    key: Any = None
    unit: Optional[str] = None
    tolerance: float = 0.0
    hints: tuple[str, ...] = ()
    worked_solution: Optional[str] = None
    misconceptions: tuple[Mapping[str, Any], ...] = ()   # {"code", "description", "answer"}
    difficulty: int = 3
    context: Optional[str] = None                        # setting of the task; a new one can show transfer
    attribution: Optional[str] = None                    # the competency that a multi-skill item is evidence for
    solution: Optional[Mapping[str, Any]] = None         # computation that yields the key
    rubric: tuple[Mapping[str, Any], ...] = ()           # {"id", "description", "points"}
    probes: Optional[str] = None                         # misconception code this item was made to test

    @classmethod
    def from_mapping(cls, raw: Any, max_text: int) -> "Exercise":
        d = check.fields(raw, ("item_id", "competency_ids", "type", "prompt"), _OPTIONAL, "exercise")
        item, kind = check.identifier(d["item_id"], "item_id"), check.one_of(d["type"], ITEM_TYPES, "type")
        skills = tuple(check.identifiers(d["competency_ids"], 20, "competency_ids"))

        def refuse(message: str) -> AssessmentError:
            return AssessmentError(message, context={"item_id": item})
        if not skills:
            raise refuse("An exercise needs at least one competency")
        options = tuple((check.identifier(o["id"], "option.id"), check.text(o["text"], "option.text", max_text)) for o in
                        (check.fields(x, ("id", "text"), (), "option") for x in check.sequence(d.get("options", ()), 0, 20, "options")))
        key, tolerance = d.get("key"), check.number(d.get("tolerance", 0.0), 0.0, 1e18, "tolerance")
        solution = None if d.get("solution") is None else solution_spec(d["solution"])
        if kind == "multiple_choice" and (len(options) < 2 or len({o[0] for o in options}) != len(options) or key not in {o[0] for o in options}):
            raise refuse("A multiple-choice exercise needs distinct options and a key among them")
        if kind == "numeric" and solution is None:
            key = check.number(key, -1e18, 1e18, "key")
        elif kind == "numeric" and key is not None:
            key = check.number(key, -1e18, 1e18, "key")
        if kind == "boolean" and not isinstance(key, bool):
            raise refuse("A true-or-false exercise needs a boolean key")
        if kind == "text":
            key = [check.text(k, "key", 500) for k in check.sequence(key, 1, 50, "key")]
        rubric = []
        for r in check.sequence(d.get("rubric", ()), 0, 20, "rubric"):
            r = check.fields(r, ("id", "description", "points"), (), "rubric criterion")
            rubric.append({"id": check.identifier(r["id"], "rubric.id"), "description": check.text(r["description"], "rubric.description", max_text), "points": check.number(r["points"], 0.01, 1000.0, "rubric.points")})
        if (kind == "open") != bool(rubric):
            raise refuse("Open exercises need a rubric, and only those have one")
        if kind == "open" and key is not None:
            raise refuse("An open exercise has a rubric instead of a key")
        errors = []
        for m in check.sequence(d.get("misconceptions", ()), 0, 50, "misconceptions"):
            m = check.fields(m, ("code", "description", "answer"), (), "misconception")
            errors.append({"code": check.identifier(m["code"], "misconception.code"), "description": check.text(m["description"], "misconception.description", max_text), "answer": m["answer"]})
        attribution = None if d.get("attribution") is None else check.one_of(d["attribution"], skills, "attribution")
        return cls(item, skills, kind, check.text(d["prompt"], "prompt", max_text), check.text(d.get("version", "1"), "version", 40), options, key, None if d.get("unit") is None else check.text(d["unit"], "unit", 40), tolerance,
                   tuple(check.text(h, "hint", max_text) for h in check.sequence(d.get("hints", ()), 0, 20, "hints")), None if d.get("worked_solution") is None else check.text(d["worked_solution"], "worked_solution", max_text),
                   tuple(errors), check.integer(d.get("difficulty", 3), 1, 5, "difficulty"), None if d.get("context") is None else check.identifier(d["context"], "context"), attribution, solution, tuple(rubric),
                   None if d.get("probes") is None else check.identifier(d["probes"], "probes"))

    @property
    def ref(self) -> str:
        return f"{self.item_id}@{self.version}"

    @property
    def digest(self) -> str:
        return digest(self.to_dict())

    @property
    def shows(self) -> Optional[str]:
        """The one competency this item is evidence for, or ``None`` when that is not stated."""
        return self.attribution or (self.competency_ids[0] if len(self.competency_ids) == 1 else None)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "competency_ids": list(self.competency_ids), "options": [{"id": a, "text": b} for a, b in self.options], "hints": list(self.hints),
                "misconceptions": [dict(m) for m in self.misconceptions], "rubric": [dict(r) for r in self.rubric], "solution": None if self.solution is None else dict(self.solution)}

    def public(self) -> dict[str, Any]:
        """What the learner sees."""
        return {"item_id": self.item_id, "version": self.version, "competency_ids": list(self.competency_ids), "type": self.type, "prompt": self.prompt, "options": [{"id": a, "text": b} for a, b in self.options],
                "unit": self.unit, "rubric": [{"id": r["id"], "description": r["description"], "points": r["points"]} for r in self.rubric], "hints_available": len(self.hints)}


def solution_spec(raw: Any) -> dict[str, Any]:
    """A computation for the domain service: ``{domain, operation, args, index?}``. Arguments are data, never code."""
    d = check.fields(raw, ("domain", "operation", "args"), ("index",), "solution")
    return {"domain": check.identifier(d["domain"], "solution.domain"), "operation": check.identifier(d["operation"], "solution.operation"), "args": check.sequence(d["args"], 0, 20, "solution.args"),
            "index": None if d.get("index") is None else check.integer(d["index"], 0, 1000, "solution.index")}


def load_template(name: str) -> dict[str, Any]:
    """A template of this package through SLAI's shared YAML repository."""
    from src.utils.configuration import bind_config

    return bind_config(Path(__file__).resolve().parent / "templates" / name).load()


__all__ = ["Competency", "Exercise", "ITEM_TYPES", "MODES", "PedagogySettings", "RuntimeLimits", "SESSION_STATUS", "SETTINGS_SPEC", "TracingParameters", "load_template", "solution_spec"]

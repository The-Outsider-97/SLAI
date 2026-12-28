"""Scoring of one response against a verified key or rubric, and feedback about goal, gap and next step.

An answer that cannot be read is unscored, never wrong.  The learner's text is data: it cannot set a score, and claims in it
about its own correctness have no effect.  Open answers are judged by a bound evaluator, within the rubric's points.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Mapping
from typing import Any, Optional, Protocol

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]
from src.utils import normative_text as nt

from ..pedagogy_types import Exercise, PedagogySettings, load_template
from ..utils.pedagogy_errors import AssessmentError, PedagogyDependencyError
from ..utils.pedagogy_helpers import check

logger = get_logger("Pedagogy Assessment")
printer = PrettyPrinter()

_NUMBER = re.compile(r"[-+−]?\d+(?:[.,]\d+)*(?:\s*/\s*\d+)?(?:[eE][-+]?\d+)?")


class GraderPort(Protocol):
    """Evaluator of open answers: ``{"points": {criterion id: number}, "reliability": 0..1}``."""

    def grade(self, prompt: str, rubric: list[dict[str, Any]], response: str) -> Mapping[str, Any]: ...


class AssessmentEngine:
    def __init__(self, settings: PedagogySettings, grader: Optional[GraderPort] = None) -> None:
        self._s, self._grader = settings, grader
        self._words, self._lesson = load_template("assessment.yaml"), load_template("lesson.yaml")

    # ------------------------------------------------------------------ scoring
    def score(self, exercise: Exercise, response: Any) -> dict[str, Any]:
        """``score`` from 0 to 1, or ``None`` with the reason why there is none."""
        if response is None or (isinstance(response, str) and not response.strip()):
            return self._unscored("empty")
        return getattr(self, f"_{exercise.type}")(exercise, response)

    def _unscored(self, code: str) -> dict[str, Any]:
        return {"score": None, "reason": code, "explanation": self._words["unscored_reasons"][code], "evaluator": None}

    @staticmethod
    def _scored(value: float, evaluator: str = "answer key") -> dict[str, Any]:
        return {"score": value, "reason": None, "explanation": None, "evaluator": evaluator}

    def _multiple_choice(self, x: Exercise, response: Any) -> dict[str, Any]:
        return self._unscored("unknown_option") if response not in {o for o, _ in x.options} else self._scored(float(response == x.key))

    def _boolean(self, x: Exercise, response: Any) -> dict[str, Any]:
        return self._unscored("not_boolean") if not isinstance(response, bool) else self._scored(float(response is x.key))

    def _text(self, x: Exercise, response: Any) -> dict[str, Any]:
        given = " ".join(check.text(response, "response", self._s.limits.max_text_chars).split()).casefold().rstrip(".")
        return self._scored(float(given in {" ".join(k.split()).casefold().rstrip(".") for k in x.key}))

    def _numeric(self, x: Exercise, response: Any) -> dict[str, Any]:
        value, code = self.read_number(x, response)
        return self._unscored(code) if value is None else self._scored(float(self._equal(value, x.key, x.tolerance)))

    def _open(self, x: Exercise, response: Any) -> dict[str, Any]:
        if self._grader is None:
            return self._unscored("no_grader")
        rubric = [dict(r) for r in x.rubric]
        try:
            result = self._grader.grade(x.prompt, rubric, check.text(response, "response", self._s.limits.max_text_chars))
            points, reliability = dict(result["points"]), float(result["reliability"])
            limits = {r["id"]: r["points"] for r in rubric}
            usable = set(points) == set(limits) and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= limits[k] for k, v in points.items()) and 0.0 <= reliability <= 1.0
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            logger.warning("Open answer could not be graded | type=%s", type(exc).__name__)
            usable = False
        if not usable:
            return self._unscored("grader_failed")
        if reliability < self._s.evidence.min_grader_reliability:
            return self._unscored("low_reliability")
        return {**self._scored(sum(points.values()) / sum(limits.values()), "rubric"), "points": points, "reliability": reliability}

    # ------------------------------------------------------------------ comparing answers
    def read_number(self, x: Exercise, response: Any) -> tuple[Optional[float], str]:
        """The number in the unit of the key: a number, ``{"value", "unit"}`` or text such as ``x = 2,5 m``."""
        unit = None
        if isinstance(response, Mapping):
            d = check.fields(response, ("value",), ("unit",), "response")
            response, unit = d["value"], d.get("unit")
        if isinstance(response, str):
            found = _NUMBER.findall(response.replace("−", "-"))
            if len(found) != 1:
                return None, "unreadable_number"
            raw = found[0].replace(" ", "")
            sign, body = (-1.0 if raw[0] == "-" else 1.0), raw.lstrip("+-")
            if "/" in body:
                a, b = body.split("/")
                if float(b) == 0:
                    return None, "unreadable_number"
                value = sign * nt.parse_number(a) / float(b)
            else:
                value = sign * (float(body) if "e" in body.lower() else nt.parse_number(body))
            rest = response.replace("−", "-").split(found[0], 1)[1].strip(" .")
            unit = unit or (rest if x.unit is not None and rest else None)
        elif isinstance(response, (int, float)) and not isinstance(response, bool):
            value = check.number(response, -1e18, 1e18, "response")
        else:
            return None, "unreadable_number"
        if x.unit is None:
            return value, ""
        if unit is None:
            return None, "missing_unit"
        return (value, "") if unit == x.unit else self._convert(value, str(unit), x.unit)

    @staticmethod
    def _convert(value: float, source: str, target: str) -> tuple[Optional[float], str]:
        from src.agents.stem.units.unit_system import UnitSystem

        try:
            return float(UnitSystem().convert(value, source, target)), ""
        except Exception:                                # STEM: unknown unit, or another dimension
            return None, "wrong_dimension"

    @staticmethod
    def _equal(a: float, b: float, tolerance: float) -> bool:
        return abs(a - b) <= tolerance + 1e-9 * max(1.0, abs(b))

    def same_answer(self, x: Exercise, response: Any, other: Any) -> bool:
        """Whether two answers are the same as the scorer sees them."""
        if x.type == "numeric":
            a, _ = self.read_number(x, response)
            return a is not None and isinstance(other, (int, float)) and not isinstance(other, bool) and self._equal(a, float(other), x.tolerance)
        if x.type == "text":
            return isinstance(response, str) and isinstance(other, str) and " ".join(response.split()).casefold() == " ".join(other.split()).casefold()
        return type(response) is type(other) and response == other

    # ------------------------------------------------------------------ feedback
    def feedback(self, goal: str, outcome: Mapping[str, Any], *, assisted: bool, last_try: bool, hypotheses: list[dict[str, Any]]) -> dict[str, Any]:
        f, n = self._lesson["feedback"], self._lesson["next_steps"]
        gap: Optional[str] = None
        if outcome["score"] is None:
            key, step, gap = "unscored", "rephrase", outcome["explanation"]
        elif outcome["score"] == 1.0:
            key, step = ("correct_assisted", "independent") if assisted else ("correct", "continue")
        else:
            key, step = ("incorrect_last", "solution") if last_try else ("incorrect", "retry")
            if outcome.get("points"):
                gap = "Points per criterion: " + ", ".join(f"{k} {v:g}" for k, v in outcome["points"].items())
            elif hypotheses:
                gap = "One possible cause: " + hypotheses[0]["hypothesis"]
        return {"message": f[key].format(goal=goal, reason=outcome["explanation"]), "goal": goal, "gap": gap, "next_step": n[step]}

    def recorded(self) -> str:
        return self._lesson["feedback"]["recorded"]

    def not_counted(self, reason: str) -> str:
        return self._words["not_eligible"][reason]


# --------------------------------------------------------------------------- verified keys
class DomainPort(Protocol):
    """Verified computation outside this subsystem."""

    def solve(self, solution: Mapping[str, Any]) -> float: ...


class StemDomainPort:
    """Computes answers with the governed STEM agent."""

    def __init__(self, agent: Any) -> None:
        if not callable(getattr(agent, "execute", None)):
            raise PedagogyDependencyError("STEM binding lacks execute()")
        self._agent = agent

    def solve(self, solution: Mapping[str, Any]) -> float:
        reply = self._agent.execute({"domain": solution["domain"], "operation": solution["operation"], "args": list(solution["args"])})
        if not isinstance(reply, Mapping) or reply.get("status") != "success":
            raise AssessmentError("The domain service could not compute the answer")
        result = reply["result"]
        if solution.get("index") is not None:
            try:
                result = result[solution["index"]]
            except (TypeError, IndexError, KeyError) as exc:
                raise AssessmentError("The computation has no result at that position", cause=exc) from exc
        result = getattr(result, "magnitude", result)
        if isinstance(result, complex) and abs(result.imag) < 1e-12:
            result = result.real
        try:
            return check.number(float(result), -1e18, 1e18, "computed answer")
        except (TypeError, ValueError) as exc:
            raise AssessmentError("The computation did not give one number", cause=exc) from exc


__all__ = ["AssessmentEngine", "DomainPort", "GraderPort", "StemDomainPort"]

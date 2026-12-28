"""Exercises whose answer was computed or reviewed, never guessed.

A blueprint fills numbers into a prompt; the domain service computes the answer and the typical wrong answers.  An exercise
that comes from elsewhere counts as verified only when its stated computation gives its key, or when the host's item registry
knows its exact digest.  Other exercises can be practised, but their answers do not change any estimate.
"""
from __future__ import annotations

__version__ = "2.5.0"

import re

from collections.abc import Mapping
from dataclasses import replace
from random import Random
from typing import Any, Optional, Protocol

from ..pedagogy_types import Exercise, PedagogySettings, solution_spec
from ..utils.pedagogy_errors import AssessmentError, PedagogyDependencyError
from ..utils.pedagogy_helpers import check, digest
from .assessment_engine import DomainPort

_SLOT = re.compile(r"\{([a-z][a-z0-9_]*)\}")


class ItemRegistryPort(Protocol):
    """Host registry of exercises that a qualified person reviewed."""

    def is_reviewed(self, item_digest: str) -> bool: ...


class ExerciseDesigner:
    def __init__(self, settings: PedagogySettings, domain: Optional[DomainPort], registry: Optional[ItemRegistryPort]) -> None:
        self._s, self._domain, self._registry = settings, domain, registry

    # ------------------------------------------------------------------ verification
    def verify(self, x: Exercise) -> tuple[Exercise, str]:
        """The exercise with its key, and ``computed``, ``reviewed`` or ``unverified``."""
        if x.solution is not None and x.type == "numeric" and self._domain is not None:
            value = self._domain.solve(x.solution)
            if x.key is not None and abs(value - x.key) > x.tolerance + 1e-9 * max(1.0, abs(value)):
                raise AssessmentError("The stated key differs from the computed answer", context={"item_id": x.item_id})
            return replace(x, key=value if x.key is None else x.key), "computed"
        if x.type == "numeric" and x.key is None:
            raise PedagogyDependencyError("No domain service is bound to compute the answer", context={"item_id": x.item_id})
        if self._registry is not None and self._registry.is_reviewed(x.digest):
            return x, "reviewed"
        return x, "unverified"

    # ------------------------------------------------------------------ design
    def design(self, raw: Any) -> Exercise:
        """One exercise from a blueprint; the same blueprint and seed always give the same exercise."""
        d = check.fields(raw, ("competency_id", "prompt", "parameters", "solution", "seed"), ("unit", "tolerance", "hints", "worked_solution", "misconceptions", "difficulty", "context", "probes", "distinct"), "blueprint")
        if self._domain is None:
            raise PedagogyDependencyError("No domain service is bound, so the answer cannot be computed")
        limit = self._s.limits.max_text_chars
        values = self._values(d["parameters"], check.integer(d["seed"], 0, 2 ** 53, "seed"))
        solution = self._fill_solution(d["solution"], values)
        key = self._domain.solve(solution)
        errors, taken = [], [key]
        for m in check.sequence(d.get("misconceptions", ()), 0, 20, "misconceptions"):
            m = check.fields(m, ("code", "description", "solution"), (), "misconception")
            wrong = self._domain.solve(self._fill_solution(m["solution"], values))
            if all(abs(wrong - t) > 1e-9 * max(1.0, abs(t)) for t in taken):    # an error that gives the right answer shows nothing
                taken.append(wrong)
                errors.append({"code": m["code"], "description": m["description"], "answer": wrong})
        skill = check.identifier(d["competency_id"], "competency_id")
        body = {"competency_ids": [skill], "type": "numeric", "prompt": self._fill(d["prompt"], values, limit), "key": key, "solution": solution, "misconceptions": errors,
                "hints": [self._fill(h, values, limit) for h in check.sequence(d.get("hints", ()), 0, 20, "hints")],
                **{k: d[k] for k in ("unit", "tolerance", "difficulty", "context", "probes") if d.get(k) is not None}}
        if d.get("worked_solution") is not None:
            body["worked_solution"] = self._fill(d["worked_solution"], {**values, "answer": key}, limit)
        return Exercise.from_mapping({"item_id": f"gen-{digest(body)[:20]}", **body}, limit)

    @staticmethod
    def _values(raw: Any, seed: int) -> dict[str, Any]:
        if not isinstance(raw, Mapping) or not 1 <= len(raw) <= 20:
            raise check.fail("parameters must describe between 1 and 20 numbers", "parameters")
        rng, out = Random(seed), {}
        for name in sorted(raw):
            if not isinstance(name, str) or not _SLOT.fullmatch("{" + name + "}") or name == "answer":
                raise check.fail("Parameter names are lower-case words", "parameters")
            p = raw[name]
            if isinstance(p, Mapping):
                p = check.fields(p, ("min", "max"), ("exclude",), "parameter")
                low, high = check.integer(p["min"], -10 ** 9, 10 ** 9, "min"), check.integer(p["max"], -10 ** 9, 10 ** 9, "max")
                barred = set(check.sequence(p.get("exclude", ()), 0, 100, "exclude"))
                if high < low or high - low > 10 ** 6 or all(v in barred for v in range(low, min(high, low + 200) + 1)):
                    raise check.fail("A parameter needs a usable range", "parameters")
                value = rng.randint(low, high)
                while value in barred:
                    value = rng.randint(low, high)
                out[name] = value
            else:
                out[name] = check.number(rng.choice(check.sequence(p, 1, 100, "parameter")), -1e9, 1e9, "parameter")
        return out

    @staticmethod
    def _fill(text: Any, values: Mapping[str, Any], limit: int) -> str:
        """Replace ``{name}``; no format specifications, attributes or expressions."""
        def put(m: re.Match[str]) -> str:
            if m.group(1) not in values:
                raise check.fail("The text uses an unknown parameter", "prompt", parameter=m.group(1))
            v = values[m.group(1)]
            return f"{v:.12g}" if isinstance(v, float) else str(v)
        return _SLOT.sub(put, check.text(text, "prompt", limit))

    @classmethod
    def _fill_solution(cls, raw: Any, values: Mapping[str, Any]) -> dict[str, Any]:
        """Replace ``"$name"`` by its number and ``"-$name"`` by the negated number, at any depth of the arguments."""
        def put(v: Any, depth: int = 0) -> Any:
            if depth > 6:
                raise check.fail("Solution arguments are nested too deeply", "solution.args")
            if isinstance(v, str) and v.lstrip("-").startswith("$"):
                name = v.lstrip("-")[1:]
                if name not in values:
                    raise check.fail("The solution uses an unknown parameter", "solution.args", parameter=name[:40])
                return -values[name] if v.startswith("-") else values[name]
            if isinstance(v, Mapping):
                return {k: put(x, depth + 1) for k, x in v.items()}
            return [put(x, depth + 1) for x in v] if isinstance(v, (list, tuple)) else v
        spec = solution_spec(raw)
        return {**spec, "args": put(spec["args"])}


__all__ = ["ExerciseDesigner", "ItemRegistryPort"]

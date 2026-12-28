"""Goal refinement and feasibility of declared constraints.

Refinement follows goal-oriented requirements engineering (van Lamsweerde 2001): explicit AND/OR trees, nothing inferred.
Feasibility of the hard constraints is decided by the Verification subsystem's SMT solver in exact rational arithmetic; this
module only states the problem, shrinks an infeasible set to a minimal conflict and reports "unknown" when there is no
answer.  Trade-offs between stakeholders are left to Negotiation.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Optional

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from ..specification_types import BINDING_KINDS, Constraint, Content, SpecificationSettings
from ..utils.specification_helpers import bounds, finding, unit_scale

logger = get_logger("Specification Goal Model")
printer = PrettyPrinter()


class _Bound:
    """A named linear constraint in base units, from a declared constraint or from a measure with a metric name."""

    def __init__(self, name: str, terms: dict[str, Fraction], relation: str, value: Fraction, dimension: str, hard: bool, authority: Optional[str]) -> None:
        self.name, self.terms, self.relation, self.value = name, terms, relation, value
        self.dimension, self.hard, self.authority = dimension, hard, authority


class GoalConstraintModel:
    def __init__(self, settings: SpecificationSettings) -> None:
        self._s = settings

    # ------------------------------------------------------------------ goals
    def goals(self, content: Content) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Which goals are addressed by active binding requirements, through their AND/OR refinement."""
        goals = {g.id: g for g in content.goals}
        active = {r.id for r in content.requirements if r.kind in BINDING_KINDS and r.info_status != "rejected"}
        serving: dict[str, set[str]] = {g: set() for g in goals}
        out: list[dict[str, Any]] = []
        for r in content.requirements:
            for g in r.goal_ids:
                if g not in goals:
                    out.append(finding("unknown_goal", "major", f"Refers to goal {g}, which does not exist.", subject=r.id, definitive=True, related=(g,)))
                elif r.id in active:
                    serving[g].add(r.id)
        for g in content.goals:
            for child in g.children:
                if child not in goals and child not in {r.id for r in content.requirements}:
                    out.append(finding("unknown_goal_child", "major", f"Refinement refers to {child}, which does not exist.", subject=g.id, definitive=True, related=(child,)))
        state: dict[str, Optional[bool]] = {}

        def addressed(gid: str, path: tuple[str, ...]) -> bool:
            if gid in path:
                cycle = path[path.index(gid):]
                out.append(finding("refinement_cycle", "blocking", "Goals refine each other in a circle.", subject=min(cycle), related=cycle, definitive=True))
                return False
            if state.get(gid) is None:
                g = goals[gid]
                parts = [addressed(c, (*path, gid)) if c in goals else c in active for c in g.children]
                state[gid] = bool(serving[gid]) if not parts else (all(parts) if g.refinement == "and" else any(parts))
            return bool(state[gid])

        result = {gid: addressed(gid, ()) for gid in sorted(goals)}
        unique = list({f["id"]: f for f in out}.values())
        unique.extend(finding("unaddressed_goal", "major", "No active requirement serves this goal.", subject=gid, definitive=True, question="Which requirement makes this goal come true?")
                      for gid, ok in result.items() if not ok)
        return {"addressed": [g for g, ok in result.items() if ok], "not_addressed": [g for g, ok in result.items() if not ok]}, unique

    # ------------------------------------------------------------------ constraints
    def feasibility(self, content: Content) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """``not_applicable``, ``consistent_under_stated_assumptions``, ``proven_conflict`` or ``unknown``, with evidence."""
        problem, findings = self._problem(content)
        if findings:
            return {"status": "unknown", "reason": "the constraints mix dimensions", "constraints": len(problem)}, findings
        if not problem:
            return {"status": "not_applicable", "constraints": 0}, []
        hard = [b for b in problem if b.hard]
        status, model, reason = self._solve(hard)
        base = {"constraints": len(problem), "hard": len(hard), "solver": "verification"}
        if status == "unsat":
            core, minimal = self._core(hard)
            return {**base, "status": "proven_conflict", "conflict": core, "minimal": minimal, "authorities": sorted({b.authority for b in hard if b.name in core and b.authority})}, [
                finding("constraint_conflict", "blocking", "These hard constraints cannot all hold.", subject=core[0], related=core, method="solver", definitive=True,
                        question="Which of these constraints may change, and who decides that?")]
        if status == "unknown":
            return {**base, "status": "unknown", "reason": reason}, []
        result: dict[str, Any] = {**base, "status": "consistent_under_stated_assumptions", "example": model, "soft_conflicts": []}
        for soft in (b for b in problem if not b.hard):
            outcome, _, _ = self._solve([*hard, soft])
            if outcome != "sat":
                result["soft_conflicts"].append({"constraint": soft.name, "with_hard_constraints": "not_achievable" if outcome == "unsat" else "unknown"})
        if len([b for b in problem if not b.hard]) > 1 and not result["soft_conflicts"]:
            outcome, _, _ = self._solve(problem)
            if outcome != "sat":
                result["soft_conflicts"].append({"constraint": "all soft constraints together", "with_hard_constraints": "not_achievable" if outcome == "unsat" else "unknown"})
        return result, []

    def _problem(self, content: Content) -> tuple[list[_Bound], list[dict[str, Any]]]:
        rejected = {r.id for r in content.requirements if r.info_status == "rejected"}
        problem = [self._declared(c) for c in content.constraints if not (c.requirement_ids and set(c.requirement_ids) <= rejected)]
        for r in content.requirements:
            if r.id in rejected or r.kind not in BINDING_KINDS:
                continue
            for i, m in enumerate(r.measures):
                b = bounds(m) if m.metric else None
                if b is None:
                    continue
                dimension, low, high, low_open, high_open = b
                authority = next((s.authority for s in r.sources if s.authority), None)
                for relation, value in ((("gt" if low_open else "ge"), low), (("lt" if high_open else "le"), high)):
                    if value not in (float("inf"), float("-inf")):
                        problem.append(_Bound(f"{r.id}.{i}.{relation}", {str(m.metric): Fraction(1)}, relation, _fraction(value), dimension, True, authority))
        seen: dict[str, tuple[str, str]] = {}
        findings = []
        for b in problem:
            for metric in b.terms:
                name, dimension = seen.setdefault(metric, (b.name, b.dimension))
                if dimension != b.dimension:
                    findings.append(finding("dimension_mismatch", "blocking", f"'{metric}' is used with units of different dimensions ({dimension} and {b.dimension}).", subject=b.name, related=(name,), definitive=True,
                                            question=f"In which unit is '{metric}' expressed?"))
        return problem, findings

    @staticmethod
    def _declared(c: Constraint) -> _Bound:
        dimension, scale, offset = ("1", 1.0, 0.0) if c.unit is None else unit_scale(c.unit)
        # A sum of absolute temperatures has no meaning; a single one shifts by the offset of its unit.
        shift = offset * sum(k for _, k in c.terms)
        return _Bound(c.id, {m: _fraction(k) for m, k in c.terms}, c.relation, _fraction(c.value * scale + shift), dimension, c.hard, c.authority)

    def _solve(self, problem: Sequence[_Bound]) -> tuple[str, dict[str, float], str]:
        from src.agents.verification.solving import (REAL_SORT, NamedConstraint, SatisfiabilityVerifier, SolverRequest, TermOp, apply, real_val, symbol)
        from src.agents.verification.utils.verification_errors import VerificationError

        ops = {"le": TermOp.LE, "ge": TermOp.GE, "lt": TermOp.LT, "gt": TermOp.GT, "eq": TermOp.EQ}
        if not problem:
            return "sat", {}, ""
        named = []
        for b in problem:
            parts = [apply(TermOp.MUL, real_val(k), symbol(m, REAL_SORT)) for m, k in b.terms.items()]
            total = parts[0] if len(parts) == 1 else apply(TermOp.ADD, *parts)
            named.append(NamedConstraint(b.name, apply(ops[b.relation], total, real_val(b.value))))
        try:
            result = SatisfiabilityVerifier().check(SolverRequest(constraints=tuple(named), timeout_seconds=self._s.feasibility.solver_timeout_seconds, produce_model=True))
        except VerificationError as exc:                # no backend installed, or it failed: no answer, never a guess
            logger.warning("Constraint solver unavailable | type=%s", type(exc).__name__)
            return "unknown", {}, "solver_unavailable"
        if result.status.value == "satisfiable":
            return "sat", {str(k): float(Fraction(str(v))) for k, v in (result.model or {}).items() if _is_rational(v)}, ""
        return ("unsat", {}, "") if result.status.value == "unsatisfiable" else ("unknown", {}, result.unknown_reason or "unknown")

    def _core(self, problem: Sequence[_Bound]) -> tuple[list[str], bool]:
        """Deletion-based minimal conflict; ``False`` when the check limit was reached first."""
        core, checks = list(problem), 0
        for item in list(problem):
            if checks >= self._s.feasibility.max_core_checks:
                return [b.name for b in core], False
            rest = [b for b in core if b is not item]
            checks += 1
            if rest and self._solve(rest)[0] == "unsat":
                core = rest
        return [b.name for b in core], True


def _fraction(value: float) -> Fraction:
    """The decimal a person wrote, not the binary float next to it (0.1 is 1/10)."""
    return Fraction(repr(float(value)))


def _is_rational(value: Any) -> bool:
    try:
        Fraction(str(value))
        return True
    except (ValueError, ZeroDivisionError):
        return False


__all__ = ["GoalConstraintModel"]

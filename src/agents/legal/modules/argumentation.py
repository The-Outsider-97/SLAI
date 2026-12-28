"""Defeasible application of norms to facts, with a trace for every step.

A bounded subset of defeasible logic (Prakken & Sartor 2015; Governatori et al. 2005): strict and defeasible rules, defeaters,
undercutting exceptions and explicit priorities, propositional and without recursion.  Three things matter more than reach:
an unknown fact is not a false one, contradictory norms never let anything else follow, and a priority counts only when it is
stated with a source or accepted by the jurisdiction profile.  The Reasoning agent has no solver with these semantics; its
certainty-weighted forward chaining would treat an unknown exception as absent.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

from ..legal_types import Condition, Fact, Norm, Priority

TRUE, FALSE, UNKNOWN, CONFLICTED = "supported", "contradicted", "undetermined", "conflicted"
_RANK = {"evidenced": 3, "asserted": 2, "assumed": 1, "disputed": 0}


class Theory:
    """Facts, applicable norms and accepted priorities of one question. Evaluation is memoised and deterministic."""

    def __init__(self, facts: Sequence[Fact], norms: Sequence[Norm], priorities: Iterable[Priority]) -> None:
        self._facts: dict[str, list[Fact]] = defaultdict(list)
        for f in facts:
            self._facts[f.predicate].append(f)
        self._norms = {n.norm_id: n for n in sorted(norms, key=lambda n: n.norm_id)}
        self._by_subject: dict[str, list[Norm]] = defaultdict(list)
        for n in self._norms.values():
            self._by_subject[n.subject].append(n)
        self.ignored_priorities, self._beats = self._acyclic([p for p in priorities if p.superior in self._norms and p.inferior in self._norms])
        self._circular = self._circular_subjects()
        self._subjects: dict[str, dict[str, Any]] = {}
        self._rules: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ structure
    @staticmethod
    def _acyclic(priorities: Sequence[Priority]) -> tuple[list[Priority], dict[tuple[str, str], Priority]]:
        """Priorities that contradict each other in a circle settle nothing, so all of them are set aside."""
        graph: dict[str, set[str]] = defaultdict(set)
        for p in priorities:
            graph[p.superior].add(p.inferior)
        cyclic = {node for component in _components(graph) if len(component) > 1 for node in component}
        dropped = [p for p in priorities if p.superior in cyclic and p.inferior in cyclic]
        return dropped, {(p.superior, p.inferior): p for p in priorities if p not in dropped}

    def _needs(self, norm: Norm) -> set[str]:
        out = set()
        for c in (*norm.conditions, *(e.condition for e in norm.exceptions)):
            if c.predicate.startswith("violated:"):
                target = self._norms.get(c.predicate[9:])
                if target is not None:
                    out.add(target.subject)
                    if target.performance:
                        out.add(f"fact:{target.performance}")
            else:
                out.add(f"fact:{c.predicate}")
        return out

    def _circular_subjects(self) -> set[str]:
        graph = {s: set().union(*(self._needs(n) for n in norms)) for s, norms in self._by_subject.items()}
        return {s for component in _components(graph) if len(component) > 1 for s in component} | {s for s, need in graph.items() if s in need}

    # ------------------------------------------------------------------ facts
    def value(self, predicate: str) -> dict[str, Any]:
        """Truth of a predicate from facts and constitutive norms: status, value, basis and where it came from."""
        given = self._facts.get(predicate, [])
        derived = self.subject(f"fact:{predicate}") if f"fact:{predicate}" in self._by_subject else None
        firm = [f for f in given if f.basis != "disputed"]
        values = {repr(f.value): f.value for f in given}
        out: dict[str, Any] = {"predicate": predicate, "facts": [f.fact_id for f in given], "norms": [] if derived is None else derived["because_of"], "basis": None, "value": None, "unit": None}
        if len(values) > 1:
            return {**out, "status": CONFLICTED, "reason": "facts contradict each other"}
        if given and not firm:
            return {**out, "status": CONFLICTED, "reason": "the fact is disputed", "value": given[0].value}
        if derived is not None and derived["status"] == CONFLICTED:
            return {**out, "status": CONFLICTED, "reason": "norms contradict each other about this"}
        if derived is not None and derived["status"] == TRUE:
            held = derived["position"][1]
            if firm and firm[0].value is not held:
                return {**out, "status": CONFLICTED, "reason": "a stated fact contradicts what the norms establish"}
            return {**out, "status": TRUE if held else FALSE, "value": held, "basis": derived["basis"], "reason": "follows from a norm"}
        if firm:
            best = max(firm, key=lambda f: _RANK[f.basis])
            status = (TRUE if best.value else FALSE) if isinstance(best.value, bool) else TRUE
            return {**out, "status": status, "value": best.value, "unit": best.unit, "basis": best.basis, "reason": "stated fact"}
        return {**out, "status": UNKNOWN, "reason": "nothing is known about this" if derived is None else "the norms do not settle this"}

    def condition(self, c: Condition) -> dict[str, Any]:
        if c.predicate.startswith("violated:"):
            status, basis = self._violated(c.predicate[9:])
        else:
            v = self.value(c.predicate)
            status, basis = v["status"], v["basis"]
            if c.op is not None and status in (TRUE, FALSE):
                status = self._compare(c, v)
        if c.negated:
            status = {TRUE: FALSE, FALSE: TRUE}.get(status, status)
        return {"condition": c.show(), "predicate": c.predicate, "status": status, "basis": basis}

    @staticmethod
    def _compare(c: Condition, v: Mapping[str, Any]) -> str:
        left, right = v["value"], c.value
        if isinstance(left, bool) or isinstance(right, bool) or isinstance(left, str) or isinstance(right, str):
            if type(left) is not type(right):
                return UNKNOWN
            return (TRUE if left == right else FALSE) if c.op == "eq" else (TRUE if left != right else FALSE) if c.op == "ne" else UNKNOWN
        if (c.unit is None) != (v["unit"] is None):
            return UNKNOWN                              # "10" and "10 m" cannot be compared
        if c.unit is not None and c.unit != v["unit"]:
            converted = _convert(float(left), str(v["unit"]), c.unit)
            if converted is None:
                return UNKNOWN
            left = converted
        left, right = float(f"{left:.12g}"), float(f"{right:.12g}")      # type: ignore[str-format]  # unit conversion rounds in binary
        result = {"eq": left == right, "ne": left != right, "lt": left < right, "le": left <= right, "gt": left > right, "ge": left >= right}[str(c.op)]
        return TRUE if result else FALSE

    # ------------------------------------------------------------------ rules
    def rule(self, norm: Norm) -> dict[str, Any]:
        """State of one norm: ``fires``, ``blocked``, ``open`` (something is unknown) or ``contested``."""
        if norm.norm_id in self._rules:
            return self._rules[norm.norm_id]
        conds = [self.condition(c) for c in norm.conditions]
        excs = [{**self.condition(e.condition), "burden": e.burden, "source": e.source} for e in norm.exceptions]
        missing = [c["condition"] for c in conds if c["status"] == UNKNOWN]
        presumed: list[str] = []
        state = "fires"
        if any(c["status"] == FALSE for c in conds):
            state = "blocked"
        elif any(e["status"] == TRUE for e in excs):
            state = "blocked"
        elif any(c["status"] == CONFLICTED for c in conds) or any(e["status"] == CONFLICTED for e in excs):
            state = "contested"
        else:
            for e in excs:
                if e["status"] == UNKNOWN:
                    if e["burden"] == "opponent":
                        presumed.append(f"{e['condition']} is presumed absent ({e['source']})")
                    else:
                        missing.append(e["condition"])
            if missing:
                state = "open"
        bases = [c["basis"] for c in conds if c["basis"]] + [e["basis"] for e in excs if e["basis"]]
        out = {"norm_id": norm.norm_id, "state": state, "conditions": conds, "exceptions": excs, "missing": missing, "presumptions": presumed,
               "basis": min(bases, key=lambda b: _RANK[b]) if bases else None, "strength": norm.strength}
        self._rules[norm.norm_id] = out
        return out

    # ------------------------------------------------------------------ conclusions
    def subject(self, subject: str) -> dict[str, Any]:
        """What the norms about one subject amount to, with arguments for and against."""
        if subject in self._subjects:
            return self._subjects[subject]
        norms = self._by_subject.get(subject, [])
        base: dict[str, Any] = {"subject": subject, "because_of": [], "against": [], "missing": [], "presumptions": [], "basis": None, "position": None, "text": None, "settled_by": []}
        if subject in self._circular:
            out = {**base, "status": UNKNOWN, "reason": "the norms define this in terms of itself", "missing": []}
            self._subjects[subject] = out
            return out
        rows = [(n, self.rule(n)) for n in norms]
        makers = [(n, r) for n, r in rows if n.strength != "defeater"]
        results = [self._position(n, r, rows) for n, r in makers if r["state"] == "fires"]
        won = [x for x in results if x["status"] == TRUE]
        if won:
            best = self._strongest(won)
            out = {**base, **best}
        elif any(x["status"] == CONFLICTED for x in results):
            conflict = [x for x in results if x["status"] == CONFLICTED]
            out = {**base, "status": CONFLICTED, "reason": "applicable norms oppose each other and no accepted priority settles it", "because_of": sorted({i for x in conflict for i in x["because_of"]}),
                   "against": sorted({i for x in conflict for i in x["against"]})}
        elif any(x["status"] == UNKNOWN for x in results):
            out = {**base, **next(x for x in results if x["status"] == UNKNOWN)}
        elif any(r["state"] == "contested" for _, r in makers):
            out = {**base, "status": CONFLICTED, "reason": "it rests on facts that are disputed or contradict each other", "because_of": [n.norm_id for n, r in makers if r["state"] == "contested"]}
        elif any(r["state"] == "open" for _, r in makers):
            opened = [(n, r) for n, r in makers if r["state"] == "open"]
            out = {**base, "status": UNKNOWN, "reason": "facts are missing", "because_of": [n.norm_id for n, _ in opened], "missing": sorted({m for _, r in opened for m in r["missing"]}),
                   "text": opened[0][0].show() if len(opened) == 1 else None}
        else:
            out = {**base, "status": "not_derived", "reason": "no norm about this applies to the stated facts", "against": [n.norm_id for n, _ in makers]}
        self._subjects[subject] = out
        return out

    def _position(self, norm: Norm, state: Mapping[str, Any], rows: Sequence[tuple[Norm, Mapping[str, Any]]]) -> dict[str, Any]:
        """One firing norm against everything that opposes it (team defeat: an ally may beat the opponent)."""
        allies = [n for n, r in rows if n.position == norm.position and r["state"] == "fires" and n.strength != "defeater"]
        settled, open_threats, beaten = [], [], []
        status = TRUE
        for other, r in rows:
            if r["state"] == "blocked" or not other.opposes(norm):
                continue
            edge = next((self._beats[(a.norm_id, other.norm_id)] for a in allies if (a.norm_id, other.norm_id) in self._beats), None)
            stronger = edge is not None or (other.strength != "strict" and any(a.strength == "strict" for a in allies))
            if stronger:
                settled.append({"over": other.norm_id, "principle": edge.principle if edge else "strict_rule", "source": edge.source if edge else "a strict norm prevails over a defeasible one"})
            elif r["state"] == "fires":
                loses = (other.strength == "strict" and norm.strength != "strict") or all((other.norm_id, a.norm_id) in self._beats for a in allies)
                beaten.append((other.norm_id, loses))
            else:
                open_threats.append((other.norm_id, r["missing"]))
        out = {"because_of": sorted(a.norm_id for a in allies), "against": sorted(i for i, _ in beaten) + sorted(i for i, _ in open_threats), "settled_by": settled, "position": norm.position, "text": norm.show(),
               "basis": state["basis"], "presumptions": list(state["presumptions"]), "missing": sorted({m for _, ms in open_threats for m in ms}), "strict": norm.strength == "strict"}
        if any(loses for _, loses in beaten):
            status, out["reason"] = "defeated", "a prevailing norm points the other way"
        elif beaten:
            status, out["reason"] = CONFLICTED, "an opposing norm applies as well"
        elif open_threats:
            status, out["reason"] = UNKNOWN, "an opposing norm may apply, depending on what is missing"
        else:
            out["reason"] = "the norm applies and nothing opposes it" if not settled else "the norm applies and prevails over what opposes it"
        return {**out, "status": status}

    @staticmethod
    def _strongest(won: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """A duty says more than a permission in the same direction; then strict before defeasible, then by norm id."""
        order = {"must": 0, "is": 0, "may": 1}
        return min(won, key=lambda x: (order[x["position"][0]], not x["strict"], x["because_of"]))

    # ------------------------------------------------------------------ performance
    def _violated(self, norm_id: str) -> tuple[str, Optional[str]]:
        norm = self._norms.get(norm_id)
        if norm is None or norm.kind not in ("obligation", "prohibition"):
            return UNKNOWN, None
        duty = self.subject(norm.subject)
        if duty["status"] in ("not_derived", "defeated"):
            return FALSE, duty["basis"]
        if duty["status"] != TRUE or norm.performance is None:
            return (CONFLICTED if duty["status"] == CONFLICTED else UNKNOWN), None
        if duty["position"] != norm.position:
            return FALSE, duty["basis"]
        done = self.value(norm.performance)
        if done["status"] not in (TRUE, FALSE):
            return done["status"], None
        breach = (done["status"] == FALSE) == (norm.kind == "obligation")
        return (TRUE if breach else FALSE), done["basis"]

    def performance(self, norm: Norm) -> str:
        """``performed``, ``breached`` or ``unknown``; having a duty says nothing about having performed it."""
        status, _ = self._violated(norm.norm_id)
        return {TRUE: "breached", FALSE: "performed"}.get(status, "unknown") if norm.performance else "unknown"

    def conclusions(self) -> list[dict[str, Any]]:
        """Every subject in a fixed order, with the trace of the norms about it."""
        out = []
        for subject in sorted(self._by_subject):
            result = self.subject(subject)
            trace = [self.rule(n) for n in self._by_subject[subject]] if subject not in self._circular else []
            duties = [n for n in self._by_subject[subject] if result["status"] == TRUE and n.norm_id in result["because_of"] and n.kind in ("obligation", "prohibition")]
            out.append({**result, "trace": trace, "performance": self.performance(duties[0]) if duties else None,
                        "claimable_by": sorted({n.counterparty for n in duties if n.counterparty})})
        return out


def _components(graph: Mapping[str, Iterable[str]]) -> list[set[str]]:
    """Strongly connected components (iterative Tarjan), in a deterministic order."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    held: set[str] = set()
    out: list[set[str]] = []
    for root in sorted(graph):
        if root in index:
            continue
        work = [(root, iter(sorted(graph.get(root, ()))))]
        index[root] = low[root] = len(index)
        stack.append(root)
        held.add(root)
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is None:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    component = set()
                    while True:
                        item = stack.pop()
                        held.discard(item)
                        component.add(item)
                        if item == node:
                            break
                    out.append(component)
            elif child not in index:
                index[child] = low[child] = len(index)
                stack.append(child)
                held.add(child)
                work.append((child, iter(sorted(graph.get(child, ())))))
            elif child in held:
                low[node] = min(low[node], index[child])
    return out


def _convert(value: float, source: str, target: str) -> Optional[float]:
    from src.agents.stem.units.unit_system import UnitSystem

    try:
        return float(UnitSystem().convert(value, source, target))
    except Exception:                                    # unknown or incompatible unit: the comparison has no answer
        return None


__all__ = ["CONFLICTED", "FALSE", "TRUE", "Theory", "UNKNOWN"]

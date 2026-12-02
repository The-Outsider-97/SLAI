"""Coalition structure generation and payoff division for a caller-supplied characteristic function.

Input is an explicit list of admissible coalitions with values (``members``, ``value``).  Nothing is
inferred: a coalition that is not listed cannot form, and a party may always stay alone with value 0
unless its singleton is listed.  The value of a coalition is never derived from preferences here.

Structure
---------
* **Exact** -- dynamic programming over subsets (Yeh, 1986; Rahwan et al., 2015 survey) when the
  party count is at most ``coalition.exact_limit`` and ``3 ** n`` is within ``coalition.max_nodes``.
  The optimum is then proved and ``optimal`` is true.
* **Heuristic** -- otherwise a greedy disjoint selection by value per member, labelled
  ``optimal=False``.  The reported ``upper_bound`` is ``sum_i max_{S contains i} v(S) / |S|``: every
  coalition's value equals the sum of its members' per-member shares, each at most that member's best
  share, so no structure can exceed it.  This is a valid but generally loose bound; the
  Sandholm et al. (1999) quality guarantee is *not* claimed.

Payoff rules (per formed coalition ``S`` with surplus ``v(S) - sum_i v({i})``)
* ``equal_surplus`` -- standalone value plus an equal share of the surplus;
* ``proportional``  -- value split in proportion to standalone values (equal when all are zero);
* ``shapley``       -- Shapley (1953) value; needs the value of every sub-coalition and at most
  ``MAX_SHAPLEY_MEMBERS`` members.

``blocking`` lists listed coalitions whose members would jointly obtain more by leaving the chosen
division: an empty list means stable against *listed* coalitions only.
"""
from __future__ import annotations

__version__ = "2.4.0"

import math

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import fsum
from typing import Any

from ..negotiation_types import NegotiationSettings
from ..utils.negotiation_errors import NegotiationBudgetError, NegotiationUtilityError
from ..utils.negotiation_helpers import EPSILON, fields, identifier, number, one_of, sequence

MAX_SHAPLEY_MEMBERS = 10
_RULES = ("equal_surplus", "proportional", "shapley")


@dataclass(frozen=True)
class CoalitionResult:
    structure: tuple[tuple[tuple[str, ...], float, Mapping[str, float]], ...]
    total_value: float
    optimal: bool
    method: str
    upper_bound: float
    rule: str
    blocking: tuple[tuple[str, ...], ...]
    nodes: int

    def projection(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "optimal": self.optimal,
            "total_value": self.total_value,
            "upper_bound": self.upper_bound,
            "optimality_gap_at_most": max(0.0, self.upper_bound - self.total_value),
            "rule": self.rule,
            "coalitions": [{"members": list(m), "value": v, "payoffs": dict(p)} for m, v, p in self.structure],
            "blocking_listed_coalitions": [list(b) for b in self.blocking],
            "stable_against_listed_coalitions": not self.blocking,
            "nodes": self.nodes,
            "recommendation_only": True,
        }


class CoalitionEngine:
    def __init__(self, settings: NegotiationSettings) -> None:
        self._cfg = settings.coalition

    # ------------------------------------------------------------------ input
    def _parse(self, parties: Any, coalitions: Any) -> tuple[tuple[str, ...], dict[int, float]]:
        names = tuple(sorted(identifier(p, "party") for p in sequence(parties, 2, self._cfg.max_parties, "parties")))
        if len(set(names)) != len(names):
            raise NegotiationUtilityError("Duplicate party")
        bit = {n: 1 << k for k, n in enumerate(names)}
        values: dict[int, float] = {}
        for entry in sequence(coalitions, 0, 1 << min(len(names), 16), "coalitions"):
            fields(entry, ["members", "value"], (), "coalition")
            members = sequence(entry["members"], 1, len(names), "members")
            if not set(members) <= set(bit) or len(set(members)) != len(members):
                raise NegotiationUtilityError("Coalition members must be distinct, known parties")
            mask = sum(bit[m] for m in members)
            if mask in values:
                raise NegotiationUtilityError("Duplicate coalition")
            values[mask] = number(entry["value"], -1e12, 1e12, "value")
        for n in names:
            values.setdefault(bit[n], 0.0)
        return names, values

    # ------------------------------------------------------------------ structure
    def _exact(self, count: int, values: Mapping[int, float]) -> tuple[list[int], float, int]:
        full = (1 << count) - 1
        best: dict[int, tuple[float, int]] = {0: (0.0, 0)}
        nodes = 0
        for mask in range(1, full + 1):
            low = mask & -mask
            rest = mask ^ low
            sub = rest
            choice: tuple[float, int] | None = None
            while True:
                part = sub | low
                nodes += 1
                if part in values:
                    total = values[part] + best[mask ^ part][0]
                    if choice is None or total > choice[0] + EPSILON:
                        choice = (total, part)
                if sub == 0:
                    break
                sub = (sub - 1) & rest
            best[mask] = choice if choice is not None else (0.0, 0)
        chosen, mask = [], full
        while mask:
            part = best[mask][1]
            chosen.append(part)
            mask ^= part
        return chosen, best[full][0], nodes

    @staticmethod
    def _greedy(count: int, values: Mapping[int, float]) -> list[int]:
        order = sorted(values, key=lambda m: (-values[m] / m.bit_count(), m))
        used, chosen = 0, []
        for mask in order:
            if not mask & used and values[mask] > 0:
                chosen.append(mask)
                used |= mask
        for k in range(count):
            if not (used >> k) & 1:
                chosen.append(1 << k)
                used |= 1 << k
        return chosen

    @staticmethod
    def _bound(count: int, values: Mapping[int, float]) -> float:
        share = [max(v / m.bit_count() for m, v in values.items() if (m >> k) & 1) for k in range(count)]
        return fsum(share)

    # ------------------------------------------------------------------ payoffs
    @staticmethod
    def _members(mask: int, names: Sequence[str]) -> list[int]:
        return [k for k in range(len(names)) if (mask >> k) & 1]

    def _divide(self, mask: int, names: Sequence[str], values: Mapping[int, float], rule: str) -> dict[str, float]:
        members = self._members(mask, names)
        alone = {k: values.get(1 << k, 0.0) for k in members}
        total = values[mask]
        if len(members) == 1:
            return {names[members[0]]: total}
        if rule == "shapley":
            if len(members) > MAX_SHAPLEY_MEMBERS:
                raise NegotiationBudgetError("Coalition too large for an exact Shapley value", context={"maximum": MAX_SHAPLEY_MEMBERS})
            payoff = {k: 0.0 for k in members}
            n = len(members)
            for k in members:
                others = [m for m in members if m != k]
                for r in range(n):
                    weight = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                    for group in combinations(others, r):
                        without = sum(1 << m for m in group)
                        with_k = without | (1 << k)
                        if with_k not in values or (without and without not in values):
                            raise NegotiationUtilityError("Shapley value needs every sub-coalition value")
                        payoff[k] += weight * (values[with_k] - (values[without] if without else 0.0))
            return {names[k]: v for k, v in payoff.items()}
        if rule == "proportional":
            base = fsum(alone.values())
            if base > EPSILON and all(v >= 0 for v in alone.values()):
                return {names[k]: total * alone[k] / base for k in members}
            return {names[k]: total / len(members) for k in members}
        surplus = total - fsum(alone.values())
        return {names[k]: alone[k] + surplus / len(members) for k in members}

    # ------------------------------------------------------------------ public
    def form(self, parties: Any, coalitions: Any, rule: str | None = None) -> CoalitionResult:
        rule = one_of(rule or self._cfg.default_rule, _RULES, "payoff rule")
        names, values = self._parse(parties, coalitions)
        count = len(names)
        exact = count <= self._cfg.exact_limit and 3**count <= self._cfg.max_nodes
        if exact:
            chosen, total, nodes = self._exact(count, values)
            method = "exact_subset_dynamic_programming"
        else:
            chosen, nodes = self._greedy(count, values), 0
            total = fsum(values[m] for m in chosen)
            method = "greedy_value_per_member"
        structure = []
        payoffs: dict[str, float] = {}
        for mask in sorted(chosen):
            split = self._divide(mask, names, values, rule)
            payoffs.update(split)
            structure.append((tuple(names[k] for k in self._members(mask, names)), values[mask], split))
        blocking = tuple(
            tuple(names[k] for k in self._members(mask, names))
            for mask in sorted(values)
            if mask.bit_count() > 1 and fsum(payoffs[names[k]] for k in self._members(mask, names)) + 1e-7 < values[mask]
        )
        return CoalitionResult(tuple(structure), total, exact, method, self._bound(count, values), rule, blocking, nodes)


__all__ = ["CoalitionEngine", "CoalitionResult", "MAX_SHAPLEY_MEMBERS"]

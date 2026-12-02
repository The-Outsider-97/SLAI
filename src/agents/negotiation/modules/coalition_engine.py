"""Evaluate an explicitly supplied transferable-utility partition and allocation."""

from math import fsum, isclose
from ..utils.negotiation_helpers import fields, identifier, number, sequence
from ..utils.negotiation_errors import NegotiationError


def evaluate_partition(parties, groups):
    covered = set()
    rational = True
    for group in sequence(groups, 1, len(parties)):
        fields(group, ["members", "value", "allocation", "outside"])
        members = sequence(group["members"], 1, len(parties))
        unique = set(map(identifier, members))
        if len(unique) != len(members) or covered & unique or not unique <= set(parties):
            raise NegotiationError("Invalid coalition partition")
        covered.update(unique)
        allocation = fields(group["allocation"], unique)
        outside = fields(group["outside"], unique)
        payoffs = {p: number(allocation[p], 0, 1e12) for p in members}
        value = number(group["value"], 0, 1e12)
        if not isclose(fsum(payoffs.values()), value, rel_tol=0, abs_tol=1e-9):
            raise NegotiationError("Allocation exceeds or leaves unallocated coalition value")
        floors = {p: number(outside[p], 0, 1e12) for p in members}
        rational &= all(payoffs[p] >= floors[p] for p in members)
    if covered != set(parties):
        raise NegotiationError("Partition must cover every participant")
    return {"individually_rational": rational, "consent": "unrequested", "transferable": True}


def search_partition(parties, values, outside, budget):
    """Bounded set-partition search over declared feasible transferable coalitions."""
    fields(outside, parties)
    floors = {p: number(outside[p], 0, 1e12) for p in parties}
    options = []
    seen = set()
    for entry in sequence(values, 1, (1 << len(parties)) - 1):
        fields(entry, ["members", "value"])
        members = tuple(map(identifier, sequence(entry["members"], 1, len(parties))))
        key = frozenset(members)
        if len(key) != len(members) or not key <= floors.keys() or key in seen:
            raise NegotiationError("Invalid coalition value model")
        seen.add(key)
        value = number(entry["value"], 0, 1e12)
        surplus = value - fsum(floors[p] for p in members)
        if surplus >= 0:
            options.append((key, value, {p: floors[p] + surplus / len(members) for p in members}))
    best, best_score = None, -1
    pending = [(frozenset(parties), [], 0.0)]
    visited = 0
    while pending and visited < budget:
        remaining, path, score = pending.pop()
        visited += 1
        if not remaining:
            if score > best_score:
                best, best_score = path, score
            continue
        pivot = min(remaining)
        for group, value, allocation in options:
            if pivot in group and group <= remaining:
                pending.append(
                    (
                        remaining - group,
                        path + [{"members": sorted(group), "allocation": allocation}],
                        score + value,
                    )
                )
    return {
        "partition": best,
        "value": best_score if best is not None else None,
        "nodes_checked": visited,
        "exhaustive": not pending,
        "consent": "unrequested",
    }

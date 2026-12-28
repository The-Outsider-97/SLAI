"""Trace links from source to evidence, bounded traversal, and coverage with explicit denominators.

Forward and backward traceability follow Gotel & Finkelstein (1994): every requirement can be followed back to the words it
came from and forward to criteria, artifacts and evidence.  Evidence is bound to the digest of the criterion *and* its
requirement, so a changed requirement makes earlier evidence stale by itself.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional, Protocol

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from .specification_types import ACYCLIC_LINKS, BINDING_KINDS, Content, Criterion, Requirement, SpecificationSettings
from .utils.specification_errors import SpecificationDependencyError, TraceabilityError
from .utils.specification_helpers import digest, finding

logger = get_logger("Specification Traceability")
printer = PrettyPrinter()


class EvidencePort(Protocol):
    """Looks up a test, analysis or inspection result in a store that callers of this agent cannot write to."""

    def lookup(self, artifact_id: str) -> Optional[Mapping[str, Any]]: ...


class ProvenanceEvidencePort:
    """Evidence registered with the Provenance agent.

    The producer registers an artifact whose metadata holds ``criterion_digest`` and either ``outcome`` (``passed`` or
    ``failed``) or ``observed_value`` with ``observed_unit``.
    """

    def __init__(self, provenance: Any) -> None:
        if not callable(getattr(provenance, "get_provenance", None)):
            raise SpecificationDependencyError("Provenance binding lacks get_provenance()")
        self._provenance = provenance

    def lookup(self, artifact_id: str) -> Optional[Mapping[str, Any]]:
        try:
            record = self._provenance.get_provenance(artifact_id)
        except Exception as exc:                        # unknown artifact, or the store failed: either way no evidence
            logger.warning("Evidence lookup failed | type=%s", type(exc).__name__)
            return None
        entity = record.get("entity", record) if isinstance(record, Mapping) else {}
        metadata = entity.get("metadata") if isinstance(entity, Mapping) else None
        return {"digest": entity.get("digest"), **metadata} if isinstance(metadata, Mapping) else None


def criterion_digest(criterion: Criterion, requirement: Requirement) -> str:
    """What evidence must quote: the criterion and the meaning of its requirement, without administrative fields."""
    r = requirement
    return digest({"criterion": {k: v for k, v in criterion.to_dict().items() if k != "evidence"}, "statement": r.statement, "modality": r.modality,
                   "conditions": [dict(c) for c in r.conditions], "measures": [m for m in r.to_dict()["measures"]]})


class Traceability:
    def __init__(self, settings: SpecificationSettings, evidence: Optional[EvidencePort] = None) -> None:
        self._s, self._evidence = settings, evidence

    @property
    def evidence_bound(self) -> bool:
        return self._evidence is not None

    # ------------------------------------------------------------------ graph
    @staticmethod
    def edges(content: Content) -> list[tuple[str, str, str]]:
        """All relations as ``(from, type, to)``: declared links plus the ones held inside the items."""
        out = [(x.source, x.type, x.target) for x in content.links]
        for r in content.requirements:
            out += [(r.id, "depends_on", d) for d in r.depends_on] + [(r.id, "derives_from", d) for d in r.derived_from] + [(r.id, "satisfies", g) for g in r.goal_ids]
            out += [(r.id, "derives_from", d) for d in dict.fromkeys(s.document_id for s in r.sources)]
        out += [(c.id, "verifies", c.requirement_id) for c in content.criteria]
        out += [(child, "refines", g.id) for g in content.goals for child in g.children]
        out += [(c.id, "constrains", r) for c in content.constraints for r in c.requirement_ids]
        return list(dict.fromkeys(out))

    def check(self, content: Content) -> list[dict[str, Any]]:
        """Orphans, dangling references and cycles in relations that must not be circular."""
        out: list[dict[str, Any]] = []
        internal = {x.id for g in (content.requirements, content.goals, content.constraints, content.criteria) for x in g}
        edges = self.edges(content)
        for source, kind, target in edges:
            if kind in ("depends_on", "refines", "verifies", "constrains", "satisfies", "conflicts_with"):
                missing = [x for x in (source, target) if x not in internal]
                if missing:
                    out.append(finding("dangling_reference", "major", f"{kind} refers to {missing[0]}, which does not exist here.", subject=source, related=missing, definitive=True))
        for r in content.requirements:
            if not r.sources and not r.derived_from and r.info_status not in ("assumed", "rejected"):
                out.append(finding("untraced_requirement", "major", "No source or parent requirement.", subject=r.id, definitive=True, question="Where does this requirement come from?"))
        for kind in sorted({e[1] for e in edges}):
            cycle = _cycle([(s, t) for s, k, t in edges if k == kind])
            if cycle and kind in ACYCLIC_LINKS:
                out.append(finding("invalid_cycle", "blocking", f"'{kind}' relations form a circle.", subject=min(cycle), related=cycle, definitive=True))
            elif cycle and kind == "depends_on":
                out.append(finding("dependency_cycle", "minor", "These requirements depend on each other; they can only be planned together.", subject=min(cycle), related=cycle, definitive=True))
        return out

    def trace(self, content: Content, start: str, direction: str, depth: Optional[int] = None, evidence: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
        """Breadth-first walk. ``upstream`` leads to sources and goals, ``downstream`` to criteria, artifacts and dependants."""
        limit = min(depth or self._s.limits.max_trace_depth, self._s.limits.max_trace_depth)
        edges = self.edges(content) + [(e["artifact_id"], "evidences", e["criterion_id"]) for e in evidence]
        known = {x for s, _, t in edges for x in (s, t)} | {r.id for r in content.requirements} | {g.id for g in content.goals}
        if start not in known:
            raise TraceabilityError("Nothing in this specification has that identifier")
        up_kinds = {"derives_from", "satisfies", "refines", "depends_on", "verifies", "constrains", "evidences"}
        neighbours: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for s, k, t in edges:
            if (k in up_kinds) == (direction == "upstream"):
                neighbours[s].append((k, t))
            else:
                neighbours[t].append((k, s))
        seen, queue, path, cut = {start: 0}, deque([start]), [], False
        while queue:
            node = queue.popleft()
            for kind, nxt in sorted(neighbours[node]):
                if seen[node] >= limit:
                    cut = True
                    continue
                path.append({"from": node, "type": kind, "to": nxt})
                if nxt not in seen:
                    seen[nxt] = seen[node] + 1
                    queue.append(nxt)
        return {"start": start, "direction": direction, "nodes": [{"id": n, "distance": d} for n, d in seen.items() if n != start], "links": path, "truncated": cut}

    # ------------------------------------------------------------------ evidence
    def assess(self, criterion: Criterion, requirement: Requirement, records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
        """State of one criterion. Only a trusted artifact that quotes the current digest can make it passed or failed."""
        from .modules.acceptance_criteria import measure_holds

        current, claims, stale, results = criterion_digest(criterion, requirement), 0, 0, []
        for item in records:
            if item["criterion_id"] != criterion.id:
                continue
            found = self._evidence.lookup(item["artifact_id"]) if self._evidence is not None else None
            if found is None:
                claims += 1
            elif found.get("criterion_digest") != current:
                stale += 1
            else:
                results.append((item["artifact_id"], _outcome(criterion, found, measure_holds)))
        outcomes = {o for _, o in results}
        status = ("failed" if "failed" in outcomes else "passed" if outcomes == {"passed"} else "unreadable" if results else "stale" if stale else "unconfirmed" if claims else "missing")
        return {"criterion_id": criterion.id, "requirement_id": requirement.id, "status": status, "criterion_digest": current, "artifacts": [a for a, _ in results],
                "stale": stale, "unconfirmed": claims}

    # ------------------------------------------------------------------ coverage
    def coverage(self, content: Content, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Separate measures, each with numerator, denominator and what is missing. There is deliberately no total score."""
        active = [r for r in content.requirements if r.kind in BINDING_KINDS and r.info_status != "rejected"]
        by_req: dict[str, list[Criterion]] = defaultdict(list)
        for c in content.criteria:
            by_req[c.requirement_id].append(c)
        states = [self.assess(c, r, records) for r in active for c in by_req[r.id]]
        by_state: dict[str, list[str]] = defaultdict(list)
        for s in states:
            by_state[s["requirement_id"]].append(s["status"])
        statements = [(d["document_id"], tuple(span)) for d in content.documents for span in d["binding_statements"] or ()]
        anchored = {(s.document_id, (s.start, s.end)) for r in content.requirements if r.info_status != "rejected" for s in r.sources}
        verified = [r.id for r in active if by_state[r.id] and all(x == "passed" for x in by_state[r.id]) and all(c.complete for c in by_req[r.id])]
        ready = [r.id for r in active if any(c.complete for c in by_req[r.id])]
        confirmed = [s["criterion_id"] for s in states if s["status"] in ("passed", "failed")]
        return {
            "requirements_coverage": _ratio([f"{d}@{a}-{b}" for d, (a, b) in statements if (d, (a, b)) in anchored], [f"{d}@{a}-{b}" for d, (a, b) in statements],
                                            "binding sentences found in the source documents"),
            "criteria_coverage": _ratio(ready, [r.id for r in active], "active binding requirements"),
            "evidence_coverage": _ratio(confirmed, [s["criterion_id"] for s in states], "acceptance criteria of active binding requirements"),
            "verified_satisfaction": _ratio(verified, [r.id for r in active], "active binding requirements"),
            "failed": sorted(s["criterion_id"] for s in states if s["status"] == "failed"), "stale": sorted(s["criterion_id"] for s in states if s["stale"]),
            "unconfirmed": sorted(s["criterion_id"] for s in states if s["status"] == "unconfirmed"),
            "not_applicable": sorted(r.id for r in content.requirements if r not in active), "evidence_store": "bound" if self.evidence_bound else "unavailable",
            "criteria": states,
            "note": "Requirements coverage counts sentences this agent recognised as binding; it does not show that the sources are complete.",
        }


def _outcome(criterion: Criterion, found: Mapping[str, Any], holds: Any) -> str:
    value = found.get("observed_value")
    if criterion.measure is not None and criterion.measure.value is not None and criterion.measure.relation != "approx":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "unreadable"                         # a bound needs the measured value, not somebody's verdict
        try:
            return "passed" if holds(criterion.measure, float(value), found.get("observed_unit")) else "failed"
        except Exception as exc:
            logger.warning("Observation could not be compared | type=%s", type(exc).__name__)
            return "unreadable"
    return found["outcome"] if found.get("outcome") in ("passed", "failed") else "unreadable"


def _ratio(have: Sequence[str], total: Sequence[str], of: str) -> dict[str, Any]:
    held = set(have)
    return {"covered": len(held), "of": len(total), "denominator": of, "ratio": None if not total else round(len(held) / len(total), 4),
            "status": "not_applicable" if not total else "measured", "missing": [x for x in total if x not in held][:200]}


def _cycle(edges: Iterable[tuple[str, str]]) -> list[str]:
    """One cycle if there is any (iterative depth-first search)."""
    graph: dict[str, list[str]] = defaultdict(list)
    for s, t in edges:
        graph[s].append(t)
    done: set[str] = set()
    for root in sorted(graph):
        if root in done:
            continue
        path, on_path, stack = [root], {root}, [iter(sorted(graph[root]))]
        while stack:
            nxt = next(stack[-1], None)
            if nxt is None:
                stack.pop()
                node = path.pop()
                on_path.discard(node)
                done.add(node)
            elif nxt in on_path:
                return path[path.index(nxt):]
            elif nxt not in done:
                path.append(nxt)
                on_path.add(nxt)
                stack.append(iter(sorted(graph.get(nxt, ()))))
    return []


__all__ = ["EvidencePort", "ProvenanceEvidencePort", "Traceability", "criterion_digest"]

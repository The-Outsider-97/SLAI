"""Proposed changes to a draft or an approved baseline: exact edits, difference, impact and application.

A change never edits an approved baseline.  It is computed against one baseline, approved for the digest of its result, and
applied only while that baseline is still the current one.  Removing or restoring content goes the same way.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]
from src.agents.base.modules.trusted_scope import TrustedScope

from .specification_baseline import BaselineManager
from .specification_traceability import Traceability
from .specification_types import Content, SpecificationSettings
from .utils.specification_errors import SpecificationLimitError, SpecificationStateError, SpecificationValidationError, StaleRevisionError
from .utils.specification_helpers import check, new_id, next_id

logger = get_logger("Specification Changes")
printer = PrettyPrinter()

_COLLECTION = {"requirement": ("requirements", "REQ"), "goal": ("goals", "GOAL"), "constraint": ("constraints", "CON"), "criterion": ("criteria", "AC"), "link": ("links", "")}
#: fields whose change alters what a requirement asks for
_MEANING = ("statement", "modality", "kind", "conditions", "measures", "info_status")


class ChangeManager:
    def __init__(self, settings: SpecificationSettings, baselines: BaselineManager, trace: Traceability, clock: Callable[[], float],
                 reread: Callable[[Optional[Mapping[str, Any]], Mapping[str, Any], Optional[str]], dict[str, Any]]) -> None:
        self._s, self._baselines, self._trace, self._clock, self._reread = settings, baselines, trace, clock, reread

    # ------------------------------------------------------------------ edits
    def edit(self, content: Content, edits: Any, used_ids: Sequence[str], actor: Optional[TrustedScope] = None) -> Content:
        """Apply ``add``, ``modify`` and ``remove`` edits and validate the result as a whole. Ids are never reused."""
        data, used, authority = content.to_dict(), set(used_ids), None if actor is None else actor.principal_id
        for raw in check.sequence(edits, 1, self._s.limits.max_requirements, "edits"):
            e = check.fields(raw, ("op", "item"), ("id", "value"), "edit")
            op, item = check.one_of(e["op"], ("add", "modify", "remove"), "op"), check.one_of(e["item"], _COLLECTION, "item")
            name, prefix = _COLLECTION[item]
            rows = data[name]
            if item == "link":
                self._edit_link(rows, op, e)
                continue
            if op == "add":
                value = check.fields(e.get("value"), (), _any_keys(e.get("value")), "value")
                if "id" in value and check.identifier(value["id"], "id") in used:
                    raise SpecificationValidationError("This identifier is or was in use", context={"id": value["id"]})
                value.setdefault("id", next_id(prefix, used))
                used.add(value["id"])
                rows.append(self._reread(None, value, authority) if item == "requirement" and "statement" in value else value)
                continue
            target = check.identifier(e.get("id"), "id")
            index = next((i for i, r in enumerate(rows) if r["id"] == target), None)
            if index is None:
                raise SpecificationValidationError("The edited item does not exist", context={"id": target})
            if op == "remove":
                del rows[index]
                if item == "requirement":               # its criteria go with it; every other reference must be edited explicitly
                    data["criteria"] = [c for c in data["criteria"] if c["requirement_id"] != target]
            else:
                value = check.fields(e.get("value"), (), _any_keys(e.get("value")), "value")
                if value.get("id", target) != target:
                    raise SpecificationValidationError("An identifier cannot be changed", context={"id": target})
                rewritten = item == "requirement" and value.get("statement", rows[index]["statement"]) != rows[index]["statement"]
                rows[index] = self._reread(rows[index], value, authority) if rewritten else {**rows[index], **value}
        result = Content.from_mapping(data, self._s)
        dangling = [f for f in self._trace.check(result) if f["code"] == "dangling_reference"]
        if dangling:
            raise SpecificationValidationError("The change leaves a reference to something that no longer exists", context={"id": dangling[0]["subject"], "missing": dangling[0]["related"][0]})
        return result

    @staticmethod
    def _edit_link(rows: list[dict[str, Any]], op: str, e: Mapping[str, Any]) -> None:
        value = check.fields(e.get("value"), ("source", "type", "target"), (), "link")
        if op == "add" and value not in rows:
            rows.append(value)
        elif op == "remove" and value in rows:
            rows.remove(value)
        elif op != "add":
            raise SpecificationValidationError("The edited link does not exist")

    # ------------------------------------------------------------------ difference and impact
    @staticmethod
    def difference(old: Content, new: Content) -> dict[str, Any]:
        """Field-level difference per collection, with meaning changes of requirements marked."""
        a, b, out = old.to_dict(), new.to_dict(), {}
        for name, _ in _COLLECTION.values():
            if name == "links":
                out[name] = {"added": [x for x in b[name] if x not in a[name]], "removed": [x for x in a[name] if x not in b[name]], "modified": []}
                continue
            left, right = {x["id"]: x for x in a[name]}, {x["id"]: x for x in b[name]}
            modified = []
            for key in sorted(left.keys() & right.keys()):
                fields = {f: {"from": left[key].get(f), "to": right[key].get(f)} for f in left[key] if left[key].get(f) != right[key].get(f)}
                if fields:
                    modified.append({"id": key, "fields": fields, "changes_meaning": name != "requirements" or any(f in _MEANING for f in fields)})
            out[name] = {"added": sorted(right.keys() - left.keys()), "removed": sorted(left.keys() - right.keys()), "modified": modified}
        return out

    def impact(self, old: Content, new: Content, evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Direct and transitive effects of a change, and the evidence it invalidates."""
        diff = self.difference(old, new)
        direct = {m["id"] for name in ("requirements", "goals", "constraints", "criteria") for m in diff[name]["modified"] if m["changes_meaning"]}
        direct |= {i for name in ("requirements", "goals", "constraints", "criteria") for i in (*diff[name]["added"], *diff[name]["removed"])}
        reached: dict[str, int] = {}
        truncated = False
        for start in sorted(direct):
            for content in (old, new):
                if start not in {x.id for g in (content.requirements, content.goals, content.constraints, content.criteria) for x in g}:
                    continue
                walk = self._trace.trace(content, start, "downstream")
                truncated |= walk["truncated"]
                for node in walk["nodes"]:
                    if node["id"] not in direct:
                        reached[node["id"]] = min(node["distance"], reached.get(node["id"], node["distance"]))
        return {"difference": diff, "direct": sorted(direct), "transitive": [{"id": k, "distance": v} for k, v in sorted(reached.items(), key=lambda kv: (kv[1], kv[0]))],
                "invalidated_evidence": self._invalidated(old, new, evidence), "truncated": truncated}

    @staticmethod
    def _invalidated(old: Content, new: Content, evidence: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        from .specification_traceability import criterion_digest

        def digests(content: Content) -> dict[str, str]:
            reqs = {r.id: r for r in content.requirements}
            return {c.id: criterion_digest(c, reqs[c.requirement_id]) for c in content.criteria}

        before, after = digests(old), digests(new)
        return [{"criterion_id": e["criterion_id"], "artifact_id": e["artifact_id"], "reason": "criterion removed" if e["criterion_id"] not in after else "requirement or criterion changed"}
                for e in evidence if e["criterion_id"] in before and before[e["criterion_id"]] != after.get(e["criterion_id"])]

    # ------------------------------------------------------------------ change sets
    def propose(self, record: dict[str, Any], base_number: int, build: Callable[[Content], Content], restore: Optional[int], reason: str,
                actor: Optional[TrustedScope]) -> dict[str, Any]:
        """``build`` turns the current baseline into the wanted content; ``restore`` takes an earlier baseline instead."""
        self._baselines.require(record, "approved")
        base = self._baselines.current(record)
        assert base is not None                         # an approved record always has a baseline
        if base_number != base["number"]:
            raise StaleRevisionError("The change was made against an older baseline", context={"expected": base_number, "current": base["number"]})
        if sum(c["status"] == "proposed" for c in record["changes"].values()) >= self._s.limits.max_open_changes:
            raise SpecificationLimitError("Too many open changes")
        old = Content.from_mapping(base["content"], self._s)
        new = self._baselines.content(record, restore) if restore is not None else build(old)
        if new.digest == old.digest:
            raise SpecificationValidationError("The change has no effect")
        impact = self.impact(old, new, record["evidence"])
        change_id = new_id("chg")
        approval = self._baselines.request_approval(record, f"apply_change:{change_id}", new.digest, reason)
        change = {"change_id": change_id, "status": "proposed", "base": base["number"], "reason": reason, "restores": restore, "content": new.to_dict(), "content_digest": new.digest,
                  "impact": impact, "approval": approval, "proposed_at": self._clock()}
        record["changes"] = {**record["changes"], change_id: change}
        record["used_ids"] = sorted(set(record["used_ids"]) | {i for part in impact["difference"].values() for i in part["added"] if isinstance(i, str)})
        self._baselines.log(record, "change_proposed", actor, change_id=change_id, content_digest=new.digest)
        return change

    def get(self, record: Mapping[str, Any], change_id: str) -> dict[str, Any]:
        change = record["changes"].get(change_id)
        if change is None:
            raise SpecificationStateError("Unknown change")
        return change

    def apply(self, record: dict[str, Any], change_id: str, approval_id: str, actor: Optional[TrustedScope]) -> dict[str, Any]:
        change, base = self.get(record, change_id), self._baselines.current(record)
        if change["status"] != "proposed":
            raise SpecificationStateError("The change is already closed", context={"status": change["status"]})
        if base is None or change["base"] != base["number"]:
            raise StaleRevisionError("Another change was applied first; propose this one again on the current baseline", context={"base": change["base"]})
        content = Content.from_mapping(change["content"], self._s)
        if content.digest != change["content_digest"]:
            raise SpecificationStateError("The stored change does not match its digest")
        self._baselines.spend_approval(record, f"apply_change:{change_id}", content.digest, approval_id)
        baseline = self._baselines.add_baseline(record, content, approval_id, "change_applied", actor, change_id=change_id)
        self._close(record, change_id, "applied")
        for other in [c for c in record["changes"].values() if c["status"] == "proposed"]:
            self._close(record, other["change_id"], "stale")
        logger.info("Change applied | spec=%s | baseline=%d | invalidated=%d", record["spec_id"], baseline["number"], len(change["impact"]["invalidated_evidence"]))
        return baseline

    def reject(self, record: dict[str, Any], change_id: str, reason: str, actor: Optional[TrustedScope]) -> None:
        if self.get(record, change_id)["status"] != "proposed":
            raise SpecificationStateError("The change is already closed")
        self._close(record, change_id, "rejected")
        self._baselines.log(record, "change_rejected", actor, change_id=change_id, reason=reason)

    @staticmethod
    def _close(record: dict[str, Any], change_id: str, status: str) -> None:
        """Closed changes keep their difference and digest; the full candidate content is dropped."""
        change = {**record["changes"][change_id], "status": status}
        change.pop("content", None)
        record["changes"] = {**record["changes"], change_id: change}


def _any_keys(value: Any) -> Sequence[str]:
    """Edits carry any field of their item type; the complete item is validated after the edit."""
    if not isinstance(value, Mapping):
        raise check.fail("Expected an object", "value")
    return [k for k in value if isinstance(k, str)]


__all__ = ["ChangeManager"]

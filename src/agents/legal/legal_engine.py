"""Single entry point of the Legal subsystem: typed, read-only analyses over dictionaries.

The engine loads and validates the subsystem's own configuration, checks who asks and what may be processed before anything
else, and composes the domain modules.  It draws conclusions only for a supported jurisdiction, from quoted sources that
apply, through norms whose exact encoding was reviewed.  Everything short of that is reported as such.
"""
from __future__ import annotations

__version__ = "2.5.0"

import time

from collections.abc import Iterable, Mapping
from threading import RLock
from typing import Any, Optional

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]
from src.agents.base.modules.trusted_scope import AccessResolver, ScopeResolver, TrustedScope
from src.utils import normative_text as nt

from .legal_analysis import IssueAnalyzer, unsupported
from .legal_authorities import AuthorityBook
from .legal_context import ScopeGuard, jurisdiction_scope, open_points
from .legal_contracts import ContractAnalyzer, deadlines
from .legal_integrations import SourcePort, record_assessment, retrieved
from .legal_memory import LegalMemory
from .legal_norms import NormRegistryPort, NormSet, candidates
from .legal_report import ReportBuilder
from .legal_types import HANDLING, Authority, LegalContext, LegalSettings, Precedent, RuntimeLimits
from .modules.case_reasoning import CaseReasoner
from .modules.evidence_validation import EvidenceValidator, evidence_gaps
from .utils.config_loader import load_global_config
from .utils.legal_errors import LegalDependencyError, LegalLimitError, LegalValidationError
from .utils.legal_helpers import check, digest, new_id, text_digest

logger = get_logger("Legal Engine")
printer = PrettyPrinter()

_FACTOR_STATES = ("present", "absent", "unknown")


class LegalEngine:
    def __init__(self, *, limits: Optional[RuntimeLimits] = None, settings: Optional[LegalSettings] = None, memory_store: Any = None) -> None:
        """``settings`` is for hosts and tests that hold a validated snapshot; by default the subsystem loads its own file."""
        self._s = settings or LegalSettings.from_mapping(load_global_config(), limits)
        self._lock = RLock()
        self._guard, self._memory = ScopeGuard(AccessResolver()), LegalMemory(self._s, memory_store)
        self._registry: Optional[NormRegistryPort] = None
        self._sources: Optional[SourcePort] = None
        self._provenance: Any = None
        self._issues, self._contracts, self._cases, self._report = IssueAnalyzer(self._s), ContractAnalyzer(self._s), CaseReasoner(self._s), ReportBuilder()
        logger.info("Legal engine ready | config=%s | profiles=%d", self._s.revision, len(self._s.profiles))

    def bind_trusted_runtime(self, *, memory_store: Any = None, norms: Optional[NormRegistryPort] = None, sources: Optional[SourcePort] = None, provenance: Any = None,
                             access: Optional[ScopeResolver] = None) -> None:
        """Called by the composition root only. A service that is not given keeps its current binding."""
        for name, port, method in (("norms", norms, "approval"), ("sources", sources, "find"), ("provenance", provenance, "record_event")):
            if port is not None and not callable(getattr(port, method, None)):
                raise LegalDependencyError("A bound service lacks the required interface", context={"service": name})
        with self._lock:
            self._registry, self._sources, self._provenance = norms or self._registry, sources or self._sources, provenance or self._provenance
            if access is not None:
                self._guard = ScopeGuard(AccessResolver(access))
            if memory_store is not None:
                self._memory = LegalMemory(self._s, memory_store)

    @property
    def settings(self) -> LegalSettings:
        return self._s

    # ------------------------------------------------------------------ common steps
    def _request(self, request: Any, required: Iterable[str], optional: Iterable[str] = ()) -> dict[str, Any]:
        check.canonical(request, "request", self._s.limits.max_request_bytes)
        d = check.fields(request, (*required, "tenant_id"), optional, "request")
        check.identifier(d["tenant_id"], "tenant_id")
        return d

    def _open(self, operation: str, d: Mapping[str, Any], *, persist: bool = False) -> tuple[LegalContext, dict[str, Any], Optional[TrustedScope]]:
        """Access first, then the scope of the question; nothing is analysed before both are known."""
        raw = d["context"]
        handling = check.one_of(raw.get("data_handling") if isinstance(raw, Mapping) else None, HANDLING, "data_handling")
        caller = self._guard.admit(operation, d["tenant_id"], handling, persist=persist)
        context = LegalContext.from_mapping(raw)
        return context, jurisdiction_scope(self._s, context), caller

    def _text(self, operation: str, d: Mapping[str, Any]) -> None:
        self._guard.admit(operation, d["tenant_id"], check.one_of(d["data_handling"], HANDLING, "data_handling"))

    def _book(self, d: Mapping[str, Any], context: LegalContext) -> tuple[AuthorityBook, dict[str, Any]]:
        extra: list[Authority] = []
        used: dict[str, Any] = {"status": "not_requested"}
        if d.get("source_query") is not None:
            if self._sources is None:
                used = {"status": "unavailable", "reason": "no source retrieval is bound"}
            else:
                supplied = {str(a.get("authority_id")) for a in check.sequence(d.get("authorities", ()), 0, self._s.limits.max_authorities, "authorities") if isinstance(a, Mapping)}
                extra, rejected = retrieved(self._sources, check.text(d["source_query"], "source_query", 1000), context.jurisdiction or "", self._s, supplied)
                used = {"status": "used", "found": len(extra), "unusable": rejected}
        return AuthorityBook(self._s, d.get("authorities", ()), context, extra), used

    def _finish(self, result: dict[str, Any], context: Optional[LegalContext], started: float) -> dict[str, Any]:
        if time.monotonic() - started > self._s.limits.timeout_seconds:
            raise LegalLimitError("The analysis exceeded its time limit")
        out = {**result, "advisory": True, "notices": self._report.notices(bool(result.get("scope", {}).get("synthetic"))), "settings_revision": self._s.revision}
        return out if context is None else {**out, "context": context.to_dict()}

    # ------------------------------------------------------------------ norms and facts
    def _analyse(self, d: Mapping[str, Any], context: LegalContext, scope: Mapping[str, Any]) -> dict[str, Any]:
        facts, norm_set = self._issues.facts(d["facts"]), NormSet(self._s, d["norms"], d.get("priorities", ()))
        if not scope["supported"]:
            return unsupported(context, scope, open_points(context))
        book, retrieval = self._book(d, context)
        approval = norm_set.approval(self._s, context.jurisdiction or "", bool(scope["synthetic"]), self._registry)
        return {**self._issues.analyse(context, facts, norm_set, book, approval, scope), "retrieval": retrieval}

    def analyze_legal_issue(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Apply the given norms to the given facts for one issue."""
        started = time.monotonic()
        d = self._request(request, ("context", "facts", "norms", "authorities"), ("priorities", "source_query"))
        context, scope, _ = self._open("analyze_legal_issue", d)
        return self._finish(self._analyse(d, context, scope), context, started)

    def determine_applicability(self, request: Mapping[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        d = self._request(request, ("context", "authorities"), ("source_query",))
        context, scope, _ = self._open("determine_applicability", d)
        if not scope["supported"]:
            return self._finish(unsupported(context, scope, open_points(context)), context, started)
        book, retrieval = self._book(d, context)
        states = {s["status"] for s in book.status.values()}
        outcome = "insufficient_evidence" if not states or states == {"undetermined"} else "partial" if "undetermined" in states else "completed"
        return self._finish({"disposition": outcome, "scope": scope, "applicability": list(book.status.values()), "open_questions": open_points(context), "sources": [a.reference() for a in book.items.values()],
                             "retrieval": retrieval}, context, started)

    def analyze_legal_conflicts(self, request: Mapping[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        d = self._request(request, ("context", "norms", "authorities"), ("priorities",))
        context, scope, _ = self._open("analyze_legal_conflicts", d)
        norm_set = NormSet(self._s, d["norms"], d.get("priorities", ()))
        if not scope["supported"]:
            return self._finish(unsupported(context, scope), context, started)
        book, _ = self._book(d, context)
        approval = norm_set.approval(self._s, context.jurisdiction or "", bool(scope["synthetic"]), self._registry)
        rows = self._issues.conflicts(context, norm_set, book)
        review = approval["status"] == "unreviewed" or any(r["review_required"] for r in rows)
        return self._finish({"disposition": "review_required" if review else "completed", "scope": scope, "conflicts": rows, "norm_set": {"digest": norm_set.digest, **approval}}, context, started)

    # ------------------------------------------------------------------ cases and claims
    def analyze_case(self, request: Mapping[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        d = self._request(request, ("context", "situation", "precedents"))
        context, scope, _ = self._open("analyze_case", d)
        situation = d["situation"]
        if not isinstance(situation, Mapping) or not 1 <= len(situation) <= 500:
            raise LegalValidationError("situation must map factors to present, absent or unknown")
        factors = {check.identifier(k, "factor"): check.one_of(v, _FACTOR_STATES, "factor state") for k, v in situation.items()}
        cases = [Precedent.from_mapping(c) for c in check.sequence(d["precedents"], 1, self._s.limits.max_cases, "precedents")]
        if len({c.case_id for c in cases}) != len(cases):
            raise LegalValidationError("Precedents need distinct identifiers")
        if not scope["supported"]:
            return self._finish(unsupported(context, scope), context, started)
        result = self._cases.analyse(factors, cases, context)
        sides = [s for s, rows in result["arguments"].items() if rows]
        return self._finish({"disposition": "insufficient_evidence" if not sides else "review_required", "scope": scope, **result}, context, started)

    def _claims(self, raw: Any, book: AuthorityBook, context: LegalContext) -> list[dict[str, Any]]:
        validator = EvidenceValidator(self._s, book.applicability)
        return [validator.validate(c, book.items, context) for c in check.sequence(raw, 1, self._s.limits.max_claims, "claims")]

    def validate_claims(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Existence, quotation, date and wording of each cited source. Works for any jurisdiction: it compares texts."""
        started = time.monotonic()
        d = self._request(request, ("context", "claims", "authorities"), ("source_query",))
        context, scope, _ = self._open("validate_claims", d)
        book, retrieval = self._book(d, context)
        rows = self._claims(d["claims"], book, context)
        gaps = evidence_gaps(rows)
        return self._finish({"disposition": "completed" if not gaps else "insufficient_evidence" if len(gaps) == len(rows) else "partial", "scope": scope, "claims": rows, "not_supported": gaps, "retrieval": retrieval,
                             "note": "'wording_agrees' means that the cited text uses the same words in the same sense. It does not confirm the legal claim."}, context, started)

    # ------------------------------------------------------------------ texts
    def analyze_regulation(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Unreviewed norm candidates, references and dates from a regulation text."""
        started = time.monotonic()
        d = self._request(request, ("data_handling", "document"))
        self._text("analyze_regulation", d)
        doc = self._contracts.parse(d["document"])
        rows = [{**o, "provision": c["number"], "clause_id": c["clause_id"]} for c in doc["clauses"] for o in c["obligations"]]
        return self._finish({"disposition": "review_required" if rows else "insufficient_evidence", "document": {k: doc[k] for k in ("document_id", "version", "sha256", "language")},
                             "provisions": [{k: c[k] for k in ("clause_id", "number", "title", "start", "end")} for c in doc["clauses"]], "norm_candidates": rows,
                             "note": "Candidates are read from wording and may miss or misread a rule. They cannot be used for conclusions until a reviewer has encoded and approved them."}, None, started)

    def extract_obligations(self, request: Mapping[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        d = self._request(request, ("data_handling", "text"), ("language",))
        self._text("extract_obligations", d)
        text = check.text(d["text"], "text", self._s.limits.max_document_chars)
        language = None if d.get("language") is None else check.one_of(d["language"], nt.LANGUAGES, "language")
        language = language or nt.detect_language(text)
        rows = candidates(text, language) if language else []
        return self._finish({"disposition": "completed" if rows else "insufficient_evidence", "sha256": text_digest(text), "language": language, "statements": rows}, None, started)

    def analyze_contract(self, request: Mapping[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        d = self._request(request, ("data_handling", "document"), ("hypotheses",))
        self._text("analyze_contract", d)
        doc = self._contracts.analyse(d["document"])
        answers = self._contracts.hypotheses(doc, d.get("hypotheses", ()))
        review = any(f["review_required"] for f in doc["findings"])
        return self._finish({"disposition": "review_required" if review else "completed", **doc, "deadlines": deadlines(doc["clauses"]), "hypotheses": answers}, None, started)

    def compare_contracts(self, request: Mapping[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        d = self._request(request, ("data_handling", "old", "new"))
        self._text("compare_contracts", d)
        result = self._contracts.compare(d["old"], d["new"])
        return self._finish({"disposition": "completed" if result["status"] == "compared" else "insufficient_evidence", **result}, None, started)

    # ------------------------------------------------------------------ assessments
    def _fingerprint(self, result: Mapping[str, Any]) -> dict[str, Any]:
        return {"settings": self._s.revision, "norm_set": result.get("norm_set", {}).get("digest"), "approval": result.get("norm_set", {}).get("status"),
                "sources": {s["authority_id"]: s["versions"] for s in result["sources"]}}

    def generate_legal_assessment(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Issue analysis, claim checks and a readable report. ``persist`` stores it for the verified caller only."""
        started = time.monotonic()
        d = self._request(request, ("context", "facts", "norms", "authorities"), ("priorities", "claims", "source_query", "persist"))
        persist = check.boolean(d.get("persist", False), "persist")
        context, scope, caller = self._open("generate_legal_assessment", d, persist=persist)
        if persist and not self._memory.enabled:
            raise LegalDependencyError("No protected store is bound, so the assessment cannot be stored")
        result = self._analyse(d, context, scope)
        if d.get("claims") and scope["supported"]:
            book, _ = self._book({**d, "source_query": None}, context)
            result["claims"] = self._claims(d["claims"], book, context)
            if evidence_gaps(result["claims"]) and result["disposition"] == "completed":
                result["disposition"] = "partial"
        result = self._finish(result, context, started)
        result["report"] = self._report.markdown(result)
        assessment_id = new_id("legal")
        fingerprint = self._fingerprint(result)
        result.update(assessment_id=assessment_id, assessment_digest=digest(result), fingerprint=fingerprint, persisted=False)
        if persist:
            assert caller is not None                   # admitted above only with a verified identity
            self._memory.save(caller, assessment_id, {"result": result, "stored_at": time.time()})
            result["persisted"] = True
            result["provenance"] = record_assessment(self._provenance, assessment_id, result["assessment_digest"], result["sources"], self._s.revision)
            result["summary"] = {"assessment_id": assessment_id, "status": result["disposition"], "conclusions": len(result["conclusions"])}
        return result

    def get_assessment(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """A stored assessment, and whether settings, review or sources have changed since. Pass current sources to compare."""
        d = self._request(request, ("assessment_id",), ("current_sources",))
        caller = self._guard.admit("get_assessment", d["tenant_id"], "confidential")
        assert caller is not None
        record = self._memory.load(caller, check.identifier(d["assessment_id"], "assessment_id"))
        result, reasons = record["result"], []
        held = result["fingerprint"]
        if held["settings"] != self._s.revision:
            reasons.append("the configuration of the analysis has changed")
        if held["approval"] == "approved":
            found = any(a.digest == held["norm_set"] and a.profile == result["context"]["jurisdiction"] for a in self._s.approved_norm_sets)
            if not found and (self._registry is None or self._registry.approval(held["norm_set"], result["context"]["jurisdiction"]) is None):
                reasons.append("the review of its norms was withdrawn")
        if "current_sources" in d:
            now = {a.authority_id: {v.version: v.sha256 for v in a.versions} for a in (Authority.from_mapping(x, self._s.limits.max_document_chars) for x in check.sequence(d["current_sources"], 0, self._s.limits.max_authorities, "current_sources"))}
            reasons += [f"source {k} has changed" for k, v in sorted(held["sources"].items()) if k in now and now[k] != v]
        return {"disposition": "review_required" if reasons else result["disposition"], "assessment": result, "stored_at": record["stored_at"], "current": not reasons, "outdated_because": reasons,
                "sources_compared": "current_sources" in d}

    def delete_assessment(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, ("assessment_id",))
        caller = self._guard.admit("delete_assessment", d["tenant_id"], "confidential")
        assert caller is not None
        return {"deleted": self._memory.delete(caller, check.identifier(d["assessment_id"], "assessment_id")), "assessment_id": d["assessment_id"]}

    def stats(self) -> dict[str, Any]:
        return {"config_revision": self._s.revision, "persistence": self._memory.enabled, "profiles": {p.id: p.status for p in self._s.profiles},
                "bound": sorted(k for k, v in (("norms", self._registry), ("sources", self._sources), ("provenance", self._provenance)) if v is not None)}


__all__ = ["LegalEngine"]

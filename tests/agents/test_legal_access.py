"""Who may use the Legal agent for what: verified identities, storage, sources from Knowledge and records in Provenance."""
from __future__ import annotations

import json

import pytest

from src.agents.base.modules.trusted_scope import TrustedScope
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.governance.deletion_adapters import SecureMemoryDeletionAdapter
from src.agents.legal.legal_engine import LegalEngine
from src.agents.legal.legal_integrations import KnowledgeSourcePort
from src.agents.legal.utils.legal_errors import LegalAuthorizationError, LegalDependencyError, LegalStateError
from src.agents.safety.secure_memory import SecureMemory
from tests.agents.test_legal_modules import ACT, CONTEXT, HIGH, PLAIN, SPRINKLER

REQUEST = {"tenant_id": "t1", "context": CONTEXT, "facts": [HIGH, PLAIN], "norms": [SPRINKLER], "authorities": [ACT]}


class Desk:
    """The host's sign-in: whoever is set here is the verified caller."""

    def __init__(self, principal="anna", tenant="t1", data_class="unclassified"):
        self.scope = TrustedScope(principal, tenant, "legal_review", "human", data_class)

    def __call__(self, operation, tenant):
        return self.scope


def test_confidential_text_needs_a_verified_identity():
    engine = LegalEngine()
    request = {"tenant_id": "t1", "data_handling": "confidential", "text": "The Client shall pay the invoice of the Supplier."}
    with pytest.raises(LegalAuthorizationError):
        engine.extract_obligations(request)
    desk = Desk()
    engine.bind_trusted_runtime(access=desk)
    assert engine.extract_obligations(request)["statements"]
    desk.scope = TrustedScope("anna", "t2", "legal_review")
    with pytest.raises(LegalAuthorizationError):
        engine.extract_obligations(request)                      # signed in at another tenant
    desk.scope = None
    with pytest.raises(LegalAuthorizationError):
        engine.extract_obligations(request)


def test_governance_overrules_a_false_declaration():
    engine = LegalEngine()
    engine.bind_trusted_runtime(access=Desk(data_class="personal"))
    with pytest.raises(LegalAuthorizationError, match="classified"):
        engine.extract_obligations({"tenant_id": "t1", "data_handling": "public", "text": "The Client shall pay."})


def test_assessments_are_stored_only_on_request_for_their_owner():
    store, desk = SecureMemory(namespace="legal-owner"), Desk()
    engine = LegalEngine(memory_store=store)
    before = len(store.store)
    assert engine.generate_legal_assessment(REQUEST)["persisted"] is False and len(store.store) == before
    with pytest.raises(LegalAuthorizationError):
        engine.generate_legal_assessment({**REQUEST, "persist": True})
    engine.bind_trusted_runtime(access=desk)
    aid = engine.generate_legal_assessment({**REQUEST, "persist": True})["assessment_id"]
    ask = {"tenant_id": "t1", "assessment_id": aid}
    restarted = LegalEngine(memory_store=store)
    restarted.bind_trusted_runtime(access=desk)
    assert restarted.get_assessment(ask)["current"] is True
    desk.scope = TrustedScope("bob", "t1", "legal_review")
    for operation in ("get_assessment", "delete_assessment"):
        with pytest.raises(LegalStateError):
            getattr(engine, operation)(ask)
    desk.scope = TrustedScope("anna", "t1", "legal_review")
    assert engine.delete_assessment(ask)["deleted"]
    with pytest.raises(LegalStateError):
        engine.get_assessment(ask)


def test_storage_is_never_faked():
    engine = LegalEngine()
    engine.bind_trusted_runtime(access=Desk())
    with pytest.raises(LegalDependencyError):
        engine.generate_legal_assessment({**REQUEST, "persist": True})


def test_a_changed_source_outdates_a_stored_assessment():
    engine = LegalEngine(memory_store=SecureMemory(namespace="legal-stale"))
    engine.bind_trusted_runtime(access=Desk())
    aid = engine.generate_legal_assessment({**REQUEST, "persist": True})["assessment_id"]
    changed = {**ACT, "versions": [ACT["versions"][0], {**ACT["versions"][1], "provisions": {**ACT["versions"][1]["provisions"], "5": "Repealed."}}]}
    same, other = (engine.get_assessment({"tenant_id": "t1", "assessment_id": aid, "current_sources": [a]}) for a in (ACT, changed))
    assert same["current"] and not other["current"] and other["disposition"] == "review_required"


def test_governance_erasure_finds_stored_assessments():
    store = SecureMemory(namespace="legal-erasure")
    engine = LegalEngine(memory_store=store)
    engine.bind_trusted_runtime(access=Desk())
    aid = engine.generate_legal_assessment({**REQUEST, "persist": True})["assessment_id"]
    adapter = SecureMemoryDeletionAdapter(store)
    assert adapter.delete("t1", "anna")["removed_entries"] == 1 and adapter.verify_absent("t1", "anna")
    with pytest.raises(LegalStateError):
        engine.get_assessment({"tenant_id": "t1", "assessment_id": aid})


def test_provenance_receives_digests_and_no_content():
    from src.agents.provenance_agent import ProvenanceAgent

    provenance = ProvenanceAgent(SharedMemory(), None, {})
    engine = LegalEngine(memory_store=SecureMemory(namespace="legal-provenance"))
    engine.bind_trusted_runtime(access=Desk(), provenance=provenance)
    r = engine.generate_legal_assessment({**REQUEST, "persist": True})
    assert r["provenance"]["recorded"]
    held = str(provenance.get_provenance(r["provenance"]["artifact_id"]))
    assert r["assessment_digest"] in held and "sprinkler" not in held
    provenance.shutdown()


def test_sources_come_from_the_real_knowledge_index():
    from src.agents.knowledge_agent import KnowledgeAgent

    knowledge = KnowledgeAgent(SharedMemory(), None)
    article = "Article 5. A building higher than 10 m must have a sprinkler system, unless it is a monument."
    described = {"authority_id": "ACT-K", "title": "Synthetic Building Act", "kind": "statute", "jurisdiction": "SYN-A", "level": "statute", "language": "en", "publisher": "Synthetic Gazette", "retrieved_on": "2026-06-01",
                 "version": {"version": "2025", "in_force_from": "2025-01-01", "provision_offsets": {"5": [article.index("A building"), len(article)]}}}
    knowledge.add_document(article, doc_id="law-1", metadata={"visibility": "public", "legal_authority": json.dumps(described)})
    knowledge.add_document("A blog about sprinkler systems in a building says they are always needed.", doc_id="blog", metadata={"visibility": "public"})
    engine = LegalEngine()
    request = {**REQUEST, "authorities": [], "norms": [{**SPRINKLER, "authority_id": "ACT-K"}], "source_query": "sprinkler system building"}
    assert engine.analyze_legal_issue(request)["retrieval"]["status"] == "unavailable"
    engine.bind_trusted_runtime(sources=KnowledgeSourcePort(knowledge))
    r = engine.analyze_legal_issue(request)
    assert r["retrieval"] == {"status": "used", "found": 1, "unusable": 0} and [s["authority_id"] for s in r["sources"]] == ["ACT-K"]
    assert r["conclusions"][0]["status"] == "supported" and r["conclusions"][0]["sources"][0]["quote"] == "must have a sprinkler system"
    knowledge.shutdown()

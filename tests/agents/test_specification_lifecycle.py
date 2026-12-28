"""Baselines, changes, evidence and storage with the real Governance, Provenance, Negotiation, Memory and Communication services."""
from __future__ import annotations

import threading

import pytest

from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.safety.secure_memory import SecureMemory
from src.agents.specification.specification_baseline import OversightApprovalPort
from src.agents.specification.specification_engine import NegotiationAgentPort, SpecificationEngine
from src.agents.specification.specification_traceability import ProvenanceEvidencePort
from src.agents.specification.utils.specification_errors import (ReplayError, SpecificationAuthorizationError, SpecificationDependencyError, SpecificationPersistenceError, SpecificationStateError,
                                                                 SpecificationValidationError, StaleRevisionError)
from tests.agents.oversight_kit import Oversight

TEXT = "The search service shall respond within 2 s when a user searches.\nThe export service shall finish within 10 min.\nUsers shall not delete records unless approved by an admin."


class Flow:
    """A specification with its current revision, driven through the engine's public operations."""

    def __init__(self, engine, oversight=None, tenant="t1", project="p1", **draft):
        self.engine, self.oversight = engine, oversight
        self.base = {"tenant_id": tenant, "project_id": project}
        created = engine.create_draft({**self.base, "title": "Search", **(draft or {"documents": [{"document_id": "brief", "text": TEXT}]})})
        self.base["spec_id"], self.created = created["spec_id"], created
        self.revision = 1

    def do(self, operation, **request):
        out = getattr(self.engine, operation)({**self.base, "expected_revision": self.revision, **request})
        self.revision = out["summary"]["revision"]
        return out

    def ask(self, operation, **request):
        return getattr(self.engine, operation)({**self.base, **request})

    def approve(self):
        approval = self.do("submit_for_review")["approval"]["approval_id"]
        self.oversight.decide(approval)
        return self.do("approve_baseline", approval_id=approval)

    def change(self, *edits, reason="needed", **extra):
        base = self.ask("get_specification")["summary"]["baseline"]
        return self.do("propose_change", base_baseline=base, reason=reason, **({"edits": list(edits)} if edits else {}), **extra)["change"]


FASTER = {"op": "modify", "item": "requirement", "id": "REQ-0001", "value": {"statement": "The search service shall respond within 1 s when a user searches."}}


@pytest.fixture
def oversight():
    return Oversight("t1")


@pytest.fixture
def engine(oversight):
    e = SpecificationEngine()
    e.bind_trusted_runtime(approvals=OversightApprovalPort(oversight.manager, oversight.author))
    return e


@pytest.fixture
def flow(engine, oversight):
    return Flow(engine, oversight)


def test_a_baseline_needs_a_real_approval_of_exactly_this_content(flow, oversight):
    approval = flow.do("submit_for_review")["approval"]["approval_id"]
    with pytest.raises(SpecificationAuthorizationError):
        flow.do("approve_baseline", approval_id=approval)                    # nobody has decided yet
    with pytest.raises(Exception, match="own request"):
        oversight.decide(approval, reviewer=oversight.person("author", ("oversight_reviewer",)))
    oversight.decide(approval, approve=False)
    with pytest.raises(SpecificationAuthorizationError):
        flow.do("approve_baseline", approval_id=approval)
    flow.do("withdraw_review", reason="rejected")
    flow.do("revise_draft", edits=[FASTER])
    assert flow.approve()["baseline"]["number"] == 1


def test_an_approval_of_one_specification_does_not_open_another(engine, oversight):
    a, b = Flow(engine, oversight), Flow(engine, oversight)
    first = a.do("submit_for_review")["approval"]["approval_id"]
    b.do("submit_for_review")
    oversight.decide(first)
    with pytest.raises(SpecificationAuthorizationError):
        b.do("approve_baseline", approval_id=first)
    a.do("approve_baseline", approval_id=first)
    with pytest.raises(SpecificationStateError):
        a.do("approve_baseline", approval_id=first)                          # a used approval has no second effect


def test_without_an_authority_nothing_is_approved():
    flow = Flow(SpecificationEngine())
    assert flow.do("submit_for_review")["approval"]["status"] == "unavailable"
    with pytest.raises(SpecificationDependencyError):
        flow.do("approve_baseline", approval_id="made-up")


def test_blocking_findings_stop_a_review_and_a_decision_closes_only_wording(engine, oversight):
    flow = Flow(engine, oversight, documents=[{"document_id": "d", "text": "Users shall delete old records.\nUsers shall not delete old records.\nThe report shall contain TBD."}])
    with pytest.raises(SpecificationStateError):
        flow.do("submit_for_review")
    findings = {f["code"]: f for f in flow.ask("analyze_specification")["findings"]}
    assert flow.do("record_decision", finding_id=findings["contradiction"]["id"], decision="REQ-0002 applies to audited records only")["closes_finding"] is True
    assert flow.do("record_decision", finding_id=findings["placeholder"]["id"], decision="ignore it")["closes_finding"] is False
    with pytest.raises(SpecificationStateError):
        flow.do("submit_for_review")                                        # a placeholder has to be filled in
    flow.do("revise_draft", edits=[{"op": "modify", "item": "requirement", "id": "REQ-0003", "value": {"statement": "The report shall contain a summary."}}])
    assert flow.do("submit_for_review")["approval"]["status"] == "pending"


def test_change_creates_a_new_baseline_and_keeps_the_old_one(flow, oversight):
    flow.approve()
    change = flow.change(FASTER)
    assert change["impact"]["direct"] == ["AC-0001", "REQ-0001"]
    oversight.decide(change["approval"]["approval_id"])
    flow.do("apply_change", change_id=change["change_id"], approval_id=change["approval"]["approval_id"])
    old, new = (flow.ask("get_specification", baseline=n)["content"]["requirements"][0]["statement"] for n in (1, 2))
    assert "within 2 s" in old and "within 1 s" in new
    back = flow.change(restore_baseline=1, reason="too expensive")
    oversight.decide(back["approval"]["approval_id"])
    flow.do("apply_change", change_id=back["change_id"], approval_id=back["approval"]["approval_id"])
    state = flow.ask("get_specification")
    assert [b["number"] for b in state["baselines"]] == [1, 2, 3] and state["baselines"][0]["content_digest"] == state["baselines"][2]["content_digest"]


def test_a_second_change_on_the_same_baseline_becomes_stale(flow, oversight):
    flow.approve()
    a = flow.change(FASTER)
    b = flow.change({"op": "remove", "item": "requirement", "id": "REQ-0002"})
    for c in (a, b):
        oversight.decide(c["approval"]["approval_id"])
    flow.do("apply_change", change_id=a["change_id"], approval_id=a["approval"]["approval_id"])
    with pytest.raises(SpecificationStateError):
        flow.do("apply_change", change_id=b["change_id"], approval_id=b["approval"]["approval_id"])
    with pytest.raises(StaleRevisionError):
        flow.do("propose_change", base_baseline=1, reason="old", edits=[{"op": "remove", "item": "requirement", "id": "REQ-0002"}])


def test_identifiers_are_never_reused(flow):
    flow.do("revise_draft", edits=[{"op": "remove", "item": "requirement", "id": "REQ-0003"}])
    out = flow.do("revise_draft", edits=[{"op": "add", "item": "requirement", "value": {"statement": "The admin shall confirm each deletion."}}])
    assert out["difference"]["requirements"]["added"] == ["REQ-0004"]
    with pytest.raises(SpecificationValidationError):
        flow.do("revise_draft", edits=[{"op": "add", "item": "requirement", "value": {"id": "REQ-0003", "statement": "The admin shall log in."}}])


def test_a_removal_may_not_leave_a_dangling_reference(flow):
    flow.do("revise_draft", edits=[{"op": "modify", "item": "requirement", "id": "REQ-0003", "value": {"depends_on": ["REQ-0001"]}}])
    with pytest.raises(SpecificationValidationError):
        flow.do("revise_draft", edits=[{"op": "remove", "item": "requirement", "id": "REQ-0001"}])


def test_an_edit_reads_the_new_wording_again(flow):
    flow.do("revise_draft", edits=[{"op": "modify", "item": "requirement", "id": "REQ-0002", "value": {"statement": "Users shall not start more than 3 exports."}}])
    req = flow.ask("get_specification")["content"]["requirements"][1]
    assert req["kind"] == "prohibition" and req["measures"][0]["value"] == 3.0
    assert [s["document_id"] for s in req["sources"]] == ["brief", "specification-edit"]


def test_revision_check_and_replay(flow):
    first = flow.engine.revise_draft({**flow.base, "expected_revision": 1, "idempotency_key": "k", "edits": [FASTER]})
    again = flow.engine.revise_draft({**flow.base, "expected_revision": 1, "idempotency_key": "k", "edits": [FASTER]})
    assert again["idempotent_replay"] and again["summary"] == first["summary"]
    with pytest.raises(ReplayError):
        flow.engine.revise_draft({**flow.base, "expected_revision": 2, "idempotency_key": "k", "edits": [{"op": "remove", "item": "requirement", "id": "REQ-0002"}]})
    with pytest.raises(StaleRevisionError):
        flow.engine.revise_draft({**flow.base, "expected_revision": 1, "edits": [FASTER]})


def test_concurrent_changes_have_one_winner(flow):
    results = []

    def edit(n):
        try:
            flow.engine.revise_draft({**flow.base, "expected_revision": 1, "edits": [{"op": "add", "item": "requirement", "value": {"statement": f"The system shall keep {n} copies."}}]})
            results.append("ok")
        except StaleRevisionError:
            results.append("stale")
    threads = [threading.Thread(target=edit, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == ["ok"] + ["stale"] * 7
    assert len(flow.ask("get_specification")["content"]["requirements"]) == 4


def test_other_projects_and_tenants_see_nothing(flow):
    for other in ({"project_id": "p2"}, {"tenant_id": "t2"}):
        with pytest.raises(SpecificationStateError, match="Unknown specification"):
            flow.engine.get_specification({**flow.base, **other})
    assert flow.engine.list_specifications({"tenant_id": "t1", "project_id": "p2"})["count"] == 0


# --------------------------------------------------------------------------- storage
def test_restart_recovery_isolation_and_deletion(oversight):
    store = SecureMemory(namespace="spec-recovery")
    port = OversightApprovalPort(oversight.manager, oversight.author)
    e = SpecificationEngine(memory_store=store)
    e.bind_trusted_runtime(approvals=port)
    flow = Flow(e, oversight)
    flow.approve()
    restarted = SpecificationEngine(memory_store=store)
    assert restarted.get_specification(flow.base) == e.get_specification(flow.base)
    assert restarted.list_specifications({"tenant_id": "t1", "project_id": "p1"})["count"] == 1
    with pytest.raises(SpecificationStateError):
        restarted.get_specification({**flow.base, "tenant_id": "t2"})
    assert restarted.delete_specification({**flow.base, "expected_revision": flow.revision})["persisted_copy_removed"]
    with pytest.raises(SpecificationStateError):
        SpecificationEngine(memory_store=store).get_specification(flow.base)


def test_a_failed_write_leaves_the_previous_state(monkeypatch):
    store = SecureMemory(namespace="spec-atomic")
    flow = Flow(SpecificationEngine(memory_store=store))
    monkeypatch.setattr(store, "update", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(SpecificationPersistenceError):
        flow.do("revise_draft", edits=[FASTER])
    assert "within 2 s" in flow.ask("get_specification")["content"]["requirements"][0]["statement"] and flow.ask("get_specification")["summary"]["revision"] == 1


# --------------------------------------------------------------------------- evidence
@pytest.fixture
def provenance():
    from src.agents.provenance_agent import ProvenanceAgent

    agent = ProvenanceAgent(SharedMemory(), None, {})
    yield agent
    agent.shutdown()


def test_only_trusted_and_current_evidence_verifies(flow, oversight, provenance):
    flow.engine.bind_trusted_runtime(evidence=ProvenanceEvidencePort(provenance))
    flow.approve()

    def state(cid="AC-0001"):
        return next(c for c in flow.ask("assess_coverage")["criteria"] if c["criterion_id"] == cid)
    current = state()["criterion_digest"]
    assert flow.do("link_evidence", criterion_id="AC-0001", artifact_id="test:never-registered")["assessment"]["status"] == "unconfirmed"
    provenance.register_artifact("test:run-1", artifact_type="test_result", metadata={"criterion_digest": current, "observed_value": 1500, "observed_unit": "ms", "outcome": "failed"})
    assert flow.do("link_evidence", criterion_id="AC-0001", artifact_id="test:run-1")["assessment"]["status"] == "passed"     # the measurement decides, not the verdict in the record
    provenance.register_artifact("test:run-2", artifact_type="test_result", metadata={"criterion_digest": state("AC-0003")["criterion_digest"], "outcome": "passed"})
    flow.do("link_evidence", criterion_id="AC-0003", artifact_id="test:run-2")
    cover = flow.ask("assess_coverage")
    assert (cover["evidence_coverage"]["covered"], cover["evidence_coverage"]["of"]) == (2, 3) and cover["verified_satisfaction"]["missing"] == ["REQ-0002"]
    assert {n["id"] for n in flow.ask("trace_item", item_id="REQ-0001")["nodes"]} >= {"AC-0001", "test:run-1"}

    change = flow.change(FASTER)
    assert {e["artifact_id"] for e in change["impact"]["invalidated_evidence"]} == {"test:never-registered", "test:run-1"}
    oversight.decide(change["approval"]["approval_id"])
    flow.do("apply_change", change_id=change["change_id"], approval_id=change["approval"]["approval_id"])
    after = flow.ask("assess_coverage")
    assert state()["status"] == "stale" and state("AC-0003")["status"] == "passed" and after["verified_satisfaction"]["covered"] == 1


def test_a_measurement_outside_the_bound_fails(flow, provenance):
    flow.engine.bind_trusted_runtime(evidence=ProvenanceEvidencePort(provenance))
    digest = next(c for c in flow.ask("assess_coverage")["criteria"] if c["criterion_id"] == "AC-0001")["criterion_digest"]
    provenance.register_artifact("test:slow", artifact_type="test_result", metadata={"criterion_digest": digest, "observed_value": 2.5, "observed_unit": "s"})
    assert flow.do("link_evidence", criterion_id="AC-0001", artifact_id="test:slow")["assessment"]["status"] == "failed"
    assert flow.ask("assess_coverage")["failed"] == ["AC-0001"]


# --------------------------------------------------------------------------- end to end
def test_building_brief_with_conflicting_stakeholders_and_a_negotiated_decision(engine, oversight):
    from src.agents.negotiation_agent import NegotiationAgent

    negotiation = NegotiationAgent(SharedMemory(), None)
    engine.bind_trusted_runtime(negotiation=NegotiationAgentPort(negotiation))
    brief = ("# Goals\nThe goal is a school with enough light.\n# Requirements\nThe gross floor area shall not exceed 1200 m2.\nEach classroom must have a floor area of at least 50 m2.\n"
             "The corridor must be spacious.\nThe building height shall not exceed 12 m.")
    flow = Flow(engine, oversight, documents=[{"document_id": "brief", "title": "School brief", "text": brief, "authority": "municipality"}],
                constraints=[{"id": "CON-AREA", "terms": {"classrooms": 50, "other": 1}, "relation": "le", "value": 1200, "unit": "m^2", "authority": "municipality"},
                             {"id": "CON-ROOMS", "terms": {"classrooms": 1}, "relation": "ge", "value": 20, "unit": "m^2", "authority": "school"},
                             {"id": "CON-OTHER", "terms": {"other": 1}, "relation": "ge", "value": 300, "unit": "m^2", "authority": "school"}])
    analysis = flow.created["analysis"]
    assert analysis["disposition"] == "conflict" and analysis["feasibility"]["conflict"] == ["CON-AREA", "CON-ROOMS", "CON-OTHER"]
    assert any("spacious" in q["question"] or q["subject"] == "GOAL-0001" for q in analysis["questions"])
    conflict = next(f for f in analysis["findings"] if f["code"] == "constraint_conflict")

    domain = {"issues": {"rooms": {"type": "numeric", "min": 16, "max": 20, "step": 1}, "other": ["200", "300"]}}
    prefs = {"origin": "confirmed", "reservation": 0.1, "issues": {"rooms": {"weight": 0.7, "direction": "increasing"}, "other": {"weight": 0.3, "scores": {"300": 1, "200": 0}}}}
    session = negotiation.execute({"operation": "create_session", "payload": {"tenant_id": "t1", "parties": ["school", "municipality"], "self_party": "school", "domain": domain, "preferences": prefs, "seed": 3, "rounds": 4}})["data"]["session"]["session_id"]
    with pytest.raises(SpecificationStateError):
        flow.do("record_decision", finding_id=conflict["id"], decision="18 rooms", negotiation_session_id=session)       # not agreed yet
    offer = negotiation.execute({"operation": "step", "payload": {"tenant_id": "t1", "session_id": session, "event": {"type": "propose", "terms": {"rooms": 18, "other": "300"}}}})["data"]["offer"]
    accepted = negotiation.execute({"operation": "step", "payload": {"tenant_id": "t1", "session_id": session, "event": {"type": "accept", "party": "municipality", "offer_id": offer["offer_id"], "version": offer["version"], "offer_digest": offer["digest"]}}})
    assert accepted["data"]["agreed"], accepted
    decision = flow.do("record_decision", finding_id=conflict["id"], decision="18 classrooms", negotiation_session_id=session)
    assert decision["decision"]["negotiation"]["terms"]["rooms"] == 18 and decision["closes_finding"] is False
    out = flow.do("revise_draft", edits=[{"op": "modify", "item": "constraint", "id": "CON-ROOMS", "value": {"value": 18}}])
    assert out["analysis"]["feasibility"]["status"] == "consistent_under_stated_assumptions" and out["disposition"] != "conflict"
    flow.approve()
    formal = flow.ask("export_specification", format="formal")["body"]
    assert {(p["name"].split(".")[0], p["low"], p["high"]) for p in formal["properties"]} == {("REQ-0001", None, 1200.0), ("REQ-0002", 50.0, None), ("REQ-0004", None, 12.0)}
    negotiation.shutdown()


def test_exports_are_deterministic_and_fit_collaborative_contracts(flow):
    from src.agents.collaborative.task_contracts import TaskContractRegistry
    from src.agents.specification.specification_export import TASK_TYPE, task_contract

    with pytest.raises(SpecificationStateError):
        flow.ask("export_specification", format="tasks")                    # drafts are not handed to planners
    flow.do("revise_draft", edits=[{"op": "modify", "item": "requirement", "id": "REQ-0001", "value": {"depends_on": ["REQ-0003"]}}])
    flow.approve()
    for form in ("contract", "markdown", "tasks", "formal"):
        assert flow.ask("export_specification", format=form) == flow.ask("export_specification", format=form)
    tasks = flow.ask("export_specification", format="tasks")["body"]["tasks"]
    order = [t["payload"]["requirement_id"] for t in tasks]
    assert order.index("REQ-0003") < order.index("REQ-0001")
    registry = TaskContractRegistry(load_configured=False)
    registry.register(task_contract())
    assert all(registry.validate(TASK_TYPE, dict(t["payload"])).valid for t in tasks)
    assert not registry.validate(TASK_TYPE, {"statement": 3}).valid


def test_markdown_export_neutralises_markup(engine):
    flow = Flow(engine, documents=[{"document_id": "d", "text": "The system shall show <script>alert(1)</script> | `x`."}])
    body = flow.ask("export_specification", format="markdown")["body"]
    assert "<script>" not in body and "\\|" in body


def test_handoff_sends_a_reference_through_the_real_runtime(flow, tmp_path):
    from src.communication import AgentCommunication
    from src.communication.communication_storage import CommunicationJournal

    with pytest.raises(SpecificationDependencyError):
        flow.do("handoff", recipient="planning_agent")
    pin = CommunicationJournal.initialize(tmp_path / "journal")
    sent = []
    flow.engine.bind_trusted_runtime(communication=AgentCommunication("specification_agent", CommunicationJournal(tmp_path / "journal", pin), lambda r: True, lambda r: r, lambda to, r: sent.append((to, r))))
    with pytest.raises(SpecificationStateError):
        flow.do("handoff", recipient="planning_agent")                      # nothing approved yet
    flow.approve()
    assert flow.do("handoff", recipient="planning_agent")["delivery"]["status"] == "sent"
    (recipient, record), = sent
    assert recipient == "planning_agent" and record["payload"]["baseline"] == 1 and "search service" not in str(record)


def test_language_service_adds_marked_candidates(engine):
    from src.agents.language.nlp_engine import NLPEngine

    engine.bind_trusted_runtime(language=NLPEngine())
    flow = Flow(engine, documents=[{"document_id": "d", "text": "The service and the client shall log their errors."}])
    found = [f for f in flow.created["analysis"]["findings"] if f["method"] == "language_nlp"]
    assert found and all(not f["definitive"] for f in found) and flow.created["analysis"]["dependencies"]["language"] == "bound"

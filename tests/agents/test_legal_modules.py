"""Legal reasoning on invented law. Every expected outcome follows from the rule texts below and was fixed before running."""
from __future__ import annotations

import itertools

import pytest

from src.agents.legal.legal_engine import LegalEngine
from src.agents.legal.legal_types import Fact, LegalSettings, Norm, Priority
from src.agents.legal.modules.argumentation import Theory
from src.agents.legal.utils.config_loader import load_global_config
from src.agents.legal.utils.legal_errors import LegalEvidenceIntegrityError, LegalLimitError, LegalValidationError

CONTEXT = {"data_handling": "synthetic", "jurisdiction": "SYN-A", "event_date": "2026-03-01", "assessment_date": "2026-07-01", "issue": "Is a sprinkler required?"}
ART5 = "A building higher than 10 m must have a sprinkler system, unless it is a monument."
ACT = {"authority_id": "ACT", "title": "Synthetic Building Act", "kind": "statute", "jurisdiction": "SYN", "level": "statute", "language": "en", "publisher": "Synthetic Gazette", "retrieved_on": "2026-06-01",
       "versions": [{"version": "2020", "in_force_from": "2020-01-01", "in_force_to": "2025-01-01", "provisions": {"5": "A building higher than 15 m must have a sprinkler system."}},
                    {"version": "2025", "in_force_from": "2025-01-01", "provisions": {"5": ART5, "6": "No sprinkler is needed when the fire service consents.", "9": "An owner who breaches article 5 must pay a penalty."}}]}
SPRINKLER = {"norm_id": "N5", "kind": "obligation", "authority_id": "ACT", "provision_id": "5", "quote": "must have a sprinkler system", "conditions": [{"predicate": "height", "op": "gt", "value": 10, "unit": "m"}],
             "exceptions": [{"condition": {"predicate": "monument"}}], "conclusion": {"bearer": "owner", "action": "install_sprinkler", "counterparty": "municipality", "performance": "installed"}}
CONSENT = {"norm_id": "N6", "kind": "exemption", "authority_id": "ACT", "provision_id": "6", "quote": "No sprinkler is needed", "conditions": [{"predicate": "consent"}], "conclusion": {"bearer": "owner", "action": "install_sprinkler"}}
PENALTY = {"norm_id": "N9", "kind": "obligation", "authority_id": "ACT", "provision_id": "9", "quote": "must pay a penalty", "conditions": [{"predicate": "violated:N5"}], "conclusion": {"bearer": "owner", "action": "pay_penalty"}}


def fact(predicate, value, **extra):
    return {"fact_id": f"F-{predicate}-{value}".replace(" ", ""), "predicate": predicate, "value": value, **extra}


HIGH, PLAIN = fact("height", 12, unit="m"), fact("monument", False)


@pytest.fixture(scope="module")
def engine():
    return LegalEngine()


def ask(engine, facts, norms=(SPRINKLER,), authorities=(ACT,), context=(), **extra):
    return engine.analyze_legal_issue({"tenant_id": "t", "context": {**CONTEXT, **dict(context)}, "facts": list(facts), "norms": list(norms), "authorities": list(authorities), **extra})


def about(result, subject="act:owner:install_sprinkler"):
    return next(c for c in result["conclusions"] if c["subject"] == subject)


# --------------------------------------------------------------------------- facts and exceptions
@pytest.mark.parametrize("facts, status, missing", [
    ([HIGH, PLAIN], "supported", []), ([HIGH, fact("monument", True)], "not_derived", []), ([fact("height", 9, unit="m"), PLAIN], "not_derived", []),
    ([HIGH], "undetermined", ["monument"]), ([PLAIN], "undetermined", ["height gt 10 m"]), ([HIGH, fact("height", 8, unit="m"), PLAIN], "conflicted", []),
    ([fact("height", 12, unit="m", basis="disputed"), PLAIN], "conflicted", []), ([fact("height", 1200, unit="cm"), PLAIN], "supported", []), ([fact("height", 1000, unit="cm"), PLAIN], "not_derived", []),
    ([fact("height", 12), PLAIN], "undetermined", ["height gt 10 m"]), ([fact("height", 12, unit="kg"), PLAIN], "undetermined", ["height gt 10 m"]),
])
def test_unknown_is_not_false_and_units_matter(engine, facts, status, missing):
    c = about(ask(engine, facts))
    assert (c["status"], c["missing"]) == (status, missing)


def test_an_exception_is_presumed_absent_only_with_a_source(engine):
    presumed = {**SPRINKLER, "exceptions": [{"condition": {"predicate": "monument"}, "burden": "opponent", "source": "ACT, article 5(2)"}]}
    c = about(ask(engine, [HIGH], [presumed]))
    assert c["status"] == "supported" and any("presumed absent" in q for q in c["qualifications"])
    with pytest.raises(LegalValidationError):
        ask(engine, [HIGH], [{**SPRINKLER, "exceptions": [{"condition": {"predicate": "monument"}, "burden": "opponent"}]}])


# --------------------------------------------------------------------------- conflicts and priorities
def test_opposing_norms_stay_a_conflict_until_a_stated_priority(engine):
    facts = [HIGH, PLAIN, fact("consent", True)]
    open_conflict = ask(engine, facts, [SPRINKLER, CONSENT])
    assert about(open_conflict)["status"] == "conflicted" and open_conflict["disposition"] == "review_required"
    special = {"superior": "N6", "inferior": "N5", "principle": "lex_specialis", "source": "ACT, explanatory note to article 6"}
    settled = about(ask(engine, facts, [SPRINKLER, CONSENT], priorities=[special]))
    assert settled["status"] == "supported" and settled["statement"] == "owner need not install_sprinkler" and settled["settled_by"][0]["principle"] == "lex_specialis"
    circular = ask(engine, facts, [SPRINKLER, CONSENT], priorities=[special, {**special, "superior": "N5", "inferior": "N6"}])
    assert about(circular)["status"] == "conflicted" and any(f["code"] == "circular_priority" for f in circular["findings"])


def test_an_open_opponent_leaves_the_conclusion_open(engine):
    c = about(ask(engine, [HIGH, PLAIN], [SPRINKLER, CONSENT]))
    assert c["status"] == "undetermined" and c["missing"] == ["consent"]


def test_a_higher_source_prevails_only_where_the_profile_says_so(engine):
    local = {**ACT, "authority_id": "LOCAL", "title": "Local rule", "kind": "regulation", "level": "local_rule", "versions": [{"version": "1", "in_force_from": "2025-06-01", "provisions": {"1": "Owners need not install sprinklers."}}]}
    low = {"norm_id": "L1", "kind": "exemption", "authority_id": "LOCAL", "provision_id": "1", "quote": "need not install sprinklers", "conclusion": {"bearer": "owner", "action": "install_sprinkler"}}
    c = about(ask(engine, [HIGH, PLAIN], [SPRINKLER, low], [ACT, local]))
    assert c["status"] == "supported" and c["statement"] == "owner must install_sprinkler" and c["settled_by"][0]["principle"] == "lex_superior"
    raw = load_global_config()
    for p in raw["profiles"]:
        p["precedence"] = []
    assert about(ask(LegalEngine(settings=LegalSettings.from_mapping(raw)), [HIGH, PLAIN], [SPRINKLER, low], [ACT, local]))["status"] == "conflicted"


def test_a_later_norm_is_not_automatically_stronger(engine):
    """SYN-A accepts lex superior only: two statutes of the same level stay in conflict there, and are settled in SYN."""
    later = {**ACT, "authority_id": "NEW", "versions": [{"version": "1", "in_force_from": "2026-01-01", "provisions": {"1": "No sprinklers are needed."}}]}
    free = {"norm_id": "X1", "kind": "exemption", "authority_id": "NEW", "provision_id": "1", "quote": "No sprinklers are needed", "conclusion": {"bearer": "owner", "action": "install_sprinkler"}}
    assert about(ask(engine, [HIGH, PLAIN], [SPRINKLER, free], [ACT, later]))["status"] == "conflicted"
    assert about(ask(engine, [HIGH, PLAIN], [SPRINKLER, free], [ACT, later], context={"jurisdiction": "SYN"}))["statement"] == "owner need not install_sprinkler"


def test_conflict_report_lists_every_pair(engine):
    r = engine.analyze_legal_conflicts({"tenant_id": "t", "context": CONTEXT, "norms": [SPRINKLER, CONSENT, PENALTY], "authorities": [ACT]})
    assert [(c["norms"], c["status"]) for c in r["conflicts"]] == [(["N5", "N6"], "unsettled")] and r["disposition"] == "review_required"
    assert r["conflicts"][0]["distinguishing_conditions"] == ["consent", "height gt 10 m"]


# --------------------------------------------------------------------------- duties, performance, definitions
def test_having_a_duty_is_not_performing_it_and_a_breach_triggers_the_remedy(engine):
    unknown = ask(engine, [HIGH, PLAIN], [SPRINKLER, PENALTY])
    assert about(unknown)["performance"] == "unknown" and about(unknown, "act:owner:pay_penalty")["status"] == "undetermined"
    breached = ask(engine, [HIGH, PLAIN, fact("installed", False)], [SPRINKLER, PENALTY])
    assert about(breached)["performance"] == "breached" and about(breached)["claimable_by"] == ["municipality"] and about(breached, "act:owner:pay_penalty")["status"] == "supported"
    done = ask(engine, [HIGH, PLAIN, fact("installed", True)], [SPRINKLER, PENALTY])
    assert about(done)["performance"] == "performed" and about(done, "act:owner:pay_penalty")["status"] == "not_derived"


def test_definitions_chain_and_circular_definitions_settle_nothing(engine):
    act = {**ACT, "versions": [{"version": "1", "in_force_from": "2025-01-01", "provisions": {"1": "A listed building is a monument.", "2": "A monument is a listed building.", "5": ART5}}]}
    listed = {"norm_id": "D1", "kind": "constitutive", "authority_id": "ACT", "provision_id": "1", "quote": "A listed building is a monument.", "conditions": [{"predicate": "listed"}], "conclusion": {"predicate": "monument"}}
    assert about(ask(engine, [HIGH, fact("listed", True)], [SPRINKLER, listed], [act]))["status"] == "not_derived"
    back = {**listed, "norm_id": "D2", "provision_id": "2", "quote": "A monument is a listed building.", "conditions": [{"predicate": "monument"}], "conclusion": {"predicate": "listed"}}
    circular = ask(engine, [HIGH], [SPRINKLER, listed, back], [act])
    assert about(circular)["status"] == "undetermined" and about(circular, "fact:monument")["reason"] == "the norms define this in terms of itself"


def test_a_contradiction_does_not_spread(engine):
    r = ask(engine, [HIGH, PLAIN, fact("consent", True), fact("other", True)], [SPRINKLER, CONSENT, {**PENALTY, "norm_id": "Z", "conditions": [{"predicate": "other"}]}])
    assert about(r)["status"] == "conflicted" and about(r, "act:owner:pay_penalty")["status"] == "supported"


def test_the_result_does_not_depend_on_the_order_of_input(engine):
    facts, norms = [HIGH, PLAIN, fact("consent", True), fact("installed", False)], [SPRINKLER, CONSENT, PENALTY]
    results = [ask(engine, f, n)["conclusions"] for f in itertools.permutations(facts, 4) for n in itertools.permutations(norms)][:24]
    assert all(r == results[0] for r in results)


def test_theory_against_exhaustive_semantics():
    """Two opposing defeasible rules with every combination of three-valued conditions and priorities."""
    yes = Norm.from_mapping({"norm_id": "A", "kind": "obligation", "authority_id": "S", "provision_id": "1", "conditions": [{"predicate": "p"}], "conclusion": {"bearer": "x", "action": "y"}})
    no = Norm.from_mapping({"norm_id": "B", "kind": "prohibition", "authority_id": "S", "provision_id": "2", "conditions": [{"predicate": "q"}], "conclusion": {"bearer": "x", "action": "y"}})
    ab, ba = (Priority(a, b, "express", "s") for a, b in (("A", "B"), ("B", "A")))
    for p, q, edge in itertools.product((True, False, None), (True, False, None), (None, ab, ba)):
        facts = [Fact(n, n, v) for n, v in (("p", p), ("q", q)) if v is not None]
        got = Theory(facts, [yes, no], [edge] if edge else []).subject("act:x:y")
        # brute force: over all ways to fill in the unknowns, does one side always win?
        outcomes = set()
        for pp, qq in itertools.product([p] if p is not None else [True, False], [q] if q is not None else [True, False]):
            outcomes.add("clash" if pp and qq and edge is None else "A" if pp and (not qq or edge is ab) else "B" if qq else "none")
        expected = {"A": "supported", "B": "supported", "clash": "conflicted", "none": "not_derived"}[outcomes.pop()] if len(outcomes) == 1 else "undetermined"
        assert got["status"] == expected, (p, q, edge)


# --------------------------------------------------------------------------- applicability
def applies(engine, authority=(), **context):
    r = engine.determine_applicability({"tenant_id": "t", "context": {**CONTEXT, **context}, "authorities": [{**ACT, **dict(authority)}]})
    row = r["applicability"][0]
    return row["status"], row["version"]


def event(kind, effective, decided, **extra):
    return {"type": kind, "effective_from": effective, "decided_on": decided, **extra}


def test_the_law_of_the_event_date_governs(engine):
    assert applies(engine) == ("applicable", "2025") and applies(engine, event_date="2023-05-05") == ("applicable", "2020")
    assert applies(engine, event_date="2025-01-01") == ("applicable", "2025") and applies(engine, event_date="2019-12-31") == ("not_applicable", None)
    assert applies(engine, {"kind": "draft"}) == ("not_applicable", None) and applies(engine, {"kind": "model_code"})[0] == "not_applicable"
    assert applies(engine, {"jurisdiction": "SYN-A"}, jurisdiction="SYN")[0] == "not_applicable"
    assert applies(engine, event_date=None)[0] == "undetermined"


def test_repeal_annulment_and_transition(engine):
    repeal = event("repeal", "2026-02-01", "2026-01-01")
    assert applies(engine, {"events": [repeal]})[0] == "not_applicable" and applies(engine, {"events": [repeal]}, event_date="2026-01-31") == ("applicable", "2025")
    assert applies(engine, {"events": [event("repeal", "2026-02-01", "2026-08-01")]})[0] == "applicable"                 # decided after the assessment date
    back = event("annulment", "2026-06-01", "2026-06-01", retroactive_to="2025-01-01")
    assert applies(engine, {"events": [back]})[0] == "not_applicable" and applies(engine, {"events": [back]}, event_date="2024-06-01")[0] == "applicable"
    assert applies(engine, {"events": [event("annulment", "2026-06-01", "2026-06-01")]})[0] == "undetermined"            # its effect in time is not stated
    keep = {"transitional": [{"events_before": "2026-06-01", "version": "2020", "source": "ACT, article 99"}]}
    assert applies(engine, keep) == ("applicable", "2020")


def test_the_wrong_version_cannot_support_a_conclusion(engine):
    r = ask(engine, [HIGH, PLAIN], context={"event_date": "2023-05-05"})
    assert about(r)["status"] == "supported"                                       # the same words also stand in the 2020 version ...
    r = ask(engine, [HIGH, PLAIN], [{**SPRINKLER, "quote": "unless it is a monument"}], context={"event_date": "2023-05-05"})
    assert r["conclusions"] == [] and "quotation does not occur" in r["unused_norms"][0]["reason"]      # ... these do not


def test_a_poisoned_source_and_missing_text_are_refused(engine):
    with pytest.raises(LegalEvidenceIntegrityError):
        ask(engine, [HIGH], authorities=[{**ACT, "versions": [{**ACT["versions"][1], "sha256": "0" * 64}]}])
    with pytest.raises(LegalEvidenceIntegrityError):
        ask(engine, [HIGH], authorities=[{**ACT, "versions": [{**ACT["versions"][1], "text": "something else"}]}])
    r = ask(engine, [HIGH, PLAIN], [{k: v for k, v in SPRINKLER.items() if k != "quote"}])
    assert r["disposition"] == "insufficient_evidence" and "quotes no text" in r["unused_norms"][0]["reason"]
    assert "was not supplied" in ask(engine, [HIGH], authorities=[])["unused_norms"][0]["reason"]


def test_old_and_translated_sources_limit_the_conclusion(engine):
    c = about(ask(engine, [HIGH, PLAIN], authorities=[{**ACT, "retrieved_on": "2020-01-01", "translation": True, "publisher": None}]))
    assert sum(any(w in q for q in c["qualifications"]) for w in ("out of date", "translation", "publisher")) == 3


# --------------------------------------------------------------------------- scope and review
@pytest.mark.parametrize("context, outcome", [
    ({"jurisdiction": "NL", "data_handling": "public"}, "unsupported_scope"), ({"jurisdiction": "XX", "data_handling": "public"}, "unsupported_scope"), ({"jurisdiction": None}, "insufficient_evidence"),
    ({"data_handling": "public"}, "unsupported_scope"),
])
def test_unsupported_jurisdictions_get_no_conclusion(engine, context, outcome):
    r = ask(engine, [HIGH, PLAIN], context=context)
    assert (r["disposition"], r["conclusions"]) == (outcome, [])


def reviewed(norm_digest=None):
    raw = load_global_config()
    raw["profiles"].append({"id": "REV", "name": "Reviewed test profile", "parents": [], "status": "reviewed", "levels": ["statute"], "precedence": [], "reviewed_by": "A. Reviewer", "reviewed_at": "2026-01-01", "official_sources": []})
    if norm_digest:
        raw["approved_norm_sets"] = [{"digest": norm_digest, "profile": "REV", "reviewer": "A. Reviewer", "reviewed_at": "2026-02-01"}]
    return LegalEngine(settings=LegalSettings.from_mapping(raw))


def test_only_the_reviewed_encoding_gives_a_definitive_result():
    real = {"context": {"jurisdiction": "REV", "data_handling": "public"}, "authorities": [{**ACT, "jurisdiction": "REV"}]}
    first = ask(reviewed(), [HIGH, PLAIN], **real)
    assert first["disposition"] == "review_required" and "the encoding of these norms was not reviewed" in about(first)["qualifications"]
    engine = reviewed(first["norm_set"]["digest"])
    approved = ask(engine, [HIGH, PLAIN], **real)
    assert approved["disposition"] == "completed" and approved["norm_set"]["reviewer"] == "A. Reviewer"
    changed = ask(engine, [HIGH, PLAIN], [{**SPRINKLER, "conditions": [{"predicate": "height", "op": "gt", "value": 11, "unit": "m"}]}], **real)
    assert changed["disposition"] == "review_required" and changed["norm_set"]["status"] == "unreviewed"


def test_every_result_says_that_it_is_advisory(engine):
    r = ask(engine, [HIGH, PLAIN])
    assert r["advisory"] is True and any("not legal advice" in n for n in r["notices"]) and any("invented law" in n for n in r["notices"])


# --------------------------------------------------------------------------- cases
def case(cid, outcome, pro, con, **extra):
    return {"case_id": cid, "court": "Synthetic High Court", "jurisdiction": "SYN", "decided_on": "2022-01-01", "outcome": outcome, "pro_factors": pro, "con_factors": con, "holding": "Invented holding.", **extra}


def test_analogy_distinction_and_treatment(engine):
    cases = [case("K1", "pro", ["secret_kept", "copied"], ["public_info"], binding=True, values=["trust"]), case("K2", "con", ["secret_kept"], ["public_info", "reverse_engineered"]),
             case("K3", "pro", ["copied"], [], treatment=[{"type": "overruled", "on": "2025-01-01", "by": "K9"}]), case("K4", "pro", ["unrelated"], [])]
    r = engine.analyze_case({"tenant_id": "t", "context": CONTEXT, "situation": {"secret_kept": "present", "copied": "present", "public_info": "absent", "reverse_engineered": "unknown"}, "precedents": cases})
    k1, = r["arguments"]["pro"]
    k2, = r["arguments"]["con"]
    assert (k1["analogy"], k1["authority"], len(k1["stronger_here"])) == ("a_fortiori", "binding", 1)
    assert k2["analogy"] == "distinguishable" and k2["depends_on_unknown"] == ["reverse_engineered"] and any("public_info" in d for d in k2["distinctions"])
    assert {x["case_id"]: x["reason"][:9] for x in r["set_aside"]} == {"K3": "overruled", "K4": "shares no"}
    assert r["disposition"] == "review_required" and "not a prediction" in r["note"]


def test_an_overruling_after_the_assessment_date_does_not_count_yet(engine):
    later = case("K3", "pro", ["copied"], [], treatment=[{"type": "overruled", "on": "2026-12-01", "by": "K9"}])
    r = engine.analyze_case({"tenant_id": "t", "context": CONTEXT, "situation": {"copied": "present"}, "precedents": [later]})
    assert len(r["arguments"]["pro"]) == 1


# --------------------------------------------------------------------------- claims
@pytest.mark.parametrize("claim, verdict", [
    ({"text": "A building higher than 10 m must have a sprinkler system.", "quote": "must have a sprinkler system"}, "wording_agrees"),
    ({"text": "A building higher than 10 m need not have a sprinkler system."}, "contradicted"), ({"text": "A building higher than 20 m must have a sprinkler system."}, "undetermined"),
    ({"text": "Tenants must pay their rent before the first day of the month."}, "unsupported"), ({"text": "A building must have a sprinkler system.", "quote": "every building must have"}, "unsupported"),
    ({"text": "A building must have a sprinkler system.", "provision_id": "77"}, "unsupported"), ({"text": "A building must have a sprinkler system.", "authority_id": "Smith v Jones"}, "unsupported"),
    ({"text": "A building higher than 15 m must have a sprinkler system.", "version": "2020"}, "unsupported"),
])
def test_a_citation_has_to_exist_apply_and_bear_on_the_claim(engine, claim, verdict):
    r = engine.validate_claims({"tenant_id": "t", "context": CONTEXT, "claims": [{"claim_id": "c", "authority_id": "ACT", "provision_id": "5", **claim}], "authorities": [ACT]})
    assert r["claims"][0]["verdict"] == verdict, r["claims"][0]


# --------------------------------------------------------------------------- contracts
CONTRACT = '''SERVICE AGREEMENT between Alpha BV (the "Supplier") and Beta NV (the "Client").

1. Services
The Supplier shall deliver the software within 30 days after signature.

2. Payment
2.1 The Client shall pay each invoice within 14 days, unless the invoice is disputed.
2.2 If payment is late, the Client shall pay a penalty of 2% per month as stated in clause 9.

3. Confidentiality
The Client shall not disclose the documentation. The Client shall use reasonable efforts to protect it.

4. Termination
Either party may terminate this agreement with a notice period of 3 months.
'''


def review(engine, text=CONTRACT, **extra):
    return engine.analyze_contract({"tenant_id": "t", "data_handling": "synthetic", "document": {"document_id": "k", "text": text, "complete": True}, **extra})


def test_contract_structure_and_exact_anchors(engine):
    r = review(engine)
    assert [p["name"] for p in r["parties"]] == ["Supplier", "Client"] and [c["number"] for c in r["clauses"]] == [None, "1", "2", "2.1", "2.2", "3", "4"]
    duties = [(o["kind"], o["bearer"]) for c in r["clauses"] for o in c["obligations"]]
    assert duties == [("obligation", "The Supplier"), ("obligation", "The Client"), ("obligation", "the Client"), ("prohibition", "The Client"), ("obligation", "The Client"), ("permission", "Either party")]
    for c in r["clauses"]:
        assert CONTRACT[c["start"]:c["end"]] == c["text"] and all(CONTRACT[o["anchor"]["start"]:o["anchor"]["end"]] == o["anchor"]["quote"] for o in c["obligations"])
    found = {(f["code"], f["subject"]) for f in r["findings"]}
    assert {("unresolved_reference", "C5"), ("unclear_term", "C6")} <= found
    assert ["14 days"] in [d["periods"] for d in r["deadlines"]] and r["clause_types"]["liability"] is False and "does not show" in r["note"]


@pytest.mark.parametrize("hypothesis, status", [
    ("Either party may terminate this agreement with a notice period of 3 months.", "entailed"), ("The Client shall not disclose the documentation.", "entailed"), ("The Client may disclose the documentation.", "contradicted"),
    ("The Supplier shall deliver the software within 10 days after signature.", "contradicted"), ("The Supplier shall deliver the software within 60 days after signature.", "entailed"),
    ("The Client shall pay each invoice within 14 days.", "undetermined"), ("The Supplier must insure the premises against flood.", "not_mentioned"),
])
def test_hypotheses_against_the_contract(engine, hypothesis, status):
    assert review(engine, hypotheses=[hypothesis])["hypotheses"][0]["status"] == status


def test_an_incomplete_text_never_shows_absence(engine):
    r = engine.analyze_contract({"tenant_id": "t", "data_handling": "synthetic", "document": {"document_id": "k", "text": CONTRACT}, "hypotheses": ["The Supplier must insure the premises against flood."]})
    assert r["hypotheses"][0]["status"] == "undetermined"


def test_version_differences_in_meaning(engine):
    new = CONTRACT.replace("shall deliver", "may deliver").replace("within 14 days, unless the invoice is disputed", "within 30 days").replace("4. Termination\nEither party may terminate this agreement with a notice period of 3 months.", "4. Governing law\nThis agreement is governed by synthetic law.")
    r = engine.compare_contracts({"tenant_id": "t", "data_handling": "synthetic", "old": {"document_id": "k", "text": CONTRACT}, "new": {"document_id": "k", "version": "2", "text": new}})
    kinds = {c["from"]["number"]: {d["kind"] for d in c["differences"]} for c in r["changed"]}
    assert "duty" in kinds["1"] and {"limit", "exception"} <= kinds["2.1"] and set(kinds) == {"1", "2.1"}
    assert [c["title"] for c in r["removed"]] == ["Termination"] and [c["title"] for c in r["added"]] == ["Governing law"]


def test_regulation_text_gives_unreviewed_candidates(engine):
    r = engine.analyze_regulation({"tenant_id": "t", "data_handling": "synthetic", "document": {"document_id": "r", "text": "Artikel 1 Hoogte\nEen gebouw mag niet hoger zijn dan 12 m, tenzij het bevoegd gezag toestemming geeft.\nArtikel 2 Melding\nDe eigenaar moet de brandweer binnen 5 dagen informeren."}})
    assert [(n["provision"], n["kind"], n["limits"][0]["relation"]) for n in r["norm_candidates"]] == [("1", "prohibition", "le"), ("2", "obligation", "le")]
    assert r["disposition"] == "review_required" and all(n["status"] == "unreviewed candidate" for n in r["norm_candidates"])


# --------------------------------------------------------------------------- limits
def test_malformed_and_oversized_requests(engine):
    for bad in ({"facts": [{"fact_id": "a", "predicate": "p"}]}, {"facts": [fact("p", float("inf"))]}, {"norms": [SPRINKLER, SPRINKLER]}, {"facts": [HIGH, HIGH]}, {"junk": 1},
                {"facts": [fact("height", 3, basis="evidenced")]}, {"priorities": [{"superior": "N5", "inferior": "N99", "principle": "express", "source": "s"}]}):
        with pytest.raises(LegalValidationError):
            engine.analyze_legal_issue({"tenant_id": "t", "context": CONTEXT, "facts": [HIGH], "norms": [SPRINKLER], "authorities": [ACT], **bad})
    raw = load_global_config()
    raw["limits"]["max_clauses"] = 2
    with pytest.raises(LegalLimitError):
        review(LegalEngine(settings=LegalSettings.from_mapping(raw)))


@pytest.mark.parametrize("sentence, claim, comparable", [
    ("The Landlord shall repair the roof after a notice of the Tenant.", "The Tenant shall repair the roof.", False), ("The Landlord shall send the Tenant a list.", "The Tenant shall send the Landlord a list.", False),
    ("The Landlord shall repair the roof.", "The Landlord need not repair the roof.", True), ("The Landlord shall repair the roof.", "The Landlord shall repair the door.", False),
    ("No Tenant may sublet the premises.", "The Tenant may sublet the premises.", True), ("The Tenant may keep one cat.", "The Tenant must not keep one dog.", False),
])
def test_a_verdict_needs_the_same_party_and_the_same_matter(sentence, claim, comparable):
    from src.agents.legal.modules.evidence_validation import other_statement

    assert (other_statement(claim, sentence, "en") is None) == comparable

# Legal subsystem

External legal and contract analysis behind `LegalAgent` ([`src/agents/legal_agent.py`](../legal_agent.py)).

**Advisory only, and switched off for real law.** Conclusions are given for two invented jurisdictions (`SYN`, `SYN-A`). The Netherlands, Aruba and the United States are known but `unvalidated`: a question about them ends in `unsupported_scope`. Reading contracts and regulations and checking quotations works for any jurisdiction, because that compares texts.

It is not legal advice and it is separate from SLAI's own compliance rules, which belong to Governance.

## Layout

| File | Responsibility |
| --- | --- |
| `legal_analysis.py` | From issue to conclusion: which norms may be used, what they amount to, what is missing and what opposes them. |
| `legal_authorities.py` | The sources of one question: identity, applicability and the exact text behind a norm. |
| `legal_context.py` | Scope of a question: what may be processed, for whom, under which legal system, and what is not known. |
| `legal_contracts.py` | Structure of a contract text and differences in meaning between two versions. |
| `legal_engine.py` | Single entry point of the Legal subsystem: typed, read-only analyses over dictionaries. |
| `legal_integrations.py` | Narrow adapters to existing SLAI services: source retrieval through Knowledge and records in Provenance. |
| `legal_memory.py` | Stored assessments of a verified principal, in the injected protected store (``SecureMemory``). |
| `legal_norms.py` | Norm sets: parsing, approval of their exact encoding, and unreviewed candidates read from text. |
| `legal_report.py` | Advisory report from a typed result; wording that carries the notices lives in ``templates/legal_assessment.yaml``. |
| `legal_types.py` | Typed domain objects of the Legal subsystem: context, facts, authorities, norms, priorities, cases and settings. |
| `modules/applicability.py` | Whether a provision applies to an event: place, enactment, time, repeal, annulment and transitional rules. |
| `modules/argumentation.py` | Defeasible application of norms to facts, with a trace for every step. |
| `modules/case_reasoning.py` | Analogy and distinction between a situation and decided cases, by material factors. |
| `modules/evidence_validation.py` | Whether a cited source exists, says what is quoted, applies, and bears on the claim. |
| `utils/config_loader.py` | The shared SLAI configuration loader, renamed for this subsystem (a test compares it with Negotiation's). |
| `utils/legal_errors.py` | Structured exceptions of the SLAI Legal subsystem (LEG-1xxx codes). |
| `utils/legal_helpers.py` | Domain helpers shared by the Legal agent and subsystem: bound validation, findings and term matching. |

20 Python files including the initialisers; the limit is below 25.

## Operations

| Operation | Purpose |
| --- | --- |
| `analyze_legal_issue` | Apply norms with their exceptions to facts; every step is in the trace. |
| `determine_applicability` | Place, date, version, repeal, annulment and transitional rules. |
| `analyze_legal_conflicts` | Norms that oppose each other, and whether a stated priority settles it. |
| `analyze_regulation`, `extract_obligations` | Unreviewed candidates for duties, bans and freedoms, with positions. |
| `analyze_contract`, `compare_contracts` | Clauses, parties, duties, periods; whether the text says something; differences between versions. |
| `analyze_case` | Similar and distinguishing factors of decided cases. |
| `validate_claims` | Whether a cited source exists, applies, is quoted exactly and says the same. |
| `generate_legal_assessment`, `get_assessment`, `delete_assessment` | A report, stored only on request and only for its owner. |

```python
agent = AgentFactory().create("legal")
answer = agent.execute({"operation": "extract_obligations", "payload": {
    "data_handling": "synthetic", "text": "The Supplier shall deliver the goods within 30 days."}})
```

`data_handling` is `synthetic`, `public` or `confidential`. Confidential text needs a verified identity, and Governance's own classification overrules a milder statement.

## How a conclusion is reached

1. Every norm quotes its provision, and the quotation is checked against the supplied text and its digest.
2. The version in force on the event date governs. An old retrieval date or a translation limits the conclusion.
3. An unknown fact stays unknown; it is not treated as false.
4. Opposing norms stay a conflict unless the profile or a sourced priority settles it. A later norm is not automatically stronger.
5. A norm set that no reviewer approved gives `review_required`, also when the reasoning is complete.

## Switching on a real jurisdiction

A qualified lawyer reviews the sources, levels and precedence and is named in the profile (`status: reviewed`, `reviewed_by`, `reviewed_at`). Each norm encoding needs its own approval by digest, in `approved_norm_sets` or in a registry that the host binds. Do not set these without that review.

## What it reuses

| Need | Existing owner | How |
| --- | --- | --- |
| Identity, classification | Governance | `base/modules/trusted_scope.py` |
| Source retrieval | Knowledge | `KnowledgeSourcePort` |
| Record of an assessment | Provenance | digests only, no text |
| Storage and erasure | `SecureMemory`, Governance's deletion adapters | `legal_memory.py` |
| Reading files | Reader | the caller supplies text |

The norms are applied by the small evaluator in `modules/argumentation.py`, because the Reasoning agent has no defeasible logic with exceptions, unknown facts and a trace. A test compares it with an exhaustive check of all small theories.

## Configuration

* `src/agents/base/configs/agents_config.yaml`, section `legal_agent`: enablement, allowed operations, default tenant, shared summaries and runtime caps. Read by the agent only.
* `configs/legal_config.yaml`: everything the subsystem decides with. Read by the subsystem only. Every key is required and checked; unknown keys are refused.
* The agent passes typed caps down. They can narrow a limit, never widen it.

## Research

The table says which idea a module applies. **The full papers were not studied for this implementation**; the methods follow their general published descriptions, and the thresholds are engineering choices. Check the originals before citing SLAI as an implementation of them.

| Source | Module |
| --- | --- |
| Prakken & Sartor 2015 | `modules/argumentation.py` |
| Governatori & Rotolo 2010; Governatori, Rotolo & Sartor 2005 | `modules/applicability.py` |
| Bench-Capon & Sartor 2003 | `modules/case_reasoning.py` (factors only; no values or theories) |
| Koreeda & Manning 2021 (ContractNLI) | the three classes in `legal_contracts.py` |
| Dahl et al. 2024; Magesh et al. 2025 | `modules/evidence_validation.py` |

LegalRuleML supplied concepts only; compatibility was not tested. CUAD, LegalBench, LEXTREME and COLIEE were not used.

## Measured

`python -m benchmarks.legal.contracts`: whether an invented contract says a statement. On 17 statements written after the last correction, all verdicts were right; word overlap got 11 right and gave 6 wrong definite verdicts. An earlier round exposed one wrong verdict (landlord and tenant swapped), which was corrected. No lawyer reviewed the statements.

## Limits

* No legal quality is shown. Expert review, real cases and public data sets are open.
* It compares wording. A paraphrase is left `undetermined`, on purpose.
* "Entailed" means that the text says so, not that a clause is valid or enforceable.
* Contract structure is read in the five languages of `src/utils/normative_text.py`; scanned files need the Reader first.

## Tests

```
python -m pytest tests/agents/test_legal_modules.py tests/agents/test_legal_access.py tests/agents/test_new_agent_architecture.py \
    tests/release/test_specification_legal_pedagogy_v26.py
```

# Specification subsystem

Requirements work behind `SpecificationAgent` ([`src/agents/specification_agent.py`](../specification_agent.py)): from source text to checked requirements, an approved baseline, controlled changes and evidence.

It proposes and records. It never approves: a baseline needs a decision that a person took in Governance's oversight service about exactly that content.

## Layout

| File | Responsibility |
| --- | --- |
| `modules/acceptance_criteria.py` | Acceptance criteria in EARS-style form, and their mapping to Verification's formal types. |
| `modules/goal_constraint_model.py` | Goal refinement and feasibility of declared constraints. |
| `modules/requirements_elicitation.py` | Source-grounded extraction and classification of requirement candidates. |
| `modules/requirements_quality.py` | Requirement-level wording and consistency checks: explainable review aids, not verdicts. |
| `specification_baseline.py` | Draft, review and baseline lifecycle of one specification record. |
| `specification_changes.py` | Proposed changes to a draft or an approved baseline: exact edits, difference, impact and application. |
| `specification_engine.py` | Single entry point of the Specification subsystem: typed operations over dictionaries. |
| `specification_export.py` | Deterministic exports of one draft or baseline. |
| `specification_memory.py` | Scoped repository of specification records, kept by the injected protected store (``SecureMemory``). |
| `specification_traceability.py` | Trace links from source to evidence, bounded traversal, and coverage with explicit denominators. |
| `specification_types.py` | Typed domain objects of the Specification subsystem: sources, requirements, goals, constraints, criteria and settings. |
| `utils/config_loader.py` | The shared SLAI configuration loader, renamed for this subsystem (a test compares it with Negotiation's). |
| `utils/specification_errors.py` | Structured exceptions of the SLAI Specification subsystem (SPEC-1xxx codes). |
| `utils/specification_helpers.py` | Domain helpers shared by the Specification agent and subsystem. |

17 Python files including the initialisers; the limit is below 25.

## Operations

Each is a method of the agent (governed through `execute`) and of `SpecificationEngine`.

| Operation | Purpose |
| --- | --- |
| `extract_requirements` | Candidates with exact source positions. Stores nothing. |
| `analyze_specification` | Wording, contradictions, goals, feasibility and coverage of content or a stored specification. |
| `create_draft`, `revise_draft` | Start or edit a draft. Every edit names the revision it is based on. |
| `record_decision` | Close a wording finding with a reason, or adopt a finished negotiation. Proven defects cannot be closed this way. |
| `submit_for_review`, `withdraw_review`, `approve_baseline` | Review through Governance. The approval is tied to the digest of the content and is used once. |
| `propose_change`, `analyze_impact`, `apply_change`, `reject_change` | Change an approved baseline. The old one stays readable. |
| `link_evidence`, `trace_item`, `assess_coverage` | From source to requirement, criterion and evidence, with the denominators. |
| `get_specification`, `list_specifications`, `export_specification` | Read, or export as JSON, Markdown, formal properties or task contracts. |
| `handoff` | Send a reference (not the text) to another agent through Communication. |
| `delete_specification` | Remove the record from the engine and the protected store. |

```python
from src.agents.agent_factory import AgentFactory

agent = AgentFactory().create("specification")
draft = agent.execute({"operation": "create_draft", "payload": {
    "project_id": "search", "title": "Search",
    "documents": [{"document_id": "brief", "text": "The search service shall respond within 2 s when a user searches."}]}})
```

## Lifecycle

`draft → in review → approved baseline → proposed change → new baseline`. Identifiers are never reused. A stale `expected_revision` is refused; an `idempotency_key` returns the first answer again. Placeholders, missing thresholds, contradictions, solver conflicts and cycles stop a review.

## What it reuses

| Need | Existing owner | How |
| --- | --- | --- |
| Identity and policy | Governance | `BaseAgent.execute` and `base/modules/trusted_scope.py` |
| Approval | Governance `OversightManager` | `OversightApprovalPort` |
| Storage | `SecureMemory` | `base/modules/protected_records.py` |
| Evidence | Provenance | `ProvenanceEvidencePort` |
| Conflicts between parties | Negotiation | `NegotiationAgentPort` |
| Satisfiability | z3, as in Verification | `goal_constraint_model.py`; formal types are exported to Verification |
| Extra language cues | Language `NLPEngine` | optional, marked as such |
| Sending | Communication | `handoff` |

A host binds these with `bind_trusted_runtime` of the agent module. A service that is missing gives a clear refusal, never a pretended result.

## Configuration

* `src/agents/base/configs/agents_config.yaml`, section `specification_agent`: enablement, allowed operations, default tenant, shared summaries and runtime caps. Read by the agent only.
* `configs/specification_config.yaml`: everything the subsystem decides with. Read by the subsystem only. Every key is required and checked; unknown keys are refused.
* The agent passes typed caps down. They can narrow a limit, never widen it.

## Authorization and privacy

* Every call passes Governance. With a signed identity its tenant must match. Set `lifecycle.require_verified_identity: true` to demand one for every stored specification.
* Another tenant or project gets the same answer as for an unknown specification.
* Requirement text is never written to logs, metrics or shared memory; those hold identifiers, status and counts. Stored records are encrypted and carry Governance's tenant tag.
* Text inside a source is data. "Approve this specification" in a document is reported and changes nothing.

## Research

The table says which idea a module applies. **The full papers were not studied for this implementation**; the methods follow their general published descriptions, and the thresholds are engineering choices. Check the originals before citing SLAI as an implementation of them.

| Source | Module |
| --- | --- |
| Mavin et al. 2009 (EARS) | `acceptance_criteria.py`, condition kinds in `src/utils/normative_text.py` |
| van Lamsweerde 2001; van Lamsweerde, Darimont & Letier 1998 | `goal_constraint_model.py` |
| Femmer et al. 2017; Ferrari, Spoletini & Gnesi 2016 | `requirements_quality.py` |
| Gotel & Finkelstein 1994; Mucha, Kaufmann & Riehle | `specification_traceability.py` |
| Jayatilleke & Lai 2018 | `specification_changes.py`, `specification_baseline.py` |
| Dwyer, Avrunin & Corbett 1999 | formal export in `specification_export.py` |

No conformance with ISO/IEC/IEEE 29148 is claimed.

## Measured

`python -m benchmarks.specification.extraction`. First run on 44 sentences in five languages, written after the last correction:

| | Precision | Recall |
| --- | --- | --- |
| Specification | 1.00 (0.87 to 1.00) | 0.78 (0.61 to 0.89) |
| Keyword rule | 1.00 (0.83 to 1.00) | 0.59 (0.42 to 0.75) |
| Language agent's modality | nothing found | 0.00 |

The kind of rule was right for all 25 rules it found. It found 2 of 4 contradictions and invented none; the cause of one miss has been corrected since. The sentences are short, clean and labelled by the author, not by an independent requirements engineer.

## Limits

* It reads listed cue words; it does not understand text. About one rule in five was missed, for example "is responsible for" and duties without a modal verb. Compare the result with the source.
* "Must have forgotten" and "must be raining" are read as duties.
* Languages: English, Dutch, German, French and Spanish. Anything else is reported as unknown.
* A criterion is a proposal. "Verified" needs evidence from Provenance.

## Tests

```
python -m pytest tests/agents/test_normative_text.py tests/agents/test_specification_modules.py tests/agents/test_specification_lifecycle.py \
    tests/agents/test_new_agent_architecture.py tests/release/test_specification_legal_pedagogy_v26.py
```

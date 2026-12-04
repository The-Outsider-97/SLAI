# Collaboration, Orchestration and Factory audit

Audit date: 4 December 2026. Status: implemented and locally verified; broader release acceptance remains incomplete.

## Repository and scope

- Repository: [The-Outsider-97/SLAI](https://github.com/The-Outsider-97/SLAI).
- Maintained branch selected: `SLAI-v.2.5`, commit `3feae98120880453912f6bb49e2fc47ba3ef9104`, tree `b3fb51e150178fe4961bdd6bad36f1537d3f30b8`.
- Selection evidence: this branch's 11:21:41 UTC commit follows the older `main` head (`c0205ede00679b7b19180d26098ee0f8b27a8b7e`, 11:15:47 UTC). No releases were returned. The selected commit includes the Evaluation/Safety revert; that work was not restored.
- Implementation commit: `8138441d67e85896428085e730ff91a20a9dec1b`; [draft PR #124](https://github.com/The-Outsider-97/SLAI/pull/124).
- Review branch: `codex/collaboration-orchestration-factory-audit-v2.5`. Existing package/version strings were preserved.
- The audit used an isolated source snapshot. Before modification, 1,428 source/config/test/document files matched the pinned Git blob hashes. Large model, embedding and application assets were not materialized. Default-agent deployments and hosted model quality were not operationally certified.

## Architecture assessment

These are code-derived responsibilities, rather than interpretations of agent names.

| Component | Verified ownership and interactions | Verification boundary |
| --- | --- | --- |
| `src/agents/collaborative_agent.py` | BaseAgent facade; supplied-agent assignment, risk assessment, project coordination and manager-backed delegation. Agent settings come from central `base/configs/agents_config.yaml`; subsystem helpers use their existing loader. | Real construction, assignment outcomes and delegation failures tested. No production task-quality dataset. |
| `collaborative/collaboration_manager.py` | Composes registry, contracts, eligibility policy, strategy, router, reliability and bounded history. Owns load admission and its executor lifecycle. | Real integration tested. Router/reliability now own execution retries. |
| `collaborative/task_router.py`, `router_strategy.py`, `registry.py` | Resolve eligible executable instances, rank with established strategies, dispatch and publish route evidence. Local supplied-agent assignments remain advisory; the router owns actual execution selection. | Actual registry/router/reliability paths exercised. Dynamic discovery of every agent was not executed. |
| `collaborative/reliability.py`, shared memory/helpers | Same-capability retry and circuit state; shared statistics and diagnostic publication. | Cancellation, returned failures, side effects, callback faults and real SharedMemory CAS tested. Minimal legacy memory stores retain best-effort writes. |
| `src/agents/orchestrator_agent.py` | Inline normalization/sanitization/schema checks; registered specialist onboarding, delegation and ephemeral cleanup. There is no separate Orchestrator subsystem in this tree. | Real Factory/specialist integration tested. Arbitrary public methods remain a trusted-host interface. |
| `src/agents/agent_factory.py` | Infrastructure service, not a BaseAgent. Owns definition lookup, scoped live instances, construction, reuse, exact-instance release and lifecycle. | Real scoped reuse, concurrent construction, shutdown and definition replacement tested. |
| `factory/agent_meta_data.py`, `factory_cache.py`, `runtime_ownership.py` | Definition/version/dependency registry, bounded TTL/LRU cache, existing construction serialization primitives. | Reused rather than adding a second registry/cache/manager. |
| `factory/operations.py`, `orchestration.py`, `metrics_adapter.py` | Bounded specialist specifications, orchestration profiles and deterministic control/adaptation. | Existing algorithms retained. No new learning responsibility was introduced. |
| Remote worker/OOPA support | Factory-owned process fallback and public action dispatch. | Inspected via interfaces; cross-process worker recovery and native dependency failures were not certified by these local tests. |
| Planning workflow and Execution gateway | Host-supplied authorization context, approved capability bindings, durable command admission and reconciliation. | Actual workflow stores and SQLite gateway tests run. These remain the authorization authorities. |
| `delegation_ranker.py`, `src/tuning`, `modules/model_trainer.py` | Existing optional learned ranking and event capture; shared tuning/evaluation/artifact infrastructure; a legacy GUI-oriented trainer also exists. | Ranker loading/inference contracts tested using an explicitly untrained fixture. No production artifact was trained or promoted. |

The current pinned tree has no Governance/Control/Specification Agent implementation to integrate here. Collaboration's eligibility policies were not expanded into a competing authorization authority. Shared logging, configuration loaders, error types and runtime identity contracts remain in use. No new agent, production module, configuration system or external dependency was added.

## Confirmed issues and implemented changes

Priorities describe impact within this audited execution path. Tests and source hashes are in `verification_results.json`.

| Priority | Observed defect and root cause | Owner and implemented behavior |
| --- | --- | --- |
| P0 | A completed operation could be replayed after callback, history or publication failure; accounting sat inside retry boundaries. | Reliability, Router, Manager and facade preserve completed results across diagnostic failures. Manager's redundant outer retry loop was removed. |
| P0 | Unknown mutation completion could trigger same-worker retries or another-agent dispatch. | Shared `runtime_contracts.is_retry_safe` consumes capability-owned idempotency/deduplication guarantees. Requests cannot enable replay by declaring themselves safe. Cross-agent fallback stops after dispatch. |
| P0 | Nested manager/router/reliability retries multiplied the configured attempt budget. | Manager forwards the normalized budget and routes once; Router bounds the reliability policy. Orchestrator retries on the acquired instance and avoids wrapping BaseAgent.execute with another retry loop. |
| P0 | `None`, `False`, blocked/error structures and other returned failures were recorded as success. | Moved the existing BaseAgent predicate into its existing FailureTaxonomy; BaseAgent compatibility hooks remain. Reliability and collaboration layers reuse it. |
| P0 | Manager denial/unknown completion could become a successful local assignment; unsuccessful coordination still reported success. | Facade preserves failure, rejects unsafe local fallback after a manager error, and reports failed/partial coordination. Local assignment remains available when no manager is attached. |
| P0 | Contract rejection could be caught as a validator error and ignored by fail-open configuration. | Explicit rejection now propagates even when evaluator-error fail-open behavior is configured. Cancellation also propagates through routing/policy/contract boundaries. |
| P0 | Orchestrator accepted private action names from a delegation request. | Rejects private/malformed names before registration/acquisition; existing public action compatibility remains. This is not a complete authorization layer for arbitrary callers. |
| P0 | `CommandRejected` called subclass `__str__` before initializing its reason/stage, breaking denial and reconciliation errors. | Initialize required fields before the common error constructor; preserve PermissionError compatibility through the existing hierarchy. |
| P1 | Global Factory lock covered imports and arbitrary constructors, blocking an independently constructed child on another thread. | Reused KeyedSingleFlight by runtime key; constructors run outside the ownership lock. Same-key recursive construction is rejected. Publication checks lifecycle and definition identity. |
| P1 | Concurrent definition replacement could let a retired constructor's error mark its replacement unavailable. | Construction failure accounting checks the current definition under the ownership lock; retired failures cannot poison new definitions. Shutdown cannot publish/leak a newly constructed instance. |
| P1 | Same-qualified-name classes shared constructor signatures; an unbounded parallel cache ignored the disable setting. | Bounded existing cache now checks actual class identity; disabled caching re-inspects. Removed the redundant Python module cache and respect `cache_imports=False`. |
| P1 | Cached micro results were mutable across requests; `hash(repr(payload))` conflated custom objects. | Cheap normalization runs directly. Sanitization caches only flat builtin scalar mappings using full, ordered JSON plus SHA-256; mutable result containers are detached. Other objects bypass caching. |
| P1 | Concurrent shared statistics updates lost increments; follow-up metadata writes could overwrite counts. | Existing helpers commit counts and metadata together through SharedMemory CAS. Exhaustion/failure raises a structured error; non-CAS stores are explicitly best effort. |
| P1 | Cancellation could strand the only half-open circuit probe. | Neutral cancellation releases the reserved slot and propagates; no fabricated success/failure label. |
| P1 | Duplicate task IDs overwrote assignment records after dispatch; default payload settings broke Manager/Router identity correlation. | Validate uniqueness before any delegation. Always forward envelope task/correlation identity. Manager discards another task's stale/concurrent route snapshot. |
| P1 | Malformed/short/non-finite learned predictions could crash ranking or replace the baseline with invalid utilities. | Validate cardinality, structure, finite ranges and utilities; retain established deterministic ranking on invalid output. Validate scales/features/weights. Meta-device construction avoids random initialization during inference loading. |
| P1 | Revision validation lost ValueError compatibility; execution tests used obsolete standalone import loaders. | Preserve the common PlanningError hierarchy and built-in contract. Tests now import real packages. SQLite fixture handles close explicitly on Windows. The nested-scope test was strengthened to assert the guard's explicit prohibition and preservation of outer authority. No protection was relaxed. |
| P1 | Foundation CI did not target `SLAI-v.2.5`. | Extended the existing workflow's branch filters and added the focused contract command before the unchanged complete-suite gate. |

The behavioral changes intentionally reject ambiguous replay and false-success outcomes. Integrations that previously treated `None` as completion must return an explicit successful result. `local_fallback_when_delegation_fails` is still accepted as configuration but no longer authorizes fallback after an invoked manager fails; no reliable cross-agent reconciliation guarantee exists here.

Key candidate source references: `agent_factory.py:950` (signature identity), `agent_factory.py:1103` (construction/reuse), `collaboration_manager.py:394` (single route), `task_router.py:275` (dispatch boundary), `reliability.py:442` (safe retry), `collaborative_agent.py:1085` (delegation outcomes), `orchestrator_agent.py:468` (micro tasks), `orchestrator_agent.py:643` (specialist invocation), and `base/failure_taxonomy.py:119` (shared result semantics). These paths are relative to `src/agents/`.

## Model and trainer assessment

| Existing method / candidate | Classification | Decision |
| --- | --- | --- |
| Weighted routing, capability filtering, bounded specialist validation | Fixed deterministic algorithms | Reuse. A new task classifier would duplicate these responsibilities without demonstrated benefit. |
| BayesianRiskModel | Probabilistic belief updated by deterministic arithmetic | Retain. It is not a new supervised deterministic classifier, and these tests do not establish risk calibration. |
| DelegationRanker MLP | Trainable model; fixed-weight eval inference produces probability/latency scores | Harden its existing contract. No production accuracy, calibration, robustness or net-value claim was made. Its `4p(1-p)` quantity is an uncertainty proxy, not calibrated epistemic uncertainty. |
| PID/adaptation utilities | Deterministic control/optimization methods | Retain. Parameter optimization does not imply a new trainable model. |
| New routing, priority or policy-conformance model | Potential trainable deterministic-inference candidate | Rejected for this change: no representative labeled workload, held-out benefit or distinct adequate responsibility was established. Mandatory authorization cannot be replaced by it. |

No parallel trainer was invented. The current branch already provides `HyperparamTuner`, supervised holdout/nested/time-series evaluation, immutable result contracts and checksummed transactional `TuningArtifactWriter` bundles. A model-specific adapter is justified only after a dataset and benefit are established. The legacy `modules/model_trainer.py` eagerly imports GUI/scikit-learn components and calls `SharedMemory(config)` despite the present no-argument singleton contract; this static compatibility issue was not repaired or reused here.

No production dataset was fabricated. Existing event samples label observed attempts only; unselected agents have no counterfactual outcome. Future training needs versioned provenance, project/task-grouped temporal splits, leakage checks, baseline and ablation comparisons, explicit cost/error objectives and independent held-out promotion gates. The ranking literature motivates checking selection bias; applicability to SLAI remains an inference requiring its own experiment.

The only generated model is an untrained test fixture with four hidden units and seed `20261204`, loaded locally with PyTorch `2.11.0+cpu`. It validates serialization, invalid preprocessing, RNG preservation and repeated CPU predictions. It was not fitted to labels, deployed or published as a model. Cross-version/hardware/GPU bitwise reproducibility was not claimed. Inference still imports Torch only when the optional ranker is instantiated; no training framework was imported into that path.

## Verification

- Initial diagnostic subset on pinned code: **36 failed, 4 passed**, with three new-internal/API checks outside that baseline comparison. All 36 failing case names are present and passing in the final acceptance XML. The final audit file contains 47 cases.
- Existing project/revision/workflow subset before modifications: **47 passed, 1 failed**. The failed ValueError contract was repaired.
- Final combined audit/project/revision/workflow/gateway/guard/boundary run: **127 passed**, one existing `pynvml` deprecation warning. The warning originates in monitoring; this change adds no such dependency.
- Targeted `compileall`: exit **0**.
- Remote CI on the implementation commit: Foundation CI run `47363292145` failed before any recorded step, with runner ID `0`. No executed CI test result or platform cause was available; local passing tests do not establish remote CI success.
- Full `python -m pytest -q`: pinned baseline stops with **20 collection errors**; candidate stops with **18**. No complete-suite pass is claimed, and tests were not skipped to obtain a passing full suite.
- Remaining collection failures include the alignment/pandas/statsmodels API mismatch, knowledge-assurance package-relative imports, `tests.*` package resolution, missing `src.training`, `src.full_system_benchmark`, `applications.splanner`, `train_slailm` and `train_vqc`. Package versions and exact exception messages are recorded in JSON. Large missing application assets and the local environment limit conclusions outside this scope.
- The sandbox-default temp path could not create SQLite journals. Re-running unchanged database tests with TEMP/TMP inside the checkout resolved that environmental obstacle. No database protection was removed.

Commands (from the candidate checkout):

```powershell
$taskTemp = Join-Path (Get-Location) 'tmp/cof-sqlite-acceptance-final'
New-Item -ItemType Directory -Force -Path $taskTemp | Out-Null
$env:TEMP = $taskTemp
$env:TMP = $taskTemp
python -m pytest -q tests/agents/test_coordination_factory_audit.py tests/agents/test_project_coordination.py tests/agents/test_revision_workflow.py tests/agents/test_revision_provenance.py tests/agents/test_commit_reconciliation.py tests/agents/test_workflow_runtime.py tests/test_command_gateway.py tests/test_execution_guard.py tests/test_execution_boundary.py --basetemp=tmp/cof-acceptance-final --junitxml=benchmarks/coordination_factory/acceptance.xml --tb=short
python -m pytest -q
```

The exact compile command and baseline diagnostic selection are in `verification_results.json`. The focused run uses real registries, Factory construction/lifecycle, SharedMemory CAS, SQLite stores and actual Torch state-dict loading. Local probes isolate side effects; they do not establish operation of every specialist, remote worker or production service.

## Performance evidence

Profiling the original micro path identified repeated repr/hash generation and cache lookup overhead. Its exploratory profiled/direct timings are not used as a paired speed comparison.

`benchmark.py` compares the pinned checkout and candidate in fresh processes, alternating order across five repetitions. It records individual-call median and nearest-rank P95, throughput, a separate >=0.5-second CPU pass, separate tracemalloc peaks and process peak RSS. The first six workloads were measured together; the Collaboration workload was appended with the relevant source hashes recorded per measurement phase and the same before/after method. Reproducing all seven in one invocation is supported.

| Workload | Median microseconds: before / after | P95 microseconds: before / after | Throughput units/s: before / after | Python peak bytes: before / after | Process peak MiB: before / after | CPU % of one core: before / after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| normalize_32 | 10.2 / 3.6 | 13.2 / 4.7 | 89,917 / 241,386 | 5,884 / 2,919 | 55.98 / 55.97 | 99.9 / 100.0 |
| sanitize_32 | 10.4 / 13.7 | 13.2 / 18.9 | 86,428 / 65,985 | 5,884 / 26,840 | 56.23 / 56.18 | 99.8 / 99.9 |
| sanitize_large | 43.0 / 30.5 | 55.2 / 40.5 | 21,571 / 29,714 | 24,112 / 54,012 | 57.40 / 57.64 | 96.2 / 96.6 |
| signature_hot | 1.1 / 1.4 | 1.2 / 1.5 | 775,807 / 615,006 | 15,303 / 15,303 | 57.53 / 57.57 | 96.9 / 100.0 |
| factory_reuse | 7.5 / 7.8 | 10.1 / 10.3 | 117,461 / 119,075 | 3,206 / 3,206 | 57.63 / 57.56 | 99.9 / 99.9 |
| factory_parallel_cold | 20,083.6 / 5,376.7 | 20,327.8 / 5,584.4 | 398 / 1,491 | 85,860 / 91,967 | 57.71 / 57.90 | 7.3 / 24.6 |
| collaboration_route | 5,741.4 / 5,728.8 | 6,505.5 / 6,447.0 | 209 / 207 | 298,805 / 293,902 | 60.64 / 60.63 | 98.0 / 98.3 |

Retention: **1000 -> 64 live classes** for 1,000 temporary classes and capacity 64. Traced retained allocation: **4,254,610 -> 1,336,762 bytes**. This is a bounded-cache experiment, not whole-process memory reduction.

The latency gains are workload-specific. Small cached sanitization and hot signature lookup retain measurable overhead for collision-resistant identity and validated bounded caching. Factory reuse is close to baseline; no overall SLAI speedup is inferred. Concurrent construction spends more CPU per wall-clock second because more independent constructors can progress; its explicit simulated wait must be considered when interpreting throughput.

Hardware/software: Windows 11 build 26200, Intel Family 6 Model 151, 16 physical / 24 logical CPUs, 34,141,495,296 bytes RAM; Python 3.12.10, psutil 7.0.0, PYTHONHASHSEED=0. Inputs are synthetic local helper/construction/routing workloads, not a production workload sample. Ordinary cases use 5,000 measured calls per process; Collaboration uses 1,000, with 32 additional calls for its allocation pass; parallel creation uses 40 eight-task batches per process with four threads and an explicit 2 ms simulated blocking constructor wait. CPU values describe one process relative to one core, not total-host utilization. RSS includes interpreter/import costs, and sub-megabyte differences should not be treated as demonstrated memory savings.

The class-retention experiment creates 1,000 temporary classes with cache capacity 64. Its retained-class and Python-allocation results are recorded separately from process RSS. All core benchmark runs report whether Torch was imported. No cross-hardware significance or end-to-end SLAI throughput claim is made. Full per-run measurements are in `benchmark_results.json`.

```powershell
git worktree add ..\slai-cof-baseline 3feae98120880453912f6bb49e2fc47ba3ef9104
python benchmarks/coordination_factory/benchmark.py --baseline-root ..\slai-cof-baseline --candidate-root . --repeats 5 --samples 5000 --output benchmarks/coordination_factory/benchmark_results.json
```

## Scientific and technical evidence

| Source | Relevant evidence, limits and SLAI-specific evaluation |
| --- | --- |
| Saltzer, J. H.; Reed, D. P.; Clark, D. D. (1984), **End-to-End Arguments in System Design**, ACM TOCS 2(4), 277â€“288. [Primary paper](https://web.mit.edu/Saltzer/www/publications/endtoend/endtoend.pdf), DOI `10.1145/357401.357402`. Peer-reviewed. | Discusses placement of correctness functions where application knowledge exists. Supports consolidating retry ownership and preserving authorization at its authoritative boundary; it is not a SLAI performance result. Evaluated here through replay, denial and integration tests. |
| Featonby, Malcolm (2021), **Making retries safe with idempotent APIs**, [AWS Builders' Library](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/). Engineering source. | Explains ambiguous acknowledgments and service-owned deduplication semantics. A token alone supplies no guarantee. Applied here to capability-owned retry eligibility and stopping unsafe cross-agent replay; tested with mutation-then-timeout probes and the durable gateway. No exactly-once external-effect guarantee is inferred. |
| Joachims, Thorsten; Swaminathan, Adith; Schnabel, Tobias (2017), **Unbiased Learning-to-Rank with Biased Feedback**, WSDM. [Primary paper](https://www.cs.cornell.edu/~tj/publications/joachims_etal_17a.pdf), DOI `10.1145/3018661.3018699`. Peer-reviewed. | Establishes a counterfactual approach for biased ranking feedback under observation/propensity assumptions. SLAI's unobserved alternative-agent outcomes motivate a selection-bias assessment; this is an analogy, not validation of a correction for SLAI. New training was rejected pending suitable data and evaluation. |
| PyTorch contributors, **Reproducibility**, [2.11 documentation](https://docs.pytorch.org/docs/2.11/notes/randomness.html). Technical documentation. | Reproducibility is environment-dependent. Loading known weights without random initialization avoids perturbing host CPU RNG. The local fixture verifies that behavior and repeatable CPU outputs; it does not establish cross-device or cross-release identity. |

## Readiness and next acceptance gates

Completed: confirmed execution/cache/circuit/state defects repaired; retry and failure ownership consolidated; no added production module/dependency/model; targeted real integration verified; performance/resource evidence recorded; existing CI extended to the maintained branch.

Remaining P0 release gate: complete repository CI and the full suite must pass in the supported locked environment. The trusted-host/public-specialist interface still needs deployment-specific authorization coverage before exposure to untrusted callers. Workflow authorization and the durable command gateway remain mandatory; cooperative Python guards are not process isolation.

Remaining P1: verify out-of-process worker startup, timeout/recovery, shared-owner leases, shutdown/release callbacks that may block, candidate-specific policy applicability, and all default-agent bootstraps under operational load. This patch does not impose an interrupting timeout on arbitrary in-process constructors. Legacy stores without CAS cannot claim atomic cross-process statistics.

Remaining P2: collect representative privacy-minimal outcomes, define a cost/error objective, validate/calibrate the existing ranker, and add an adapter to the shared trainer only if it beats deterministic routing on independent held-out data. Pin deployed Model Hub revisions and bind preprocessing to the same immutable manifest. Keep selection bias, rollback and mandatory enforcement in the promotion criteria.

This is a locally verified improvement within the audited scope. It is not a production-readiness certification or evidence of improved general intelligence/model accuracy.

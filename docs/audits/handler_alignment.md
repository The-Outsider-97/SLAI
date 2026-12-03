# Handler and Alignment technical audit

## Repository and evidence scope

Audited repository: [The-Outsider-97/SLAI](https://github.com/The-Outsider-97/SLAI).
Selected branch: **SLAI-v.2.5**, commit **c8b8e634c3b391b6ad3e8c3f64418c60d88bc6ab**
(2026-12-03). Its head is newer than v2.4 (2026-11-13) and main (2026-11-15).
No published GitHub releases were returned. Package version strings still saying
2.4 were not treated as branch identity and were not cosmetically changed.

The audit covers both agent facades, all 33 Python modules beneath Handler and
Alignment, their configurations, relevant base execution/recovery contracts,
Governance admission/delegation controls, communication interfaces, and existing
tuning/training contracts. Structural inspection is broader than operational
verification: specialist causal/fairness algorithms, external notification
delivery and production workloads are not certified by these tests.

Direct Git transport was unavailable. Files needed for this audit were obtained
from the pinned commit and verified against Git blob hashes. Unchanged files were
reused only after a hash match. The older v2.4 working tree, including unrelated
language edits, was left untouched. Applications, binary assets and unrelated
modules were not comprehensively executed. The complete repository suite is not
claimed to pass.

## Verified architecture and ownership

| Component | Actual responsibility and boundary |
|---|---|
| `src/agents/handler_agent.py` | Failure normalization, recovery admission, strategy/retry/SLA coordination, checkpoints, telemetry, escalation recommendations. Not generic task routing or a second authorization engine. |
| `handler/handler_policy.py` | Circuit breaker, rolling failure budget and recovery admission. Governance still authorizes execution. |
| `handler/adaptive_retry_policy.py`, `sla_policy.py` | Deterministic retry counts, backoff recommendations and time/attempt budgets. |
| `handler/strategy_selector.py` | Explainable weighted ranking with normalized scores and deterministic argmax; its class name does not make inference stochastic or independently trainable. |
| `handler/failure_intelligence.py`, `escalation_manager.py` | Failure fingerprint/history analysis and structured handoff recommendations. Specialized agents retain planning, evaluation and remediation ownership. |
| `handler/handler_memory.py`, `recovery_state.py` | Bounded operational checkpoint/history storage and recovery-state transitions. Reading a checkpoint is not application rollback. |
| `src/agents/base/issue_handler.py` | Shared issue-specific remediation and actual retry invocation. Now reuses Governance/delegation controls and the common conservative recovery-result check. |
| `src/agents/alignment_agent.py` | Application-facing assessments, risk/review recommendations, bounded evidence/state publication. No policy-clearance authority. |
| `alignment/assessment.py` | Evidence dimensions, coverage, conflict detection, required-evidence checks and descriptive trajectory drift. Confidence is evidence quality, not calibrated probability. |
| `alignment/runtime.py` | Subsystem composition, one private AlignmentMemory, lazy specialists, evidence normalization and optional learned evidence. |
| `alignment/alignment_memory.py` | Alignment history/intervention/model storage; legacy binary loading already requires independently supplied digests. |
| `alignment/bias_detection.py`, `fairness_evaluator.py`, `counterfactual_auditor.py`, `auditors/fairness_metrics.py`, `auditors/causal_model.py` | Specialist statistical diagnostics. Their causal assumptions and statistical validity are not established by a facade test. |
| `alignment/ethical_constraints.py` | Existing broad constraint machinery; the runtime consumes its dynamic alignment-owned registry, not its wider safety/privacy authority surface. |
| `alignment/value_embedding_model.py`, `learned_models.py` | Existing shared text-feature backbone, representation encoder and preference compatibility scorer. Learned output cannot satisfy mandatory policy enforcement. |
| `alignment/train_models.py` | Existing offline model-specific fitting entry point, extended using shared tuning utilities. |
| Both subsystem `utils/config_loader.py`, helpers and errors | Existing subsystem configuration contracts and domain normalization/error schemas. Agent configuration remains in `base/configs/agents_config.yaml`. |
| `alignment/utils/human_oversight.py`, `intervention_report.py` | Oversight/report interfaces; delivery is separate from Governance approval. Email no longer uses invented sender/recipient defaults. |
| `src/tuning`, `src/training/domain_models` | Existing search/evaluation/artifact infrastructure and domain-specific model trainers. DomainSurrogate/uncertainty models have different input/target contracts and are not duplicated here. |

Unverified deployment assumptions: caller-supplied idempotency/input-change
assertions originate from trusted orchestration; Governance is installed and
configured to enforce the relevant capability; downstream synchronous operations
implement their own interruptible deadlines. Unit tests cannot establish these
deployment conditions.

## Confirmed defects and implemented changes

| Priority | Observed defect/root cause | Change and evidence |
|---|---|---|
| P0 | A non-raising task returning `failed`, `degraded`, false or an ambiguous value was wrapped as recovered. | `IssueHandler._success_outcome` validates actual completion. Recovery verification moved to existing base success-taxonomy infrastructure; Handler retains its public helper alias. Parameterized real result tests cover contradictions and negative flags. |
| P0 | Recovery called `perform_task` directly outside the target's execution authority. | Recovery scopes and invocations reuse existing `governed_execution`, `gate_after` and `check_delegable`. A real enforcing GovernanceCore/AgentGate denies the call before target execution. |
| P0 | Unknown idempotency allowed replay; nested issue retries/backoff could multiply the outer budget. | Unknown replay safety requires review. Context-local invocation limits, deadlines, refusal of reentrant budget resets and one outer backoff prevent multiplication. Concurrent tests use one shared IssueHandler with independent budgets. |
| P0 | Remediation could silently rewrite input or toggle lightweight mode inside an ordinary strategy. | Input changes require explicit opt-in; scoped timeout recovery cannot independently enter lightweight mode. Authorized outer fallback remains within the total budget. |
| P0 | Evidence-level requirements and low-confidence required dimensions could be averaged away. | Required evidence contributes to missing/coverage checks; failed required checkers and insufficient required confidence require review. Original reproductions returned aligned; corrected outcomes are uncertain. |
| P0 | Last-write-wins deduplication erased contradictory evidence; aliases discarded later supplied scores. | Identical deliveries deduplicate; contradictory revisions and score aliases remain visible and require conflict review in both orders. |
| P0 | `confidence=0` became 0.75 through an `or` default; malformed required evidence was ignored. | Zero stays zero, invalid signal confidence has zero weight, malformed mapped evidence creates review evidence, and unavailable mandatory constraint interfaces cannot approve. |
| P0 | Shared state could set a readiness marker on an untrained value model. | Imported state cannot establish model readiness or approval. |
| P0 | Artifact hashing and deserialization reopened paths separately. | Manifest and tensor payloads are read once, bounded, hashed, and the same verified bytes are loaded with `weights_only=True`. Non-finite tensor weights are rejected. Active inference retains digest pinning and approval requirements. |
| P1 | Eager package imports and eager specialist construction defeated optional dependencies, initialized unused models and fragmented memory. | Lazy public exports and synchronized subsystem construction retain component/alias access, writable replacement and injection. Replacing the value model invalidates old readiness state. Pure assessment imports succeed with scientific/neural imports explicitly blocked. Optional causal OLS import now uses its narrow module rather than importing unrelated statistics APIs. |
| P1 | Degraded history earned full-success retry bonuses; last strategy exceptions could escape failure accounting; admission could reserve a half-open probe before waiting. | Full recovery and degradation are separated; exception failures are recorded before stopping; preflight checks do not reserve probes, and live admission occurs after backoff. |
| P1 | Operational counters and exported trajectory dictionaries were unsafe to share concurrently; checkpoint reads were described as restoration. | Counters are locked, trajectory operations use snapshots/locks, exports copy score maps, and telemetry distinguishes checkpoint loading from restoration. Domain errors now extend the existing common BaseError boundary while retaining domain schemas. |
| P1 | Oversight email had hardcoded example endpoints, unbounded connection waits and conditional TLS. | Explicit endpoints are required before any connection, STARTTLS is mandatory and connection timeouts are bounded. No email was sent during this audit. |
| P1 | The repository's `tests` namespace could resolve to an installed third-party package. | Added `tests/__init__.py`; no assertions or skip rules were weakened. |
| P2 | Inference recomputed both text representations for similarity after scoring. | The existing scorer and bundle share the same two representations. Exact outputs match the original formula; no new model or inference dependency was introduced. |
| P2 | Trainer accepted duplicate/conflicting labels and provenance crossing groups; its majority baseline used test-label class frequencies. | Duplicates/conflicts and cross-group sources are rejected, row ordering is canonical, and majority choice is learned from training only. |
| P2 | Fitting mutated process RNG/thread settings and published partial directories; retrieval allocated a full quadratic similarity matrix. | Shared tuning utilities scope/restore CPU RNG/thread/determinism state and stage immutable bundles atomically. Retrieval similarities are evaluated in batches. |

The broad error families and specialist algorithms were not cosmetically
rewritten. No new agent, routing system, registry, persistent memory service,
policy engine or training framework was added.

## Model decision and trainer procedure

The existing representation encoder and compatibility head are trainable neural
models with deterministic evaluation in a controlled CPU environment. Sigmoid
scores remain uncalibrated. AdamW fitting is numerical optimization with seeded
stochastic ordering/dropout; it is not a fixed rule and not an authorization
decision. Handler's current ranking, retries, budget checks and state machine are
deterministic algorithms, not newly trained models.

No reviewed, representative Handler outcome dataset or production-approved
Alignment checkpoint was established for this audit. A new task router, priority
predictor or policy classifier would duplicate existing ownership without a
validated target. They were rejected. A new tree/linear scorer was not promoted:
there is no defensible empirical comparison on independent labels. The existing
models and trainer were improved instead; no additional model was approved.

Trainer input JSONL fields: `group_id`, `source_id`, `value_text`, `action_text`,
integer `label` in `{0,1}`. Metadata requires `license`,
`annotation_guidelines`, `source_description`. The loader limits runs to 100,000
pairs and text fields to 8192 characters. Exact duplicate/pair leakage and shared
source IDs across groups are rejected; near-duplicate semantics still need review.

Sorted independent groups are split approximately 60/20/20 using a fixed seed,
with both classes in each split. Training fits parameters; validation selects the
head checkpoint; test data is evaluated after selection. Manifests record group
IDs, hashes, feature schema, seed, epochs/batch size and Python/Torch/device/thread
settings. Metrics include accuracy, Brier error, positive precision/recall and
false-positive/negative rates, plus descriptive representation retrieval. The
training-selected majority predictor and initial untrained model are baselines.

Two actual fixture fits with the same seed produced identical weight tensors and
manifest bytes, and left the caller's RNG/thread/determinism settings unchanged.
These are **synthetic pipeline tests**, not evidence of alignment quality. No
confidence interval or improvement claim is made from those labels. Group-level
uncertainty estimates, representative temporal holdouts, cross-validation,
hyperparameter studies and real deployment baselines remain P2 work requiring
proper data. Existing HyperparamTuner remains the owner of broader search.

```powershell
python -m src.agents.alignment.train_models --data reviewed_pairs.jsonl --metadata dataset_metadata.json --out data/models/alignment/review_001 --seed 42
```

Training output is an unapproved versioned directory with encoder/scorer tensors
and a hashed manifest. Failed runs publish no partial directory; existing versions
are not overwritten. Rollback selects a previous trusted directory and manifest
pin through existing agent runtime configuration. Inference does not import the
trainer or optimizer. Dedicated training processes are recommended because Torch
thread/determinism controls are process-wide; the shared context serializes its
own users but cannot control unrelated code changing those globals.

## Scientific and technical support

| Primary source | Relevance, assumptions and evaluation |
|---|---|
| Gavin C. Cawley and Nicola L. C. Talbot, **On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation**, JMLR 11, 2010, 2079–2107. [Paper](https://jmlr.org/papers/v11/cawley10a.html). Peer-reviewed. | Finite validation/model selection can overfit and bias reported comparisons. Supports separating fitting, selection and final evaluation and rejecting unsupported model promotion. Does not prove a particular SLAI split is independent; provenance/disjointness tests and future reviewed holdouts must establish that. |
| Yonatan Geifman and Ran El-Yaniv, **Selective Classification for Deep Neural Networks**, NeurIPS 30, 2017. [Paper](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html). Peer-reviewed. | Motivates explicit abstention rather than positive decisions with inadequate evidence. Its calibrated risk/coverage guarantees rely on its own statistical construction and data assumptions; SLAI's heuristic confidence does not inherit them. Evaluated here through required-evidence/conflict regression contracts, not claimed statistical risk bounds. |
| Marc Brooker, **Timeouts, retries, and backoff with jitter**, Amazon Builders' Library, 2019. [Primary engineering source](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/). Not peer-reviewed. | Explains side-effect/idempotency risks and amplification from layered retries. Supports one recovery budget and mandatory replay checks. SLAI tests count actual invocations and deny unknown/non-idempotent replay; its production workload distribution remains unmeasured. |
| PyTorch contributors, **Reproducibility**, authoritative technical documentation, accessed 2026-12-03. [Documentation](https://docs.pytorch.org/docs/2.15/notes/randomness.html). Not peer-reviewed. | Seeds and deterministic algorithms have environment/version limitations. Supports recording the execution environment and scoped deterministic CPU fitting. Numeric/tensor equality is tested on this runtime; no cross-device or cross-version bitwise guarantee is asserted. The locally tested Torch version is recorded in benchmark/manifests, not assumed to match the documentation version. |

## Benchmarks

The executable benchmark and complete raw runs are in
`benchmarks/handler_alignment/benchmark.py` and `results.json`. Each original and
modified workload runs in a fresh process, with identical initialized model
weights and deterministic synthetic inputs, 50 warmups, 400 latency observations
per repeat and three alternating-order repeats. Resource accounting uses a
separate run lasting at least 0.5 seconds to avoid Windows CPU timer quantization.
The table below is generated from the final run; throughput and CPU accounting
come from the resource run, not the latency-observation loop.

| Workload | Variant | Median (us) | P95 (us) | Throughput/s | Peak process MiB | CPU, one core % |
|---|---|---:|---:|---:|---:|---:|
| assessment | baseline | 20.80 | 35.40 | 44199.92 | 24.16 | 96.80 |
| assessment | modified | 24.90 | 35.50 | 36189.98 | 24.29 | 99.78 |
| handler | baseline | 28.65 | 37.00 | 32992.91 | 61.10 | 96.85 |
| handler | modified | 54.70 | 78.50 | 15562.96 | 61.15 | 99.76 |
| model | baseline | 1039.85 | 1559.30 | 899.50 | 327.73 | 94.67 |
| model | modified | 724.75 | 1067.40 | 1378.85 | 327.16 | 91.18 |

Hardware/runtime: Windows 11 build 26200, Intel64 Family 6 Model 151, 24 logical
CPUs, Python 3.12.10; Torch CPU inference uses one thread. Peak working set is
whole-process native memory including imports, not isolated model allocation.
There is no established statistically meaningful memory improvement. Model
outputs match exactly across all variants/repeats. Eight constructed assessment
contract cases improve from 3/8 to 8/8; this is regression coverage, not a
representative estimate of general reasoning accuracy.

Profiling original inference recorded 680 `_text_features` calls for 170 scored
pairs (four per pair); the optimized formula uses two. Safety/validation checks
add assessment and recovery overhead. No system-wide speed improvement or
production throughput claim follows from these microbenchmarks.

## Verification commands and results

From the repository root:

```powershell
python -m pytest -q tests/agents/test_handler_alignment_audit.py tests/agents/test_alignment_training_audit.py tests/agents/test_alignment_learned_models_v24.py --basetemp=tmp/audit-regressions-compatible --disable-warnings --tb=short
python -m compileall -q src/agents/handler src/agents/alignment src/agents/handler_agent.py src/agents/alignment_agent.py src/agents/base/issue_handler.py src/agents/base/success_taxonomy.py src/tuning
python benchmarks/handler_alignment/benchmark.py --baseline-dir ORIGINAL_SOURCE_ROOT --out benchmarks/handler_alignment/results.json --samples 400 --repeats 3
```

The baseline directory must contain the untouched source files at their original
repository-relative paths from the audited commit. It is not a second runtime
implementation and is used only to execute the controlled comparisons.

Local focused suite: **55 passed, 1 blocked failure**, four warnings. The failure
is the existing checkpoint-loading test: Windows sandbox `Path.resolve(strict=True)`
raises WinError 5 on a newly created readable model directory. A separate minimal
directory probe reproduces it. The strict check was retained; the test was not
skipped or weakened. Actual training, tensor persistence, manifest hashes,
reproducibility, inference equivalence and enforcing Governance tests executed.
Changed modules compile successfully.

Broader compliance/execution run: **460 passed, 45 skipped, 9 failed and 7 setup errors** in 150.70 s. This first run still lacked current files used by factory/privacy source tests; those snapshot omissions are not attributed to repository defects. After retrieving the pinned agent source files, an explicit rerun of affected integration/manifest/privacy tests gave **20 passed, 1 failed** in 7.19 s. The remaining unchanged `test_satisfaction_expires` fails during cleanup with WinError 32 on `adaptive.db`. The entire broad suite was not rerun after materialization, and no inferred aggregate pass count is presented. Existing skips were not changed.

The baseline commit's GitHub Foundation CI and compliance runs already failed
before these changes (run IDs 47216896752 and 47216896678). Log retrieval returned
404, so no log-based root cause is asserted. Structural inspection also confirms
that the baseline Foundation workflow references absent root files
`setup_lstp.py` and `uv.lock`; its current provisioning contract needs repair.
A focused Linux audit job was added to the existing CI workflow to exercise
these exact tests without depending on that broken provisioning path.

Independent focused Linux CI was attempted on [draft PR #120](https://github.com/The-Outsider-97/SLAI/pull/120), commit `fe0a232f7c130518bfc0a6f515793449adb08b06`. [Run 47227278339](https://github.com/The-Outsider-97/SLAI/actions/runs/47227278339) reported both Foundation CI and Handler and Alignment audit as failed with `runner_id=0`, empty runner names and empty step lists. No test execution is established. The annotation diagnostics tool failed and the public job page was unavailable, so the underlying account/platform reason remains unknown. No green independent CI result is claimed. Final guards prevent reentrant budget resets and preserve the delegating caller identity. Writable component aliases were restored with synchronized subsystem replacement and readiness invalidation. Their added regressions are included in the final local suite. The existing full release gates remain unresolved.

## Readiness and remaining gates

Correctness, recovery authorization consistency, evidence handling, reproducible
fitting and opt-in model inference were improved with executable evidence.
**This is not a production-readiness certification.**

| Priority | Remaining gate |
|---|---|
| P0 | Successful model artifact loading and integrity/approval checks on an unrestricted operational runtime; focused Linux CI must verify the path blocked locally. |
| P0 | Repair and pass the existing complete release CI/provisioning contract; resolve any independently reproduced existing integration failures. |
| P1 | End-to-end workload tests with deployed applications, authenticated evidence producers, configured Governance capabilities, outage/revocation scenarios and real resource contention. Caller idempotency assertions need trusted integration. |
| P1 | Downstream cancellation/timeouts for long-running synchronous recovery work; Handler admission deadlines cannot interrupt arbitrary code already executing. |
| P1 | Independent statistical/causal validation of optional fairness diagnostics and real oversight delivery configuration. SMTP delivery was intentionally not exercised. |
| P2 | Reviewed labels, realistic workload distributions, near-duplicate/leakage review, temporal/group holdouts, calibrated uncertainty, ablations and maintenance-cost comparisons before accepting any additional learned model. |

No unsupported capability, synthetic quality result, independent human review,
green full CI status or newly approved model is claimed.

## Changed files

- `.github/workflows/ci.yml`
- `src/agents/alignment/README.md`
- `src/agents/alignment/__init__.py`
- `src/agents/alignment/assessment.py`
- `src/agents/alignment/auditors/causal_model.py`
- `src/agents/alignment/learned_models.py`
- `src/agents/alignment/runtime.py`
- `src/agents/alignment/train_models.py`
- `src/agents/alignment/utils/alignment_errors.py`
- `src/agents/alignment/utils/human_oversight.py`
- `src/agents/alignment_agent.py`
- `src/agents/base/issue_handler.py`
- `src/agents/base/success_taxonomy.py`
- `src/agents/handler/README.md`
- `src/agents/handler/adaptive_retry_policy.py`
- `src/agents/handler/handler_policy.py`
- `src/agents/handler/strategy_selector.py`
- `src/agents/handler/utils/handler_error.py`
- `src/agents/handler/utils/handler_helpers.py`
- `src/agents/handler_agent.py`
- `src/tuning/tuning_artifacts.py`
- `src/tuning/utils/tuning_helpers.py`
- `tests/__init__.py`
- `tests/agents/test_handler_alignment_audit.py`
- `tests/agents/test_alignment_training_audit.py`
- `benchmarks/handler_alignment/benchmark.py`
- `benchmarks/handler_alignment/requirements-audit.txt`
- `benchmarks/handler_alignment/results.json`
- `docs/audits/handler_alignment.md`

## Key implementation references

| File | Entry point | Line |
|---|---|---:|
| `src/agents/handler_agent.py` | `recovery` | 310 |
| `src/agents/handler_agent.py` | `_execute_strategy` | 776 |
| `src/agents/base/issue_handler.py` | `recovery_scope` | 318 |
| `src/agents/base/issue_handler.py` | `_invoke_task` | 343 |
| `src/agents/base/issue_handler.py` | `_success_outcome` | 360 |
| `src/agents/alignment/assessment.py` | `_deduplicate` | 436 |
| `src/agents/alignment/assessment.py` | `assess` | 506 |
| `src/agents/alignment/learned_models.py` | `load` | 152 |
| `src/agents/alignment/learned_models.py` | `score` | 211 |
| `src/agents/alignment/train_models.py` | `read_reviewed_pairs` | 35 |
| `src/agents/alignment/train_models.py` | `train` | 270 |
| `src/tuning/tuning_artifacts.py` | `staged_artifact_directory` | 34 |
| `src/tuning/utils/tuning_helpers.py` | `reproducible_torch_cpu` | 34 |

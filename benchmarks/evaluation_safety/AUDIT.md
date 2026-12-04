# SLAI Evaluation and Safety audit — 4 December 2026

## Repository and scope

Repository: `The-Outsider-97/SLAI`. Audited maintained branch: `SLAI-v.2.5`.
Base commit: `8809feb69f0353c902d3a5e02ea2c1245030f5dd` (2026-12-04,
“Delete docs directory”). Branch/release inspection found no later maintained
version or published release; `main` was older. The deleted root `docs/` tree
has not been recreated.

This is a scoped implementation and verification pass over the two facades,
their 47 evaluator/safety Python modules, configuration/model contracts,
BaseAgent/Governance boundaries, communication and workflow integration.
Not every application, deployment configuration, external model, hardware
platform or real operational workload has been validated. Source inspection,
executed tests and unverified deployment assumptions are distinguished below.

## Verified architecture and ownership

| Component | Actual responsibility and boundary |
|---|---|
| `evaluation_agent.py` | Coordinates evaluator evidence, lightweight/full validation cycles, issue tracking, optional anomaly detection, test-generation integration and shutdown. Agent settings come from `base/configs/agents_config.yaml`; evaluator modules own their separate configuration. |
| Performance, efficiency and resource evaluators | Classification metrics, measured/available efficiency observations and sampled utilization. Missing observations cannot justify a healthy verdict. Statistical algorithms remain in the existing calculation/statistical components. |
| BehavioralValidator and TestGenerator | Execute configured SUT tests and prepare test proposals. The existing generator already supports local training and disabled/shadow/active modes; no second generator was added. |
| AutonomousEvaluator and PerformanceBudgetEvaluator | Task-set outcome measurements and cross-agent budget contracts. These are measurements, not task dispatch or execution authorization. |
| Adaptive risk, transformer and IsolationForest | Existing Bayesian hazard-rate updating and optional learned anomaly detection. The hazard model is probabilistic; the classifiers/reconstructors have deterministic evaluation paths only under specified numerical conditions. |
| Static analyzer, infrastructure and documentation/certification helpers | Authorized source inspection, controlled deployment integration, evidence/report generation and internal assurance gates. Internal gates are not independent certification or legal compliance. |
| EvaluatorsMemory, IssueDB, utilities/plugin loader | Evaluator-owned history, bounded database fallback, shared helpers, configuration and errors. Existing prior-audit fixes were retained, including parse-error reporting, finite budget evidence and refusal of implicit destructive recovery. |
| `safety_agent.py` | Coordinates existing components, configured authority roles, correlated risk families, action assessment and redacted audit/feedback. It does not execute the assessed action or replace Governance. |
| SafetyGuard and CyberSafetyModule | Content/security inspection and cyber threat indicators. Cyber already has rules, an optional native network, and a separate experimental HTTP32 Torch model integration. |
| AdaptiveSecurity and AttentionMonitor | Email/URL/network indicators and attention telemetry. Attention evidence is advisory. Bundled legacy email/URL artifacts are schema-incompatible and remain degraded; this audit did not relabel or silently upgrade them. |
| ScoreModel and RewardModel | ScoreModel owns deterministic semantic/context scoring. RewardModel owns aggregation and the existing ridge calibrator. No second scoring or calibration owner was introduced. |
| SecureSTPA and SecureHacker | Context-local safety-control analysis and bounded adversarial validation using existing components. STPA already uses ContextVar isolation; an additional global lock was considered and discarded after inspection. |
| SecureMemory and BaseAgent/Governance | Subsystem evidence uses the existing secured shared backend. BaseAgent.execute and Governance retain execution/authorization authority. A Safety assessment cannot grant a Governance permission. |
| `src/tuning`, logging and shared communication | Existing immutable artifact publication, helper/error conventions, `get_logger`/PrettyPrinter and communication contracts are reused. No new agent, registry, manager, logger or training framework was added. |

The older evaluator audit under `src/agents/evaluators/documentation/` describes
several defects that were already corrected in the selected commit. Those
were inspected as existing behavior, not counted as new fixes.

## Confirmed issues and implemented changes

Severity is the audit's engineering assessment, not an externally assigned CVSS score.

| ID / priority | Evidence and root cause | Implemented correction / owner |
|---|---|---|
| ES01 / P0 | Safety marked returned error, empty and malformed reports successful; absent/NaN risk became zero. The initial regression set reproduced these paths. | Validate component evidence before aggregation. Required failures use the existing fail-closed authority handling; invalid risk is never silently accepted. `safety_agent.py:_validate_component_report`. |
| ES02 / P0 | Explicit `blocked=True`, `allowed=False` and nested denials were missed by the top-level block extractor. | Reuse the existing recursive denial helper and extend its recognized explicit denial fields. Enforcing component denials survive averaging. |
| ES03 / P0 | Task context could turn off configured compliance checks and reduce configured inspection depth. | Required/scheduled/context-selected controls run regardless of a task opt-out. Guard depth comes from trusted agent configuration. Optional callers can request extra checks. |
| ES04 / P0 | Deleting a previously loaded Safety configuration returned stale policy. A direct pre-fix probe returned the old dictionary after deletion with TTL=0. | Reload on missing/unreadable-file mtime transitions and on an empty cache. Missing configuration raises rather than serving an old policy. Existing loader contract is retained. |
| ES05 / P0 | Existing anomaly artifacts were deserialized without an independently configured digest. Joblib can execute pickle code. Deep loading did not explicitly require restricted loading. | Both readers require operator-pinned digests and bounded reads; deserialize the verified bytes. Deep Torch loading explicitly uses `weights_only=True`. Missing/untrusted artifacts are rejected. |
| ES06 / P1 | Empty validation, unknown statuses, success labels without native evidence and invalid/zero behavioral counts could be reported normal. | Evidence-aware aggregation, consistent behavioral counts, analysis coverage checks, explicit unknown/missing warnings and deterministic warning ordering. Evaluators retain metric/threshold ownership. |
| ES07 / P1 | Required components could also be disabled; nonfinite/boolean thresholds were clamped into ordinary numbers. | Reject contradictory required/enabled configuration and invalid operator thresholds. |
| ES08 / P1 | Feedback allowed boolean/nonfinite features or labels, duplicated local/shared records, and reported rejected training as successful because a summary existed. | Validate ingress/training rows, deduplicate feedback, preserve raw ratings for validation, and report actual acceptance/promotion outcome. |
| ES09 / P1 | Ridge calibration used only an absolute MSE cutoff; duplicates could leak across the split and dataset fingerprints omitted targets. | Compare effective calibration against current rules, training-mean and available incumbent baselines; deduplicate before splitting, exclude conflicting feature groups, include labels in fingerprints, default promotion off. |
| ES10 / P1 | Native network construction reset process Python/NumPy RNGs; predict changed mode and per-neuron training caches. | Local RNG only; stateless inference calculations; serialize fitting/evaluation/state replacement/snapshots with a per-model RLock. Public method signatures and native JSON model schema remain compatible. |
| ES11 / P2 | Profiling 500 predictions recorded 161,500 numeric checks, largely repeated for each neuron's copy of the same input. | Validate once per layer and reuse existing activation/normalization math. Measured latency and allocation changes appear below. |
| ES12 / P2 | Profiling 1,000 default-path resolutions took 7.7 seconds here; package path resolution ran for every helper configuration lookup. | Memoize the stable canonical package path inside the existing loader. Explicit paths, content mtime checks, force reload, TTL and cache clearing remain supported. |
| ES13 / P0 | All eight Safety components used `memory or SecureMemory.shared()`. SecureMemory is false when empty, so an explicitly supplied empty backend was discarded. A later calibrator loaded a previous instance's state from the unintended shared backend. | Test for `None` explicitly in all eight constructors. Real storage/recall tests verify supplied namespaces retain their records; default shared-memory behavior remains available when no backend is supplied. |

Reward/compliance/adversarial adapters also preserve error fallback risk when
converting component-specific reports; they no longer replace failed outcomes
with an ordinary low/default score. Unsupported research/capability claims in
the Evaluation facade's header were replaced with its actual scope.

Main code locations: `evaluation_agent.py:412,436,701,854,1314`;
`safety_agent.py:765,853,1388,1818,1861,1907`;
`safety/reward_model.py` (see refreshed source index);
`safety/modules/neural_network.py:1068,1293`;
`safety/utils/config_loader.py:36,42,58`.
`source_index.json` records exact final definition lines and file hashes.

## Model and trainer assessment

No additional production model or architecture was justified. Existing rules,
ScoreModel, ridge calibration, native neural networks, IsolationForest,
transformer/test-generator infrastructure and the HTTP model already cover
the candidate responsibilities. No representative reviewed dataset established
that another classifier/router would add net value. No production model was
trained/promoted by this audit.

The existing RewardModel trainer was extended in place. Its input is a list of
feedback mappings with every configured component score and a human rating,
all finite non-boolean numbers in [0,1]. Feedback IDs are preserved;
duplicate features are grouped before the ordered holdout and contradictory
feature/label groups are excluded. Fitting uses the existing float64 ridge
solution with train-only normalization. Runtime still owns only advisory
calibration, never mandatory execution permission.

The synthetic pipeline fixture has 80 unique rows, five configured features,
seed 2026, ridge lambda 0.0001, and a 64/16 ordered training/validation split.
Its explicitly constructed target is `0.1 + 0.6 * first_feature`. Recorded MSE:
rules 0.02543168146; training mean 0.02423146501; fitted validation
5.801037318e-14. This is a mathematical pipeline check, **not evidence of
policy understanding, real threat detection, calibrated confidence or useful
generalization**. It uses calibration weight 1.0 to exercise fitting; default
runtime blending is unchanged. The main fixture was not promoted. Constant
labels with nearly zero fitted MSE are rejected because the mean baseline is
equally good. Duplicate-only feedback cannot meet the training minimum.

`retrain_model(..., artifact_dir=<new-directory>)` uses the existing tuning
staging publisher to write immutable model/training JSON plus SHA-256 manifest.
Existing directories are refused. Fitted coefficients repeat exactly on this
host; metadata IDs/timestamps intentionally differ. Versioned learned state
validates finite dimensions and training bounds; malformed/legacy calibrator
states are refused. Outside observed feature ranges calibration abstains and
the deterministic aggregate remains available. Rejected fits retain the last
accepted in-memory state. Full file-based promotion/rollback operations and
independent production dataset review remain operational work, not claimed
features of this pass.

Candidate fitting and publication use a separate per-calibrator training lock,
so concurrent fits cannot independently select against a stale incumbent.
Inference does not hold that training lock. The injected-memory checks also
prevent experiment instances from reading a prior instance's shared state.

Rules are fixed deterministic algorithms. Ridge is a trainable deterministic
numerical model. Native NN fitting uses seeded randomness and optimization;
its inference has no sampling. Bayesian hazard beliefs remain probabilistic.
Tests establish exact repeatability for the tested CPU operations and 1e-12
scalar/batch comparison tolerance, not universal cross-library/GPU bitwise
identity. No hyperparameter search or real held-out safety efficacy experiment
was fabricated.

## Benchmarks

Fresh Windows 11 processes, Python 3.12.10, NumPy 2.4.4, Intel family 6/model
151, 24 logical CPUs, 34,141,495,296 bytes reported system memory. Same host,
source-pinned baseline files and identical inputs; no training/downloads in
timed loops. Each ordinary kernel ran 3,000 operations x five trials;
configuration lookup ran 200 x five, with 100 warmups. Timing and allocation
passes are separate. See both results JSON files for raw trials, CPU time,
source/model hashes and environment.

| Kernel | Median µs before → after | P95 µs before → after | Median operations/s before → after |
|---|---:|---:|---:|
| Existing native network inference | 97.3 → 52.0 | 114.9 → 61.8 | 11,720 → 21,236 |
| Safety component evidence adapter | 9.0 → 18.0 | 10.2 → 20.7 | 101,251 → 51,214 |
| Evaluation health aggregation | 15.2 → 22.7 | 17.0 → 27.2 | 61,559 → 40,526 |
| Safety configuration lookup | 7,898.4 → 416.6 | 9,103.5 → 682.3 | 129 → 2,232 |

Native median latency fell 46.6%; configuration lookup median fell 94.7%.
The stricter evidence checks cost 9.0 µs and 7.5 µs respectively. These are
explicit correctness costs, not presented as speedups.

| Kernel | Python allocation peak bytes before → after | Median CPU seconds/trial before → after |
|---|---:|---:|
| Native inference | 11,688 → 1,440 | 0.2500 → 0.140625 |
| Safety evidence | 1,158 → 1,908 | 0.03125 → 0.06250 |
| Evaluation health | 5,498 → 7,810 | 0.046875 → 0.078125 |
| Configuration lookup | 3,752 → 1,258 | 1.53125 → 0.09375 |

Whole-process peak RSS was approximately 453 MB baseline / 452 MB modified.
It includes imports, Python/NumPy/Torch and baseline-loader overhead; that small
difference is **not** attributed to an application memory improvement. CPU
percentages in raw trials have Windows timer quantization. No sustained
production throughput, energy, end-to-end user latency or meaningful accuracy
confidence intervals were measured.

Inference parity used 128 bounded vectors for each of five bundled native
architectures (640 comparisons). Maximum observed absolute difference was
0.0, with a stated tolerance of 1e-12. Loading their parameter arrays into a
benchmark does not make legacy production artifacts eligible or establish
their detection quality. The workload is an equal architecture mixture, not
an observed production request distribution.

Reproduce after checking out the base source separately:

```powershell
$env:SLAI_MODEL_SOURCE = 'local'
python benchmarks/evaluation_safety/benchmark.py --variant baseline --baseline-root <base-checkout> --output baseline.json
python benchmarks/evaluation_safety/benchmark.py --variant current --output current.json
```

## Verification

The existing Evaluation baseline passed 43 tests. The first 32 new evidence
regressions produced 31 failures and one pass against unmodified code, after
correcting the test fixture to use the real central configuration loader.
The deleted-configuration defect was independently reproduced before fixing.
Later checks cover real Safety/Evaluation constructors/components, malformed
evidence, mandatory controls, actual local fitting, artifact publication/load,
RNG preservation, concurrent prediction and independent numerical batch/gradient
comparisons. Business behavior is not established by mocks alone.

Final acceptance and broader/baseline-control results are recorded in
`verification.json`. The focused command is also installed in the existing
CI audit job; its existing dependency pins are reused with Matplotlib added
for the already-imported attention/report modules. No production dependency
or lockfile was changed.

Final focused acceptance: **118 passed**, no failures/errors/skips, in 81.15
seconds. The wider current and original-commit controls each produced **118
passed, three failed, six skipped**. The seven isolated communication unit
tests passed. Skips are Windows-inapplicable POSIX/UID native security cases.

Remote implementation commit: `3b858cd800aa245fe27511519fe661350b642717`,
[draft PR #121](https://github.com/The-Outsider-97/SLAI/pull/121).
All 25 published files were compared against local Git blob hashes and matched.
[CI](https://github.com/The-Outsider-97/SLAI/actions/runs/47318534634) and
[compliance](https://github.com/The-Outsider-97/SLAI/actions/runs/47318534591)
were marked failed. All eight jobs report runner_id=0, empty runner names and
no recorded steps; the log endpoint returned empty content. No remote test
execution or cause was established. This is an unresolved CI acceptance gate,
not evidence that the local tests ran or passed on GitHub.

Changed implementation files comprise the two facades; Safety's reward/native
network/configuration loader and configuration; and the seven other Safety
constructors affected by injected-memory selection. Three focused test files,
the existing CI audit job and its dependency pins were updated. Benchmark,
source-index, calibration and verification artifacts accompany this report.

```powershell
$env:SLAI_MODEL_SOURCE = 'local'
$env:TEMP = Join-Path (Get-Location) 'tmp'
$env:TMP = $env:TEMP
python -m pytest -q tests/agents/test_evaluation_agent_core_v24.py tests/agents/test_evaluation_subsystem_v24.py tests/agents/test_evaluation_test_generator.py tests/agents/test_evaluation_safety_evidence.py tests/agents/test_safety_training_validation.py tests/agents/test_safety_agent_integration.py --basetemp=tmp/es-acceptance --tb=short
```

The wider test selection includes Governance agent gates/runtime/model/learning
contracts, workflow execution guards, and native communication. A combined
run exposed three communication unit failures after Governance execution;
the communication unit file alone passed all seven tests. Authorization was
not weakened or tests rewritten to hide this interaction. The original-commit
control reproduced the same 118 passed, three failed and six skipped as the
modified wider selection. The failures therefore predate this change. Exact
test names/statuses are retained in the verification record.

Some Windows runs printed native access-violation diagnostics while importing
pyarrow through pandas/sklearn, although test processes continued. Cause is
unresolved; an isolated pyarrow import exited zero. Torch's pynvml warning and
the imported TestGenerator class collection warning also remain. Initial
snapshot-only missing deployment/SLDC files were materialized from verified
Git blobs before relevant tests; they were not counted as repository bugs.
An earlier long combined run was interrupted to obtain useful diagnostics;
it is not a successful test result. Two new fixture mistakes (wrong input
keys/label type and inherited dropout/BN defaults for gradient checking) were
corrected; no assertion or protection was weakened.

## Scientific/technical evidence

| Verified source | Relevant finding, application and limits |
|---|---|
| Gavin C. Cawley and Nicola L. C. Talbot (2010), *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*, JMLR 11:2079–2107. [Primary paper](https://www.jmlr.org/papers/v11/cawley10a.html) | Peer-reviewed analysis of finite-sample selection bias. Supports separating fitting/selection from independent evaluation. A single synthetic temporal holdout cannot establish generalization; a real frozen test set remains required before promotion. |
| scikit-learn developers, *Ridge* [primary documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) | Documents the existing squared-error plus L2 objective. Supports reusing the present small ridge calibrator rather than adding a classifier. It does not prove that these features/labels fit SLAI's real distribution. Local deterministic fit/baseline tests provide implementation evidence only. |
| Joblib developers, *joblib.load* [primary documentation](https://joblib.readthedocs.io/en/stable/generated/joblib.load.html) | Deserialization can execute Python code. Supports independently pinned bytes before loading. A digest is not a sandbox and remains dependent on trusted operator provenance/configuration. |
| PyTorch contributors, *Serialization semantics* [primary documentation](https://docs.pytorch.org/docs/stable/notes/serialization) | Restricted weights-only loading reduces executable unpickling behavior but does not prevent all denial-of-service or memory-corruption risks. Verified-byte bounds and deployment trust are still required. |
| Python core documentation, *functools.lru_cache* [primary documentation](https://docs.python.org/3/library/functools.html#functools.lru_cache) | Bounded memoization has a coherent thread-safe cache and explicit invalidation. Appropriate for the stable package path, not mutable policy contents. Reload/deletion tests independently verify the retained configuration semantics. |

These sources justify engineering choices; none substitutes for SLAI-specific
evidence or establishes production safety.

## Readiness and remaining work

This pass improves confirmed evidence-boundary correctness, reproducibility
and measured primitive efficiency. It is not a production-readiness declaration.

* P0 acceptance: obtain an actually executed CI run and resolve any resulting
  platform failures; complete deployment-specific authorization/model/artifact
  review. Local execution cannot replace those gates.
* P1: resolve the broader Governance/communication order interaction; validate
  real SLDC delivery and live database/restart/revocation paths in deployment;
  decide the operational requirements for degraded email/URL/HTTP models.
* P1: existing anomaly training still needs representative data provenance,
  independent promotion criteria and clearer unavailable-vs-no-anomaly API
  diagnostics. Its legacy list-returning inference API was not redesigned.
* P2: collect reviewed real feedback/negative/adversarial cases, frozen temporal
  tests, drift/OOD validation beyond feature bounding, repeated baseline
  comparisons and meaningful false-positive/negative intervals. Evaluate all
  existing models before considering another one.
* P2: test numerical tolerances on other hardware/BLAS/GPU runtimes, profile
  actual production request mixtures, address repeated deep-model loading,
  and measure complete application memory/latency. Safety still imports Torch
  through attention and optional existing neural paths; it is not Torch-free.

Missing hosted artifacts, unavailable network/DNS, a local issue-database
fallback and absent real labeled efficacy data are explicit verification
limits. Existing policies, Governance approvals and deterministic enforcement
remain authoritative.

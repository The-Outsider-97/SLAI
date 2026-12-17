# Follow-up to the seven-agent review

4 December 2026. **Implemented improvements; release acceptance remains incomplete.**

## Repository and evidence boundary

Repository: [The-Outsider-97/SLAI](https://github.com/The-Outsider-97/SLAI).
The maintained branch is `SLAI-v.2.5`, base commit
`c60223451e009e4a7238a87d60d755b1dd3783fe`, tree
`c88d47e8549714895b3faabf2958192235a9e891`.
This is the repaired implementation reviewed by Claude, including the merged #124.
Final implemented code: `bd58149e3b1071b0e3326880497eb1c2e00fbddc` on
`codex/agent-review-followup-v2.5`, [draft PR #125](https://github.com/The-Outsider-97/SLAI/pull/125).
Initial implementation commit: `21cc04c9fd26dbd23f9be00441d96ffaf93bafa3`.
Subsequent evidence-only changes do not alter this tested code.
The earlier audit's failure to investigate the wider revert damage was a process
error. Its incomplete source tree is not the baseline for this follow-up.

All tracked Python source was materialized against the pinned Git blob hashes.
The pinned Splanner submodule's 20 runtime/config files were also materialized
and hash-checked. Large application assets, model artifacts and other submodules
were not generally materialized. An incomplete local artifact inventory does not
prove that a deployment lacks its models.

`main` was inspected without modification: head
`c0205ede00679b7b19180d26098ee0f8b27a8b7e`; maintained v2.5 is six commits ahead
and zero behind. The shared history already contains v2.5-era work. This audit
does not authorize resetting or rewriting that history.

## Verified architecture and ownership

| Component | Responsibility retained | Follow-up boundary |
| --- | --- | --- |
| Handler / HandlerMemory | Failure normalization, bounded recovery, retry/strategy advice, checkpoints and operational evidence | Correct recent history and reduce copying; full audit records retained |
| Alignment | Evidence assessment and optional learned scoring | Preserve required-evidence checks and approved, pinned artifact loading |
| Evaluation / Safety | Evidence-based evaluation and safety assessment, with optional model components | Detach cached policy values; make infrastructure imports independent of ML packages |
| Collaborative facade / TaskRouter / ReliabilityManager | Task coordination, eligible-worker selection and controlled execution | Invoke the existing Governance boundary; preserve retry ownership |
| Orchestrator | Inline microtasks, specialist delegation and ephemeral release | Reauthorize retries and govern direct worker calls |
| Factory | Definition lookup, scoped construction, cache and lifecycle ownership | Retain #124's concurrency changes and verify existing integration tests |
| Governance | Authoritative execution, release and delegation controls | Strengthen its existing guard; no parallel policy engine |
| Shared domain trainer | Existing prepare/train/evaluate/benchmark/promote/revoke implementation | Restore its documented CLI entrypoint only |

## Confirmed defects and changes

| Priority | Observed defect / root cause | Implemented correction and evidence |
| --- | --- | --- |
| P0 | Orchestrator cached an authorized bound method across retries. Revocation or authorizer failure after the first timeout did not prevent another call. | Recheck `check_delegable` before each retry; both reproductions initially executed unauthorized work. Cleanup remains in `finally`. |
| P0 | Plain Orchestrator workers bypassed the central processing gate. | Reuse `governed_execution` and `gate_after`; permission/release denials are terminal. `BaseAgent.execute` retains its existing ownership. |
| P0 | TaskRouter invoked worker methods directly, without the central delegation guard or processing scope. | Check every invocation, including retries; govern plain workers through the existing authority. Real GovernanceCore denial tests initially allowed the worker to execute. |
| P0 | The delegation guard validated the class attribute, then used dynamic `getattr(target, action)`. An instance override or custom attribute lookup could substitute another callable. | Reject instance overrides and bind the validated descriptor directly. Preserve ordinary, inherited, static and class methods. Two adversarial regressions failed before the fix. |
| P1 | Reliability could retry permission denials; routing could add another retry layer around `BaseAgent.execute`. | Treat `PermissionError` as terminal; leave BaseAgent's retry budget with BaseAgent. |
| P1 | Collaboration and Safety returned shallow copies of cached nested configuration. Collaboration could also serve cached policy after deletion and return an empty first load with TTL zero. | Detach nested values/defaults and recognize missing/changed files. Four original-behavior regressions failed; Evaluation's existing deep-copy implementation already passed. |
| P1 | `recent_telemetry(limit)` returned the oldest window. Profiling events could occupy the bounded window used for recovery decisions. | Select the latest matching recovery window, retaining chronological output. Reproduced oldest-window and profiler-contamination failures. |
| P1 | Full Handler recovery repeatedly deep-copied large historical evidence bodies that its decision algorithms never inspect. | Add an optional detached decision view to existing memory queries. It preserves current retry, strategy and failure-intelligence facts; ordinary queries retain full records. Equivalence and mutation-isolation tests pass. |
| P1 | Safety text formatting eagerly read and copied the 45 KB configuration even when an explicit bound made the default irrelevant. A marker could also exceed a small requested limit. | Parse explicit bounds without an unused configuration read; retain live default/failure behavior for absent or invalid bounds, and cap long markers. A no-I/O regression and three short-bound cases failed before correction; all final follow-up tests pass. |
| P1 | The condition-expiry test deferred closing its GovernanceCore until after temporary-directory deletion, leaving SQLite open on Windows. | Close the real core before cleanup with `contextlib.closing`; retain all approval/expiry assertions. The isolated test failed before the lifecycle fix. |
| P1 | Eager package imports made unrelated functions require the phone SDK, and basic Safety/Evaluation infrastructure require ML frameworks. | Follow the existing `src.agents` lazy-export pattern. Keep declared public names and last-module-wins resolution. Missing optional SDKs still fail explicitly when requested. |
| P1 | `train_domain_models.py` was absent although documented and tested. | Add a thin entrypoint to `src.training.domain_models.trainer.main`; no duplicate trainer or model. Existing CLI tests verify it. |
| P1 | An Experimentation fault-injection test permanently replaced the shared singleton write method, causing order-dependent failures in Handler, Negotiation, Software, Verification and incident registration. | Scope the injected failure with `patch.object` and assert that real publication resumes afterward. The same ordered 13 cases changed from 11 failed/2 passed to 13 passed. |
| P2 | Negotiation privacy assertions matched `73` inside random IDs. Its off-grid offer was also rejected, so the test never examined a valid offer's summary. | Use a deliberate public ID containing `73`, verify rejection and a valid offer, and assert exact public schemas/values and timestamp bounds. No privacy protection was removed. |
| P2 | Two tests handled any trainer ImportError by replacing real model modules in `sys.modules` with `object`, even when the trainer itself was absent. | Remove that global fallback. Missing-trainer failures remain explicit; real decoder and native-trainer tests no longer inherit fake classes. |
| P2 | The real dictionary test restored CWD after temporary-directory cleanup, which Windows cannot delete while it is the active directory. | Restore CWD inside the temporary-directory scope. Keep every dictionary/correction assertion; the Windows regression now passes. |
| P2 | An accepted fallback setting implied behavior no longer supported. | Deprecate and document `local_fallback_when_delegation_fails`; retain parsing compatibility, default false, and prohibit replay after manager failure. |

Source locations: `src/agents/governance/delegation_guard.py:51`,
`orchestrator_agent.py:645`, `collaborative/task_router.py:769`,
`handler/handler_memory.py:359`, and `handler_agent.py:1065`.
The last four paths are relative to `src/agents/`.

The new root `AGENTS.md` records branch-integrity investigation, honest test
reporting, shared infrastructure reuse and preservation of intentional deletions.

## Models, training and scientific scope

No new learned model was justified or promoted. Existing deterministic recovery
rules, strategy scores and routing remain in their owners. Correcting evidence
selection and authoritative execution has measurable value without training an
additional classifier.

The domain CLI uses the existing shared trainer, dataset/schema/provenance
validation, feature adapters, experiment metadata, artifact and promotion
contracts. This follow-up adds no datasets or model artifacts. Existing
synthetic training tests establish mechanics and reproducibility only; they do
not establish Alignment/Safety quality, policy accuracy or production calibration.

Git history explicitly deleted `train_lantra.py` in
`4c7e7acdbc71cea758461fea14ba29f8f44a04d5` on 2 December. Its legacy tests need
an intentional migration to the maintained native trainer or an explicitly
reviewed restoration. Reintroducing a competing trainer merely to satisfy tests
would disregard that history. `train_vqc.py` is also absent from the pinned tree;
its original implementation was not available. Neither gap was hidden with a
skip or fabricated implementation.

Design evidence:

- J. H. Saltzer and M. D. Schroeder, *The Protection of Information in Computer
  Systems* (1975), Proceedings of the IEEE 63(9), 1278–1308,
  [DOI 10.1109/PROC.1975.9939](https://doi.org/10.1109/PROC.1975.9939),
  [paper text](https://www.cs.virginia.edu/~evans/cs551/saltzer/).
  Complete mediation supports checking each invocation rather than retaining
  authority across retries. It does not prove that SLAI's configured policy is
  correct; revocation, denial, failure and real-core integration are tested here.
- Ivan Levkivskyi, [PEP 562: Module `__getattr__` and `__dir__`](https://peps.python.org/pep-0562/)
  (2017; normative Python specification). This supplies the existing language
  mechanism for lazy exports. Optional-dependency blocking tests and export
  checks verify its specific use in SLAI. Explicit wildcard consumers still
  request every declared export and therefore need the relevant dependencies.

## Performance evidence

`cProfile` of 100 warmed full recoveries attributed 8.74 of 18.30 instrumented
seconds to reading/copying history. Profiling adds substantial overhead; those
times are not ordinary request latency. The original strategy-only benchmark
does not measure the complete recovery pipeline.

The paired component experiment uses original HandlerAgent/HandlerMemory from
the pinned base versus the candidate, with shared dependencies held common.
Each of six fresh-process runs uses 300 warmups, 300 timed calls and a separate
resource pass; order alternates across three repetitions. The scenario invokes
real `Handler.perform_task`, bounded memory and telemetry, with an idempotent
local network-recovery probe. It installs no Governance gate and performs no
external network request.

| Metric (median across three runs per variant) | Original | Modified |
| --- | ---: | ---: |
| Median latency | 31.98 ms | 24.43 ms |
| P95 latency | 42.63 ms | 30.35 ms |
| Throughput | 28.01/s | 42.19/s |
| One-core CPU utilization during resource pass | 97.65% | 97.16% |
| Peak process working set | 70,193,152 bytes | 69,386,240 bytes |

These are local scenario results, not overall SLAI performance or quality
benchmarks. There is no statistical-significance, memory-reduction or
cross-hardware guarantee. Other test processes could contend for resources.
Decision-window correctness changes accompany the optimization; separate tests
compare full and compact views over identical evidence. The measurements were repeated after the final guard hardening; shared dependency
hashes are included in the raw evidence.

Hardware: Windows 11 build 26200, Intel family 6 model 151, 24 logical CPUs;
Python 3.12.10. Raw samples, component hashes and methodology are in
`benchmarks/handler_alignment/review_recovery_results.json`.

Reproduce after preparing a baseline worktree at the exact base SHA:

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:SLAI_MODEL_SOURCE='local'; $env:SLAI_MODEL_OFFLINE='1'
python benchmarks/handler_alignment/benchmark.py --baseline-dir ../SLAI-review-baseline --workloads recovery --samples 300 --warmups 300 --repeats 3 --out recovery-results.json
```

The benchmark reuses original component files inside the candidate dependency
environment. It is not a comparison of complete independent deployments.

The existing benchmark also gained a `safety_bound` workload. It compares the
original helper against the candidate while keeping the hardened configuration
loader common. Three fresh-process repetitions per variant, 50 warmups and
1,000 timed calls use four fixed strings and a 64-character bound. All recorded
outputs match. Median helper latency changed from 1,198.7 to 3.9 microseconds;
P95 from 1,633.2 to 22.0 microseconds. This isolates an unnecessary configuration
read and copy; it is **not** an overall Safety/SLAI speed or quality claim.
CPU, memory, throughput, exact outputs and source hashes are in
`benchmarks/handler_alignment/review_safety_bound_results.json`. Short-bound
behavior intentionally changes to respect the requested limit and is tested
separately. No configuration defaults are cached or silently ignored.

## Verification and remaining acceptance gates

Actual counts, exact pytest argument lists, result-file hashes, source hashes and
failure identifiers are recorded in
`benchmarks/review_followup/verification_results.json`. Runs overlap; their pass
counts must not be added.

| Verification | Result | Interpretation |
| --- | --- | --- |
| Consolidated changed-agent/integration scope, 22 selectors | 326 passed, one failed | The failure is Windows denying private artifact-directory resolution; this run preceded the final bounded-text and database-cleanup extension. |
| Final Safety, evaluation evidence, optional imports and condition lifecycle | 109 passed | Covers the final helper/boundary changes and real condition-expiry behavior. |
| Guard/Handler/coordination integration | 117 passed | Real GovernanceCore and existing concurrency/contract coverage. |
| Ordered singleton-fault reproducer | Before: 11 failed, two passed; after: 13 passed | Same 13 nodes in the same order; no assertions removed. |
| Claude's exact 40 nodes | Before: 12 passed/28 failed; after: 17 passed/23 failed | Remaining: 16 geometry dependency cases and seven missing legacy-trainer cases. |
| Latest collection | 3,025 collected, one collection error | `train_vqc` is absent. Collection is not test execution. |

The initial unfiltered `python -m pytest -q` stopped on three collection errors:
optional phone SDK coupling, uninitialized pinned Splanner source, and missing
`train_vqc`. The first two were addressed. Diagnostic continuation retained the
remaining collection error explicitly.

The instrumented broad run did **not** finish: its last recorder snapshot shows
2,499 passed, 83 failed, 24 skipped and one setup/teardown error among 2,607
cases with completed reports. At that phase 3,013 cases were collected, leaving
406 without completed reports. These are partial observations, **not** a final
candidate suite result. That run had compiled the subsequently fixed singleton
fault-injection and Windows fixture code. Additional persistence, communication,
Reader and file-access failures were observed; not every remaining failure was
individually diagnosed.

The blocking trace identifies `ReaderAgent._run_coroutine_sync -> asyncio.run ->
ProactorEventLoop._make_self_pipe -> socket._fallback_socketpair -> socket.accept`.
The local Windows event loop could not finish initialization. An earlier attempt
was also interrupted after its line-buffered output stopped advancing; that
observation alone did not establish an application deadlock.

An independent, stdlib-only filesystem probe created a private temporary directory,
wrote/read its JSON file, and attempted strict directory resolution before and
after rename. Both directory resolutions raised Windows error 5 while the file
remained readable. This reproduces the artifact-path restriction without SLAI
model code. Integrity, hash-pin and private-directory checks were kept intact.

To reproduce the targeted checks from the repository root in PowerShell:

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:SLAI_MODEL_SOURCE='local'; $env:SLAI_MODEL_OFFLINE='1'
$env:TEMP=Join-Path (Get-Location) 'tmp/review-tests'; $env:TMP=$env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$selectors=Get-Content benchmarks/review_followup/target_selectors.json -Raw | ConvertFrom-Json
python -m pytest -q @selectors --tb=short -o faulthandler_timeout=45
$selectors=Get-Content benchmarks/review_followup/safety_followup_selectors.json -Raw | ConvertFrom-Json
python -m pytest -q @selectors --tb=short
$nodes=Get-Content benchmarks/review_followup/singleton_order_nodes.json -Raw | ConvertFrom-Json
python -m pytest -q @nodes --tb=short
python -m pytest -q
```

The final command currently encounters the genuine missing-VQC collection error.
For diagnostic continuation only, use `--continue-on-collection-errors -o
faulthandler_timeout=60`; it does not turn collection errors into a passing run.

The environment lacks `trimesh`, `manifold3d`, `shapely` and `phonenumbers`.
Installing them failed because PyPI DNS was unavailable. A separate writable-root
attempt at `C:\workspace` was denied by Windows. Native PyArrow imports also
emitted access-violation diagnostics in early eager-import runs. These facts do
not justify weakening geometry assertions or artifact checks.

GitHub CI on the repaired base and the initial PR implementation assigned runner
ID 0 and executed zero steps; all 14 recorded initial-PR jobs were unstarted.
Claude reports account billing as the cause; the connector did not expose the
annotation needed to independently confirm that cause. No CI verification is
claimed. The foundation workflow also requires `uv.lock`, which is absent from
the pinned tree and its path history; `uv` is unavailable locally. Dependency
resolution and a valid lock must be completed in a network-enabled environment.

Remaining work includes a completed whole-suite rerun after fixture cleanup in an
environment permitting its filesystem and event-loop operations, the absent VQC
trainer contract, legacy LANTRA test migration, environment/dependency setup,
successful remote CI, pinned reviewed anomaly artifacts, realistic independently
labeled Safety/Evaluation traffic, and default-agent/remote-worker operational
verification. No release readiness or production policy accuracy is certified.

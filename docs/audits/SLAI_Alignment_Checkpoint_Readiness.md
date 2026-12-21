# SLAI alignment and checkpoint readiness

Reviewed the maintained `SLAI-v.2.5` tree at `ffc6e109d6c00e6747fe8d3c179e266a44be3d82`. The branch qualifies assessment continuity and selected failure paths. A production rollout still requires independent decision-quality evidence, deployment-policy verification, and broader storage recovery tests.

## Findings and implemented changes

| Priority | Observed behavior in the base | Correction and operational effect |
|---|---|---|
| P0 | A non-record in explicit or delegated evidence could disappear while positive scores still supported approval. Malformed dynamic constraint outputs could resemble an empty registry. | Preserve unusable records as required unknown evidence. Reject malformed or inconsistent checker outputs. Risk-based rejection now also sets the review flag used for escalation. |
| P0 | Calling the action path directly could assess tasks while the agent was disabled. | Every assessment reaches the same enabled check and operation budget before evidence is evaluated. |
| P0 | The agent accepted a checkpoint manager but inherited disabled checkpoint support. A shared directory's latest record could belong to another workflow. | Persist a versioned JSON snapshot containing the trajectory, audit counter, last assessment, risk, and decision. Select and validate by the configured shared state key. Restores and assessments on an instance are serialized. Assign distinct state keys to independent workflows sharing storage. |
| P0 | Legacy memory restore changed live fields before both files decoded. | Deserialize independently digest-pinned snapshots, stage all restored fields, and apply them after validation. A failed sidecar decode preserves the live model and history. |
| P1 | JSON agent state was validated, thawed, and frozen again. Failed explicit integrity checks could reread corrupt artifacts. | Reuse the validated immutable JSON tree, require an integer schema version, and bind the actual bytes decoded to the verified digest. Raise the original manifest verification error directly. Latest-by-owner selection skips foreign payload verification on modern manifests. |
| P1 | Configured specialists created redundant private memories. A string-valued false readiness flag could be treated as true. | Inject the subsystem memory at construction, normalize runtime configuration booleans, and capture the model and its provenance together before scoring. |
| P1 | Fairness queries discarded the first neighbour even when ties placed the query row elsewhere. Drift detection copied the entire history. | Exclude the query row by its index and fill preallocated neighbour arrays. Copy only two drift windows. A zero shift stays stable at a zero threshold. |
| P1 | Optional shared storage could report successful evidence preservation after a write failure. Registered callable conditions lost executable behavior. Default templates depended on the service working directory. | Return storage keys only after a successful write. Preserve callable rules internally, distinguish missing context from explicit null, and resolve bundled templates from the installed module. |

## Qualification

The focused suite passed **76 tests**, including 17 new cases. It exercised an actual disk-backed manager, mixed-owner latest selection, false-string readiness, disabled public methods, missing or malformed evidence, tied neighbours, callable constraints outside the repository directory, corrupt legacy model rollback, and data changed between verification and decode. The focused CI invocation now includes these regressions.

A separate AgentFactory run installed the real governance gate with a temporary identity key, approved a positively scored assessment in observe mode, restored its checkpoint after reset, and rejected a malformed governance context without incrementing the restored audit count. Observe-mode approval does not qualify production enforcement. The test did not use a production key or deployment policy.

```sh
OMP_NUM_THREADS=1 python -m pytest -q -rs tests/agents/test_alignment_checkpoint_readiness.py tests/agents/test_handler_alignment_audit.py tests/agents/test_alignment_training_audit.py tests/agents/test_alignment_learned_models_v24.py
OMP_NUM_THREADS=1 python -m pytest -q
PYTHONPATH=. OMP_NUM_THREADS=1 python benchmarks/handler_alignment/benchmark_readiness.py
```

| Local operation | Pinned base | Revised |
|---|---:|---:|
| Verified load and decode of 2,000 JSON observations | 22.4584 ms | 10.1207 ms |
| Drift, 120 retained rows, window 8 | 0.0102 ms | 0.0089 ms |
| Drift, 100,000 retained rows, window 8 | 1.0347 ms | 0.0098 ms |

Measurements are medians of seven batches using the same Python 3.12 environment and benchmark script on both trees. Each batch used four disk-backed loads or 200 drift evaluations. At the smaller history size both implementations were around ten microseconds. The larger gain comes from bounding work independently of retained history. These timings do not establish end-to-end throughput, cold-storage performance, or decision accuracy.

## Release gates

1. **Decision quality and provenance.** The agent evaluates supplied scores and declared sources. Validate evidence origins at the deployment boundary. Measure false approvals, false escalations, missing-evidence coverage, and subgroup outcomes on independently adjudicated held-out tasks before selecting production thresholds.
2. **Recovery scope.** The durable agent snapshot covers assessments. The deployment must independently provision its active rule registry, specialist artifacts and readiness, and governance configuration. Test that a fresh worker restores those prerequisites before it serves traffic. A state key establishes a selection namespace, not authenticated tenant isolation.
3. **Storage recovery.** Legacy full-memory writes still publish the pickle and model separately. Test interruption between writes and migrate to generation-based publication before relying on that format for unattended recovery. The verified-byte comparison covers the JSON agent-state codec. Exercise concurrent replacements and interrupted restores on the other codecs and supported filesystems.
4. **Concurrency and release qualification.** Measure end-to-end p95/p99 latency with simultaneous assessments, checkpoints, and a slow shared-memory sink. The per-instance lock covers result publication. Verify CI, governance enforcement with deployment identities, and the complete application checkout before release.

The complete suite stopped during collection with two errors. The SPT browser test imports `applications.spt.app` and the VQC trainer test imports `train_vqc`. Neither import target is present in the pinned Git tree. The SPlanner submodule was initialized at its recorded commit before the final run. The two collection errors leave repository-wide qualification open.

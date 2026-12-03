# Experimentation subsystem

Reusable experiment-design, preregistration, execution, analysis and evidence logic behind `ExperimentationAgent`
([`src/agents/experimentation_agent.py`](../experimentation_agent.py)). The agent is a thin `BaseAgent` façade; hypotheses,
designs, randomization, statistics, validity checks, evidence manifests, memory and configuration live here.

**Default posture: offline and fail-closed.** Planning operations are stateless. A study can run without any approval only
when its protocol is an `offline_sandbox` and its evidence is *not* `real_randomized`. Anything that touches a live system,
people, hardware or sensitive data needs a Governance approval **bound to the exact protocol digest**, and a request can never
carry code: the protocol names a `runner_id`, and the composition root decides which trusted adapter that id means.

## What it does

```
hypothesis ──► protocol (preregistered, digest-pinned) ──► authorize ──► randomize ──► run ──► validity ──► analyze ──► report
   │                │ amend = new immutable revision            │ approval        │ seed      │ sealed      │ causal      │ manifest
   └ exploratory    └ post-outcome amendment voids              └ single use      └ digest    └ digest      └ assessment  └ provenance
     vs confirmatory   confirmatory status                                                                                  └ reproduce / replicate / synthesize
```

* **Scientific lifecycle (P0).** Falsifiable hypotheses (superiority, non-inferiority, equivalence, two-sided) with a stated
  smallest meaningful effect; preregistered protocols; deterministic randomization; budgets; multiplicity-controlled
  analysis; threats-to-validity checks; reproduction vs independent replication; reports; a bounded local runner and a
  documented import path for simulated / replayed / observational data.
* **P1 modules (each backed by exact mathematics and tests).** Sequential stopping rules, expected information gain and
  budget-constrained selection, causal-assumption assessment with non-compliance analysis, and evidence synthesis.
* **Nothing is promoted.** `handoff` sends an *evidence reference* (ids, digests, decision, caveats) to Knowledge, Learning,
  Reasoning or Evaluation. The receiving agent owns any belief update.

## Layout

| File | Responsibility |
| --- | --- |
| `experimentation_engine.py` | Composition root and public request API (`ExperimentationEngine`): one dict in, one dict out; ports for approvals, runners, provenance, communication. |
| `experimentation_protocol.py` | `ProtocolManager`: strict parse, canonical form and digest, amendments, method × design compatibility matrix. |
| `experimentation_session.py` | `Experiment` / `Run` / `ExperimentRegistry`: state machine, optimistic revisions, idempotency, budget ledger, sealed observations, snapshot/restore. |
| `experimentation_analysis.py` | `Analyzer`: method selection, estimation, typed decisions, multiplicity, sequential reports, Markdown rendering. |
| `experimentation_evidence.py` | `EvidenceManager`: run and report manifests, integrity verification, provenance recording, reproduction package. |
| `experimentation_memory.py` | Adapter to `SecureMemory` (sessions, observations and evidence kept as separate records). A no-op when no store is bound. |
| `experimentation_types.py` | Enums, the validated settings schema, `ExperimentationSettings`, `RuntimeLimits`, `Hypothesis`, `Endpoint`, `Budget`, `Environment`. |
| `modules/hypothesis_engine.py` | Hypothesis parsing, confirmatory-readiness report, textual decision rule. |
| `modules/experimental_design.py` | Two-arm, paired, blocked, cluster and 2-level (fractional) factorial designs; resolution and aliasing. |
| `modules/randomization.py` | Deterministic assignment (hash, permuted block, stratified), verification by recomputation, SRM and covariate balance. |
| `modules/power_analysis.py` | Sample size, power, minimum detectable effect and precision; every variance input must carry a source. |
| `modules/sequential_testing.py` | SPRT (Bernoulli, normal with known variance) and a bounded-observation confidence sequence. |
| `modules/information_gain.py` | Exact expected information gain for three explicit models; Pareto/budgeted selection. |
| `modules/causal_experiment.py` | Identification checklist (randomization, positivity, interference), ITT / naive per-protocol / Wald CACE. |
| `modules/validity_analysis.py` | SRM, pseudoreplication, attrition, differential attrition, drift, leakage, contamination, protocol deviation. |
| `modules/replication_engine.py` | Reproduction vs independent replication, replication comparison, fixed/random-effects synthesis, heterogeneity. |
| `utils/experimentation_errors.py` | `ExperimentationError(BaseError)` taxonomy, codes `EXP-1xxx`. |
| `utils/experimentation_helpers.py` | Validation, strict canonical JSON and SHA-256 digests, per-scope RNG streams, formatting. |
| `utils/config_loader.py` | The shared SLAI config loader, renamed for this subsystem (kept in parity with the Negotiation loader; a test enforces it). |
| `configs/experimentation_config.yaml` | Every limit, threshold and method list the subsystem decides with. |
| `templates/*.yaml` | Three validated protocol templates: controlled experiment, paired benchmark, replication study. |

Reused rather than re-implemented: `BaseAgent` / `AgentFactory` governed `execute`, `main_config_loader`,
`assert_valid_config_contract`, `SecureMemory`, `ProvenanceAgent.record_event`, sender-bound `AgentCommunication`, the shared
`Statistics` helpers and the Optimization subsystem's `ParetoEfficiency`.

## Configuration ownership

* `src/agents/base/configs/agents_config.yaml`, section `experimentation_agent`: enablement, allowed operations, default
  tenant, shared-summary publication and **runtime caps** (`max_units`, `max_runs`, `max_concurrency`, `max_sessions`,
  `max_lifetime_seconds`, `max_message_bytes`, `timeout_seconds`). No statistical parameters.
* `configs/experimentation_config.yaml`: everything the subsystem decides with. Every key is required and validated (type,
  finite value, range, cross-field compatibility); unknown keys are rejected.
* The agent reads only its own section through `src.agents.base.utils.main_config_loader` and passes typed `RuntimeLimits`
  down. It never imports the subsystem loader. The engine enforces the **stricter** of the two limit sets, so a cap can
  narrow the subsystem and never widen it.
* Each experiment pins the validated settings fingerprint it was preregistered under. A stored experiment fails closed if
  the configuration changed underneath it.
* `defaults` (alpha, power, confidence level, multiplicity) are conveniences for exploratory work and what-if sizing. A
  confirmatory protocol must declare analysis, stopping rule and sample-size basis itself; omissions make it exploratory and
  are listed in `defaulted_fields`.

## Operations

All are `ExperimentationAgent` methods (each governed through `execute`) and `ExperimentationEngine` methods taking a dict.

| Operation | Purpose |
| --- | --- |
| `formulate_hypothesis` | Validate a hypothesis; report whether it is confirmatory-ready and what is missing. |
| `design_experiment` | Validate a design; report arms, allocation, factorial resolution and aliasing. |
| `estimate_sample_size` | Sample size, power, MDE or precision, with sourced variance inputs. |
| `plan_information_gain` | Expected information gain of one experiment, or budgeted selection among candidates. |
| `register_protocol` | Preregister (new experiment); idempotent for the identical protocol under the same id. |
| `amend_protocol` | New immutable revision; a post-outcome change to analysis terms voids confirmatory status. |
| `authorize` | Policy basis for sandbox runs, or Governance approval request/verification bound to the digest. |
| `randomize` | Create a run and its re-verified assignment (`primary`, `replication`, `pilot`, `selection`). |
| `execute_run` | Run through the bound trusted runner with budgets, retries only for idempotent runners, cooperative cancellation. |
| `submit_observations` | Import path for simulated, replayed, observational or imported (hash-attested) evidence. |
| `check_validity` | Threats to validity and integrity, without analysing outcomes. |
| `assess_causal` | Identification assumptions; optional ITT / per-protocol / CACE from supplied compliance data. |
| `evaluate_stopping` | Replay the preregistered sequential rule on the data so far (the only sanctioned interim look). |
| `analyze` | Verify, assess, analyse with the preregistered plan, and write the report and its manifest. |
| `reproduce` | Re-derive a stored analysis from the sealed data and compare within tolerance. |
| `compare_replication` | Compare an independent replication with the original (refuses non-independent data). |
| `synthesize_evidence` | Pool comparable, independent analyses; random effects only for k ≥ 3. |
| `get_report`, `get_status`, `list_experiments` | Read access, including a reproduction package. |
| `cancel`, `delete_experiment` | Cooperative cancellation; deletion of a finished experiment and its stored observations. |
| `handoff` | Send an evidence reference to Knowledge / Learning / Reasoning / Evaluation. |

## Methods

The compatibility matrix is also returned by `ProtocolManager.compatibility_matrix()` and is exactly what the engine enforces.

| Design | Outcome | Method | Notes |
| --- | --- | --- | --- |
| two-arm | continuous | Welch t | Satterthwaite df; units are the replicate. |
| two-arm | binary | Newcombe hybrid-score difference | p-values by interval inversion. |
| paired | continuous | paired t | Condition order randomized per unit. |
| paired | binary | McNemar exact (or paired t, ≥ 30 pairs) | Exact test on discordant pairs. |
| blocked | continuous / binary | blocked paired t | Blocks are the independent replicates. |
| cluster | continuous / binary | cluster-mean t | Clusters are the replicates; unweighted. |
| factorial (2-level, full or regular fraction) | continuous | OLS on coded effects | Effects reported as mean(high) − mean(low); needs replicates for pure error. |

**Decisions are typed, never "accept the null".** `supported`, `significant_practically_uncertain`, `non_inferior`,
`equivalent`, `evidence_against_meaningful_effect`, `inconclusive`, plus `invalid` and `unsupported` when validity findings or
an unsupported design prevent a trustworthy conclusion. A non-significant result is `inconclusive`. Equivalence is claimed only
through two one-sided tests against a **predeclared positive margin**; evidence against a meaningful effect requires a precise
interval that excludes the smallest meaningful effect. Multiplicity across endpoints is Holm (default), Bonferroni or, with a
declared intent, Benjamini–Hochberg.

**Sample size and power** use the noncentral t distribution for t designs (cluster designs at cluster level with the design
effect `1 + (m − 1)·ICC`) and the standard normal approximation for two proportions, which is reported as an approximation and
checked by Monte Carlo against the Newcombe analysis in the tests. No variance is invented: a missing sourced SD or baseline
rate is rejected.

**Sequential rules** are supported for paired designs: an SPRT for Bernoulli data or normal data with known variance, and a
time-uniform confidence sequence for bounded observations. After a rule fires, units that were never dispatched are not
counted as attrition, no fixed-horizon p-value is reported, and the run is labelled `stopped` by its prespecified rule.

**Validity findings** (severity `info` / `warning` / `major` / `critical`): `sample_ratio_mismatch`, `pseudoreplication`,
`missing_outcomes`, `differential_attrition`, `covariate_imbalance`, `instrumentation_drift`, `cross_arm_contamination`,
`assignment_mismatch`, `unknown_unit`, `leakage`, `protocol_deviation`, `small_sample`, `measurement`, `evidence_integrity`.
A `critical` finding blocks a confirmatory claim; a `major` finding downgrades it to inconclusive.

**Reproduction is not replication.** `reproduce` re-derives statistics from the same sealed data (it says nothing about
whether the effect is real). `compare_replication` requires new units and a new seed and refuses overlapping data;
`synthesize_evidence` refuses analyses whose estimand digests differ.

## Evidence kinds and governance

`real_randomized`, `simulated`, `offline_replay`, `observational` and `imported` are never mixed or relabelled, and each
report carries its kind. Simulated and replayed results are labelled as such and never presented as real-world effects.
`real_randomized` evidence can only come from a bound runner, never from request data. `imported` evidence needs a SHA-256 of
its source. Every run is sealed with a data digest; a manifest records the protocol digest, assignment digest, unit-set digest,
seed, environment, usage and deviations, and is registered as an artifact in the provenance ledger (observations are never
sent there). With `evidence.require_provenance: true`, completion fails closed when no provenance port is bound. Verification
re-hashes the stored observations **and** the stored assignments against the sealed digests, so a swapped arm or an edited
outcome is reported as `evidence_integrity` and a `reproduce` call returns `reproduced: false`.

## Trusted runtime binding

```python
from src.agents.experimentation_agent import bind_trusted_runtime
bind_trusted_runtime(agent, memory_store=secure_memory, approvals=governance_port,
                     runners={"sandbox_runner": adapter_or_callable}, provenance=provenance_agent, communication=comm)
```

The hook is module-level on purpose: a public method would be registered as a delegable Governance capability. A runner is
`func(unit, arm, context) -> {"values": {...}, "cost": x, "compute_seconds": y}` (or an object with `run_unit` and an
`idempotent` flag). The context carries a per-unit seed derived from the run seed, so a run reproduces regardless of thread
timing, and a `cancel` event that the runner should honour.

## Security and privacy

* Strict schemas everywhere: unknown fields, non-finite numbers, booleans-as-numbers and oversized messages are rejected.
* Observations, unit identifiers, seeds and covariates are never written to logs, errors, previews or shared memory; the agent
  publishes only ids, status, revision and counts. Runner exception text is never copied into results.
* Digests are strict SHA-256 over canonical JSON. The repository's `stable_fingerprint` helper truncates collections above 50
  items, so it is deliberately **not** used for evidence.
* Approvals are single-use and bound to protocol digest, risk class, evidence kind, runner and budget; amending a protocol
  needs a fresh approval.
* Sessions, observations and evidence are tenant-scoped; a stored session of another tenant is never loaded.

## Tests

`tests/agents/test_experimentation_*.py`: architecture and contract, statistics against independent references (G*Power values,
SciPy, Newcombe 1998's published example, closed forms and brute force), Monte-Carlo ensembles (type I error, power, interval
coverage, Holm FWER, BH FDR, optional-stopping inflation vs SPRT / confidence sequence, pseudoreplication), design / validity /
causal / template tests, engine lifecycle (state machine, budgets, approvals, cancellation, concurrency, tamper detection,
replication, persistence, hand-off, provenance, sequential stopping) and agent integration. All ensembles use fixed seeds.

## Limitations and unsupported items

* **Not implemented, and rejected rather than approximated:** response-surface / central-composite / Box–Behnken designs, Latin
  squares, crossover designs, adaptive allocation, Bayesian hierarchical models, group-sequential alpha spending and
  multi-arm bandits. Sequential rules are paired-design only and the confidence sequence needs bounded observations.
* Interference is a declared assumption, not something the subsystem can test. Clusters are analysed unweighted.
* Paired binary differences use a normal approximation (hence the 30-pair floor); McNemar exact is available.
* The two-proportion sample-size formula is an approximation, and the Newcombe analysis is slightly conservative, so empirical
  power can sit a few points below target.
* CACE assumes monotonicity and the exclusion restriction, and its interval is a robust normal approximation.
* Information gain assumes the caller's priors; additivity across candidates is a declared independence assumption.
* Non-randomized evidence yields association only; causal identification from observational data is escalated to the
  Reasoning agent, not attempted here.
* Single-process engine: state lives in memory with optional `SecureMemory` recovery, not a distributed lock.
* **YAML:** write the hypothesis key `"null"` quoted in protocol files. Unquoted, YAML parses it as the null value and the
  protocol is rejected. Also write floats like `1.0e-9` (not `1e-9`), which PyYAML reads as a string.

## References

Welch (1947) *Biometrika* 34; Satterthwaite (1946) *Biometrics Bulletin* 2; Wilson (1927) *JASA* 22; Newcombe (1998) *Statistics
in Medicine* 17:873–890; McNemar (1947) *Psychometrika* 12; Schuirmann (1987) *J. Pharmacokinetics and Biopharmaceutics* 15;
Lakens (2017) *Social Psychological and Personality Science* 8; Lakens (2022) sample-size justification, *Collabra: Psychology*
8; Holm (1979) *Scand. J. Statistics* 6; Benjamini & Hochberg (1995) *JRSS B* 57; Donner & Klar (2000) *Design and Analysis of
Cluster Randomization Trials in Health Research*; Box, Hunter & Hunter (2005) *Statistics for Experimenters* (resolution and
aliasing); Kohavi, Tang & Xu (2020) *Trustworthy Online Controlled Experiments* (sample ratio mismatch); Hurlbert (1984)
*Ecological Monographs* 54 (pseudoreplication); Wald (1945) *Ann. Math. Statistics* 16; Robbins (1970) *Ann. Math. Statistics*
41 and Howard, Ramdas, McAuliffe & Sekhon (2021) *Ann. Statistics* 49 (confidence sequences); Lindley (1956) *Ann. Math.
Statistics* 27 and Chaloner & Verdinelli (1995) *Statistical Science* 10 (expected information gain); Imbens & Rubin (2015)
*Causal Inference for Statistics, Social, and Biomedical Sciences*; Angrist, Imbens & Rubin (1996) *JASA* 91 (CACE);
DerSimonian & Laird (1986) *Controlled Clinical Trials* 7 and Higgins & Thompson (2002) *Statistics in Medicine* 21
(heterogeneity); Patil, Peng & Leek (2016) on the definitions of reproducibility and replicability.

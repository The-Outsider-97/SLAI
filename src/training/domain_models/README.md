# Domain models: DomainSurrogate and DomainUncertaintyModel

Offline training for two paired, per-target models:

| Model | Role |
| --- | --- |
| **DomainSurrogate (DS)** | Deterministic point approximation of one registered reference calculation. |
| **DomainUncertaintyModel (DUM)** | Calibrated predictive interval for the DS residual, tied to one exact DS. |

**Release status: experimental.** The two shipped targets wrap closed-form STEM
analyses. They are integration fixtures, are slower through the surrogate than
directly, and `promote` refuses them. No expensive, verified numerical reference
exists in the repository yet, so there is **no production target**.

Neither model is an authority for compliance, safety, structural adequacy,
legal interpretation, exact geometry or financial decisions. Those uses always
run the reference. An interval is not a bound on an individual prediction.

## Layout

```text
train_domain_models.py                     command line entry point
src/training/domain_models/
  settings.py    private training configuration and target contracts
  dataset.py     sampling, ingestion, validation, leakage-safe splits
  fit.py         NumPy gradient boosting, DS selection, DUM fit and calibration
  evaluation.py  metrics, declared gates, test-reuse ledger, benchmark
  artifacts.py   atomic immutable runs/bundles, provenance, approval, revocation
  trainer.py     prepare / train / evaluate / benchmark / promote / revoke
src/training/configs/domain_models_config.yaml
src/agents/stem/modules/
  domain_contracts.py    contracts, units, whitelisted reference registry
  domain_surrogate.py    validated point inference (strict JSON)
  domain_uncertainty.py  intervals and conformal arithmetic
  domain_bundle.py       bundle loading, checksums, approval records
  domain_runtime.py      fail-closed advisory runtime
```

Only NumPy and existing SLAI modules are required; no Torch or scikit-learn.

## Quick start (PowerShell, repository root)

```powershell
python train_domain_models.py prepare --target stem.heat_conduction_1d --run-dir data/domain_models/heat-data
python train_domain_models.py train --model both --dataset data/domain_models/heat-data --run-dir data/domain_models/heat-run
python train_domain_models.py benchmark --bundle data/domain_models/heat-run/bundle --dataset data/domain_models/heat-data --run-dir data/domain_models/heat-run
```

Separate stages:

```powershell
python train_domain_models.py train --model surrogate --dataset <data> --run-dir <run-s>
python train_domain_models.py train --model uncertainty --dataset <data> --surrogate <run-s>/surrogate --run-dir <run-u>
python train_domain_models.py evaluate --bundle <run-u>/bundle --dataset <data> --require-gates
```

`--model uncertainty` rejects a surrogate built for another contract, dataset or
seed. With the shipped configuration every verdict is `inconclusive`, because no
thresholds are declared.

## Flags

| Flag | Meaning |
| --- | --- |
| `--config` | Training YAML (default shown above). |
| `--target` | Registered target ID (`prepare`, `revoke`). |
| `--dataset` | Published dataset directory or its `manifest.json`. |
| `--run-dir` | New dataset/run directory; for `evaluate`/`benchmark`, where reports go. |
| `--source` | `prepare` only: import `.jsonl` or `.csv` instead of sampling. |
| `--model` | `surrogate`, `uncertainty` or `both` (also evaluates). |
| `--surrogate` / `--bundle` | Candidate surrogate or pair directory. |
| `--seed`, `--max-samples`, `--workers`, `--timeout` | Bounded by `budgets`. `--workers` only applies to references declared thread safe. The timeout is checked between reference calls and fitting steps; it cannot interrupt one running call. |
| `--dry-run` | Validate and report without writing. `prepare --dry-run` still evaluates the reference. |
| `--resume` | Continue a run only if data, configuration, code, backend, seed and model match. |
| `--require-gates` | Turn the verdict into the exit code. |
| `--approver`, `--confirm-digest`, `--valid-days`, `--artifact-root` | `promote`. |
| `--version`, `--reason`, `--artifact-root` | `revoke`. |

Exit codes: `0` success, `2` invalid input or configuration, `3` gates failed,
`4` gates inconclusive, `5` runtime failure or timeout, `6` promotion refused.

## Registering a target

1. Register the reference in Python (never from data or YAML):

   ```python
   register_reference_adapter(ReferenceAdapter(
       adapter_id="mydomain.solver", version="1",
       inputs=(("length", "m"),), output_unit="Pa",
       cost_class="numerical",            # fixtures use "analytical_fixture"
       evaluate=my_validated_solver,      # returns one finite float
       probes=({"length": 1.0},),         # outputs are fingerprinted
       thread_safe=False))
   ```

   The registration module must be imported by both training and runtime. A
   changed probe output invalidates every dependent artifact.
2. Add the target under `domain_models_training.targets`: ordered features with
   units and bounds, monomial joint constraints
   (`minimum <= prod(x**e) <= maximum`), output unit and physical limits,
   identity/log transforms, fidelity, tolerances, uses, loss, alpha and gates.
3. Declare tolerances, gates and sample adequacy **before** the test split is
   evaluated, and record why each value is justified.
4. Add `stem_domain_models.targets.<id>` in `stem_config.yaml`.

Only one scalar numeric output per target is supported.

## Data and lineage

* Generated rows are marked `reference_generated`: reference outputs, not
  measurements. Failed evaluations go to `failures.jsonl` and are never fitted.
* Imported rows need the fields in `dataset.REQUIRED_FIELDS`. `approved_dataset`
  and `telemetry` rows additionally need `authorization`, `source_version`,
  `collected_at`, `privacy_classification` and `retention`. CSV uses
  `feature:<name>` and `unit:<name>` columns. Nothing is imputed; rejections are
  listed with reason codes and, by default, any rejection fails the import.
  Only a seeded sample of imported labels is recomputed against the reference.
  There is no automatic telemetry collector.
* Splits are 60/15/15/10 by isolation cluster (declared `group_id` plus
  near-duplicate cells). Boundary designs train only; stress rows are separate
  and never fit or calibrate. `strategy: chronological` needs `event_time` and
  marks coverage `empirical_only`.
* The manifest stores file hashes, split fingerprints, seed, contract and
  configuration digests. Keep datasets outside source folders
  (`data/domain_models/` is git-ignored).

## Fitting and calibration

* DS candidates: constant median, linear ridge, boosted-tree grid. Selection uses
  validation `MAE + tail_weight * p95` and prefers the simplest candidate within
  `parsimony`.
* DUM: quantile boosters trained on group-aware out-of-fold DS residuals
  (`y - DS`, or `log y - log DS` for log targets), tuned on validation pinball
  loss, then conformalized on the calibration split with
  `k = ceil((n+1)(1-alpha))` and a non-shrinking CQR score. `k > n` produces no
  interval.
* The split-conformal absolute-residual baseline is always stored. The active
  construction is chosen on validation interval score; the
  `allow_baseline_interval` gate decides whether a baseline-only pair may pass.

## Evaluation and gates

`evaluation.json` reports DS error and tolerance statistics with slices, DUM
pinball loss, coverage with a 95% interval, widths, interval score, tail misses
and crossing, selective-use results (acceptance, accepted-only coverage, unsafe
acceptance), stress and malformed-input checks. A missing threshold, unavailable
statistic or a test split already seen by a different candidate gives
`inconclusive`, as does any change to the target's configuration (including its
gates) after training. If test results influence a change, prepare a fresh test set.
The ledger is a convenience guard stored with the dataset, not tamper evidence.

## Release, rollback and retraining

Training never releases anything. `promote` recomputes evaluation and benchmark,
requires both to be `passed`, a `numerical` reference, a named approver, the
exact pair digest and a validity period, then copies the pair into the artifact
root and writes an approval record.

Then set in `src/agents/stem/configs/stem_config.yaml`:

```yaml
stem_domain_models:
  enabled: true
  targets:
    <target-id>: {adapter_id: <adapter-id>, version: <approved version>}
```

* **Rollback:** point `version` back at an older approved pair (versions are
  immutable and kept) and restart or rebuild the advisor.
* **Revoke:** `train_domain_models.py revoke --target <id> --version <v> --reason "..."`
  takes effect on the next request.
* **Retraining:** always offline with new validated labels, a new dataset and a
  new promotion. A new DS always needs a new DUM.
* **Retention:** `budgets.max_versions_per_target` refuses further promotions
  instead of deleting; archive old versions deliberately.

Approval records are unsigned files. Their trust is only as good as write access
control on the artifact root. With `artifact_source: model_hub` the pair files
are resolved through `src.agents.model_hub` (which honors `SLAI_MODEL_SOURCE` and
`SLAI_MODEL_OFFLINE`); the approval record stays local. Nothing is uploaded.

## Runtime use

```python
result = stem_agent.perform_task({
    "domain": "domain_models", "operation": "estimate",
    "kwargs": {"target_id": "stem.heat_conduction_1d", "use": "exploratory",
               "features": {"conductivity": {"value": 0.8, "unit": "W/(m*K)"},
                            "area": {"value": 12, "unit": "m**2"},
                            "delta_temperature": {"value": 18, "unit": "K"},
                            "length": {"value": 25, "unit": "cm"}}},
})["result"]
```

`status` is `estimate`, `reference`, `needs_review` or `unavailable`, with a
`reason_code`. An estimate requires: models enabled, permitted use, a configured,
intact, approved and unexpired pair, inputs inside bounds, constraints and the
training-support region, a finite calibrated interval, and
`max(|L-y|, |U-y|)` within every declared tolerance without straddling a supplied
threshold. A request can tighten a tolerance, never relax it. Every n-th accepted
estimate is answered by the reference as a shadow check; coverage,
tolerance-violation or input drift disables the pair **in that process** until it
is requalified. Results are never memoized by the agent.

Decisions are logged through the SLAI logger without feature values, and an
optional `telemetry` callback receives the same redacted event. There is no
direct integration with the Observability or Provenance agents yet.

## Limitations

* Marginal coverage under exchangeability only: not conditional, subgroup,
  per-case, simultaneous or drift-proof.
* Errors are relative to the reference implementation; measurement, model-form
  and discretization uncertainty are not included.
* The support check is a nearest-neighbour heuristic and can miss gaps.
* Intervals are not probability densities; no threshold-exceedance probability
  is provided.

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| `Pinned reference_version differs` / `Reference implementation/version mismatch` | The reference changed; prepare, train and approve again. |
| `Dataset contract differs from the configured target` | The target definition changed; prepare a new dataset. |
| `--resume refused` | Data, config, code or seed differ; use a new run directory. |
| `unknown_tolerance` on every request | No tolerance in the contract or the request. |
| `joint_domain_gap` | Inside bounds but far from training data. |
| `approval_invalid` | No approval record for the configured version. |
| `models_disabled` | `stem_domain_models.enabled` is false. |

## Tests

```powershell
python -m pytest tests/domain_models -q
```

The tests use a test-only toy reference with test-only thresholds. They show the
code paths work; they are not release evidence for any real target.

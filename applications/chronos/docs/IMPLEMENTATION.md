> This records the earlier rules/intelligence implementation. The current additive formation, slot and delay contracts and their verification are documented in [Strategic Expansion](STRATEGIC_EXPANSION.md).

# Implementation record: the December 2026 audit (F01–F20)

This page records what was done about each finding of the *Chronos technical, scientific and intelligence audit* (findings F01–F20), what was verified and how, and what
is **not** established. The audit's line numbers refer to other revisions, so every finding was re-checked against this tree before it was changed. Where this page says
"tested", it means the test named exists in this repository and passed on the date below; it does not mean the behaviour was observed on real players.

## Disposition

| ID | Finding | What changed | Evidence in this repository |
| --- | --- | --- | --- |
| F01 | The dispatcher dropped `schema_fingerprint` | The maintained `external_dispatch.py` forwards it; readiness now checks the binding (F12). | `tests/learning/test_external_schema_routing.py`, `test_external_persistence.py`; `--check` "schema binding" |
| F02 | Old decisions credited under a changed policy | Decisions carry the policy's *behaviour fingerprint*; an episode is used for the gradient only if all its decisions match the current one; stale and unversioned counts are reported. | `tests/learning/test_policy_staleness.py` (7), `test_softmax_policy.py` |
| F03 | Evaluation cache not bound to the policy evaluated | Experiment identity (run ID) covers config, rules, learning fingerprint, code, brain and learner settings, tactics and agent state; comparison verifies every record against it. | `test_intelligence.BatchWorkflow` (frozen comparison; learned vs unlearned have different run IDs and their own records) |
| F04 | Restored games could violate invariants | `validate_document` checks the whole saved document before a game is built; a damaged game is quarantined with its reason, the next restorable game is restored. | `test_audit_fixes.SavedGameValidation`, `QuarantineStore`; `test_audit_operations.ApplicationRestore` |
| F05 | Persisted opponent statistics unvalidated | `validate_model` refuses negative, non-finite or impossible values and malformed openings; `ModelBook` quarantines and starts a fresh model. | `test_audit_fixes.OpponentModelValidation` |
| F06 | Candidates could leave the allowed style set | Emergency tactics are relabelled within the allowed set (with a note); the probe candidate exists only when `probe` is allowed; the exhausted-budget fallback uses an allowed style. | `test_audit_fixes.RestrictedSearch` |
| F07 | Unbounded telemetry | The queue holds at most 256 records; overflow drops the oldest and is counted. | `test_audit_operations.TelemetryAndHealth` |
| F08 | Health reported zero fallback after total degradation | Health is a separate sliding window of 60 decisions, computed before any flush. | same |
| F09 | Flush updates missing from counters | The pipeline's optimiser-step count is the shared service's own count of applied updates. | `test_audit_operations.LearnerCounters` |
| F10 | Tiny temperatures divide by zero | The softmax is over eligible candidates with the largest eligible score subtracted; non-finite candidates are never chosen; degenerate distributions fall back to the best candidate. | `test_audit_fixes.ChoiceNumerics` (temperatures down to 1e-300) |
| F11 | `probe` could never be assigned | `probe` means "no style explains the plan" (threshold 0.30), documented with a reproducible calibration and its limits. | `test_audit_fixes.ProbeClassification`, `CalibrationTool`; [CLASSIFIER_CALIBRATION.md](CLASSIFIER_CALIBRATION.md) |
| F12 | Imports are not readiness | `--check` and start-up report initialisation, schema binding, persistence and restore separately, using an isolated probe directory that is removed afterwards. | `test_audit_operations.ReadinessChecks` |
| F13 | NPC randomness not restored | Random choices are seeded from (seed, turn, side, purpose) under `chronos.stream.v2`; older games keep the legacy stream. | `test_audit_fixes.NpcResumeDeterminism`, `test_stats.DecisionStreams` |
| F14 | Frozen evaluation still adapted and shared opponent state | Evaluation never writes opponent models; the adaptation scope (`frozen`, `session`, `persist` for training) is part of the run identity and the report; each namespace and mode has its own store. | `test_audit_operations.EvaluationIsolation` |
| F15 | Intervals ignored pairing and draws | Cluster (pair) scores, Student-t intervals, paired differences over matched pairs, no classification below 8 pairs; the archived bootstrap is unchanged so archived numbers reproduce. | `test_stats` (20) |
| F16 | Append-only ledger read in full at start | Start-up reads only the tail, rotates an oversized ledger (full history kept as an archive segment), recovers an interrupted rotation; the SQLite receipts are untouched. | `test_audit_operations.LedgerRotation` |
| F17 | Timeline fixed at five slots | The timeline shows as many slots as the active rules allow (1–9); result texts name the active core-point target. | `tests_ts/search-view.test.ts` (rules-driven wording); type-checked client |
| F18 | Overstated "chance" and "safe value" labels | The panel says what the numbers are: fractions of the sampled opponent plans, the value against that sample, an upper bound and gap, the worst case of the final random draw. The backend reports the coverage fields. | `tests_ts/search-view.test.ts`; `RestrictedSearch.test_search_reports_coverage_and_a_bound` |
| F19 | Learned-policy strength not demonstrated | **Evidence gate, not closed.** Tooling and protocol only: frozen learned-vs-unlearned paired comparison, sample-size planning (`stats.required_clusters`), refusal of mismatched comparisons. No strength result exists. | [EVALUATION.md](EVALUATION.md); `test_intelligence` (learned vs unlearned mechanics), `test_stats.SampleSizePlanning` |
| F20 | Full verification incomplete | **Evidence gate, not closed.** The verification run below, and the release procedure in [EVALUATION.md](EVALUATION.md). | below |
| P3 | `_ai_plan(learn=...)` unused | The argument is removed; there is no separate learning path. | `test_slai`, `test_routes` |

The audit's redundancy table (section 8) asked for the following and nothing else, and it was followed: counters derived from one authority (F09), health separated from
transport (F07/F08), one experiment identity (F03/F14), the ledger and the receipts kept as two documents with their own roles (F16), no module deleted. Its phase 4 item
("independently constructed evaluation adversaries", "exact small endgames", human play) was **not** implemented: the NPCs and SLAI still share the heuristics code.

## Behaviour changes worth knowing

* New games use the v2 random stream; a game saved before this keeps the stream it was started with. Evaluation run IDs differ from those of the previous version (the
  manifest changed), so earlier evaluation reports cannot be compared with new ones.
* `--opponent-adaptation` is a new option; an evaluation is frozen by default, training persists. Run directories now include the namespace and mode
  (`<data-dir>/<namespace>/<mode>`).
* Reports carry `scoreInterval` (pairs, Student t) in place of the earlier `score95` (Wilson over games).
* The learner's behaviour fingerprint replaces the state hash as the decision's `policy_version`.
* `compare_evaluations` now ignores *where* a policy came from (fresh in memory or a stored checkpoint) so that a learned and an unlearned policy can be compared; every other
  setting must match.

## Verification obtained (7 December 2026, this machine)

| Check | Outcome |
| --- | --- |
| Chronos Python: `test_match` 14, `test_rules` 32, `test_store` 6, `test_revised_rules` 15, `test_stats` 20, `test_audit_fixes` 30, `test_audit_operations` 24, `test_intelligence` 18, `test_slai` 26, `test_routes` 23 (a real server on a loopback port), `test_models3d` 19 | **227 tests, all passed** (each module run separately) |
| Shared learning suite (`tests/learning`) | 91 tests: **1 failure and 3 errors, all in `test_memory_checkpoint.py`**, which fail inside SLAI's replay-memory finite-value check (an `isinstance` test against a tensor class) on a machine where PyTorch is not installed. They are the same four that failed before these changes and do not touch the policy, dispatcher or Chronos; the PyTorch-less environment is the likely cause, but that was not isolated further. The other 87 passed. |
| TypeScript: `tsc -p tsconfig.json` (TypeScript 5.9.3) and `tsx --test tests_ts/*.test.ts` (tsx 4.23.15) | Clean; **34 tests passed**. The versions equal those in `package-lock.json`. The repository's own `node_modules` hold Windows binaries, so a Linux copy of the same versions was used. |
| Client build | `dist/js` compiled with `tsc -p tsconfig.build.json`, `dist/build.json` regenerated; `python -m applications.chronos --check` reports "Web client" current. |
| `python -m applications.chronos --check` | 0 blocking problems, 2 warnings (not in a virtual environment; the Planning agent needs PyTorch). Schema binding, checkpoint persistence and restore all **ok**. |
| Headless runs through the real command line | A training run, two matched frozen evaluations and a `--reference-report` comparison ran end to end; the comparison was correctly "inconclusive" for lack of pairs. |

## What is not established

* **Learned strength (F19).** Nothing here shows that the learned policy plays better than the unlearned one, or that it generalises. The runs above use two to four games.
* **Full release (F20).** Not a clean-checkout run on the locked toolchain, not the whole SLAI repository (only its learning suite was run), and no continuous integration.
  The audit's environmental failures (checkpoint-path permissions, loopback access) did not occur on this machine, so this run cannot say whether they remain on the machine
  where they occurred. They are environmental, not product defects, and the readiness probe now reports them separately.
* **PyTorch agents.** The Planning and Evaluation agents were exercised only through test doubles with the same interface.
* **Browser behaviour.** The client was type-checked and its pure logic tested; the timeline and panel were not rendered in a real browser, and WebGL was not run.
* **Interval coverage.** The Student-t interval over pairs is a standard small-sample interval; its coverage on Chronos games was not measured (a synthetic simulation of the
  planning formula and of the false-classification rate is in `test_stats`, and uses coin-flip games, not Chronos).
* **Classifier intent.** See [CLASSIFIER_CALIBRATION.md](CLASSIFIER_CALIBRATION.md): `probe` is "unexplained", measured on synthetic plans only.

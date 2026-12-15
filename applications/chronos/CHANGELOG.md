# Changelog

## 3.2.0 — Armies, play again, and the SLAI loops (learning, predicting, adapting, control, evaluation)

Rules **v4**. Learned opponent models, learner checkpoints and caches of 3.1 are not reused (the rule fingerprint changed); games saved by 3.1 continue as Classic armies.

- **Armies.** Each side privately chooses 2–7 Scouts (the rest Wardens, one Strategos) with its formation; Classic (6/2/1) is unchanged. Piece identifiers are unchanged. New rule checks, deployment privacy, storage (`chronos.formation.v2`; v1 reads as Classic), routes (`scouts` in the deployment and save bodies; the formation catalogue is keyed by army) and an army picker in the deployment panel.
- **Play again.** The game-over dialog offers *Play again* (same mode, seat, level, size, slots and delays) and *Play again, swap sides*, besides *New game*. The last army you used is pre-selected.
- **Learning.** The SLAI player chooses its army and formation as a bandit over 30 arms from its own results against each kind of opponent and rule configuration (prior: a one-turn heuristic matrix, discounted for non-Classic armies; plus an upper-confidence bonus). Learner schema v4 (47 features: army shares, change pressure, calibration). Headless batches take `--armies`.
- **Predicting.** A new `prediction` stage: the real Prediction Agent forecasts each seat's points margin two turns ahead as an advisory *shadow*, reconciles it with the outcome, and reports its error against "nothing changes". It never steers a move.
- **Adapting.** The opponent model detects a change of habit (CUSUM on surprise) and lets old evidence go; its forecast is calibrated online. Schema `chronos.opponent.v4`.
- **Control.** A native integral controller (`control.py`) keeps the search inside its time box by scaling effort, with anti-windup and a floor; off for seeded (repeatable) play.
- **Evaluation.** Forecasts and the controller's benefit are re-checked from raw cases by the Evaluation Agent (`independent_comparison`) when it is available, and reported as *not checked* otherwise.
- **Benchmarks.** `benchmarks --armies` (round robin of all armies) and `benchmarks --governor` (fixed versus governed search, paired). Results in `docs/army-screen.json` and `docs/governor-study.json`; read the limits in `docs/SLAI.md`.

## 3.1.0 — Strategic setup and temporal plans

- Added five distinct predefined opening formations and a portable Custom editor
  with save/load/update/rename and explicit private deployment commitments.
- Extended the existing movement limit to new-match choices 3/4/5/6 (default 5),
  preserving historical 1–9-slot v2 saves through explicit migration.
- Added optional one-slot tactical delays, disabled by default, with authoritative
  validation, deterministic resolution, timeline editing, logs and replay.
- Extended SLAI formation choice, temporal candidate generation, opponent modelling,
  conditioned learning schema, bounded search budgets and configurable heuristic
  second-turn continuation. Added explicit SLAI–SLAI self-play configuration.
- Bound action, learning, opponent and experiment identities to the new contracts.
- Hid live deterministic AI seeds and restricted full export to completed games;
  unfinished games continue to save privately. Fixed CRLF ledger rotation.
- Added functional/property/regression tests, browser verification workflow,
  reproducible factorial and controlled search benchmarks. See
  [implementation and evidence](docs/STRATEGIC_EXPANSION.md) for verified results
  and unresolved verification and balance limits.
- Fixed a crash after any turn in which a player used a tactical delay against SLAI (the opponent reader rejected the `delay` entry as a piece; regression test added).
- Integration fixes after merging: opponent models stay keyed per kind of opponent *and*
  rule configuration, while the panel and the explanation show the readable kind
  plus a short rule-set tag; the stored-model test expects the new key form; a
  reordered opponent sample is kept only while it is still a legal plan; the
  rules error for bad delay settings now names the delay settings; `.e2e-artifacts/`
  is ignored by git.

# Evaluating Chronos honestly

This page is the protocol for the two questions the audit left open: **does the learned policy play better than an unlearned one** (F19), and **does the whole release
work from a clean checkout** (F20). It provides the tooling and the steps. It reports no results, because none have been produced: the tests in this repository check
mechanics (that the pipeline runs, is deterministic and refuses mismatched comparisons), not strength.

## What a game result is, statistically

Games in a batch come in **pairs**: games 2k and 2k+1 share board, seed and opponent and differ only in which side SLAI takes. Games are therefore not independent trials. All
intervals in a report are Student-t intervals over **pair scores** (win 1, draw ½, loss 0; mean of the pair), not over games. A comparison uses the **paired difference per
matched pair**. With fewer than 8 matched pairs nothing is classified as a gain or a degradation. The interval is a standard small-sample interval; its empirical coverage
on Chronos games has not been measured. (`applications/chronos/stats.py`.)

## Question 1: is the learned policy stronger? (F19)

Two things must be true before the answer means anything: the games are **held out** (never used for training) and the two policies are compared on **identical** games.

1. **Train** into a data directory, with its own seeds:

   ```powershell
   python -m applications.chronos.training --data-dir tmp/exp --mode train --games 200 --seed 1001 --namespace train
   ```

2. **Plan the held-out sample size before looking at any result.** Run a small *pilot* of the paired evaluation below (say 16 games each) and read the standard deviation of the paired
   differences from its report (`comparison.pairedDifference.sd`). Then choose the smallest score difference you would care about and compute the pairs needed:

   ```powershell
   python -m applications.chronos.stats --sd 0.45 --margin 0.10        # prints pairs and games
   ```

   `0.45` is only an example. Use the pilot's number, and write down the sample size, the margin and the seeds before running the real evaluation. Do not extend the sample
   after seeing the result.

3. **Evaluate both policies frozen, on the same held-out games.** Use seeds that training did not use, the same sizes, opponents, search budget and the same `--namespace`
   family. The unlearned baseline is a fresh policy kept in memory; the candidate restores the trained checkpoint:

   ```powershell
   python -m applications.chronos.training --data-dir tmp/exp --mode evaluate --games 200 --seed 90210 --namespace base  --memory-policy
   python -m applications.chronos.training --data-dir tmp/exp --mode evaluate --games 200 --seed 90210 --namespace cand  --reference-report tmp/exp/evaluate-<baseRunId>.json
   ```

   (Each run writes `evaluate-<runId>.json` into the data directory and prints its `runId`; pass the baseline's file to `--reference-report`. Use `--checkpoint-version` to pin an
   exact checkpoint.)
   The comparison is refused unless the two reports are verified, state-bound evaluations of the same code, settings, rules, opponents and game seeds, and unless both policies
   stayed frozen. Opponent models are frozen by default in evaluation (`--opponent-adaptation frozen`); `session` lets them adapt in memory only and says so in the report.

4. **Read the result as it is.** `status` is `gain`, `degradation` or `inconclusive`, with the reason and the paired interval. `automaticPromotion` is always false: a gain is
   evidence to read, not an instruction to ship the checkpoint.

5. **Ablations that make the answer interpretable** (each its own matched evaluation against the same baseline): the same trained policy with `--opponent-adaptation session`; a
   policy trained for fewer games; and, to separate the learned residual from search, SLAI with the learner `off`.

Side balance is built in (every pair plays both sides). Board size and opponent level are fixed by the configuration; run each size and level as its own matched family if a
result per setting is needed, because a mixed batch averages over them.

## Question 2: does the release work from a clean checkout? (F20)

A release is verified by running everything, on a machine that has what the application needs, and keeping the output. From the SLAI folder, inside SLAI's virtual environment:

```powershell
python -m applications.chronos --check
python -m unittest discover -s tests/learning -p "test_*.py"
python -m unittest discover -s applications/chronos/tests -t .
cd applications/chronos ; npm ci ; npm run typecheck ; npm test ; npm run build
```

Record the exact commit, the Python and Node versions, and the full output. The commands are expected to finish; split the Python suites by file if a runner has a time limit.
Failures caused by the environment (a data directory the account cannot write, a loopback port that is blocked, a missing optional package such as PyTorch) are to be
reported as environmental, with the evidence, and are different from failures of the product. `--check` reports the durable learning path and the schema binding
separately for that reason.

Not covered by any command above and therefore not verified by it: the PyTorch-dependent Planning and Evaluation agents (stood in for by test doubles unless PyTorch is
installed), a real browser session, and WebGL rendering.

## Strategic expansion experiments

The current batch schema is `chronos.batch.v3`; movement limits, delay settings and formation inputs participate in experiment identity. [Strategic Expansion](STRATEGIC_EXPANSION.md) lists the executed factorial screen, controlled pinned-reference comparison and allocation probe. Archived earlier JSON results retain their original scope and are not measurements of the new features.

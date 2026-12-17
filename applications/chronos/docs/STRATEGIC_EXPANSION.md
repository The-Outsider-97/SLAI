# Strategic expansion: implementation and evidence

Implemented and benchmarked on 7 December 2026; local validation rerun on
8 December 2026 against Chronos `main` at
`19ee9f11e6b6dce3fcb28cfa0e9c7d43034227555cf5ced4b08d28ced3b26055`.
SLAI integration contract inspected on `SLAI-v.2.5` at
`3c4d97ebc0eba531fb4ae8aad953f074cf652555`.

The three requested mechanics are implemented in the rules, live application,
TypeScript client, search, training and persistence. Functional verification and
the experiments below are complete locally. Full HTTP/browser and durable SLAI
checkpoint verification are subject to the environment limitations below and the
repository CI results. This is not a production-readiness or balance certification.

## Formations and deployment

There are five predefined options and one Custom option. All retain six Scouts,
two Wardens and one Strategos. The legal deployment zone remains the centred nine
tiles of the existing home rank, including on 11- and 13-tile boards. No extra
deployment ranks or starting advances were introduced.

The table is local left-to-right for side A. `S` = Scout, `W` = Warden,
`C` = Strategos. Other named formations are reflected for side B; Classic retains
its original piece identifiers and positions exactly. The Classic kind pattern is
already symmetric. Identical-kind pieces do not make arrangements distinct.

| Formation | Exact pattern | Design intent |
| --- | --- | --- |
| Classic | S S S W C W S S S | Original authoritative setup |
| Central Concentration | S S S W W C S S S | Central Warden group with adjacent command support |
| Distributed Defence | S W S S C S S W S | Defensive pieces at separated lateral positions |
| Flank Reinforcement | W S S S C S S S W | Wardens anchor the outer files |
| Strategos Protection | S S W C W S S S S | Adjacent Warden escort off the centre file |
| Custom | Any legal permutation of the original pieces | Player-defined deployment |

These are strategic intentions, not proven advantages. In the scripted screen,
Strategos Protection had **lower** command-piece survival than Classic; its name
does not imply an empirically established defensive benefit.

The editor supports selecting, swapping, dragging and keyboard selection. Since
the nine legal tiles are occupied, repositioning exchanges the selected piece
with the occupant. Reset restores Classic. A preset can be saved, loaded, updated
or renamed transactionally through the existing SQLite Store. Saved positions use
nine orientation-relative slot indices (`chronos.formation.v1`), making the same
preset portable to every supported board and either side.

Each side commits once. The server validates both commitments again before one
simultaneous reveal. Before reveal, views hide the opponent's positions, formation
name and initial position. AI selection receives only the rules, seed and
previously revealed opponent preferences, never the Match's private commitments.
New planning is prohibited during deployment. Deployment cannot be reopened once
committed. Computer seats follow the same commitment path.

Supported modes are Player–NPC, Player–SLAI, NPC–SLAI and SLAI–SLAI self-play.
Chronos remains a loopback application; remote multiplayer and human–human play
were not supported by the inspected application and are not represented here as
implemented network features.

## Movement and timing rules

New matches choose **3, 4, 5 or 6 execution slots**, default **5**. This extends
`moves_per_turn`; Rules remains frozen and both sides receive the same configuration
and rules fingerprint. Personal preference changes do not change a running match.

For `n` surviving pieces and limit `L`, the permitted movement-order count is:

- maximum `min(n, L)`;
- minimum `n` if `n < L`, otherwise one;
- no piece receives two movement orders.

A movement order may still be blocked, cancelled or voided during resolution,
exactly as in the original game. The obligation concerns submitted movement
orders, not a guarantee that every intended movement succeeds.

Delays are disabled by default. When enabled, `max_delays` permits zero or one
explicit delay per side per turn (default one). A delay consumes an execution slot
and does not count towards movement obligations. The opponent resolves its own
order normally in that slot. Later orders retain their positions. Trailing delays,
excess delays, disabled delays, duplicate piece orders and oversized plans are
rejected. With four pieces and five slots, all four pieces must receive orders;
one internal or leading delay can occupy the remaining slot. With five pieces and
five slots, the minimum is still one order, as before.

The wire representation is explicit:

```json
[{"piece":"A1","to":[1,0]},
 {"action":"delay","piece":"delay","to":[-1,-1]},
 {"piece":"A2","to":[1,1]}]
```

Internally `(-1, -1)` is the delay action; `None` continues to mean an unused slot.
Logs and replay record `outcome: "delay"`, separate from `void`, `blocked`,
`cancelled` and an absent order. There is no random resolution mechanic.

`resolve_turn` now validates complete plans at the start of execution. A resumed
mutual-Strategos turn uses its already validated original plans; eliminated pieces
remain spent orders rather than invalidating the paused plan. Existing isolated
resolution tests were corrected to submit legal filler orders, rather than
disabling validation.

## SLAI, search and learning

The existing pipeline is extended, not replaced:

- Blind formation selection evaluates a bounded 5×5 one-turn heuristic matrix,
  combines its existing mixed strategy with learned formation preferences, and
  uses a deterministic per-seat seed. It is not a solved opening book.
- Revealed deployments, movement budgets, delay availability and observed delay
  use are represented in the existing style learner. Its feature vector grows
  from 27 to **43** features (47 since 3.2; see `SLAI.md`). The seven style actions are unchanged.
- The opponent model learns formation frequencies, delay frequency and slot-kind
  ordering. It preserves dependencies when sampling reordered movement plans.
- Candidate generation covers eligible delays and targeted interception candidates.
  Delay candidates compete against their corresponding movement-only plans; equal
  value does not justify spending a slot. One fixture demonstrates an interception
  after an enemy vacates a previously blocking tile.
- Search remains a restricted simultaneous payoff matrix. Candidate allowances
  scale with the slot budget and have a fixed ceiling. Complete enumeration is
  used only when the entire small material plan space fits its cap, including all
  eligible delay positions.
- The optional bounded second-turn heuristic continuation is selected through
  `slai.lookahead_turns` (1 or 2, default 2). It is approximate future play, not
  MCTS, a best-response oracle or an equilibrium guarantee. The client labels it.
- Training supports all movement limits, delays, predefined/adaptive/custom
  formations and both-SLAI matches. Experiment identities include the new settings.

Compatibility versions are `chronos.rules.v3`, `chronos.plan.v2`,
`chronos.learning.v3`, `chronos.opponent.v3` and `chronos.batch.v3`. Learning
fingerprints bind feature/action definitions, formation definitions and the budget
domain. One conditioned policy can learn across these explicitly represented
compatible configurations; old feature layouts are never restored into it.
Opponent namespaces and cached evaluations bind the full rule configuration.

Unfinished v2 saves explicitly migrate to the new additive schema with delays off,
including historical limits **1–9**. Completed v1 games remain replayable; unfinished
v1 games retain the existing explicit restart error. Match documents persist the
initial deployment, action schema and immutable rules fingerprint.

An information leak was closed: the deterministic AI seed is private until a game
ends. Completed games can be exported; unfinished games remain automatically saved
privately. Exporting an unfinished full document would expose the seed. Ledger
rotation also now normalizes CRLF correctly on Windows.

## Exact combinatorial calculations

Let `d_i` be the number of geometrically legal destinations for surviving piece
`i`, and `e_k(d)` the elementary symmetric polynomial of degree `k`. For a legal
movement count `k`, there are exactly `k! e_k(d)` ordered submissions: choose the
pieces and their destinations, then order the distinct pieces. Friendly-occupied
destinations and currently blocked paths are legal *submissions* in Chronos; their
execution outcome is determined later.

With at most one explicit non-trailing delay, there are `k` insertion positions
when `k+1 <= L`. Thus:

```text
legal submitted plans = sum over permitted k of
    k! * e_k(d) * (1 + k * enabled-and-eligible-delay)
```

`rules.plan_complexity` computes `e_k` incrementally without enumerating plans.
Simultaneous plan pairs are the product of the two exact submission counts.
There are **25 predefined formation pairs**, and **252 physically distinct custom
kind arrangements per side** on the saturated home rank (`9!/(6!2!1!)`). Labels on
interchangeable Scouts or Wardens do not create extra strategic formations.

These numbers are not reachable-state counts. Exact enumeration of a separated
one-Scout-per-side fixture finds **25 submitted pairs and 25 successor states**
without delays; enabling delays produces **100 submitted pairs but still 25
successor states**. This negative example demonstrates why action-count growth
alone is insufficient evidence of strategic depth.

## Executed experiments

Raw data and exact settings are committed alongside this report:

- [Factorial screen](strategic-expansion-screen.json) and its compressed raw records.
- [Pinned baseline search comparison](strategic-expansion-search-comparison.json).
- [Search and allocation probe](strategic-expansion-search-probe.json).

| Experiment | Verified observation | Practical limit |
| --- | --- | --- |
| Classic differential execution | 384 games, 13,296 turns, 50,129 slots, **zero mismatches** against untouched pinned v2 rules | Same validated plans; not identical AI policies at every optional horizon |
| Formation/rule factorial | **4,800 completed games**: all 25 formation pairs × 3 boards × 4 limits × 2 delay settings × 4 seeds × 2 sides | Scripted opponents; four independent seed clusters do not establish balance |
| Original versus updated one-turn search | 108 games per variant; **98 wins / 10 losses each**, identical 101,994 root simulations | Classic/5/delays-off; identical 32×8 matrix ceilings and no reorder expansion |
| One-turn decision latency | Baseline mean 34.46 ms / p95 44.59 ms; updated 34.98 ms / p95 45.48 ms | This host/run; approximately 1.5% mean overhead, not a speed improvement |
| Two-turn configuration probe | 120 opening cases; allocation-traced median 287.13 ms, p95 393.64 ms, max 421.83 ms; peak 95,817 Python bytes | Tracing adds latency; not total process RSS or a strength result |
| Exploratory delay screen | 4,814 focal delay turns, only 50 positive one-turn heuristic counterfactuals | Random exploration is mostly unhelpful; not a causal win-rate estimate |

The factorial mean duration was 8.14 turns, draw rate 1.29%, and focal policy score
70.33%. The focal policy is always core rush against a mixture of scripted styles;
the aggregate score is **not** a neutral formation win rate. Its side-A versus
side-B scores were 70.50% and 70.17%. The screen did not establish absence of
orientation bias, dominance, exploitability or human strategic depth.

Mean Strategos survival by focal formation was Classic 93.75%, Central
Concentration 86.15%, Distributed Defence 91.25%, Flank Reinforcement 88.65% and
Strategos Protection 84.48%. These are conditional scripted-policy results, not
intrinsic formation values. No balance or learning-generalization claim follows.

The paired seed bootstrap score difference for the Classic search comparison is
zero on this sample. That is regression evidence, not proof of equal general
strength. Two-turn default-policy strength and held-out learned-policy gains
remain unestablished.

## Verification commands

From the SLAI root:

```powershell
python -m unittest discover -s applications/chronos/tests -t . -v
python -m unittest applications.chronos.tests.test_strategic_expansion applications.chronos.tests.test_rules applications.chronos.tests.test_match applications.chronos.tests.test_revised_rules applications.chronos.tests.test_audit_fixes applications.chronos.tests.test_store -q
python -m applications.chronos.benchmarks --expansion --trials 4 --seed 20261207 --max-turns 40 --output applications/chronos/docs/strategic-expansion-screen.json
python -m applications.chronos.benchmarks --baseline-dir PINNED_CHRONOS_DIRECTORY --trials 6 --seed 20261207 --samples 8 --per-style 3 --candidate-limit 32 --max-turns 40 --output applications/chronos/docs/strategic-expansion-search-comparison.json
python -m applications.chronos.benchmarks --search-probe --seed 20261207 --samples 6 --candidate-limit 32 --output applications/chronos/docs/strategic-expansion-search-probe.json
```

The baseline directory must contain the untouched source at the base revision
listed above; it is an input path, not a runtime dependency. From this application's
directory, `npm run typecheck`, `npm test` and `npm run build` verify the client.
The **47 TypeScript tests** passed locally. The focused Python rules, feature,
match and storage suite passed **116 tests** locally. Generated checks cover all
board/limit/delay combinations. The feature suite also ran real in-memory SLAI
learning updates across all 24 configurations and a combined custom self-play batch.

The full suite rerun executed **223 tests**, with **six failures and four errors**
in 155.243 seconds. The focused rerun passed **116 tests** in 6.666 seconds.
The full suite did not pass. This Windows execution sandbox prevents outgoing
loopback connections (`WinError 10013`) and creation of SLAI's private checkpoint
directories (`PermissionError` from `mkdir(mode=0700)`). The unchanged baseline
already failed those paths. The current isolated HTTP handler/storage tests pass;
they do not substitute for transport or browser verification. Opening the real
test server through the available browser also timed out. No permissions were
weakened and no shared SLAI modules were replaced with stubs.

`.github/workflows/chronos.yml` runs the full backend suite against the pinned
SLAI checkout, client checks/build and a real Chromium workflow covering all 24
configurations. Browser artifacts include screenshots and results. Its observed
CI outcome must be checked before release; merely adding this workflow is not a
passing CI result.

Hosted CI was inspected on 8 December 2026 after pushing implementation commit
`3d0375c6bbcd296c31ac6b5ea3c40f645cb05935ecbf6f71048056e7f5ee6eaf`.
[Push run 47952321393](https://github.com/The-Outsider-97/chronos/actions/runs/47952321393)
and pull-request run 47952398955 report failure, but neither backend nor client
job started. GitHub annotates both jobs: "The job was not started because your
account is locked due to a billing issue." Therefore no hosted test or browser
result was produced. The implementation is pushed on
`codex/strategic-complexity-expansion`; [PR #2](https://github.com/The-Outsider-97/chronos/pull/2)
remains draft and is not merged. Account eligibility must be restored and the
workflow rerun before claiming hosted verification. The local browser-tool
installation also failed because registry.npmjs.org could not be resolved.
See `strategic-expansion-validation.json` for machine-readable status.

## Modules and architectural choices

| Existing layer | Changes |
| --- | --- |
| `rules.py` | Frozen configuration, exact formations/zone, validation, delay action, deterministic resolution and exact submission counts |
| `match.py` | Private commitments, simultaneous reveal, immutable setup, schema-bound saves, explicit v2 migration and redacted public seed |
| `store.py`, `routes.py`, `app.py` | Existing SQLite migration, portable presets/rename, setup endpoints, shared match settings and AI commitment |
| `heur.py`, `search.py`, `opponent.py`, `brain.py` | Delay-aware evaluation/candidates, bounded matrix budgets, temporal opponent statistics, formation choice and bounded future horizon |
| `learner.py`, `training.py` | Conditioned 43-feature schema, experiment isolation and all ruleset/self-play configurations; CRLF ledger correction |
| `src/client` | Shared 2D/3D interaction model, deployment controls, dynamic timeline, delay editing, previews, logs and replay |
| `benchmarks.py`, Python/TypeScript tests | Differential rules checks, factorial screen, controlled comparison, memory probe and generated invariants |
| New verification files | Feature tests, browser fixture/flow and CI workflow; no new gameplay or formation subsystem |

Compiled `dist` is regenerated from the TypeScript sources. Runtime dependencies
are unchanged. Playwright is installed only by the optional CI browser job.

## Research consulted and actual adoption

Original publications were consulted. Their guarantees are not transferred to the
bounded heuristic Chronos planner.

| Source | Application / boundary |
| --- | --- |
| Bošanský, Lisý, Lanctot, Čermák & Winands (2016), *Algorithms for computing strategies in two-player simultaneous move games*, Artificial Intelligence 237, 1–40. [DOI](https://doi.org/10.1016/j.artint.2016.03.005), [manuscript](https://mlanctot.info/files/papers/aij-2psimmove.pdf) | Retained restricted simultaneous matrix and mixed-strategy solve; no full-game equilibrium claim |
| Lisý, Kovařík, Lanctot & Bošanský (2013), *Convergence of Monte Carlo Tree Search in Simultaneous Move Games*, NeurIPS 26. [Original](https://proceedings.neurips.cc/paper_files/paper/2013/file/1579779b98ce9edb98dd85606f2c119d-Paper.pdf) | Conditions for MCTS guarantees informed the explicit limitation; no new MCTS implementation |
| Tak, Lanctot & Winands (2014), *Monte Carlo Tree Search Variants for Simultaneous Move Games*, IEEE CIG, 232–239. [Original](https://www.mlanctot.info/files/papers/cig14-smmctsggp.pdf) | Opponent diversity and controlled comparisons; no claim that one method dominates Chronos |
| McMahan, Gordon & Blum (2003), *Planning in the Presence of Cost Functions Controlled by an Adversary*, ICML. [Original](https://cdn.aaai.org/ICML/2003/ICML03-071.pdf) | Restricted candidate/counterplan framing; no exact double-oracle or best-response guarantee |
| Ontañón (2017), *Combinatorial Multi-armed Bandits for Real-Time Strategy Games*, JAIR 58, 665–702. [DOI](https://doi.org/10.1613/jair.5398), [author version](https://arxiv.org/pdf/1710.04805) | Bounded compound-plan construction and sampling motivation; not represented as a new CMAB implementation |
| Hart & Mas-Colell (2000), *A Simple Adaptive Procedure Leading to Correlated Equilibrium*, Econometrica 68(5), 1127–1150. [Original](https://math.huji.ac.il/~hart/papers/adapt.pdf) | Consulted; retained existing fictitious play rather than adding an unvalidated regret solver |
| Lanctot et al. (2017), *A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning*, NeurIPS 30. [Original](https://proceedings.neurips.cc/paper/2017/file/3323fe11e9595c09af38fe67567a9394-Paper.pdf) | Diverse scripted opponents, explicit self-play and isolated evaluation; no PSRO population-learning claim |
| Browne & Maire (2010), *Evolutionary Game Design*, IEEE TCIAIG 2(1), 1–16. [Author manuscript](https://cambolbro.com/games/shibumi/Yavalath_EvolutionnaryGameDesign_c31909.pdf) | Empirical formation/gameplay screening; no evolutionary design or human enjoyment result |
| van den Herik, Uiterwijk & van Rijswijck (2002), *Games solved: Now and in the future*, Artificial Intelligence 134, 277–311. [Original manuscript](https://citeseerx.ist.psu.edu/document?doi=8296bc0ab855841088b31190c9f2923951853d7b&repid=rep1&type=pdf) | Separated submission complexity, executed actions and actual successor states; no solved-game claim |
| Silver et al. (2018), *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*, Science 362, 1140–1144. [Author manuscript](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/alphazero-shedding-new-light-on-chess-shogi-and-go/alphazero_preprint.pdf) | Consulted for policy/search/self-play separation; Chronos retains its residual style learner, not AlphaZero or a learned value network |

## Remaining limits

Balance certification, broad exploitability estimates, human strategy/diversity
studies and statistically supported learned-policy generalization require further
experiments. Four screening seeds do not become 4,800 independent observations.
Sparse delay efficacy in the exploration screen is a negative result, not evidence
that every eligible delay should be played. Native memory consumption and sustained
mid-game latency are not established by the opening allocation probe. Available CI
must resolve the local transport/checkpoint verification gaps before release.

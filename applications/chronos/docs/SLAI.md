# Chronos on SLAI

This page says what the SLAI player does, which SLAI services it uses, how it learns, and how it tells you what really ran. It mirrors how GangUP integrates
SLAI (an external learner, a governed knowledge repository, guarded agents, honest stage reporting) and reuses `applications/tools` for everything that is not
about the game.

## Supported modes

| Mode | Player 1 | Player 2 | What it is for |
| --- | --- | --- | --- |
| **Player v. SLAI** | you or SLAI (your choice) | the other | The real thing: SLAI reads you, searches and learns from the result. |
| **NPC v. SLAI** | SLAI or the NPC (your choice) | the other | Watch SLAI against a scripted opponent (Rookie, Regular, Veteran): step one turn, or play to the end. Good for seeing it adapt, and for training. |
| **Player v. NPC** | you or the NPC | the other | A game against a scripted opponent, without SLAI. |
| **SLAI v. SLAI** | SLAI | SLAI | Independent deployment and simultaneous self-play. |

## What the SLAI player does on a turn

The decision is one pipeline (`brain.py`). A turn is a simultaneous-move game, so there is no "best reply" to a plan that has not been written yet. The pipeline
therefore reads the position, the opponent's habits and its own learned policy, and plays a mix.

1. **Situation.** Facts and tags about the public board (points, exposure of each Strategos, who holds the centre, how open the opening is ...). Plans are never part of it.
2. **Knowledge.** Tactics whose conditions hold are retrieved from SLAI's **governed knowledge repository** (`assurance.KnowledgeRepository`, searched with the
   `ScopedLexicalRetriever`). Each tactic biases some styles of play. Sixteen validated tactics ship in `data/tactics.json`; seeding is idempotent, edited
   tactics get a new revision and removed ones are archived, never deleted.
3. **Planning.** SLAI's **Planning Agent** decomposes every style (core rush, core hold, hunt, guard, contest, trade, probe) as an HTN (`planning_types.Task`) whose
   preconditions are facts about the position. A style with no feasible decomposition is masked out.
4. **Opponent model.** Every revealed plan is read as a style and counted, with older turns fading. A plan that none of the styles explains is read as `probe`; that
   means "unexplained", not an intent ([CLASSIFIER_CALIBRATION.md](CLASSIFIER_CALIBRATION.md)). A saved model that fails validation (negative or non-finite counts, impossible
   rates, malformed openings) is never used: it is moved aside with the reason and a fresh model starts. The model is kept per *kind* of opponent (a person, each NPC
   level) and per rule configuration (moves per turn, delays: the stored key ends in the rules fingerprint) in the database, so it carries over between games. Its confidence rises when its forecasts come true.
5. **Search.** Candidate plans in every feasible style are resolved by the *real rules engine* against plans sampled from the opponent model, forming a matrix
   game. Each plan is scored by its expected value and by the security level of an approximate equilibrium mix (fictitious play). The weight λ of the equilibrium
   part falls as the model proves itself: unknown opponents get safe, unpredictable play; read opponents get exploited. The search is time-boxed (Settings →
   thinking time). The search is a *restricted* game: the candidates are evaluated against a finite set of opponent plans (one deterministic plan per style for
   coverage, the rest sampled from the model, or every legal plan when there are few), so its "safe value", "win" and "lose" figures are about those plans and the panel
   labels them so, together with an upper bound and the gap between it and the mix found. Every candidate belongs to a style the Planning stage allows, including the
   emergency tactics, which are relabelled (with a note) rather than slipped in.
6. **Learner.** SLAI's **external learner** (`src.agents.learning.external_dispatch`) chooses the style to commit to, on top of the search's value of each style
   and the tactics' bias. Its output is a bounded *residual*, so it refines the search and can never silently replace it.
7. **Guardrails.** The learner's choice may not be worse than the best plan found by more than `override_margin`; if it is, the best style plays and the answer says
   it overrode the learner. A plan that risks the Strategos gets a second opinion from SLAI's **Collaborative Agent** (`assess_risk`), bounded by a domain floor:
   the agent may veto a plan, never force one.
8. **Mixed play.** The plan is drawn from `(1 − λ) · softmax(value) + λ · equilibrium mix`, so a read opponent cannot simply predict it.
9. **After the turn.** The opponent's plan, now public, is classified and added to the model; the explanation of the decision is stored with the turn.

SLAI's **Evaluation Agent** (a periodic health forecast) and **Observability Agent** (batched latency and event telemetry) run in the background and never sit in
the path of a decision.

### Secrecy

* The server generates SLAI's plan only after yours is in, from the public board; the plan and its reasoning are stored only once the turn has been played.
* The brain is handed the match object but never reads the pending plans (a test spies on them).
* Advice (the "Ask SLAI for advice" button) uses the same pipeline for *your* seat with the learner switched off: nothing is learned from it, and it opens no learning episode.
* The secret continue/stop choice is held on the server and revealed only when both are in.

## How it learns

Learning is SLAI's own service, not a copy: a residual-softmax policy trained by REINFORCE, a transition store and hashed atomic checkpoints. Chronos owns only what is
specific to the game (`learner.py`):

* **What the policy sees.** 47 features of the public position and of the opponent model (`FEATURES`). The opponent's *plan* is never a feature.
* **What it chooses.** One style of play, restricted by an action mask (the HTN-feasible styles).
* **Reward.** The result (+1 win, −1 loss, 0 draw) plus a small *potential-based* shaping term from the side's own position (so shaping cannot change which policy is best).
* **Identity.** A fingerprint of the feature and style definitions is part of the checkpoint. Weights are never loaded under a schema that means something else.
* **Which games teach it.** Each decision is stamped with the *behaviour version* of the policy that made it (a hash of its parameters and temperature). A game is used
  for the gradient only if every one of its decisions was made by the policy that is current when the update runs; a game that overlapped an update is *stale*: it still
  informs the baseline but gives no gradient, and the counts of stale and unversioned games are reported. Decisions without a version are never credited.
* **Durability.** Every finished game is one idempotent line in `episodes.jsonl` (a game is paid once, even after a restart); checkpoints are restored on start.

Modes (Settings, or the *Learning* box in the SLAI panel):

| Mode | Behaviour |
| --- | --- |
| **Off** | Nothing is recorded; the prior's best style decides. |
| **Evaluate** | Greedy answers from the restored checkpoint. The policy is frozen. Games are scored and kept. |
| **Train** | Sampled answers. Finished games update the policy after `learning_min_episodes` games, and it is checkpointed. |

A game you abandon (starting another one) is closed for learning, not counted. The panel shows policy id, training step, games finished, decisions recorded,
optimiser steps, whether parameters have actually changed, and checkpoints saved and restored, as separate facts: an acknowledgment is not an optimiser step.

## Randomness, saves and telemetry

* **Reproducible play.** Every random choice of a scripted opponent or of SLAI's search is seeded from where it is made (seed, turn, side, purpose), never from how many
  choices came before it, so a game saved and restored continues exactly as an uninterrupted one would. Games saved before this carry the older stream and keep it.
* **Damaged saves.** A saved game is validated completely before it is rebuilt (exactly eighteen pieces, each on a distinct tile of the board, a consistent phase and
  outcome, and so on). One that fails is moved to a quarantine table with its reason, the next restorable game is restored, and the player is told; nothing is deleted.
* **Health is not telemetry.** The fallback rate behind the health forecast counts decisions that used a fallback, over a sliding window of 60, whether or not telemetry was
  delivered. The telemetry queue is bounded (256); when it overflows the oldest records are dropped and counted.

## Telling you what really ran

Every decision carries a *stages* list, and the SLAI panel shows it:

* **real**: the real SLAI agent or service answered (`knowledge: real (governed repository)`, `learner: real (train)`, `search: real (756 simulations, 28 opponent plans)`).
* **lite**: the documented plain-Python fallback ran instead, and why (`planning: lite (StageUnavailable: planning: unavailable)`).
* **off** / **not needed**: skipped by setting or by the situation (the risk opinion is only asked for when the Strategos is at risk).

Every call into an agent is guarded: time-boxed, one at a time per agent, behind a circuit breaker that opens after repeated failures and closes after a cool-down.
An agent that cannot load (for instance the Planning and Evaluation agents without PyTorch) is reported with its real error, and its stage falls back; it is never
shown as working. `python -m applications.chronos --check` lists the same facts before you start.

## Reuse of `applications/tools`

| Concern | From `tools` |
| --- | --- |
| Server, routing, access token, marker header, errors, CSP | `server`, `errors` (`LocalServer`, `Router`, `ServerOptions`, `Identity`, `AppError` family) |
| Storage and preferences | `storage` (`Database`, `Migration`, `Prefs`/`Pref`, `default_data_dir`) |
| Configuration | `config` (`load_section`, `Field`) |
| Agents | `agents` (`AgentHub`, `AgentSpec`) |
| Start-up checks | `startup` (`Finding`, `check_*`) |
| Desktop / launch | `desktop` (`announce_error`, ready line) |
| Web client | `build-static.mjs`, `slai-ui.css`, the TS `createClient`, `dom`, `ui`, `theme`, `icons`, the shared start-up screen |

## Not verified in this build

* SLAI's **Planning** agent imports PyTorch. The machine this was developed on does not have it, so the planning stage was tested only against a stand-in with the same
  interface (`tests/support.py`: `FakePlanner`, `FakeRisk`). The Prediction and Evaluation agents load without it and were run for real (see below). Everything that loads without PyTorch (the external learner, the
  governed knowledge repository, the Collaborative and Observability agents, the HTTP server and the web client) was run for real. On your machine `--check` and the
  SLAI panel say which stages are real.
* The Windows desktop run (launching from the folder with SLAI's own virtual environment, and a Tauri window if you add one) was not exercised here.

## Formations, budgets and temporal actions

The seven style actions are unchanged. The conditioned schema (43 features in 3.1; **47 from 3.2**, which adds both sides' Warden share, the opponent's change pressure and its calibration) includes the movement budget, delay eligibility, observed delay rate and both revealed formations. `chronos.learning.v4` fingerprints bind the feature/action and formation definitions; old models are kept separate. Opponent-model keys and evaluation caches bind the complete rule configuration. Batch experiment identities include movement limits, delays, formations and custom slots.

Blind formation selection receives no private match commitment. Search considers validated temporal candidates, including interceptions made possible when a crossed tile is vacated in an earlier slot. Delay candidates must improve their movement-only parent to remain eligible. The opponent model observes only revealed plans and learns delay and slot-kind frequencies.

`slai.lookahead_turns` enables a bounded simultaneous heuristic continuation (default 2). The solver retains its restricted matrix and mixed strategy; no MCTS, CMAB, PSRO, double-oracle or whole-game equilibrium guarantee is claimed. [Implementation, exact complexity and actual experiments](STRATEGIC_EXPANSION.md) document these boundaries.

Headless batches accept `--moves-per-turn 3|4|5|6`, `--tactical-delays`, `--max-delays 0|1`, `--formations` (named, custom or adaptive), and `--custom-slots` (nine portable slot indices). Self-play now uses the explicit `slai-slai` mode, including persistence validation. Example from the SLAI root:

```powershell
python -m applications.chronos.training --data-dir chronos-experiments --mode train --memory-policy --games 24 --moves-per-turn 6 --tactical-delays --formations classic central_concentration distributed_defence flank_reinforcement strategos_protection --opponents rookie regular veteran self
```

`--memory-policy` is an explicit in-memory mechanics experiment: it does not establish durable checkpoint restoration or held-out learned-policy improvement. For durable training, omit it and verify SLAI's checkpoint readiness first.

## Larger boards and the Cavalry

The deployment choice is a bandit over *army pair × five formations* (30 arms on a board without Cavalry, 90 with it), its prior bounded to a fixed number of one-turn simulations so a thirty-piece board stays interactive. Armies are keyed `"scouts/cavalry"` in the opponent model (`chronos.opponent.v5`); the learner (`chronos.learning.v5`, 51 features) sees both armies' Cavalry shares, the board's capacity and whether the option is on, and normalises piece counts by capacity. The search always adds, for every style, a variant that spends one slot on the side's best-placed Cavalry (the exact simulation then judges it), and no evaluation counts a Cavalry as scoring. Measured cost: [CAVALRY_AND_BOARDS.md](CAVALRY_AND_BOARDS.md#evidence).

## Armies and deployment learning

The SLAI player starts a game by choosing an army (2–7 Scouts) and a predefined formation, blind (`SlaiBrain.select_deployment`). Its evidence is of two kinds, combined over 30 arms:

* a *prior* from a one-turn heuristic matrix against the opponent's likely deployments (its formations and armies seen so far, Classic when nothing was seen), discounted by 0.03 per Scout away from Classic; and
* *results*: the mean result of its own games with each arm against this kind of opponent and rule configuration (`OpponentModel.record_result`, written when a game finishes and only while the models learn), blended with the prior (which counts as four games), plus an upper-confidence bonus. A softmax makes the pick unpredictable.

**What the scripted army screen shows (and does not).** `python -m applications.chronos.benchmarks --armies --trials 24 --sizes 9 --output …` plays every ordered pair of armies with scripted policies, both seats, 1,728 games ([`docs/army-screen.json`](army-screen.json)). Against the other armies, the share of points taken rises steadily with the number of Scouts: 0.39 (2 Scouts), 0.50, 0.60, 0.81, 0.87 (Classic), 0.92 (7 Scouts), with seed-clustered 95 % intervals that exclude each other at the ends. The scripted games end in about five turns, by core points: Scouts reach the core sooner and Wardens cost tempo, which outweighs their higher value. Consequences, stated plainly:

* the compositions are **not balanced** for these players, and 7 Scouts cannot be told apart from Classic here (the intervals overlap); the rule (at least 2 Scouts, 1 Warden, 1 Strategos) was set by the product and is unchanged;
* this says nothing certain about strong or human play, or about SLAI's search, which values material differently; the screen is a warning, not a measurement of the game;
* the one-turn prior is almost flat across armies (mean 0.49–0.50 on 9 × 9 and 0.49–0.53 on 13 × 13, a little higher for Warden-heavy armies), so it tells the player next to nothing about armies and leans slightly the wrong way against this screen. It is discounted away from Classic, and results must decide; with few games the player will mostly stay near Classic, and may still try a weak army while it explores. Nothing here shows that the learned choice beats always playing Classic; that needs many games against a fixed opponent and has not been run.

## Learning, predicting, adapting, control and evaluation

| Loop | What it is | Real agent? | What it is evidence of |
| --- | --- | --- | --- |
| Learning | Learner schema v4: 47 features (army shares, change pressure, calibration), deployment bandit | external learner (SLAI) | the mechanism works and is restored; not that it plays better |
| Predicting | Shadow forecast of the points margin, 2 turns ahead, reconciled each turn | Prediction Agent when loaded, else a persistence baseline, and it says which | its error against "nothing changes" |
| Adapting | CUSUM change detector on the opponent's style surprisal; online calibration exponent (`beta`) | native (a second detector would be redundant) | detection delay and false alarms on synthetic opponents (tests) |
| Control | `BudgetGovernor`: integral controller on search effort, floor 25 %, anti-windup, cut on truncation, warm start across games | native | fewer cut-short searches at lower effort |
| Evaluation | `independent_comparison` on raw cases, profiles `forecast` and `control` | Evaluation Agent when loaded; otherwise *not checked* | the agent recomputes what it is given; it cannot tell whether the cases are honest |

**Predicting, honestly.** Games are at most `max_turns` long, so the series are short. In a direct probe the agent chose its naive model and withheld intervals for 8, 14 and 40-point series (about 3–5 ms per forecast): the forecast is then the baseline, the skill is zero, and the interval-coverage gate of the `forecast` profile cannot be met. The panel shows the counts of issued, limited and abstained forecasts and the models chosen. A forecast of a quantity the next plans decide would be circular if it steered those plans, so it does not: the stage is advisory, as the agent's own documentation prescribes. The Prediction Agent's drift detection is not used: in its own report it noticed a level jump in 2 of 20 streams, whereas the CUSUM here is built for the one thing needed (a change in what the opponent does). `ControlAgent` is **not** wired: it regulates linear state-space plants with registered matrices, and Chronos has none; calling it would be decoration.

**Control, with the measurement.** `python -m applications.chronos.benchmarks --governor --trials 16 --sizes 13 --samples 28 --per-style 5 --think-ms 60` ([`docs/governor-study.json`](governor-study.json)) searches 167 identical positions twice, with the full configured effort and with the governor, under a time box tight enough to bite. Fixed: 106 of 167 searches cut short, mean 52 ms. Governed: 4 cut short, mean 33 ms, mean 14 of the 28 configured samples. The Evaluation Agent's `control` profile recomputed the comparison from the raw cases: error ratio 0.26 (95 % interval 0.23–0.29, well inside the gate) but **`does_not_meet_gates`**, because the profile allows no violation and four searches were still cut short (the cold start and the first expensive positions). Two things this does not show: that the governed decisions are as good (they look at half the plans), and that it matters at the default time box on a fast machine, where the fixed search is rarely cut short. Timings are of one machine at one moment.

**Adapting.** `OpponentModel` v4 keeps `shifts`, a CUSUM statistic, and a calibration exponent fitted online (the stored Brier score is a moving average; on stationary synthetic opponents the calibrated forecast is on average no worse than the raw one, and sharper for a steady opponent). After a detected change 35 % of the old evidence is kept. A person who changes style slowly is not detected; a stationary mixed opponent produces few false alarms in the tests, but the thresholds were chosen on synthetic data, not on people.

**Seeded play.** With `app.seed` set the governor is off (repeatable play); the time-limited search is otherwise already timing-dependent. The deployment pick is seeded either way.

**Not verified.** The browser client was type-checked and its logic unit-tested, but this build was not driven in a real browser (the end-to-end workflow in `docs/STRATEGIC_EXPANSION.md` is unchanged and was not rerun); nothing was run on Windows; the Planning Agent's real decomposition needs PyTorch and was not exercised; the deployment bandit has been tested for mechanism, not for strength.

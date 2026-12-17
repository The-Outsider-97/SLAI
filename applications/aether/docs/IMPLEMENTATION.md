# Implementation notes, measurements and limits

## Base

Built on SLAI commit `4293132566181edb752987d7255c28f0599c701f` plus the changes then present locally in
`src/agents/learning/{contracts,external_dispatch,external_learning,softmax_policy}.py`. On 8 December 2026 the head of `SLAI-v.2.5` was
`d3eb6c612f781d044afdfaa11003a8f06c1e823a`; `src/` there matches what Aether was built on, apart from line endings. Reference applications: Chronos
and GangUP. Game reference: `SLAI_v2.2/games/aether`.

## Verification

Linux, Python 3.13.18, Node 22.

| Command (from the SLAI folder unless said) | Result |
|---|---|
| `python -m unittest discover -s applications/aether/tests -t .` | 84 passed, at both commits |
| `tsc -p tsconfig.json`, `tsx --test tests_ts/*.test.ts` (in `applications/aether`) | clean; 8 passed |
| `python -m unittest discover -s applications/tools/tests -t .` | 105 passed |
| `python -m applications.aether --check` | 0 blocking, 1 warning (Python newer than SLAI declares) |
| `python -m pytest tests -q -p no:cacheprovider --timeout=120 --continue-on-collection-errors` at `d3eb6c6` | 2885 passed, 25 failed, 7 collection errors, 44 skipped. **Not a passing run.** |

The 25 failures and 7 errors are the same with `applications/aether` removed. Each traces to a module that could not be imported here: `trimesh`,
`shapely`, `librosa`, `websocket`, `reportlab`, `train_lantra`, `train_vqc`, `applications.splanner.app`. The pytest runner and `pytest-timeout`
were installed for this run. `deployment/test`, listed in `pyproject.toml`, does not exist in the repository.

The application was also driven end to end: full matches in all three modes over HTTP with all eight play agents loaded, and in a headless
Chromium (wide and narrow windows, corner push menu, end screen, reload, no console errors).

## Design decisions

* **One judge.** `rules.py` is pure and decides legality, results and adjudication for the screen, the NPCs and SLAI alike.
* **The server owns the match.** The page draws what it is told and sends the action a person chose. Computer turns are decided once and played one
  action per request, so they can be followed and paused.
* **Hidden information stays hidden.** The page is sent only the next two tiles. The players search a copy in which the later ones are reshuffled.
* **Search over whole turns.** Every pair of actions is enumerated (typically a few hundred distinct positions); the most promising are answered with
  the opponent's best reply until the thinking time is used. Only answered turns can be chosen.
* **SLAI chooses between searched turns.** Tactics, conclusions, plans, playouts and the learned policy decide which *style's* answer to play.

## Measured strength

All on a 2-core cloud machine, Python 3.13, "Normal" thinking, untrained policy, built-in weights. Score = (wins + ½ draws) / matches. Tiles and
openings are paired so both sides get the same luck. Thinking is time-limited, so a repeat does not reproduce match for match.

| Player | Against | Tiles | Won | Drawn | Lost | Score |
|--------|---------|-------|----:|------:|-----:|------:|
| SLAI player, all agents | Regular | set 1 | 24 | 2 | 6 | 0.78 |
| SLAI player, all agents, repeat | Regular | set 1 | 29 | 0 | 3 | 0.91 |
| SLAI player, all agents | Regular | set 2 | 26 | 0 | 6 | 0.81 |
| SLAI player, Simulation Agent only | Regular | set 1 | 29 | 0 | 3 | 0.91 |
| SLAI player, Simulation Agent only | Regular | set 2 | 26 | 1 | 5 | 0.83 |
| Search alone (one style, no clock) | Regular | set 1 | 31 | 0 | 1 | 0.97 |
| SLAI player, all agents | Veteran | set 1 | 13 | 4 | 15 | 0.47 |
| Search alone (one style, no clock) | Veteran | set 1 | 17 | 0 | 15 | 0.53 |

What this does and does not show:

* The SLAI player beats the Regular NPC clearly: 80 of 96 points over three runs (0.83).
* It is **about level with the Veteran NPC**. Matches between them almost always go to the turn limit.
* **The layers above the search have not been shown to make it stronger.** The search alone scored as high or higher. With an untrained policy and 32
  matches a row, differences under roughly 29 points cannot be told from chance (the Experimentation Agent's estimate), and the same set-up gave 0.78
  once and 0.91 once.
* **Improvement through training has not been demonstrated.** The mechanics work: decisions are recorded and rewarded, an optimiser step changes the
  parameters, the checkpoint restores, the audit record verifies. Showing that the trained player is better needs far more matches than were run here.
* No people have played it in these measurements.

On 420 positions from random play the Reasoning and Planning Agents returned the same conclusions and feasible styles as the Python fallbacks. For
this game their value today is that the inferences and plans run in SLAI's engines and are reported there, not a different answer.

## Defects found while building, and fixed

| Defect | Effect | Found by |
|--------|--------|----------|
| A turn whose reply had not been examined was scored as if the opponent did nothing. | The player preferred exactly the turns it had not checked. Search against Regular went from 22 won, 1 drawn, 17 lost to 37, 1, 2 (40 matches). | measuring |
| Replies examined late were cut short by the deadline. | Later candidates looked safer than they were. | reading the same code |
| The start-up check built every agent before the bridge configured them. | Agents ran without `AgentFactory` and Aether's settings; audit records went to the checkout's shared provenance store. | `git status` after a browser run |
| The shared UI skin overrode the game's colours; dialog menus lost their borders. | Wrong look. | screenshots |

The first three have regression tests.

## Differences from v2.2 in the page

The layout, colours, board, cards, log and end screen are the v2.2 ones. Added: the mode list, options and new-match buttons, a hint line, the
standings, the SLAI tab and "View the board". Changed: the Home button opens the match options (there is no v2.2 menu to return to); fonts fall back
to system fonts unless Montserrat and Inter are installed, because the content policy allows no web fonts; the Tailwind CDN is replaced by local CSS.
v2.2's two-person mode is not among the three requested modes and was left out.

## Limits

* "Normal" thinking took under a second per turn on the measuring machine; "Deep" is given about three seconds. A slower machine examines fewer replies.
* The search looks one turn and one reply ahead. A trap two turns deep is not seen except through playouts.
* Adjudication decides most matches between careful players (see RULES.md, "What to expect"). Changing that means changing the rules.
* Loading the agents took about 20 seconds at start-up.
* The Governance Agent could not start on the measuring machine (no signing key configured), so the agents ran without the central governance gate.
  Behaviour with the gate in place has not been checked.
* SLAI declares Python `>=3.10,<3.13`; the measurements used 3.13.
* Not tried on Windows.

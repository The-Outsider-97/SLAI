# Aether Shift

A two-player strategy game on a 5×5 floating island, rebuilt for SLAI from the v2.2 game (`games/aether`). The screen is the v2.2 one; the rules,
the server and the computer players are new.

| Mode | Who plays |
|------|-----------|
| **Player v. SLAI** | You against the SLAI player. |
| **NPC v. SLAI** | A rule-based opponent against the SLAI player; you watch. |
| **Player v. NPC** | You against a rule-based opponent (Rookie, Regular or Veteran). |

## Start

From the SLAI folder, in the Python environment SLAI runs in:

```
python -m applications.aether --check      what this installation can and cannot do
python -m applications.aether              start and open the browser (port 8773)
python -m applications.aether --dev        the same, rebuilding the web client first if its sources changed
```

or `python applications/aether/run_aether.py` from anywhere. The page needs the link printed at start-up; it carries a one-time access token. The
server listens on 127.0.0.1 only.

Loading the SLAI agents takes some seconds at start-up. An agent that does not load is listed with the reason; the stage it served uses a plain
Python fallback or is skipped, and the **SLAI** tab shows which.

The web client in `dist/` is already built from `src/client/`. To rebuild it, run `npm install` once in `applications/aether`, then
`python -m applications.aether --build` (needs Node).

## Play

* **OPTIONS / NEW MATCH** chooses the mode, your colour, who moves first and the NPC level.
* Pick an action card (keys **1–5**), then a highlighted square. Each turn has two actions. A corner SHIFT asks which of its two ways.
* **ASK SLAI** asks what SLAI would do in your place. It uses public information only and teaches the player nothing.
* **NPC v. SLAI** can be paused, stepped, run again or played to the end.
* The **SLAI** tab shows, for the last decision, the style chosen, the stages that ran, the tactics and conclusions used, and what the player has
  learned about its opponent.
* An unfinished match is there the next time you start.

The rules, and what changed from v2.2 and why, are in [docs/RULES.md](docs/RULES.md).

## Teaching the SLAI player

It learns from every finished match it plays, unless learning is set to *evaluate* (frozen) or *off*. Close Aether first, then:

```
python -m applications.aether.training evaluate --opponent regular --games 40
python -m applications.aether.training train --opponent mix --matches 60
python -m applications.aether.training tune --opponent regular --evaluations 24
```

`evaluate` changes nothing. Compare before and after with the same `--seed`, and read the interval it prints: a few dozen matches only show large
differences. See [docs/SLAI.md](docs/SLAI.md).

## Where things are kept

`%LOCALAPPDATA%\SLAI\Aether` on Windows (`--data-dir` to change):

| File | What it holds |
|------|---------------|
| `aether.sqlite3` | matches, scoreboard, opponent models, records set aside as damaged |
| `preferences.json` | your choices |
| `knowledge.sqlite3` | the tactics in SLAI's governed knowledge repository |
| `learning/` | policy checkpoints, the episode ledger and receipts, the audit ledger, the Learning Agent's memory, tuned weights |
| `backups/` | backups made from the application |

Settings for the server and the search are in `configs/config.yaml`. **Forget** in the SLAI tab clears the opponent models; deleting `learning/`
returns the player to its untrained state.

## Tests

From the SLAI folder:

```
python -m unittest discover -s applications/aether/tests -t .
```

and from `applications/aether`, after `npm install`: `npm run typecheck && npm test`.

## Layout

```
rules.py       the only judge of a move          app.py, routes.py   server (on applications/tools)
match.py       one match and its saved form      brain.py            the SLAI player's decision
heur.py        position features and styles      bridge.py           the guarded SLAI agents
search.py      two-ply search over whole turns   learner.py          SLAI external learner adapter
npc.py         Rookie, Regular, Veteran          knowledge.py        governed tactics library
opponent.py    what the opponent tends to do     infer.py, playout.py  inferences and simulation model
training.py    evaluate, train, tune             src/client/         strict TypeScript, shared SLAI UI kit
```

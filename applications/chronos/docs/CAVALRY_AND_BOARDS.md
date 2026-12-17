# The 15 × 15 board, full-size armies and the Cavalry (rules v5)

What was built, what is verified, and what is not. The rules text is [RULES.md](RULES.md); the authority is `rules.py`.

## Boards and armies

| Board | Pieces per side | Home ranks | Cavalry option |
| --- | --- | --- | --- |
| 9 × 9 | 9 | 1 | no |
| 11 × 11 | 11 | 1 | no |
| 13 × 13 | 13 | 1 | yes (default off) |
| 15 × 15 | 30 | 2 | yes (default off) |

The core is 3 × 3 with a double centre on every board. A new match always fields the board's full capacity. The historical nine-piece army on 11 × 11 and 13 × 13 (`Rules(size, capacity=9)`, `Rules.legacy`) exists only so that games saved by rules v2–v4 replay unchanged.

An army is `(Scouts, Cavalry)`: 2–7 Scouts, 0–2 Cavalry (only with the option, only on 13 × 13 and 15 × 15), exactly one Strategos and at least one Warden. Piece number *n* of side A is `A<n>`, of side B `B<n>`; the Strategos is the middle number (`(capacity − 1) // 2`, so A5/B5 for nine pieces, A15/B15 for thirty), Wardens fill the numbers outward from it, Cavalry take the two outermost remaining numbers, Scouts the rest. In position lists a side's pieces are `capacity` apart.

## Movement

| Kind | Straight | Diagonal | Interior destinations |
| --- | --- | --- | --- |
| Scout | 1–2 | 1 | 12 |
| Warden | 1 | – | 4 |
| Strategos | 1 | 1 | 8 |
| Cavalry | 1–3 | 1–2 | 20 |

`reach(size, kind, tile)` returns `(destination, crossed tiles in order)`. An enemy on any crossed tile blocks the move; every crossed tile is read at the start of the slot (an enemy that is leaving still blocks); friends never block; a friend on the destination cancels the move.

## Scoring

Material: Scout 1, Warden 2, Strategos 3, Cavalry 2. Core points: 1, 2, 3 and **0** (a single table, `SCORE_VALUE`, decides who scores). A Cavalry on the core or the centre scores nothing, a Cavalry on the centre means no side holds it for the tiebreak, it is not counted in the fewest-pieces tiebreak, and the scoring-potential bound pairs the scoring pieces, highest first, with the core multipliers (2, 1, 1, 1, 1, 1, 1, 1, 1).

## Privacy, persistence, compatibility

* Army and formation are submitted together and revealed together; the committed values are never in a viewer's data before the reveal (server-side secrecy, as before: this codebase has no cryptographic commitment).
* `chronos.rules.v5` documents state `capacity` and `cavalry` and are checked against the fingerprint. v2, v3 and v4 documents get capacity 9 and no Cavalry and are checked against the fingerprint they were saved with; the historical fingerprint hashes exactly the old tuple (no new field). A historical version refuses a rule set it cannot express. Unknown versions are refused.
* Saved formations (`chronos.formation.v3`) record capacity, Scouts and Cavalry; v1 and v2 files are read as nine-piece formations; a formation of another capacity is not offered to a match, and is not treated as corrupt.
* API: `POST /api/matches` takes `cavalry` (a boolean, only for 13 and 15); deployments take integer `scouts` and `cavalry`; `GET …/formations` returns `{armies:[{scouts,cavalry,wardens,label,kinds,predefined}], saved, zone, capacity, rows, cavalry}`.

## Formations

The five predefined formations are rules (side-relative slots), not tables: the Strategos on the rear rank, Wardens where each formation prefers them (Distributed Defence spreads them evenly along the rank), Cavalry on the outermost remaining slots, Scouts the rest; side B is the reflection (a half-turn on 15 × 15). A nine-wide single rank keeps the original layouts. A test enforces that the five are distinct for every board, army and side, and that each is identified back to its name.

## Evidence

Verified here (Python 3.10, Linux VM, no torch): 335 Python tests and 19 3D-model tests; `tsc` and 65 client tests; `--check`. Reference geometry in the tests is written from the rules above, independent of `KIND_RANGES`.

* **Search cost** (`benchmarks --search-probe --sizes 9 11 13 15`, fixed work, allocation tracing on; `docs/expansion-search-probe.json`): median 55–98 ms, worst 160 ms (15 × 15); peak Python heap 0.5 MB.
* **Deployment choice and a plan decision** on 15 × 15 with 90 arms: 0.3 s and 0.1 s in a brain run with a 400 ms time box.
* **Scripted-play screen** (`benchmarks --boards`, 24 seeds × both seats × two formations; `docs/board-expansion-screen.json`, and `…-no-deny.json` with the scripted Cavalry core-tile bonus switched off): 25–150 games/s; decision latency p95 ≤ 0.8 ms; mean game length 5 turns (9 × 9) to 18 turns (15 × 15).
* **Balance risk, reported not tuned.** Two Cavalry in place of two Wardens change a side's score against the plain army by +0.32 [0.18, 0.45] on 13 × 13 and +0.28 [0.16, 0.40] on 15 × 15 as attacker (seed-clustered 95 % intervals, difference to the plain mirror played by the same scripts); the figures are about the same without the Cavalry bonus, so the effect comes from the piece's reach, not from that heuristic. This is evidence about scripted players only. No rule was changed in response; because the option is off by default and chosen by both players of a match, the risk is bounded to games that opt in.

## Not verified

* The browser interface was **not** driven end to end (no browser session); only the TypeScript logic, the compiled bundle and the served API were tested.
* The upstream GitHub repositories, branches and pull requests named in the task were not accessed, nothing was committed or pushed, and no cross-repository SLAI service was exercised beyond the local bridge.
* The torch-dependent Planning Agent and Windows were not run.
* SLAI's *playing strength* with Cavalry was not measured, only legality, cost and the scripted screen; the learner and the opponent model have no Cavalry training data yet.

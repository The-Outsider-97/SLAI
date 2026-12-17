# Chronos: the rules, as implemented

The rules authority is one module, `rules.py`. The server, the NPC, the SLAI player's search and the tests all ask it; nothing else re-implements a rule.
The source is the printed *R3D Chronos* sheet. Where the sheet is silent, contradicts itself or has a typo, this page says what Chronos does and why.
`tests/test_rules.py` and `tests/test_match.py` pin every point below.

## The game in one page

* **Board.** 9 × 9, 11 × 11, 13 × 13 or 15 × 15. Player 1 starts on row 1 (top), Player 2 on the last row (the last two rows on 15 × 15 are each side's home ranks).
* **Core.** The middle 3 × 3 tiles. Its middle tile is the **centre** and counts double. On every board size the core stays 3 × 3.
* **Pieces.** Nine per side: one Strategos, at least one Warden and at least two Scouts, chosen privately as the side's **army** (see below). Classic is 6 Scouts and 2 Wardens, and orders the home row Scout, Scout, Scout, Warden, **Strategos**, Warden, Scout, Scout, Scout; every other formation of that army keeps the same counts.
  On the larger boards the extra home-row tiles are left empty, so the Strategos and Wardens stay in the middle.
* **Value.** Strategos 3, Warden 2, Scout 1. A piece on the core scores its value; on the centre, double. The sheet's examples (a Strategos on the centre is 6,
  a Strategos and a Warden on the core 5, a Warden on the centre and one on the core 6, a Strategos and two Scouts 5, two Wardens and a Scout 5) are a test.
* **Moving.** A Strategos moves exactly one adjacent tile in any of eight directions. A Scout moves up to two tiles straight or one diagonally. A Warden moves one tile straight.
* **A turn.** Both sides secretly submit movement orders in 3, 4, 5 or 6 shared execution slots (default 5), never ordering a piece twice. With fewer pieces than the slot limit, every surviving piece must receive a movement order. Otherwise at least one movement order is required. Optional delays consume slots and never satisfy movement obligations.
  Plans are then played **slot by slot**: slot *k* reveals and resolves the *k*-th move of both plans at the same moment.
* **Winning.** Eliminate the enemy Strategos, or hold **5 or more core points** (the target is `win_points`, 5 by default; this page says 5 where the rules are the defaults).

## Boards, full armies and the Cavalry (rules v5)

A new match fields one army per side that fills its home zone: 9, 11, 13 and 30 pieces on the four boards (the 15 × 15 board has two home ranks per side). The army is a pair *(Scouts, Cavalry)*: 2–7 Scouts, one Strategos, 0–2 Cavalry and at least one Warden, the rest Wardens; the Cavalry exists only when the match enables it and only on 13 × 13 and 15 × 15. All counts are exact integers (a boolean is not a count). Identifiers are A1–A*n* and B1–B*n* for an *n*-piece army, written exactly so.

**Cavalry.** It moves 1–3 tiles straight or 1–2 diagonally along one line. Friends on the way do not stop it; an enemy on *any* crossed tile does (the move is *blocked* and still counts as a move). Crossed tiles are read at the start of the slot, so an enemy that moves away in the same slot still blocks. It is worth **2 as material** and **0 on the core**, with no centre multiplier. It can stand on, cross and fight on the core and the centre, but it never holds the centre for the tiebreak (a Cavalry on the centre means nobody does), does not count towards the fewest-pieces tiebreak, and is left out of the scoring-potential bound (a side with only Cavalry has a bound of 0 and cannot win on the core).

See [CAVALRY_AND_BOARDS.md](CAVALRY_AND_BOARDS.md) for the geometry table, persistence, API and evidence.

## Private deployment and configurable timing

**Army.** Before arranging the home rank each side picks how many of its eight non-Strategos pieces are Scouts: 2, 3, 4, 5, 6 (Classic) or 7; the rest are Wardens. In 9 × 9 that includes 7 Scouts + 1 Warden + 1 Strategos and 2 Scouts + 6 Wardens + 1 Strategos. The army is committed together with the formation, privately and at the same moment as the opponent's, and both are revealed together. Piece identifiers do not change (A1–A9, B1–B9, Strategos always A5/B5); which identifiers are Wardens follows the army (outward from the Strategos), so a plan, a log or an older record means the same thing everywhere. The five predefined formations exist for every army with the same shape, and a Custom arrangement is any placement of the nine identifiers on the home rank. The scripted NPC plays Classic unless `app.npc_random_armies` is set.

A Warden is worth 2 and a Scout 1 for material, core points and the tie-breaks, so an army with more Wardens is worth more *on paper* and covers less ground in practice (a Warden moves one tile straight). Which effect wins is not established by the rules; see [the army screen](SLAI.md#armies-and-deployment-learning) for what scripted players do, and note that nothing here claims the compositions are balanced.

Choose exactly one of Classic, Central Concentration, Distributed Defence, Flank Reinforcement, Strategos Protection or Custom. All nine pieces occupy distinct tiles of the centred nine-tile home rank, on every board size. Classic preserves the original lineup. Exact patterns and orientation are listed in [the strategic expansion reference](STRATEGIC_EXPANSION.md#formations-and-deployment).

The custom editor exchanges pieces within that zone, resets to Classic and supports portable saved presets. Both sides independently confirm once. The server validates both, reveals both at once, and locks deployment for the match.

The movement-slot limit and tactical-delay toggle are established before deployment and are immutable. Delays default to disabled. When enabled, at most one explicit delay is permitted per side per turn (`max_delays`, centrally configurable as 0 or 1). A delay has no moving piece and is distinct from an unused trailing slot, a cancelled order or an eliminated piece's voided order. It may occur before the first movement or between movements; a trailing delay is rejected. It never prevents the opponent from executing its corresponding order.

For example, with five slots: Scout / Delay / Warden / Scout / Strategos contains four movement orders and consumes all five slots. If four pieces survive, all four must receive orders; if five or more survive, the existing minimum is one. Scoring and elimination are checked after every resolved slot, including delay slots.

## How a slot resolves

An explicit delay records a delay outcome without moving a piece; an unused slot records no order. The other side proceeds normally. For each movement order in the slot, in this order:

1. **Void.** The piece is already gone (it was eliminated earlier in the turn): the move is spent and nothing happens.
2. **Blocked.** A move whose path crosses a tile holding an *enemy* (the middle tile of a Scout's two-tile move; either of a Cavalry's crossed tiles) is invalid (it still counts as a move). Jumping over a friend is allowed. One-tile moves cross nothing.
3. **Cancelled.** The destination holds one of the mover's own pieces *at that moment*: the move is cancelled (it still counts), so there is no friendly
   elimination. If the first piece has since left, the destination is free and the move goes ahead.
4. Otherwise the piece moves.

Then, for the moves that went ahead:

* **Clash.** Both sides moving to the same tile in the same slot eliminate both pieces.
* **Braced.** A piece that lands on an enemy that is *not moving in this slot* eliminates both. An enemy that moves away in the same slot is not hit.
* **Swap.** Two pieces may exchange tiles in one slot; they pass through each other.

A piece that moved in an earlier slot is, in later slots, simply a piece standing where it landed.

## Ending the game

Checked **after every slot**, in this order:

1. **Strategos eliminated:** its owner loses. This is the sheet's "Strategos exception": a Strategos that moves onto any enemy loses, and a Strategos hit by a
   braced enemy loses. The enemy piece that did it is eliminated too, but the game is already decided.
2. **Both Strategoi eliminated in the same slot:** each player secretly chooses *continue* or *stop* (see below).
3. **No pieces:** a side with none left loses; if neither side has any, it is a draw (the sheet's "Mutual Wipeout").
4. **Five core points.** One side at 5 or more wins. If **both** reach 5 or more in the same slot:
   * the side **holding the centre** wins;
   * otherwise the side that got its points with **fewer pieces on the core** wins (a Strategos and a Warden beat five Scouts);
   * otherwise **Sudden Death**: the rest of the turn is not played, one more full turn is, and whoever has more core points after it wins (level is a draw).
5. **Turn limit** (added, see below).

### The secret choice after both Strategoi fall

| Player 1 | Player 2 | Result |
| --- | --- | --- |
| continue | continue | The game goes on without Strategoi. From now on a mutual wipe-out is an unbreakable draw. |
| stop | stop | Draw. |
| continue | stop | Player 1 wins: the one who continued wins, the other conceded. |
| stop | continue | Player 2 wins. |

Both choices are made in secret and revealed together. The server never reports one side's choice before both are in.

## Where the sheet was unclear, and what Chronos does

| The sheet | Problem | Chronos |
| --- | --- | --- |
| Table of *o* (continue) and *x* (stop) with the labels "Tie, Keep going, Win A, Win B" | The labels do not line up with the columns: read literally, *both continue* is a tie and *both stop* means keep going, which contradicts the Mutual Wipeout text ("they both secretly choose Continue ... a draw" only after everything is destroyed). | The table above: both continue plays on, both stop is a draw, one stopping hands the win to the one who continued. |
| "**>5 pieces left**" | Typo: the text under it speaks of fewer than five pieces. | **Fewer than five pieces:** every remaining piece must move. |
| "players who moved the Strategos to the tile loses" | Only covers a Strategos that moves. | A dead Strategos loses, whoever moved. This is the rule the sheet's examples need, and it makes a stationary ("braced") Strategos vulnerable too. |
| "No friendly elimination ... does not apply if the move happens after the opponent has moved to the same tile" | Which move is "first"? | Evaluated at resolution, slot by slot: a friend standing on the tile at that moment cancels the move; an enemy there is just a target. |
| "Jumping over the enemy is not allowed ... the contrary is acceptable" | Which moves can jump? | Only two-tile straight moves have a middle tile. An enemy there blocks; a friend does not. |
| "Core control with 5 or more points" | When is it checked? | After every slot, so that a turn does not keep going once it is decided. |
| "Fewest number of pieces" | Fewest used or fewest alive? | Fewest pieces **on the core** that make up the points. |
| "Sudden Death: play one more turn, whoever scores the most points on that final turn wins" | Points on the turn, or at its end? | Core points at the end of the full extra turn; level is a draw. |
| (nothing) | A standoff never ends: two careful players can shuffle forever. | **Turn limit** (default 40, `max_turns` in `configs/config.yaml`): decided by core points, then the centre, then material (the value of the pieces left); level on everything is a draw. |
| (nothing) | A plan of zero moves. | A plan has at least one move. |
| (nothing) | Plans that name a dead piece. | Not allowed in a plan; but a piece that is eliminated *during* the turn leaves its later move void (it still occupies its slot). |

## Interface details that follow from the rules

* A person's plan is checked twice: the client only offers moves in reach, and the server validates every plan again and answers with the broken rule's code.
* Plans are secret. The server holds a person's plan only until the SLAI or NPC side has planned, then plays the turn at once; a plan is never stored,
  never sent to the other side, and never part of a saved game until it is part of a played turn.
* The computer side's plan is generated **after** the person has submitted theirs, and it reads only the public board.
* A turn that pauses for the secret choice is one record that is extended when the choices arrive; the client replays only the new slots.

## Persistence and rule versions

The active schema is `chronos.rules.v5` / `chronos.plan.v2`. A v5 document states its capacity and Cavalry option and carries a fingerprint over them; v2, v3 and v4 documents keep the nine-piece rules and the fingerprints they were saved with (they cannot describe a 13-piece army, a 15 × 15 board or a Cavalry). V4, v3 and v2 games that are not finished migrate as Classic armies (v2 also with delays disabled and its historical 1–9-slot limits); finished ones replay unchanged. The version is part of the rule-set fingerprint, so opponent models, learner checkpoints and evaluation caches made under v3 are not reused (they would describe a different game). Completed v1 games remain replayable. In-progress seeds and private deployment commitments are never included in public views; full exports are available after a match ends.

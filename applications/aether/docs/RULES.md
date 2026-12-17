# Aether Shift: rules

Two Architects reshape a 5×5 floating island. `rules.py` is the only judge of a move; the screen, the NPCs and SLAI all ask it.

## The board

* 25 squares, columns A–E, rows 1–5. The four corners are **Power Wells**.
* **Red** starts on C1 and its home edge is the top. **Blue** starts on C5 and its home edge is the bottom.
* Seven tiles start on the board: a red straight (C1), a blue straight (C5), a grey cross (C3) and four grey curves around it.
* Tiles are **straight**, **curve**, **T-junction** or **cross**. Their openings are what connects them.
* Each Architect has **4 resonators**.

## Winning

1. **Edge link (path).** A chain of connected tiles from your home edge to the far edge, made only of **your own colour and grey tiles**. The first
   tile must open onto your home edge and the last onto the far edge. Checked after every action.
   * If your action completes the opponent's path, they win.
   * If one action completes both, the player who acted wins.
2. **Power Wells.** Hold resonators on **3 wells** when your turn ends.

## Your turn

Take **2 actions**. All five action cards are always available and may be repeated.

| Action  | What it does |
|---------|--------------|
| PLACE   | Put the next tile, in your colour, unrotated, on an empty square next to your Architect. The next **two** tiles are shown to both players. |
| ROTATE  | Turn any unlocked tile a quarter clockwise. A cross cannot be rotated (it would change nothing). |
| SHIFT   | Click an edge square to push its row or column one step inward. What falls off wraps around, and Architects ride their tiles. A corner asks which of its two ways. |
| ADVANCE | Move your Architect one square, if the openings of both tiles meet. |
| ATTUNE  | Put a resonator on the tile you stand on. It locks the tile; on a corner it captures the well. A **grey** tile cannot capture a well. |

Restrictions on SHIFT:

* A row or column holding a **locked** tile cannot be pushed.
* You may not push a line straight back in the turn right after your opponent pushed it.
* A push that changes nothing is not a move.

## Ending without a victory

* After **60 turns** (30 each), or when the same position (board, Architects, side to move) comes up a **third time**, the match is adjudicated:
  more wells wins; if equal, the longer **reach** (rows covered from your home edge by your connected tiles) wins; if still equal, it is a draw.
* A player with no legal action passes.
* You may resign.

## Differences from the v2.2 game, and why

| # | In v2.2 | Problem | Now |
|---|---------|---------|-----|
| 1 | The README described a shared deck of 3 cards with two actions each; the game had 5 always-available cards. | Documentation and game disagreed. | The five cards are the rule; the documentation says so. |
| 2 | The owner of a resonator could still rotate the locked tile; the README said no one could. | Disagreement. | Locked tiles cannot be rotated by anyone. |
| 3 | A resonator tile could be pushed, even off its well or a grey tile onto a well. | "Lock" did not lock; the grey-tile rule could be bypassed; resonators were lost. | A line holding a locked tile cannot be pushed. |
| 4 | Rows 1 and 5 could never be pushed sideways, and corner clicks were ambiguous. | Edge tests ran in a fixed order. | Edge squares push inward; corners ask which way. |
| 5 | A path was checked only for the player who acted. | A completed path could sit unnoticed. | Both are checked after every action. |
| 6 | The path test was the same for both players. | The same chain won for whoever happened to be moving. | A path uses only your colour and grey, and must open onto both edges. |
| 7 | With the AI moving first, column C needed just two tiles. | Near-immediate first-turn-advantage win. | Follows from rule 6: no path can be completed in the first two turns. |
| 8 | PLACE dealt a hidden random shape; the AI assumed it could pick the best. | Pure luck, and the AI's model of the game was wrong. | Shapes come from shuffled bags (two of each of three) and the next two are visible to all. |
| 9 | The T-junction glyph (┻) pointed the wrong way for its openings. | The picture lied. | ┳ |
| 10 | Holding 4 wells crashed the screen. | `'· '.repeat(-1)`. | The display cannot go negative. |
| 11 | No turn limit, draw or repetition rule; pushes could be undone forever; a skipped AI turn did not count. | Matches need not end. | 60-turn limit, threefold repetition, no immediate push-back, counted passes. |
| 12 | The README allowed PLACE on any empty square; the game required adjacency. | Disagreement. | Adjacent to your Architect. |
| 13 | Victory/defeat and points assumed the person was always Red. | Wrong in other modes. | Results are reported from each seat. |
| 14 | The browser decided legality and silently fell back to a built-in AI when the server failed. | Two sources of truth. | The server judges every move; there is no hidden fallback player. |

The cross is never dealt: only the one that starts in the middle exists, as in v2.2.

## Scoring

As in v2.2. The winner's **score** is 6 for an edge link, 3–5 for wells (higher when the captured wells carry the winner's own tiles) and 3 for an
adjudication or resignation. **Points** (1–100) add a bonus for speed, the way of winning and well-tile control. They are shown positive when the
winner is the person at the screen (Red when nobody is) and negative otherwise.

## What to expect

Blocking is cheaper than building. Between two Veteran NPCs, which never leave an immediate win open if they can help it, 23 of 24 matches reached the
turn limit (the other ended by repetition): 15 were decided on wells, 8 on reach, 1 was drawn. Between two Regular NPCs, which do not look at the
reply, 31 of 40 ended in an edge link. This is a balance property of the corrected rules, not a fault in the program. Measurements are in
[IMPLEMENTATION.md](IMPLEMENTATION.md).

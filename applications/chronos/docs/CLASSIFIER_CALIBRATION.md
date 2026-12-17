# What the plan classifier's `probe` category means

`heur.classify_plan` reads an opponent's revealed plan as one of the seven styles of play. It is how the opponent model learns a habit. This page says what the
`probe` reading is, how its threshold was chosen, and what it does **not** show.

## What `probe` means

`probe` is the **unexplained** category. For each of the six other styles the classifier builds that style's own noise-free plan for the same position and the same
number of moves, and counts how many of the observed moves it reproduces (the same piece to the same tile counts fully; the same piece, or the same tile, a quarter
each). If the best style accounts for less than `PROBE_FIT = 0.30` of the observed moves, or the plan is empty, the plan is read as `probe`.

So `probe` means "none of the known styles explains this plan". It does **not** mean the opponent meant to probe, feint or test anything. Intent is not observable from
one plan, and the classifier makes no claim about it. The opponent model treats the count of `probe` readings as a habit of unexplained play, nothing more.

## How the threshold behaves

`python -m applications.chronos.calibrate_classifier --seed S --games N` reproduces the numbers below. The positions are real turns of games between the scripted
NPCs on the 9 × 9 board; for every position and side it builds plans of three kinds and reads each back.

| Plans | Seed 11 (178 positions) | Seed 23 (156 positions) |
| --- | --- | --- |
| built by the six non-probe styles, with their own play noise: read as `probe` | 0.8% | 1.1% |
| uniformly random legal plans: read as `probe` | 57.3% | 57.0% |
| built by the `probe` style: read as `probe` | 6.7% | 8.3% |
| built by the six non-probe styles: label equals the style that built it | 41.7% | 41.9% |

Seed 11 was used while choosing the threshold, seed 23 afterwards as a check; the two agree. Both runs used 12 games.

What the numbers support:

* A plan that one of the six styles built is almost never called unexplained (about 1%), so the threshold does not discard ordinary, noisy, style-shaped play.
* More than half of random plans are called unexplained. Random plans are not "probing" either; they are simply not shaped like any style.

What they do not support, and what is not claimed:

* **Intent is not assessed.** Nothing here measures what a person or an NPC meant to do.
* **The `probe` style itself is mostly read as something else** (about 93% of its plans come back as another style), because its plans resemble those of the styles it
  borrows from. A reading of `probe` is therefore a weak signal of the `probe` style as well.
* **Style labels are only partly recoverable.** Only about 42% of style-built plans are read as the style that built them. Several styles prescribe the same moves in
  many positions (an opening advance looks the same under core rush, hunt and trade), and the classifier deliberately does not separate those.
* The plans are synthetic and the positions come from scripted NPCs on one board size. No real person's plans were used, so none of this says how well the classifier reads
  people.
* Changing the styles, their weights or `PROBE_FIT` changes these numbers; rerun the script.

"""Measure how the plan classifier's ``probe`` category behaves on synthetic plans (docs/CLASSIFIER_CALIBRATION.md).

    python -m applications.chronos.calibrate_classifier --seed 11 --games 12

The positions are real ones: turns of games between the scripted NPCs on the 9 x 9 board. For every position and side three kinds of plan are built and read back by
``heur.classify_plan``:

* ``styles``  - plans built by each of the six non-probe styles with their own play noise;
* ``random``  - uniformly random legal plans (``heur.random_plan``);
* ``probe``   - plans built by the ``probe`` style.

It reports the share of each kind read as ``probe`` (unexplained: the best style's noise-free reference plan explains less than ``PROBE_FIT`` of its moves) and, for
the style-built plans, how often the label equals the style that built the plan. This is a property of the classifier on *synthetic* plans. It says nothing about
what real opponents intend, and several styles prescribe the same moves in many positions, so label recovery is far from perfect by construction.
"""
from __future__ import annotations

import argparse
import json
import random
from typing import Any

from . import rules as R
from .heur import Ctx, PROBE_FIT, STYLES, build_plan, classify_plan, random_plan
from .match import Match, seats_for
from .npc import Npc


def positions(seed: int, games: int, max_turns: int = 12) -> list[tuple[R.State, int]]:
    out: list[tuple[R.State, int]] = []
    for g in range(games):
        m = Match(f"cal{g}", "player-npc", R.Rules(), seats_for("player-npc"))
        npcs = [Npc("veteran", seed * 1000 + g), Npc("regular", seed * 1000 + g + 500)]
        while not m.over and len(m.history) < max_turns:
            if m.phase == "choice":
                for s in (0, 1):
                    if m.needs_choice(s):
                        m.submit_choice(s, R.CONTINUE)
                continue
            for s in (0, 1):
                if len(m.state.alive(s)) >= 2:
                    out.append((m.state.copy() if hasattr(m.state, "copy") else m.state, s))
                m.submit_plan(s, npcs[s].plan(m.state, s))
            m.resolve()
    return out


def measure(seed: int, games: int) -> dict[str, Any]:
    rng = random.Random(seed)
    spots = positions(seed, games)
    counts = {"styles": [0, 0, 0], "random": [0, 0, 0], "probe": [0, 0, 0]}          # [plans, read as probe, label equals builder]
    for state, side in spots:
        ctx = Ctx(state, side)
        for style in STYLES:
            plan = build_plan(ctx, style, rng)
            if not plan:
                continue
            kind = "probe" if style == "probe" else "styles"
            label = classify_plan(state, side, plan)
            c = counts[kind]
            c[0] += 1
            c[1] += label == "probe"
            c[2] += label == style
        plan = random_plan(state, side, rng)
        if plan:
            label = classify_plan(state, side, plan)
            counts["random"][0] += 1
            counts["random"][1] += label == "probe"
    out: dict[str, Any] = {"seed": seed, "games": games, "positions": len(spots), "probeFit": PROBE_FIT}
    for kind, (n, probes, hits) in counts.items():
        out[kind] = {"plans": n, "readAsProbe": round(probes / n, 4) if n else None}
        if kind != "random":
            out[kind]["labelEqualsBuilder"] = round(hits / n, 4) if n else None
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--games", type=int, default=12)
    args = parser.parse_args(argv)
    print(json.dumps(measure(args.seed, args.games), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

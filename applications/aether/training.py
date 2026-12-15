"""Training and measuring the SLAI player without the page:

    python -m applications.aether.training evaluate --opponent regular --games 40     how strong it is now (nothing is changed)
    python -m applications.aether.training train --opponent mix --matches 60          let it play and learn; what it learns is what the application uses
    python -m applications.aether.training tune --evaluations 24                      tune the evaluation weights with SLAI's Optimization Agent

``evaluate`` works on a copy of the learned state. ``train`` writes to the application's data folder, so close Aether first. ``tune`` saves new weights only
when they also do better on matches that were not used to find them. Every number printed is a count of matches actually played.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from ..tools import slai
from ..tools.storage import atomic_write_json
from . import heur as H
from . import npc as NPC
from . import rules as R
from . import search as S
from . import weights as W
from .app import HERE, build_player, load_settings
from .bridge import HUB, SlaiBridge
from .match import seats_for
from .store import Store

OPPONENTS = NPC.LEVELS + ("self", "mix")


def seats(opponent: str, side: int) -> dict[int, dict[str, Any]]:
    if opponent == "self":
        return {1: {"kind": "slai"}, 2: {"kind": "slai"}}
    return seats_for("npc-slai", R.other(side), opponent)


def pairing(index: int, seed: int) -> tuple[int, int, int]:
    """(SLAI's side, who moves first, tile seed). Every four matches share the tiles and cover both sides and both openings, so luck is shared out."""
    return 1 + index % 2, 1 + index // 2 % 2, seed + index // 4


def play_match(brain: Any, match_id: str, table: dict[int, dict[str, Any]], first: int, tiles: int, learn: bool, max_think: Callable[[], None] | None = None) -> R.State:
    state = R.new_game(tiles, first)
    rng = random.Random(f"aether-train:{tiles}:{first}:{match_id}")
    while not state.winner:
        side, before, turn = state.active, state, state.turn
        if table[side]["kind"] == "slai":
            actions, _ = brain.decide_turn(match_id, state, table)
        else:
            actions = NPC.choose(R.public_view(state, rng), table[side]["level"], rng)
        done: list[tuple[str, int]] = []
        for action in actions:
            if state.winner or state.turn != turn or R.action_error(state, action):
                break
            state = R.apply(state, action, check=False)
            done.append(action)
        if not done:                                               # never loop on a plan that cannot be played
            state = R.apply(state, R.legal_actions(state)[0], check=False)
            done.append(R.legal_actions(before)[0])
        if state.winner or state.turn != turn:
            brain.observe(table, before, tuple(done))
    if learn:
        brain.finish(match_id, state, table)
    else:
        brain.abandon(match_id, table)
    return state


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def summary(results: list[tuple[int, int, str, int]]) -> dict[str, Any]:
    """``results``: (SLAI's side, winner, reason, turns)."""
    n = len(results)
    wins = sum(1 for side, winner, _, _ in results if winner == side)
    draws = sum(1 for _, winner, _, _ in results if winner == R.DRAW)
    reasons: dict[str, int] = {}
    for side, winner, reason, _ in results:
        key = f"{'drawn' if winner == R.DRAW else 'won' if winner == side else 'lost'} by {reason}"
        reasons[key] = reasons.get(key, 0) + 1
    score = (wins + 0.5 * draws) / n if n else 0.0
    low, high = wilson(wins + 0.5 * draws, n)
    return {"matches": n, "wins": wins, "draws": draws, "losses": n - wins - draws, "score": round(score, 3), "interval95": [round(low, 3), round(high, 3)],
            "averageTurns": round(sum(r[3] for r in results) / n, 1) if n else 0, "how": dict(sorted(reasons.items()))}


def detectable_difference(per_arm: int) -> str:
    """Ask the Experimentation Agent how large a difference a comparison of this many matches per side could have shown."""
    try:
        from src.agents.agent_factory import AgentFactory                                       # type: ignore
        HUB.register_factory("experimentation", lambda module: AgentFactory().create("experimentation", HUB.shared_memory()))
        agent = HUB.load("experimentation")
        if agent is None:
            return f"not available ({HUB.reason('experimentation')})"
        answer = agent.perform_task({"operation": "estimate_sample_size", "payload": {
            "design": "two_arm", "outcome": "binary", "alpha": 0.05, "alternative": "one_sided", "solve": "mde", "baseline_rate": 0.5, "n_per_arm": per_arm, "power": 0.8}})
        data = answer.get("data") or {}
        mde = data.get("minimum_detectable_effect")
        if not answer.get("ok") or mde is None:
            return f"the agent did not answer ({str(answer)[:200]})"
        return f"comparing two versions with {per_arm} matches each, only a win-rate difference of about {float(mde) * 100:.0f} points or more would show (80% power)"
    except Exception as exc:                                                                     # noqa: BLE001
        if "No risk difference is detectable" in str(exc):
            return f"{per_arm} matches per version are too few to show any difference between two versions (80% power)"
        return f"not available ({type(exc).__name__}: {exc})"


class Session:
    def __init__(self, args: argparse.Namespace, learning: str, data_dir: Path, opponent_learning: str) -> None:
        self.settings = load_settings(args.config, args.data_dir)
        self.data = data_dir
        self.store = Store(data_dir)
        self.bridge = SlaiBridge(enabled=(), data_dir=data_dir) if args.lite else SlaiBridge(data_dir=data_dir)
        self.bridge.start()
        if learning == "train":
            self.bridge.restore_signals(data_dir / "learning" / "learning_agent.pt")
        self.learner, self.brain, self.weights_source = build_player(self.settings, self.store, self.bridge, learning=learning, think=args.think, data_dir=data_dir,
                                                                     opponent_learning=opponent_learning, seed=args.seed)

    def close(self) -> None:
        try:
            self.learner.flush()
            self.bridge.close()
        finally:
            self.learner.close()
            self.store.close()


def run_matches(session: Session, opponent: str, count: int, seed: int, learn: bool, label: str) -> list[tuple[int, int, str, int]]:
    results: list[tuple[int, int, str, int]] = []
    mix = ("regular", "veteran", "self")
    started = time.time()
    for index in range(count):
        side, first, tiles = pairing(index, seed)
        against = mix[index % 3] if opponent == "mix" else opponent
        table = seats(against, side)
        state = play_match(session.brain, f"{label}-{seed}-{index}", table, first, tiles, learn)
        if against != "self":                                       # a match against itself says nothing about strength
            results.append((side, state.winner, state.reason, state.turn))
        outcome = "draw" if state.winner == R.DRAW else f"{'Red' if state.winner == R.RED else 'Blue'} wins"
        print(f"  {index + 1:3d}/{count}  SLAI {'both' if against == 'self' else 'Red' if side == 1 else 'Blue':4s} v. {against:8s} {outcome:9s} by {state.reason:10s} "
              f"in {state.turn:2d} turns   [{time.time() - started:.0f}s]", flush=True)
    return results


def evaluate(args: argparse.Namespace) -> int:
    settings = load_settings(args.config, args.data_dir)
    with tempfile.TemporaryDirectory(prefix="aether-eval-") as tmp:
        copy = Path(tmp)
        if (settings.data_dir / "learning").is_dir() and not args.fresh:
            shutil.copytree(settings.data_dir / "learning", copy / "learning")
        session = Session(args, args.learning, copy, "off")
        try:
            print(f"SLAI ({args.think}, learning {args.learning}, weights {session.weights_source}) v. NPC {args.opponent}, {args.games} matches:")
            results = run_matches(session, args.opponent, args.games, args.seed, False, "eval")
            report = {"opponent": args.opponent, "think": args.think, "learning": args.learning, **summary(results),
                      "stages": session.brain.last.get("stages"), "stats": session.brain.stats}
        finally:
            session.close()
    print(json.dumps(report, indent=1))
    print("Experimentation Agent:", detectable_difference(max(2, args.games)))
    return 0


def train(args: argparse.Namespace) -> int:
    settings = load_settings(args.config, args.data_dir)
    if not args.force and _in_use(settings.port):
        print(f"Something is listening on port {settings.port}: close Aether before training (or pass --force).", file=sys.stderr)
        return 2
    session = Session(args, "train", settings.data_dir, "persist")
    try:
        if not session.learner.active():
            print(f"The learner is not available: {session.learner.error}", file=sys.stderr)
            return 1
        print(f"Training in {settings.data_dir} against {args.opponent}, {args.matches} matches:")
        results = run_matches(session, args.opponent, args.matches, args.seed, True, "train")
        session.learner.flush()
        status = session.learner.status()
        print(json.dumps({"results": summary(results) if results else None, "pipeline": status.get("pipeline"), "head": status.get("head", {}).get("policyId"),
                          "trainingStep": status.get("head", {}).get("trainingStep")}, indent=1))
        ledger = settings.data_dir / "learning" / "audit.jsonl"
        if ledger.is_file():
            print("Audit ledger:", json.dumps(session.bridge.verify_audit(ledger))[:300])
        print("Whether it plays better is a separate question: measure with 'evaluate' on the same --seed before and after.")
    finally:
        session.close()
    return 0


# ---------------------------------------------------------------------------------------------------------------------------- tuning
GROUPS = {"path": (0, 1), "wells": (2, 3, 4, 5), "anchoring": (6, 7, 8), "building": (9, 10, 11)}


def scaled(multipliers: dict[str, float]) -> dict[str, tuple[float, ...]]:
    """The built-in styles with each group of features scaled; every style keeps its character."""
    table = {}
    for style, row in H.STYLE_WEIGHTS.items():
        values = list(row)
        for group, columns in GROUPS.items():
            for column in columns:
                values[column] = min(W.BOUND, values[column] * float(multipliers.get(group, 1.0)))
        table[style] = tuple(values)
    return table


def search_match(table: dict[str, tuple[float, ...]], opponent: str, side: int, first: int, tiles: int, endgame: float, per_style: int) -> float:
    """One match of the search player (no clock, so the same inputs give the same match) against an NPC: 1 won, 0.5 drawn, 0 lost."""
    state = R.new_game(tiles, first)
    rng = random.Random(f"aether-tune:{tiles}:{first}:{side}")
    while not state.winner:
        turn = state.turn
        view = R.public_view(state, rng)
        if state.active == side:
            found = S.search(view, budget_s=60.0, per_style=per_style, beam=6, weights={"balance": table["balance"]}, endgame=endgame)
            actions = (found.winning or found.by_style["balance"]).actions
        else:
            actions = NPC.choose(view, opponent, rng)
        for action in actions:
            if state.winner or state.turn != turn or R.action_error(state, action):
                break
            state = R.apply(state, action, check=False)
        if state.turn == turn and not state.winner:
            state = R.apply(state, R.legal_actions(state)[0], check=False)
    return 0.5 if state.winner == R.DRAW else 1.0 if state.winner == side else 0.0


def score_of(table: dict[str, tuple[float, ...]], opponent: str, games: int, seed: int, endgame: float, per_style: int) -> float:
    total = 0.0
    for index in range(games):
        side, first, tiles = pairing(index, seed)
        total += search_match(table, opponent, side, first, tiles, endgame, per_style)
    return total / games


def tune(args: argparse.Namespace) -> int:
    if args.opponent not in NPC.LEVELS:
        print("tune plays against one NPC level: rookie, regular or veteran.", file=sys.stderr)
        return 2
    settings = load_settings(args.config, args.data_dir)
    endgame = settings.slai["endgame"]
    from src.agents.agent_factory import AgentFactory                                           # type: ignore
    from src.agents.optimization.optimization_types import Objective, OptimizationProblem, ProblemClass, Variable, VariableDomain   # type: ignore
    HUB.register_factory("optimization", lambda module: AgentFactory().create("optimization", HUB.shared_memory()))
    agent = HUB.require("optimization")
    seen: dict[tuple[float, ...], float] = {}

    def loss(point: Any) -> float:
        multipliers = {g: round(float(point[g]), 4) for g in GROUPS}
        key = tuple(multipliers.values())
        if key not in seen:
            seen[key] = 1.0 - score_of(scaled(multipliers), args.opponent, args.games, args.seed, endgame, args.per_style)
            print(f"  {len(seen):3d}  {multipliers}  score {1 - seen[key]:.3f}", flush=True)
        return seen[key]

    problem = OptimizationProblem("aether-evaluation-weights", variables=tuple(Variable(g, VariableDomain.real(0.4, 2.5), initial=1.0) for g in GROUPS),
                                  objectives=(Objective("loss", "minimize", function=loss),), problem_class=ProblemClass.BLACK_BOX, deterministic=True)
    print(f"Optimization Agent: up to {args.evaluations} trials of {args.games} matches v. {args.opponent}.")
    result = agent.perform_task({"problem": problem, "solver": "black_box_derivative_free",
                                 "options": {"max_evaluations": args.evaluations, "method": "pattern_search", "seed": args.seed}})
    chosen = {g: float(v) for g, v in result["solution"]["decision_variables"].items()}
    table = scaled(chosen)
    holdout_seed = args.seed + 100_000                           # tiles the search for weights never saw
    print(f"Checking on {args.holdout} other matches ...")
    before = score_of(dict(H.STYLE_WEIGHTS), args.opponent, args.holdout, holdout_seed, endgame, args.per_style)
    after = score_of(table, args.opponent, args.holdout, holdout_seed, endgame, args.per_style)
    evidence = {"opponent": args.opponent, "trials": len(seen), "matchesPerTrial": args.games, "holdoutMatches": args.holdout, "builtInScore": round(before, 3),
                "tunedScore": round(after, 3), "multipliers": {g: round(v, 4) for g, v in chosen.items()}}
    print(json.dumps(evidence, indent=1))
    print("Experimentation Agent:", detectable_difference(max(2, args.holdout)))
    if after < before + args.margin:
        print(f"Not saved: the tuned weights did not beat the built-in ones by at least {args.margin:.2f} on unseen matches.")
        return 0
    path = W.path_of(settings.data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, W.document(table, evidence))
    print(f"Saved to {path}. Aether uses them from its next start; delete the file to go back to the built-in weights.")
    return 0


def _in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m applications.aether.training", description="Train, tune and measure the Aether SLAI player.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", help="Aether's data folder (default: the application's)")
    common.add_argument("--config", help="Aether configuration file")
    common.add_argument("--slai-root", help="the SLAI folder (default: the one this file is in)")
    common.add_argument("--seed", type=int, default=1, help="tiles and openings; the same seed repeats the same pairings")
    common.add_argument("--think", choices=("quick", "normal", "deep"), default="quick")
    common.add_argument("--lite", action="store_true", help="without the SLAI agents (search, tactics and learner only)")
    commands = parser.add_subparsers(dest="command", required=True)
    e = commands.add_parser("evaluate", parents=[common], help="measure the SLAI player against an NPC level")
    e.add_argument("--opponent", choices=NPC.LEVELS, default="regular")
    e.add_argument("--games", type=int, default=40)
    e.add_argument("--learning", choices=("evaluate", "off"), default="evaluate")
    e.add_argument("--fresh", action="store_true", help="ignore what has been learned (the untrained player)")
    t = commands.add_parser("train", parents=[common], help="play matches and learn from them")
    t.add_argument("--opponent", choices=OPPONENTS, default="mix")
    t.add_argument("--matches", type=int, default=60)
    t.add_argument("--force", action="store_true")
    u = commands.add_parser("tune", parents=[common], help="tune the evaluation weights with the Optimization Agent")
    u.add_argument("--opponent", choices=NPC.LEVELS, default="regular")
    u.add_argument("--evaluations", type=int, default=24)
    u.add_argument("--games", type=int, default=16, help="matches per trial")
    u.add_argument("--holdout", type=int, default=64, help="unseen matches the result is checked on")
    u.add_argument("--margin", type=float, default=0.05, help="how much better (score, 0-1) tuned weights must be to be saved")
    u.add_argument("--per-style", dest="per_style", type=int, default=8)
    args = parser.parse_args(argv)
    for name in ("games", "matches", "evaluations", "holdout"):
        if getattr(args, name, 1) < 1:
            parser.error(f"--{name} must be at least 1")
    root = slai.activate(slai.find_slai_root(args.slai_root))
    if root is None:
        print("The SLAI folder was not found. Run from inside it or pass --slai-root.", file=sys.stderr)
        return 1
    for name in ("data_dir", "config"):
        value = getattr(args, name)
        if value:
            setattr(args, name, str(Path(value).resolve()))
    os.chdir(root)                                                  # the SLAI agents open their files relative to it
    return {"evaluate": evaluate, "train": train, "tune": tune}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

"""The SLAI player's search: simulate each candidate plan against plans the opponent might play, and choose among them with a mixed strategy.

Chronos is a simultaneous-move game: a plan cannot be "the best reply" to a plan that is not known yet. The search therefore treats one turn as a matrix game.
Rows are *candidate plans* (built in every style of play, plus variations of the best ones); columns are *opponent plans sampled from what has been learned about
this opponent* (``opponent.OpponentModel``). Every cell is the real rules engine resolving the turn (``rules.resolve_turn``), valued by ``heur.evaluate``.

Two summaries of a row are mixed by how much the opponent is understood:
* the **expected value** against the model (exploiting what is known), and
* the **security level** of an approximate equilibrium mix (fictitious play against the worst column), which reduces exploitability against the tested columns.
With few observations the equilibrium part dominates (play safe and unpredictably); as the model proves itself the expected-value part takes over.
"""
from __future__ import annotations

import math
import random
import time
from itertools import permutations, product
from dataclasses import dataclass, field
from typing import Any, Sequence

from . import rules as R
from .heur import Ctx, STYLES, STYLE_MOVES, build_plan, evaluate, random_plan, score_move
from .opponent import OpponentModel
from .rules import Move, State

try:                                                            # numpy makes the equilibrium solve ten times faster; the search works without it
    import numpy as np
except Exception:                                               # noqa: BLE001
    np = None                                                   # type: ignore[assignment]


@dataclass
class Candidate:
    plan: list[Move]
    style: str
    key: tuple[Move, ...] = ()
    row: list[float] = field(default_factory=list)              # value against each opponent sample
    mean: float = 0.0
    worst: float = 0.0                                          # mean of the worst quarter of the columns
    risk: float = 0.0                                           # share of columns in which this side's Strategos falls
    win: float = 0.0                                            # share of columns in which this plan wins the game outright
    lose: float = 0.0
    score: float = 0.0                                          # what the final choice ranks by
    note: str = ""                                              # why this candidate carries a style it was not built in (an emergency tactic), else empty


@dataclass
class SearchResult:
    candidates: list[Candidate]
    samples: int
    sims: int
    ms: float
    mix: list[float]                                            # the equilibrium mix over ``candidates``
    security: float
    truncated: bool = False
    cache_hits: int = 0
    evaluations: int = 0
    exhaustive_opponent: bool = False
    security_upper: float | None = None                         # the dual bound of the restricted matrix game: no row mix can guarantee more than this against these columns
    gap: float | None = None                                    # ``security_upper - security``: how far the fictitious-play mix may be from the restricted game's value
    allowed: tuple[str, ...] = ()                               # the styles the caller supplied: every candidate's style is one of them
    stratified_columns: int = 0                                 # opponent columns built as one deterministic plan per style (coverage); the rest are sampled from the model
    lookahead_turns: int = 1


def simulate(state: State, side: int, plan: Sequence[Move], foe_plan: Sequence[Move], *, evaluation_cache: dict[tuple[Any, ...], float] | None = None,
             lookahead_turns: int = 1) -> tuple[float, bool, int]:
    """Resolve one turn of ``plan`` against ``foe_plan`` on a copy of ``state``. Returns (value for ``side``, own Strategos lost, +1 won / -1 lost / 0 undecided)."""
    st = state.copy()
    plans: list[Sequence[Move]] = [(), ()]
    plans[side], plans[1 - side] = plan, foe_plan
    res = R.resolve_turn(st, plans, log=False)
    end = res.outcome
    if end is not None and end.kind == "mutual":
        # both Strategoi fell: 'continue' dominates 'stop', so play on without them
        st.strategoi_gone = True
        res = R.resolve_turn(st, plans, start_slot=res.next_slot, log=False)
        end = res.outcome
        lost = True
    else:
        lost = not st.strategos_alive(side) and not state.strategoi_gone
    end = R.finish_turn_outcome(st, end, was_sudden_death=state.sudden_death)
    if end is not None and end.kind in ("win", "draw"):
        decided = 0 if end.winner is None else (1 if end.winner == side else -1)
        return evaluate(st, side, end), lost, decided
    key = (st.rules.fingerprint(), side, *st.key(), st.turn, st.strategoi_gone, st.sudden_death, lookahead_turns)
    value = evaluation_cache.get(key) if evaluation_cache is not None else None
    if value is None:
        value = evaluate(st, side)
        if lookahead_turns > 1:
            # Bounded deterministic simultaneous continuation. This is a heuristic horizon extension,
            # not MCTS or a best-response guarantee. Both sides see only the same revealed position.
            st.turn += 1
            continuations = [build_plan(Ctx(st, s), "core_hold" if st.core_points()[s] else "core_rush", random.Random(0), noise=0.0,
                                        moves=st.rules.moves_per_turn) for s in (0, 1)]
            future, _, _ = simulate(st, side, continuations[side], continuations[1-side], evaluation_cache=evaluation_cache, lookahead_turns=lookahead_turns-1)
            value = 0.5 * value + 0.5 * future
        if evaluation_cache is not None and len(evaluation_cache) < 4096:
            evaluation_cache[key] = value
    return value, lost, 0


def solve_mix_bounds(rows: list[list[float]], iters: int = 160) -> tuple[list[float], float, float]:
    """An approximate maximin mixed strategy for the row player of the matrix game ``rows`` (fictitious play: the column player plays a best response to the
    mix so far). Returns (mix over rows, lower bound = security level = worst column against the mix, upper bound = best row against the column player's
    empirical mix). The value of the restricted game lies between the two bounds; their difference is the primal-dual gap."""
    n, m = len(rows), len(rows[0]) if rows else 0
    if n == 0 or m == 0:
        return [], 0.0, 0.0
    if np is not None:
        a = np.asarray(rows, dtype=float)
        counts = np.zeros(n)
        col_counts = np.zeros(m)
        col_totals = np.zeros(m)
        row_totals = np.zeros(n)
        i = int(np.argmax(a.mean(axis=1)))
        for _ in range(iters):
            counts[i] += 1
            col_totals += a[i]
            j = int(np.argmin(col_totals))
            col_counts[j] += 1
            row_totals += a[:, j]
            i = int(np.argmax(row_totals))
        mix = counts / counts.sum()
        y = col_counts / col_counts.sum()
        return mix.tolist(), float((mix @ a).min()), float((a @ y).max())
    counts_l = [0.0] * n
    col_c = [0.0] * m
    col_t = [0.0] * m
    row_t = [0.0] * n
    i = max(range(n), key=lambda r: sum(rows[r]))
    for _ in range(iters):
        counts_l[i] += 1
        for j in range(m):
            col_t[j] += rows[i][j]
        j = min(range(m), key=col_t.__getitem__)
        col_c[j] += 1
        for r in range(n):
            row_t[r] += rows[r][j]
        i = max(range(n), key=row_t.__getitem__)
    total = sum(counts_l)
    mix_l = [c / total for c in counts_l]
    y_l = [c / sum(col_c) for c in col_c]
    return (mix_l, min(sum(mix_l[r] * rows[r][j] for r in range(n)) for j in range(m)),
            max(sum(rows[r][j] * y_l[j] for j in range(m)) for r in range(n)))


def solve_mix(rows: list[list[float]], iters: int = 160) -> tuple[list[float], float]:
    """(mix over rows, security level): see ``solve_mix_bounds``."""
    mix, lower, _ = solve_mix_bounds(rows, iters)
    return mix, lower


def _allowed_label(label: str, styles: Sequence[str]) -> tuple[str, str]:
    """The style a candidate may carry. ``label`` is the style it was built in; when the caller did not allow that style the candidate keeps the first allowed
    style and a note says what it really is (an emergency tactic stays available without escaping the supplied set)."""
    if label in styles:
        return label, ""
    return styles[0], f"built as {label}"


def with_cavalry(ctx: Ctx, plan: list[Move], style: str) -> list[Move]:
    """``plan`` with one more (or, when the plan is as long as it may be, a weaker move replaced by) move of the side's best-placed Cavalry; ``[]`` when there is none
    to add. The result is a legal plan whenever ``plan`` is."""
    state = ctx.state
    planned = {p for p, _ in plan}
    targets = {d for _, d in plan}
    best: tuple[float, int, int] | None = None
    for p in ctx.alive:
        if state.kinds[p] != R.CAVALRY or p in planned:
            continue
        for d in ctx.dests[p]:
            if d not in targets:
                value = score_move(ctx, style, p, d)
                if best is None or value > best[0]:
                    best = (value, p, d)
    if best is None:
        return []
    _, piece, dst = best
    _, high = R.required_moves(state, ctx.side)
    if len(plan) < high:
        return [*plan, (piece, dst)]
    weakest = min((i for i, (p, _) in enumerate(plan) if state.kinds[p] != R.STRATEGOS), key=lambda i: score_move(ctx, style, plan[i][0], plan[i][1]), default=None)
    if weakest is None:
        return []
    return [*plan[:weakest], (piece, dst), *plan[weakest + 1:]]


def make_candidates(ctx: Ctx, styles: Sequence[str], per_style: int, rng: random.Random) -> list[Candidate]:
    """Candidate plans, every one carrying a style from ``styles``. Emergency tactics (an immediate win, a forced first move) are built in their natural style and
    relabelled with ``Candidate.note`` when that style is not allowed; the quiet ``probe`` option exists only when ``probe`` is allowed."""
    if not styles:
        raise ValueError("make_candidates needs at least one allowed style")
    styles = [s for s in STYLES if s in styles] or list(styles)
    seen: set[tuple[Move, ...]] = set()
    out: list[Candidate] = []

    def add(plan: list[Move], style: str, *, tactic: bool = False) -> None:
        key = tuple(plan)
        if plan and key not in seen:
            seen.add(key)
            label, note = _allowed_label(style, styles) if tactic else (style, "")
            out.append(Candidate(plan, label, key, note=note))

    # Give every feasible style a deterministic candidate before spending budget on noisy variants.
    for k in range(1 if ctx.rules.tactical_delays else max(1, per_style)):
        for style in styles:
            add(build_plan(ctx, style, rng, noise=0.0) if k == 0 else
                build_plan(ctx, style, rng, moves=STYLE_MOVES[style] + rng.choice((-1, 0, 0, 1))), style)
    if ctx.rules.tactical_delays and ctx.rules.max_delays:
        low, _ = R.required_moves(ctx.state, ctx.side)
        filler = build_plan(ctx, styles[0], rng, noise=0.0)
        tactical = []
        for piece in ctx.alive:
            for dst, path in R.reach(ctx.size, ctx.state.kinds[piece], ctx.state.pos[piece]):
                cap, cell = ctx.state.cap, ctx.state.cell
                blockers = [cell[t] for t in path if cell[t] >= 0 and cell[t] // cap != ctx.side]
                target = cell[dst]
                if blockers or (target >= 0 and target // cap != ctx.side):
                    priority = (int(any(ctx.state.kinds[b] == R.STRATEGOS for b in blockers)) + int(target >= 0 and ctx.state.kinds[target] == R.STRATEGOS),
                                R.modifier(ctx.rules, dst))
                    tactical.append((priority, piece, dst))
        for _, piece, dst in sorted(tactical, reverse=True)[:8]:
            plain = [(piece, dst)] + [mv for mv in filler if mv[0] != piece][:max(0, low-1)]
            add(plain, "hunt", tactic=True)
            for delayed in R.delay_variants(ctx.state, ctx.side, plain):
                add(delayed, "hunt", tactic=True)
    # Bounded temporal expansion: one deterministic base per style, one shorter base when a full
    # movement plan leaves no delay slot, and every eligible single-delay insertion. Never enumerate
    # all piece permutations or destination products in ordinary positions.
    for style in styles:
        if ctx.rules.moves_per_turn == 6:
            add(build_plan(ctx, style, rng, noise=0.0, moves=ctx.rules.moves_per_turn), style)
        if ctx.rules.tactical_delays and ctx.rules.max_delays:
            base_temporal = build_plan(ctx, style, rng, noise=0.0, moves=ctx.rules.moves_per_turn - 1)
            add(base_temporal, style)
            for temporal in R.delay_variants(ctx.state, ctx.side, base_temporal):
                add(temporal, style)
    # Put possible immediate scoring wins and Strategos strikes first, then let the exact
    # simultaneous simulations reject plans that only work against an idle opponent.
    base = build_plan(ctx, "core_rush", rng, noise=0.0)
    for piece in ctx.alive:
        for dst in ctx.dests[piece]:
            if not R.in_core(ctx.rules, dst) and ctx.state.cell[dst] < 0:
                continue
            after = ctx.state.copy()
            moves: list[Move | None] = [None, None]
            moves[ctx.side] = (piece, dst)
            R.resolve_slot(after, moves)
            end = R.check_end(after)
            if end is not None and end.kind == "win" and end.winner == ctx.side:
                # With five or more pieces a single move is legal, and wins earlier than an
                # otherwise impressive five-slot sequence. Below five, all pieces still move.
                tail = [mv for mv in base if mv[0] != piece] if len(ctx.alive) < ctx.rules.moves_per_turn else []
                add([(piece, dst)] + tail, "hunt" if end.reason == "strategos" else "core_rush", tactic=True)
    # In low-material positions every piece must move. Enumerating its first move keeps decisive
    # one-slot scoring/escape opportunities out of the noise lottery, without expanding whole plans.
    if len(ctx.alive) < ctx.rules.moves_per_turn:
        for piece in ctx.alive:
            for dst in ctx.dests[piece]:
                add([(piece, dst)] + [mv for mv in base if mv[0] != piece], "core_rush", tactic=True)
    # The Cavalry scores nothing on the core, so the style heuristics seldom rank its moves first. They still block, contest and strike, so every style also gets a
    # variant that spends one slot on the Cavalry's best move: the search then judges it by the exact simulation, not by the style's taste.
    for style in styles:
        add(with_cavalry(ctx, build_plan(ctx, style, rng, noise=0.0), style), style)
    if "probe" in styles:
        add(random_plan(ctx.state, ctx.side, rng, 1), "probe")                      # a quiet option on the table whenever the caller allows probing
    for _ in range(1, max(1, per_style)) if ctx.rules.tactical_delays else ():
        for style in styles:
            add(build_plan(ctx, style, rng, moves=STYLE_MOVES[style] + rng.choice((-1, 0, 0, 1))), style)
    return out


def reorder_variants(c: Candidate, rng: random.Random, n: int) -> list[Candidate]:
    """The same moves in other slot orders (the order decides which clashes and which blocks happen)."""
    out = []
    for _ in range(n):
        plan = c.plan[:]
        rng.shuffle(plan)
        if plan and plan[-1] != R.DELAY and tuple(plan) != c.key:
            out.append(Candidate(plan, c.style, tuple(plan), note=c.note))
    return out


def small_plan_space(state: State, side: int, limit: int = 64) -> list[list[Move]] | None:
    """All legal plans only when the complete space is small. Never treat a partial list as exhaustive."""
    pieces = state.alive(side)
    low, high = R.required_moves(state, side)
    if not pieces or low != high or len(pieces) > 2 or len(pieces) != high:
        return None
    options = [R.legal_destinations(state, p) for p in pieces]
    count = R.plan_complexity(state, side)["legalPlans"]
    if count > limit:
        return None
    plain = [list(order) for destinations in product(*options) for order in permutations(zip(pieces, destinations))]
    return [candidate for plan in plain for candidate in [plan, *R.delay_variants(state, side, plan)]]


def run_search(state: State, side: int, model: OpponentModel, styles: Sequence[str], rng: random.Random, *, per_style: int = 4, samples: int = 20,
               time_limit_s: float = 1.2, reorder_top: int = 3, lookahead_turns: int = 1, candidate_limit: int = 48) -> SearchResult:
    if type(lookahead_turns) is not int or lookahead_turns not in (1, 2):
        raise ValueError("lookahead_turns is 1 or 2")
    if type(candidate_limit) is not int or candidate_limit < 1:
        raise ValueError("candidate_limit is a positive integer")
    if not styles:
        raise ValueError("run_search needs at least one allowed style")
    allowed = tuple(s for s in STYLES if s in styles)
    if not allowed:
        raise ValueError(f"unknown styles {list(styles)!r}")
    styles = allowed
    t0 = time.perf_counter()
    deadline = t0 + time_limit_s
    ctx, foe_ctx = Ctx(state, side), Ctx(state, 1 - side)
    samples = max(1, samples)
    # A stratified part of the budget covers adversarial styles even when a model is overconfident.
    coverage = min(len(STYLES), max(1, samples // 3))
    ranked = sorted(STYLES, key=lambda s: model.distribution()[s], reverse=True)
    cols = [build_plan(foe_ctx, s, rng, noise=0.0, moves=state.rules.moves_per_turn) for s in ranked[:coverage]]
    cols += [model.sample_plan(state, 1 - side, rng, foe_ctx) for _ in range(samples - coverage)]
    complete = small_plan_space(state, 1 - side)
    if complete is not None:
        cols = complete
    elif state.rules.tactical_delays:
        # Reserve a portion of the existing column budget for temporal counterplans.
        temporal_cols = [p for base in cols[:coverage] for p in R.delay_variants(state, 1 - side, base)]
        if not temporal_cols:
            base = build_plan(foe_ctx, ranked[0], rng, noise=0.0, moves=state.rules.moves_per_turn - 1)
            temporal_cols = R.delay_variants(state, 1 - side, base)
        reserve = min(len(temporal_cols), max(1, samples // 3), max(0, len(cols) - coverage))
        if reserve:
            cols[-reserve:] = temporal_cols[:reserve]
    cols = [c for c in cols if c] or [random_plan(state, 1 - side, rng)]
    # Keep every deterministic style before expansion; larger slot budgets receive a bounded
    # proportional candidate allowance. This caps the matrix independently of the raw plan count.
    cands = make_candidates(ctx, styles, per_style, rng)[:min(candidate_limit, max(len(styles), 8 * state.rules.moves_per_turn))]
    sims, truncated = 0, False
    pair_cache: dict[tuple[tuple[Move, ...], tuple[Move, ...]], tuple[float, bool, int]] = {}
    evaluation_cache: dict[tuple[Any, ...], float] = {}
    cache_hits = 0

    def evaluate_all(batch: list[Candidate]) -> None:
        nonlocal sims, truncated, cache_hits
        for c in batch:
            if time.perf_counter() > deadline:
                truncated = True
                break
            row, lost, wins, losses = [], 0, 0, 0
            for fp in cols:
                key = c.key, tuple(fp)
                cached = pair_cache.get(key)
                if cached is None:
                    cached = simulate(state, side, c.plan, fp, evaluation_cache=evaluation_cache, lookahead_turns=lookahead_turns)
                    if len(pair_cache) < 4096:
                        pair_cache[key] = cached
                    sims += 1
                else:
                    cache_hits += 1
                v, l, d = cached
                row.append(v)
                lost += 1 if l else 0
                wins += 1 if d > 0 else 0
                losses += 1 if d < 0 else 0
            n = len(row)
            lowest = sorted(row)[:max(1, int(math.ceil(n * 0.25)))]
            c.row, c.mean, c.worst = row, sum(row) / n, sum(lowest) / len(lowest)
            c.risk, c.win, c.lose = lost / n, wins / n, losses / n

    evaluate_all(cands)
    done = [c for c in cands if c.row]
    done.sort(key=lambda c: c.mean, reverse=True)
    extra: list[Candidate] = []
    known = {c.key for c in done}
    for c in done[:reorder_top]:
        for v in reorder_variants(c, rng, 2):
            if v.key not in known:
                known.add(v.key)
                extra.append(v)
    evaluate_all(extra)
    done = [c for c in done + extra if c.row]
    if not done:                                                                    # out of time before one candidate was valued: a plain plan is still a plan
        style = "core_hold" if "core_hold" in allowed else allowed[0]                 # a legal fallback from the feasible styles, never one outside them
        plan = build_plan(ctx, style, rng, noise=0.0)
        done = [Candidate(plan, style, tuple(plan), [0.0], 0.0, 0.0, note="no candidate was valued before the time limit")]
    upper: float | None = None
    if len(done[0].row) == len(cols) and len(done) > 1:
        mix, security, upper = solve_mix_bounds([c.row for c in done])
    else:
        mix, security = [1.0] * len(done), done[0].worst
    return SearchResult(done, len(cols), sims, (time.perf_counter() - t0) * 1000.0, mix, security, truncated, cache_hits, len(evaluation_cache), complete is not None,
                        security_upper=upper, gap=None if upper is None else max(0.0, upper - security), allowed=allowed,
                        stratified_columns=0 if complete is not None else coverage, lookahead_turns=lookahead_turns)


def choose(result: SearchResult, rng: random.Random, *, confidence: float, chosen_style: str | None, style_bonus: float, temperature: float = 0.06,
           override_margin: float = 0.12) -> tuple[Candidate, dict[str, Any]]:
    """The final plan: a draw from ``(1-λ)·softmax(value) + λ·equilibrium mix`` where λ falls as the opponent model gains confidence. Plans in the style the
    learner chose get a bonus, unless that would mean playing one worse than the best by more than ``override_margin`` (then the best style plays: the guardrail).

    The softmax runs over the *eligible* candidates only, with the largest eligible score subtracted, so the best eligible plan always has weight 1 and the
    normalisation cannot underflow however small the temperature. A candidate whose values are not finite is never eligible; when nothing finite remains, or the
    distribution is degenerate, the choice is the best finite candidate (``info['degenerate']``)."""
    cands = result.candidates
    if not cands:
        raise ValueError("choose needs at least one candidate")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(float(temperature)) or temperature <= 0.0:
        raise ValueError(f"temperature must be a positive finite number, got {temperature!r}")
    if len(result.mix) != len(cands):
        raise ValueError("the equilibrium mix does not match the candidates")
    finite = [i for i, c in enumerate(cands) if math.isfinite(c.mean) and math.isfinite(c.worst)]
    if not finite:
        return cands[0], {"lambda": 0.0, "probability": 1.0, "overridden": False, "bestValue": 0.0, "degenerate": True, "worstCase": None}
    sampled_wins = [i for i in finite if cands[i].win == 1.0]
    sampled_safe = [i for i in finite if cands[i].lose == 0.0]
    eligible = set(sampled_wins or sampled_safe or finite)
    # An empty slot has an opportunity cost. Keep a delay only when the simultaneous simulations
    # improve its corresponding movement-only plan (or the best available movement-only fallback).
    plain = [i for i in finite if R.DELAY not in cands[i].plan]
    for i in list(eligible):
        c = cands[i]
        if R.DELAY not in c.plan or not plain:
            continue
        parent = next((j for j in plain if cands[j].plan == R.movement_orders(c.plan)), max(plain, key=lambda j: cands[j].mean))
        b = cands[parent]
        if 0.75 * c.mean + 0.25 * c.worst <= 0.75 * b.mean + 0.25 * b.worst + 0.002:
            eligible.discard(i)
    if not eligible:
        eligible = set(plain or finite)
    lam = min(0.8, max(0.15, 0.7 * (1.0 - confidence) + 0.15))
    best_value = max(cands[i].mean for i in finite)
    overridden = False
    bonus_ok = True
    if chosen_style is not None:
        in_style = [c for c in cands if c.style == chosen_style and math.isfinite(c.mean)]
        if not in_style or max(c.mean for c in in_style) < best_value - override_margin:
            bonus_ok = False
            overridden = True
    for i in finite:
        c = cands[i]
        c.score = 0.75 * c.mean + 0.25 * c.worst + (style_bonus if bonus_ok and c.style == chosen_style else 0.0)
    top = max(cands[i].score for i in eligible)                                   # the largest *eligible* score: ineligible plans must not set the scale
    exp = [math.exp(max(-745.0, (cands[i].score - top) / temperature)) if i in eligible else 0.0 for i in range(len(cands))]
    z = sum(exp)
    mix_ok = all(math.isfinite(m) and m >= 0.0 for m in result.mix)
    p = [(1.0 - lam) * e / z + (lam * m if (i in eligible and mix_ok) else 0.0) for i, (e, m) in enumerate(zip(exp, result.mix))] if z > 0.0 else []
    total = sum(p)
    degenerate = not p or not math.isfinite(total) or total <= 0.0
    if degenerate:
        pick = max(eligible, key=lambda i: cands[i].score)
        p = [1.0 if i == pick else 0.0 for i in range(len(cands))]
    else:
        p = [x / total for x in p]
        pick = rng.choices(range(len(cands)), p)[0]
    rows = [c.row for c in cands]
    worst = (min(sum(p[i] * rows[i][j] for i in range(len(cands))) for j in range(len(rows[0])))
             if rows[0] and all(len(r) == len(rows[0]) for r in rows) else None)
    return cands[pick], {"lambda": round(lam, 3), "probability": round(p[pick], 4), "overridden": overridden, "bestValue": round(best_value, 4),
                         "degenerate": degenerate, "worstCase": None if worst is None else round(worst, 4)}

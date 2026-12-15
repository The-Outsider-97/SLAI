"""Two-ply search over whole turns: every way to use the actions left now, then the opponent's strongest answer.

The search never looks at tiles a player may not see (:func:`rules.public_view` is applied by the caller) and is *anytime*: candidates are answered
in order of promise until the deadline, and only answered ones can be chosen.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Iterable

from . import heur as H
from . import rules as R

Actions = tuple[tuple[str, int], ...]


@dataclass
class Candidate:
    actions: Actions
    state: R.State
    feats: tuple[float, ...] = ()
    reply_feats: tuple[float, ...] | None = None          # features (from our side) after the opponent's best answer
    reply: Actions = ()
    loses: bool = False                                   # the opponent can win on the spot after this turn
    terminal: float | None = None                         # value when the turn ends the match
    bonus: float = 0.0                                    # endgame standing after this turn, in evaluation points
    reply_bonus: float = 0.0                              # the same after the opponent's answer

    def score(self, weights: tuple[float, ...], depth_weight: float = 0.65) -> float:
        if self.terminal is not None:
            return self.terminal
        static = H.value(self.feats, weights) + self.bonus
        if self.loses:
            return -H.WIN + 100.0 + static                # still ordered, so the least bad is chosen when every turn loses
        if self.reply_feats is None:
            return static - 0.35                          # not answered: slightly discounted against those that were
        return (1 - depth_weight) * static + depth_weight * (H.value(self.reply_feats, weights) + self.reply_bonus)


@dataclass
class SearchResult:
    player: int
    candidates: list[Candidate]                           # shortlist, answered
    by_style: dict[str, Candidate]
    turns: int = 0                                        # turns enumerated
    answered: int = 0
    ms: float = 0.0
    winning: Candidate | None = None
    safe: int = 0                                         # shortlisted turns after which the opponent cannot win at once
    notes: list[str] = field(default_factory=list)


def enumerate_turns(state: R.State) -> list[Candidate]:
    """One candidate per distinct resulting position (different action orders often meet)."""
    player = state.active
    seen: dict[tuple, Candidate] = {}
    for actions, after in R.turns_of(state):
        key = (after.board, after.pos, after.winner, after.shifts_now, after.shifts_prev if after.active == player else ())
        if key in seen:
            continue
        cand = Candidate(actions, after)
        if after.winner:
            cand.terminal = H.outcome_value(after, player)
        seen[key] = cand
    return list(seen.values())


def has_winning_turn(state: R.State) -> Actions | None:
    """The actions with which the side to move can win this turn, or ``None``. Exact: every turn is tried."""
    mover = state.active
    for actions, after in R.turns_of(state):
        if after.winner == mover and after.reason in ("path", "wells"):
            return actions
    return None


def best_reply(state: R.State, weights: tuple[float, ...], beam: int, deadline: float) -> tuple[Actions, R.State]:
    """The side to move's strongest turn under ``weights``: every first action, the best ``beam`` of them extended by every second action."""
    mover, turn = state.active, state.turn
    firsts: list[tuple[float, tuple[str, int], R.State, bool]] = []
    for action in R.legal_actions(state):
        mid = R.apply(state, action, check=False)
        over = bool(mid.winner) or mid.active != mover or mid.turn != turn
        score = H.evaluate(mid, mover, weights)
        if mid.winner == mover:
            return (action,), mid
        firsts.append((score, action, mid, over))
    firsts.sort(key=lambda row: row[0], reverse=True)
    best: tuple[float, Actions, R.State] | None = None
    for index, (score, action, mid, over) in enumerate(firsts):
        if over:
            if best is None or score > best[0]:
                best = (score, (action,), mid)
            continue
        if index >= beam or (best is not None and time.perf_counter() > deadline):
            break
        for second in R.legal_actions(mid):
            after = R.apply(mid, second, check=False)
            value = H.evaluate(after, mover, weights)
            if best is None or value > best[0]:
                best = (value, (action, second), after)
    assert best is not None, "a side to move always has a legal action"
    return best[1], best[2]


def shortlist(candidates: list[Candidate], styles: Iterable[str], per_style: int) -> list[Candidate]:
    chosen: dict[int, Candidate] = {}
    ranked = {s: sorted(candidates, key=lambda c: c.score(H.STYLE_WEIGHTS[s]), reverse=True) for s in styles}
    for rank in range(per_style):                          # interleaved, so the deadline cuts every style equally
        for rows in ranked.values():
            if rank < len(rows):
                chosen.setdefault(id(rows[rank]), rows[rank])
    return list(chosen.values())


def search(state: R.State, *, budget_s: float = 1.0, per_style: int = 6, beam: int = 10, weights: dict[str, tuple[float, ...]] | None = None,
           reply_weights: tuple[float, ...] | None = None, endgame: float = 0.0) -> SearchResult:
    """``weights`` replaces the style weights (training); ``reply_weights`` is how the opponent is expected to judge its answers; ``endgame`` is the weight,
    in evaluation points, of who the board would be given to at the turn limit (0 = ignore it)."""
    started = time.perf_counter()
    player = state.active
    table = weights or H.STYLE_WEIGHTS
    foe_weights = reply_weights or table["balance"]
    candidates = enumerate_turns(state)
    result = SearchResult(player, [], {}, turns=len(candidates))
    wins = [c for c in candidates if c.terminal is not None and c.state.winner == player]
    if wins:
        best = min(wins, key=lambda c: len(c.actions))
        result.winning, result.candidates, result.by_style = best, [best], {s: best for s in table}
        result.safe, result.ms = 1, (time.perf_counter() - started) * 1000
        return result
    for cand in candidates:
        if cand.terminal is None:
            cand.feats = H.features(cand.state, player)
            cand.bonus = endgame * H.standing(cand.state, player) if endgame else 0.0
    chosen = shortlist(candidates, table, per_style)
    deadline = started + budget_s
    extra = [c for c in sorted(candidates, key=lambda c: c.score(table["balance"]), reverse=True) if all(c is not x for x in chosen)]

    def answer(cand: Candidate) -> None:
        if cand.terminal is not None:
            return
        after = cand.state
        if after.active == player:                          # the turn is not over (should not happen: turns are complete)
            return
        if has_winning_turn(after) is not None:
            cand.loses = True
            return
        # The reply is always searched to the same width: a hurried answer would flatter whichever candidate happened to be examined last.
        reply, replied = best_reply(after, foe_weights, beam, math.inf)
        cand.reply = reply
        cand.reply_feats = H.features(replied, player)
        if endgame:
            cand.reply_bonus = H.outcome_value(replied, player) if replied.winner else endgame * H.standing(replied, player)
        result.answered += 1

    for index, cand in enumerate(chosen):
        if index >= 3 and time.perf_counter() > deadline:
            result.notes.append(f"time ran out after {index} of {len(chosen)} candidates")
            break
        answer(cand)
    # Never settle for a losing turn while an unexamined one might hold: keep looking, past the deadline if need be (bounded).
    if all(c.loses for c in chosen if c.terminal is None) and not any(c.terminal is not None and c.terminal >= 0 for c in chosen):
        hard_stop = max(deadline, time.perf_counter()) + max(1.0, budget_s)
        for cand in extra:
            if time.perf_counter() > hard_stop:
                break
            answer(cand)
            chosen.append(cand)
            if not cand.loses:
                result.notes.append("found a defence outside the first shortlist")
                break
    # Only turns whose answer has been looked at are choosable. An unanswered turn's static value leaves out what the opponent does next, so beside answered
    # ones it would look better than it is, and the player would choose exactly the turns it had not examined.
    examined = [c for c in chosen if c.terminal is not None or c.loses or c.reply_feats is not None] or chosen
    result.candidates = examined
    result.safe = sum(1 for c in examined if not c.loses and (c.terminal is None or c.terminal >= 0))
    result.by_style = {s: max(examined, key=lambda c: c.score(w)) for s, w in table.items()}
    result.ms = (time.perf_counter() - started) * 1000
    return result

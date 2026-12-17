"""The SLAI player: one decision pipeline that uses everything the SLAI integration offers, and says honestly which part of it ran.

For one turn (``SlaiBrain.decide_turn``), in order:

1. **Situation**    the public position, as facts and as tags (``heur.situation``, ``heur.tags``).
2. **Knowledge**    the tactics whose conditions hold, from the governed knowledge repository (``knowledge.TacticStore``); each biases some styles.
3. **Reasoning**    the Reasoning Agent draws conclusions from the facts (``infer.INFERENCES``); each biases some styles.
4. **Planning**     the HTN decomposes every style; a style with no feasible decomposition is masked out.
5. **Opponent**     what this opponent has done, now and in earlier matches (``opponent.OpponentModel``), as the weights it is expected to judge by.
6. **Search**       every turn that can be made, the best ones of each style answered with the opponent's strongest reply (``search``).
7. **Simulation**   Monte Carlo playouts of the candidate turns by the Simulation Agent (``playout``).
8. **Learner**      SLAI's external learner picks the style to commit to, on top of the prior built from 2, 3, 6 and 7 (``learner``).
9. **Guardrails**   a winning turn is always taken, a turn that hands the opponent the match never is while another exists, and a choice far worse than the
                    best found is replaced; a turn that is still risky gets a second opinion from the Collaborative Agent.

Nothing here looks at tiles a player may not see: everything runs on ``rules.public_view``.

After any turn (``observe``) every SLAI seat reads what the opponent did; after the match (``finish``) the learner is paid the result, the opponent models are
saved, the Learning Agent gets an outcome signal and the Provenance Agent an audit record.
"""
from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import heur as H
from . import infer as I
from . import playout as P
from . import rules as R
from . import search as S
from .bridge import RISK_FLOOR, SlaiBridge, facts_of
from .knowledge import KnowledgeStoreError, TacticStore
from .learner import AetherLearner, feature_vector
from .opponent import InvalidModel, OpponentModel

PRIOR_SCALE = 3.0                  # how much of the search's own judgement (in [-1, 0]) enters the prior
TACTIC_SCALE = 1.2
REASON_SCALE = 1.0
PLAYOUT_SCALE = 2.0
VALUE_SPAN = 4.0                   # evaluation points that count as "much worse"
OPPONENT_LEARNING = ("persist", "session", "off")
# think level -> (milliseconds, playouts per candidate turn)
THINK = {"quick": (500, 0), "normal": (1200, 5), "deep": (3000, 14)}


@dataclass
class BrainConfig:
    opponent_learning: str = "persist"       # "persist": models learn and are saved; "session": they learn in memory only; "off": frozen
    think_ms: int = 1200
    playouts: int = 5                        # per candidate turn; 0 = no simulation
    horizon: int = P.HORIZON
    per_style: int = 6
    beam: int = 8
    override_margin: float = 5.0             # evaluation points a chosen turn may be worse than the best one found
    endgame: float = 6.0                     # weight of who the board would be given to at the turn limit, as it approaches
    playout_margin: float = 0.55             # playout value a chosen turn may be worse than the best one played out
    plan_budget_s: float = 0.6
    reason_budget_s: float = 0.6
    risk_budget_s: float = 0.4
    explore_playout_seed: bool = True


class ModelBook:
    """The opponent models, kept per kind of opponent and saved after every change through ``save``.

    A saved model that fails validation (``opponent.InvalidModel``) or whose document cannot be read is never used: ``quarantine`` (when given) moves the record
    aside, a fresh model starts, and the recovery is reported in ``recovered`` (key -> reason) so the application can say so."""

    def __init__(self, load: Callable[[str], dict[str, Any] | None], save: Callable[[str, dict[str, Any]], None],
                 quarantine: Callable[[str, str], Any] | None = None) -> None:
        self._load, self._save, self._quarantine = load, save, quarantine
        self.models: dict[str, OpponentModel] = {}
        self.recovered: dict[str, str] = {}
        self.lock = threading.RLock()

    def get(self, key: str) -> OpponentModel:
        with self.lock:
            model = self.models.get(key)
            if model is None:
                doc = self._load(key)
                try:
                    if doc is not None and "corrupt" in doc and "schema" not in doc:
                        raise InvalidModel(str(doc["corrupt"]))
                    model = OpponentModel(key, doc)
                except InvalidModel as exc:
                    self.recovered[key] = str(exc)
                    if self._quarantine is not None:
                        self._quarantine(key, str(exc))
                    model = OpponentModel(key)
                self.models[key] = model
            return model

    def save(self, key: str) -> None:
        with self.lock:
            if key in self.models:
                self._save(key, self.models[key].to_json())

    def forget(self) -> None:
        with self.lock:
            self.models.clear()


def opponent_key(seats: dict[int, dict[str, Any]], side: int) -> str:
    seat = seats[R.other(side)]
    return "player" if seat["kind"] == "player" else f"npc:{seat.get('level', 'veteran')}" if seat["kind"] == "npc" else "slai"


def _value(cand: S.Candidate, weights: tuple[float, ...]) -> float:
    return cand.score(weights)


def _words(action: tuple[str, int]) -> str:
    """An expected action in a few words. Tile shapes are left out: past the two visible tiles they are a guess."""
    kind, arg = action
    if kind == "SHIFT":
        axis, index, _ = R.shift_parts(arg)
        return f"push {'row ' + str(index + 1) if axis == 'row' else 'column ' + 'ABCDE'[index]} {R.shift_direction(arg)}"
    return f"{kind.lower()} {R.cell_name(arg)}"


class SlaiBrain:
    def __init__(self, bridge: SlaiBridge, learner: AetherLearner, tactics: TacticStore, book: ModelBook, config: BrainConfig | None = None, seed: int = 0,
                 weights: dict[str, tuple[float, ...]] | None = None, data_dir: Path | None = None) -> None:
        self.bridge, self.learner, self.tactics, self.book = bridge, learner, tactics, book
        self.config = config or BrainConfig()
        if self.config.opponent_learning not in OPPONENT_LEARNING:
            raise ValueError(f"opponent_learning is one of {OPPONENT_LEARNING}")
        self.rng = random.Random(seed)
        self.weights = dict(weights or H.STYLE_WEIGHTS)
        self.data_dir = Path(data_dir) if data_dir else None
        self.lock = threading.RLock()
        self.stats = {"decisions": 0, "overrides": 0, "vetoes": 0, "tactic_hits": 0, "masked": 0, "lite_knowledge": 0, "wins_taken": 0, "losing_positions": 0}
        self.last: dict[str, Any] = {}

    def set_think(self, level: str) -> None:
        self.config.think_ms, self.config.playouts = THINK[level]

    # ------------------------------------------------------------------------------------------------------------------ stages
    def _tactic_bias(self, tags: set[str], stages: dict[str, str]) -> tuple[dict[str, float], list[dict[str, Any]]]:
        by_id = self.tactics.by_id
        try:
            ids = self.tactics.search(tags)
            stages["knowledge"] = "real (governed repository)"
        except KnowledgeStoreError as exc:
            ids = self.tactics.lookup(tags)
            stages["knowledge"] = f"lite ({str(exc)[:80]})"
            self.stats["lite_knowledge"] += 1
        bias = {s: 0.0 for s in H.STYLES}
        used = []
        for i in ids:
            tactic = by_id.get(i)
            if tactic is None or not set(tactic["when"]) <= tags:
                continue
            for style, w in tactic["favors"].items():
                if style in bias:
                    bias[style] += float(w)
            used.append({"id": i, "note": tactic.get("note", ""), "favors": tactic["favors"]})
        if used:
            self.stats["tactic_hits"] += 1
        return bias, used

    def _playouts(self, candidates: list[S.Candidate], side: int, state: R.State, stages: dict[str, str]) -> dict[int, dict[str, float]]:
        cfg = self.config
        open_ones = [c for c in candidates if not c.loses and c.terminal is None]
        if cfg.playouts <= 0:
            stages["simulation"] = "not needed (quick thinking)"
            return {}
        if len(open_ones) < 2:
            stages["simulation"] = "not needed (nothing to compare)"
            return {}
        seed = self.rng.randrange(1, 2 ** 31) if cfg.explore_playout_seed else 7919 * state.turn + side
        budget = max(0.3, cfg.think_ms / 1000.0 * 0.8)
        values, how = self.bridge.playout_values([c.state for c in open_ones], side, cfg.playouts, cfg.horizon, seed, budget)
        stages["simulation"] = how
        return {id(c): v for c, v in zip(open_ones, values) if v is not None}

    # ------------------------------------------------------------------------------------------------------------------ the decision
    def decide_turn(self, match_id: str, state: R.State, seats: dict[int, dict[str, Any]], *, advice: bool = False) -> tuple[S.Actions, dict[str, Any]]:
        """The actions for the rest of the current turn of the side to move, and why. With ``advice`` nothing is learned from the question."""
        with self.lock:
            return self._decide(match_id, state, seats, advice)

    def _decide(self, match_id: str, state: R.State, seats: dict[int, dict[str, Any]], advice: bool) -> tuple[S.Actions, dict[str, Any]]:
        if state.winner:
            raise ValueError("the match is over")
        t0 = time.perf_counter()
        cfg = self.config
        side = state.active
        stages: dict[str, str] = {}
        sit = H.situation(state, side)
        tags = set(H.tags(sit))
        tactic_bias, used = self._tactic_bias(tags, stages)
        conclusions, how = self.bridge.conclusions(I.observations(sit), cfg.reason_budget_s)
        stages["reasoning"] = how
        reason_bias = I.bias_of(conclusions, H.STYLES)
        feasible_map, how = self.bridge.feasible_styles(facts_of(state, side, sit), cfg.plan_budget_s)
        stages["planning"] = how
        feasible = [s for s in H.STYLES if feasible_map.get(s)] or ["balance"]
        masked = [s for s in H.STYLES if s not in feasible]
        self.stats["masked"] += len(masked)
        self.bridge.masked_total += len(masked)
        key_opp = opponent_key(seats, side)
        model = self.book.get(key_opp)
        table = {s: self.weights[s] for s in feasible}
        table.setdefault("balance", self.weights["balance"])
        view = R.public_view(state, self.rng)
        search_budget = cfg.think_ms / 1000.0 * (0.55 if cfg.playouts else 0.9)
        result = S.search(view, budget_s=search_budget, per_style=cfg.per_style, beam=cfg.beam, weights=table, reply_weights=model.reply_weights(self.weights),
                          endgame=cfg.endgame)
        stages["search"] = f"real ({result.turns} turns examined, {result.answered} answered)" + (f"; {result.notes[0]}" if result.notes else "")
        common = self.weights["balance"]
        learner_info: dict[str, Any] = {"mode": self.learner.mode, "used": False}
        playouts: dict[int, dict[str, float]] = {}
        prior = {s: -8.0 for s in H.STYLES}
        style_value: dict[str, float] = {}
        overridden = vetoed = False
        risk_note = "not needed"
        chosen = "balance"
        pick: dict[str, Any] | None = None
        live = None

        if result.winning is not None:
            final = result.winning
            self.stats["wins_taken"] += 1
            for stage in ("simulation", "learner", "collaborative"):
                stages[stage] = "not needed (a winning turn is available)"
        else:
            by_style = {s: result.by_style[s] for s in feasible}
            distinct = list({id(c): c for c in by_style.values()}.values())
            safe = [c for c in result.candidates if not c.loses]
            best = max(safe or result.candidates, key=lambda c: _value(c, common))
            if all(best is not c for c in distinct):
                distinct.append(best)
            playouts = self._playouts(distinct, side, state, stages)
            mean_playout = sum(v["value"] for v in playouts.values()) / len(playouts) if playouts else 0.0
            for s in feasible:
                cand = by_style[s]
                style_value[s] = _value(cand, common)
                relative = math.tanh((style_value[s] - _value(best, common)) / VALUE_SPAN)
                prior[s] = PRIOR_SCALE * relative + TACTIC_SCALE * tactic_bias[s] + REASON_SCALE * reason_bias[s]
                if id(cand) in playouts:
                    prior[s] += PLAYOUT_SCALE * (playouts[id(cand)]["value"] - mean_playout)
            chosen = max(feasible, key=lambda s: prior[s])
            if advice:
                stages["learner"] = "not needed (advice does not train)"
            elif self.learner.active():
                live = self.learner.begin_turn((match_id, side), state.turn, sit)
                got = None
                if live is not None:
                    share = result.safe / max(1, len(result.candidates))
                    got = self.learner.choose(live, state.turn, feature_vector(sit, model.features(), share), set(feasible), prior)
                if got is not None:
                    chosen, pick = got
                    learner_info.update({"used": True, "probability": round(float(pick["p"]), 4), "greedy": bool(pick["greedy"]), "policy": pick["policy"]})
                stages["learner"] = f"real ({self.learner.mode})" if got else f"prior only ({self.learner.last_error or 'no episode'})"
            else:
                stages["learner"] = "off" if self.learner.mode == "off" else f"unavailable ({self.learner.error})"
            final = by_style[chosen]
            # guardrails
            if final is not best:
                worse = _value(best, common) - _value(final, common) > cfg.override_margin
                hands_it_over = final.loses and not best.loses
                a, b = playouts.get(id(final)), max(playouts.values(), key=lambda v: v["value"], default=None)
                played_badly = bool(a and b and b["value"] - a["value"] > cfg.playout_margin)
                if hands_it_over or worse or played_badly:
                    if played_badly and not (hands_it_over or worse):
                        final = max((c for c in distinct if id(c) in playouts), key=lambda c: playouts[id(c)]["value"])
                    else:
                        final = best
                    overridden = True
                    self.stats["overrides"] += 1
            # the second opinion on risk
            risk = 1.0 if final.loses else playouts.get(id(final), {}).get("lossShare", 0.0)
            if final.loses and not safe:
                self.stats["losing_positions"] += 1
                stages["collaborative"] = "not needed (every turn found can be answered by a win)"
            elif risk >= RISK_FLOOR:
                verdict, how_r = self.bridge.risk_opinion(risk, {"turn": state.turn, "side": side}, cfg.risk_budget_s)
                stages["collaborative"] = how_r
                risk_note = f"{verdict}: {how_r}"
                if verdict == "veto":
                    safer = [c for c in distinct if not c.loses and playouts.get(id(c), {}).get("lossShare", 1.0) < risk]
                    if safer:
                        final = min(safer, key=lambda c: (playouts[id(c)]["lossShare"], -_value(c, common)))
                        vetoed = True
                        self.stats["vetoes"] += 1
            else:
                stages["collaborative"] = "not needed" if self.bridge.usable("collaborative") else "off"

        style = chosen
        if result.winning is None and result.by_style.get(chosen) is not final:
            style = next((s for s in feasible if result.by_style[s] is final), "balance")
        if live is not None and pick is not None and style != chosen:
            self.learner.executed(live, pick, style)
            learner_info["overridden"] = True
        ms = (time.perf_counter() - t0) * 1000.0
        self.stats["decisions"] += 1
        final_playout = playouts.get(id(final))
        explanation = {
            "side": side, "turn": state.turn, "style": style, "styleLabel": H.STYLE_LABELS[style], "styleNote": H.STYLE_NOTES[style], "learnerChose": chosen,
            "learner": learner_info, "ms": round(ms, 1), "stages": stages, "tags": sorted(tags), "tactics": used, "conclusions": I.words(conclusions), "masked": masked,
            "priors": {s: round(v, 3) for s, v in prior.items() if s in feasible}, "styleValues": {s: round(v, 2) for s, v in style_value.items()},
            "opponent": {**model.view(), "key": key_opp},
            "search": {"turns": result.turns, "answered": result.answered, "candidates": len(result.candidates), "safe": result.safe, "overridden": overridden,
                       "vetoed": vetoed},
            "turnPlayed": {"actions": [list(a) for a in final.actions], "winning": result.winning is not None, "handsOverTheMatch": final.loses,
                           "value": None if final.terminal is not None else round(_value(final, common), 2),
                           "playout": None if final_playout is None else {k: round(v, 3) for k, v in final_playout.items()},
                           "expectedReply": [list(a) for a in final.reply], "expectedReplyText": [_words(a) for a in final.reply]},
            "risk": risk_note,
        }
        if not advice:
            self.last = explanation
            degraded = any(not str(v).startswith(("real", "off", "not needed")) for v in stages.values())
            self.bridge.record({"ms": ms, "turn": state.turn, "stages": dict(stages), "degraded": degraded})
        return final.actions, explanation

    # ------------------------------------------------------------------------------------------------------------------ learning from what happened
    def observe(self, seats: dict[int, dict[str, Any]], before: R.State, actions: S.Actions) -> dict[int, str]:
        """A turn has been played: every SLAI seat on the other side reads what its opponent did. Returns ``{slai side: style read}``."""
        if self.learner.mode == "off" or self.config.opponent_learning == "off" or not actions:
            return {}
        out: dict[int, str] = {}
        with self.lock:
            actor = before.active
            side = R.other(actor)
            if seats[side]["kind"] == "slai":
                key = opponent_key(seats, side)
                out[side] = self.book.get(key).observe(before, tuple(actions))
                if self.config.opponent_learning == "persist":
                    self.book.save(key)
        return out

    def finish(self, match_id: str, state: R.State, seats: dict[int, dict[str, Any]]) -> dict[str, Any]:
        """The match is over: pay the learner, settle the opponent models, send the signal and write the audit record."""
        out: dict[str, Any] = {}
        with self.lock:
            for side in R.PLAYERS:
                if seats[side]["kind"] != "slai":
                    continue
                learned = self.learner.finish((match_id, side), state.winner or None, state.reason)
                key = opponent_key(seats, side)
                entry: dict[str, Any] = {"learner": learned, "opponent": key}
                if self.learner.mode != "off" and self.config.opponent_learning != "off":
                    self.book.get(key).end_game()
                    if self.config.opponent_learning == "persist":
                        self.book.save(key)
                if self.learner.mode == "train" and learned.get("status") == "finished":
                    score = float(learned.get("terminal_reward", 0.0))
                    head = learned.get("head") or {}
                    ledger = self.data_dir / "learning" / "audit.jsonl" if self.data_dir else None
                    entry["signal"] = self.bridge.outcome_signal(
                        {"signal_id": f"aether:{match_id}:{side}", "source_agent": "aether", "kind": "outcome", "metric": "aether.match_result", "value": score},
                        self.data_dir / "learning" / "learning_agent.pt" if self.data_dir else None)
                    if ledger is not None:
                        entry["audit"] = self.bridge.audit(
                            ledger, event_id=f"match:{match_id}:{side}", kind="aether.match.learned", subject={"match": match_id, "side": side},
                            payload={"winner": state.winner, "outcome": state.reason, "turns": state.turn, "opponent": key, "reward": score,
                                     "updated": bool(head.get("updated")), "parameters_before": head.get("param_hash_before"), "parameters_after": head.get("param_hash_after"),
                                     "rules": R.RULES_VERSION})
                out[str(side)] = entry
            self.bridge.flush()
        return out

    def abandon(self, match_id: str, seats: dict[int, dict[str, Any]]) -> None:
        for side in R.PLAYERS:
            if seats[side]["kind"] == "slai":
                self.learner.abort((match_id, side), "abandoned")

    # ------------------------------------------------------------------------------------------------------------------ reporting
    def status(self) -> dict[str, Any]:
        return {"stats": dict(self.stats), "config": {"thinkMs": self.config.think_ms, "playouts": self.config.playouts, "horizon": self.config.horizon,
                                                      "perStyle": self.config.per_style}, "last": self.last, "tactics": self.tactics.status(),
                "learning": self.learner.status(), "agents": self.bridge.status(),
                "styles": [{"key": s, "label": H.STYLE_LABELS[s], "note": H.STYLE_NOTES[s]} for s in H.STYLES],
                "tunedWeights": any(self.weights[s] != H.STYLE_WEIGHTS[s] for s in H.STYLES),
                "models": {k: m.view() for k, m in self.book.models.items()}, "opponentLearning": self.config.opponent_learning,
                "modelsRecovered": dict(self.book.recovered)}

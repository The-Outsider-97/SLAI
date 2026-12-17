"""The SLAI player: one decision pipeline that uses everything the SLAI integration offers, and says honestly which part of it ran.

For one turn (``SlaiBrain.decide_plan``), in order:

1. **Situation**    the public position, as facts and as tags (``heur.situation``, ``situation_tags``).
2. **Knowledge**    the tactics whose conditions hold, from the governed knowledge repository (``knowledge.TacticStore``); each biases some styles.
3. **Planning**     the HTN decomposes every style; a style with no feasible decomposition is masked out (``bridge.SlaiBridge.feasible_styles``).
4. **Opponent**     what this opponent has done so far, and in earlier games (``opponent.OpponentModel``), as a distribution over styles.
5. **Search**       candidate plans in every feasible style, each resolved by the real rules against sampled opponent plans (``search.run_search``).
6. **Learner**      SLAI's external learner picks the style to commit to, on top of the search's own value of each style and the tactics' bias (``learner``).
7. **Guardrails**   the choice must not be far worse than the best plan found; a plan that risks the Strategos gets a second opinion from the Collaborative Agent.
8. **Mixed play**   the plan is drawn from a mix of "best against the model" and an equilibrium mix, so that a read opponent cannot exploit it.

After the turn is revealed (``observe``), the opponent's plan is read and counted; after the game (``finish``) the learner is paid the result.
"""
from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from . import rules as R
from .bridge import SlaiBridge, facts_of
from .control import BudgetGovernor
from .forecast import MarginTrack
from .heur import Ctx, STYLES, STYLE_LABELS, build_plan, plan_stats, situation, situation_tags
from .knowledge import KnowledgeStoreError, TacticStore
from .learner import ChronosLearner, feature_vector
from .match import Match, tile_name
from .opponent import InvalidModel, OpponentModel
from .rules import Move, State
from .search import SearchResult, choose, run_search, simulate, solve_mix

PRIOR_SCALE = 4.0                  # value in [-1, 1] -> logit
TACTIC_SCALE = 1.5


@dataclass
class BrainConfig:
    opponent_learning: str = "persist"       # "persist": models learn and are saved; "session": they learn in memory and are never saved; "off": frozen, never updated
    think_ms: int = 1200
    samples: int = 28
    per_style: int = 5
    style_bonus: float = 0.07
    override_margin: float = 0.12
    temperature: float = 0.06
    plan_budget_s: float = 0.6
    risk_budget_s: float = 0.4
    lookahead_turns: int = 2
    governor: bool = True                    # regulate search effort to keep decisions inside the time box (see ``control``); off for repeatable (seeded) play


OPPONENT_LEARNING = ("persist", "session", "off")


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
            m = self.models.get(key)
            if m is None:
                doc = self._load(key)
                try:
                    if doc is not None and "corrupt" in doc and "schema" not in doc:
                        raise InvalidModel(str(doc["corrupt"]))
                    m = OpponentModel(key, doc)
                except InvalidModel as exc:
                    self.recovered[key] = str(exc)
                    if self._quarantine is not None:
                        self._quarantine(key, str(exc))
                    m = OpponentModel(key)
                self.models[key] = m
            return m

    def save(self, key: str) -> None:
        with self.lock:
            if key in self.models:
                self._save(key, self.models[key].to_json())


def opponent_kind(match: Match, side: int) -> str:
    """The readable kind of the opponent ('player', 'npc:veteran', 'slai'), without the rule configuration it is stored under."""
    seat = match.seats[1 - side]
    return "player" if seat["kind"] == "player" else f"npc:{seat.get('level', 'veteran')}" if seat["kind"] == "npc" else "slai"


def opponent_key(match: Match, side: int) -> str:
    """The key an opponent model is stored under: the kind of opponent *and* the full rule configuration (moves per turn, delays ...), because habits learned under one
    configuration do not describe play under another."""
    return f"{opponent_kind(match, side)}:{match.rules.fingerprint()}"


# Deployment (army + formation) selection; see ``SlaiBrain.select_deployment``.
PRIOR_GAMES = 4.0                  # the one-turn prior counts as this many games of evidence
DEPLOYMENT_EXPLORATION = 0.12      # weight of the upper-confidence bonus
DEPLOYMENT_TEMPERATURE = 0.04      # softmax temperature over arm scores
UNTESTED_ARMY_DISCOUNT = 0.03      # prior discount per Scout away from Classic: the one-turn prior is nearly flat across armies (it says little either way), so an army must earn its place
PRIOR_CELLS = 300                 # most (arm, opponent deployment) simulations spent on the deployment prior
FOE_ARMIES = 2                     # opponent armies considered in the prior (the most often seen, Classic by default)


def state_of(record: dict[str, Any], rules: R.Rules, key: str = "before") -> State:
    return State(rules, record[key], record["turn"], bool(record.get("strategoiGoneBefore")), bool(record.get("suddenDeath")), record.get("formations"), record.get("armies"))


class SlaiBrain:
    def __init__(self, bridge: SlaiBridge, learner: ChronosLearner, tactics: TacticStore, book: ModelBook, config: BrainConfig | None = None, seed: int = 0) -> None:
        self.bridge, self.learner, self.tactics, self.book = bridge, learner, tactics, book
        self.config = config or BrainConfig()
        if self.config.opponent_learning not in OPPONENT_LEARNING:
            raise ValueError(f"opponent_learning is one of {OPPONENT_LEARNING}")
        self.rng = random.Random(seed)
        self.lock = threading.RLock()
        self.stats = {"decisions": 0, "overrides": 0, "vetoes": 0, "tactic_hits": 0, "masked": 0, "lite_knowledge": 0, "timeouts": 0}
        self.last: dict[str, Any] = {}
        self.last_deployment: dict[int, dict[str, Any]] = {}
        self.governors: dict[tuple[str, int], BudgetGovernor] = {}      # one per game and seat; each starts from the scale its predecessor ended at (``warm``)
        self.warm: dict[tuple[int, int], float] = {}                      # (board size, time box) -> last scale: what a position costs depends on the machine and the board
        self.tracks: dict[tuple[str, int], MarginTrack] = {}            # the margin series each SLAI seat forecasts (shadow, see ``forecast``)

    # ------------------------------------------------------------------------------------------------------------------ the knowledge stage
    def _tactic_bias(self, tags: set[str], stages: dict[str, str]) -> tuple[dict[str, float], list[dict[str, Any]]]:
        by_id = self.tactics.by_id
        try:
            ids = self.tactics.search(tags)
            stages["knowledge"] = "real (governed repository)"
        except KnowledgeStoreError as exc:
            ids = self.tactics.lookup(tags)
            stages["knowledge"] = f"lite ({str(exc)[:80]})"
            self.stats["lite_knowledge"] += 1
        bias = {s: 0.0 for s in STYLES}
        used = []
        for i in ids:
            t = by_id.get(i)
            if t is None or not set(t["when"]) <= tags:
                continue
            for style, w in t["favors"].items():
                if style in bias:
                    bias[style] += float(w)
            used.append({"id": i, "note": t.get("note", ""), "favors": t["favors"]})
        if used:
            self.stats["tactic_hits"] += 1
        return bias, used

    # ------------------------------------------------------------------------------------------------------------------ the decision
    def select_deployment(self, rules: R.Rules, side: int, opponent: str = "player", seed: int = 0) -> tuple[R.Army, str]:
        """Blind deployment: which army (Scouts and, where the match allows it, Cavalry) and which predefined formation to start with. Returns ``((scouts, cavalry), formation)``.

        Two sources of evidence, combined as a bandit over the arms (every legal army x 5 formations: 30 arms without Cavalry, 90 with it):

        * a *prior* from a bounded one-turn heuristic matrix against the opponent's likely deployments (its formations and armies seen so far, Classic when nothing
          was seen). It is a heuristic, not a balance proof: measured, it is almost flat across armies (about 0.49-0.53) and leans slightly towards Warden-heavy ones,
          which scripted play does not bear out. Armies other than Classic are therefore discounted until real results say otherwise.
        * the *results* of our own games with each arm against this opponent under this rule configuration (``OpponentModel.record_result``): the mean result is
          blended with the prior (the prior weighs as ``PRIOR_GAMES`` games) and an upper-confidence bonus keeps rarely tried arms from being forgotten.

        The pick is a softmax over the scores, so it stays unpredictable to an opponent that studies it.
        """
        rng = random.Random(f"{seed}:{rules.fingerprint()}:{side}:deployment")
        model = self.book.get(f"{opponent}:{rules.fingerprint()}")
        formations = R.FORMATION_NAMES[:-1]
        prior = self._deployment_prior(rules, side, model)
        total = sum(row[0] for row in model.deployment_stats.values())
        scores: dict[tuple[R.Army, str], float] = {}
        for (army, formation), value in prior.items():
            games, wins = model.deployment_stats.get(f"{R.army_key(army)}:{formation}", (0.0, 0.0))
            mean = (wins + PRIOR_GAMES * value) / (games + PRIOR_GAMES)
            scores[(army, formation)] = mean + DEPLOYMENT_EXPLORATION * math.sqrt(math.log(total + 2.0) / (games + 1.0))
        top = max(scores.values())
        arms = list(scores)
        weights = [math.exp((scores[a] - top) / DEPLOYMENT_TEMPERATURE) for a in arms]
        army, formation = rng.choices(arms, weights)[0]
        self.last_deployment[side] = {"scouts": army[0], "cavalry": army[1], "formation": formation, "arms": len(arms), "gamesRecorded": int(total),
                                      "prior": round(prior[(army, formation)], 3), "score": round(scores[(army, formation)], 3)}
        return army, formation

    def _deployment_prior(self, rules: R.Rules, side: int, model: OpponentModel) -> dict[tuple[R.Army, str], float]:
        """Expected result in [0, 1] of every arm from a one-turn heuristic, averaged over the opponent's likely armies and formations, then discounted for armies
        other than Classic (see ``select_deployment``)."""
        formations = R.FORMATION_NAMES[:-1]
        options = R.army_options(rules)
        foe_armies = sorted(options, key=lambda a: model.army_counts[R.army_key(a)] + (0.5 if a == R.CLASSIC_ARMY else 0.0), reverse=True)[:FOE_ARMIES]
        columns = [(a, f, (model.formation_counts[f] + 1.0) * (model.army_counts[R.army_key(a)] + (1.0 if a == R.CLASSIC_ARMY else 0.25))) for a in foe_armies for f in formations]
        # A one-turn simulation of a 60-piece position costs far more than one of 18, so the number of (arm, opponent column) cells is bounded: the likeliest columns first.
        columns = sorted(columns, key=lambda c: -c[2])[:max(1, PRIOR_CELLS // (len(options) * len(formations)))]
        norm = sum(w for _, _, w in columns)
        out: dict[tuple[R.Army, str], float] = {}
        for own in options:
            for own_f in formations:
                value = 0.0
                for foe_a, foe_f, weight in columns:
                    deployments = [R.formation_tiles(rules, s, own_f if s == side else foe_f, own if s == side else foe_a) for s in (0, 1)]
                    armies = [own if s == side else foe_a for s in (0, 1)]
                    state = State.initial(rules, deployments, armies)
                    a = build_plan(Ctx(state, side), "core_rush", random.Random(0), noise=0.0, moves=rules.moves_per_turn)
                    b = build_plan(Ctx(state, 1 - side), "core_rush", random.Random(0), noise=0.0, moves=rules.moves_per_turn)
                    value += weight * simulate(state, side, a, b)[0]
                # Classic is the reference; a Cavalry is not discounted as a Scout is (it is an option the player must choose to enable)
                out[(own, own_f)] = 0.5 + 0.5 * value / norm - UNTESTED_ARMY_DISCOUNT * (abs(own[0] - R.CLASSIC_SCOUTS) + own[1])
        return out

    def decide_plan(self, match: Match, side: int) -> tuple[list[Move], dict[str, Any]]:
        t0 = time.perf_counter()
        cfg = self.config
        state = match.state
        if match.phase != "planning":
            raise R.RuleError("phase", "Strategic plans are generated after both formations are revealed.")
        stages: dict[str, str] = {}
        sit = situation(state, side)
        tags = situation_tags(sit)
        bias, used = self._tactic_bias(tags, stages)
        ctx = Ctx(state, side)
        foe_tiles = [state.pos[p] for p in ctx.foe_alive]
        extra = {"foe_in_reach": any(ctx.own_attack[t] for t in foe_tiles),
                 "foe_strategos_near": ctx.foe_strategos >= 0 and any(ctx.man[state.pos[p]][ctx.foe_strategos] <= 6 for p in ctx.alive if state.kinds[p] != R.STRATEGOS)}
        feasible_map, how = self.bridge.feasible_styles(facts_of(sit, extra), cfg.plan_budget_s)
        stages["planning"] = how
        feasible = [s for s in STYLES if feasible_map.get(s)] or list(STYLES)
        masked = [s for s in STYLES if s not in feasible]
        self.stats["masked"] += len(masked)
        self.bridge.masked_total += len(masked)
        key_opp = opponent_key(match, side)
        model = self.book.get(key_opp)
        warm_key = (match.rules.size, cfg.think_ms)
        if cfg.governor and (match.id, side) not in self.governors:
            self.governors[(match.id, side)] = BudgetGovernor(start=self.warm.get(warm_key, 1.0))
        governor = self.governors.get((match.id, side)) if cfg.governor else None
        samples, per_style = governor.effort(cfg.samples, cfg.per_style) if governor else (cfg.samples, cfg.per_style)
        t_search = time.perf_counter()
        result = run_search(state, side, model, feasible, self.rng, per_style=per_style, samples=samples, time_limit_s=cfg.think_ms / 1000.0,
                            lookahead_turns=cfg.lookahead_turns)
        control = governor.update((time.perf_counter() - t_search) * 1000.0, float(cfg.think_ms), result.truncated) if governor else None
        if control is not None:
            self.warm[warm_key] = control["scale"]
        stages["control"] = "off" if governor is None else f"native (effort {control['before']:.2f} -> {control['scale']:.2f}, load {control['load']:.2f})"       # type: ignore[index]
        stages["search"] = f"real ({result.sims} simulations, {result.samples} opponent plans" + (", cut short)" if result.truncated else ")")
        if result.truncated:
            self.stats["timeouts"] += 1
        style_value = {s: max((c.mean for c in result.candidates if c.style == s), default=-1.0) for s in feasible}
        prior = {s: (PRIOR_SCALE * style_value[s] if s in style_value else -8.0) + TACTIC_SCALE * bias[s] for s in STYLES}
        # the learner
        learner_info: dict[str, Any] = {"mode": self.learner.mode, "used": False}
        chosen = max(feasible, key=lambda s: prior[s])
        lv = None
        pick: dict[str, Any] | None = None
        if self.learner.active():
            lv = self.learner.begin_turn((match.id, side), state.turn, sit)
            if lv is not None:
                got = self.learner.choose(lv, state.turn, feature_vector(sit, model.features()), set(feasible), prior)
                if got is not None:
                    chosen, pick = got
                    learner_info.update({"used": True, "probability": round(float(pick["p"]), 4), "greedy": bool(pick["greedy"]), "policy": pick["policy"]})
            stages["learner"] = "real (" + self.learner.mode + ")" if pick else f"prior only ({self.learner.error or 'no episode'})"
        else:
            stages["learner"] = "off" if self.learner.mode == "off" else f"unavailable ({self.learner.error})"
        final, info = choose(result, self.rng, confidence=model.confidence(), chosen_style=chosen, style_bonus=cfg.style_bonus, temperature=cfg.temperature,
                             override_margin=cfg.override_margin)
        # the risk second opinion
        risk_note = "not needed"
        if final.risk >= 0.4 and not state.strategoi_gone and final.win < 1.0:
            verdict, how_r = self.bridge.risk_opinion(final.risk, {"turn": state.turn, "side": side, "style": final.style}, cfg.risk_budget_s)
            stages["collaborative"] = how_r
            risk_note = f"{verdict}: {how_r}"
            if verdict == "veto":
                safer = [c for c in result.candidates if c.risk < final.risk and c.mean >= final.mean - 0.25 and c.lose <= final.lose]
                if safer:
                    final = min(safer, key=lambda c: (c.risk, -c.mean))
                    self.stats["vetoes"] += 1
                    info["vetoed"] = True
        else:
            stages["collaborative"] = "not needed" if self.bridge.usable("collaborative") else "off"
        if lv is not None and pick is not None and final.style != chosen:
            self.learner.executed(lv, pick, final.style)
            self.stats["overrides"] += 1
            learner_info["overridden"] = True
        ms = (time.perf_counter() - t0) * 1000.0
        self.stats["decisions"] += 1
        top = sorted(result.candidates, key=lambda c: c.score or c.mean, reverse=True)[:4]
        explanation = {
            "side": side, "turn": state.turn, "style": final.style, "styleLabel": STYLE_LABELS[final.style], "learnerChose": chosen, "learner": learner_info,
            "ms": round(ms, 1), "stages": stages, "tags": sorted(tags), "tactics": used, "masked": masked, "priors": {s: round(prior[s], 3) for s in STYLES},
            "styleValues": {s: round(v, 3) for s, v in style_value.items()}, "opponent": {**model.view(), "key": opponent_kind(match, side), "ruleSet": match.rules.fingerprint()[:8]}, "search": {
                "samples": result.samples, "simulations": result.sims, "candidates": len(result.candidates), "securityLevel": round(result.security, 3), "effort": {"samples": samples, "perStyle": per_style, "governor": control},
                "lookaheadTurns": result.lookahead_turns,
                "lambda": info["lambda"], "probability": info["probability"], "overridden": info["overridden"], "truncated": result.truncated,
                "cacheHits": result.cache_hits, "evaluations": result.evaluations, "exhaustiveOpponent": result.exhaustive_opponent,
                # what the numbers are made of: a restricted matrix game over sampled opponent plans, not the whole game (the panel labels them so)
                "columns": result.samples, "stratifiedColumns": result.stratified_columns, "securityUpperBound": None if result.security_upper is None else round(result.security_upper, 3),
                "primalDualGap": None if result.gap is None else round(result.gap, 3), "finalWorstCase": info.get("worstCase"), "degenerate": info.get("degenerate", False)},
            "plan": {"value": round(final.mean, 3), "worstQuarter": round(final.worst, 3), "strategosRisk": round(final.risk, 3), "winChance": round(final.win, 3),
                     "loseChance": round(final.lose, 3), "moves": len(R.movement_orders(final.plan)), "slots": len(final.plan), "delays": final.plan.count(R.DELAY),
                     "worstColumn": round(min(final.row), 3) if final.row else None,
                     "sampledColumns": len(final.row)},
            "risk": risk_note, "alternatives": [{"style": c.style, "value": round(c.mean, 3), "worst": round(c.worst, 3), "risk": round(c.risk, 3), "moves": len(R.movement_orders(c.plan))} for c in top],
        }
        self.last = explanation
        self.bridge.record({"ms": ms, "turn": state.turn, "stages": dict(stages), "degraded": any(not str(v).startswith(("real", "native", "off", "not needed")) for v in stages.values())})
        return list(final.plan), explanation

    def decide_choice(self, match: Match, side: int) -> tuple[str, dict[str, Any]]:
        """The secret choice after both Strategoi fell. *Continue* wins or equals *stop* against either answer (stop only ever draws or concedes), so the SLAI
        player always continues, and says why."""
        return R.CONTINUE, {"side": side, "choice": R.CONTINUE, "reason": "Continuing is never worse than stopping: against 'stop' it wins, against 'continue' the game goes on, "
                                                                                       "while stopping can only draw or concede."}

    # ------------------------------------------------------------------------------------------------------------------ learning from what was revealed
    def observe(self, match: Match, record: dict[str, Any]) -> None:
        """A turn has been resolved: every SLAI seat reads what its opponent really played (and reconciles and renews its margin forecast)."""
        self._shadow_forecast(match, record)
        if self.learner.mode == "off" or self.config.opponent_learning == "off" or (not record.get("slots") and not record.get("plans")):
            return
        rules = match.rules
        before = state_of(record, rules)
        for side in (0, 1):
            if match.kind(side) != "slai":
                continue
            if str(side) in record.get("reads", {}):
                continue
            foe = 1 - side
            plan = R.parse_plan(before, foe, record["plans"][foe])                  # understands delays as well as movements
            model = self.book.get(opponent_key(match, side))
            style = model.observe(before, foe, plan)
            if self.config.opponent_learning == "persist":
                self.book.save(opponent_key(match, side))
            record.setdefault("reads", {})[str(side)] = {"opponentStyle": style, "stats": {k: round(v, 3) for k, v in plan_stats(before, foe, plan).items()}}

    def _shadow_forecast(self, match: Match, record: dict[str, Any]) -> None:
        """Reconcile the margin forecasts this turn answers and issue the next one. Advisory: nothing here reaches a decision."""
        points = record.get("points")
        if not points or record.get("note") == "resigned":
            return
        for side in (0, 1):
            if match.kind(side) != "slai":
                continue
            track = self.tracks.setdefault((match.id, side), MarginTrack(f"{match.id}:{side}"))
            resolved = track.resolve(float(points[side] - points[1 - side]))
            self.bridge.scoreboard.add(resolved)
            for case in resolved:
                self.bridge.report_outcome(case)
            if record.get("outcome") is None and len(track.history) >= 2:
                forecast = self.bridge.forecast_margin(track.history)
                track.expect(forecast["steps"], forecast_id=forecast["forecastId"], real=forecast["status"] != "baseline")
        self.bridge.maybe_recheck_forecasts()

    def finish(self, match: Match) -> dict[str, Any]:
        """The game is over: pay the learner and let the opponent models settle."""
        out: dict[str, Any] = {}
        winner = match.outcome.winner if match.outcome else None
        for side in (0, 1):
            if match.kind(side) != "slai":
                continue
            out[str(side)] = self.learner.finish((match.id, side), winner)
            key = opponent_key(match, side)
            if self.learner.mode != "off" and self.config.opponent_learning != "off" and out[str(side)].get("status") == "finished":
                model = self.book.get(key)
                model.end_game()
                if match.state is not None and match.state.formations[side] in R.FORMATION_NAMES[:-1]:      # a custom formation is not one of the arms
                    model.record_result(match.state.armies[side], match.state.formations[side], 0.5 if winner is None else 1.0 if winner == side else 0.0)
                if self.config.opponent_learning == "persist":
                    self.book.save(key)
        self._forget(match)
        self.bridge.flush()
        return out

    def abandon(self, match: Match) -> None:
        for side in (0, 1):
            if match.kind(side) == "slai":
                self.learner.abort((match.id, side), "abandoned")
        self._forget(match)

    def _forget(self, match: Match) -> None:
        for side in (0, 1):
            self.governors.pop((match.id, side), None)
            self.tracks.pop((match.id, side), None)

    # ------------------------------------------------------------------------------------------------------------------ reporting
    def status(self) -> dict[str, Any]:
        return {"stats": dict(self.stats), "config": {"thinkMs": self.config.think_ms, "samples": self.config.samples, "perStyle": self.config.per_style,
                                                      "styleBonus": self.config.style_bonus}, "last": self.last, "tactics": self.tactics.status(), "learning": self.learner.status(),
                "agents": self.bridge.status(), "control": {f"{k[0]}:{k[1]}": g.view() for k, g in self.governors.items()}, "deployment": dict(self.last_deployment), "styles": [{"key": s, "label": STYLE_LABELS[s]} for s in STYLES],
                "models": {k: m.view() for k, m in self.book.models.items()}, "opponentLearning": self.config.opponent_learning,
                "modelsRecovered": dict(self.book.recovered)}

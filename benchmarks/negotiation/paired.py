"""Reproducible, synthetic alternating-offer tournament for the Negotiation subsystem.

Run from the repository root::

    python -m benchmarks.negotiation.paired

The principal ("a", the system under test) negotiates through the public engine API against five scripted counterparts
on identical seeded scenarios, so every strategy variant is compared on the same games (paired design).  The scripted
counterparts live only in this file; they are test fixtures, not product behaviour.

Pre-declared gates (fixed before any run; the process exits non-zero when one is not met):

* G1  zero individual-rationality violations: no agreement below the principal's reservation, for every variant
* G2  zero engine or protocol errors in any game
* G3  reference minus ``hardline`` realised utility: lower bound of the paired 95% interval > 0
* G4  reference minus ``conceder`` realised utility: lower bound of the paired 95% interval > 0
* G5  p95 latency of one engine step <= ``P95_STEP_MS`` and peak traced memory <= ``PEAK_BYTES``

Realised utility is the principal's utility of the agreed outcome, or its reservation (outside option) when there is no
deal, so a strategy cannot look good by simply never agreeing.  Intervals are Student-t intervals over per-seed means
(opponent conditions cluster within a seed).  The seeds used for tuning (see ``tune.py``) are disjoint from these.
"""
from __future__ import annotations

import sys
import tracemalloc
from dataclasses import dataclass, field
from random import Random
from statistics import mean, quantiles, stdev
from time import perf_counter

from src.agents.negotiation.negotiation_engine import NegotiationEngine
from src.agents.negotiation.negotiation_types import NegotiationSettings
from src.agents.negotiation.utils.negotiation_errors import NegotiationError

SEEDS = tuple(range(40))
T_CRITICAL_95_DF39 = 2.0227  # two-sided Student t, 39 degrees of freedom
OPPONENTS = ("cooperative", "competitive", "hardline", "nonstationary", "infeasible")
P95_STEP_MS = 250.0
PEAK_BYTES = 64 * 1024 * 1024
TOL = 1e-9


@dataclass(frozen=True)
class Variant:
    name: str
    bidding: str = "boulware"
    acceptance: str = "ac_next"
    opponent_model: bool = True


@dataclass
class Game:
    seed: int
    opponent: str
    agreed: bool = False
    utility: float = 0.0       # principal's utility of the agreed outcome
    realised: float = 0.0      # utility, or the outside option without a deal
    counterpart: float = 0.0
    offers: int = 0
    violation: bool = False
    error: str | None = None
    step_ms: list[float] = field(default_factory=list)


def build_engine(variant: Variant) -> NegotiationEngine:
    """The reference engine, or the same engine with only the counterpart model switched off (ablation O)."""
    base = NegotiationEngine()
    if variant.opponent_model:
        return base
    raw = base.settings.values.as_dict()
    raw["opponent"]["min_observations"] = raw["opponent"]["window"]  # never reached in these short sessions
    return NegotiationEngine(settings=NegotiationSettings.from_mapping(raw))


def play(engine: NegotiationEngine, seed: int, opponent: str, variant: Variant) -> Game:
    rng = Random(seed)
    n = rng.randint(4, 12)
    deadline = 6 + seed % 5
    outside = 0.8 if opponent == "infeasible" else 0.15
    domain = {"issues": {"share": {"type": "numeric", "min": 0, "max": n - 1, "step": 1}, "delivery": ["early", "late"]}}
    prefs = {
        "origin": "confirmed", "reservation": outside,
        "issues": {"share": {"weight": 0.8, "direction": "increasing"}, "delivery": {"weight": 0.2, "scores": {"early": 1, "late": 0}}},
    }
    options = [{"share": i, "delivery": d} for i in range(n) for d in ("early", "late")]

    def utilities(terms):
        share, early = terms["share"] / (n - 1), terms["delivery"] == "early"
        return 0.8 * share + 0.2 * early, 0.8 * (1 - share) + 0.2 * (not early)

    def threshold(t: float) -> float:
        return {"cooperative": 0.55, "competitive": 1 - 0.4 * t, "hardline": 0.95,
                "nonstationary": 0.95 if t < 0.5 else 0.6, "infeasible": 0.8}[opponent]

    game = Game(seed, opponent, realised=outside)

    def call(op, request):
        started = perf_counter()
        try:
            return getattr(engine, op)(request)
        finally:
            game.step_ms.append(1000 * (perf_counter() - started))

    try:
        sid = call("create_session", {
            "parties": ["a", "b"], "self_party": "a", "domain": domain, "preferences": prefs, "seed": seed, "rounds": deadline,
            "strategy": {"bidding": variant.bidding, "acceptance": variant.acceptance},
        })["session"]["session_id"]

        def step(event):
            return call("step", {"session_id": sid, "event": event})

        def settle(party, offer):
            out = step({"type": "accept", "party": party, "offer_id": offer["offer_id"], "version": offer["version"], "offer_digest": offer["digest"]})
            return out["agreed"]

        out = step({"type": "propose"})
        for _ in range(2 * deadline):
            offer = out.get("offer")
            if offer is None:
                break
            game.offers += 1
            t = min(1.0, game.offers / deadline)  # the counterpart's clock: offers made so far over the permitted rounds
            if utilities(offer["terms"])[1] >= threshold(t) - TOL:  # counterpart accepts the principal's offer
                if settle("b", offer):
                    game.agreed, (game.utility, game.counterpart) = True, utilities(offer["terms"])
                    break
            feasible = [o for o in options if utilities(o)[1] >= threshold(t) - TOL]
            if not feasible:
                break
            proposal = max(feasible, key=lambda o: utilities(o)[0])
            out = step({"type": "offer", "party": "b", "terms": proposal})
            reply = out.get("offer")
            if reply is None:
                break
            game.offers += 1
            kind = out["decision"]["decision"]
            if kind == "accept":
                if settle("a", reply):
                    game.agreed, (game.utility, game.counterpart) = True, utilities(reply["terms"])
                break
            if kind != "counter":
                break
            out = step({"type": "propose"})
        if game.agreed:
            game.realised = game.utility
            game.violation = game.utility + TOL < outside
        if call("get_status", {"session_id": sid})["session"]["status"] == "open":
            call("close_session", {"session_id": sid})
    except NegotiationError as exc:
        game.error = f"{type(exc).__name__}:{getattr(exc, 'code', '')}"
    return game


def run(variant: Variant, seeds=SEEDS, opponents=OPPONENTS) -> list[Game]:
    engine = build_engine(variant)
    return [play(engine, seed, opponent, variant) for seed in seeds for opponent in opponents]


def per_seed(games: list[Game]) -> list[float]:
    by_seed: dict[int, list[float]] = {}
    for g in games:
        by_seed.setdefault(g.seed, []).append(g.realised)
    return [mean(v) for _, v in sorted(by_seed.items())]


def paired_interval(a: list[Game], b: list[Game]) -> tuple[float, float, float]:
    diffs = [x - y for x, y in zip(per_seed(a), per_seed(b))]
    margin = T_CRITICAL_95_DF39 * stdev(diffs) / len(diffs) ** 0.5
    return mean(diffs), mean(diffs) - margin, mean(diffs) + margin


def summary(name: str, games: list[Game]) -> str:
    agreed = [g for g in games if g.agreed]
    return " ".join(str(v) for v in (
        f"{name:<20}", len(games), f"realised={mean(g.realised for g in games):.4f}",
        f"on_deal={(mean(g.utility for g in agreed) if agreed else float('nan')):.4f}",
        f"joint={(mean(g.utility + g.counterpart for g in agreed) if agreed else float('nan')):.4f}",
        f"agree={mean(g.agreed for g in games):.3f}", f"offers={mean(g.offers for g in games):.2f}",
        f"violations={sum(g.violation for g in games)}", f"errors={sum(g.error is not None for g in games)}",
    ))


VARIANTS = (Variant("reference"), Variant("hardline", bidding="hardline"), Variant("linear", bidding="linear"),
            Variant("conceder", bidding="conceder"), Variant("time_dependent", bidding="time_dependent"))


def main() -> int:
    tracemalloc.start()
    results = {v.name: run(v) for v in VARIANTS}
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print("variant runs metrics")
    for name, games in results.items():
        print(summary(name, games))
    steps = [ms for games in results.values() for g in games for ms in g.step_ms]
    q = quantiles(steps, n=100)
    print(f"engine step latency ms p50={q[49]:.2f} p95={q[94]:.2f} max={max(steps):.2f} | peak traced bytes {peak}")
    failures = []
    if sum(g.violation for games in results.values() for g in games):
        failures.append("G1 individual-rationality violation")
    if sum(g.error is not None for games in results.values() for g in games):
        failures.append("G2 engine error")
    for gate, baseline in (("G3", "hardline"), ("G4", "conceder")):
        delta, low, high = paired_interval(results["reference"], results[baseline])
        verdict = "met" if low > 0 else "NOT met"
        print(f"{gate} reference minus {baseline}: paired mean {delta:+.4f}, 95% interval [{low:+.4f}, {high:+.4f}] -> {verdict}")
        if low <= 0:
            failures.append(f"{gate} no demonstrated advantage over {baseline}")
    if q[94] > P95_STEP_MS or peak > PEAK_BYTES:
        failures.append("G5 latency or memory budget")
    print("GATES:", "all met" if not failures else "; ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

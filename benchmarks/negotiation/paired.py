"""Reproducible, synthetic alternating-offer tournament. Run as a module from the root."""

from collections import defaultdict
from math import sqrt
from random import Random
from statistics import mean, stdev, quantiles
from time import perf_counter
import tracemalloc

from src.agents.negotiation.negotiation_engine import NegotiationEngine


def match(engine, seed, opponent, strategy):
    rng = Random(seed)
    n = rng.randint(4, 12)
    shares = [i / (n - 1) for i in range(n)]
    issues = {"share": list(range(n)), "delivery": ["early", "late"]}
    outside = 0.8 if opponent == "infeasible" else 0.15
    a = {
        "issues": {
            "share": {"weight": 0.8, "scores": shares},
            "delivery": {"weight": 0.2, "scores": [1, 0]},
        },
        "reservation": outside,
        "outside": outside,
    }
    deadline = 6 + seed % 5
    session = engine.dispatch(
        "create_session",
        {"parties": ["a", "b"], "domain": {"issues": issues}, "seed": seed, "rounds": deadline},
    )["session"]
    revision = 0
    current = None
    own, other, agreed = outside, outside, False

    def utility(offer):
        s = shares[offer["share"]]
        early = offer["delivery"] == "early"
        return 0.8 * s + 0.2 * early, 0.8 * (1 - s) + 0.2 * (not early)

    for turn in range(deadline + 1):
        actor = "ab"[turn % 2]
        if actor == "a":
            decision = engine.dispatch(
                "evaluate_offer",
                {
                    "session": session,
                    "revision": revision,
                    "party": actor,
                    "preferences": a,
                    "strategy": strategy,
                },
            )
            accept = decision["decision"] == "recommend_accept"
            proposal = decision["terms"]
        else:
            t = turn / deadline
            threshold = {
                "cooperative": 0.55,
                "competitive": 1 - 0.4 * t,
                "hardline": 0.95,
                "nonstationary": 0.95 if t < 0.5 else 0.6,
                "infeasible": 0.8,
            }[opponent]
            accept = utility(current)[1] >= threshold if current else False
            feasible = [{"share": i, "delivery": d} for i in range(n) for d in issues["delivery"]]
            proposal = max(
                (b for b in feasible if utility(b)[1] >= threshold), key=lambda b: utility(b)[0]
            )
        if accept:
            event = {"kind": "accept", "party": actor, "offer_revision": revision}
            own, other = utility(current)
            agreed = True
        elif proposal is not None and turn < deadline:
            event = {"kind": "offer", "party": actor, "terms": proposal}
            current = proposal
        else:
            break
        revision = engine.dispatch(
            "step", {"session": session, "revision": revision, "event": event}
        )["revision"]
        if agreed:
            break
    engine.dispatch("close_session", {"session": session, "revision": revision})
    return own, other, agreed, revision - int(agreed), int(agreed and min(own, other) < outside)


def main():
    # Predefined gates: zero reservation violations. A utility advantage requires
    # a positive lower bound of the paired approximate 95% interval against each baseline.
    strategies = ("linear", "hardline", "boulware", "conceder")
    opponents = ("cooperative", "competitive", "hardline", "nonstationary", "infeasible")
    e = NegotiationEngine(session_cap=1)
    records, times = defaultdict(list), defaultdict(list)
    tracemalloc.start()
    for seed in range(20):
        for opponent in opponents:
            for strategy in strategies:
                start = perf_counter()
                records[strategy].append(match(e, seed, opponent, strategy))
                times[strategy].append(1000 * (perf_counter() - start))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print("strategy runs utility joint agreement rounds violations p50_ms p95_ms")
    for strategy in strategies:
        rows = records[strategy]
        own, other, agreements, rounds, violations = zip(*rows)
        q = quantiles(times[strategy], n=100)
        print(
            strategy,
            len(rows),
            round(mean(own), 4),
            round(mean(own) + mean(other), 4),
            round(mean(agreements), 3),
            round(mean(rounds), 2),
            sum(violations),
            round(q[49], 2),
            round(q[94], 2),
        )
    print("peak traced Python bytes", peak)
    for strategy in strategies[1:]:
        # Cluster identical opponent conditions within each independently drawn seed.
        deltas = [a[0] - b[0] for a, b in zip(records["linear"], records[strategy])]
        by_seed = [
            mean(deltas[i : i + len(opponents)]) for i in range(0, len(deltas), len(opponents))
        ]
        margin = 2.093 * stdev(by_seed) / sqrt(len(by_seed))
        print(
            "linear minus",
            strategy,
            "paired mean and 95% interval",
            *(round(v, 4) for v in (mean(by_seed), mean(by_seed) - margin, mean(by_seed) + margin)),
        )


if __name__ == "__main__":
    main()

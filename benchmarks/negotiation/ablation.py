"""One BOA component replaced at a time; all variants keep the reservation floor."""

from statistics import mean
from src.agents.negotiation.modules.bidding_strategy import choose
from src.agents.negotiation.negotiation_engine import NegotiationEngine
from .paired import match


def ignore_opponent(domain, profile, observations, **options):
    return choose(domain, profile, [], **{**options, "estimate": None})


def accept_at_floor(profile, current, next_bid, discount, t, next_t):
    if current is not None and profile.utility(current) * discount**t >= profile.floor:
        return "recommend_accept"
    return "counter" if next_bid is not None else "no_deal"


def main():
    variants = [
        ("reference", "linear", {}),
        ("fixed bidding", "hardline", {}),
        ("no opponent model", "linear", {"bidding": ignore_opponent}),
        ("floor-only acceptance", "linear", {"acceptance": accept_at_floor}),
    ]
    for name, strategy, policies in variants:
        engine = NegotiationEngine(session_cap=1, **policies)
        games = [
            match(engine, seed, opponent, strategy)
            for seed in range(20)
            for opponent in (
                "cooperative",
                "competitive",
                "hardline",
                "nonstationary",
                "infeasible",
            )
        ]
        print(
            name,
            "utility",
            round(mean(g[0] for g in games), 4),
            "agreement",
            mean(g[2] for g in games),
            "violations",
            sum(g[-1] for g in games),
        )


if __name__ == "__main__":
    main()

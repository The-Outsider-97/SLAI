"""Neutral ranking of a disclosed synthetic profile for every participant."""

from .bargaining_engine import nash_score
from .bidding_strategy import candidates
from ..utils.negotiation_errors import NegotiationUnavailable


def mediate(domain, profiles, cap, seed):
    try:
        from src.agents.optimization.modules.pareto_efficiency import ParetoEfficiency
    except ImportError as exc:
        raise NegotiationUnavailable("Pareto solver unavailable") from exc
    rows = []
    for bid in candidates(domain, cap, seed):
        utilities = {p: profile.utility(bid) for p, profile in profiles.items()}
        if all(utilities[p] >= profile.floor for p, profile in profiles.items()):
            rows.append({"values": bid, "objectives": utilities})
    if not rows:
        return None
    front = ParetoEfficiency().non_dominated(rows, dict.fromkeys(profiles, "max"))
    outside = [profile.outside for profile in profiles.values()]
    winner = max(front, key=lambda row: nash_score([row.objectives[p] for p in profiles], outside))
    return dict(winner.values)

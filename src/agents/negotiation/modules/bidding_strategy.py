from random import Random
from .opponent_model import affinity


def candidates(domain, cap, seed):
    """Sample mixed-radix offer indices without replacement, even above sys.maxsize."""
    total = domain.size
    rng = Random(seed)
    swapped = {}
    for index in range(min(total, cap)):
        pick = rng.randrange(index, total)
        rank = swapped.get(pick, pick)
        swapped[pick] = swapped.get(index, index)
        terms = {}
        for key, values in domain.issues.items():
            rank, offset = divmod(rank, len(values))
            terms[key] = values[offset]
        if domain.feasible(terms):
            yield terms


def choose(
    domain,
    profile,
    observations,
    *,
    cap,
    seed,
    t,
    beta,
    discount,
    minimum,
    hardline=False,
    estimate=None,
):
    possible = [(profile.utility(b), b) for b in candidates(domain, cap, seed)]
    viable = [(u, b) for u, b in possible if u * discount**t >= profile.floor]
    if not viable:
        return None
    peak = max(u for u, _ in viable)
    floor = profile.floor / discount**t
    target = peak if hardline else floor + (peak - floor) * (1 - t ** (1 / beta))
    eligible = [(u, b) for u, b in viable if u >= min(peak, target)]

    def ranking(pair):
        utility, bid = pair
        preference = estimate(bid) if estimate else affinity(bid, observations, minimum)
        return preference, -abs(utility - target)

    return max(eligible, key=ranking)[1]

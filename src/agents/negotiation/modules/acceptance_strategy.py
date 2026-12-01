def recommend(profile, current, next_bid, discount, t, next_t):
    if current is None:
        return "counter" if next_bid is not None else "no_deal"
    value = profile.utility(current) * discount**t
    if value >= profile.floor and (
        next_bid is None or value >= profile.utility(next_bid) * discount**next_t
    ):
        return "recommend_accept"
    return "counter" if next_bid is not None else "no_deal"

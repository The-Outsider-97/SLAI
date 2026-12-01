"""Recent disclosed offers only. Frequency estimates are tie breakers, never hard constraints."""


def affinity(terms, observations, minimum):
    if len(observations) < minimum:
        return 0.0
    matches = sum(old[k] == value for old in observations for k, value in terms.items())
    return matches / (len(terms) * len(observations))


def hypothesis_affinity(domain, hypotheses, observations):
    """Finite declared types; conditionally independent observed issue selections."""
    from math import exp, fsum, isclose, log
    from ..utils.negotiation_errors import NegotiationError
    from ..utils.negotiation_helpers import fields, number, sequence

    priors, tables, logs = [], [], []
    for model in sequence(hypotheses, 1, 16):
        fields(model, ["prior", "likelihoods"])
        prior = number(model["prior"])
        priors.append(prior)
        fields(model["likelihoods"], domain.issues)
        table = {}
        for k, options in domain.issues.items():
            weights = list(
                map(number, sequence(model["likelihoods"][k], len(options), len(options)))
            )
            if not isclose(fsum(weights), 1.0, abs_tol=1e-10):
                raise NegotiationError("Conditional probabilities must sum to one")
            table[k] = dict(zip(options, weights))
        tables.append(table)
        factors = [prior, *(table[k][v] for bid in observations for k, v in bid.items())]
        logs.append(fsum(map(log, factors)) if all(factors) else float("-inf"))
    if not isclose(fsum(priors), 1.0, abs_tol=1e-10):
        raise NegotiationError("Hypothesis priors must sum to one")
    peak = max(logs)
    if peak == float("-inf"):
        return None
    weights = [exp(value - peak) for value in logs]
    total = fsum(weights)
    posterior = [w / total for w in weights]

    def score(terms):
        return fsum(
            p * fsum(tab[k][v] for k, v in terms.items()) / len(terms)
            for p, tab in zip(posterior, tables)
        )

    return score

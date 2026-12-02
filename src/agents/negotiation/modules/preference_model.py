"""Confirmed synthetic preferences. Interactions are weighted binary feature utilities."""

from dataclasses import dataclass
from math import fsum, isclose
from ..utils.negotiation_errors import NegotiationError
from ..utils.negotiation_helpers import fields, number, sequence


@dataclass(frozen=True)
class Preferences:
    additive: tuple
    interactions: tuple
    reservation: float
    outside: float

    @classmethod
    def parse(cls, domain, raw):
        fields(raw, ["issues", "reservation", "outside"], ["interactions"])
        fields(raw["issues"], domain.issues)
        additive = []
        interactions = []
        for key, choices in domain.issues.items():
            term = fields(raw["issues"][key], ["weight", "scores"])
            scores = sequence(term["scores"], len(choices), len(choices))
            additive.append((key, number(term["weight"]), dict(zip(choices, map(number, scores)))))
        for term in sequence(raw.get("interactions", []), 0, 32):
            fields(term, ["when", "weight"])
            interactions.append((domain.terms(term["when"], partial=True), number(term["weight"])))
        weights = [w for _, w, _ in additive] + [w for _, w in interactions]
        if not isclose(fsum(weights), 1.0, rel_tol=0, abs_tol=1e-12):
            raise NegotiationError("Preference weights must sum to one")
        return cls(
            tuple(additive), tuple(interactions), number(raw["reservation"]), number(raw["outside"])
        )

    def utility(self, terms):
        values = [w * scores[terms[k]] for k, w, scores in self.additive]
        values.extend(
            w for rule, w in self.interactions if all(terms[k] == v for k, v in rule.items())
        )
        return min(1.0, fsum(values))

    @property
    def floor(self):
        return max(self.reservation, self.outside)

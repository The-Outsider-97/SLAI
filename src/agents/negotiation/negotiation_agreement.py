"""A simulated term sheet, including optional conditions and outstanding issues."""

from dataclasses import dataclass
from .utils.negotiation_errors import NegotiationError
from .utils.negotiation_helpers import identifier, sequence


@dataclass(frozen=True)
class TermSheet:
    terms: dict
    conditions: tuple
    outstanding: tuple

    @classmethod
    def parse(cls, domain, event):
        terms = domain.terms(event["terms"], partial=True)
        outstanding = tuple(k for k in domain.issues if k not in terms)
        conditions = tuple(map(identifier, sequence(event.get("conditions", []), 0, 8)))
        if len(set(conditions)) != len(conditions):
            raise NegotiationError("Duplicate condition")
        if not domain.feasible(terms):
            raise NegotiationError("Offer violates a declared constraint")
        return cls(terms, conditions, outstanding)

    def projection(self):
        return {
            "terms": dict(self.terms),
            "conditions": list(self.conditions),
            "outstanding": list(self.outstanding),
        }

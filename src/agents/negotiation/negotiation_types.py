"""Finite discrete domains, including explicitly discretized numeric issues."""

from dataclasses import dataclass
from math import prod
from .utils.negotiation_errors import NegotiationError
from .utils.negotiation_helpers import fields, identifier, number, sequence


@dataclass(frozen=True)
class Domain:
    issues: dict
    forbidden: tuple

    @classmethod
    def parse(cls, raw):
        fields(raw, ["issues"], ["forbidden"])
        issues = raw["issues"]
        if not isinstance(issues, dict) or not 1 <= len(issues) <= 16:
            raise NegotiationError("Invalid issue count")
        domains = {}
        for key, values in issues.items():
            items = sequence(values, 1, 128)
            kind = type(items[0])
            if kind not in (str, int, float) or any(type(v) is not kind for v in items):
                raise NegotiationError("Issue requires homogeneous scalar choices")
            for v in items:
                identifier(v) if kind is str else number(v, -1e15, 1e15)
            if len(set(items)) != len(items):
                raise NegotiationError("Duplicate issue choice")
            domains[identifier(key)] = tuple(items)
        domain = cls(domains, ())
        rules = tuple(
            domain.terms(r, partial=True) for r in sequence(raw.get("forbidden", []), 0, 64)
        )
        return cls(domains, rules)

    def terms(self, raw, *, partial=False):
        if not isinstance(raw, dict) or not raw or not raw.keys() <= self.issues.keys():
            raise NegotiationError("Unknown or missing issue")
        if not partial and raw.keys() != self.issues.keys():
            raise NegotiationError("Incomplete offer")
        for key, value in raw.items():
            allowed = self.issues[key]
            if type(value) is not type(allowed[0]) or value not in allowed:
                raise NegotiationError("Offer outside issue domain")
        return dict(raw)

    def feasible(self, terms):
        return not any(
            all(k in terms and terms[k] == v for k, v in rule.items()) for rule in self.forbidden
        )

    @property
    def size(self):
        return prod(map(len, self.issues.values()))

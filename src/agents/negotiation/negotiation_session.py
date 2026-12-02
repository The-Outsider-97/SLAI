"""Mutable simulation state. All access is serialized by the owning engine."""

from dataclasses import dataclass, field
from .negotiation_agreement import TermSheet
from .negotiation_types import Domain


@dataclass
class Session:
    domain: Domain
    parties: tuple
    rounds: int
    expires: float
    seed: int
    fingerprint: str
    revision: int = 0
    proposals: int = 0
    status: str = "open"
    offer: TermSheet | None = None
    offer_revision: int = 0
    proposer: str | None = None
    acceptances: set = field(default_factory=set)
    events: list = field(default_factory=list)
    observations: dict = field(default_factory=dict)

    @property
    def next_party(self):
        return self.parties[self.proposals % len(self.parties)]

    def summary(self):
        return {
            "mode": "simulation",
            "status": self.status,
            "revision": self.revision,
            "offer_revision": self.offer_revision,
            "rounds_used": self.proposals,
            "acceptance_count": len(self.acceptances),
            "config_revision": self.fingerprint,
        }

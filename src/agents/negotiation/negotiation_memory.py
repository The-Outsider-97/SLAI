"""Host-only save/replay of synthetic simulations using SLAI SecureMemory."""

from copy import deepcopy
from time import time
from .utils.negotiation_errors import NegotiationUnavailable
from .utils.negotiation_helpers import identifier


class SimulationArchive:
    """The host supplies a scoped read context. The agent has no credential or archive API."""

    def __init__(self, secure_memory, *, tenant, access_context):
        self._memory = secure_memory
        self._tenant = identifier(tenant)
        self._context = dict(access_context)
        if self._context.get("tenant_id") != tenant:
            raise NegotiationUnavailable("Archive requires a tenant-scoped host context")

    def save(self, session, remaining):
        if remaining <= 0:
            raise NegotiationUnavailable("Simulation has expired")
        data = {
            "schema": 1,
            "expires": time() + remaining,
            "config_revision": session.fingerprint,
            "create": {
                "domain": {
                    "issues": {k: list(v) for k, v in session.domain.issues.items()},
                    "forbidden": list(session.domain.forbidden),
                },
                "parties": list(session.parties),
                "rounds": session.rounds,
                "seed": session.seed,
            },
            "events": deepcopy(session.events),
        }
        return self._memory.add(
            data,
            owner="negotiation",
            purpose="simulation_recovery",
            classification="restricted",
            tags=["negotiation_simulation"],
            tenant_id=self._tenant,
            ttl_seconds=max(1, int(remaining)),
        )

    def read(self, reference):
        entry = self._memory.get(identifier(reference), self._context)
        if not entry:
            raise NegotiationUnavailable("Simulation archive unavailable")
        meta = entry["meta"]
        if (
            meta.get("owner") != "negotiation"
            or meta.get("purpose") != "simulation_recovery"
            or meta.get("extra", {}).get("tenant_id") != self._tenant
        ):
            raise NegotiationUnavailable("Simulation archive scope mismatch")
        return entry["data"]

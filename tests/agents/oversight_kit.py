"""Real Governance oversight for agent tests: signed identities, four-eyes approval and a clock the test controls."""
from __future__ import annotations

import time

from src.agents.governance.human_oversight import OversightManager
from src.agents.governance.utils.identity import IdentityAuthority


class Oversight:
    def __init__(self, tenant: str) -> None:
        self.identities = IdentityAuthority(b"test-only-signing-key-0123456789abcdef")
        self.manager = OversightManager(authority=self.identities, min_review_seconds=0.01)
        self.tenant = tenant
        self.author = self.person("author", ("engineer",))
        self.reviewer = self.person("reviewer", ("oversight_reviewer",))

    def person(self, name: str, roles: tuple[str, ...] = ()):
        return self.identities.verify(self.identities.issue(name, self.tenant, actor_type="human", roles=roles), expected_tenant=self.tenant)

    def decide(self, approval_id: str, *, approve: bool = True, reviewer=None) -> None:
        who = reviewer or self.reviewer
        self.manager.mark_presented(approval_id, who)
        time.sleep(0.02)
        digest = self.manager._load(approval_id)[1]["dossier_digest"]      # what the reviewer's screen would send back
        self.manager.decide(approval_id, who, approve=approve, rationale="Checked against the source documents.", reviewed_dossier_digest=digest)

"""Who is really calling: the identity behind the current governed execution.

Agents receive tenant and user names in their requests, and any caller can write any name there. The one source that a
caller cannot write is the governed scope opened by ``BaseAgent.execute`` after Governance has verified a signed identity
for an explicit ``governance_context``. This module reads that scope. It never authenticates anyone itself.

A host that authenticates its users in another way binds its own resolver (see :class:`AccessResolver`); the binding comes
from the composition root, never from a request.
"""
from __future__ import annotations

__version__ = "2.5.0"

from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

from src.agents.governance.effect_boundary import current_scope


@dataclass(frozen=True)
class TrustedScope:
    principal_id: str
    tenant_id: str
    purpose: str
    actor_type: str = "service"
    data_class: str = "unclassified"


#: ``resolver(operation, tenant_id) -> TrustedScope | None``, supplied by the host.
ScopeResolver = Callable[[str, str], Optional[TrustedScope]]


def governed_identity() -> Optional[TrustedScope]:
    """The verified identity of the innermost governed execution, or ``None`` when Governance established none."""
    scope = current_scope()
    ctx = scope.ctx if scope is not None else None
    if scope is None or ctx is None or not scope.decision.allowed or ctx.attributes.get("default_context"):
        return None
    ident = ctx.identity
    if ident is None or not ident.is_valid() or ident.token is None or not ctx.tenant_id or ident.tenant_id != ctx.tenant_id:
        return None
    return TrustedScope(ident.principal_id, ctx.tenant_id, ctx.purpose, ident.actor_type, scope.decision.effective_data_class or "unclassified")


class AccessResolver:
    """Verified scope for one operation: the governed identity first, then the host's resolver."""

    def __init__(self, resolver: Optional[ScopeResolver] = None) -> None:
        self._resolver = resolver

    def resolve(self, operation: str, tenant_id: str) -> Optional[TrustedScope]:
        """``None`` means nobody vouches for the caller. A scope for another tenant raises ``PermissionError``."""
        found = governed_identity()
        if found is None and self._resolver is not None:
            found = self._resolver(operation, tenant_id)
            if found is not None and not isinstance(found, TrustedScope):
                raise PermissionError("The access resolver returned something other than a TrustedScope")
        if found is not None and found.tenant_id != tenant_id:
            raise PermissionError("The verified identity belongs to another tenant")
        return found


__all__ = ["AccessResolver", "ScopeResolver", "TrustedScope", "governed_identity"]

"""Scope of a question: what may be processed, for whom, under which legal system, and what is not known.

Confidential and personal material is analysed only for a verified identity of the same tenant, whatever mode Governance runs
in.  Jurisdiction is never inferred from language, names or places.
"""
from __future__ import annotations

__version__ = "2.5.0"

from typing import Any, Optional

from src.agents.base.modules.trusted_scope import AccessResolver, TrustedScope

from .legal_types import SENSITIVE, LegalContext, LegalSettings
from .utils.legal_errors import LegalAuthorizationError

_PERSONAL = frozenset({"personal", "pseudonymised", "special_category", "biometric", "criminal_offence"})


class ScopeGuard:
    def __init__(self, access: AccessResolver) -> None:
        self._access = access

    def admit(self, operation: str, tenant: str, handling: str, *, persist: bool = False) -> Optional[TrustedScope]:
        """The verified caller, required for sensitive material and for everything that is stored."""
        try:
            scope = self._access.resolve(operation, tenant)
        except PermissionError as exc:
            raise LegalAuthorizationError("The verified identity does not belong to this tenant", cause=exc) from exc
        if scope is None and (handling in SENSITIVE or persist):
            raise LegalAuthorizationError("Confidential, personal or stored material needs a verified identity", context={"operation": operation, "data_handling": handling})
        if scope is not None and scope.data_class in _PERSONAL and handling not in SENSITIVE:
            raise LegalAuthorizationError("Governance classified this request as personal data, but it was declared otherwise", context={"operation": operation})
        return scope


def jurisdiction_scope(settings: LegalSettings, context: LegalContext) -> dict[str, Any]:
    """Whether conclusions about this jurisdiction are allowed here, with the reason."""
    if context.jurisdiction is None:
        return {"supported": False, "synthetic": False, "status": "missing", "reason": "No jurisdiction was given. It cannot be inferred from language or location."}
    profile = settings.profile(context.jurisdiction)
    if profile is None:
        return {"supported": False, "synthetic": False, "status": "unknown", "reason": f"There is no profile for {context.jurisdiction}."}
    chain = [settings.profile(j) for j in settings.within(context.jurisdiction)]
    if any(p.status == "unvalidated" for p in chain):
        return {"supported": False, "synthetic": False, "status": "unvalidated", "reason": f"The profile for {profile.name} has not been reviewed by a qualified person, so no conclusions are drawn."}
    if (context.data_handling == "synthetic") != (profile.status == "synthetic"):
        return {"supported": False, "synthetic": profile.status == "synthetic", "status": "mismatch", "reason": "Synthetic law applies only to synthetic facts, and the other way round."}
    return {"supported": True, "synthetic": profile.status == "synthetic", "status": profile.status, "reviewed_by": profile.reviewed_by, "reviewed_at": profile.reviewed_at, "reason": None}


def open_points(context: LegalContext) -> list[str]:
    out = []
    if context.event_date is None:
        out.append("On which date did the event take place?")
    if context.assessment_date is None:
        out.append("As of which date should the law be assessed?")
    return out


__all__ = ["ScopeGuard", "jurisdiction_scope", "open_points"]

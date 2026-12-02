"""Public outcome projection for an explicitly authorized evaluation consumer."""

from .negotiation_session import Session


def outcome(session: Session) -> dict:
    agreed = session.status == "simulated_agreement"
    record = {
        "schema": 1,
        "mode": "simulation",
        "status": session.status,
        "config_revision": session.fingerprint,
        "participants": len(session.parties),
        "offers": session.proposals,
        "acceptances": len(session.acceptances),
        "round_limit": session.rounds,
        "partial": bool(agreed and session.offer.outstanding),
        "conditional": bool(agreed and session.offer.conditions),
    }
    return {
        **session.summary(),
        "participants": len(session.parties),
        "agreement": session.offer.projection() if agreed else None,
        "evaluation_record": record,
        "binding": False,
    }

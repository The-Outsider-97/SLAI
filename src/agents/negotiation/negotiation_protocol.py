from copy import deepcopy
from .negotiation_agreement import TermSheet
from .utils.negotiation_errors import ProtocolError
from .utils.negotiation_helpers import fields, identifier, integer


def transition(session, event, window):
    """Simulated round-robin proposers; acceptance explicitly references the latest offer."""
    if session.status != "open":
        raise ProtocolError("Session has ended")
    kind = event.get("kind") if isinstance(event, dict) else None
    extra = {"offer": ["terms"], "accept": ["offer_revision"], "withdraw": []}
    if not isinstance(kind, str) or kind not in extra:
        raise ProtocolError("Unsupported event")
    fields(event, ["kind", "party", *extra[kind]], ["conditions"] if kind == "offer" else [])
    party = identifier(event["party"])
    if party not in session.parties:
        raise ProtocolError("Unknown simulated party")
    if kind == "withdraw":
        session.status = "withdrawn"
    elif kind == "accept":
        revision = integer(event["offer_revision"], 1, session.revision)
        if session.offer_revision != revision or party in session.acceptances:
            raise ProtocolError("Stale or duplicate simulated acceptance")
        session.acceptances.add(party)
        if len(session.acceptances) == len(session.parties):
            session.status = "simulated_agreement"
    else:
        if session.proposals >= session.rounds or party != session.next_party:
            raise ProtocolError("Round or turn unavailable")
        sheet = TermSheet.parse(session.domain, event)
        session.offer = sheet
        session.offer_revision = session.revision + 1
        session.proposer = party
        # The proposer explicitly proposed these exact terms.
        session.acceptances = {party}
        session.proposals += 1
        recent = session.observations.setdefault(party, [])
        if not sheet.outstanding and not sheet.conditions:
            recent.append(sheet.terms)
        del recent[:-window]
    session.events.append(deepcopy(event))
    session.revision += 1

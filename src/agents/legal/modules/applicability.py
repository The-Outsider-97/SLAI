"""Whether a provision applies to an event: place, enactment, time, repeal, annulment and transitional rules.

Repeal ends a provision from its effective date; annulment can reach back (Governatori & Rotolo 2010).  Which law applies is
judged for the *event* date with what was known on the *assessment* date.  Missing dates give ``undetermined``.
"""
from __future__ import annotations

__version__ = "2.5.0"

from typing import Any

from ..legal_types import NOT_ENACTED, Authority, LegalContext, LegalSettings


class Applicability:
    def __init__(self, settings: LegalSettings) -> None:
        self._s = settings

    def assess(self, authority: Authority, context: LegalContext) -> dict[str, Any]:
        """``applicable`` with the governing version, ``not_applicable`` or ``undetermined``, always with reasons."""
        reasons: list[str] = []
        version, status = None, None
        if authority.kind in NOT_ENACTED:
            status = "not_applicable"
            reasons.append(f"a {authority.kind.replace('_', ' ')} binds nobody unless it was enacted")
        if context.jurisdiction is None:
            status = status or "undetermined"
            reasons.append("no jurisdiction was given")
        elif authority.jurisdiction not in self._s.within(context.jurisdiction):
            status = status or "not_applicable"
            reasons.append(f"the source belongs to {authority.jurisdiction}, not to {context.jurisdiction}")
        if status is None:
            status, version, more = self._time(authority, context)
            reasons += more
        limits = self._limits(authority, context)
        return {"authority_id": authority.authority_id, "status": status, "version": version, "reasons": reasons, "limitations": limits}

    @staticmethod
    def _time(authority: Authority, context: LegalContext) -> tuple[str, Any, list[str]]:
        event, today = context.event_date, context.assessment_date
        if event is None or today is None:
            return "undetermined", None, ["the event date and the assessment date are both needed"]
        for e in authority.events:
            if e["decided_on"] > today:
                continue                                # not known on the assessment date
            if e["type"] == "repeal" and e["effective_from"] <= event:
                return "not_applicable", None, [f"repealed with effect from {e['effective_from']}"]
            if e["type"] == "annulment":
                if (e["retroactive_to"] or e["effective_from"]) <= event:
                    return "not_applicable", None, [f"annulled with effect from {e['retroactive_to'] or e['effective_from']}"]
                if e["retroactive_to"] is None:
                    return "undetermined", None, [f"annulled on {e['decided_on']}, but it is not stated whether that reaches back to {event}"]
        for t in authority.transitional:
            if event < t["events_before"]:
                return "applicable", t["version"], [f"transitional rule: events before {t['events_before']} stay under version {t['version']} ({t['source']})"]
        if any(v.in_force_from is None for v in authority.versions):
            return "undetermined", None, ["the date of entry into force is not given for every version"]
        known = [v for v in authority.versions if v.published_on is None or v.published_on <= today]
        current = [v for v in known if v.in_force_from is not None and v.in_force_from <= event and (v.in_force_to is None or event < v.in_force_to)]
        if len(current) > 1:
            return "undetermined", None, ["more than one version is in force on the event date: " + ", ".join(sorted(v.version for v in current))]
        if not current:
            return "not_applicable", None, [f"no version was in force on {event}"]
        note = f"version {current[0].version} was in force on {event}"
        return ("undetermined", current[0].version, [note, "the event lies after the assessment date; the law may still change"]) if event > today else ("applicable", current[0].version, [note])

    def _limits(self, authority: Authority, context: LegalContext) -> list[str]:
        out = []
        if authority.translation:
            out.append("the text is a translation; the original governs")
        if authority.retrieved_on is None:
            out.append("it is not stated when this source was retrieved")
        elif context.assessment_date is not None:
            age = (context.assessment_date - authority.retrieved_on).days
            if age > self._s.evidence.max_source_age_days:
                out.append(f"the source was retrieved {age} days before the assessment date and may be out of date")
            elif age < 0:
                out.append("the source was retrieved after the assessment date")
        if authority.publisher is None:
            out.append("the publisher is not stated, so it cannot be told whether this is an official text")
        return out


__all__ = ["Applicability"]

"""Domain outcome metrics, explanations, uncertainty and evidence references.

Scope is deliberately narrow: it measures *one negotiation* from the session's own record.  It is not
a general evaluation engine -- independent performance evaluation belongs to the Evaluation agent
and the benchmark harness; this module only produces the redacted, validated record they can consume.

Valuation of a no-deal outcome is explicit and never hidden: the declared BATNA when present, zero
otherwise (``valued_as`` says which).  The Nash/Pareto gap is reported only when the caller supplies
the counterpart profiles as *known ground truth* (a simulation or a consented mediation); it is never
estimated from beliefs.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Mapping
from typing import Any

from .modules.bargaining_engine import BargainingEngine
from .modules.preference_model import PreferenceModel
from .negotiation_session import NegotiationSession
from .negotiation_types import AgreementState, NegotiationSettings, SessionStatus
from .utils.negotiation_helpers import EPSILON, digest

LEARNING_SCHEMA = "slai.negotiation.outcome.v1"


class OutcomeAnalyzer:
    def __init__(self, settings: NegotiationSettings, bargaining: BargainingEngine) -> None:
        self._cfg = settings.analysis
        self._acceptance = settings.strategy.acceptance
        self._settings = settings
        self._bargaining = bargaining

    # ------------------------------------------------------------------ outcome value
    @staticmethod
    def _agreed_terms(session: NegotiationSession) -> Mapping[str, Any] | None:
        offer = session.current_offer
        if session.status is SessionStatus.AGREED and offer is not None and offer.complete:
            return offer.terms
        return None

    def analyze(self, session: NegotiationSession, *, truth: Mapping[str, PreferenceModel] | None = None) -> dict[str, Any]:
        prefs = session.prefs
        terms = self._agreed_terms(session)
        report: dict[str, Any] = {
            "session_id": session.session_id,
            "status": session.status.value,
            "close_reason": session.close_reason,
            "rounds": session.round,
            "max_rounds": session.max_rounds,
            "offers_recorded": len(session.offer_log),
            "agreement": None if session.agreement is None else {"kind": session.agreement.kind, "state": session.agreement.state.value},
        }
        evidence = [f"session:{session.session_id}", f"config:{session.settings.revision}", f"domain:{session.domain.fingerprint[:16]}"]
        evidence += [f"offer:{entry['digest'][:16]}" for entry in list(session.offer_log)[-self._cfg.explanation_limit:]]
        if session.agreement is not None:
            evidence.append(f"agreement:{session.agreement.digest[:16]}")
        report["evidence_refs"] = evidence
        caveats = ["advisory analysis; not a legal determination"]
        if prefs is None or not prefs.complete or session.self_party is None:
            report["own"] = None
            caveats.append("own utility not evaluated: no complete own preference profile")
        else:
            report["own"] = self._own(session, prefs, terms)
            if not prefs.confirmed:
                caveats.append("own preferences are estimates, not confirmed by the user")
        if session.status is SessionStatus.OPEN:
            caveats.append("session is still open; values are provisional")
        for party, model in session.opponents.items():
            estimate = model.estimate()
            report.setdefault("counterpart_beliefs", {})[party] = estimate.summary()
            if not estimate.usable:
                caveats.append(f"no usable belief about {party}: insufficient evidence")
        if truth:
            report["ground_truth"] = self._ground_truth(session, terms, truth)
            caveats.append("gap metrics use caller-supplied counterpart profiles as ground truth")
        report["uncertainty"] = caveats
        report["explanation"] = self._explain(session)
        return report

    def _own(self, session: NegotiationSession, prefs: PreferenceModel, terms: Mapping[str, Any] | None) -> dict[str, Any]:
        floor, source = prefs.floors(respect_batna=self._acceptance.respect_batna)
        trajectory = [round(prefs.utility(e["terms"]), 6) for e in session.offer_log if e["proposer"] == session.self_party and set(e["terms"]) == set(prefs.domain.names)]
        if terms is not None:
            utility, valued = prefs.utility(terms), "agreement"
        elif session.status is SessionStatus.OPEN:
            utility, valued = None, "unresolved"
        elif prefs.batna is not None:
            utility, valued = prefs.batna, "batna"
        else:
            utility, valued = 0.0, "zero_assumed"
        return {
            "utility": utility,
            "valued_as": valued,
            "floor": floor,
            "floor_source": source,
            "individually_rational": None if utility is None else bool(valued != "agreement" or utility + EPSILON >= floor),
            "concession_trajectory": trajectory,
        }

    def _ground_truth(self, session: NegotiationSession, terms: Mapping[str, Any] | None, truth: Mapping[str, PreferenceModel]) -> dict[str, Any]:
        ordered = [truth[p] for p in sorted(truth)]
        seed = session.seed
        nash = self._bargaining.nash(ordered, seed=seed)
        front = self._bargaining.pareto_front(ordered, seed=seed)
        out: dict[str, Any] = {"parties": sorted(truth), "nash": nash.projection(), "frontier_points": len(front.points), "frontier_truncated": front.truncated, "exhaustive": front.exhaustive}
        if terms is not None:
            achieved = tuple(p.utility(terms) for p in ordered)
            out["achieved"] = list(achieved)
            out["dominated_by_frontier"] = any(
                all(f >= a - EPSILON for f, a in zip(point.utilities, achieved)) and any(f > a + EPSILON for f, a in zip(point.utilities, achieved))
                for point in front.points
            )
            if nash.terms is not None:
                out["nash_gap"] = [n - a for n, a in zip(nash.utilities, achieved)]
        return out

    def _explain(self, session: NegotiationSession) -> list[str]:
        lines: list[str] = []
        for item in list(session.history)[-self._cfg.explanation_limit:]:
            detail = f" v{item['version']}" if "version" in item else ""
            lines.append(f"{item['event']}{detail}" + (f" by {item['party']}" if item.get("party") else ""))
        return lines

    # ------------------------------------------------------------------ learning hand-off
    def learning_record(self, session: NegotiationSession, report: Mapping[str, Any]) -> dict[str, Any] | None:
        """Redacted, bucketed outcome record for shared Learning/Adaptive/Evaluation. Contains no terms, names or exact utilities."""
        if not self._cfg.emit_learning_records or not session.status.terminal:
            return None
        width = self._cfg.utility_bucket_width
        own = report.get("own") or {}
        utility = own.get("utility")
        agreement = report.get("agreement")
        return {
            "schema": LEARNING_SCHEMA,
            "session_ref": digest({"s": session.session_id, "t": session.tenant_id})[:20],
            "mode": session.mode.value,
            "outcome": session.status.value,
            "agreement_state": None if agreement is None else agreement["state"],
            "committed": bool(agreement and agreement["state"] == AgreementState.COMMITTED.value),
            "rounds": session.round,
            "max_rounds": session.max_rounds,
            "parties": len(session.parties),
            "issues": len(session.domain.names),
            "own_utility_bucket": None if utility is None else round((utility // width) * width, 6),
            "valued_as": own.get("valued_as"),
            "individually_rational": own.get("individually_rational"),
            "bidding_default": self._settings.strategy.bidding.default,
            "acceptance_default": self._settings.strategy.acceptance.default,
            "config_revision": session.settings.revision,
        }


__all__ = ["LEARNING_SCHEMA", "OutcomeAnalyzer"]

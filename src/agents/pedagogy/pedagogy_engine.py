"""Single entry point of the Pedagogy subsystem: one bounded operation per call.

The engine loads and validates the subsystem's own configuration, pins it in each session, and works on a copy of the session
that replaces the old one only after it was stored.  Nothing runs between calls.  Who the learner is comes from a verified
identity, never from the request; without one a session is anonymous and disappears with this engine.
"""
from __future__ import annotations

__version__ = "2.5.0"

import copy
import time

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from threading import RLock
from typing import Any, Optional, Protocol

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]
from src.agents.base.modules.trusted_scope import AccessResolver, ScopeResolver, TrustedScope

from . import pedagogy_session as sessions
from .modules.assessment_engine import AssessmentEngine, DomainPort, GraderPort
from .modules.exercise_designer import ExerciseDesigner, ItemRegistryPort
from .modules.instructional_strategy import InstructionalStrategy
from .modules.learner_model import LearnerModel, empty_state
from .modules.misconception_analysis import MisconceptionAnalyzer
from .modules.review_scheduler import ReviewScheduler
from .pedagogy_analysis import progress
from .pedagogy_curriculum import Curriculum
from .pedagogy_memory import PedagogyMemory
from .pedagogy_types import MODES, Exercise, PedagogySettings, RuntimeLimits
from .utils.config_loader import load_global_config, reload_config
from .utils.pedagogy_errors import PedagogyAccessError, PedagogyDependencyError, PedagogyLimitError, PedagogyStateError, PedagogyValidationError
from .utils.pedagogy_helpers import check, digest

logger = get_logger("Pedagogy Engine")
printer = PrettyPrinter()

_MUTATION = ("session_id", "tenant_id", "expected_revision")


class ExplainerPort(Protocol):
    """Explanations with their sources: ``{"text", "sources"}`` or ``None``."""

    def explain(self, goal: str) -> Optional[Mapping[str, Any]]: ...


class KnowledgeExplainer:
    """Explanations from the Knowledge agent's public index, returned as found and with their document id."""

    def __init__(self, knowledge: Any, *, min_score: float = 0.2, max_chars: int = 2000) -> None:
        if not callable(getattr(knowledge, "retrieve", None)):
            raise PedagogyDependencyError("Knowledge binding lacks retrieve()")
        self._knowledge, self._min, self._max = knowledge, min_score, max_chars

    def explain(self, goal: str) -> Optional[Mapping[str, Any]]:
        found = [(score, doc) for score, doc in self._knowledge.retrieve(goal, k=1) if score >= self._min]
        return None if not found else {"text": str(found[0][1]["text"])[: self._max], "sources": [str(found[0][1].get("doc_id"))]}


@dataclass(frozen=True)
class _Kit:
    """Components built for one settings revision."""

    settings: PedagogySettings
    model: LearnerModel
    strategy: InstructionalStrategy
    assess: AssessmentEngine
    design: ExerciseDesigner


class PedagogyEngine:
    def __init__(self, *, limits: Optional[RuntimeLimits] = None, settings: Optional[PedagogySettings] = None, memory_store: Any = None, clock: Callable[[], float] = time.time) -> None:
        """``settings`` is for hosts and tests that hold a validated snapshot; by default the subsystem loads its own file."""
        self._limits = limits
        self._s = settings or PedagogySettings.from_mapping(load_global_config(), limits)
        self._clock, self._lock = clock, RLock()
        self._sessions: dict[tuple[str, str], dict[str, Any]] = {}
        self._locks: dict[tuple[str, str], RLock] = {}
        self._kits: dict[str, _Kit] = {}
        self._access, self._memory = AccessResolver(), PedagogyMemory(self._s, memory_store)
        self._domain: Optional[DomainPort] = None
        self._items: Optional[ItemRegistryPort] = None
        self._grader: Optional[GraderPort] = None
        self._explainer: Optional[ExplainerPort] = None
        logger.info("Pedagogy engine ready | config=%s | calibration=%s", self._s.revision, self._s.knowledge_tracing.calibration)

    def bind_trusted_runtime(self, *, memory_store: Any = None, domain: Optional[DomainPort] = None, items: Optional[ItemRegistryPort] = None, grader: Optional[GraderPort] = None,
                             explainer: Optional[ExplainerPort] = None, access: Optional[ScopeResolver] = None) -> None:
        """Called by the composition root only. A service that is not given keeps its current binding."""
        for name, port, method in (("domain", domain, "solve"), ("items", items, "is_reviewed"), ("grader", grader, "grade"), ("explainer", explainer, "explain")):
            if port is not None and not callable(getattr(port, method, None)):
                raise PedagogyDependencyError("A bound service lacks the required interface", context={"service": name})
        with self._lock:
            self._domain, self._items, self._grader, self._explainer = domain or self._domain, items or self._items, grader or self._grader, explainer or self._explainer
            if access is not None:
                self._access = AccessResolver(access)
            if memory_store is not None:
                self._memory = PedagogyMemory(self._s, memory_store)
            self._kits.clear()

    @property
    def settings(self) -> PedagogySettings:
        return self._s

    def reload(self) -> str:
        """Read the configuration again for new sessions. A faulty file raises and changes nothing."""
        self._s = PedagogySettings.from_mapping(reload_config(), self._limits)
        return self._s.revision

    def _kit(self, settings: PedagogySettings) -> _Kit:
        with self._lock:
            kit = self._kits.get(settings.revision)
            if kit is None:
                kit = _Kit(settings, LearnerModel(settings), InstructionalStrategy(settings), AssessmentEngine(settings, self._grader), ExerciseDesigner(settings, self._domain, self._items))
                self._kits[settings.revision] = kit
            return kit

    # ------------------------------------------------------------------ access
    def _request(self, request: Any, required: Iterable[str], optional: Iterable[str] = ()) -> dict[str, Any]:
        check.canonical(request, "request", self._s.limits.max_request_bytes)
        return check.fields(request, required, optional, "request")

    def _who(self, operation: str, tenant: str) -> Optional[TrustedScope]:
        try:
            return self._access.resolve(operation, tenant)
        except PermissionError as exc:
            raise PedagogyAccessError("The verified identity does not belong to this tenant", cause=exc) from exc

    def _open(self, operation: str, d: Mapping[str, Any]) -> tuple[tuple[str, str], RLock]:
        """A session of this tenant and, when it has a learner, of this learner; anything else looks unknown."""
        tenant, key = check.identifier(d["tenant_id"], "tenant_id"), (d["tenant_id"], check.identifier(d["session_id"], "session_id"))
        who = self._who(operation, tenant)
        with self._lock:
            session = self._sessions.get(key) or self._memory.session(*key)
            if session is None or (session["principal"] is not None and (who is None or who.principal_id != session["principal"])):
                raise PedagogyStateError("Unknown session")
            self._sessions.setdefault(key, session)
            return key, self._locks.setdefault(key, RLock())

    def _read(self, operation: str, d: Mapping[str, Any]) -> tuple[dict[str, Any], _Kit]:
        key, lock = self._open(operation, d)
        with lock:
            session = copy.deepcopy(self._held(key))
        return session, self._kit(PedagogySettings.from_mapping(session["settings"]))

    def _held(self, key: tuple[str, str]) -> dict[str, Any]:
        session = self._sessions.get(key)
        if session is None:
            raise PedagogyStateError("Unknown session")
        return session

    def _mutate(self, operation: str, d: Mapping[str, Any], action: Callable[[dict[str, Any], _Kit, float], dict[str, Any]], *, status: str = "active", key_field: str = "idempotency_key") -> dict[str, Any]:
        """One change: replay check, revision check, action on a copy, store, publish."""
        key, lock = self._open(operation, d)
        idem = None if d.get(key_field) is None else check.text(d[key_field], key_field, 128)
        fingerprint = digest([operation, {k: v for k, v in d.items() if k not in (key_field, "expected_revision")}])
        with lock:
            before = self._held(key)
            reply = sessions.replayed(before, idem, fingerprint)
            if reply is not None:
                return reply
            now = self._clock()
            if status != "any":
                sessions.require(before, now, status=status)
            sessions.check_revision(before, check.integer(d["expected_revision"], 1, 2 ** 53, "expected_revision"))
            session = copy.deepcopy(before)
            result = action(session, self._kit(PedagogySettings.from_mapping(session["settings"])), now)
            session["revision"] = before["revision"] + 1
            result = {**result, "session": sessions.view(session), "summary": self._summary(session)}
            sessions.remember(session, idem, fingerprint, result, self._s.limits.max_idempotency_keys)
            if session["persist"]:
                self._memory.save(session)
            self._sessions[key] = session
            return copy.deepcopy(result)

    @staticmethod
    def _summary(session: Mapping[str, Any]) -> dict[str, Any]:
        return {"session_id": session["session_id"], "status": session["status"], "revision": session["revision"], "attempts": session["attempts"]}

    # ------------------------------------------------------------------ curriculum and exercises
    def _exercises(self, raw: Any, curriculum: Optional[Curriculum], kit: _Kit) -> dict[str, dict[str, Any]]:
        """Parsed exercises by reference, each with how its key was verified."""
        out: dict[str, dict[str, Any]] = {}
        end = time.monotonic() + kit.settings.limits.timeout_seconds        # every key is computed again, by another agent
        for item in check.sequence(raw, 0, kit.settings.limits.max_exercises, "exercises"):
            if time.monotonic() > end:
                raise PedagogyLimitError("Checking the exercises exceeded the time limit", context={"checked": len(out)})
            x, basis = kit.design.verify(Exercise.from_mapping(item, kit.settings.limits.max_text_chars))
            if curriculum is not None and not set(x.competency_ids) <= curriculum.items.keys():
                raise PedagogyValidationError("An exercise refers to an unknown competency", context={"item_id": x.item_id})
            if x.ref in out:
                raise PedagogyValidationError("Exercises need distinct identifiers", context={"item_id": x.item_id})
            out[x.ref] = {"exercise": x.to_dict(), "verified": basis}
        return out

    @staticmethod
    def _load(row: Mapping[str, Any], kit: _Kit) -> Exercise:
        return Exercise.from_mapping(row["exercise"], kit.settings.limits.max_text_chars)

    def _by_skill(self, rows: Mapping[str, Mapping[str, Any]], kit: _Kit, exclude: Iterable[str] = (), *, verified_only: bool = True) -> dict[str, list[Exercise]]:
        out: dict[str, list[Exercise]] = {}
        skip = set(exclude)
        for ref, row in rows.items():
            if ref in skip or (verified_only and row["verified"] == "unverified"):
                continue
            x = self._load(row, kit)
            if x.shows is not None:
                out.setdefault(x.shows, []).append(x)
        return out

    def build_curriculum(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Order towards the goals, and where verified exercises are missing."""
        d = self._request(request, ("curriculum",), ("exercises", "tenant_id"))
        kit, curriculum = self._kit(self._s), Curriculum.parse(d["curriculum"], self._s)
        rows = self._exercises(d.get("exercises", ()), curriculum, kit)
        gaps = curriculum.gaps(self._by_skill(rows, kit), max(self._s.evidence.min_independent, self._s.evidence.min_distinct_items))
        return {"disposition": "partial" if gaps else "complete", "curriculum_revision": curriculum.revision, "order": list(curriculum.order), "goals": list(curriculum.goals),
                "steps": [{"competency_id": c, "goal": curriculum.items[c].goal, "prerequisites": list(curriculum.items[c].prerequisites)} for c in curriculum.order],
                "not_needed": sorted(set(curriculum.items) - set(curriculum.order)), "gaps": gaps, "unverified_exercises": sorted(r for r, v in rows.items() if v["verified"] == "unverified")}

    def design_exercise(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """For the host or teacher: the result holds the key. Learners get exercises through ``next_intervention``."""
        d = self._request(request, ("blueprint",), ("tenant_id",))
        x = self._kit(self._s).design.design(d["blueprint"])
        return {"exercise": x.to_dict(), "verified": "computed", "learner_view": x.public()}

    # ------------------------------------------------------------------ sessions
    def create_session(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, ("curriculum", "tenant_id"), ("exercises", "mode", "persist", "retention_goal_days", "accommodations"))
        tenant, persist = check.identifier(d["tenant_id"], "tenant_id"), check.boolean(d.get("persist", False), "persist")
        who, kit = self._who("create_session", tenant), self._kit(self._s)
        if persist and who is None:
            raise PedagogyAccessError("Learner records are stored only for a verified identity")
        if persist and not self._memory.enabled:
            raise PedagogyDependencyError("No protected store is bound, so nothing can be stored")
        curriculum = Curriculum.parse(d["curriculum"], self._s)
        rows, now = self._exercises(d.get("exercises", ()), curriculum, kit), self._clock()
        goal = None if d.get("retention_goal_days") is None else check.number(d["retention_goal_days"], 1.0, 3650.0, "retention_goal_days")
        wishes = [check.text(a, "accommodation", 300) for a in check.sequence(d.get("accommodations", ()), 0, 20, "accommodations")]
        principal = who.principal_id if who is not None else None
        states = {} if not persist or principal is None else {k: v for k, v in self._memory.states(tenant, principal).items() if k in curriculum.items}
        session = sessions.new_session(self._s, tenant, principal, check.one_of(d.get("mode", MODES[0]), MODES, "mode"), curriculum.to_dict(), rows, now=now, persist=persist, retention_goal_days=goal,
                                       accommodations=wishes, states=states)
        with self._lock:
            self._drop_expired(now)
            if len(self._sessions) >= self._s.limits.max_sessions:
                raise PedagogyLimitError("Too many open sessions")
            if persist and principal is not None:
                self._memory.make_room(tenant, principal, now)
                self._memory.save(session)
            self._sessions[(tenant, session["session_id"])] = session
        logger.info("Session created | stored=%s | competencies=%d | exercises=%d", persist, len(curriculum.order), len(rows))
        unverified = sorted(r for r, v in rows.items() if v["verified"] == "unverified")
        return {"disposition": "partial" if unverified else "complete", "session": sessions.view(session), "summary": self._summary(session), "order": list(curriculum.order), "unverified_exercises": unverified,
                "earlier_evidence": sorted(states)}

    def _drop_expired(self, now: float) -> None:
        for key in [k for k, s in self._sessions.items() if s["expires_at"] <= now]:
            self._sessions.pop(key, None)
            self._locks.pop(key, None)

    def get_status(self, request: Mapping[str, Any]) -> dict[str, Any]:
        session, _ = self._read("get_status", self._request(request, ("session_id", "tenant_id")))
        return {"session": sessions.view(session), "accommodations": session["accommodations"], "expired": self._clock() >= session["expires_at"], "summary": self._summary(session)}

    def _switch(self, operation: str, request: Mapping[str, Any], source: str, target: str) -> dict[str, Any]:
        d = self._request(request, _MUTATION, ("idempotency_key",))

        def act(session: dict[str, Any], kit: _Kit, now: float) -> dict[str, Any]:
            session["status"] = target
            sessions.log(session, target, now, kit.settings.limits.max_history)
            return {}
        return self._mutate(operation, d, act, status=source)

    def pause_session(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return self._switch("pause_session", request, "active", "paused")

    def resume_session(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return self._switch("resume_session", request, "paused", "active")

    def close_session(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """End the session; an independent assessment now shows its results."""
        d = self._request(request, _MUTATION, ("idempotency_key",))

        def act(session: dict[str, Any], kit: _Kit, now: float) -> dict[str, Any]:
            if session["status"] == "closed":
                raise PedagogyStateError("The session is already closed")
            session["status"], session["current"] = "closed", None
            sessions.log(session, "closed", now, kit.settings.limits.max_history)
            results = [{k: h[k] for k in ("item_id", "score", "counted")} for h in session["history"] if h["event"] == "answer"]
            return {"results": results, "progress": progress(self._curriculum(session, kit), session["states"], kit.model)}
        return self._mutate("close_session", d, act, status="any")

    # ------------------------------------------------------------------ tutoring
    @staticmethod
    def _curriculum(session: Mapping[str, Any], kit: _Kit) -> Curriculum:
        return Curriculum.parse(session["curriculum"], kit.settings)

    def assess_learner(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Queue one verified exercise for each competency nothing is known about, in curriculum order."""
        d = self._request(request, _MUTATION, ("idempotency_key", "max_items"))
        limit = check.integer(d.get("max_items", 10), 1, 100, "max_items")

        def act(session: dict[str, Any], kit: _Kit, now: float) -> dict[str, Any]:
            curriculum, states = self._curriculum(session, kit), session["states"]
            pool = self._by_skill(session["exercises"], kit, self._used(session))
            unknown = [c for c in curriculum.order if kit.model.report(c, states.get(c))["status"] == "unknown"]
            chosen = [(c, min(pool[c], key=lambda x: (abs(x.difficulty - 3), x.item_id)).ref) for c in unknown if pool.get(c)][:limit]
            session["queue"] = [ref for _, ref in chosen]
            without = [c for c in unknown if not pool.get(c)]
            return {"disposition": "partial" if without else "complete", "queued": [c for c, _ in chosen], "without_exercise": without, "unknown": len(unknown)}
        return self._mutate("assess_learner", d, act)

    @staticmethod
    def _used(session: Mapping[str, Any]) -> set[str]:
        return {ref for s in session["states"].values() for ref in s["items"]} | {h["ref"] for h in session["history"] if h["event"] in ("answer", "skipped")}

    def next_intervention(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, _MUTATION, ("idempotency_key", "competency_id", "skip"))

        def act(session: dict[str, Any], kit: _Kit, now: float) -> dict[str, Any]:
            curriculum, states = self._curriculum(session, kit), session["states"]
            if session["current"] is not None:
                if not check.boolean(d.get("skip", False), "skip"):
                    raise PedagogyStateError("The current exercise is not finished; answer it or skip it")
                sessions.log(session, "skipped", now, kit.settings.limits.max_history, ref=session["current"]["ref"])
                session["current"] = None
            chosen = None if d.get("competency_id") is None else check.identifier(d["competency_id"], "competency_id")
            if chosen is not None and chosen not in curriculum.order:
                raise PedagogyValidationError("The chosen competency is not part of this curriculum")
            while session["queue"] and chosen is None:
                ref, session["queue"] = session["queue"][0], session["queue"][1:]
                if ref not in self._used(session):
                    x = self._load(session["exercises"][ref], kit)
                    return self._serve(session, {"action": "diagnose", "competency_id": x.shows, "exercise": x, "reasons": ["Queued by the diagnostic assessment."], "without_content": []}, curriculum, now)
            reports = {c: kit.model.report(c, states.get(c)) for c in curriculum.order}
            shown = {c for c, r in reports.items() if r["status"] == "demonstrated"}
            due = [r["competency_id"] for r in ReviewScheduler.due({c: s["review"] for c, s in states.items() if s["review"]}, now) if r["competency_id"] in shown]
            explained = {c for c in curriculum.order if curriculum.items[c].explanation is not None or self._explainer is not None}
            decision = kit.strategy.decide(order=curriculum.order, ready=curriculum.ready(shown), statuses={c: r["status"] for c, r in reports.items()}, states=states, due=due,
                                           unused=self._by_skill(session["exercises"], kit, self._used(session)), explained=explained, mode=session["mode"], chosen=chosen)
            if chosen is not None and chosen not in curriculum.ready(shown):
                decision["reasons"].append("Not all prerequisites were shown yet.")
            if decision["action"] == "teach":
                return self._teach(session, decision, curriculum, kit, now)
            return self._serve(session, decision, curriculum, now)
        return self._mutate("next_intervention", d, act)

    def _serve(self, session: dict[str, Any], decision: dict[str, Any], curriculum: Curriculum, now: float) -> dict[str, Any]:
        x, cid = decision.pop("exercise"), decision["competency_id"]
        if x is not None:
            sessions.present(session, x.ref, decision["action"], now)
        return {"disposition": "partial" if decision["action"] == "needs_content" else "complete", **decision, "goal": curriculum.items[cid].goal if cid else None, "exercise": None if x is None else x.public(),
                "help_available": x is not None and session["mode"] == "guided_practice" and bool(x.hints)}

    def _teach(self, session: dict[str, Any], decision: dict[str, Any], curriculum: Curriculum, kit: _Kit, now: float) -> dict[str, Any]:
        cid = decision["competency_id"]
        c = curriculum.items[cid]
        found: Optional[Mapping[str, Any]] = {"text": c.explanation, "sources": [c.source] if c.source else []} if c.explanation else None
        if found is None and self._explainer is not None:
            try:
                found = self._explainer.explain(c.goal)
            except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                logger.warning("Explanation service failed | type=%s", type(exc).__name__)
        state = session["states"].get(cid) or empty_state(kit.settings.tracing.prior)
        session["states"][cid] = {**state, "teaching_steps": state["teaching_steps"] + 1, "last_practice": now}
        sessions.log(session, "taught", now, kit.settings.limits.max_history, competency_id=cid)
        decision.pop("exercise")
        if found is None or not found.get("text"):
            return {"disposition": "partial", **decision, "action": "needs_content", "goal": c.goal, "exercise": None, "explanation": None, "sources": []}
        return {"disposition": "complete", **decision, "goal": c.goal, "exercise": None, "explanation": found["text"], "sources": list(found.get("sources", ()))}

    def request_hint(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The next hint. In an independent assessment only as an accommodation; the attempt then counts as assisted."""
        d = self._request(request, (*_MUTATION, "item_id"), ("idempotency_key", "accommodation"))

        def act(session: dict[str, Any], kit: _Kit, now: float) -> dict[str, Any]:
            held = sessions.current(session, d["item_id"])
            if session["mode"] == "independent_assessment" and not check.boolean(d.get("accommodation", False), "accommodation"):
                raise PedagogyStateError("There are no hints in an independent assessment, except as an accommodation")
            x = self._load(session["exercises"][held["ref"]], kit)
            available = x.hints[: kit.settings.tutoring.max_hints]
            if held["hints"] >= len(available):
                return {"hint": None, "remaining": 0, "assisted": held["hints"] > 0}
            session["current"] = {**held, "hints": held["hints"] + 1}
            return {"hint": available[held["hints"]], "remaining": len(available) - held["hints"] - 1, "assisted": True}
        return self._mutate("request_hint", d, act)

    def submit_response(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Score one answer. ``attempt_id`` makes a repeated submission return the first result instead of counting twice."""
        d = self._request(request, (*_MUTATION, "item_id", "attempt_id", "response"))

        def act(session: dict[str, Any], kit: _Kit, now: float) -> dict[str, Any]:
            held = sessions.current(session, d["item_id"])
            row = session["exercises"][held["ref"]]
            x, curriculum = self._load(row, kit), self._curriculum(session, kit)
            sessions.count_attempt(session, kit.settings)
            outcome = kit.assess.score(x, d["response"])
            assessment, assisted = session["mode"] == "independent_assessment", held["hints"] > 0
            tries = held["tries"] + int(outcome["score"] is not None)
            last = assessment or tries >= kit.settings.tutoring.max_attempts_per_exercise
            finished = outcome["score"] == 1.0 or (outcome["score"] is not None and last)
            cid = x.shows or x.competency_ids[0]
            state = session["states"].get(cid) or empty_state(kit.settings.tracing.prior)
            estimate, counted, why = state["p"], False, None
            hypotheses: list[dict[str, Any]] = []
            if outcome["score"] is not None and outcome["score"] < 1.0:
                found = MisconceptionAnalyzer.candidates(x, d["response"], kit.assess.same_answer)
                hypotheses = MisconceptionAnalyzer.explain(found, estimate)
                state = MisconceptionAnalyzer.record(state, found, x)
            if not held["counted"] and (outcome["score"] is not None or assessment):
                right, why = kit.model.eligibility(x, row["verified"] != "unverified", assisted, outcome, state)
                state = kit.model.observe(state, x, right, why, outcome, now, feedback=not assessment, goal_days=session["retention_goal_days"])
                counted = right is not None
                if right and x.probes is not None:
                    state = MisconceptionAnalyzer.resolved(state, x)
            elif held["counted"]:
                why = "repeated"
            session["states"][cid] = state
            done = finished or (assessment and outcome["score"] is None)
            sessions.log(session, "answer", now, kit.settings.limits.max_history, item_id=x.item_id, ref=x.ref, score=outcome["score"], assisted=assisted, counted=counted, response_digest=digest(d["response"]))
            session["current"] = None if done else {**held, "tries": tries, "counted": held["counted"] or outcome["score"] is not None}
            base = {"disposition": "complete" if outcome["score"] is not None else "partial", "item_id": x.item_id, "finished": done}
            if assessment:
                return {**base, "disposition": "complete", "score": None, "counts_as_evidence": None, "not_counted_because": None, "feedback": {"message": kit.assess.recorded()}, "hypotheses": [], "worked_solution": None}
            reveal = done and outcome["score"] is not None and outcome["score"] < 1.0
            return {**base, "score": outcome["score"], "evaluator": outcome["evaluator"], "assisted": assisted, "counts_as_evidence": counted, "not_counted_because": None if why is None else kit.assess.not_counted(why),
                    "feedback": kit.assess.feedback(curriculum.items[cid].goal, outcome, assisted=assisted, last_try=reveal, hypotheses=hypotheses), "hypotheses": hypotheses,
                    "worked_solution": (x.worked_solution or None) if done else None, "competency": kit.model.report(cid, state)}
        return self._mutate("submit_response", d, act, key_field="attempt_id")

    # ------------------------------------------------------------------ progress and records
    def get_progress(self, request: Mapping[str, Any]) -> dict[str, Any]:
        session, kit = self._read("get_progress", self._request(request, ("session_id", "tenant_id")))
        if session["mode"] == "independent_assessment" and session["status"] != "closed":
            raise PedagogyStateError("Results of an independent assessment are shown after it is closed")
        return {**progress(self._curriculum(session, kit), session["states"], kit.model), "summary": self._summary(session)}

    def get_due_reviews(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = self._request(request, ("session_id", "tenant_id"), ("horizon_days",))
        session, _ = self._read("get_due_reviews", d)
        horizon = check.number(d.get("horizon_days", 0.0), 0.0, 3650.0, "horizon_days")
        rows = ReviewScheduler.due({c: s["review"] for c, s in session["states"].items() if s["review"]}, self._clock(), horizon)
        return {"reviews": rows, "count": len(rows), "note": "Proposals only; nothing was scheduled and nobody was notified.", "summary": self._summary(session)}

    def delete_learner_data(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Erase everything held here about the verified caller. A request cannot name somebody else."""
        d = self._request(request, ("tenant_id",))
        tenant = check.identifier(d["tenant_id"], "tenant_id")
        who = self._who("delete_learner_data", tenant)
        if who is None:
            raise PedagogyAccessError("Learner records are erased only for a verified identity")
        with self._lock:
            keys = [k for k, s in self._sessions.items() if k[0] == tenant and s["principal"] == who.principal_id]
            for key in keys:
                self._sessions.pop(key, None)
                self._locks.pop(key, None)
            stored = self._memory.erase(tenant, who.principal_id) if self._memory.enabled else 0
        logger.info("Learner records erased | sessions=%d | stored=%d", len(keys), stored)
        return {"deleted": True, "open_sessions": len(keys), "stored_records": stored}

    def stats(self) -> dict[str, Any]:
        bound = {"domain": self._domain, "items": self._items, "grader": self._grader, "explainer": self._explainer}
        return {"config_revision": self._s.revision, "calibration": self._s.knowledge_tracing.calibration, "persistence": self._memory.enabled, "sessions": len(self._sessions), "bound": sorted(k for k, v in bound.items() if v is not None)}


__all__ = ["ExplainerPort", "KnowledgeExplainer", "PedagogyEngine"]

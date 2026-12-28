"""Tutoring sessions end to end with the real STEM, Knowledge, Memory and Governance erasure services."""
from __future__ import annotations

import threading

import pytest

from src.agents.base.modules.trusted_scope import TrustedScope
from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.governance.deletion_adapters import SecureMemoryDeletionAdapter
from src.agents.governance.rights_providers import SecureMemoryRightsProvider
from src.agents.pedagogy.modules.assessment_engine import StemDomainPort
from src.agents.pedagogy.pedagogy_engine import KnowledgeExplainer, PedagogyEngine
from src.agents.pedagogy.pedagogy_types import PedagogySettings
from src.agents.pedagogy.utils.config_loader import load_global_config
from src.agents.pedagogy.utils.pedagogy_errors import (PedagogyAccessError, PedagogyConfigurationError, PedagogyDependencyError, PedagogyLimitError, PedagogyPersistenceError, PedagogyStateError, PedagogyValidationError,
                                                       ReplayError, StaleRevisionError)
from src.agents.pedagogy.utils.pedagogy_helpers import DAY
from src.agents.safety.secure_memory import SecureMemory

CURRICULUM = {"competencies": [{"id": "solve", "goal": "solve a linear equation", "prerequisites": ["subtract"], "explanation": "Undo what was done to x, on both sides.", "source": "teacher"}, {"id": "subtract", "goal": "subtract whole numbers"}], "goals": ["solve"]}


def expression(text, *names):
    return {"domain": "parametric", "operation": "evaluate_expression", "args": [text, {n: f"${n}" for n in names}]}


EQUATION = {"competency_id": "solve", "prompt": "Solve {a}x + {b} = {c} for x.", "parameters": {"a": {"min": 2, "max": 9}, "b": {"min": 1, "max": 9}, "c": {"min": 10, "max": 60}}, "solution": expression("(c-b)/a", "a", "b", "c"),
            "tolerance": 0.001, "hints": ["Subtract {b} on both sides.", "Then divide by {a}."], "worked_solution": "x = {answer}", "misconceptions": [{"code": "added", "description": "b was added instead of subtracted", "solution": expression("(c+b)/a", "a", "b", "c")}]}
DIFFERENCE = {"competency_id": "subtract", "prompt": "{a} - {b}", "parameters": {"a": {"min": 100, "max": 999}, "b": {"min": 1, "max": 99}}, "solution": expression("a-b", "a", "b")}


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


class Desk:
    def __init__(self, principal="learner-1", tenant="t1"):
        self.scope = TrustedScope(principal, tenant, "learning", "human")

    def __call__(self, operation, tenant):
        return self.scope


@pytest.fixture(scope="module")
def stem():
    from src.agents.stem_agent import STEMAgent

    return StemDomainPort(STEMAgent(SharedMemory(), None))


@pytest.fixture(scope="module")
def bank(stem):
    maker = PedagogyEngine()
    maker.bind_trusted_runtime(domain=stem)
    return [maker.design_exercise({"blueprint": {**DIFFERENCE, "seed": i}})["exercise"] for i in range(7)] + [
        maker.design_exercise({"blueprint": {**EQUATION, "seed": i, "context": "abstract" if i < 11 else "shopping"}})["exercise"] for i in range(14)]


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def engine(stem, clock):
    e = PedagogyEngine(clock=clock)
    e.bind_trusted_runtime(domain=stem)
    return e


class Lesson:
    """A learner working through public operations only; ``bank`` is the teacher's copy with the keys."""

    def __init__(self, engine, bank, tenant="t1", **extra):
        self.engine, self.keys = engine, {x["item_id"]: x for x in bank}
        created = engine.create_session({"tenant_id": tenant, "curriculum": CURRICULUM, "exercises": bank, **extra})
        self.base, self.created, self.revision, self.tries = {"tenant_id": tenant, "session_id": created["session"]["session_id"]}, created, 1, 0

    def do(self, operation, **request):
        out = getattr(self.engine, operation)({**self.base, "expected_revision": self.revision, **request})
        self.revision = out["session"]["revision"]
        return out

    def ask(self, operation, **request):
        return getattr(self.engine, operation)({**self.base, **request})

    def answer(self, step, right=True, value=None):
        x, self.tries = self.keys[step["exercise"]["item_id"]], self.tries + 1
        response = value if value is not None else x["key"] if right else (x["misconceptions"][0]["answer"] if x["misconceptions"] else x["key"] + 1)
        return self.do("submit_response", item_id=x["item_id"], attempt_id=f"a{self.tries}", response=response)

    def step(self, right=True, **request):
        shown = self.do("next_intervention", **request)
        return shown, (self.answer(shown, right) if shown["exercise"] else None)


def test_from_nothing_known_to_the_goal(engine, bank, clock):
    lesson = Lesson(engine, bank)
    seen = [lesson.step() for _ in range(10)]
    assert [s["competency_id"] for s, _ in seen] == ["subtract"] * 5 + ["solve"] * 5
    assert [s["action"] for s, _ in seen] == (["diagnose"] + ["independent_practice"] * 4) * 2
    progress = lesson.ask("get_progress")
    assert progress["goals"] == [{"competency_id": "solve", "reached": True}] and progress["summary_counts"]["retention_shown"] == {"count": 0, "of": 2}
    transfer, result = lesson.step()
    assert transfer["action"] == "transfer_check" and result["competency"]["transfer"] == "shown"
    assert lesson.do("next_intervention")["action"] == "complete" and lesson.ask("get_due_reviews")["count"] == 0
    clock.now += 0.9 * DAY
    assert lesson.ask("get_due_reviews", horizon_days=1)["count"] == 2


def test_failure_leads_to_an_explanation_and_then_easier_practice(engine, bank):
    lesson = Lesson(engine, bank)
    [lesson.step() for _ in range(5)]
    for _ in range(2):
        step = lesson.do("next_intervention")
        first = lesson.answer(step, right=False)
        assert first["counts_as_evidence"] and first["hypotheses"][0]["code"] == "added" and first["hypotheses"][0]["alternatives"] and first["worked_solution"] is None
        again = lesson.answer(step, right=False)
        assert not again["counts_as_evidence"] and "seen before" in again["not_counted_because"]
        last = lesson.answer(step, right=False)
        assert last["finished"] and last["worked_solution"].startswith("x = ")
    taught = lesson.do("next_intervention")
    assert taught["action"] == "teach" and taught["explanation"].startswith("Undo") and taught["sources"] == ["teacher"]
    report = next(c for c in lesson.ask("get_progress")["competencies"] if c["competency_id"] == "solve")
    assert report["misconceptions"][0]["standing"] == "recurring" and report["independent"] == 2
    lesson.do("next_intervention")                                          # a second explanation at most, then practice again
    assert lesson.do("next_intervention")["exercise"] is not None


def test_help_is_given_and_does_not_count_as_mastery(engine, bank):
    lesson = Lesson(engine, bank)
    [lesson.step() for _ in range(5)]
    before = lesson.do("next_intervention", competency_id="solve")
    hints = [lesson.do("request_hint", item_id=before["exercise"]["item_id"]) for _ in range(3)]
    assert hints[0]["hint"].startswith("Subtract") and hints[1]["hint"].startswith("Then divide") and hints[2]["hint"] is None
    result = lesson.answer(before)
    assert result["score"] == 1.0 and not result["counts_as_evidence"] and result["competency"]["estimate"] == 0.2 and result["competency"]["assisted_correct"] == 1
    assert "on your own" in result["feedback"]["message"]


def test_independent_assessment_reveals_nothing_until_it_is_closed(engine, bank):
    lesson = Lesson(engine, bank, mode="independent_assessment", accommodations=["extra time"])
    queued = lesson.do("assess_learner")
    assert queued["queued"] == ["subtract", "solve"]
    step = lesson.do("next_intervention")
    with pytest.raises(PedagogyStateError):
        lesson.do("request_hint", item_id=step["exercise"]["item_id"])
    result = lesson.answer(step, right=False)
    key = lesson.keys[step["exercise"]["item_id"]]["key"]
    assert result["score"] is None and result["finished"] and str(key) not in str(result)
    with pytest.raises(PedagogyStateError):
        lesson.ask("get_progress")
    helped = lesson.do("next_intervention")
    assert lesson.do("request_hint", item_id=helped["exercise"]["item_id"], accommodation=True)["assisted"]
    lesson.answer(helped)
    closed = lesson.do("close_session")
    assert [(r["score"], r["counted"]) for r in closed["results"]] == [(0.0, True), (1.0, False)]


def test_unreadable_answers_cost_nothing(engine, bank):
    lesson = Lesson(engine, bank)
    step = lesson.do("next_intervention")
    result = lesson.answer(step, value="no idea")
    assert result["score"] is None and not result["finished"] and "does not count against you" in result["feedback"]["message"]
    assert lesson.answer(step)["counts_as_evidence"] is True


def test_unverified_exercises_teach_but_prove_nothing(engine):
    items = [{"item_id": f"u{i}", "competency_ids": ["subtract"], "type": "numeric", "prompt": f"{i} - 1", "key": i - 1} for i in range(5)]
    lesson = Lesson(engine, items)
    assert lesson.created["disposition"] == "partial" and len(lesson.created["unverified_exercises"]) == 5
    assert lesson.do("next_intervention")["action"] == "needs_content"


def test_a_mastered_part_does_not_hide_a_part_without_exercises(engine, bank):
    lesson = Lesson(engine, bank[:7])
    [lesson.step() for _ in range(5)]
    assert [lesson.do("next_intervention")["action"] for _ in range(4)] == ["teach", "teach", "needs_content", "needs_content"]


def test_replay_and_stale_revisions(engine, bank):
    lesson = Lesson(engine, bank)
    step = lesson.do("next_intervention")
    request = {**lesson.base, "item_id": step["exercise"]["item_id"], "attempt_id": "one", "response": lesson.keys[step["exercise"]["item_id"]]["key"], "expected_revision": lesson.revision}
    first, second = engine.submit_response(request), engine.submit_response(request)
    assert second["idempotent_replay"] and lesson.ask("get_progress")["independent_answers"] == 1 and first["session"] == second["session"]
    with pytest.raises(ReplayError):
        engine.submit_response({**request, "response": 0})
    with pytest.raises(StaleRevisionError):
        engine.next_intervention({**lesson.base, "expected_revision": 1})
    with pytest.raises(PedagogyStateError):
        engine.submit_response({**request, "attempt_id": "two", "expected_revision": first["session"]["revision"]})


def test_concurrent_submissions_count_once(engine, bank):
    lesson = Lesson(engine, bank)
    step = lesson.do("next_intervention")
    outcomes = []

    def submit(n):
        try:
            engine.submit_response({**lesson.base, "expected_revision": lesson.revision, "item_id": step["exercise"]["item_id"], "attempt_id": f"p{n}", "response": 1})
            outcomes.append("ok")
        except StaleRevisionError:
            outcomes.append("stale")
    threads = [threading.Thread(target=submit, args=(n,)) for n in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(outcomes) == ["ok"] + ["stale"] * 5


def test_lifecycle_expiry_and_limits(engine, bank, clock, stem):
    lesson = Lesson(engine, bank)
    lesson.do("pause_session")
    with pytest.raises(PedagogyStateError):
        lesson.do("next_intervention")
    lesson.do("resume_session")
    clock.now += 2 * DAY
    with pytest.raises(PedagogyStateError, match="expired"):
        lesson.do("next_intervention")
    raw = load_global_config()
    raw["limits"]["max_sessions"] = 1
    small = PedagogyEngine(settings=PedagogySettings.from_mapping(raw))
    small.bind_trusted_runtime(domain=stem)
    Lesson(small, bank)
    with pytest.raises(PedagogyLimitError):
        Lesson(small, bank)


def test_a_learner_can_choose_but_not_leave_the_curriculum(engine, bank):
    lesson = Lesson(engine, bank)
    chosen = lesson.do("next_intervention", competency_id="solve")
    assert chosen["competency_id"] == "solve" and "Not all prerequisites were shown yet." in chosen["reasons"]
    with pytest.raises(PedagogyStateError):
        lesson.do("next_intervention")
    lesson.do("next_intervention", skip=True)
    with pytest.raises(PedagogyValidationError):
        lesson.do("next_intervention", skip=True, competency_id="history")


def test_curriculum_gaps_are_reported(engine, bank):
    r = engine.build_curriculum({"curriculum": CURRICULUM, "exercises": bank[:7]})
    assert r["order"] == ["subtract", "solve"] and r["gaps"] == [{"competency_id": "solve", "verified_exercises": 0, "needed": 5}]


def test_a_session_keeps_its_settings_and_a_broken_reload_changes_nothing(engine, bank, monkeypatch):
    from src.agents.pedagogy import pedagogy_engine as module

    lesson, before = Lesson(engine, bank), engine.settings.revision
    monkeypatch.setattr(module, "reload_config", lambda: {"nonsense": 1})
    with pytest.raises(PedagogyConfigurationError):
        engine.reload()
    assert engine.settings.revision == before
    changed = load_global_config()
    changed["evidence"]["min_independent"] = 9
    monkeypatch.setattr(module, "reload_config", lambda: changed)
    assert engine.reload() != before
    results = [lesson.step()[1] for _ in range(5)]
    assert results[-1]["competency"]["status"] == "demonstrated"            # still 5 answers for the running session
    assert Lesson(engine, bank).step()[1]["competency"]["unmet"][0] == "1 of 9 independent answers"


# --------------------------------------------------------------------------- learner records
def test_records_need_identity_store_and_consent_to_keep(engine, bank):
    with pytest.raises(PedagogyAccessError):
        Lesson(engine, bank, persist=True)
    engine.bind_trusted_runtime(access=Desk())
    with pytest.raises(PedagogyDependencyError):
        Lesson(engine, bank, persist=True)
    store = SecureMemory(namespace="ped-optin")
    engine.bind_trusted_runtime(memory_store=store)
    before = len(store.store)
    Lesson(engine, bank).step()
    assert len(store.store) == before


def test_restart_isolation_and_erasure(stem, bank, clock):
    store, desk = SecureMemory(namespace="ped-records"), Desk()

    def start():
        e = PedagogyEngine(memory_store=store, clock=clock)
        e.bind_trusted_runtime(domain=stem, access=desk)
        return e
    lesson = Lesson(start(), bank, persist=True)
    lesson.step()
    lesson.engine = start()                                                 # restart
    lesson.step()
    assert lesson.ask("get_progress")["independent_answers"] == 2
    assert Lesson(start(), bank, persist=True).created["earlier_evidence"] == ["subtract"]
    stored = str([e["data"] for e in store.store.values()])
    assert "response_digest" in stored and "'response':" not in stored
    exported = SecureMemoryRightsProvider(store).export("t1", "learner-1")
    assert "subtract" in str(exported)

    desk.scope = TrustedScope("learner-2", "t1", "learning")
    for operation in ("get_status", "get_progress", "get_due_reviews"):
        with pytest.raises(PedagogyStateError, match="Unknown session"):
            lesson.ask(operation)
    assert Lesson(start(), bank, persist=True).created["earlier_evidence"] == []
    desk.scope = TrustedScope("learner-1", "t2", "learning")
    with pytest.raises(PedagogyAccessError):
        lesson.ask("get_status")

    desk.scope = TrustedScope("learner-1", "t1", "learning")
    assert lesson.engine.delete_learner_data({"tenant_id": "t1"})["stored_records"] == 3
    assert SecureMemoryDeletionAdapter(store).verify_absent("t1", "learner-1") and not SecureMemoryDeletionAdapter(store).verify_absent("t1", "learner-2")
    with pytest.raises(PedagogyStateError):
        lesson.ask("get_status")
    desk.scope = None
    with pytest.raises(PedagogyAccessError):
        lesson.engine.delete_learner_data({"tenant_id": "t1"})


def test_a_failed_write_keeps_the_previous_state(stem, bank, monkeypatch):
    store = SecureMemory(namespace="ped-atomic")
    e = PedagogyEngine(memory_store=store)
    e.bind_trusted_runtime(domain=stem, access=Desk())
    lesson = Lesson(e, bank, persist=True)
    step = lesson.do("next_intervention")
    monkeypatch.setattr(store, "update", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(PedagogyPersistenceError):
        lesson.answer(step)
    monkeypatch.undo()
    assert lesson.ask("get_progress")["independent_answers"] == 0 and lesson.answer(step)["counts_as_evidence"]


def test_stored_sessions_and_checking_time_are_limited(stem, bank, clock):
    raw = load_global_config()
    raw["memory"]["max_sessions_per_learner"] = 2
    store = SecureMemory(namespace="ped-room")
    e = PedagogyEngine(settings=PedagogySettings.from_mapping(raw), memory_store=store, clock=clock)
    e.bind_trusted_runtime(domain=stem, access=Desk())
    first = Lesson(e, bank, persist=True)
    first.step()
    clock.now += 1
    Lesson(e, bank, persist=True)
    with pytest.raises(PedagogyLimitError, match="close one"):
        Lesson(e, bank, persist=True)
    first.do("close_session")
    assert Lesson(e, bank, persist=True).created["earlier_evidence"] == ["subtract"]           # the oldest finished one made room
    assert e.delete_learner_data({"tenant_id": "t1"})["stored_records"] == 3                    # two sessions and the learner's record

    import time

    class Slow:
        def solve(self, *args, **kwargs):
            time.sleep(0.06)
            return stem.solve(*args, **kwargs)
    raw["limits"]["timeout_seconds"] = 0.05
    slow = PedagogyEngine(settings=PedagogySettings.from_mapping(raw))
    slow.bind_trusted_runtime(domain=Slow())
    with pytest.raises(PedagogyLimitError, match="time limit"):
        Lesson(slow, bank)


def test_explanations_come_from_the_real_knowledge_index(engine, bank):
    from src.agents.knowledge_agent import KnowledgeAgent

    knowledge = KnowledgeAgent(SharedMemory(), None)
    knowledge.add_document("To subtract whole numbers, write them in columns and borrow from the next column when needed.", doc_id="lesson-7", metadata={"visibility": "public"})
    knowledge.add_document("The weather in Willemstad is warm in December and often dry.", doc_id="weather", metadata={"visibility": "public"})
    engine.bind_trusted_runtime(explainer=KnowledgeExplainer(knowledge, min_score=0.05))
    lesson = Lesson(engine, bank)
    for _ in range(2):
        step = lesson.do("next_intervention")
        lesson.answer(step, right=False)
        [lesson.answer(step, right=False) for _ in range(2)]
    taught = lesson.do("next_intervention")
    assert taught["action"] == "teach" and "borrow" in taught["explanation"] and taught["sources"] == ["lesson-7"]
    knowledge.shutdown()

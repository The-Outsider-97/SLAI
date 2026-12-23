"""Verification against brute force: what it calls verified, refuted or reachable must really be so."""
from __future__ import annotations

import itertools
import random

import pytest

from src.agents.agent_factory import AgentFactory
from src.agents.verification.formal.specifications import Invariant, StatePredicate
from src.agents.verification.model.transition_system import Transition, TransitionSystem
from src.agents.verification.solving import solver as terms
from src.agents.verification.solving.solver import NamedConstraint, SolverRequest, TermOp, apply, int_val, real_val, symbol
from src.agents.verification.verification_types import ResourceBounds


@pytest.fixture(scope="module")
def agent():
    factory = AgentFactory()
    yield factory.create("verification")
    factory.shutdown()


def named(items):
    return tuple(NamedConstraint(f"c{index}", item) for index, item in enumerate(items))


def validity(agent, term, *assumptions, **options):
    answer = agent.perform_task({"operation": "validity", "artifact": term, "assumptions": named(assumptions), "options": options})
    return answer["verification_status"], answer["formal_result"]


X, Y = symbol("x", terms.INT_SORT), symbol("y", terms.INT_SORT)
COMPARE = {TermOp.LT: lambda a, b: a < b, TermOp.LE: lambda a, b: a <= b, TermOp.GT: lambda a, b: a > b, TermOp.EQ: lambda a, b: a == b}
NUMBER = {TermOp.ADD: lambda a, b: a + b, TermOp.SUB: lambda a, b: a - b, TermOp.MUL: lambda a, b: a * b}
LOGIC = {TermOp.AND: lambda a, b: a and b, TermOp.OR: lambda a, b: a or b, TermOp.IMPLIES: lambda a, b: not a or b, TermOp.XOR: lambda a, b: a != b}


def random_formula(rng, depth):
    """A formula over x and y, and the same formula as a Python function."""
    def number(depth):
        kind = rng.randrange(4 if depth else 2)
        if kind == 0:
            value = rng.randint(-3, 3)
            return int_val(value), lambda x, y: value
        if kind == 1:
            return (X, lambda x, y: x) if rng.random() < 0.5 else (Y, lambda x, y: y)
        op = rng.choice(list(NUMBER))
        (left, f), (right, g) = number(depth - 1), number(depth - 1)
        return apply(op, left, right), lambda x, y: NUMBER[op](f(x, y), g(x, y))
    if depth == 0 or rng.random() < 0.3:
        op = rng.choice(list(COMPARE))
        (left, f), (right, g) = number(1), number(1)
        return apply(op, left, right), lambda x, y: COMPARE[op](f(x, y), g(x, y))
    op = rng.choice(list(LOGIC))
    (left, f), (right, g) = random_formula(rng, depth - 1), random_formula(rng, depth - 1)
    return apply(op, left, right), lambda x, y: LOGIC[op](f(x, y), g(x, y))


def test_the_solver_agrees_with_trying_every_value(agent):
    pytest.importorskip("z3")
    rng, answers = random.Random(3), set()
    box = [apply(op, item, int_val(bound)) for item in (X, Y) for op, bound in ((TermOp.GE, -4), (TermOp.LE, 4))]
    for _ in range(150):
        term, python = random_formula(rng, 3)
        status, result = validity(agent, term, *box)
        always = all(python(x, y) for x, y in itertools.product(range(-4, 5), repeat=2))
        assert status == ("verified" if always else "refuted")
        if not always:
            values = {name: int(value) for name, value in result["model"].items()}
            assert not python(values.get("x", 0), values.get("y", 0)), "the counterexample does not refute the property"
        answers.add(status)
    assert answers == {"verified", "refuted"}


def test_nothing_is_proved_from_contradictory_assumptions(agent):
    pytest.importorskip("z3")
    positive, negative = apply(TermOp.GT, X, int_val(0)), apply(TermOp.LT, X, int_val(0))
    status, result = validity(agent, terms.bool_val(False), positive, negative)
    assert status == "unknown" and "contradict" in result["unknown_reason"]
    assert validity(agent, apply(TermOp.GT, apply(TermOp.MUL, int_val(2), X), X), positive)[0] == "verified"


def test_solver_limits_are_reported(agent):
    pytest.importorskip("z3")
    p, q = symbol("p", terms.REAL_SORT), symbol("q", terms.REAL_SORT)
    back = apply(TermOp.EQ, apply(TermOp.MUL, apply(TermOp.DIV, p, q), q), p)
    status, result = validity(agent, back)
    assert status == "refuted" and "divide by zero" in result["limitations"][0]
    assert validity(agent, back, apply(TermOp.DISTINCT, q, real_val(0)))[0] == "verified"
    assert validity(agent, apply(TermOp.EQ, apply(TermOp.ADD, real_val(0.1), real_val(0.2)), real_val(0.3)))[0] == "verified"
    cube = [apply(TermOp.MUL, item, item, item) for item in (X, Y, symbol("z", terms.INT_SORT))]
    status, result = validity(agent, apply(TermOp.DISTINCT, apply(TermOp.ADD, *cube[:2]), cube[2]), apply(TermOp.GT, X, int_val(0)),
                              apply(TermOp.GT, Y, int_val(0)), timeout_seconds=0.5)
    assert status == "unknown" and result["unknown_reason"]


def test_an_unsatisfiable_core_names_the_conflict(agent):
    pytest.importorskip("z3")
    request = SolverRequest(constraints=named([apply(TermOp.GT, X, int_val(3)), apply(TermOp.LT, X, int_val(2)),
                                               apply(TermOp.GT, Y, int_val(0))]), produce_unsat_core=True)
    answer = agent.perform_task({"operation": "satisfiability", "artifact": request})
    assert answer["verification_status"] == "unsatisfiable" and set(answer["formal_result"]["unsat_core"]) == {"c0", "c1"}


def test_the_agent_says_when_it_has_no_solver(agent, monkeypatch):
    from src.agents.verification.solving.backends import Z3Backend
    monkeypatch.setattr(Z3Backend, "available", property(lambda self: False))
    assert agent.capabilities()["solvers"] == ()
    with pytest.raises(Exception, match="pip install z3-solver"):
        validity(agent, terms.bool_val(True))


def test_model_checking_agrees_with_a_plain_graph_search(agent):
    rng, seen = random.Random(4), set()
    for _ in range(150):
        size = rng.randint(2, 9)
        edges = {(rng.randrange(size), rng.randrange(size)) for _ in range(rng.randint(1, 2 * size))}
        system = TransitionSystem(states=tuple(range(size)), initial_states=(0,), transitions=tuple(Transition(a, b) for a, b in edges))
        distance, frontier = {0: 0}, [0]
        while frontier:
            frontier = [b for a in frontier for x, b in sorted(edges) if x == a and b not in distance and not distance.update({b: distance[a] + 1})]
        bad = {state for state in range(size) if rng.random() < 0.25}
        reachable = bad & set(distance)
        safe = Invariant("safe", lambda state: state not in bad)

        def ask(operation, formal, **more):
            return agent.perform_task({"operation": operation, "artifact": system, "formal_property": formal, **more})
        answer = ask("invariant", safe)
        assert answer["verification_status"] == ("refuted" if reachable else "verified")
        seen.add(answer["verification_status"])
        if reachable:
            path = [step["state"] for step in answer["formal_result"]["trace"]["steps"]]
            path = [int(state) for state in path]
            assert path[0] == 0 and path[-1] in bad and set(zip(path, path[1:])) <= edges
            assert len(path) - 1 == min(distance[state] for state in reachable), "not a shortest counterexample"
        target = ask("reachability", StatePredicate("bad", lambda state: state in bad))["verification_status"]
        assert target == ("satisfiable" if reachable else "unsatisfiable")
        inductive = 0 not in bad and all(a in bad or b not in bad for a, b in edges)
        assert ask("inductive_invariant", safe)["verification_status"] == ("verified" if inductive else "refuted")
        shallow = ask("invariant", safe, bounds=ResourceBounds(max_depth=1))["verification_status"]
        if any(distance[state] <= 1 for state in reachable):
            assert shallow == "refuted"
        else:
            assert shallow in (("bounded",) if reachable else ("bounded", "verified"))
    assert seen == {"refuted", "verified"}

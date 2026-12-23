"""Behaviour checks for the Optimization agent (v2.6 checklist: feasibility, objective
direction, solver status, optimality gap or bound, Pareto dominance, time budgets).

Every optimum below is known independently: a vertex of a small polytope, a textbook
knapsack, a convex minimum with a closed form.
"""

from __future__ import annotations

import time

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from src.agents.optimization.utils.optimization_errors import OptimizationValidationError  # noqa: E402


def real(lower=None, upper=None) -> dict:
    bounds = {"kind": "real"}
    if lower is not None:
        bounds["lower"] = lower
    if upper is not None:
        bounds["upper"] = upper
    return bounds


LP = {
    "name": "lp",
    "variables": {"x": {"domain": real(0, 10)}, "y": {"domain": real(0, 10)}},
    "objectives": {"profit": {"sense": "maximize", "linear": {"x": 3.0, "y": 2.0}}},
    "constraints": [
        {"name": "c1", "sense": "<=", "bound": 4.0, "linear": {"x": 1.0, "y": 1.0}},
        {"name": "c2", "sense": "<=", "bound": 6.0, "linear": {"x": 1.0, "y": 3.0}},
    ],
}


@pytest.fixture(scope="module")
def agent():
    from src.agents.agent_factory import AgentFactory

    created = AgentFactory().create("optimization")
    try:
        yield created
    finally:
        created.shutdown()


def solve(agent, problem: dict, **controls) -> dict:
    return agent.perform_task({"problem": problem, **controls})


def test_a_bounded_linear_programme_is_solved_at_its_vertex(agent) -> None:
    result = solve(agent, LP)
    solution = result["solution"]
    assert result["status"] == "success"
    assert solution["solver_status"] == "optimal"
    # max 3x+2y over x+y<=4, x+3y<=6, 0<=x,y<=10 is attained at (4, 0).
    assert solution["decision_variables"] == {"x": 4.0, "y": 0.0}
    assert solution["objective_values"]["profit"] == 12.0
    assert solution["feasibility"] == "feasible"
    assert solution["absolute_gap"] == 0.0


def test_the_objective_direction_is_honoured(agent) -> None:
    minimized = solve(agent, {**LP, "name": "lp_min",
                              "objectives": {"cost": {"sense": "minimize", "linear": {"x": 3.0, "y": 2.0}}}})
    assert minimized["solution"]["decision_variables"] == {"x": 0.0, "y": 0.0}
    assert minimized["solution"]["objective_values"]["cost"] == 0.0


def test_variable_bounds_are_never_dropped_in_silence(agent) -> None:
    """A bound stated under ``domain`` must reach the solver, not vanish."""
    from src.agents.optimization.modules.problem_definition import ProblemDefinition

    built = ProblemDefinition().build(LP)
    bounds = {variable.name: (variable.domain.lower, variable.domain.upper) for variable in built.variables}
    assert bounds == {"x": (0.0, 10.0), "y": (0.0, 10.0)}

    inline = ProblemDefinition().build({
        "name": "inline", "variables": {"x": {"kind": "real", "lower": -1, "upper": 1}},
        "objectives": {"f": {"sense": "minimize", "linear": {"x": 1.0}}},
    })
    assert (inline.variables[0].domain.lower, inline.variables[0].domain.upper) == (-1.0, 1.0)


def test_a_misspelled_variable_field_is_refused_rather_than_ignored() -> None:
    from src.agents.optimization.modules.problem_definition import ProblemDefinition

    with pytest.raises(OptimizationValidationError) as caught:
        ProblemDefinition().build({
            "name": "typo", "variables": {"x": {"kind": "real", "minimum": 0, "maximum": 10}},
            "objectives": {"f": {"sense": "maximize", "linear": {"x": 1.0}}},
        })
    assert caught.value.context["unknown"] == ["maximum", "minimum"]


def test_an_infeasible_problem_is_reported_as_infeasible(agent) -> None:
    result = solve(agent, {
        "name": "infeasible", "variables": {"x": {"domain": real(0, 10)}},
        "objectives": {"f": {"sense": "minimize", "linear": {"x": 1.0}}},
        "constraints": [
            {"name": "lo", "sense": ">=", "bound": 5.0, "linear": {"x": 1.0}},
            {"name": "hi", "sense": "<=", "bound": 1.0, "linear": {"x": 1.0}},
        ],
    })
    assert result["status"] == "infeasible"
    assert result["solution"]["solver_status"] == "infeasible"
    # No point is reported for a problem that has none.
    assert not result["solution"].get("decision_variables")


def test_an_unbounded_problem_is_reported_as_unbounded(agent) -> None:
    result = solve(agent, {
        "name": "unbounded", "variables": {"x": {"domain": real(0)}},
        "objectives": {"f": {"sense": "maximize", "linear": {"x": 1.0}}},
    })
    assert result["status"] == "unbounded"


def test_an_integer_problem_is_solved_exactly(agent) -> None:
    result = solve(agent, {
        "name": "knapsack",
        "variables": {name: {"domain": {"kind": "binary"}} for name in ("a", "b", "c")},
        "objectives": {"value": {"sense": "maximize", "linear": {"a": 5.0, "b": 4.0, "c": 3.0}}},
        "constraints": [{"name": "weight", "sense": "<=", "bound": 5.0,
                         "linear": {"a": 2.0, "b": 3.0, "c": 1.0}}],
    })
    chosen = result["solution"]["decision_variables"]
    # Weights 2,3,1 under a capacity of 5: a+b is worth 9 and fits exactly.
    assert result["solution"]["objective_values"]["value"] == 9.0
    assert chosen == {"a": 1, "b": 1, "c": 0}


@pytest.mark.parametrize("formula,expected", [("(x-3)**2", 3.0), ("(x+2)**2 + 1", -2.0)])
def test_a_convex_objective_reaches_its_closed_form_minimum(agent, formula, expected) -> None:
    result = solve(agent, {
        "name": "convex", "variables": {"x": {"domain": real(-10, 10)}},
        "objectives": {"f": {"sense": "minimize", "formula": formula}},
    })
    assert result["status"] == "success"
    assert result["solution"]["decision_variables"]["x"] == pytest.approx(expected, abs=1e-4)


def test_rosenbrock_is_minimized_near_its_known_optimum(agent) -> None:
    result = solve(agent, {
        "name": "rosenbrock", "variables": {"x": {"domain": real(-2, 2)}, "y": {"domain": real(-1, 3)}},
        "objectives": {"f": {"sense": "minimize", "formula": "(1-x)**2 + 100*(y-x**2)**2"}},
    })
    point = result["solution"]["decision_variables"]
    assert point["x"] == pytest.approx(1.0, abs=1e-3)
    assert point["y"] == pytest.approx(1.0, abs=1e-3)


def test_a_search_stopped_by_its_budget_does_not_claim_optimality(agent) -> None:
    rosenbrock = {
        "name": "rosenbrock_budget",
        "variables": {"x": {"domain": real(-2, 2)}, "y": {"domain": real(-1, 3)}},
        "objectives": {"f": {"sense": "minimize", "formula": "(1-x)**2 + 100*(y-x**2)**2"}},
    }
    started = time.monotonic()
    limited = solve(agent, rosenbrock, max_evaluations=5)
    assert time.monotonic() - started < 5.0
    assert limited["status"] == "limit_reached"
    assert limited["solution"]["termination_reason"] == "evaluation_limit"
    assert limited["solution"]["optimality"] == "none"
    # The point it reached is still reported, so the caller can judge it.
    assert limited["solution"]["decision_variables"]["x"] != pytest.approx(1.0, abs=1e-3)

    out_of_time = solve(agent, rosenbrock, time_limit_seconds=1e-6)
    assert out_of_time["status"] == "timeout"
    assert out_of_time["solution"]["termination_reason"] == "time_limit"


def test_a_stopped_integer_search_states_its_bound_and_gap(agent) -> None:
    size = 60
    problem = {
        "name": "hard",
        "variables": {f"x{index}": {"domain": {"kind": "binary"}} for index in range(size)},
        "objectives": {"f": {"sense": "maximize",
                             "linear": {f"x{index}": float((index * 37) % 17 + 1) for index in range(size)}}},
        "constraints": [{"name": "weight", "sense": "<=", "bound": 30.0,
                         "linear": {f"x{index}": float((index * 23) % 13 + 1) for index in range(size)}}],
    }
    result = solve(agent, problem, time_limit_seconds=0.01)
    solution = result["solution"]
    if result["status"] != "timeout":  # HiGHS can finish this instance within the budget
        assert solution["solver_status"] == "optimal"
        assert solution["relative_gap"] == 0.0
        return
    assert solution["optimality"] != "globally_optimal"
    assert solution["dual_bound"] >= solution["primal_bound"]
    assert solution["relative_gap"] > 0


def test_a_pareto_front_contains_no_dominated_point(agent) -> None:
    result = solve(agent, {
        "name": "biobjective", "variables": {"x": {"domain": real(0, 1)}},
        "objectives": {"f1": {"sense": "minimize", "formula": "x"},
                       "f2": {"sense": "minimize", "formula": "(1-x)**2"}},
    })
    front = result["pareto_front"]
    assert front["approximate"] is True  # the front is a sample, and says so
    points = [(item["objective_values"]["f1"], item["objective_values"]["f2"]) for item in front["points"]]
    assert len(points) >= 2
    for left in points:
        for right in points:
            if left == right:
                continue
            dominated = left[0] <= right[0] and left[1] <= right[1] and left != right
            assert not (dominated and (left[0] < right[0] or left[1] < right[1])), (left, right)


def test_malformed_requests_are_refused_with_the_reason(agent) -> None:
    with pytest.raises(OptimizationValidationError):
        agent.perform_task({})
    with pytest.raises(OptimizationValidationError):
        solve(agent, {"name": "bad", "variables": {"x": {"domain": real(0, 1)}},
                      "objectives": {"f": {"sense": "sideways", "linear": {"x": 1.0}}}})
    with pytest.raises(OptimizationValidationError):
        agent.perform_task({"problem": LP, "unknown_control": 1})


def test_the_fallback_does_not_invent_a_solution(agent) -> None:
    fallback = agent.alternative_execute({"problem": LP}, RuntimeError("solver exploded"))
    assert fallback["status"] == "failed"
    assert "does not synthesize" in fallback["reason"]

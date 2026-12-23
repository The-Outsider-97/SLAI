"""STEM and QNN against independent answers: textbook values, SciPy, and circuits multiplied out as full matrices."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.agents import qnn_agent as qnn_module
from src.agents.agent_factory import AgentFactory


@pytest.fixture(scope="module")
def factory():
    factory = AgentFactory()
    yield factory
    factory.shutdown()


@pytest.fixture(scope="module")
def stem(factory):
    agent = factory.create("stem")

    def run(domain, operation, *args, **kwargs):
        return agent.perform_task({"domain": domain, "operation": operation, "args": args, "kwargs": kwargs,
                                   "cache": False, "publish": False})
    return run


# ------------------------------------------------------------------ STEM: units
@pytest.mark.parametrize("value, source, target, expected", [
    (100, "degC", "degF", 212), (0, "K", "°C", -273.15), (1, "mi", "km", 1.609344), (90, "km/h", "m/s", 25),
    (1, "kWh", "MJ", 3.6), (1, "psi", "Pa", 6894.757293168361), (2, "L", "m^3", 0.002), (1, "gal", "mL", 3785.411784),
    (1, "hp", "W", 745.6998715822702), (180, "deg", "rad", math.pi), (1, "atm", "bar", 1.01325), (1, "eV", "J", 1.602176634e-19),
    (1, "kcal", "J", 4184), (1, "W/(m^2*K)", "W/m²/K", 1), (1, "g/cm^3", "kg/m^3", 1000), (3, "um", "µm", 3), (3, "μm", "nm", 3000),
    (1, "N*m", "J", 1), (1, "1/min", "Hz", 1 / 60), (10, "kn", "km/h", 18.52), (1, "kg*m^2/s^2", "J", 1), (1, "ft^3/min", "L/s", 0.4719474432),
])
def test_unit_conversions(stem, value, source, target, expected):
    assert stem("units", "convert", value, source, target)["result"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("source, target", [("m", "s"), ("km/h", "m"), ("kg", "lbf"), ("bogus", "m"), ("m/", "m"), ("m)", "m"),
                                            ("(m", "m"), ("degC/s", "K/s"), ("m^999", "m"), ("m m", "m^2"), ("2*m", "m")])
def test_wrong_units_are_refused(stem, source, target):
    with pytest.raises(Exception, match="(?i)unit"):
        stem("units", "convert", 1, source, target)


def test_formulas_accept_common_units_and_still_check_dimensions(stem):
    stress = stem("parametric", "evaluate_checked", "force/area", {"force": {"value": 10, "unit": "kN"}, "area": {"value": 2, "unit": "cm^2"}},
                  output_unit="MPa")["result"]
    assert stress["result"]["magnitude"] == pytest.approx(50)
    # h, L and t stay free as names of quantities
    height = stem("parametric", "evaluate_expression", "g_n*t**2/2 + 0*h*L", {
        "g_n": {"value": 9.80665, "unit": "m/s^2"}, "t": {"value": 2, "unit": "s"}, "h": 1.0, "L": {"value": 1, "unit": "m"}})["result"]
    assert height.magnitude == pytest.approx(19.6133)
    with pytest.raises(Exception, match="(?i)unit"):
        stem("parametric", "evaluate_expression", "a+b", {"a": {"value": 1, "unit": "km/h"}, "b": {"value": 1, "unit": "L"}})


# ------------------------------------------------------------------ STEM: numbers
def test_statistics_match_scipy(stem):
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    xs, ys = np.round(rng.normal(size=30) * 5), np.round(rng.normal(size=30) * 3)

    def value(operation, *args):
        return stem("statistics", operation, *args)["result"]
    x, y = xs.tolist(), ys.tolist()
    assert value("variance", x) == pytest.approx(np.var(x, ddof=1))
    assert value("skewness", x) == pytest.approx(stats.skew(x)) and value("kurtosis", x) == pytest.approx(stats.kurtosis(x))
    assert value("kendall_tau", x, y) == pytest.approx(stats.kendalltau(x, y)[0])
    assert value("spearman_correlation", x, y) == pytest.approx(stats.spearmanr(x, y)[0])
    for at in (-30, -9, -1, 0, 2, 8):
        assert value("normal_cdf", at) == pytest.approx(stats.norm.cdf(at), rel=1e-9)
        for freedom in (1, 2.5, 30):
            assert value("t_cdf", at, freedom) == pytest.approx(stats.t.cdf(at, freedom), rel=1e-7, abs=1e-12)
    for k, n, p in ((3, 10, .3), (500, 1000, .5), (2000, 5000, .4), (0, 5000, 1e-4), (5000, 5000, .999), (3, 100_000, 1e-5),
                    (1001, 1001, 1.0), (4, 5000, 0.0), (300_000, 1_000_000, .3)):
        assert value("binomial_pmf", k, n, p) == pytest.approx(stats.binom.pmf(k, n, p), rel=1e-9), (k, n, p)


def test_linear_algebra_matches_numpy(stem):
    rng = np.random.default_rng(2)
    for size in (1, 2, 5, 9):
        matrix, right = rng.normal(size=(size, size)), rng.normal(size=size)
        symmetric = matrix + matrix.T
        assert stem("numerical_methods", "solve_linear_system", matrix.tolist(), right.tolist())["result"] == \
            pytest.approx(np.linalg.solve(matrix, right).tolist(), rel=1e-7)
        assert sorted(stem("numerical_methods", "eigenvalues_symmetric", symmetric.tolist())["result"]) == \
            pytest.approx(np.linalg.eigvalsh(symmetric).tolist(), rel=1e-7, abs=1e-9)


def test_an_integral_that_misses_its_tolerance_says_so(stem):
    good = stem("numerical_methods", "adaptive_quadrature", lambda x: math.exp(-x) * math.sin(3 * x), 0, 4)
    assert good["status"] == "success" and good["diagnostics"]["converged"] is True
    assert good["result"] == pytest.approx((3 - math.exp(-4) * (math.sin(12) + 3 * math.cos(12))) / 10, abs=1e-10)
    hard = stem("numerical_methods", "adaptive_quadrature", lambda x: x ** -0.5 if x else 0.0, 0, 1)   # exactly 2
    assert hard["status"] == "completed_with_warning" and hard["diagnostics"]["converged"] is False
    assert abs(hard["result"] - 2) <= hard["diagnostics"]["absolute_error"] * 2
    rough = stem("numerical_methods", "romberg", math.sqrt, 0, 1)
    assert rough["diagnostics"]["converged"] is False and abs(rough["result"] - 2 / 3) < 0.001
    assert stem("numerical_methods", "romberg", math.exp, 0, 1)["result"] == pytest.approx(math.e - 1, abs=1e-12)


# ------------------------------------------------------------------ QNN
@pytest.fixture
def qnn(factory):
    return factory.create("qnn")


def whole_circuit(weights, qubits):
    """The circuit as one matrix, built with Kronecker products instead of the agent's own gate code."""
    paulis = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
    total = np.eye(2 ** qubits, dtype=complex)
    for layer in weights:
        for qubit in range(qubits):
            for pauli, angle in zip(paulis, layer[qubit]):
                gate = math.cos(angle / 2) * np.eye(2) - 1j * math.sin(angle / 2) * pauli
                total = np.kron(np.kron(np.eye(2 ** qubit), gate), np.eye(2 ** (qubits - qubit - 1))) @ total
        for control in range(qubits - 1):
            cnot = np.zeros((2 ** qubits,) * 2)
            for index in range(2 ** qubits):
                flips = index >> (qubits - 1 - control) & 1
                cnot[index ^ (flips << (qubits - 2 - control)), index] = 1
            total = cnot @ total
    return total


def test_the_simulated_circuit_and_its_gradient_are_right(qnn):
    qubits, size = qnn.num_qubits, 2 ** qnn.num_qubits
    rng = np.random.default_rng(0)
    state = rng.normal(size=size) + 1j * rng.normal(size=size)
    state /= np.linalg.norm(state)
    expected = whole_circuit(qnn.quantum_weights, qubits) @ state
    assert np.abs(qnn.perform_task({"input_sequences": [3 * state]})["outputs"][0] - expected).max() < 1e-12
    target, step = np.roll(expected, 1), 1e-6
    gradient = qnn._compute_gradient([state], [target])
    for at in [(0, 0, 0), (0, 1, 1), (1, 2, 2), (1, 3, 0)]:
        up, down = qnn.quantum_weights.copy(), qnn.quantum_weights.copy()
        up[at] += step
        down[at] -= step
        numeric = (qnn._loss_for_weights(up, [state], [target]) - qnn._loss_for_weights(down, [state], [target])) / (2 * step)
        assert gradient[at] == pytest.approx(numeric, abs=1e-8)


def test_measuring_follows_the_probabilities_and_repeats_with_a_seed(qnn):
    size = 2 ** qnn.num_qubits
    task = {"input_sequences": [[1] + [0] * (size - 1)], "shots": 100_000, "seed": 7}
    first, second = qnn.perform_task(task), qnn.perform_task(task)
    counts = first["measurements"][0]
    assert counts == second["measurements"][0] and sum(counts.values()) == 100_000 and first["sampling_seed"] == 7
    probabilities = np.asarray(first["probabilities"][0])
    seen = np.array([counts.get(format(index, f"0{qnn.num_qubits}b"), 0) for index in range(size)]) / 100_000
    assert np.all(np.abs(seen - probabilities) <= 5 * np.sqrt(probabilities * (1 - probabilities) / 100_000) + 1e-9)
    assert "measurements" not in qnn.perform_task({"input_sequences": task["input_sequences"]})
    fresh = {str(qnn.perform_task({**task, "seed": None})["measurements"]) for _ in range(3)}
    assert len(fresh) == 3


def test_only_real_gates_states_and_requests_are_accepted(qnn):
    size = 2 ** qnn.num_qubits
    state = [1.0] + [0.0] * (size - 1)
    for gate in (2 * np.eye(2), [[1, 1], [1, 1]], [[1, 0], [0, 0.99]]):
        with pytest.raises(Exception, match="unitary"):
            qnn_module.apply_gate(state, gate, (0,), num_qubits=qnn.num_qubits)
    for bad in ([0.0] * size, [math.nan] * size, [1.0, 0.0]):
        with pytest.raises(Exception):
            qnn.perform_task({"input_sequences": [bad]})
    for shots in (0, -1, True, 1.5, 10 ** 12):
        with pytest.raises(Exception, match="shots"):
            qnn.perform_task({"input_sequences": [state], "shots": shots})


def test_training_reaches_an_entangled_state(qnn):
    size = 2 ** qnn.num_qubits
    zero, both = np.zeros(size), np.zeros(size)
    zero[0], both[0], both[-1] = 1, 2 ** -0.5, 2 ** -0.5
    before = qnn.state_dict()
    qnn.apply_tuning_parameters({"learning_rate": 0.5})
    try:
        trained = qnn.perform_task({"mode": "train", "input_sequences": [zero], "target_outputs": [both], "steps": 300})
        assert trained["metrics"]["state_fidelity"] > 0.99 > 0.5 > 1 - trained["metrics"]["initial_loss"]
    finally:
        qnn.apply_tuning_parameters({"learning_rate": 0.01})
        qnn.load_state_dict(before)

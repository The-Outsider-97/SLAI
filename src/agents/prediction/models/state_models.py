"""State and trajectory prediction: linear propagation, kinematics, Kalman and particle filtering, hidden Markov models.

All inputs are declared by the caller (matrices, noise and priors are never estimated or invented
here), and outputs describe the stated linear-Gaussian or Markov model, not the world.  Sources:
Kalman (1960); Rabiner (1989) for the scaled forward recursion.  The covariance update uses the
Joseph form; the particle filter is the bootstrap filter.  These predictions are observational: they are not control commands.
"""
from __future__ import annotations

__version__ = "2.4.0"

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..utils.prediction_errors import PredictionNumericalError, PredictionValidationError
from ..utils.prediction_helpers import covariance, fields, matrix, one_of, probability_rows, vector


@dataclass(frozen=True)
class LinearModel:
    A: np.ndarray
    B: np.ndarray | None
    C: np.ndarray
    Q: np.ndarray | None
    R: np.ndarray | None

    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return 0 if self.B is None else self.B.shape[1]

    @property
    def p(self) -> int:
        return self.C.shape[0]


def linear_model(spec: Any, max_dim: int, *, filtering: bool) -> LinearModel:
    required = ("A", "Q", "R") if filtering else ("A",)
    optional = ("B", "C") if filtering else ("B", "Q")
    item = fields(spec, required, optional, name="model.parameters")
    A = matrix(item["A"], None, None, "A", max_size=max_dim)
    if A.shape[0] != A.shape[1]:
        raise PredictionValidationError("A must be square", context={"field": "A"})
    n = A.shape[0]
    B = None if item.get("B") is None else matrix(item["B"], n, None, "B", max_size=max_dim)
    C = np.eye(n) if item.get("C") is None else matrix(item["C"], None, n, "C", max_size=max_dim)
    Q = None if item.get("Q") is None else covariance(item["Q"], n, "Q")
    R = None if item.get("R") is None else covariance(item["R"], C.shape[0], "R", definite=True)
    return LinearModel(A, B, C, Q, R)


def kinematic_model(order: str, dimensions: int, step: float) -> LinearModel:
    """Constant-velocity or constant-acceleration motion; the state is [positions, velocities, (accelerations)]."""
    one_of(order, ("constant_velocity", "constant_acceleration"), "model.parameters.order")
    if order == "constant_velocity":
        block = np.array([[1.0, step], [0.0, 1.0]])
    else:
        block = np.array([[1.0, step, 0.5 * step * step], [0.0, 1.0, step], [0.0, 0.0, 1.0]])
    A = np.kron(block, np.eye(dimensions))
    return LinearModel(A, None, np.eye(A.shape[0]), None, None)


def propagate(model: LinearModel, x0: np.ndarray, steps: int, *, inputs: np.ndarray | None = None,
              P0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Means and, when both a prior and process noise exist, covariances for steps 1..``steps``."""
    if model.B is not None and (inputs is None or inputs.shape != (steps, model.m)):
        raise PredictionValidationError("A model with inputs needs one input vector per step", context={"field": "data.inputs"})
    if model.B is None and inputs is not None:
        raise PredictionValidationError("Inputs were supplied to a model without B", context={"field": "data.inputs"})
    with_covariance = P0 is not None or model.Q is not None
    P = np.zeros((model.n, model.n)) if P0 is None else P0
    Q = np.zeros((model.n, model.n)) if model.Q is None else model.Q
    x, means, covariances = x0, [], []
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(steps):
            x = model.A @ x + (model.B @ inputs[k] if model.B is not None else 0.0)
            means.append(x)
            if with_covariance:
                P = model.A @ P @ model.A.T + Q
                P = 0.5 * (P + P.T)
                covariances.append(P)
    out = np.asarray(means)
    if not np.all(np.isfinite(out)) or (covariances and not np.all(np.isfinite(covariances[-1]))):
        raise PredictionNumericalError("State propagation diverged beyond numerical range")
    return out, np.asarray(covariances) if with_covariance else None


def kalman_filter(model: LinearModel, x0: np.ndarray, P0: np.ndarray, observations: np.ndarray,
                  inputs: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Filter a sequence of observations (NaN marks a missing channel); the prior is for the first one."""
    if model.B is not None and (inputs is None or inputs.shape != (max(0, len(observations) - 1), model.m)):
        raise PredictionValidationError("Filtering with inputs needs one input between consecutive observations", context={"field": "data.inputs"})
    x, P, identity = x0.copy(), P0.copy(), np.eye(model.n)
    nis_total, updates = 0.0, 0
    for t, row in enumerate(observations):
        if t:
            x = model.A @ x + (model.B @ inputs[t - 1] if model.B is not None else 0.0)
            P = model.A @ P @ model.A.T + model.Q
        seen = np.isfinite(row)
        if not seen.any():
            continue
        C, R = model.C[seen], model.R[np.ix_(seen, seen)]
        nu = row[seen] - C @ x
        S = C @ P @ C.T + R
        gain = np.linalg.solve(S, C @ P).T
        nis_total += float(nu @ np.linalg.solve(S, nu)) / int(seen.sum())
        updates += 1
        x = x + gain @ nu
        keep = identity - gain @ C
        P = keep @ P @ keep.T + gain @ R @ gain.T
        P = 0.5 * (P + P.T)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(P)):
        raise PredictionNumericalError("Filtering diverged beyond numerical range")
    return x, P, {"updates": updates, "mean_normalised_innovation": nis_total / updates if updates else None}


def weighted_quantile(values: np.ndarray, weights: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = np.searchsorted(cumulative, np.asarray(levels) * cumulative[-1], side="left")
    return values[order][np.minimum(index, len(values) - 1)]


def noise_sampler(covariance_matrix: np.ndarray) -> Callable[[int, np.random.Generator], np.ndarray]:
    """Draws from ``N(0, Q)``; ``Q`` may be singular."""
    values, vectors = np.linalg.eigh(covariance_matrix)
    root = vectors * np.sqrt(np.maximum(values, 0.0))
    return lambda count, rng: rng.standard_normal((count, len(values))) @ root.T


def observation_log_likelihood(model: LinearModel, degrees_of_freedom: float | None) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Gaussian or multivariate Student-t measurement error with scale ``R``; NaN channels are ignored."""
    def log_likelihood(particles: np.ndarray, observation: np.ndarray) -> np.ndarray:
        seen = np.isfinite(observation)
        C, R = model.C[seen], model.R[np.ix_(seen, seen)]
        residual = observation[seen] - particles @ C.T
        distance = np.sum(residual * np.linalg.solve(R, residual.T).T, axis=1)
        if degrees_of_freedom is None:
            return -0.5 * distance
        return -0.5 * (degrees_of_freedom + int(seen.sum())) * np.log1p(distance / degrees_of_freedom)
    return log_likelihood


def particle_filter(particles: np.ndarray, observations: np.ndarray,
                    transition: Callable[[np.ndarray, np.random.Generator], np.ndarray],
                    log_likelihood: Callable[[np.ndarray, np.ndarray], np.ndarray], rng: np.random.Generator,
                    check: Callable[[], None] = lambda: None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Bootstrap filter (Gordon, Salmond and Smith, 1993) with systematic resampling below half the sample size."""
    count = len(particles)
    weights = np.full(count, 1.0 / count)
    smallest, resampled = float(count), 0
    for t, row in enumerate(observations):
        check()
        if t:
            particles = _checked_particles(transition(particles, rng), particles.shape)
        if not np.isfinite(row).any():
            continue
        score = np.asarray(log_likelihood(particles, row), dtype=float)
        if score.shape != (count,) or np.any(np.isnan(score)) or np.any(score == np.inf):
            raise PredictionNumericalError("The observation likelihood returned invalid values")
        with np.errstate(divide="ignore"):
            score = score + np.log(weights)
        peak = float(score.max())
        if not np.isfinite(peak):
            raise PredictionNumericalError("No particle is compatible with an observation")
        weights = np.exp(score - peak)
        weights /= weights.sum()
        effective = float(1.0 / np.sum(weights ** 2))
        smallest = min(smallest, effective)
        if effective < count / 2.0:
            positions = (rng.random() + np.arange(count)) / count
            particles = particles[np.minimum(np.searchsorted(np.cumsum(weights), positions), count - 1)]
            weights = np.full(count, 1.0 / count)
            resampled += 1
    return particles, weights, {"particles": count, "smallest_effective_sample": smallest, "resamplings": resampled}


def _checked_particles(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    out = np.asarray(value, dtype=float)
    if out.shape != shape or not np.all(np.isfinite(out)):
        raise PredictionNumericalError("The transition produced invalid particles")
    return out


def particle_forecast(particles: np.ndarray, weights: np.ndarray, steps: int,
                      transition: Callable[[np.ndarray, np.random.Generator], np.ndarray], rng: np.random.Generator,
                      coverage: float) -> list[dict[str, np.ndarray]]:
    """Weighted mean, covariance and central intervals of the particle cloud for steps 1..``steps``."""
    out = []
    levels = (0.5 - coverage / 2.0, 0.5 + coverage / 2.0)
    for _ in range(steps):
        particles = _checked_particles(transition(particles, rng), particles.shape)
        mean = weights @ particles
        centred = particles - mean
        out.append({"mean": mean, "covariance": (weights[:, None] * centred).T @ centred,
                    "intervals": np.asarray([weighted_quantile(column, weights, levels) for column in particles.T])})
    return out


@dataclass(frozen=True)
class MarkovModel:
    initial: np.ndarray
    transition: np.ndarray
    emission: np.ndarray


def markov_model(spec: Any, symbols: int, max_states: int) -> MarkovModel:
    item = fields(spec, ("initial", "transition", "emission"), name="model.parameters")
    initial = vector(item["initial"], None, "initial", maximum=max_states)
    k = len(initial)
    if np.any(initial < 0) or abs(float(initial.sum()) - 1.0) > 1e-9:
        raise PredictionValidationError("The initial distribution must be non-negative and sum to one", context={"field": "initial"})
    return MarkovModel(initial, probability_rows(item["transition"], k, k, "transition"),
                       probability_rows(item["emission"], k, symbols, "emission"))


def hmm_filter(model: MarkovModel, symbols: Sequence[int]) -> tuple[np.ndarray, float]:
    """Scaled forward recursion; ``-1`` marks a missing observation.  Returns P(state_t | o_1..t) and log-likelihood."""
    belief, log_likelihood = model.initial.copy(), 0.0
    for t, symbol in enumerate(symbols):
        if t:
            belief = belief @ model.transition
        if symbol >= 0:
            belief = belief * model.emission[:, symbol]
            total = float(belief.sum())
            if total <= 0.0:
                raise PredictionValidationError("The observations are impossible under the supplied model", context={"field": "data.observations"})
            belief = belief / total
            log_likelihood += float(np.log(total))
    return belief, log_likelihood


def hmm_predict(model: MarkovModel, belief: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    states = []
    for _ in range(steps):
        belief = belief @ model.transition
        states.append(belief)
    states_array = np.asarray(states)
    return states_array, states_array @ model.emission


def parameters_mapping(spec: Any) -> Mapping[str, Any]:
    return fields(spec, (), ("order", "dimensions", "state"), name="model.parameters")


__all__ = [
    "LinearModel", "MarkovModel", "hmm_filter", "hmm_predict", "kalman_filter", "kinematic_model", "linear_model",
    "markov_model", "noise_sampler", "observation_log_likelihood", "parameters_mapping", "particle_filter",
    "particle_forecast", "propagate", "weighted_quantile",
]

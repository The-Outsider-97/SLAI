# Control subsystem

Feedback regulation of dynamic physical or virtual systems: state estimation, constrained control laws,
system identification, trajectory tracking and safety filtering, behind the governed `ControlAgent`.

It is not a second autonomy engine. It schedules nothing, plans nothing and starts no threads;
`autonomous_control_loop` remains the only outer loop. A computed input is a **proposal**, not an actuator
command. **Physical actuation is disabled** in the shipped configuration. Nothing here is a safety
certification or a hard real-time guarantee.

## Layout

| Path | Owns |
|---|---|
| `../control_agent.py` | BaseAgent facade: operation allow-list, governed dispatch, agent caps, redacted summaries, metrics |
| `control_types.py` | Typed contracts: plant definition, settings, proposal, estimate, statuses |
| `control_engine.py` | One pipeline (`control_step`) and the session operations |
| `control_session.py` | Lifecycle, pinned revisions, idempotency, per-session lock and cancellation |
| `control_registry.py` | Versioned plants and the fixed set of strategies |
| `control_constraints.py` | Input, slew and state envelopes (narrow only) |
| `control_diagnostics.py` | Tracking, effort, timing and linear stability evidence |
| `control_interface.py` | Trusted ports (approval, effect, protection, safety) and adapters to Optimization, Simulation, tuning |
| `control_memory.py` | Session metadata in an injected protected store |
| `modules/` | PID, LQR, Kalman, MPC, robust MPC, safety filter, identification, trajectory references |
| `configs/control_config.yaml` | Subsystem settings, loaded only by the subsystem |
| `utils/` | Errors, validation helpers, config loader |

There is no `templates/` directory because nothing would consume one.

## Quick start

```python
from src.agents.control.control_engine import ControlEngine

engine = ControlEngine()
engine.register_system("tenant-a", {"system": {
    "system_id": "cart", "sample_period": 0.1, "time_base": "simulation",
    "A": [[1.0, 0.1], [0.0, 1.0]], "B": [[0.005], [0.1]],
    "units": {"state": ["m", "m/s"], "input": ["m/s^2"], "output": ["m", "m/s"]},
    "constraints": {"input_lower": [-1], "input_upper": [1], "state_lower": [-5, -1], "state_upper": [5, 1]},
}})
profile = {"controller": {"type": "mpc", "Q": [[1, 0], [0, 1]], "R": [[0.1]], "horizon": 15}}
session = engine.initialize_controller("tenant-a", {"system_id": "cart", "profile": profile})
proposal = engine.compute_input("tenant-a", {
    "session_id": session["session_id"],
    "observation": {"sequence": 0, "timestamp": 0.0, "measurement": [1.0, 0.0]},
    "reference": {"state": [0.0, 0.0]},
})
assert proposal["status"] == "proposed"
```

Through SLAI, call the agent. Every call, including a direct method call, passes `BaseAgent.execute`:

```python
agent = factory.create("control", shared_memory)
result = agent.compute_input(tenant_id="tenant-a", session_id=..., observation=..., reference=...)
```

The composition root installs trusted ports with `bind_trusted_runtime(agent, memory_store=..., safety=...,
provenance=..., fallbacks=...)`. It is a module function so that it never becomes a delegable capability.

## Conventions

- Discrete time: `x[k+1] = A x[k] + B u[k] + w[k]`, `y[k] = C x[k] + D u[k-1] + v[k]`. `u[k-1]` is the input held
  while `y[k]` is sampled. Closed-loop sessions and rollouts require `D = 0`.
- Units are declared per channel and never converted. `time_base` is `unix` or `simulation`.
- `disturbance_bound` is a per-state bound on `|w|` for one sample. `process_noise` and `measurement_noise`
  are covariances.
- An observation carries an increasing `sequence` and `timestamp`. Gaps up to `max_missed_periods` are
  propagated; longer gaps require a reset.
- Where the controller depends on what was really applied (integral action, observer, slew limits), pass
  `applied_input` with the next observation or call `confirm_applied`. Otherwise the step is `blocked`.
- Candidate inputs are checked independently and rejected, never silently clipped into feasibility.
  (PID anti-windup and LQR `saturation: "saturate"` are explicit, reported choices.)

## Operations

`register_system`, `analyze_stability`, `identify_system`, `evaluate_constraints`, `evaluate_controller`,
`initialize_controller`, `get_status`, `estimate_state`, `compute_input`, `track_trajectory`,
`confirm_applied`, `pause_session`, `reset_session`, `close_session`.

Dispatch operations (`request_dispatch_authorization`, `dispatch_proposal`, `reconcile_dispatch`) exist but
are excluded from the agent's `allowed_operations` and refused by the engine by default.

Proposal statuses: `proposed`, `infeasible`, `rejected`, `blocked`, `stale`, `uncertain`, `timeout`,
`cancelled`, `unsupported`. Only `proposed` carries an input. A configured fallback is returned only if it
was bound by the composition root with an authorization reference and satisfies the input bounds; there is
no universal zero or hold command.

## Controllers and what is claimed

| Type | Method | Claim, and its assumptions |
|---|---|---|
| `pid` | Derivative on measurement with filter, back-calculation or conditional anti-windup, slew and bumpless transfer | None. `analyze_stability` reports the radius of the unsaturated nominal loop |
| `lqr` | Discrete Riccati solution with residual and closed-loop radius checks; PBH stabilizability and detectability | Unconstrained nominal loop only |
| `mpc` | Condensed QP, Riccati terminal cost, maximal admissible terminal set or terminal equality | Recursive feasibility and stability for a constant reference, exact model, no disturbance and no slew limit |
| `robust_mpc` | Constraint tightening along a disturbance tube with a robust admissible terminal set | Constraint satisfaction for disturbances within `disturbance_bound` with exact `A`, `B`. Fails as infeasible if the tube does not fit |
| safety filter `predictive` | Closest input with a tightened backup sequence | Same assumptions as `robust_mpc`. No stored backup plan: infeasible returns no input |
| safety filter `cbf` | `h(x+) >= (1 - gamma) h(x)` per state face | One sampled step only. Invariance of the box is not certified |
| estimator | Kalman filter, Joseph-form update, chi-square innovation gate | Linear model and the declared covariances |
| identification | Batch least squares with held-out one-step and 20-step error; recursive least squares | Returns a candidate. Nothing is promoted automatically |

A `guarantee` field in the evidence says when a claim does not apply. None of these cover model error in
`A` or `B`, or continuous-time behaviour between samples.

## Sources

| Topic | Reference (DOI) | Reference test |
|---|---|---|
| Relay tuning | Åström & Hägglund 1984 (10.1016/0005-1098(84)90014-1) | Relay estimate against a bisection oracle |
| Anti-windup, bumpless transfer | Åström & Rundqwist 1989 (10.23919/ACC.1989.4790464) | Hand-computed PID sequences |
| Filtering | Kalman 1960 (10.1115/1.3662552) | Joint Gaussian conditioning |
| Riccati | Laub 1979 (10.1109/TAC.1979.1102178) | Scalar closed form, value iteration |
| MPC terminal conditions | Mayne et al. 2000 (10.1016/S0005-1098(99)00214-9) | Backward Riccati recursion, set invariance and maximality |
| Identification | Ljung 2010 (10.1016/j.arcontrol.2009.12.001) | Parameter recovery and held-out rejection |
| Robust MPC | Mayne, Seron & Raković 2005 (10.1016/j.automatica.2004.08.019) | Exhaustive disturbance vertices |
| Barrier functions | Ames et al. 2017 (10.1109/TAC.2016.2638961) | Worst-disturbance barrier inequality |
| Predictive safety filter | Wabersich & Zeilinger 2021 (10.1016/j.automatica.2021.109597) | Unsafe nominal law kept inside the box |

How far these were read: the implementation follows established textbook forms. The journal versions listed
above were **not** read. Two open related texts were consulted through page summaries: the 2018 preprint of
the predictive safety filter (arXiv 1812.05506, first part only) and Agrawal & Sreenath, *Discrete Control
Barrier Functions*, RSS 2017, whose discrete condition matches the one used here. The robust controller uses
constraint tightening in the style of Chisci, Rossiter and Zappa (2001), not the tube-feedback formulation of
Mayne, Seron and Raković.

## Ownership and reuse

| Concern | Owner | Control's use |
|---|---|---|
| Autonomy loop, scheduling | `autonomous_control_loop` | None; the caller owns cadence |
| Planning, trajectory generation | Planning | Consumes timestamped references only |
| Forecasting | Prediction | `reference_from_forecast` turns an issued forecast into a timestamped reference before the loop; no call inside it |
| QP and LP | Optimization `QuadraticSolver`, SciPy | QP through the service plus an independent feasibility and KKT check |
| Rollouts | Simulation `BaseEngine` | `evaluate_controller` |
| Offline gain search | `src/tuning` | `tuning_evaluator` adapts a rollout to a `TrialRecord` |
| Registries | Optimization `RegistryStore` | Versioned plants and strategies |
| Persistence | Safety `SecureMemory` (injected) | Lifecycle and dispatch metadata, no telemetry |
| Approval | Governance `OversightManager` | `OversightApprovalPort` |
| Effects | Execution `CommandGateway` | `GatewayEffectPort` |
| Safety veto, escalation | Safety/Governance (injected) | `SafetyReviewPort`; may block, never widen |
| Audit trail | Provenance `ProvenanceAgent` (injected) | One `control-event` artifact per lifecycle or dispatch fact, never per tick |
| Errors, logging, config | `BaseError`, `logs.logger`, `src/utils/configuration` | Reused |

Before this subsystem SLAI had no feedback control, state estimator, LQR or MPC. The PID in the factory
metrics adapter tunes agent metrics and is not a plant controller; the robot `spin` action is open loop.

## Configuration

The subsystem loads `configs/control_config.yaml` and pins its revision in every session. The agent reads
only the `control_agent` section of `agents_config.yaml`, whose limits can narrow the subsystem's but never
widen them. A changed configuration or plant version is accepted only by `reset_session` with `migrate`.

## Live operation

Off by default. Enabling it requires all of:

1. `live.enabled: true` in the subsystem configuration and the dispatch operations in `allowed_operations`.
2. A protected memory store, an approval port, an effect port and an independent protection signal.
3. A plant in the `unix` time base and a session opened with `mode: live`.

**SLAI has no system-specific actuator handler, interlock, watchdog or verified safe state for Control.**
Those must be built and reviewed for the particular equipment before enabling this. The tests use in-memory
doubles for the actuator and protection signal; no physical equipment has been driven.

Behaviour at the boundary: approvals are bound to tenant, session, system and configuration revisions,
profile and input envelope, and are single-use unless `OversightApprovalPort(max_uses=...)` says otherwise.
A dispatch intent is persisted before the effect. An unknown outcome pauses the session until
`reconcile_dispatch` resolves it; a command is never resent. `applied_input` stays unknown after a gateway
acknowledgement, because an acknowledgement is not a measurement.

## Unsupported and limitations

- Nonlinear, continuous-time, hybrid or output-delayed plants; `D != 0` in closed loop.
- Robust or safety claims under parametric model error; adaptive or online-learned control.
- Invariance certificates for the `cbf` filter.
- Sessions recovered after a restart are paused without controller state and without their last sequence
  number; reset before use. With the `simulation` time base an old observation can then be accepted again.
- Each QP solve takes tens of milliseconds for small problems. Check the measured latency against the sample
  period before choosing MPC.

## Verification

```bash
python -m pytest -q tests/agents/test_control_architecture.py tests/agents/test_control_numerics.py \
    tests/agents/test_control_engine.py tests/agents/test_control_integration.py
python -m benchmarks.control.recheck       # Evaluation Agent recomputes the comparison from raw steps
python -m benchmarks.control.paired        # about six minutes
```

Benchmark run of 2026-12-14 (Linux, Python 3.12, 2 CPU cores, 20 paired seeds, all pre-declared gates met):

| Plant | Quadratic cost: tuned PID / LQR, MPC | RMSE: PID / MPC | p95 ms: PID / MPC |
|---|---|---|---|
| double integrator | 1.290 / 1.257 | 0.0566 / 0.0555 | 0.22 / 29 |
| unstable scalar | 1.213 / 1.208 | 0.0524 / 0.0532 | 0.20 / 22 |
| coupled MIMO | 1.514 / 1.394 | 0.0481 / 0.0527 | 0.13 / 32 |

The model-based advantage on these unconstrained-in-practice scenarios is small, and PID tracks two of the
three plants with lower RMSE at a hundredth of the latency. The benchmark does not exercise active
constraints; the tests do.

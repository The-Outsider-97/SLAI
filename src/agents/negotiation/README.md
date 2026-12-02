# Negotiation Agent

The factory's `negotiation` agent runs nonbinding, finite-domain simulations between two to eight synthetic participants. The caller operates the simulation, including its participant events. A party label has no power to authenticate a person, grant a mandate or authorize an effect. Use disclosed synthetic data in this interface.

## Calling the agent

```python
from src.agents.agent_factory import AgentFactory
from src.agents.collaborative.shared_memory import SharedMemory

agent = AgentFactory().create("negotiation", SharedMemory())
def call(operation, **payload):
    return agent.execute({"operation": operation, "payload": payload})

created = call("create_session", parties=["buyer", "seller"],
               domain={"issues": {"delivery": ["today", "tomorrow"]}}, rounds=4)
session = created["session"]
offer = call("step", session=session, revision=0,
             event={"kind":"offer", "party":"buyer", "terms":{"delivery":"today"}})
advice = call("evaluate_offer", session=session, revision=offer["revision"], party="seller",
              preferences={"issues":{"delivery":{"weight":1, "scores":[0.6, 1]}},
                           "reservation":0.5, "outside":0.4})
```

| Operation | Input and behavior |
|---|---|
| create_session | Ordered unique parties, issue domain, optional seed, round cap and lifetime. Returns an opaque handle scoped to the agent instance. |
| get_status | Handle only. Returns revisions, rounds and acceptance count. |
| step | Handle, expected session revision and one event. Proposers rotate. An offer replaces all previous acceptances. Accept requires the current offer revision. Withdraw closes negotiation. |
| evaluate_offer | A party and its own preference profile. Missing profile requests clarification. Optional strategy and declared counterpart hypotheses. Returns a recommendation without mutating state. |
| mediate | One explicitly disclosed synthetic profile per participant. Selects a neutral candidate using the shared Pareto solver and individually rational Nash gains. |
| evaluate_coalition | Supply groups with members, total value, allocations and outside payoffs to evaluate a partition. Alternatively supply a list of feasible coalition values and individual outside payoffs to search partitions. Disjoint groups must cover every participant. The allocation splits surplus equally after outside payoffs. |
| analyze_outcome | Returns session counts and the exact simulated agreement, including unresolved issues and conditions, after unanimous simulated acceptance. The separate evaluation_record contains counts and categorical outcomes suitable for a host-authorized evaluator; it excludes handles, identities, terms and utilities. |
| close_session | Drops the simulation from the engine immediately. |
| request_commitment | Always fails closed. No task operation reaches a transport, approval service, payment or execution interface. |

Every operation from step through close requires the current revision. Creation and status are the exceptions. No caller-supplied policy, code, configuration path, deadline extension, trusted identity or private memory context is accepted. Handles should be protected. Engine locking serializes events and revision checks; racing updates cannot both succeed. Wall-clock lifetime is enforced using a monotonic clock in the running process. Round usage counts offers. Participants may still respond to the final permitted offer. Unresolved conditional and partial offers require review.

## Models and assumptions

| Component | Method and source |
|---|---|
| preference_model | Reconstructs known utilities from ordered scores for finite discrete or discretized numeric choices. Weights over individual issues and explicit joint conditions must sum to one. The outside option and reservation floor are specified separately. Hard forbidden combinations always precede strategic scoring. |
| bidding_strategy | Deterministic bounded sampling without replacement over the Cartesian product. Hardline keeps the best sampled utility. Time-dependent policies use the ceiling among sampled viable bids, the floor adjusted for discount and exponent 1/beta. The reported exhaustive flag describes search coverage. [Faratin et al., 1998](https://doi.org/10.1016/S0921-8890(98)00029-3) and [2002](https://doi.org/10.1016/S0004-3702(02)00290-4). |
| opponent_model | Windowed frequencies and optional finite Bayesian hypotheses. Each hypothesis declares a prior and a categorical likelihood vector per issue. Updates assume independent selections given a type. The posterior predicts feature frequencies, which serve only as an affinity heuristic. Impossible evidence falls back to frequencies. Limited evidence suppresses the heuristic. [Hindriks and Tykhonov, 2008](https://research.vu.nl/en/publications/opponent-modelling-in-automated-multi-issue-negotiation-using-bay/) and [Baarslag et al., 2016](https://doi.org/10.1007/s10458-015-9309-1). |
| acceptance_strategy | Compares the discounted current bid to the planned continuation and the undiscounted outside/reservation floor. At the final round a feasible current offer still requires the floor. [Baarslag et al., BOA](https://doi.org/10.3233/978-1-61499-419-0-27) and [acceptance conditions](https://research.tudelft.nl/en/publications/effective-acceptance-conditions-in-real-time-automated-negotiatio/). |
| bargaining_engine and mediation_engine | Positive gains use log products. Zero-gain agreements form a separate tie class; negative gains are inadmissible. Known synthetic profiles only. The Rubinstein fixture assumes two parties, a divisible unit surplus, stationary strict per-period discounts, infinite horizon and alternating offers. [Nash, 1950](https://doi.org/10.2307/1907266) and [Rubinstein, 1982](https://doi.org/10.2307/1912531). |
| coalition_engine | Disclosed transferable values, equal surplus sharing and bounded enumeration. Optimality applies only to exhaustive search over the declared model. A candidate carries no consent. [Sandholm et al., 1999](https://www.sciencedirect.com/science/article/pii/S0004370299000363). |
| paired benchmark | Uses paired synthetic seeds and fixed counterpart policies. It is an independent fixture inspired by tournament evaluation. [ANAC 2011 analysis](https://www.sciencedirect.com/science/article/pii/S0004370212001105). |

The implementation requests missing preferences directly. Optimal elicitation cost policies, annealing for complex contracts and general nonlinear mediation remain outside the verified feature set. [Baarslag and Gerding](https://ijcai.org/proceedings/2015/8), [Ito et al.](https://ijcai.org/proceedings/2007/217), [Klein et al.](https://necsi.edu/negotiating-complex-contracts).

## Ownership and data handling

| Owner | Interface and responsibility |
|---|---|
| Base and Factory | `base_agent.BaseAgent.execute` owns lifecycle, audit and the Governance gate. `agent_factory.AgentFactory.create` resolves the canonical name and alias. The agent reads enablement and runtime capacity from the main configuration. Base previews are redacted. |
| Negotiation | Engine pins limits and strategy at construction and fingerprints the effective domain configuration. Construct a new engine to adopt reloaded settings. `utils/config_loader.py` matches the Reasoning façade and delegates to `src.utils.configuration.ConfigBinding`. |
| Optimization | `optimization.modules.pareto_efficiency.ParetoEfficiency.non_dominated` ranks the disclosed feasible candidate set. Sampling and strategic objectives remain negotiation-specific. |
| Safety memory | Host-only `SimulationArchive` uses `SecureMemory.add/get` with a scoped tenant and host-supplied read context. Archive references, expiry and event history support replay into a new synthetic session after restart. Recovery checks scope, configuration and every transition. Raw preferences and session handles are excluded. The host owns store checkpointing, deletion and deployment storage protection. |
| Tuning | `benchmarks/negotiation/tune.py` passes scenario trials to `src.tuning.tuner.HyperparamTuner`. Selection uses the shared grid search. No promotion or artifact writer is configured. |
| External authorities | `src.communication.AgentCommunication`, Governance and Execution retain transport, authorization and external effects. Authenticated external negotiation remains disabled. No private utilities are written to shared memory by the negotiation subsystem. No new ML dependency or model artifact. |

## Verification and release status

Baseline `e8e628740bfb46a6d36f7e472b159e90c95bb635`, November 29, 2026, was the head of the explicitly requested branch `SLAI-v.2.5`. The unmodified Governance runtime suite passed 20 tests. Full pytest collection stopped with 26 errors on that baseline and the same 26 test modules after adding negotiation. Examples include unavailable Torch and missing repository modules under src.training. Focused commands:

```sh
python -m pytest -q tests/agents/test_negotiation.py tests/compliance tests/test_communication_unit.py tests/agents/test_optimization_advanced_v24.py
python -m benchmarks.negotiation.tune
python -m benchmarks.negotiation.paired
python -m benchmarks.negotiation.ablation
```

The offline tuner selected Boulware on seeds 100–109. Evaluation used separate seeds 0–19 against five synthetic counterpart policies. Each strategy played 100 games under identical conditions. Mean own utility includes the outside payoff for no deal.

| Policy | Mean own utility | Agreement rate | Mean offers | Reservation violations |
|---|---:|---:|---:|---:|
| Linear | .3936 | 60% | 6.93 | 0 |
| Hardline | .3507 | 36% | 8.00 | 0 |
| Boulware | .3956 | 60% | 7.76 | 0 |
| Conceder | .3728 | 60% | 5.83 | 0 |

Linear minus Boulware was −.0020 with an approximate seed-clustered 95% interval [−.0043, .0003]. The comparison does not establish a utility advantage over the strongest tested baseline. One-component ablations yielded mean utilities of .3507 with fixed hardline bidding, .3930 with the opponent model removed, and .3810 with floor-only acceptance. Each variant completed the same 100 scenarios with zero reservation violations. The suite lacks a pre-existing SLAI negotiation workflow comparator, acceptance calibration and population-level validation. Real-party identity, mandate and revocation enforcement, protected delivery, live Learning/Adaptive and Provenance handoffs, and production end-to-end approval remain unverified. Simulation archives are host-managed snapshots, not a transactional external commitment journal. External release gates remain open.

The subsystem contains 20 Python files including its three package initializers, plus the agent. The focused run passed 550 tests (111 passing subtests). Running pytest with --continue-on-collection-errors on the unmodified baseline gave 2,023 passed, 48 failed, 20 skipped and 26 collection errors. The pre-existing failures include unrelated learning, animation, geometry, and application tests. The SecureMemory integration test uses the repository's existing optional-dependency shim to import the actual SecureMemory class on a machine without Torch. The archive test verifies state replay across engine instances and tenant isolation. Power-loss recovery of the host storage is unverified.

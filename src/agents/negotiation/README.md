# Negotiation subsystem

Reusable negotiation logic behind `NegotiationAgent` ([`src/agents/negotiation_agent.py`](../negotiation_agent.py)).
The agent is a thin `BaseAgent` façade; strategy, protocol, agreement lifecycle, memory and analysis live here.

**Default posture: advisory.** The subsystem evaluates offers, recommends, simulates and analyses. It sends nothing and
commits nothing unless a deployment has explicitly bound trusted ports (see [Modes](#modes) and [Binding commitments](#binding-commitments)).
A recommendation to accept is never an acceptance, and an acceptance is never a commitment.

## Layout

| File | Responsibility |
| --- | --- |
| `negotiation_engine.py` | Composition root and the public request API (`NegotiationEngine`). One dict request in, one dict result out. |
| `negotiation_session.py` | One session: state, revision, rounds, offers, acceptances, rate limiting, idempotency, snapshot/restore. |
| `negotiation_protocol.py` | Alternating-offer protocol rules: propose, accept (exact id + version + digest), reject, withdraw, cancel. |
| `negotiation_agreement.py` | Agreement record and the `proposed → party_accepted → pending_approval → authorized → committed` lifecycle; approval and execution ports and their adapters. |
| `negotiation_memory.py` | Adapter to `SecureMemory`: session recovery and redacted outcome experience. Disabled when no store is bound. |
| `negotiation_analysis.py` | Outcome metrics (individual rationality, Pareto distance, Nash/welfare references) and bucketed learning records. |
| `negotiation_types.py` | Enums, the validated settings schema (`SETTINGS_SPEC`), `NegotiationSettings`, `RuntimeLimits`, `Offer`, `IssueDomain`. |
| `modules/preference_model.py` | Additive utility with bounded interaction terms, hard floors, evidence origin, elicitation requests. |
| `modules/opponent_model.py` | Counterpart estimate: Bayesian weight hypotheses with a frequency fallback; abstains below `min_confidence`. |
| `modules/bidding_strategy.py` | **B** of BOA: time-dependent concession with multi-issue trade-off. Never returns an offer below the floor. |
| `modules/acceptance_strategy.py` | **A** of BOA: `ac_next`, `ac_const`, `ac_time`, `ac_combi`, behind hard gates. |
| `modules/bargaining_engine.py` | Nash solution, Pareto front (via the shared `ParetoEfficiency`), Rubinstein reference. |
| `modules/mediation_engine.py` | Neutral multi-party proposal from consented, disclosed profiles. |
| `modules/coalition_engine.py` | Exact subset DP, greedy fallback, Shapley / equal-surplus / proportional payoffs. |
| `utils/negotiation_errors.py` | `NegotiationError(BaseError)` taxonomy, codes `NEG-1xxx`. |
| `utils/negotiation_helpers.py` | Validation, canonical JSON, digests, redaction and projection helpers. |
| `utils/config_loader.py` | The shared SLAI config loader, renamed for this subsystem (parity checked by a test). |
| `configs/negotiation_config.yaml` | All strategy, protocol, limit and memory parameters. |

The BDI-style split is **B**idding / **O**pponent model / **A**cceptance (Baarslag et al., 2014); each is replaceable
independently, which `benchmarks/negotiation/ablation.py` exercises.

## Configuration ownership

* `src/agents/base/configs/agents_config.yaml`, section `negotiation_agent`: enablement, allowed operations, default
  tenant, shared-summary publication, and **runtime caps** (`max_sessions`, `max_candidates`, `max_rounds`,
  `max_lifetime_seconds`, `max_message_bytes`, `timeout_seconds`). No strategy parameters.
* `configs/negotiation_config.yaml`: everything the subsystem decides with. Every key is required and validated (type,
  finite value, range, cross-field compatibility); unknown keys are rejected.
* The agent never imports the subsystem loader and never reads or forwards that file. It passes only typed
  `RuntimeLimits`. Limits can **narrow** domain settings, never widen them (an over-cap request is rejected).
* Each session pins the validated configuration fingerprint it was created with (`config_revision`); a restored session
  keeps its original configuration even if the file changes later.

## Operations

All are `NegotiationAgent` methods (each governed through `execute`) and `NegotiationEngine` methods taking a dict.

| Operation | Purpose |
| --- | --- |
| `create_session` | Open a session: `parties`, `domain`, optional `self_party` / `mediator`, `mode`, `preferences`, `rounds`, `strategy`. |
| `get_status` | Public view of a session, plus open elicitation questions. |
| `set_preferences` | Provide or update the principal's own preference profile. |
| `evaluate_offer` | Read-only recommendation (`accept` / `counter` / `reject` / `clarify` / `withdraw`) for a hypothetical offer. |
| `step` | Exactly one protocol event: `offer` (counterpart), `propose` (principal), `accept`, `reject`, `withdraw`. |
| `mediate` | Neutral proposal from consented profiles (the mediator cannot be a party). |
| `evaluate_coalition` | Coalition structure and allocation under a declared value model; every party must consent. |
| `analyze_bargaining` | `nash`, `pareto` (consented profiles) or `rubinstein` reference. |
| `propose_agreement` · `satisfy_condition` | Create the agreement record for the exact agreed offer; mark conditions met. |
| `request_authorization` · `authorize_agreement` · `commit_agreement` · `reconcile_agreement` | The authority lifecycle below. |
| `close_session` · `analyze_outcome` · `delete_session` | Close, analyse (optionally record a redacted experience), delete. |

Every agent result uses the envelope `{"ok": True, "status": "success", "operation", "mode", "data"}`. Failures are
normalised by `BaseAgent` into `{"status": "failed", ...}`; the agent does not re-run a rejected request.

```python
agent = AgentFactory().create("negotiation_agent", shared_memory)
domain = {"issues": {"price": {"type": "numeric", "min": 10, "max": 100, "step": 10}, "delivery": ["fast", "standard", "slow"]}}
prefs = {"origin": "confirmed", "reservation": 0.3, "issues": {
    "price": {"weight": 0.7, "direction": "decreasing"},
    "delivery": {"weight": 0.3, "scores": {"fast": 1, "standard": 0.5, "slow": 0}}}}
sid = agent.create_session(parties=["buyer", "seller"], self_party="buyer", domain=domain, preferences=prefs)["data"]["session"]["session_id"]
out = agent.step(session_id=sid, event={"type": "offer", "party": "seller", "terms": {"price": 90, "delivery": "slow"}})
out["data"]["decision"]   # {"decision": "counter", "reason_codes": ["below_reservation"], ...}
```

## Modes

| Mode | Behaviour |
| --- | --- |
| `advisory` (default) | Recommend only. Nothing is sent. `commit_agreement` is refused. |
| `simulation` | As advisory; for rehearsals and tests. |
| `represented_party` | May deliver offers (only when `external.enabled`) and commit an authorised agreement. Acceptances need a host-verified identity. |
| `neutral_mediator` | Mediator session; acceptances need a host-verified identity; the mediator never holds a principal's preferences. |

External delivery is off (`external.enabled: false`) and additionally requires a bound `AgentCommunication`, a
`represented_party` or `neutral_mediator` session and, by default, an installed Governance effect boundary. Delivery
uncertainty is reported (`unknown` with the message id), never retried, and never rolls back the recorded offer.

## Hard limits (they bind even explicit instructions)

* No own offer and no acceptance below the effective floor (`reservation`, and the outside alternative when
  `respect_batna`). Estimated or unconfirmed preferences can never support an accept recommendation.
* An acceptance must name the exact offer id, version and digest; only a recipient may accept; the proposer cannot accept
  its own offer; replays are idempotent; expired or closed sessions accept nothing.
* The principal's own utilities, reservation and counterpart beliefs are never logged, previewed, or published.
  `NegotiationAgent._preview` redacts task content; the SharedMemory summary holds ids, status, revision and counts only.
* Tenant isolation: a session is addressed by `(tenant, session_id)`; another tenant cannot read, step or restore it.

## Binding commitments

`proposed → party_accepted → pending_approval → authorized → committed`, with the agreement bound to its exact content
(`Agreement.digest`). Human approval is required unless a verified delegated mandate is bound
(`agreement.allow_delegated_mandate`, off by default; `require_human_approval` cannot be disabled).

1. `request_authorization` creates an approval through `OversightManager` (`OversightApprovalPort`); the digest is part
   of the `ProcessingContext` attributes, so any change fails verification with `material_change`.
2. `authorize_agreement` re-verifies; a pending, rejected, expired or revoked approval does not advance.
3. `commit_agreement` re-verifies and consumes the single-use approval immediately before the effect, then commits
   through `CommandGateway` (`GatewayCommitPort`) with a deterministic idempotency key.
4. A definitive failure (denial, rejection) returns the agreement to `party_accepted` and spends the approval. An
   exception or `INDETERMINATE` outcome gives `commit_unknown`, which is **never retried automatically**;
   `reconcile_agreement` resolves it only from the execution journal.

The trusted ports are installed by the composition root with the **module-level** function
`src.agents.negotiation_agent.bind_trusted_runtime(agent, memory_store=, communication=, approvals=, committer=, mandates=, identity_resolver=)`.
It is deliberately not a public method: public methods become delegable Governance capabilities. Binding is additive;
a port that is not passed keeps its current binding. The adapter never authenticates anyone; identity comes from the
host-supplied `identity_resolver(session_id, party)`.

## Reused SLAI services (not reimplemented)

| Need | Service |
| --- | --- |
| Agent lifecycle, governed `execute` gate, failure normalisation | `BaseAgent`, `runtime_contracts`, `agent_factory` |
| Agent config and contract | `main_config_loader`, `assert_valid_config_contract` |
| Pareto dominance | `src.agents.optimization` `ParetoEfficiency` |
| Offline strategy tuning | `src.tuning` `HyperparamTuner` (`benchmarks/negotiation/tune.py`) |
| Human approval | `governance.human_oversight.OversightManager` |
| Effectful commitment | `execution.command_gateway.CommandGateway` |
| Delivery | `communication.AgentCommunication` (sender-bound; no inbound API exists) |
| Persistence | `safety.secure_memory.SecureMemory` (tenant-scoped, TTL, purpose) |
| Cross-agent summaries | `collaborative.shared_memory.SharedMemory` |
| Logging | `logs.logger` (`get_logger`, `PrettyPrinter`) |

## Method notes and deviations

* Time-dependent concession `r + (u_max − r)(1 − t^(1/β))` (Faratin, Sierra & Jennings, 1998). `t` is the normalised
  offer index, `index / (max_rounds − 1)`.
* Acceptance rules after Baarslag, Hindriks & Jonker (2014). The hard gates run first and cannot be overridden by a rule.
* Counterpart model: finite Bayesian weight hypotheses in the style of Hindriks & Tykhonov (2008). **This is a heuristic
  adaptation**, not a reproduction of their algorithm, and it falls back to value frequencies when confidence is low.
* Nash solution (Nash, 1950) in log form with an explicit zero-gain case; Rubinstein (1982) closed form
  `(1 − δ₂)/(1 − δ₁δ₂)` as a *reference* under its stated assumptions (infinite horizon, complete information).
* Mediation: single-text style with issue-package coordinate ascent (Klein et al., 2003; Ito, Hattori & Klein, 2007).
* Coalitions: exact dynamic programme over subsets; above the node budget a greedy partition is returned with the proven
  upper bound `Σᵢ maxₛ∋ᵢ v(S)/|S|` and its gap. **No approximation guarantee beyond that bound is claimed.**
* The Pareto front is computed over at most `bargaining.frontier_limit` distinct utility vectors; truncation is reported.

## Limitations

* Outcome utilities are only as good as the supplied or confirmed preferences; analyses are advisory and no legal review
  is performed. `legal_effect` on an agreement is informational.
* The counterpart model is estimated from observed offers only. On the bundled benchmark fixture (non-reactive scripted
  counterparts) switching it off changed no outcome, so no benefit from it is claimed.
* Session recovery needs a bound `SecureMemory`; without one, sessions live in process memory only.
* The agent does not support checkpointing (`CHECKPOINTING_SUPPORTED = False`); recovery goes through the memory adapter.
* External delivery and binding commitments have been exercised against the real `OversightManager`, `CommandGateway`
  and `AgentCommunication` classes in tests, not against a live counterpart or production approval workflow.

## Verification

```text
python -m unittest tests.agents.test_negotiation_agent tests.agents.test_negotiation_protocol_security tests.agents.test_negotiation_integration
python -m benchmarks.negotiation.paired      # exit code 1 if a pre-declared gate (G1–G5) is not met
python -m benchmarks.negotiation.ablation    # one BOA component varied at a time, paired intervals
python -m benchmarks.negotiation.tune        # offline selection with HyperparamTuner; nothing is promoted
```

The benchmark fixture uses scripted, non-reactive counterparts (`cooperative`, `competitive`, `hardline`,
`nonstationary`, `infeasible`) and tests the *engine*; it is not evidence about real counterparts.

## References

* Baarslag, T., Hindriks, K., Hendrikx, M., Dirkzwager, A., Jonker, C. (2014). Decoupling negotiating agents to explore the space of negotiation strategies (BOA).
* Baarslag, T., Hindriks, K., Jonker, C. (2014). Acceptance conditions in automated negotiation.
* Baarslag, T., Hendrikx, M., Hindriks, K., Jonker, C. (2016). Learning about the opponent in automated bilateral negotiation: a comprehensive survey of opponent modeling techniques.
* Faratin, P., Sierra, C., Jennings, N. (1998). Negotiation decision functions for autonomous agents.
* Faratin, P., Sierra, C., Jennings, N. (2002). Using similarity criteria to make issue trade-offs in automated negotiations.
* Hindriks, K., Tykhonov, D. (2008). Opponent modelling in automated multi-issue negotiation using Bayesian learning.
* Klein, M., Faratin, P., Sayama, H., Bar-Yam, Y. (2003). Protocols for negotiating complex contracts.
* Ito, T., Hattori, H., Klein, M. (2007). Multi-issue negotiation protocol for agents: exploring nonlinear utility spaces.
* Nash, J. (1950). The bargaining problem. · Rubinstein, A. (1982). Perfect equilibrium in a bargaining model. · Shapley, L. (1953). A value for n-person games.

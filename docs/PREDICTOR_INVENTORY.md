# Predictors in SLAI

Checklist item 05.01. One line per component that predicts something, who owns it and what may use it. "Statistical" means the output is an estimate that can be wrong; calculations from fixed rules or contracts are listed separately.

## Statistical predictors

| Owner | Component | Predicts | Horizon | Known at prediction time | Version | Used by | Authority |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Prediction | `prediction/` | Any numeric, category, state or time-to-event target | Up to 100 steps, per request | Values available at `as_of` | Model version, configuration revision and input digest on every result | Any agent through `PredictionAgent`; optional links to Learning, Adaptive, Control | Advisory |
| Planning | `plan_success_predictor.py` | Success, replanning, resource and deadline risk, duration of a whole plan | One plan | The plan before execution | JSON checkpoint | Planning; Prediction through the `plan_success` adapter | Advisory; Planning decides |
| Planning | `heuristics/*` | Chance that a method solves a task | One task | Task, world state, method history | Trained in place | `HeuristicSelector` | Ranks methods |
| Financial | `financial_intelligence.py` | Market or metric series | Per request | Observations up to `as_of` | Method or registered model name | Financial; Prediction through the `financial` adapter | Analysis only |
| Quality | `modules/quality_predictor.py` | Risk that a data batch is blocked, likely defect family | One batch | Sample, schema and history before the checks | JSON checkpoint; default `shadow` | Quality workflow | Never replaces a check |
| Network | `delivery_predictor.py` | Useful waiting time, whether a retry will help | One delivery attempt | Endpoint history | JSON checkpoint or transparent heuristic | Network | May only veto a retry |
| Collaborative | `delegation_ranker.py`, `task_routing_policy.py` | Best eligible agent or route | One task | Task features | JSON checkpoint | Collaborative, Orchestrator | Ranks permitted choices only |
| Learning | `strategy_selector.py`, learner networks | Best strategy or action | One step | Current state | Weights digest | Learning | Inside the action guard |
| Adaptive | `modules/neural_network.py`, `sgd_regressor.py` | Skill value | One step | Current state | Weights | Adaptive | Policy limits apply |
| STEM | `modules/domain_surrogate.py` | Output of a domain model within its trained range | One evaluation | Inputs | Checkpoint | STEM | Surrogate for a calculation |
| QNN | `variational_classifier.py` | Class probabilities | One sample | Features | Weights | QNN | Experimental |
| Alignment | `value_embedding_model.py` | Human preference between options | One comparison | Embeddings | Weights | Alignment | Evidence for review |
| Safety | `modules/neural_network.py` | Threat class | One request | Request features | Weights; `review` when missing | Safety | Can only make a decision stricter |
| Control | `modules/state_estimation.py` | Next state of a declared linear system | One control step | Measurements | Declared model | Control | Inside the control loop |

## Calculations that are not forecasts

- `financial_subscription.py` projects renewals from signed contracts.
- `reasoning_cause_effect.py` follows a declared causal model.
- The Simulation Agent runs scenarios. Prediction marks its results `scenario_trajectory` and accepts no outcome for them.
- The `predict()` method on other agents reports what the agent would do with a request; it does not estimate a future value.

## Consolidation decision

- Plain time-series, category, state and survival forecasts belong to the Prediction Agent. New ones are added there, not in another agent.
- Predictors tied to an owner's own features and labels stay with that owner and are reached through an adapter, because moving them would copy the owner's definitions.
- Financial's simple forecaster stays for exact decimal money values. For other series it is the baseline Prediction is measured against.

# Prediction

Advisory forecasting for SLAI: series forecasting, state and trajectory estimation, categorical and
time-to-event prediction, uncertainty, rolling-origin backtests, calibration artifacts, outcome
reconciliation and degradation reports.

Prediction is **not** an action authority. It never executes, schedules, authorises or retrains anything
because of a forecast. Forecasts are observational; nothing here supports a causal claim.

## Ownership

| Concern | Owner | What Prediction does |
|---|---|---|
| Whole-plan outcome model, features, labels, fallback | Planning (`PlanSuccessPredictor`) | Adapter `plan_success` calls `predict_plan`; Planning's `observe` stays Planning's |
| Market data types, decimals, registered financial models, backtests | Financial (`FinancialIntelligence`) | Adapter `financial` calls `forecast`; values are also returned as exact decimal strings |
| Training, checkpoints | Learning, `src/tuning` | Fits only small statistical parameters on the supplied history |
| Policy adaptation / action selection / real-time control | Adaptive / Planning / Control | None of these are done here; see Connections |
| Rollouts | Simulation | Adapter `simulation` calls `execute` and summarises the sampled trajectories |
| Kalman filtering inside a control loop | Control | Prediction has its own forecasting filter; a test checks it agrees with Control's `predict`/`update`. Generic code does not import a specialist agent |
| Model files | host (for example `src.agents.model_hub`) | Accepts preloaded objects with an allowlisted manifest; never deserialises |
| Storage, encryption, retention | `SecureMemory` | Forecast records, when a store is bound |
| Registry | `optimization.registries.base_registry.RegistryStore` | Predictors, adapters, calibration artifacts |
| Provenance | `ProvenanceAgent` | `artifact` events for issued, outcome, calibration and deletion |
| Acceptance of results | Evaluation Agent | `independent_comparison` recomputes results from raw cases |

Reviewed and deliberately not reused as forecasters: Quality's `QualityPredictor` and Network's
`DeliveryPredictor` (domain-specific models with their own owners), Financial's subscription cash-flow
forecast (contract arithmetic), `reasoning/` (inference, not time series) and `adaptive/` (online policy
learning). No behaviour of any of them changed.

## Layout

18 modules, plus `src/agents/prediction_agent.py`.

```
prediction_engine.py        facade: validate, pin settings, budgets, dispatch, record
prediction_types.py         settings, limits, targets, horizons, manifests
prediction_data.py          as-of vintages, grid, missing data
prediction_registry.py      allowlists, predictors, adapters, calibration artifacts
prediction_selection.py     eligibility, choice against baselines, ensemble weights
prediction_uncertainty.py   conformal, adaptive conformal, Gaussian/Student-t, temperature
prediction_evaluation.py    proper scores, rolling origins, block bootstrap
prediction_monitor.py       reconciliation, health, drift
prediction_memory.py        tenant-scoped forecast index over SecureMemory
models/                     temporal_models, state_models, event_models
utils/                      config_loader, prediction_errors, prediction_helpers
configs/prediction_config.yaml
```

## Configuration

* `prediction_agent` in `src/agents/base/configs/agents_config.yaml`: enabled, allowed operations, tenant
  default, shared-memory settings and agent caps. The agent reads nothing else.
* `configs/prediction_config.yaml`: every numerical choice. Unknown or missing keys fail.

Agent caps reach the subsystem only as `RuntimeLimits`; the stricter value wins. A request cannot widen a
limit. `reload_config()` validates a new snapshot and swaps it atomically; a running request keeps the
revision it started with, and each result states its `config_revision`.

## Operations

All public methods go through `BaseAgent.execute`, so an enforcing Governance gate stops them before any
work. `tenant_id` comes from the payload (default `default`); if a `governance_context` names a tenant, a
different payload tenant is refused. **The host must authenticate the tenant**: without a governance
context it is a caller's assertion.

| Operation | Writes | Purpose |
|---|---|---|
| `predict` | forecast record, provenance, id-only summary | One forecast, or an abstention |
| `backtest` | nothing | Rolling-origin comparison against naive |
| `evaluate_predictions` | nothing | Score supplied pairs or reconciled forecasts |
| `submit_outcome` | outcome on the record, monitor, provenance | Bind an observation to a forecast step |
| `get_prediction` | nothing | Forecast, state, outcomes |
| `get_model_status` | nothing | Built-in, registered and bound models |
| `get_predictive_health` | nothing | Error, coverage, drift, and what was left unscored; advice only |
| `calibrate` | candidate artifact, provenance | No effect until a host approves it |
| `delete_prediction` | removes a record | Not allowed by default |

Effects are in-process computation plus writes to the bound protected store; there is no network,
subprocess, file or command effect.

Composition-root functions (deliberately not agent methods):

```python
from src.agents.prediction_agent import bind_trusted_runtime, approve_calibration

bind_trusted_runtime(agent, memory_store=secure_memory, provenance=provenance_agent,
                     predictors=[(manifest, preloaded_model)],
                     adapters={"plan_success": plan_success_predictor, "financial": financial_intelligence,
                               "simulation": simulation_agent})
approve_calibration(agent, tenant_id, artifact_id, approver="reviewer-id")
```

## Request and result

```python
out = agent.predict(
    target={"target_id": "load", "type": "continuous", "unit": "kW"},
    horizon={"steps": 3, "step_seconds": 60},
    data={"observations": [{"observed_at": t, "value": v} for t, v in history]},   # optional available_at
    model={"id": "auto", "seasonal_period": 24},
)
# later, once the step has actually been observed (a future observation time is refused)
agent.submit_outcome(forecast_id=out["data"]["forecast_id"], target_id="load", step=1,
                     observed_at=out["data"]["forecasts"][0]["time"], value=41.2)
```

A result states: forecast and correlation ids, tenant, target, horizon, issue time, data cutoff, forecast
origin, validity, input schema and digest (and `dataset_ref` if given), model id, version and artifact
digest, selection evidence, configuration revision, assumptions, result kind, warnings, status and, per
step, the point, and intervals and quantiles only where the evidence supports them.

`status`: `issued`; `limited` (usable, but something is missing and a warning says what); `abstained` (no
forecast, with a reason: `insufficient_history`, `stale_data`, `missing_data`, `out_of_support`,
`insufficient_event_support`, `not_identified`, `model_unavailable`). A forecast is marked unusable once
expired. An outcome is idempotent when identical; a different value needs `revision` one higher.

## Connections to other agents

All are off until the host turns them on. None lets Prediction act, and none runs inside a control loop.

| With | Turn on | What flows | What does not |
|---|---|---|---|
| Learning | `prediction_agent.publish_learning_evidence` | When every step of a forecast has an outcome: one `evaluation` signal with mean absolute error or Brier score, `validated: false`, into Learning's inbox | Never `metric: reward`, so no reward statistics or training labels |
| Adaptive | `prediction_agent.publish_advisory` and `adaptive_agent.consume_prediction_advisory` | Per tenant and target: reliability, alerts, freshness, forecast id (first step only with `advisory_include_distribution`). A `degraded` advisory stops learned skill guidance from overriding the policy | No action or skill is chosen from a forecast |
| Simulation | `adapters={"simulation": agent}` | State targets with `model.id: simulation`: sampled rollouts of a model the host registered there, summarised per step | Not a real-world forecast: `scenario_trajectory`, always `limited`, takes no outcome |
| Control | call `reference_from_forecast` before the loop | An issued state or continuous forecast becomes a timestamped `reference` for `track_trajectory` | Control still checks units, frame, time, feasibility and envelope; abstentions, probabilities and scenarios are refused |

The learning signal and the advisory are the exceptions to "shared memory receives only ids".

```python
# Simulation: what would happen under these actions, according to a registered model
agent.predict(target={"target_id": "tank", "type": "state", "unit": "m"},
              horizon={"steps": 3, "step_seconds": 60},
              data={"state": [1.0], "observed_at": t, "actions": [1.0, 1.0, -1.0]},
              model={"id": "simulation", "parameters": {"simulation_model_id": "tank", "samples": 400, "seed": 5}})

# Control: build the reference once, outside the loop
from src.agents.control.modules.trajectory_tracking import reference_from_forecast
reference = reference_from_forecast(agent.get_prediction(forecast_id=fid)["data"], origin_time=control_time_at_origin,
                                    initial=measured_state, units=["K"], frame="plant", kind="states")
control_agent.track_trajectory(session_id=sid, observation=obs, trajectory=reference["trajectory"])
```

## Models and assumptions

| Target | Models | Uncertainty |
|---|---|---|
| continuous | `naive`, `seasonal_naive`, `drift`, `holt` (damped ETS), `ar_ridge`, `bayesian_ar`, `auto`, `ensemble` | conformal from out-of-sample errors; `adaptive_conformal`; Student-t for `bayesian_ar` |
| state | `kinematic`, `linear_state`, `kalman` | propagated Gaussian covariance, **model-based, not empirically calibrated**; none if no noise is declared |
| categorical | `category_frequency`, `hmm` (declared parameters), registered classifier, `plan_success` | counts; model-implied (`limited`); approved temperature |
| event time | `kaplan_meier` | log-log Greenwood; refuses beyond follow-up; assumes independent censoring |

### Experimental models

`gp`, `particle` and `cox` run only when a request names them, are never picked by `auto`, and their results
are marked `limited`.

| Model | Use | Request | Refuses or warns |
|---|---|---|---|
| `cox` | Survival for one subject from numeric covariates | `data.events[].covariates`, `data.subject` | Too few events, subject outside the observed range, separation or collinearity, proportional hazards rejected, beyond follow-up |
| `particle` | State estimation with heavy-tailed sensor noise, or a registered nonlinear model | `parameters: {A, Q, R, C?, observation_df?}`, or an allowlisted state model (`initial`, `transition`, `log_likelihood`) | Warns when the particle cloud nearly collapses; intervals are model-based |
| `gp` | Continuous series with smooth nonlinear dependence | as other series models | Needs `gp_lags + 20` points |

With a declared `seasonal_period`, `ar_ridge` models seasonal differences (needs `period + 12` points).
`auto` chooses on earlier origins, keeps the best simple baseline unless another model improves on it by
`min_relative_improvement`, and calibrates on later origins.

Backtests are leak free: each origin sees the vintage available at its decision time. They never change
live calibration or monitoring.

### Sources

| Method | Source | Test |
|---|---|---|
| Damped exponential smoothing | Hyndman et al. 2002, IJF 18(3) | `test_prediction_numerics.SeriesModelTests` |
| Ridge AR | Hoerl & Kennard 1970, 10.1080/00401706.1970.10488634 | augmented least squares |
| Kalman prediction | Kalman 1960, 10.1115/1.3662552 | hand recursion; parity with Control |
| HMM filtering | Rabiner 1989, 10.1109/5.18626 | enumeration of every path |
| Product-limit survival | Kaplan & Meier 1958, 10.1080/01621459.1958.10501452 | published 6-MP remission curve |
| Forecast combination | Bates & Granger 1969, 10.1057/jors.1969.103 (correlations ignored) | determinism and answering tests |
| Proper scores | Gneiting & Raftery 2007, 10.1198/016214506000001437 | CRPS against sampling |
| Calibration diagnostics | Gneiting, Balabdaoui & Raftery 2007, 10.1111/j.1467-9868.2007.00587.x | coverage tests |
| Adaptive conformal | Gibbs & Candès 2021, NeurIPS 34 | widening after shift |
| Temperature scaling | Guo et al. 2017, ICML | recovery of a known factor |
| Rolling origin | Tashman 2000, IJF 16(4) | vintage and leakage tests |
| MASE | Hyndman & Koehler 2006, 10.1016/j.ijforecast.2006.03.001 | undefined-scale test |
| Window drift test | Bifet & Gavaldà 2007, 10.1137/1.9781611972771.42 | shift and stable streams |
| Proportional hazards | Cox 1972, 10.1111/j.2517-6161.1972.tb00899.x; Breslow ties | published 6-MP coefficient and error; brute-force likelihood |
| Schoenfeld residual screen | Schoenfeld 1982, Biometrika 69(1) | crossing hazards are refused |
| Bootstrap particle filter | Gordon, Salmond & Smith 1993, 10.1049/ip-f-2.1993.0015 | agreement with the Kalman filter |
| Gaussian-process regression | Rasmussen & Williams 2006, algorithm 2.1 | logistic map |

## Errors

`PredictionError` subclasses `BaseError`; contexts carry names and counts, never data.

| Code | Class | Code | Class |
|---|---|---|---|
| PRD-1000 | base | PRD-1300 | budget |
| PRD-1100 | configuration | PRD-1310 | timeout |
| PRD-1200 | validation | PRD-1400 | authorization |
| PRD-1210 | unsupported model | PRD-1500 | dependency |
| PRD-1220 | model artifact | PRD-1600 | persistence |
| PRD-1230 | numerical | PRD-1700 / 1710 | unknown forecast / conflicting outcome |

## Evaluation

```
python -m benchmarks.prediction.evaluate [--first-seed 100]
python -m benchmarks.control.recheck
```

Synthetic data only; 90% nominal intervals; 3-step horizon. Series and Kalman verdicts use the Evaluation
Agent's `forecast` gates (error ratio ≤ 1.00, upper 95% block bound ≤ 1.05, coverage ≥ 0.85). Kaplan–Meier
and HMM are scored by Brier score with the same ratio gates and no coverage gate, a variant defined in the
benchmark script. In the series rows A is Financial's forecaster with its best baseline per series and B is
this subsystem with `auto`.

| Family | ratio B/A (seeds 0–9) | ratio B/A (held-out seeds 100–109) | gates |
|---|---|---|---|
| AR(2) | 0.99 | 0.94 | met / met |
| seasonal with trend | 0.79 | 0.78 | met / met |
| mean reverting | 0.87 | 0.86 | met / met |
| random walk | 1.002 | 0.996 | **not met** (tie above 1.00) / met |
| abrupt level shift | 0.92 (coverage 0.83) | 0.92 (coverage 0.85) | error met / met, **coverage gate 0.85 not met** (0.828, 0.848) |
| all series | 0.91 | 0.90 | met / met |

Against their own simple baselines (not redrawn for the held-out run): Kaplan–Meier 0.89 (Brier), HMM with
true parameters 0.73 (Brier), Kalman with a correct model 0.38 (absolute error).

Disclosure: the first run failed the seasonal family (ratio 1.14) and missed every level shift. Seasonal
differencing for `ar_ridge` and the recent-miss binomial test were added **after** seeing it; the gates were
not changed, and the held-out seeds were run afterwards.

Cost on two CPU cores: median about 20 ms per `auto` forecast of 160 points (Financial's baseline: 0.2 ms);
about 1.3 MiB traced peak for 2000 points and 12 steps; the governed agent path returned identical numbers.

### Experimental models

```
python -m benchmarks.prediction.optional_models [--first-seed 500]
```

Gates were written before the first run and nothing was tuned afterwards. Ratios are against the simpler method.

| Gate | seeds from 0 | held-out, from 500 |
|---|---|---|
| Cox / Kaplan–Meier Brier, covariates matter (≤ 0.95) | 0.79 | 0.78 |
| Cox 90% interval coverage (≥ 0.83) | 0.88 | 0.90 |
| Cox / Kaplan–Meier Brier, covariates irrelevant (≤ 1.02) | 1.01 | 1.01 |
| Cox abstains on crossing hazards (≥ 80%) | 100% | 100% |
| particle / Kalman RMSE, Gaussian noise (≤ 1.02) | 1.00 | 1.01 |
| particle (Student-t) / Kalman RMSE, 5% gross errors (≤ 0.85) | 0.40 | 0.40 |
| GP, logistic map (≤ 0.90) | 0.15 | 0.15 |
| GP, threshold autoregression (≤ 0.90) | **1.01, not met** | **1.03, not met** |
| GP, mean reverting (≤ 1.10) | **1.10, not met** | **1.12, not met** |
| GP, AR(2) / seasonal / random walk (≤ 1.10) | 1.02 / 0.95 / 1.07 | 1.04 / 0.90 / 1.05 |

The GP is worth trying only where a series has a clearly smooth nonlinear pattern; "nonlinear" alone is not
enough, as the threshold case shows.

Degradation reports on 20 streams each, after 60 stable outcomes: noise growing four-fold was flagged in all
20 (median 11 outcomes); a five-deviation level jump was flagged in only 2, because the autoregression
absorbs it within a few steps; no false alarms.

### Real series

`python -m benchmarks.prediction.real_data` replays 13 public series (Nile flow, sunspots, CO2, sea temperature, equipment
orders, eight US macro series) with gates written before the first run. Run of 23 December 2026: error 0.75 of the best simple
baseline chosen beforehand (geometric mean, 95% upper bound 0.94, worst series 1.02), quantile loss 0.81, 90% intervals cover
90% (worst series 85%). The gain comes from series with a season, a cycle or persistence; on most macro series `auto` ties
with the baseline. Forecasts in the narrower half of the intervals have about half the average error, so interval width is a
usable reason to abstain. The macro series are related, so the bound over series is optimistic.

### Jumps in level

When the model misses in one direction three times running, each time by more than 95% of its earlier errors, the series is
treated as having jumped: earlier values are moved to the new level, models are chosen and calibrated again, intervals are
widened for the uncertain size of the jump, and the result says so (`diagnostics.level_shift`, a warning, and the health alert
`level_shift`). Missed jumps fell from 18 to 3 of 20 streams; 2 of 20 streams gave a false alarm (before: none). The first two
or three forecasts after a jump are still wrong, which is why coverage stays just below its gate there.

## Limits and open items

* An abrupt shift breaks interval coverage for the first few steps; `adaptive_conformal` is opt-in and has not been
  benchmarked here.
* Forecasts, outcomes, health windows and calibration artifacts survive a restart in the journal
  (`prediction_agent.journal_path`; append-only, checked by digest, not encrypted). Registered models are bound again by the host.
* Outcome locking and limits are per process, not across processes.
* Timeouts are cooperative: a registered predictor that hangs is not interrupted.
* `cox`, `particle` and `gp` are experimental; do not promote them without evidence from the real workload.
  Cox takes fixed numeric covariates only (no time-varying covariates or strata).
* Not implemented: Bayesian survival, automatic retraining.
* No workload of a SLAI user has been evaluated, only public series. Run in shadow mode and collect outcomes before any advisory
  promotion; do not claim production readiness from these results.

# Governance Agent - architectural completion (GOV-P0/P1/P2)

Software documentation, not legal advice and not a compliance certificate. Status per requirement and the measured evidence are in the
final report delivered with this change; this file records configuration, behaviour changes and how to reproduce the numbers.

## New and changed modules (`src/agents/governance/`)
| Module | Requirement |
|---|---|
| `classification_evidence.py` | GOV-P0-01 signed, payload-bound classification evidence (reusable by default; only `single_use` is consumed) |
| `human_oversight.py`, `processing_context.py` | GOV-P0-02 fingerprint v2 approval binding; `request_approval(..., triage=)`; `pending(now)` |
| `effect_boundary.py`, `agent_gate.py`, `base_agent.py` | GOV-P0-03 runtime enforcement |
| `conditions.py` | GOV-P1-01 conditional-approval lifecycle |
| `coordination.py` | GOV-P1-02 specialist contracts, selective invocation, evidence contract, TTL cache |
| `risk_classification.py` | GOV-P1-03 profile registry; dated ruleset (`RULESET_VERSION`, `PROHIBITED_APPLICABLE_FROM`) |
| `adaptive.py` | GOV-P1-04 advisory adaptive governance (modes off / shadow / enforce, default shadow) |
| `policy_resolution.py` | GOV-P1-05 strata, cumulative applicability, deterministic resolution (can only tighten) |
| `reassessment.py` | GOV-P1-06 event-driven reassessment, leases, change bus |
| `decision_intel.py` | GOV-P2-01 review priority and analytics |
| `tests/compliance/benchmarks/bench_quality.py` | GOV-P2-02 FP/FN, percentiles, adaptive evaluation, triage simulation |

## Configuration keys (`governance_agent` section)
`agent_gate`, `ai_system_profiles`, `profile_admin_roles`, `classification.use_privacy_agent`, `lease_ttl_seconds`, `max_active_leases`,
`adaptive` (`mode`, `min_samples`, `min_sources`, `max_per_source`, `max_per_source_per_hour`, `escalate_threshold`, `min_validation`,
`max_false_positive_rate`, `max_escalation_rate`, `drift_tolerance`, `min_live_outcomes`). Runtime dependency of the stack: `colorama`.

## Behaviour changes to plan for
- `classification_verified=True` is deprecated; use signed classification evidence.
- Registering an AI-system profile requires an identity holding an authorised role.
- `authorize(..., coordination=)` with a fingerprint mismatch yields BLOCK `GOV-COORD-05`.
- Adaptive governance ships in `shadow`: it never changes a decision until an operator promotes a validated model and switches to `enforce`.

## Reproduce
- Suite: `python -m unittest discover -s tests/compliance -t .`
- Quality benchmark: `python -m tests.compliance.benchmarks.bench_quality --json out.json` (`--smoke` for CI; exits non-zero on any
  false negative / false positive in the labelled corpus). Corpora are synthetic; latency is for the machine that ran it.

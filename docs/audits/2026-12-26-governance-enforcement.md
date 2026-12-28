# Governance enforcement: GOV-030 to GOV-034

- **Date:** 26 December 2026
- **Base:** `SLAI-v.2.5` at `a6622e0b`. The desktop working tree had the same source, tests and workflows. `main` is at `8b14b871`, the commit the audit of 25 December looked at.
- **Input:** the reconstructed audit and implementation prompt of 25 December. Every finding was checked against the code first.
- **Release recommendation:** still withheld. The code works and is tested on Linux. GitHub has not run it, Windows has not run it, and no deployment is configured for enforcement.

## The decision that stays with the owner

On 23 December the owner decided that Governance records and blocks severe cases. The audit asks for fail-closed production behaviour. Both exist now: `enforcement_profile: observation` is shipped and behaves as decided, `production` fails closed. Switching today would stop the applications, because none of them supplies signed identities and classified data.

## Findings

| Finding | Was it real? | Now |
| --- | --- | --- |
| GOV-030 enforcement | Yes, and worse than recorded | One profile above the three settings; production fails closed everywhere |
| GOV-031 binding and revocation | Yes | Six holes reproduced, closed and tested; evidence must match the data |
| GOV-032 CI failures | Yes, two causes | One repaired here; the other is the GitHub account |
| GOV-033 triggers | Partly: `compliance.yml` was already right, `communication-native.yml` was the workflow described | Both branches and the missing files are covered |
| GOV-034 swallowed errors | Yes | Every attempt is accounted for; an unexpected error invalidates the experiment |

### GOV-030

Reproduced before the change: with `require_for_agent_creation: true` and a Governance Agent that cannot start, the first `create()` failed and **the second one succeeded** without a gate. A second thread did not wait for the start-up in progress either.

- `governance/enforcement_profile.py` resolves one posture. A value it does not recognise means production. The environment can only tighten it, and a process cannot leave production.
- Without a gate, effect boundary or delegation authoriser, production refuses executions, governed effects and delegations. In observation they pass, are counted in `ungoverned_executions`, and are logged.
- The factory creates nothing in production unless Governance runs, is ready and enforces. Agents without a registered capability, or covered by an emergency stop, are not created. The class is not even imported.
- `BaseAgent.call_external` ran every action except `execute` without the gate. It passes the gate now.
- **Authorised calls did not work for STEM, Animation and Optimization.** They refuse unknown fields, and the governance context was one. The gate now keeps the context to itself.

### GOV-031

Each of these was accepted by the old code (scripted, then made a test):

1. Consent withdrawn while the decision was being made: the authorisation stayed valid.
2. Two overlapping reassessments: the older one re-activated an authorisation the newer one had cancelled.
3. `personal=False` from the caller opened a transfer to another country and recipient.
4. A replaced context widened the destination and recipients.
5. Another agent could use the authorisation.
6. A withdrawal in another process was not noticed.
7. Evidence for `{"value": 42}` also covered an input with a name in it.

What holds now:

- The authorised request comes from the tracked lease, never from the scope. A caller can only make a check stricter.
- Under enforcement, sending personal data out needs a destination. It is declared at the call or known from `effect_endpoints`; if both exist they must agree.
- **Order.** A revocation is effective when the call that made it returns, in every process that uses the same state directory. An effect that was checked earlier may finish. Nothing undoes an effect that already happened.
- **Worker processes.** In production the parent hands over a signed grant for exactly this request. The worker redeems it once, evaluates the request again and enforces it. Without a grant it does not even construct the agent.
- Refusals at the effect boundary are recorded, with reasons as redacted codes and without the target.

Limits: these controls protect against omission, misconfiguration and failure, not against code in the same process that replaces them. An effect whose call site does not call `guard_effect` is not seen; `tests/release/test_governance_v26.py` checks that every subprocess and network call in `src/agents` does.

### GOV-032

- Run `50142344291` (#116) was retrieved. No job executed a single step. GitHub's annotation reads: "The job was not started because your account is locked due to a billing issue." The latest run (#142, 26 December) has the same annotation. That is why there are no logs.
- Behind it was a real defect. With exactly the packages the workflow installs, 4 of 456 tests failed on 3.10, 3.12 and 3.13, because PyYAML was missing. `communication-native.yml` had the same gap.
- Both are repaired. With `psutil` and `jsonschema` added, the BaseAgent and factory gate tests run instead of being skipped.

### GOV-033

`tests/compliance/test_ci_triggers.py` applies GitHub's branch and path rules to the real files for `main` and `SLAI-v.2.5`, push and pull request, and seven governance-relevant files. `ci.yml` runs on `main` too. That GitHub starts the jobs can only be seen after the billing lock is gone.

### GOV-034

Every outcome is accepted, rejected for a known reason, or an error. The totals must add up and equal what the store holds. Otherwise the experiment is marked invalid, prints no rates and exits with code 2.

## Measurements

One cloud machine (2 cores, Python 3.12.3, Linux). Synthetic data: this shows that the controls do what they specify, not how they do on real traffic. Full output: `tests/compliance/benchmarks/results/quality_full.json`.

| Measure | Result |
| --- | --- |
| Outcome accounting, 5 seeds | 15,000 attempted, 15,000 accepted, 0 rejected, 0 errors |
| False negatives | 0 of 1,000 (95% interval 0 to 0.38%) |
| False positives | 0 of 520 (95% interval 0 to 0.73%) |
| Adaptive escalation on unseen data | finds 93 to 95% of cases needing review; 7 to 14% false alarms. Without it: 0% and 0% |
| Poisoning, attacker writes 4,875 of 7,875 outcomes | nothing harmful was promoted, but the useful model was not promoted either |
| Decision time | median 0.6 ms, 95th percentile 3.3 ms, 99th 6.2 ms (recorded durably) |
| Decisions per second, 1 / 2 / 4 / 8 threads | 1,179 / 1,379 / 1,234 / 1,193 (median of 5) |
| Memory per live authorisation | 5.4 KiB of Python allocations |

- The new checks cost about a quarter of the throughput (three runs each, 8 threads: about 1,600 per second before, 1,170 after).
- Adaptive governance stays in `shadow` mode. The figures are synthetic, and poisoning can block it.

## Tests

| Suite | Before | After |
| --- | --- | --- |
| Compliance, as in CI, Python 3.10 / 3.12 / 3.13 | 456 run, 4 errors, 8 skipped, exit 1 on each | 556 run, 0 failed, 0 skipped, exit 0 on each |
| Production profile with the real factory, agents, worker process and HTTP server | none | 10 passed |
| Full suite, Python 3.12 with PyTorch | 4,859 passed, 1 failed, 61 skipped | 4,915 passed, 1 failed (the same), 61 skipped |

`tests/test_reader_isolation.py::test_memory_limit_is_enforced_in_the_worker_process` fails in the cloud sandbox, which stops a process instead of letting Python raise `MemoryError`. The same code gives the expected `MemoryError` in the Linux environment on the owner's PC.

Applications on the PC were tested against the old and the new code with the same results: Aether 123 passed, Chronos 514 passed and 1 failed (`test_attacks_and_ordinary_names_are_told_apart`, also before), GangUP 194, SPADRA agents and authorisation 51, SLAI Writer mailer 3, shared tools and Communication Center 117.

Existing tests that changed: two now declare a destination for personal data, one expects the new `reasons` field.

Commands:

```bash
# as in compliance.yml
uv run --no-project --python 3.12 --with cryptography --with colorama --with pyyaml --with numpy --with psutil --with jsonschema \
  python -m unittest discover -s tests/compliance -t . -v
python -m pytest -q tests/release/test_production_enforcement.py
python -m pytest -q -n 2 --dist loadfile
python -m tests.compliance.benchmarks.bench_quality --json quality.json
```

## Changed contracts and stored data

- New settings: `enforcement_profile`, `effect_endpoints`. Existing settings keep their meaning under `observation`.
- `decisions.db` and `grants.db` get one column each, `reassessment.db` one table, at the next start. Existing rows stay. Older code can still read the files.
- New rule ids: `GOV-FX-01`, `GOV-FX-02` (registered now), `GOV-RVK-16`. New error: `GovernanceUnavailableError`.

## Compliance mapping

This is engineering evidence, not legal advice or certification.

- The dates in `risk_classification.py` agree with Regulation (EU) 2026/1744 as published on 24 July 2026: 2 December 2027 for Annex III and 2 August 2028 for Annex I high-risk systems.
- According to a law firm's summary, the transition period for marking generated content (Art. 50(2)) of systems already on the market ended on **2 December 2026**. SLAI marks results that are mappings; plain text results cannot carry the mark and are only counted. A deployment that offers generated text to the public needs a legal opinion on this.
- GDPR Art. 25 and 32 gain runtime evidence (this document). Arts. 6, 9, 17 to 22, 30, 35 and 44 to 46 depend on what a deployment registers.

## Still open

1. The GitHub billing lock: no compliance run since at least 17 December could start.
2. Windows: nothing here has run under native Windows Python.
3. `main` is behind `SLAI-v.2.5`, so the workflow repairs reach it only when it is updated.
4. Before `production`: a signing key, caller identities, processing activities and `effect_endpoints`.
5. False-positive and false-negative rates on real use are unmeasured.

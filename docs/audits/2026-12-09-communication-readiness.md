# SLAI Communication: findings, coverage, performance and readiness (9 December 2026)

> Superseded in part by [`2026-12-11-communication-centralization.md`](2026-12-11-communication-centralization.md): a host composition now
> activates the runtime, delivery is a state machine and call sites are inventoried. The findings below remain the 9 December record.

## Verdict

**Not production ready.** The subsystem works and its security properties are tested on Linux with real SLDC cryptography.
Several conditions of the definition of done are not met:

1. **Nothing in SLAI switches it on.** No launcher installs a `CommunicationRuntime`, so no agent or application records anything yet.
2. **Windows, the deployment platform, has not been tested at all.**
3. **The CI workflow has never run.** Nothing was committed or pushed.
4. **The full repository test suite does not pass** (the same failures occur without these changes).
5. **Application coverage is incomplete**, and several agent-to-agent paths are not recorded.
6. **Legal compliance is not established.**

Usage guidance is in [`src/communication/README.md`](../../src/communication/README.md).

## Baseline

| Item | Value |
|---|---|
| Branch and commit | `SLAI-v.2.5` at `dd75cfc350b49012e52aead4a78d2e988554bf28` (8 December 2026); head re-checked 9 December, unchanged |
| `main` | `c0205ede`, not used |
| Local checkout seen earlier in this work | `desktop-sync-20261204` at `42931325` with uncommitted changes; `src/communication/` there was byte-identical to `dd75cfc3` |
| Differences `42931325..dd75cfc3` | Learning code and tests only |

## Decisions taken without explicit guidance

| Decision | Reason | To change it |
|---|---|---|
| Built on `SLAI-v.2.5` | Latest maintained head | Rebase the patch |
| Service state moved to v3 behind an explicit `upgrade` command | No silent migration of a protected store | Roll back from the upgrade backup |
| New passphrases need 15 characters; existing 14-character ones still sign in | NIST SP 800-63B-4 minimum for single-factor passwords | `MIN_NEW_PASSWORD` |
| Added the message kind `experiment_evidence` | The Experimentation engine sends it and was always refused | Change the engine instead |
| Execution records default to `required` (fail closed) | Assignment requirement | `execution_records="best_effort"` or `"off"` |
| Only the operator can bring back records of a revoked key epoch | One administrator could otherwise undo a quarantine | Add a two-person action |
| Accounts bound to a SLAI identity need an identity token for password-only reads and passphrase changes | The binding was bypassable | Do not bind the account |
| `AgentHub.timed` and the autonomous control loop record their calls | They bypass `BaseAgent.execute` | Remove the hooks |
| No runtime was installed in any launcher | Agent identity issuance and the lawful basis are yours to decide | See "What is needed next" |
| Applications that are untracked or in submodules were not modified | Not part of the target branch | Integrate each through `AgentHub` or an endpoint |
| No commit, push, branch change or data migration | Not authorized | |

## Findings register

Findings 1 to 20 were found in `dd75cfc3`. Findings 21 to 29 were found in this work's own intermediate code or while verifying
it. "Resolved" means covered by a test that passes on Linux.

| # | Finding | Status | What was done, or what remains |
|---|---|---|---|
| 1 | Password derivation ran under the global lock, blocking all writers during sign-in | Resolved | Derivation outside the lock; state rechecked afterwards |
| 2 | Encrypted state was decrypted on every operation | Resolved | Verified cache |
| 3 | Queries decrypted the whole journal and ordered results by ID text | Resolved | Ledger-derived index, chronological cursors, scope applied first |
| 4 | Access audit was not hash-chained; deletion and rollback were undetectable | Resolved, with a limit | Chained ledger and signed anchors. Removal of the newest history is detectable only with an anchor the service identity cannot change |
| 5 | No sessions, expiry or logout | Resolved | Journal sessions with absolute and idle expiry |
| 6 | Throttling covered the local reader only | Resolved on one host | Persisted per account. No cross-host throttling |
| 7 | Unknown user names could be told apart by timing | Resolved | Same derivation and message |
| 8 | The Windows lock gave up after about 10 s | Changed, **untested** | Bounded polling lock; starvation between several writer processes is possible |
| 9 | No named administrators, permissions or separation of duties | Resolved | Seven permissions, two-person approval, no self-modification |
| 10 | No idempotency, acknowledgment or delivery recovery | Resolved | Record-before-delivery, idempotency keys, bounded retries, `recover()` |
| 11 | Not connected to agents or applications | Partly | Central hooks exist; no host installs a runtime (see matrix) |
| 12 | No root key rotation | Resolved | `rotate-root` with signed succession and interruption recovery |
| 13 | No retention, holds, erasure or export | Resolved, with limits | Purge is not automatic; backups and exports are out of reach; routing metadata stays in the ledger |
| 14 | No graphical interface | Resolved | Communication Center on the real journal |
| 15 | No task scope | Resolved | Optional `tasks` dimension |
| 16 | No migration of older records | Partly | Four source kinds, dry run, backup, rollback. Tested on synthetic fixtures; not applied to your data |
| 17 | New passphrase minimum (14) was below NIST (15) | Resolved | Applies to new passphrases, including migration backups |
| 18 | The Experimentation engine's `experiment_evidence` messages were refused | Resolved | Kind added |
| 19 | Privacy tools do not find every personal datum in free text | **Open** | Declare sensitive content `restricted` |
| 20 | Governance refuses free text it cannot establish as non-personal | By design | Register the processing activity before use |
| 21 | Password-only `view` and passphrase change ignored the account's identity binding | Resolved | Same check as sign-in |
| 22 | One `keys.manage` administrator could un-quarantine a revoked epoch | Resolved | Operator only |
| 23 | `AgentHub.timed` calls were not recorded | Resolved | Hook added |
| 24 | Autonomous control loop calls were not recorded | Resolved | Hook in `FactoryAutonomousStages`, run ID as session |
| 25 | Retrying a send after an interrupted append failed | Resolved | The verified orphan record is adopted |
| 26 | Purge accepted a caller-supplied clock | Resolved | Parameter allow-list |
| 27 | A browser cookie was valid across loopback ports | Resolved | Cookie plus a page-held proof |
| 28 | Waiting writers could be starved by the POSIX lock | Resolved on POSIX | Blocking lock with a bounded wait |
| 29 | No compromised-passphrase blocklist (NIST requires one) | **Open** | Needs a maintained list or service, which is a new dependency |

Also open:

* Machine keys are protected by file permissions only. There is no DPAPI, keyring or HSM support.
* On Windows, only the service directory receives an ACL, and later ACL changes are not detected.
* The command line does not wire Governance `authorize_read` or administration hooks and cannot supply identity tokens.
* Entries older than an index snapshot are re-verified only by `verify`, which has to be scheduled.
* One host only: no replication or failover.
* Code in the same process as the journal is fully trusted.
* If a required outcome record fails, the result is withheld although the action already ran. A caller that retries, for example
  the control loop with `stop_on_stage_error` off, can repeat a side effect.

## Integration coverage

All hooks below are inactive until a host installs a runtime.

### Agents and subsystems

| Component | Path | Recorded | Evidence |
|---|---|---|---|
| The 33 agent classes derived from `BaseAgent` (Adaptive, Alignment, Animation, Browser, Collaborative, Evaluation, Execution, Experimentation, Financial, Governance, Handler, Knowledge, Language, Learning, Negotiation, Network, Observability, Optimization, Orchestrator, Perception, Planning, Privacy, Provenance, QNN, Quality, Reader, Reasoning, Safety, Simulation, Software, Spatial, STEM, Verification), their subclasses and generated classes | `execute()` | Yes, metadata only | Tested with a probe subclass, not agent by agent |
| Agents added later | `AgentFactory.create`, inherited `execute` | Yes | Tested |
| Orchestrator | Direct delegation | Yes, once | Tested |
| Collaborative agent | Project messages and handoffs | Yes, sanitized before delivery | Tested |
| Autonomous control loop | Stage calls on agents | Yes | Tested with a fake agent |
| Negotiation and Experimentation engines | Host-bound endpoint | Yes, if the host binds it | Message kinds tested against the real channel |
| Any other direct method call between agents | | **No** | |
| `SharedMemory.publish` and `broadcast` | | **No** | |
| Learning models such as DQN and RL agents (not `BaseAgent`) | | **No** | |
| Governance, Privacy | Authorization and sanitizing adapters | Used by `governed_runtime` | Tested with the real modules |
| Provenance, Safety, Observability, Secure Memory, Network | No dedicated adapter | Only as agent executions; message kinds are available | |
| LSTP | Packets inside messages | Available | Tested with the external LSTP checkout |

Agent identities are class names (`agent:<name>`). A registered processing activity must list every recipient, including
`runtime` and `application`.

### Applications

| Application | How it reaches agents | Recorded |
|---|---|---|
| Communication Center (new) | Reads the journal | Its disclosures and administration are audited |
| Shadow Sovereignty | `AgentHub`, `AgentFactory` | Yes |
| splanner (submodule) | `AgentHub.timed` | Yes |
| CADCon (submodule) | Imports the spatial library directly | **No** |
| SPADRA (untracked locally) | Some calls inside `HUB.timed` | Partly |
| aether, chronos (untracked locally) | Own bridge, direct `perform_task` | **No** |
| slai_writer | Imports language modules directly | **No** |
| slaifi (untracked locally) | Direct imports, including the agent factory | Only through `execute()` |
| GangUP, Documaster, SciCal | No agent use found at their top level | Not assessed further |

Untracked and submodule applications were inspected in part, in your local folder, and not modified.

## Performance

2-CPU Linux, Python 3.13.18, real `fsync`, temporary storage. Median of three runs per version; the ranges are in the JSON files.
Scripts and results: `benchmarks/communication/` (`bench_service.py`, `bench_concurrency.py`, `*-before.json`, `*-after.json`).
The "after" runs predate the control loop hook, which changes no Communication code.

| Measure | Before | After |
|---|---|---|
| Send with delivery | 11.0 ms | 8.0 ms |
| Append at 100 / 500 / 2,000 records | 3.7 / 4.0 / 3.9 ms | 6.5 / 5.3 / 5.9 ms |
| One warm writer | 4.0 ms, 241/s | 5.4 ms, 178/s |
| Four warm writer processes | 20.9 ms, 194/s | 43.4 ms, 92/s |
| Four cold processes, 50 appends each, wall time | 1.17 s | 2.76 s |
| Append while a person signs in and reads | 498 ms | 6 ms |
| Password-authenticated first page, 2,000 records | 458 ms | 406 ms |
| Password-authenticated session filter, 2,000 records | 787 ms | 399 ms |
| Key rotation | 10.2 ms | 9.8 ms |
| Peak memory | 169 MB | 178 MB |
| Files / bytes for 2,000 records | 2,162 / 5.3 MB | 4,105 / 10.6 MB |

Not available before: sign-in 380 ms, signed-in search page of 25 in 32 ms, export of about 240 records 702 ms, cold open 583 ms,
full verification of 2,405 records 6.2 s.

**Regressions.** Single appends and multi-process throughput are slower, and storage doubled. Each record now also has a signed,
encrypted ledger entry, and each writer verifies the entries that other writers added. This is the price of the chained audit.
Whether about 90 records per second across four processes is enough depends on your traffic; each agent execution writes two
records. Prefer one writing process. Group commit would be the next optimization, and was not implemented.

Not benchmarked: more than about 2,400 records, long-running load, Windows, and network or slow disks.

## Test results

All runs are on Linux, on the final code. A skip is not a pass.

**Focused run**, Python 3.13.18 with the LSTP checkout, second-user and previous-release settings and Chromium:
**265 passed, 22 subtests, 0 skipped, 0 failed.**

```text
PYTHONPATH=.:<LSTP>/src LSTP_EXAMPLES=<LSTP>/examples/packets SLAI_COMM_BASELINE=<dd75cfc3 checkout> SLAI_TEST_SECOND_UID=1 \
python -m pytest -q -p no:cacheprovider -rs tests/test_communication_*.py applications/communication_center/tests \
  applications/tools/tests/test_agents.py tests/agents/test_experimentation_engine.py tests/agents/test_negotiation*.py
```

**Other interpreters** (`python -m unittest discover ...`):

| Environment | Communication | Center | SLDC engine |
|---|---|---|---|
| Python 3.10.20 | 122 run, 3 skipped, OK | 11 run, 1 skipped (browser), OK | 150 run, 1 skipped, OK |
| Python 3.12.13 | 122 run, 3 skipped, OK | 11 run, 1 skipped (browser), OK | 150 run, 1 skipped, OK |
| Python 3.13, `cryptography` only | 122 run, 22 skipped (agent stack absent), OK | 10 HTTP tests, OK | 150 run, 1 skipped, OK |

**Full suite**, Python 3.12 with PyTorch and `requirements.txt` without PyQt5, once on `dd75cfc3` and once on the final tree:

```text
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg PYTHONPATH=<LSTP>/src \
python -m pytest -q -p no:cacheprovider --continue-on-collection-errors --timeout=120 -rfE tests applications
```

| Tree | Failed | Passed | Skipped | Collection errors | Subtests passed |
|---|---|---|---|---|---|
| `dd75cfc3` | 23 | 3,149 | 42 | 2 | 848 |
| Final | 23 | 3,253 | 45 | 2 | 866 |

The failed and errored test names are identical in both runs:

* `tests/spatial_formats/`: 1 in `test_gltf_real_backend.py`, 15 in `test_modifier_phase1.py`
* `tests/test_lantra_heldout_policy.py` (1), `test_lantra_tokenizer_vocab.py` (1), `test_lantra_training_smoke.py` (5)
* Collection: `tests/test_splanner.py` (`applications.splanner.app` missing, empty submodule) and
  `tests/test_vqc_trainer.py` (`train_vqc` missing)

These were not investigated or changed. The three additional skips are Communication tests that need Playwright, LSTP example
packets or a previous-release checkout; all three ran in the focused run. In an intermediate full run one network hardening test
exceeded the 120 s limit under load; it passed on its own and passed in the final run.

**Method.** Defects 17, 18 and 21 to 25 were each reproduced by a failing test before the fix. Earlier in the work, 11 deliberate
mutations of the integrity checks were all caught by the tests.

**Not run:** Windows (including `tests/verify_communication_ntfs.ps1`), GitHub Actions, a real Governance deployment, power-loss
tests, penetration testing and an independent review.

## Privacy law and the EU AI Act

This is a technical reading, not legal advice. **Compliance is not established.**

| Requirement | Technical safeguard implemented | Not established |
|---|---|---|
| [GDPR](https://www.legislation.gov.uk/eur/2016/679/article/5/adopted/data.html) Art. 5(1)(c), (e): minimization, storage limitation | Execution records carry no content; optional sanitizer; retention rules, holds, purge | Retention periods, a purge schedule, whether kept routing metadata is necessary |
| Art. 5(1)(f), 32: integrity, confidentiality | Encryption, signatures, scoped access, audit, tamper detection | Risk assessment, Windows configuration, key custody, tested restore on the real system |
| Art. 15, 17: access, erasure | Subject search, scoped export, erasure with tombstones and restore reconciliation | Reach into backups, exports and other SLAI stores; handling of requests and time limits. Article 17 has exceptions that need assessment |
| Art. 30: records of processing | Governance processing activities are checked per message | Your register, lawful basis, controller and processor roles |
| [AI Act](https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng) Art. 12: automatic logging for high-risk systems | Automatic, tamper-evident records of executions once installed | Whether SLAI or a use of it is high-risk; whether these events are sufficient for that use |
| [Art. 19](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-19) and 26(6): keep logs at least six months unless other law provides otherwise | Retention rules can express it | Nothing enforces a minimum: a shorter rule is accepted |

The EU amended the AI Act in July 2026 (Regulation (EU) 2026/1744). According to
[a secondary summary](https://www.regulation-ai.eu/en/omnibus/), obligations for Annex III high-risk systems apply from
2 December 2027 and for Annex I systems from 2 August 2028. Check this against the Official Journal text.
The GDPR link is the adopted text as published on a UK government site.

## Production readiness against the definition of done

| Condition | State |
|---|---|
| Native protected SLDC communication operational | Met on Linux |
| All applicable agents and applications integrated | **Not met** |
| Authentication, scoped permissions and Governance enforcement effective | Met in tests; not deployed |
| Key management, revocation, audit and integrity verified | Met in tests on Linux; independent anchoring is an operator duty |
| Historical records, migrations and recovery reliable | Partly: synthetic fixtures only, no power-loss test |
| Retention and deletion enforceable | Enforceable by command; not scheduled; copies outside the service not covered |
| Performance measured and acceptable | Measured. Acceptability for your load is not established |
| Communication Center against the real backend | Met in Chromium on Linux |
| Mandatory tests and release gates pass | **Not met** |
| No unexplained critical failures, insecure fallbacks or placeholders | None known in Communication; repository-wide failures are not investigated |

## What is needed next

1. **Run the tests on Windows**, before any real data:
   `python -m unittest discover -s tests -p "test_communication*.py" -v`, then the Center tests.
2. **Decide how agents get identities and which processing activity and lawful basis apply.** Then compose `governed_runtime`
   in the launcher that starts SLAI and try it with `execution_records="best_effort"`.
3. **Commit to a branch and push** so that the CI workflow runs on Linux and Windows.
4. Choose where anchors and `service.env` live, outside the checkout and ideally under another account.
5. Set retention rules, schedule `verify` and `purge`, and rehearse a restore.
6. Route the unrecorded applications through `AgentHub` or an endpoint.
7. Have the privacy and AI Act questions above assessed.
8. Get an independent security review. This code was written and checked by the same author.

## Standards and research used

* [NIST SP 800-63B-4](https://pages.nist.gov/800-63-4/sp800-63b/authenticators): passphrase length, no composition rules,
  limits on consecutive failures. The blocklist requirement is not implemented.
* [Crosby and Wallach, 2009](https://www.usenix.org/conference/usenixsecurity09/technical-sessions/presentation/efficient-data-structures-tamper-evident):
  tamper-evident logging. A linear chain was chosen over their history tree because there is no third-party auditor to serve;
  verification time grows with history.

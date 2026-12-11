# SLAI Communication: centralization, runtime activation and delivery (11 December 2026)

Follows [`2026-12-09-communication-readiness.md`](2026-12-09-communication-readiness.md). It answers the assignment "System-wide
Integration, Centralization and SLDC Standardization". Usage is in [`src/communication/README.md`](../../src/communication/README.md).

## Verdict

**Still not production ready.** Three of the blockers named on 9 December are now closed in code: a host composition activates
protected communication, delivery is a durable state machine, and every messaging call site is classified by a test. What stops a
production claim is outside the code or untested:

1. **Windows has still not run any of this**, and GitHub Actions has never executed a step (account billing lock; see F03 and F04).
2. **Nothing has been activated in your deployment.** The host needs your Governance master and identity keys, a registered processing
   activity with a lawful basis, a pinned root, and a tenant. None of those were invented.
3. **Applications outside this repository were not touched** (submodules, untracked folders).
4. **Legal compliance and independent assurance are not established.**

## Readings and decisions taken without explicit guidance

| Decision | Reason | To change it |
|---|---|---|
| The maintained branch is `SLAI-v.2.5` at `03b5434` (your SPT commit on top of `b87533b` and `80b8aa8`) | Remote heads compared on 10-11 December; `main` is 23 commits behind, `SLAI-v.2.4` is older | Rebase |
| "Centralized" means one governed contract and one composition root, not one process | The assignment says a broker is not required | n/a |
| The default mode is `off`; `required` is the production mode | An unconfigured checkout must not start refusing work; production must fail closed | `communication.mode` |
| Telemetry published on Shared Memory is **not** recorded; channels carrying agent messages are designated by the host (`captured_channels`) | Recording every status event would put an fsync and a Governance decision on every publication | Designate more channels |
| Operator surfaces (Center, CLI `view`/`export`) apply Governance policy when the mode is not `off`; in `required` they refuse to run without it | F02; human sign-in is not Governance authorization | Mode `off` |
| Administrative actions are decided as Governance `PROCESS` operations (purpose `communication_access`); disclosure as `RETRIEVE` | `EXECUTE` needs a registered capability that does not exist for these | Register capabilities and switch the operation |
| An outcome that cannot be recorded after the recipient acted is `uncertain`, never retried blindly | Assignment P0.3 | `idempotent=True` on the recipient |
| Attempts are capped across restarts (default 5) and leases default to 60 s | Bounded retries | `max_total_attempts`, `lease_seconds` |
| No compromised-passphrase list is shipped | A maintained list is required; inventing one would be a placeholder | `SLAI_COMM_PASSWORD_BLOCKLIST` |
| Pushed to `SLAI-v.2.5` | You asked for a push when done | n/a |

## Baseline

| Item | Value |
|---|---|
| Branch, base commit | `SLAI-v.2.5`, `03b5434` (10 December 2026, 18:49 UTC) |
| Environment | Linux, 2 CPUs; Python 3.12.13 for the full suite and benchmarks; the 9 December focused run used 3.13 |
| Local folder | `G:\GAIA\AI\SLAI` on `desktop-sync-20261204`, with uncommitted user work that was left alone |

## What changed

**P0.1 Runtime composition.** `communication_host.py` composes the existing journal, Governance identity authority, Privacy classifier,
registered processing activity and sanitizer into one installed runtime. Modes `off`, `diagnostic` and `required`; one runtime per
process; `start`, `stop`, `restart` (with `recover()`), `health`. Launchers: the Communication Center (`operator` composition),
`python -m src.communication view|export`, and application processes through `applications/tools/communication.py`, wired into
Shadow Sovereignty, the only tracked application that owns an `AgentHub`. `AgentFactory` registration now refuses an unapproved agent
in required mode and logs it otherwise.

**P0.2 Identity and endpoints.** A name gets an endpoint only if the host approves it; a live name cannot be registered twice; identities
are minted per message for approved, registered, non-revoked agents; revocation takes effect for new sends and for queued messages at
consumption. Same-process Python objects are still not a sandbox (see the README trust model).

**P0.3 Delivery.** Claims are ledger events with a lease. Outcomes must present the lease (stale holders are fenced). Transitions are
enforced (`acknowledged` and `failed` are final; `quarantined` leaves only through an audited `reconcile`). Concurrent recovery workers
dispatch once; a repeated idempotent send during dispatch does not dispatch again; a repeated key with changed context is refused and a
previous result stays subject to current policy; a process that died holding a claim becomes `uncertain` after its lease lapses.

## Findings register (your F-numbers)

Only the F-numbers named in the assignment are mapped. The original audit text for F05, F06, F09, F12, F13 and F20 to F22 was not
available, so they are mapped by the assignment's section headings and marked accordingly.

| F | Topic | Status | Evidence or what remains |
|---|---|---|---|
| F01 | No launcher composes the runtime | **Resolved in code** | `communication_host.py`, Center, CLI and application launchers; `tests/test_communication_host.py`. Not activated in your deployment |
| F02 | Center and CLI lacked Governance policy | **Resolved in code** | `OperatorSurfaceTests`. The Linux reader socket already required `authorize_read` |
| F03, F04 | CI executed no steps; Windows untested | **Open (blocker)** | Every run fails at job start with the billing lock on the account (GitHub reports "The job was not started because your account is locked due to a billing issue"). Not a test failure; I cannot clear it. After it is cleared, run `.github/workflows/communication-native.yml` and `tests/verify_communication_ntfs.ps1` |
| F05, F06, F09 (by section) | Delivery, claims, outcome reconciliation | **Resolved on Linux** | `tests/test_communication_delivery.py` (10 tests; of five deliberate mutations of the claim, fencing, consumption and policy checks, four are caught. The fifth, ignoring a live lease, gives the same outcome for a non-idempotent recipient and is not distinguished) |
| F07 (by section) | Endpoint identity, recipients, response binding | **Partly resolved** | Approval, no theft, per-message verified identity, consumption-time re-authorization. Responses are bound by `correlation_id` only; cross-tenant isolation relies on one tenant per host |
| F08 | Independent anchors | **Open (operator)** | `--anchor-dir` exists and is documented; the Center warns without it. An independently controlled append-only sink is a deployment decision |
| F10 | Secret custody | **Open** | File permissions only. DPAPI or a keystore needs Windows to test; not started |
| F11 | Process trust | **Documented** | README trust model; host refuses nothing a same-process object can do |
| F14 | Legacy persistence and migration | **Partly** | Existing four-source migration unchanged; inventory below is not exhaustive |
| F15, F16 | Retention and erasure operations | **Open** | Commands exist; no scheduler and no backup reconciliation added |
| F17 | Distributed security | **Not supported** | One host only; no multi-host claim |
| F18 | Privacy fails closed | **Unchanged** | Required mode refuses without the classifier; Privacy remains heuristic |
| F19 | Compromised-passphrase screening | **Resolved as a mechanism** | `password_listed`, sorted SHA-1 or plain lists, unreadable list refuses. No list shipped |
| F20 to F22 (by section) | Performance | **Measured, no change adopted** | Below |
| F23 | Independent assurance | **Open** | Same author wrote and checked this; no external review, power-loss or restore rehearsal |

## Coverage matrix

`src/communication/communication_paths.py` and `tests/test_communication_paths.py`. Denominator: **27 call-site groups (31 calls) of
`publish`, `broadcast`, `send_message`, `dispatch_task` and `notify` in `src` and `applications`, all classified.**

| Status | Groups | Meaning |
|---|---|---|
| covered | 1 | Collaborative project messages (`protect_message`) |
| designated | 2 | `SharedMemory.publish` and its helper: recorded once when the host lists the channel |
| governed | 4 | Mail and queue sends, which leave under the Governance effect boundary |
| exempt | 20 | Telemetry or in-process notification, with a stated reason |

Beyond the primitives scanned: every `BaseAgent.execute`, the Orchestrator delegation, the autonomous control loop and `AgentHub.call`
were covered on 9 December and are unchanged. **Not scanned or not covered:** direct method calls between agents that do not use these
primitives, learning models that are not `BaseAgent`, and any application not in this repository.

| Application | Status |
|---|---|
| Communication Center | Operator surface; Governance policy wired |
| Shadow Sovereignty | Launcher starts the host; calls recorded through `AgentHub` (tested with a fake agent through the real hub) |
| splanner, CADCon (submodules; splanner is empty here) | Not modified. Blocker: they need the same `start_for_application` call in their own repositories |
| SPADRA, aether, chronos, slai_writer, slaifi | Untracked in your folder or absent from the branch; not modified. Blocker as above |

## Persistence inventory (§6.2), not exhaustive

| Store | Format | Authority | Action |
|---|---|---|---|
| Communication journal, ledger, index, state | Native SLDC | Communication | None |
| Older Communication JSON and SQLite sources | JSON, SQLite | Migrated by `migrate` (dry run, backup, rollback) | Not applied to your data |
| Governance state (`data/governance/*.db`) | SQLite | Governance | Domain store keeps authority; not converted |
| Project coordination store (`CollaborativeAgent`) | Its own | Collaborative | Messages are recorded before it delivers; it is not the durable record |
| Other agent state, Shared Memory persistence | Various | Their agents | Not audited in this pass |

No real user data was read, migrated or deleted.

## Test results

Linux, Python 3.12.13, with the LSTP checkout. A skip is not a pass.

**Focused run: 396 passed, 35 subtests, 1 skipped, 0 failed** (the skip is `communication_center/tests/test_ui.py`, which needs Playwright, not
installed in this environment; the 9 December run had it). On 9 December the same selection passed 265.

```text
PYTHONPATH=.:<LSTP>/src LSTP_EXAMPLES=<LSTP>/examples/packets SLAI_COMM_BASELINE=<dd75cfc3 checkout> SLAI_TEST_SECOND_UID=1 \
python -m pytest -q -p no:cacheprovider -rs tests/test_communication_*.py applications/communication_center/tests \
  applications/tools/tests/test_agents.py tests/agents/test_experimentation_engine.py tests/agents/test_negotiation*.py \
  applications/shadow_sovereignty/tests
```

New test files: `test_communication_delivery.py` (10), `test_communication_host.py` (29, including real Governance, journal, Shared
Memory, AgentHub and Center launcher paths), `test_communication_paths.py` (5), `test_communication_blocklist.py` (6). Python 3.10 and
a `cryptography`-only environment were **not** re-run after these changes (the host tests skip without the agent stack).

**Full suite**, same command as 9 December on a clean export of the final commit before the last two small commits (application
launcher, README): **27 failed, 3,307 passed, 45 skipped, 2 collection errors, 879 subtests passed.** The 27 failures are the 23 of
9 December (`tests/spatial_formats` 16, `test_lantra_*` 7) plus four `applications/tools/tests/test_desktop.py::LinkedLaunch` tests that
fail identically on the untouched baseline `dd75cfc3` (Linux path handling in the test). The collection errors are
`tests/test_splanner.py` and `tests/test_vqc_trainer.py`. Nothing in Communication fails.

**Not run:** Windows, GitHub Actions, a real Governance deployment, power-loss tests, penetration testing, independent review.

## Benchmarks

Same host and interpreter, same session, run one after the other; single run each, so differences under about 10% are noise.
Files: `benchmarks/communication/*-2026-12-11.json` (current) and `*-80b8aa8-same-session.json` (previous commit).

| Measure | `80b8aa8` | Now |
|---|---|---|
| Send (record, deliver, acknowledge), median | 8.0 ms | 9.0 ms |
| 1 warm writer, appends per second | 205 | 195 |
| 4 warm writers, appends per second (median ms) | 105 (37.7) | 94 (41.0) |
| Disk, 2,000 records | 10.5 MB | 10.5 MB |
| Search first page, median | 29.9 ms | 31.2 ms |

The historical 194 to 92 records/s drop with four processes is reproduced in shape (about 2x per-writer cost from lock contention), as
is the 5.3 to 10.5 MB storage growth. Group commit, controlled writer ownership and segmentation were **not** adopted: the cost is the
per-record encrypted file, signed ledger entry and fsync that audit durability requires, and none of the three was shown to preserve
per-record erasure and mandatory durable acknowledgment. The claim added about 1 ms per send. 10k, 100k and 1M record runs were not done.

## Privacy law and the EU AI Act

The technical reading of 9 December stands; nothing here changes it. **Compliance is not established.**

## What is needed next

1. Clear the GitHub billing lock, then run CI on Linux and Windows.
2. Provide the host settings: tenant, a registered processing activity with its lawful basis, the Governance keys, the root pin,
   an anchor location, and set `communication.mode` to `diagnostic`, then `required`.
3. Add `start_for_application` to the applications in other repositories and designate the Shared Memory channels that carry agent messages.
4. Decide secret custody on Windows (DPAPI or a keystore), schedule `verify` and `purge`, and rehearse a restore.
5. Maintain a passphrase blocklist and point `SLAI_COMM_PASSWORD_BLOCKLIST` at it.
6. Independent security and legal review.

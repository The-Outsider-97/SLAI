# SLAI Communication

SLAI's protected channel for messages between agents, subsystems and applications. Every message is a native SLDC package,
encrypted and signed, entered in a hash-chained audit ledger and readable by people only through an authenticated, scoped and
audited service.

It is not an agent, a router, a file format or a policy engine. Privacy detects, Governance decides, the identity authority
authenticates, SLDC does the cryptography, and LSTP defines packet semantics.

**Status (11 December 2026): not yet production ready.** The subsystem works and is tested on Linux. It has not run on Windows,
and legal compliance is not established. Since 9 December a host composition installs the runtime (`communication_host.py`), the
Communication Center and the command line apply Governance policy, delivery is a durable state machine, and every call site of a
messaging primitive is classified by a test. GitHub Actions has never executed these tests (account billing lock). The findings, coverage matrix, benchmarks and
the full assessment are in [`docs/audits/2026-12-09-communication-readiness.md`](../../docs/audits/2026-12-09-communication-readiness.md).

## Contents

[Layout](#layout) · [Trust model](#trust-model) · [Install](#install-and-set-up) · [Runtime](#runtime-integration) ·
[Records and schemas](#records-and-sldc-schemas) · [Accounts and permissions](#accounts-scope-and-permissions) ·
[Keys](#key-lifecycle) · [Audit and integrity](#audit-and-integrity) · [Retention and deletion](#retention-deletion-and-data-subjects) ·
[Backup and recovery](#backup-restore-and-recovery) · [Upgrade and migration](#upgrade-and-migration) ·
[Communication Center](#communication-center) · [Performance](#performance) · [Testing](#testing) · [Limits](#limits)

## Layout

```text
src/communication/
  __init__.py                    public sender-bound API
  __main__.py                    operator command line
  communication_types.py         message schema and shared errors
  communication_manager.py       sanitize, authorize, record, deliver, acknowledge, recover
  communication_security.py      service credentials, accounts, passwords, sessions, key epochs, lock
  communication_storage.py       signed SLDC journal, queries, export, audited disclosure
  communication_ledger.py        hash-chained audit ledger and external anchors
  communication_index.py         rebuildable metadata index derived from the ledger
  communication_lifecycle.py     retention, holds, deletion, key migration, verification, recovery, backup, upgrade
  communication_admin.py         named administrators and two-person approval
  communication_integration.py   Privacy, Governance, agent, application, asset and LSTP adapters
  communication_migration.py     import of older JSON and SQLite records
  communication_service.py       Linux Unix-socket host for isolated readers and senders
  communication_host.py          composition root: off/diagnostic/required modes, lifecycle, Governance policy adapters
  communication_paths.py         inventory of every messaging call site and how it is covered
```

The core needs Python 3.10 or later and `cryptography`. Governance, Privacy and LSTP are imported only by the adapters that use them.

## Trust model

The **service identity** is the operating-system account that owns the service directory. It can read every record and every key.
Anything running in a process that holds a `CommunicationJournal` or `KeyStore` has that power; Python objects are not a security
boundary.

| Who | Gets | Never gets |
|---|---|---|
| Person using the Communication Center or a reader socket | Records inside their scope, after authentication and audit | Keys, service files, other people's scope |
| Agent behind a sender socket (`CommunicationSenderService`) | Sending as its mapped identity | The journal, reading, choosing a sender |
| Agent in the runtime process | An `AgentEndpoint` bound to its name | Protection against hostile code in the same process |
| Named administrator | The administrative actions of their permissions | Their own account, unapproved destructive actions, root keys |
| Operator (service OS identity) | Everything, recorded as `uid:N` or `windows:DOMAIN\user` | Nothing is withheld |

* On Windows only the service directory gets an ACL from the code. Restrict the credential, anchor and backup folders yourself.
* Keep the service directory outside the Git checkout. On POSIX the code requires owner-only directories and files and rejects
  symlinks and hard links. On Windows `init` removes ACL inheritance and grants the service account, SYSTEM and Administrators
  (`icacls`); **later ACL changes are not detected by the code**.
* `service.env` holds the root signing seed and the state key in clear text, protected only by file permissions. Keep it outside
  the service directory with `--credentials` (or `SLAI_COMM_CREDENTIALS`), so that a copy of the data is not enough to read it.
  There is no DPAPI, keyring or HSM integration.
* Pin the root fingerprint somewhere the service identity cannot write (`SLAI_COMM_TRUSTED_ROOT`).
* Human passphrases are never stored. A passphrase opens a per-account SLDC vault holding a random token; vaults contain no archive keys.

## Install and set up

PowerShell, from a checkout of `SLAI-v.2.5`:

```powershell
Set-Location 'G:\GAIA\AI\SLAI'
python -m unittest discover -s tests -p "test_communication*.py" -v      # run this before creating real data

$env:SLAI_COMM_SERVICE_DIR = "$env:LOCALAPPDATA\SLAI-communication\service"   # parent folder must exist
$env:SLAI_COMM_CREDENTIALS = "$env:LOCALAPPDATA\SLAI-communication\secrets\service.env"
$env:SLAI_COMM_ANCHOR_DIR  = "D:\slai-anchors"                                 # ideally another disk or account
New-Item -ItemType Directory -Force (Split-Path $env:SLAI_COMM_SERVICE_DIR), (Split-Path $env:SLAI_COMM_CREDENTIALS)

python -m src.communication --service-dir $env:SLAI_COMM_SERVICE_DIR init     # prints the root fingerprint
$env:SLAI_COMM_TRUSTED_ROOT = '<the fingerprint, copied and verified>'

# one reader and two administrators (two are needed for approvals)
python -m src.communication --service-dir $env:SLAI_COMM_SERVICE_DIR add-user --user auditor `
    --agents '*' --sessions '*' --kinds '*' --classifications internal confidential --permissions read export audit.read
foreach ($name in 'admin_a','admin_b') {
  python -m src.communication --service-dir $env:SLAI_COMM_SERVICE_DIR add-user --user $name `
      --agents '*' --sessions '*' --kinds '*' --classifications '*' `
      --permissions accounts.manage keys.manage retention.manage integrity.verify
}
```

`--credentials`, `--anchor-dir` and `--trusted-root` default to the three environment variables above. Passphrases are asked at a
hidden prompt (15 to 1024 characters). `python -m src.communication --help` lists every command; commands that change or delete
data only report what they would do until `--apply` is given.

## Runtime integration

Nothing is recorded until the process that composes SLAI installs a runtime. **`communication_host.py` is that composition root**:
it composes the journal, Governance (identity authority, Privacy classifier, registered processing activity, effect boundary) and the
Privacy sanitizer. It adds no second policy engine, identity authority or journal.

```python
from src.communication.communication_host import factory_agent_names, start_communication, stop_communication
host = start_communication(agent_names=factory_agent_names(agent_factory))   # settings: config section "communication" + environment
runtime = host.runtime        # None in mode "off"
...
host.health()                 # mode, state, journal status, undelivered count, last recovery
host.restart()                # stop, start, recover(); stop_communication() on shutdown
```

| Setting (config `communication.*` or environment) | Meaning |
|---|---|
| `mode` / `SLAI_COMMUNICATION_MODE` | `off` (default: nothing installed), `diagnostic` (a missing prerequisite logs and leaves communication off; failed records are logged), `required` (production: a missing prerequisite refuses to start; work whose required record cannot be persisted is withheld) |
| `service_dir`, `trusted_root`, `credentials`, `anchor_dir` / `SLAI_COMM_SERVICE_DIR` ... | The pinned journal. The root pin comes from you, never from the service directory |
| `governance_state`, `tenant_id`, `activity_id`, `destination_country` | Governance state, the tenant, and the **already registered** processing activity. The host never invents a lawful basis, identity or approval |
| `agents` | Extra endpoint names (applications, runtimes). Agent types of the factory are approved through `agent_names` |
| `captured_channels` | Shared Memory channel patterns whose publications carry agent messages (recorded once, then delivered once) |

Rules the host enforces: one runtime per process (a second start is refused, `stop()` removes the endpoints); only approved names get an
endpoint and a name cannot be registered twice; identities are minted per message for approved, registered, non-revoked agents only
(`host.revoke(agent)`); queued messages are authorized again when the recipient consumes them; required mode refuses to start without the
identity key, the Privacy classifier, the pin and an active registered activity. Register every recipient, including `shared_memory.bus`
when channels are captured, in that activity.

The Communication Center and `python -m src.communication view|export` apply the same Governance policy to every disclosure and
administrative action when the mode is not `off` (`host.read_policy()`, `host.admin_policy()`); in `required` mode they refuse to start
or run without it instead of falling back to scope-only access. Human sign-in proves who is asking; it does not authorize disclosure.
The Linux reader socket requires its `authorize_read` policy by construction.

Manual composition (tests, special hosts) remains possible with `governed_runtime(...)`; register the activity first.

Once installed:

| Where | What happens |
|---|---|
| `BaseAgent.execute` | A `task` and a `response` record (status and timing, never content), with the task id, correlation id and sensitivity of the [task envelope](../agents/base/README.md#the-task-envelope-modulestask_envelopepy). A required record that fails stops the run or withholds its result |
| `BaseAgent.communication`, `BaseAgent.send_message` | The agent's own endpoint |
| `AgentFactory.create` | Registers the new agent's name, including agents defined later |
| `OrchestratorAgent` direct delegation | Recorded once |
| `AutonomousControlLoop` stage calls (`FactoryAutonomousStages`) | A `task` and a `response` record per agent call, with the run ID as session |
| `CollaborativeAgent` project messages and handoffs | Sanitized and recorded **before** the project store delivers them |
| `applications/tools/agents.py` `AgentHub.call` and `AgentHub.timed` | Recorded with caller `application` |
| Negotiation and Experimentation engines | Send through the endpoint that the host binds to them |

Endpoint use:

```python
planner = runtime.register("planner")
worker = runtime.register("worker")      # a bounded in-memory inbox; or register("name", handler, idempotent=True)
message = planner.send("worker", "request", {"goal": "g"}, session_id="s1", task_id="t1",
                       classification="confidential", idempotency_key="plan-1")
for item in worker.receive():
    worker.respond(item, {"done": True})
    worker.acknowledge(item["id"])
runtime.recover()       # after a restart: deliver recorded-but-undelivered messages
```

Delivery rules: the record is committed before the recipient sees it, together with a **claim**: a ledger event with a bounded lease.
States: `intent` (claimed, in flight) → `queued` / `returned` / `acknowledged` / `not_dispatched` (known not to have acted) /
`uncertain` (may have acted); terminal `acknowledged` and `failed` (attempts exhausted across restarts, default 5); `quarantined`
(held, for example when policy no longer permits consumption). Only the holder of the live lease can record an outcome (a stale holder is
fenced). Handlers run in the sender's thread and are retried (at most 10 times) only when they raise `RetryableDelivery`.
If the recipient acted but the outcome could not be recorded, the result is `DeliveryUncertain`: nothing repeats it blindly.
`recover()` and a repeated send redeliver an uncertain message only to recipients registered as `idempotent`; otherwise an operator
settles it with `runtime.reconcile(id, "acknowledged" | "not_dispatched" | "failed", resolver=..., note=...)`, which is audited.
The same `idempotency_key` never records twice, is bound to the immutable content and context, and a repeat is checked against current
policy. The guarantee is **at-least-once for idempotent recipients and at-most-once-unless-reconciled for the rest**; there is no
exactly-once claim.

Large files stay where they are: `asset_reference(path)` puts a SHA-256, size and format in the message, `verify_asset` checks it.
`lstp_payload` and `lstp_packet` carry LSTP packets inside ordinary messages.

## Communication paths

`communication_paths.py` lists every call site of a messaging primitive (`publish`, `broadcast`, `send_message`, `dispatch_task`,
`notify`) in `src` and `applications` with its classification (message, effect, telemetry, local) and status (covered, designated,
governed, exempt). `tests/test_communication_paths.py` fails when a new call site is not classified, when an entry has gone stale, or when
a message path is exempt. Agent-to-agent content must use the protected contract; status events are telemetry and are not recorded.
Applications reach agents through `AgentHub`, which records each call with caller `application`.

## Records and SLDC schemas

A message (`slai.communication.v1`, extension `slai.communication`) has exactly these fields: `schema`, `id` (UUID hex),
`timestamp` (UTC), `sender`, `recipient`, `kind`, `payload`, `session_id`, `task_id`, `correlation_id`, `classification`.

* Kinds: `request`, `response`, `event`, `task`, `audit`, `provenance`, `governance`, `security`, `learning`, `transaction`,
  `diagnostic`, `experiment_evidence`.
* Classifications: `internal`, `confidential`, `restricted`. They are exact labels, not a hierarchy.
* Payload: plain JSON, at most 64 KiB and 16 levels. Field names such as `password`, `token`, `api_key`, `private_key`,
  `credentials` or `chain_of_thought` are rejected. This catches field names, not secrets inside free text.

| Artifact | Extension / schema | Protection |
|---|---|---|
| Message `journal/<epoch>/<id>.sldc` | `slai.communication` v1 | Encrypted to the epoch, signed by the epoch |
| State `state.sldc` (accounts, epochs, retention, approvals) | `slai.communication-state` v3 | Encrypted to the state key, signed by the root |
| Sessions and throttling `access.sldc` | `slai.communication-access` v1 | State key, root |
| Account vault `accounts/<user>-<generation>.sldc` | `slai.communication-vault`, account v2 | Passphrase (scrypt), root; digest pinned in state |
| Ledger entry `audit/chain-N/<seq>.sldc` | `slai.communication-ledger` v1 | Encrypted to the epoch's audit key, root |
| Anchor (outside the service) | `slai.communication-anchor` v1 | Signed, not encrypted (hashes and counters only) |
| Index snapshot `index/*.sldc` | `slai.communication-index` v1 | Audit key, root; disposable |
| Export | `slai.communication-export` v1 | Requester's passphrase, root |
| Root succession | `slai.communication-root-succession` | Signed by old and new root |
| Deletion tombstones | `slai.communication-tombstones` v1 | State key, root |
| Migration source backup | `slai.communication-migration-backup` | Backup passphrase, root |

SLDC records are authoritative. The ledger says what was committed; the index is derived from the ledger and can be deleted.

## Accounts, scope and permissions

**Scope** limits which records an account can see. `agents` (sender or recipient), `sessions`, `kinds` and `classifications` are
required, `tasks` is optional. All dimensions must permit a record. `*` permits everything in a dimension, an empty list nothing.
Scope applies before records, metadata or cursors are returned; people are never told how many records they could not see.

**Permissions** are independent of scope:

| Permission | Allows |
|---|---|
| `read` | Search and view records in scope |
| `export` | Export records in scope |
| `audit.read` | Read audit events (record routing metadata is removed from them) |
| `accounts.manage` | Add, scope, permit, expire, reset, revoke accounts; end sessions |
| `keys.manage` | Rotate, revoke, re-encrypt and destroy archive epochs |
| `retention.manage` | Retention rules, holds, purge, erasure |
| `integrity.verify` | Run full verification |

`audit.read` and the administrative permissions are service wide; record scope does not narrow them.

**Two administrators** are needed for: adding an account, resetting a passphrase, changing scope, permissions or expiry, revoking or
destroying an epoch, changing retention rules, releasing a hold, purge and erasure. One suffices for the protective actions
(revoke an account, end sessions, rotate keys, place a hold) and for re-encrypting a retired epoch. Approvals name the exact
parameters (never a passphrase), expire after 24 hours and work once. Administrators cannot change their own account. Records of a
**revoked** epoch can be brought back only by the operator. A Governance hook can add refusals, never permissions.

**Authentication.** scrypt vaults; identical handling of unknown and wrong; 5 free failures, then delays doubling to 64 s, and a
lock after 100 consecutive failures (a passphrase reset clears it). At most four password derivations run at once per process.
Sessions: 8 hours, 15 minutes idle, 5 per account. Scope, permissions, expiry and revocation are read from current state on every
request, so they apply to open sessions. New passphrases need 15 characters ([NIST SP 800-63B-4](https://pages.nist.gov/800-63-4/sp800-63b/authenticators),
single factor); 14-character passphrases created earlier still sign in. There is no compromised-password blocklist.

**Identity binding.** `--principal-id` ties an account to a verified SLAI human identity: signing in, password-only `view` and
changing the passphrase then also need an identity token. The command line cannot supply one; use the Communication Center started
with `--governance-state`, or the Python API.

## Key lifecycle

| Key | Purpose | Rotation |
|---|---|---|
| Root signing key and state encryption key | Sign state, ledger, anchors, exports; protect state | `rotate-root` (host only). New fingerprint to pin; all sessions end; history stays verifiable through signed successions |
| Epoch record key pair | Encrypt messages | `rotate-keys` |
| Epoch signing key | Sign messages | `rotate-keys`; the retired seed is removed from state |
| Epoch audit key pair | Encrypt ledger and index | `rotate-keys`; retained for history |

Epoch states: **active** (one), **retired** (readable), **revoked** (hidden from people), **destroyed** (record key erased).

```text
python -m src.communication --service-dir D rotate-keys
python -m src.communication --service-dir D revoke-epoch  --epoch ID    # suspected compromise: quarantine
python -m src.communication --service-dir D rewrap-epoch  --epoch ID    # move verified records to the current keys
python -m src.communication --service-dir D destroy-epoch --epoch ID    # only once no record depends on it
python -m src.communication --service-dir D rotate-root
```

`rewrap-epoch` accepts only bytes whose digest the ledger committed when they were written, so material forged later with a
stolen epoch key is refused. Writers and readers reload state under the lock, so a running process never writes with an old key.

**Suspected compromise.** Account: `revoke-user` or `rotate-password`. Epoch key: `revoke-epoch`, then `verify`, then decide per
record whether to `rewrap-epoch`. Service credentials: stop everything, preserve the directory, verify against an anchor made
before the suspected time, `rotate-root` and `rotate-keys`. An attacker who held the root key could have rewritten any history
that no independent anchor covers.

## Audit and integrity

Every service event is one ledger entry: authentication, decisions, disclosures (with the exact record IDs), delivery outcomes,
account, key, retention and verification actions. An entry contains the SHA-256 of its predecessor. Passphrases, tokens, keys,
payloads and search terms are not written. **A disclosure is committed to the ledger before data is returned**; if that fails,
nothing is returned.

A chain detects change, gaps and reordering inside the history it holds. Only an **anchor** kept elsewhere detects that the newest
part was removed or that the whole directory was put back to an earlier state. With `--anchor-dir` the service writes an anchor at
least every 100 entries and after administrative changes. A folder on another disk protects against loss or replacement of the
service directory. Because the service writes it, protection against the service identity itself needs a copy that identity
cannot change: copy anchors there regularly, or run `anchor`, store the printed checkpoint independently and check later with
`verify --anchor-file`. Entries newer than the last independent anchor are not protected against removal.

```text
python -m src.communication --service-dir D verify          # full check; exit code 2 on any problem
python -m src.communication --service-dir D audit --limit 100
```

Normal operation checks new ledger entries and every record it returns. Older entries covered by an index snapshot are
re-verified only by `verify`; schedule it. On an integrity failure the service refuses further work: preserve the directory,
do not edit files, run `verify`.

The design is a linear hash chain, as in classic secure audit logs: simple, and verification costs time proportional to history.
A Merkle history tree ([Crosby and Wallach, 2009](https://www.usenix.org/conference/usenixsecurity09/technical-sessions/presentation/efficient-data-structures-tamper-evident))
would give short proofs to third-party auditors, which SLAI does not currently have.

## Retention, deletion and data subjects

```text
python -m src.communication --service-dir D retention --rule internal:diagnostic:30 --rule *:*:365
python -m src.communication --service-dir D hold --type session --value s1 --reason CASE-12
python -m src.communication --service-dir D purge              # preview
python -m src.communication --service-dir D purge --apply
python -m src.communication --service-dir D find-subject       # term typed at a hidden prompt, not logged
python -m src.communication --service-dir D erase --record-id ID --reason REQUEST-7 --apply
```

* No rules means nothing is deleted. The most specific matching rule applies, the shortest among equals. Purge is never automatic:
  schedule it.
* Legal holds (agent, session, task, record, all) block purge, erasure and migration rollback.
* Deletion is entered in the ledger first (the record disappears from queries), then the file is removed; `recover` finishes an
  interrupted deletion. Index snapshots are rebuilt.
* **What remains:** the ledger keeps IDs, participants, session, task, type, classification, time and digests of deleted records;
  existing backups and exports are not changed. Run `export-tombstones` after deletions, keep it apart from backups, and after any
  restore run `reconcile-tombstones --apply`. `destroy-epoch` erases a record key from current state, not from older copies.
* If the system is high-risk under the EU AI Act, logs must in general be kept at least six months; check rules against that and
  against data-protection limits before applying them. See the assessment.
* Right of access: find the records, then export them with an account whose scope covers them. Rectification is not supported:
  records are immutable; add a correcting record or erase.

## Backup, restore and recovery

```text
python -m src.communication --service-dir D backup --destination NEW_FOLDER   # prints a checkpoint; excludes service.env
```

Back up `service.env` separately and keep the checkpoint apart from both. To restore: copy the backup to an isolated folder,
supply the credential file, then `verify`, `verify-backup --expected CHECKPOINT` and `reconcile-tombstones`. **A restored old
backup revives accounts, passphrases and keys that were revoked later**: compare with a recent anchor and repeat revocations before
serving. Restoring is a rollback, and a newer anchor will correctly report it.

| Interruption | What is left | Action |
|---|---|---|
| While appending a message | A record file without ledger entry | Repeating the send with the same `idempotency_key` adopts it; otherwise `recover` reports it and with `--apply` adopts or discards |
| While delivering | A recorded message with no completed outcome | `runtime.recover()` |
| While deleting | A ledger intent, files partly present | `recover --apply` |
| During `rotate-root` | Staged `service.env.next` | Completed or discarded automatically on the next start; pin the new root if it completed |
| During `upgrade` | Still the old format | Run the upgrade again |
| Administrative change | Intent without result in the audit | Check `status` before repeating |

Writes are flushed and atomically replaced, and POSIX directories are synchronized. Power loss on real hardware and NTFS
durability are untested.

## Upgrade and migration

**Service format.** Services created before this version use state v2 and are refused until upgraded. Stop all writers, then:

```text
python -m src.communication --service-dir D upgrade                                  # preview
python -m src.communication --service-dir D upgrade --apply --backup-to NEW_FOLDER
```

Record files are not rewritten. Existing accounts keep their scope and get the `read` permission only. Roll back by restoring the
backup with the unchanged credential file; messages written after the upgrade are then lost.

**Older records** (`migrate --kind ...`): `project-coordination` (SQLite), `quality-journal` and `safety-audit` (JSON lines),
`dialogue-context` (JSON).

```text
python -m src.communication --service-dir D migrate --kind dialogue-context --source FILE                 # dry run
python -m src.communication --service-dir D migrate --kind dialogue-context --source FILE --apply --backup-dir NEW
python -m src.communication --service-dir D migrate-verify   --manifest NEW\BATCH.manifest.json
python -m src.communication --service-dir D migrate-rollback --manifest NEW\BATCH.manifest.json --apply
python -m src.communication --service-dir D migrate-restore  --manifest NEW\BATCH.manifest.json --destination COPY
```

Sources are only read. Applying first writes an encrypted, signed copy of the source and proves it restores. IDs, timestamps
(with how they were obtained), relationships and a digest of each original are preserved; secret-named fields are withheld;
items too large for a message stay in the backup only. Repeating a migration imports nothing twice and does not bring back
deleted records. Records are labelled `confidential`. **The originals stay in place**: removing them, and pointing the code that
writes them at Communication, is a separate decision. `import-record` imports one approved record from an older native service.

Not covered: Provenance, Governance and other domain databases (they remain authoritative), training data, collaboration
snapshots and reader memory files.

## Communication Center

`applications/communication_center/` is a loopback web interface to the journal: sign-in, timeline, agent graph, sessions, search,
message detail with integrity status, export, audit and administration. See its README. The command-line launch does not wire
`authorize_read` or Governance hooks; a host that needs them constructs `CommunicationCenter(journal, authorize_read=..., governance=...)`.

For Linux hosts, `CommunicationReaderService` and `CommunicationSenderService` serve one request per connected Unix socket,
identifying the peer by kernel credentials. The host owns the socket, its permissions and admission.

## Performance

Measured on one 2-CPU Linux machine, Python 3.13, real `fsync` (median of three runs; the previous version in brackets).
Method and raw results: [`benchmarks/communication/`](../../benchmarks/communication/) and the readiness assessment.

| Operation | Time |
| --- | --- |
| Send with delivery | 8 ms (11 ms) |
| Append, one warm writer | 5.4 ms (4.0 ms), about 180 per second (240) |
| Append, four processes writing at once | 43 ms (21 ms), about 90 per second (190) |
| Append while someone signs in and reads | 6 ms (498 ms) |
| Search page of 25, signed in | 32 ms (not available) |
| Sign-in or password-authenticated view | about 0.4 s (same) |
| Full verification of 2,400 records | 6 s (not available) |
| Disk, 2,000 records | 10.6 MB (5.3 MB) |

**The channel suits coordination and audit traffic, not high-frequency telemetry.** All writers share one lock, and each process
verifies the entries other processes wrote, so aggregate throughput falls as writer processes are added. Prefer one writing
process; send large content as references.

## Testing

```powershell
python -m unittest discover -s tests -p "test_communication*.py" -v      # delivery, host, paths and blocklist included
python -m unittest discover -s applications/communication_center/tests -t . -v      # UI tests need Playwright and a built client
python -m unittest discover -s tests -p test_sldc.py -v
```

Tests use real SLDC cryptography. Governance, Privacy and agent tests skip when their dependencies are missing; a skip is not a pass.
Two tests need extra setup: `SLAI_TEST_SECOND_UID=1` (Linux with passwordless `sudo` to `nobody`) and `SLAI_COMM_BASELINE`
(a checkout of `dd75cfc3` for the upgrade test). `tests/verify_communication_ntfs.ps1` is for a disposable elevated Windows runner.
CI: `.github/workflows/communication-native.yml`.

## Limits

* Windows: not executed during this work. NTFS isolation, file replacement while handles are open, and the polling lock (several
  writer processes may starve one another) need testing.
* One host. No replication, failover or cross-host throttling; the lock file must not be on a network share.
* The service identity and in-process code are fully trusted. Machine keys are protected by file permissions only.
* Without an external anchor, removal of the newest history is undetectable.
* Privacy detection is heuristic and does not find every personal datum in free text; declare sensitive content `restricted`.
* Execution records carry metadata, not content. Agent identities are class names. `SharedMemory.publish` is recorded only on channels
  the host designates; other publications are classified as telemetry. The three-way status of every call site is in
  `communication_paths.py`. Applications that are not in this repository (submodules, untracked folders) are not covered.
* Delivery is at-least-once for idempotent recipients only; an uncertain outcome needs an operator (`reconcile`). A same-process Python
  object can still call a recipient's handler directly: required mode records and governs the paths above, it is not a sandbox.
* Compromised-passphrase screening needs a list you maintain (`SLAI_COMM_PASSWORD_BLOCKLIST`); none is shipped.
* Disclosed data cannot be recalled; deletion does not reach copies outside the service.

# SLAI Deployment System

This module provides a robust, modular, and rollback-first deployment architecture for SLAI (`v1.6.2+`). It supports version tagging, model rollback, Git history management, CI/CD triggering, and environment-aware deployments (e.g., `dev`, `staging`, `prod`).

It integrates with SLAI's core language architecture and is designed to ensure **traceability**, **recoverability**, and **structured release management** during rapid development and experimentation.

---

## Core Features

- **Rollback-First**: Full rollback support for model files and Git history (tags/commits).
- **Audit Logging**: Structured JSONL event logging with system metrics and sensitive field scrubbing.
- **Versioning**: SemVer-compliant Git tag creation and automated version bumping.
- **Branch Operations**: Safe creation, merging, and deletion of Git branches.
- **CI/CD Triggering**: Single authoritative trigger path via `trigger_ci()` + provider connector adapters.
- **Release Invariants**: Automatic lockfile generation/verification and environment invariant verification in pre-deploy checks.
- **Multi-Environment Support**: Isolate and manage deployments per environment (`dev`, `prod`, etc.).

---

## Directory Structure

```bash
deployment/
├── audit_logger.py
├── ci_trigger.py              # Authoritative CI trigger path + provider connectors + retry/auth validation
├── deployment_manager.py      # High-level orchestrator: deploy/rollback across environments
├── release_gate.py            # Release evidence register and go/no-go decision (release/v2.6.yaml)
├── release_invariants.py      # Lockfile + environment invariant generation and verification
├── rollback/
│   ├── __init__.py
│   ├── model_rollback.py
│   └── code_rollback.py
├── git_ops/
│   ├── __init__.py
│   ├── branch_ops.py
│   ├── commit_ops.py
│   └── version_ops.py
└── release/
    └── v2.6.yaml              # One evidence record per item of the v2.6 pre-release checklist
```

---

## CI Triggering Contract

`deployment/ci_trigger.py` enforces one dispatch flow:

1. `trigger_ci(env, branch)`
2. `get_connector(env)`
3. provider connector `.trigger(branch)`

For GitHub this includes:
- branch format validation,
- environment token validation,
- API dispatch to workflow `dispatches` endpoint,
- transient retry behavior for HTTP/network failures,
- explicit auth and non-retryable error handling.

---

## Release Invariants

`deployment/release_invariants.py` provides reproducibility artifacts integrated into release/deploy checks:

- `uv.lock`: exact dependency versions and hashes, resolved by `uv lock` from `pyproject.toml`.
- `deployment/environment_invariants.json`: runtime invariants (python version, platform, machine, deploy environment).

`DeploymentManager._pre_deployment_check()` now calls:

```python
ensure_release_invariants(strict=True)
```

So release flow fails fast when lockfile/environment contracts are violated.

---

## Release Gate

```bash
python -m deployment.release_gate check   # is the register valid? (CI runs this)
python -m deployment.release_gate gate    # may HEAD be released? exit code 0 = GO, 1 = NO-GO
```

An item counts as passed only with evidence files, a reviewer, a date and the exact commit that was reviewed. P0 items cannot be waived. The tests are in `tests/release/test_release_gate.py`.

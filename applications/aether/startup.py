"""Starting Aether: what ``--check`` reports. The generic checks, the client build and the build record live in ``applications.tools.startup``; this module only says
which of them Aether needs."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from ..tools import startup as T
from ..tools.startup import Finding, blocking, build_client, check_client, render      # noqa: F401  (re-exported for app)
from .bridge import HUB

TITLE = "Aether"
HERE = Path(__file__).resolve().parent
REQUIRED = (("PyYAML", "yaml", "6.0", "SLAI's configuration repository"),)
OPTIONAL = (("numpy", "numpy", "1.24", "the SLAI Simulation Agent's Monte Carlo playouts (the player works without them)"),)


def check_slai_services(root: Path | None) -> list[Finding]:
    """The two SLAI services the SLAI player is built on, imported rather than assumed: the external learner and the governed knowledge repository."""
    out: list[Finding] = []
    if root is None:
        return [Finding("SLAI learner", "error", "no SLAI checkout", "Start Aether from inside the SLAI folder or pass --slai-root."),
                Finding("SLAI knowledge repository", "error", "no SLAI checkout", "Start Aether from inside the SLAI folder or pass --slai-root.")]
    for name, module, attr in (("SLAI learner", "src.agents.learning.external_dispatch", "dispatch"), ("SLAI knowledge repository", "src.agents.knowledge.assurance", "KnowledgeRepository")):
        try:
            mod = __import__(module, fromlist=[attr])
            getattr(mod, attr)
            out.append(Finding(name, "ok", module))
        except Exception as exc:                                                      # noqa: BLE001 - whatever stops the import is the reason
            out.append(Finding(name, "error", f"{type(exc).__name__}: {exc}", "Use the Python environment SLAI itself runs in."))
    return out


def _learner_payload(name: str, checkpoint_dir: str | None) -> dict:
    from .heur import STYLES
    from .learner import FEATURES, schema_fingerprint
    return {"op": "configure", "name": name, "feature_dim": len(FEATURES), "action_dim": len(STYLES), "seed": 0, "learner_mode": "train", "learning_enabled": True,
            "min_episodes_per_update": 1, "checkpoint_dir": checkpoint_dir, "restore_on_start": True, "schema_fingerprint": schema_fingerprint()}


def check_learner_binding() -> Finding:
    """Initialisation and the schema contract: a service configured with Aether's rules/feature fingerprint must carry it. An importable dispatcher that
    drops the fingerprint (an older SLAI) would otherwise pass the import check and then be refused by the learner at run time."""
    name = "SLAI learner schema binding"
    try:
        from src.agents.learning.external_dispatch import dispatch                               # type: ignore
        from .learner import schema_fingerprint
        services: dict = {}
        res = dispatch(services, _learner_payload("aether.readiness", None))
        if res.get("status") != "ok":
            return Finding(name, "warn", f"{res.get('code')}: {res.get('message')}", "Learning stays off; the SLAI player still plays by search.")
        bound = getattr(getattr(services.get("aether.readiness"), "config", None), "schema_fingerprint", None)
        if bound != schema_fingerprint():
            return Finding(name, "warn", "the dispatcher accepted the configuration but did not bind the rules/features fingerprint",
                           "Update SLAI's src/agents/learning/external_dispatch.py (schema_fingerprint must be forwarded); learning stays off until then.")
        return Finding(name, "ok", "the fingerprint is bound to the service")
    except Exception as exc:                                                                      # noqa: BLE001
        return Finding(name, "warn", f"{type(exc).__name__}: {exc}", "Learning stays off; the SLAI player still plays by search.")


def check_learner_persistence(data_dir: Path | None) -> list[Finding]:
    """Persistence and restore, reported separately, in an isolated child of the configured data directory (removed afterwards): save a checkpoint, start a second
    service on the same directory, and require it to restore the same parameter hash. This exercises the durable path the learner will really use."""
    names = ("SLAI learner persistence", "SLAI learner restore")
    if data_dir is None:
        return [Finding(n, "warn", "no data directory to test", "") for n in names]
    probe: Path | None = None
    try:
        from src.agents.learning.external_dispatch import dispatch                               # type: ignore
        data_dir.mkdir(parents=True, exist_ok=True)
        probe = Path(tempfile.mkdtemp(prefix="readiness-", dir=str(data_dir)))
        first: dict = {}
        res = dispatch(first, _learner_payload("aether.readiness", str(probe)))
        if res.get("status") != "ok":
            return [Finding(names[0], "warn", f"{res.get('code')}: {res.get('message')}", f"Check that {data_dir} is writable."), Finding(names[1], "warn", "not tested", "")]
        saved = dispatch(first, {"op": "checkpoint", "name": "aether.readiness", "reason": "readiness", "force": True})
        if saved.get("status") != "ok":
            return [Finding(names[0], "warn", f"{saved.get('code')}: {saved.get('message')}", f"Check that {data_dir} is writable; learning would not survive a restart."),
                    Finding(names[1], "warn", "not tested", "")]
        out = [Finding(names[0], "ok", "a checkpoint was written and verified in a temporary child of the data directory")]
        second: dict = {}
        res2 = dispatch(second, _learner_payload("aether.readiness", str(probe)))
        want = first["aether.readiness"].policy.parameter_hash
        got = getattr(getattr(second.get("aether.readiness"), "policy", None), "parameter_hash", None)
        restored = (res2.get("restore") or {}).get("status")
        if res2.get("status") == "ok" and restored == "restored" and got == want:
            out.append(Finding(names[1], "ok", "a new service restored the saved parameters"))
        else:
            out.append(Finding(names[1], "warn", f"restore status {restored!r}; {res2.get('code') or ''} {res2.get('message') or ''}".strip(), "Saved learning would not be restored."))
        return out
    except Exception as exc:                                                                      # noqa: BLE001
        return [Finding(names[0], "warn", f"{type(exc).__name__}: {exc}", f"Check that {data_dir} is writable."), Finding(names[1], "warn", "not tested", "")]
    finally:
        if probe is not None:
            shutil.rmtree(probe, ignore_errors=True)


def check_environment(root: Path | None, client_dir: Path, *, app_dir: Path = HERE, data_dir: Path | None = None) -> list[Finding]:
    """Everything Aether needs. SLAI itself, its external learner and its governed knowledge repository are required (errors if missing). The guarded
    agents are warnings: the decision falls back or does without, and says so, when one does not import."""
    found = [T.check_python(root, TITLE), T.check_environment_marker(root, TITLE), T.check_slai(root, TITLE, required=True)]
    found += [T.check_dependency(r, TITLE, required=True) for r in REQUIRED]
    found += [T.check_dependency(r, TITLE, required=False) for r in OPTIONAL]
    found += check_slai_services(root)
    if root is not None and not blocking(found):
        found.append(check_learner_binding())
        if data_dir is not None:
            found += check_learner_persistence(data_dir)
    found.append(_check_tactics(app_dir))
    found += check_agent_imports()
    found.append(check_client(app_dir, client_dir))
    return found


def check_agent_imports() -> list[Finding]:
    """Each agent's module is imported, and nothing is built. The shared ``check_agents`` builds what it checks, and the hub keeps what it built: run before the
    bridge, that would give the game agents made without SLAI's AgentFactory and without Aether's settings (the audit store would be the checkout's shared one)."""
    out = []
    for key, spec in HUB.specs.items():
        result = HUB.probe(key)
        out.append(Finding(f"Agent: {spec.label}", "ok" if result["importable"] else "warn", "imports" if result["importable"] else str(result["error"]),
                           "" if result["importable"] else "The features that use it report why they are unavailable."))
    return out


def _check_tactics(app_dir: Path) -> Finding:
    path = app_dir / "data" / "tactics.json"
    if not path.is_file():
        return Finding("Tactics library", "error", f"{path} is missing", "Restore data/tactics.json.")
    try:
        from .knowledge import load_library
        n = len(load_library(path))
    except Exception as exc:                                                          # noqa: BLE001
        return Finding("Tactics library", "error", f"{type(exc).__name__}: {exc}", "Restore data/tactics.json.")
    return Finding("Tactics library", "ok", f"{n} validated tactics")

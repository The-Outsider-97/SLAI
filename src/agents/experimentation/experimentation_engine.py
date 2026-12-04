"""Domain façade of the Experimentation subsystem.

Composes protocol, design, randomization, analysis, validity, replication, evidence, session and memory modules behind one
typed dictionary-in/dictionary-out interface.  The engine loads and validates the subsystem's own configuration (the
agent never sees it), pins the configuration revision per experiment, serialises each experiment's mutations and
enforces the *stricter* of the subsystem limits and the agent's runtime limits.

Lifecycle: ``register_protocol`` (preregister) -> ``authorize`` -> ``randomize`` -> ``execute_run`` (bounded local runner)
or ``submit_observations`` (documented import/simulation path) -> ``analyze`` -> ``reproduce`` / independent replication
(``randomize`` with kind ``replication`` + ``compare_replication``) -> ``synthesize_evidence`` -> ``get_report``.

Trusted bindings (``bind_trusted_runtime``) come from the host composition root, never from request data: approval
authority, runner adapters, provenance recorder, communication and protected memory.  A request names a ``runner_id``;
it can never carry code.  Where a required integration is not bound the operation fails closed.
"""
from __future__ import annotations

__version__ = "2.5.0"

import math
import time

from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Any, Protocol

from logs.logger import PrettyPrinter, get_logger  # pyright: ignore[reportMissingImports]

from .experimentation_analysis import Analyzer
from .experimentation_evidence import EvidenceManager
from .experimentation_memory import ExperimentationMemory
from .experimentation_protocol import ParsedProtocol, ProtocolManager
from .experimentation_session import Experiment, ExperimentRegistry, Run
from .experimentation_types import (
    AnalysisMode, EvidenceKind, ExperimentationSettings, ExperimentStatus, RunStatus, RuntimeLimits, Severity,
)
from .modules.causal_experiment import CausalExperimentChecker
from .modules.experimental_design import DesignEngine
from .modules.hypothesis_engine import HypothesisEngine
from .modules.information_gain import InformationPlanner
from .modules.power_analysis import PowerAnalyzer
from .modules.randomization import Randomizer
from .modules.replication_engine import ReplicationEngine
from .modules.sequential_testing import SequentialTester
from .modules.validity_analysis import ValidityAnalyzer, finding
from .utils.config_loader import load_global_config
from .utils.experimentation_errors import (
    EvidenceIntegrityError, ExperimentationAuthorizationError, ExperimentationBudgetError, ExperimentationDependencyError, ExperimentationError,
    ExperimentationStateError, ExperimentationTimeoutError, ExperimentationValidationError, InvalidProtocolError, UnsupportedDesignError,
)
from .utils.experimentation_helpers import (
    canonical_json, derive_seed, digest, fields, identifier, integer, json_safe, new_id, number, one_of, sequence, text,
)

logger = get_logger("Experimentation Engine")
printer = PrettyPrinter()

_DEFAULT_TENANT = "default"
_RUN_KINDS = ("primary", "replication", "pilot", "selection")
_HANDOFF_RECIPIENTS = ("knowledge_agent", "learning_agent", "reasoning_agent", "evaluation_agent")
_IMPORT_KINDS = (EvidenceKind.SIMULATED, EvidenceKind.OFFLINE_REPLAY, EvidenceKind.IMPORTED, EvidenceKind.OBSERVATIONAL)
_COMMON = ("tenant_id", "expected_revision", "idempotency_key")


class ApprovalPort(Protocol):
    """Governance approval bound to the exact protocol digest and effect class."""

    def request(self, binding: Mapping[str, Any], *, ttl: int, summary: Mapping[str, Any]) -> tuple[str, float]: ...
    def verify(self, approval_id: str, binding: Mapping[str, Any]) -> tuple[bool, str]: ...
    def consume(self, approval_id: str, binding: Mapping[str, Any]) -> None: ...


class RunnerAdapter(Protocol):
    """Trusted, bounded unit runner registered by the composition root. ``run_unit`` must honour ``context['cancel']``."""

    idempotent: bool

    def run_unit(self, unit: Mapping[str, Any], arm: str, context: Mapping[str, Any]) -> Mapping[str, Any]: ...


class LocalCallableRunner:
    """Adapter around a host-supplied callable ``func(unit, arm, context) -> {"values": {...}, "cost": x, "compute_seconds": y}``."""

    def __init__(self, func: Callable[[Mapping[str, Any], str, Mapping[str, Any]], Mapping[str, Any]], *, idempotent: bool = True) -> None:
        if not callable(func):
            raise ExperimentationDependencyError("A runner must wrap a callable")
        self._func, self.idempotent = func, bool(idempotent)

    def run_unit(self, unit: Mapping[str, Any], arm: str, context: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._func(unit, arm, context)


@dataclass(frozen=True)
class _Kit:
    protocols: ProtocolManager
    hypotheses: HypothesisEngine
    designs: DesignEngine
    randomizer: Randomizer
    power: PowerAnalyzer
    sequential: SequentialTester
    information: InformationPlanner
    causal: CausalExperimentChecker
    validity: ValidityAnalyzer
    analyzer: Analyzer
    replication: ReplicationEngine
    evidence: EvidenceManager


def _strip(request: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in request.items() if k not in ("idempotency_key", "expected_revision")}


class ExperimentationEngine:
    def __init__(self, *, memory_store: Any = None, limits: RuntimeLimits | None = None, settings: ExperimentationSettings | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        """``settings`` is for hosts and tests that already hold a validated snapshot; by default the subsystem loads its own."""
        self._limits = limits or RuntimeLimits()
        self._settings = settings or ExperimentationSettings.from_mapping(load_global_config(), self._limits)
        self._memory = ExperimentationMemory(self._settings, memory_store)
        self._clock = clock
        self._registry = ExperimentRegistry(self._settings)
        self._kits: dict[str, _Kit] = {}
        self._lock = RLock()
        self._approvals: ApprovalPort | None = None
        self._runners: dict[str, RunnerAdapter] = {}
        self._provenance: Any = None
        self._communication: Any = None
        logger.info("Experimentation engine ready | config=%s | persistence=%s", self._settings.revision, self._memory.enabled)

    # ------------------------------------------------------------------ trusted runtime
    def bind_trusted_runtime(self, *, approvals: ApprovalPort | None = None, runners: Mapping[str, Any] | None = None, provenance: Any = None,
                             communication: Any = None, memory_store: Any = None) -> None:
        """Called by the composition root only. Binding is additive: a port that is not supplied keeps its current binding."""
        if approvals is not None and not all(callable(getattr(approvals, n, None)) for n in ("request", "verify", "consume")):
            raise ExperimentationDependencyError("Approval binding lacks request/verify/consume")
        if communication is not None and not callable(getattr(communication, "send", None)):
            raise ExperimentationDependencyError("Communication binding lacks send()")
        if provenance is not None and not callable(getattr(provenance, "record_event", None)):
            raise ExperimentationDependencyError("Provenance binding lacks record_event()")
        new_runners: dict[str, RunnerAdapter] = {}
        for rid, adapter in (runners or {}).items():
            rid = identifier(rid, "runner_id")
            if callable(getattr(adapter, "run_unit", None)):
                new_runners[rid] = adapter
            elif callable(adapter):
                new_runners[rid] = LocalCallableRunner(adapter)
            else:
                raise ExperimentationDependencyError("A runner must be an adapter with run_unit() or a callable", context={"runner_id": rid})
        self._approvals = approvals if approvals is not None else self._approvals
        self._provenance = provenance if provenance is not None else self._provenance
        self._communication = communication if communication is not None else self._communication
        self._runners.update(new_runners)
        if memory_store is not None:
            self._memory = ExperimentationMemory(self._settings, memory_store)
        self._kits.clear()

    @property
    def settings(self) -> ExperimentationSettings:
        return self._settings

    def reload(self) -> str:
        """Load the subsystem configuration again for *new* experiments; registered experiments stay pinned to their revision."""
        self._settings = ExperimentationSettings.from_mapping(load_global_config(), self._limits)
        self._memory = ExperimentationMemory(self._settings, self._memory._store)
        self._kits.clear()
        return self._settings.revision

    def _kit(self, settings: ExperimentationSettings) -> _Kit:
        kit = self._kits.get(settings.fingerprint)
        if kit is None:
            kit = _Kit(ProtocolManager(settings), HypothesisEngine(settings), DesignEngine(settings), Randomizer(settings), PowerAnalyzer(settings), SequentialTester(settings),
                       InformationPlanner(settings), CausalExperimentChecker(settings), ValidityAnalyzer(settings), Analyzer(settings), ReplicationEngine(settings),
                       EvidenceManager(settings, self._provenance))
            self._kits[settings.fingerprint] = kit
        return kit

    # ------------------------------------------------------------------ access
    @staticmethod
    def _tenant(request: Mapping[str, Any]) -> str:
        return identifier(request.get("tenant_id", _DEFAULT_TENANT), "tenant_id")

    def _guard(self, request: Mapping[str, Any]) -> None:
        size = len(canonical_json(request))
        if size > self._settings.protocol.max_message_bytes:
            raise ExperimentationBudgetError("Request exceeds the maximum message size", context={"bytes": size})

    def _lookup(self, tenant: str, experiment_id: str) -> Experiment:
        now = self._clock()
        exp = self._registry.get(tenant, experiment_id, now)
        if exp is None:
            loaded = self._memory.load_session(tenant, experiment_id, self._kit(self._settings).protocols, now)
            if loaded is None:
                raise ExperimentationStateError("Unknown experiment")
            self._registry.adopt(loaded)
            exp = loaded
        return exp

    @contextmanager
    def _experiment(self, request: Mapping[str, Any], *, mutate: bool = True) -> Iterator[Experiment]:
        self._guard(request)
        exp = self._lookup(self._tenant(request), identifier(request.get("experiment_id"), "experiment_id"))
        with exp.lock:
            exp.require_active(self._clock())
            if request.get("expected_revision") is not None:
                exp.check_revision(request["expected_revision"])
            before = exp.revision
            try:
                yield exp
            except BaseException:
                if mutate and exp.revision != before:      # keep recorded transitions durable
                    try:
                        self._memory.save_session(exp)
                    except ExperimentationError:
                        logger.error("Experiment state could not be persisted after a failed operation | id=%s", exp.experiment_id)
                raise
            if mutate and exp.revision != before:
                self._memory.save_session(exp)

    def _mutating(self, operation: str, request: Mapping[str, Any], action: Callable[[Experiment], dict[str, Any]]) -> dict[str, Any]:
        """One mutation under the experiment lock with idempotent replay and optimistic revision checking."""
        with self._experiment(request) as exp:
            key = request.get("idempotency_key")
            if key is not None:
                key = text(key, "idempotency_key", 128)
            rd = digest({"op": operation, "request": _strip(request)})
            replay = exp.replayed(key, rd)
            if replay is not None:
                return {**replay, "idempotent_replay": True}
            result = action(exp)
            exp.bump()
            result["summary"] = self._summary(exp)
            stored = result if len(canonical_json(result)) <= 65536 else {"summary": result["summary"], "note": "result too large to replay; fetch it with get_report/get_status"}
            exp.remember(key, rd, stored)
            return result

    @staticmethod
    def _summary(exp: Experiment) -> dict[str, Any]:
        return {"experiment_id": exp.experiment_id, "status": exp.status.value, "revision": exp.revision, "protocol_digest": exp.protocol.digest,
                "mode": exp.protocol.mode.value, "runs": len(exp.runs), "analyses": len(exp.analyses)}

    def _timeout(self, deadline: float | None, stage: str) -> None:
        if deadline is not None and time.monotonic() > deadline:
            raise ExperimentationTimeoutError("Operation exceeded its time budget", context={"stage": stage})

    def _deadline(self, settings: ExperimentationSettings | None = None) -> float | None:
        limit = (settings or self._settings).limits.timeout_seconds
        return None if limit is None else time.monotonic() + limit

    # ------------------------------------------------------------------ stateless planning operations
    def formulate_hypothesis(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a hypothesis and report whether it is confirmatory-ready; missing elements make it exploratory."""
        self._guard(request)
        d = fields(request, ["hypothesis", "endpoints"], [], "request")
        kit = self._kit(self._settings)
        endpoints = kit.protocols._endpoints(d["endpoints"])
        return {**kit.hypotheses.formulate(d["hypothesis"], endpoints), "config_revision": self._settings.revision}

    def design_experiment(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a design and report allocation, aliasing/resolution (factorial) and balance diagnostics."""
        self._guard(request)
        d = fields(request, ["design"], ["n_units"], "request")
        kit = self._kit(self._settings)
        spec = kit.designs.parse(d["design"])
        out: dict[str, Any] = {"design": spec.to_dict(), "config_revision": self._settings.revision}
        if spec.factorial is not None:
            out["factorial"] = {"cells": spec.factorial.cells, "resolution": kit.designs.resolution(spec.factorial), "aliasing": kit.designs.aliasing(spec.factorial)}
        if "n_units" in d:
            n = integer(d["n_units"], 2, self._settings.protocol.max_units, "n_units")
            out["diagnostics"] = kit.designs.diagnostics(spec, n)
        out["compatibility_matrix"] = kit.protocols.compatibility_matrix()
        return out

    def estimate_sample_size(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Power / sample size / minimal detectable effect / precision with the stated model and assumptions."""
        self._guard(request)
        out = self._kit(self._settings).power.estimate(request)
        out["config_revision"] = self._settings.revision
        out["power_record_digest"] = digest({"request": request, "result": json_safe(out)})
        return out

    def plan_information_gain(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Expected information gain of one experiment (``model``) or budget-constrained selection among candidates."""
        self._guard(request)
        kit = self._kit(self._settings)
        if "model" in request:
            fields(request, ["model"], [], "request")
            return kit.information.information_gain(request["model"])
        return kit.information.select(request)

    # ------------------------------------------------------------------ registration and approval
    def register_protocol(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Preregister a protocol (a new experiment). Re-sending the same protocol under the same ``experiment_id`` is idempotent."""
        self._guard(request)
        d = fields(request, ["protocol"], ["tenant_id", "experiment_id", "correlation_id", "idempotency_key"], "request")
        tenant = self._tenant(d)
        kit = self._kit(self._settings)
        protocol = kit.protocols.parse(d["protocol"])
        eid = identifier(d["experiment_id"], "experiment_id") if "experiment_id" in d else None
        now = self._clock()
        if eid is not None:
            existing = self._registry.get(tenant, eid, now)
            if existing is not None:
                if existing.protocols[0].digest != protocol.digest:
                    raise ExperimentationStateError("Experiment identifier is already registered with a different protocol")
                return {"experiment": existing.view(), "protocol": protocol.summary(), "idempotent_replay": True, "summary": self._summary(existing)}
        exp = self._registry.create(tenant, protocol, now, d.get("correlation_id"), eid)
        try:
            self._memory.save_session(exp)
        except ExperimentationError:
            self._registry.remove(tenant, exp.experiment_id)
            raise
        return {"experiment": exp.view(), "protocol": protocol.summary(), "persistence": self._memory.enabled, "summary": self._summary(exp)}

    def amend_protocol(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = fields(request, ["experiment_id", "changes", "reason"], list(_COMMON), "request")

        def act(exp: Experiment) -> dict[str, Any]:
            if exp.active_runs():
                raise ExperimentationStateError("A protocol cannot be amended while a run is active")
            if exp.status not in (ExperimentStatus.PREREGISTERED, ExperimentStatus.READY, ExperimentStatus.COMPLETED, ExperimentStatus.STOPPED, ExperimentStatus.ANALYZED, ExperimentStatus.FAILED):
                raise ExperimentationStateError("Experiment is not in an amendable state", context={"status": exp.status.value})
            new, record = self._kit(exp.settings).protocols.amend(exp.protocol, d["changes"], reason=d["reason"], outcomes_seen=exp.outcomes_seen, revision=len(exp.protocols))
            exp.add_revision(new, record, self._clock())
            if exp.status is ExperimentStatus.READY:
                exp.transition(ExperimentStatus.PREREGISTERED, self._clock(), "amended")
            return {"amendment": record, "protocol": new.summary()}
        return self._mutating("amend_protocol", d, act)

    def authorize(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Request, then verify, Governance approval bound to the protocol digest, evidence kind, effect class and budget."""
        d = fields(request, ["experiment_id"], [*_COMMON, "approval_id"], "request")

        def act(exp: Experiment) -> dict[str, Any]:
            p, now = exp.protocol, self._clock()
            if exp.status not in (ExperimentStatus.PREREGISTERED, ExperimentStatus.READY, ExperimentStatus.ANALYZED):
                raise ExperimentationStateError("Experiment cannot be authorized in this state", context={"status": exp.status.value})
            if not p.requires_approval:
                exp.approvals[p.digest] = {"basis": "offline_sandbox_policy", "approval_id": None, "consumed": False, "at": now}
                if exp.status is not ExperimentStatus.READY:
                    exp.transition(ExperimentStatus.READY, now, "offline_sandbox_policy")
                return {"authorized": True, "basis": "offline_sandbox_policy", "experiment": exp.view()}
            if self._approvals is None:
                raise ExperimentationDependencyError("This protocol needs Governance approval but no approval authority is bound (fail closed)")
            binding = self._binding(exp)
            if "approval_id" not in d:
                ttl = int(max(60, min(86400, exp.expires_at - now)))
                aid, expires = self._approvals.request(binding, ttl=ttl, summary={"experiment_id": exp.experiment_id, "protocol_digest": p.digest, "risk_class": p.environment.risk_class.value,
                                                                                  "evidence_kind": p.environment.kind.value, "budget": p.budget.to_dict()})
                exp.record("approval_requested", now, approval_id=str(aid)[:64])
                return {"authorized": False, "status": "approval_pending", "approval_id": aid, "expires_at": expires, "binding_digest": digest(binding)}
            ok, reason = self._approvals.verify(identifier(d["approval_id"], "approval_id"), binding)
            if not ok:
                raise ExperimentationAuthorizationError("Approval does not authorize this exact protocol", context={"reason": str(reason)[:64]})
            exp.approvals[p.digest] = {"basis": "governance_approval", "approval_id": d["approval_id"], "consumed": False, "at": now, "binding_digest": digest(binding)}
            if exp.status is not ExperimentStatus.READY:
                exp.transition(ExperimentStatus.READY, now, "approved")
            return {"authorized": True, "basis": "governance_approval", "experiment": exp.view()}
        return self._mutating("authorize", d, act)

    @staticmethod
    def _binding(exp: Experiment) -> dict[str, Any]:
        p = exp.protocol
        return {"experiment_id": exp.experiment_id, "protocol_digest": p.digest, "risk_class": p.environment.risk_class.value, "evidence_kind": p.environment.kind.value,
                "runner_id": p.environment.runner_id, "budget": p.budget.to_dict()}

    # ------------------------------------------------------------------ randomization
    def randomize(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Create a run and its deterministic, re-verified assignment. ``kind='replication'`` needs a fresh seed and disjoint units."""
        d = fields(request, ["experiment_id", "units"], [*_COMMON, "kind", "seed", "source_run_id", "data_role"], "request")

        def act(exp: Experiment) -> dict[str, Any]:
            p, kit, now = exp.protocol, self._kit(exp.settings), self._clock()
            kind = one_of(d.get("kind", "primary"), _RUN_KINDS, "kind")
            if kind == "replication":
                src = exp.get_run(d["source_run_id"]) if "source_run_id" in d else None
                if src is None or "seed" not in d:
                    raise InvalidProtocolError("A replication needs source_run_id and a new seed")
                if not any(a["run_id"] == src.run_id for a in exp.analyses):
                    raise ExperimentationStateError("The source run must have been analysed before it can be replicated")
                if exp.status is ExperimentStatus.ANALYZED:
                    if p.requires_approval and exp.approvals.get(p.digest, {}).get("consumed", True):
                        raise ExperimentationAuthorizationError("A replication needs a new approval: call authorize again")
                    exp.transition(ExperimentStatus.READY, now, "replication")
            elif exp.status is not ExperimentStatus.READY:
                raise ExperimentationStateError("Experiment must be authorized (ready) before randomization", context={"status": exp.status.value})
            if p.digest not in exp.approvals:
                raise ExperimentationAuthorizationError("This protocol revision has not been authorized")
            if kind == "primary" and any(r.kind == "primary" for r in exp.runs.values()):
                raise ExperimentationStateError("A primary run already exists; use kind='replication' for new data")
            units = kit.randomizer.parse_units(d["units"])
            cap = min(exp.settings.protocol.max_units, p.budget.max_units or exp.settings.protocol.max_units)
            if len(units) > cap:
                raise ExperimentationBudgetError("Too many units for this protocol", context={"units": len(units), "maximum": cap})
            used = {u for r in exp.runs.values() for u in r.unit_ids}
            if kind in ("replication", "primary") and used & {u["unit_id"] for u in units}:
                raise ExperimentationValidationError("Units already used in another run cannot be reused: independence would be lost")
            cfg = dict(p.canonical["assignment"])
            if kind == "replication":
                seed = integer(d["seed"], 0, 2 ** 63 - 1, "seed")
                if seed in {r.seed for r in exp.runs.values()}:
                    raise InvalidProtocolError("A replication must use a seed that no earlier run used")
                cfg["seed"] = seed
            elif "seed" in d and int(d["seed"]) != cfg["seed"]:
                raise InvalidProtocolError("The primary run uses the preregistered seed")
            res = kit.randomizer.assign(p.design, units, cfg)
            kit.randomizer.verify(p.design, units, cfg, res["record"])
            role = text(d.get("data_role", "confirmatory" if kind == "primary" else ("replication" if kind == "replication" else kind)), "data_role", 32)
            res["record"]["data_role"] = role
            run = Run(run_id=new_id("run"), kind=kind, protocol_digest=p.digest, evidence_kind=p.environment.kind.value, seed=int(cfg["seed"]), parent_run_id=d.get("source_run_id"),
                      units=units, assignments=res["assignments"], assignment_record=res["record"], now=now)
            run.data_role = role
            exp.add_run(run, now)
            run.status = RunStatus.READY
            out: dict[str, Any] = {"run": run.view(), "assignment": res["record"], "assignments": res["assignments"]}
            if p.unit_target is not None and len(units) != p.unit_target:
                out["warnings"] = [f"unit count {len(units)} differs from the preregistered planned_units {p.unit_target}; recorded as a deviation"]
            if p.design.kind in ("two_arm", "blocked", "cluster") and any(u["covariates"] for u in units):
                out["covariate_balance"] = kit.randomizer.balance(res["assignments"], units, p.design.arms[0], p.design.arms[1])
            return out
        return self._mutating("randomize", d, act)

    # ------------------------------------------------------------------ run lifecycle helpers
    def _begin(self, exp: Experiment, run: Run, now: float, want: Mapping[str, float]) -> None:
        """Common start: approval consumption, budget reservation and the READY -> RUNNING transitions."""
        p = exp.protocol
        if run.protocol_digest != p.digest:
            raise ExperimentationStateError("Run belongs to a superseded protocol revision")
        if run.status is not RunStatus.READY:
            raise ExperimentationStateError("Run is not ready", context={"status": run.status.value})
        if exp.status is not ExperimentStatus.READY:
            raise ExperimentationStateError("Experiment is not ready to run", context={"status": exp.status.value})
        if len(exp.active_runs()) >= exp.settings.runs.max_active_runs:
            raise ExperimentationBudgetError("Too many active runs")
        if p.requires_approval:
            rec = exp.approvals.get(p.digest)
            if rec is None or rec.get("consumed"):
                raise ExperimentationAuthorizationError("No unconsumed approval for this protocol revision")
            if self._approvals is None:
                raise ExperimentationDependencyError("Approval authority is not bound (fail closed)")
            binding = self._binding(exp)
            ok, reason = self._approvals.verify(rec["approval_id"], binding)
            if not ok:
                raise ExperimentationAuthorizationError("Approval is no longer valid for this run", context={"reason": str(reason)[:64]})
            self._approvals.consume(rec["approval_id"], binding)
            rec["consumed"] = True
        exp.reserve(run.run_id, want)
        run.status, run.started_at = RunStatus.RUNNING, now
        exp.transition(ExperimentStatus.RUNNING, now, "run_started")
        exp.record("run_started", now, run_id=run.run_id)

    def _want(self, exp: Experiment, run: Run, seconds: float) -> dict[str, float]:
        cap, held = exp.effective_budget(), exp.committed()
        return {"units": float(len(run.units)), "runs": 1.0, "seconds": float(seconds), "cost": max(0.0, cap["cost"] - held.get("cost", 0.0)),
                "compute_seconds": max(0.0, cap["compute_seconds"] - held.get("compute_seconds", 0.0))}

    def _finalize(self, exp: Experiment, run: Run, status: RunStatus, stop_reason: str | None, usage: Mapping[str, float], now: float, deviations: list[dict[str, Any]],
                  artifacts: Sequence[Mapping[str, str]] = ()) -> dict[str, Any]:
        kit, p = self._kit(exp.settings), exp.protocol
        run.dispatching = False
        run.status, run.finished_at, run.stop_reason = status, now, stop_reason
        run.seal()
        try:
            exp.reconcile(run.run_id, usage)
        except ExperimentationBudgetError:
            deviations.append({"code": "budget_exceeded", "message": "measured usage exceeded a hard budget limit"})
            run.stop_reason = run.stop_reason or "budget_exceeded"
        if p.unit_target is not None and run.kind == "primary" and len(run.units) != p.unit_target:
            deviations.append({"code": "sample_size_deviation", "planned": p.unit_target, "actual": len(run.units)})
        manifest = kit.evidence.run_manifest(experiment_id=exp.experiment_id, run=run, protocol=p, deviations=deviations, artifacts=artifacts, now=now)
        prov = kit.evidence.record(manifest, label=f"run {run.run_id}", kind="run_manifest", parents=[p.digest])
        exp.manifests[run.run_id] = manifest
        run.manifest_id = manifest["manifest_digest"][:32]
        if not any(r.status is RunStatus.RUNNING for r in exp.runs.values()):
            target = {RunStatus.COMPLETED: ExperimentStatus.COMPLETED, RunStatus.STOPPED: ExperimentStatus.STOPPED, RunStatus.FAILED: ExperimentStatus.FAILED,
                      RunStatus.CANCELLED: ExperimentStatus.CANCELLED}[status]
            exp.transition(target, now, stop_reason or "finished")
        exp.record("run_finished", now, run_id=run.run_id, status=status.value, stop_reason=stop_reason)
        return {"manifest": manifest, "provenance": prov}

    # ------------------------------------------------------------------ bounded local execution
    def execute_run(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Run a READY run through the trusted runner bound for the protocol's ``runner_id`` (bounded; never executes request-supplied code)."""
        d = fields(request, ["experiment_id", "run_id"], [*_COMMON, "artifacts"], "request")
        started = time.monotonic()
        deadline = self._deadline()
        with self._experiment(d) as exp:
            key = d.get("idempotency_key")
            rd = digest({"op": "execute_run", "request": _strip(d)})
            replay = exp.replayed(key, rd)
            if replay is not None:
                return {**replay, "idempotent_replay": True}
            p, kit, now = exp.protocol, self._kit(exp.settings), self._clock()
            run = exp.get_run(d["run_id"])
            if p.environment.kind in (EvidenceKind.IMPORTED, EvidenceKind.OBSERVATIONAL):
                raise UnsupportedDesignError("Imported and observational evidence is submitted with submit_observations, not executed")
            runner = self._runners.get(p.environment.runner_id or "")
            if runner is None:
                raise ExperimentationDependencyError("No trusted runner is bound for this protocol's runner_id (fail closed)", context={"runner_id": str(p.environment.runner_id)[:64]})
            artifacts = kit.evidence.artifact_refs(d.get("artifacts"))
            run_seconds = min(exp.settings.runs.run_timeout_seconds, p.budget.max_seconds or exp.settings.runs.run_timeout_seconds)
            self._begin(exp, run, now, self._want(exp, run, run_seconds))
            run.dispatching = True
            exp.bump()
            cap = exp.reservations[run.run_id]
            protocol, settings, units, assignments = p, exp.settings, list(run.units), list(run.assignments)
        self._memory.save_session(exp)
        # ----- dispatch (outside the lock so status/cancel stay responsive)
        try:
            rows, usage, stop, notes = self._dispatch(exp, run, protocol, runner, kit, settings, units, assignments, cap, run_seconds, deadline)
            status = {"cancelled": RunStatus.CANCELLED, "runner_failing": RunStatus.FAILED}.get(stop, RunStatus.STOPPED if stop in ("stopping_rule", "budget_hard_stop", "run_timeout") else RunStatus.COMPLETED)
        except BaseException as exc:
            rows, usage, stop, notes, status = [], {"runs": 1.0, "seconds": time.monotonic() - started}, f"error:{type(exc).__name__}", [], RunStatus.FAILED
            raised: BaseException | None = exc
        else:
            raised = None
        with self._experiment(d) as exp:
            run = exp.get_run(d["run_id"])
            exp.add_rows(run, rows)
            usage["seconds"] = usage.get("seconds", time.monotonic() - started)
            usage.setdefault("units", float(len({r["unit_id"] for r in rows})))
            usage.setdefault("runs", 1.0)
            if exp.cancel_event.is_set() and status is RunStatus.COMPLETED:
                status, stop = RunStatus.CANCELLED, "cancelled"
            fin = self._finalize(exp, run, status, stop, usage, self._clock(), notes, artifacts)
            exp.bump()
            self._memory.save_observations(exp, run.run_id)
            result = {"run": run.view(), "manifest": fin["manifest"], "provenance": fin["provenance"], "deviations": notes, "summary": self._summary(exp)}
            exp.remember(d.get("idempotency_key"), digest({"op": "execute_run", "request": _strip(d)}), result)
        if raised is not None:
            raise raised
        return result

    def _dispatch(self, exp: Experiment, run: Run, p: ParsedProtocol, runner: RunnerAdapter, kit: _Kit, settings: ExperimentationSettings, units: Sequence[Mapping[str, Any]],
                  assignments: Sequence[Mapping[str, Any]], reserved: Mapping[str, float], run_seconds: float, deadline: float | None) -> tuple[list[dict[str, Any]], dict[str, float], str | None, list[dict[str, Any]]]:
        cfg = settings.runs
        workers = min(cfg.max_concurrency, p.budget.max_concurrency or cfg.max_concurrency)
        unit_timeout = cfg.unit_timeout_seconds
        by_id = {u["unit_id"]: u for u in units}
        names = set(p.endpoints)
        binary = {n for n, e in p.endpoints.items() if e.type.value == "binary"}
        groups: list[list[tuple[Mapping[str, Any], str, int]]] = []
        for index, a in enumerate(sorted(assignments, key=lambda a: a["unit_id"])):
            arms = list(a["order"]) if p.design.kind == "paired" else [a["arm"]]
            groups.append([(by_id[a["unit_id"]], arm, index) for arm in arms])
        rows: list[dict[str, Any]] = []
        started = time.monotonic()
        cost = compute = 0.0
        failures = invalid = timeouts = consecutive = 0
        stop: str | None = None
        retries = cfg.max_retries if getattr(runner, "idempotent", False) else 0
        stopping = p.stopping
        primary = p.hypothesis.estimand.endpoint
        pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="exp-run")

        def one(unit: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
            ctx = {"seed": derive_seed(run.seed, "unit", unit["unit_id"], arm), "run_id": run.run_id, "cancel": exp.cancel_event, "endpoints": sorted(names), "timeout_seconds": unit_timeout}
            last: BaseException | None = None
            for _attempt in range(retries + 1):
                try:
                    return runner.run_unit(unit, arm, ctx)
                except Exception as exc:       # noqa: BLE001 - runner errors are counted, never leaked
                    last = exc
            raise last  # type: ignore[misc]

        try:
            i = 0
            while i < len(groups):
                if exp.cancel_event.is_set():
                    stop = "cancelled"
                    break
                if time.monotonic() - started > run_seconds:
                    stop = "run_timeout"
                    break
                self._timeout(deadline, "dispatch")
                batch = groups[i:i + max(1, workers)]
                futures = [(task, pool.submit(one, task[0], task[1])) for g in batch for task in g]
                for (unit, arm, index), fut in futures:
                    values: dict[str, float] = {}
                    try:
                        out = fut.result(timeout=unit_timeout)
                        raw = out.get("values") if isinstance(out, Mapping) else None
                        if not isinstance(raw, Mapping):
                            raise ValueError
                        for name, v in raw.items():
                            if name in names and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and (name not in binary or float(v) in (0.0, 1.0)):
                                values[name] = float(v)
                            else:
                                invalid += 1
                        for k in ("cost", "compute_seconds"):
                            x = out.get(k, 0.0)
                            if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) and x >= 0:
                                cost += float(x) if k == "cost" else 0.0
                                compute += float(x) if k == "compute_seconds" else 0.0
                        consecutive = 0
                    except FutureTimeout:
                        fut.cancel()
                        timeouts += 1
                        failures += 1
                        consecutive += 1
                    except Exception:     # noqa: BLE001
                        failures += 1
                        consecutive += 1
                    rows.append({"unit_id": unit["unit_id"], "arm": arm, "index": index, "values": values})
                i += len(batch)
                if consecutive >= max(5, workers * 2):
                    stop = "runner_failing"
                    break
                if cost > reserved.get("cost", math.inf) + 1e-12 or compute > reserved.get("compute_seconds", math.inf) + 1e-12:
                    stop = "budget_hard_stop"
                    break
                if stopping["kind"] != "fixed_horizon":
                    stream = kit.analyzer.sequential_stream(stopping, p.hypothesis.direction, [r for r in rows if primary in r["values"]], p.design.arms, primary, p.canonical["analysis"]["duplicate_unit_policy"])
                    if stream and kit.sequential.evaluate(stopping, stream)["decision"] != "continue":
                        stop = "stopping_rule"
                        break
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        notes: list[dict[str, Any]] = []
        if failures:
            notes.append({"code": "runner_failures", "count": failures, "timeouts": timeouts})
        if invalid:
            notes.append({"code": "invalid_runner_values", "count": invalid})
        if stop in ("stopping_rule",):
            notes.append({"code": "stopped_by_prespecified_rule", "units_processed": len({r["unit_id"] for r in rows})})
        return rows, {"seconds": time.monotonic() - started, "cost": cost, "compute_seconds": compute, "units": float(len({r["unit_id"] for r in rows})), "runs": 1.0}, stop, notes

    # ------------------------------------------------------------------ import / simulation path
    def submit_observations(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Documented import/simulation path: observations for a run of a protocol whose evidence kind is simulated, offline_replay, imported or observational.

        Real randomized evidence is accepted only from a bound runner (``execute_run``), never from request data.
        """
        d = fields(request, ["experiment_id", "run_id", "observations"], [*_COMMON, "final", "source", "artifacts"], "request")

        def act(exp: Experiment) -> dict[str, Any]:
            p, kit, now = exp.protocol, self._kit(exp.settings), self._clock()
            run = exp.get_run(d["run_id"])
            if p.environment.kind not in _IMPORT_KINDS:
                raise UnsupportedDesignError("Real randomized evidence must come from a bound runner; request data cannot attest it", context={"evidence_kind": p.environment.kind.value})
            if p.environment.kind is EvidenceKind.IMPORTED:
                src = fields(d.get("source"), ["name", "sha256"], ["description"], "source")
                text(src["name"], "source.name", 128)
                kit.evidence.artifact_refs([{"name": src["name"], "sha256": src["sha256"], "kind": "import_source"}])
                run.assignment_record["import_source"] = {"name": src["name"], "sha256": src["sha256"]}
            if run.status is RunStatus.READY:
                self._begin(exp, run, now, {"units": float(len(run.units)), "runs": 1.0, "seconds": 0.0, "cost": 0.0, "compute_seconds": 0.0})
            elif run.status is not RunStatus.RUNNING or run.dispatching:
                raise ExperimentationStateError("Run does not accept observations", context={"status": run.status.value})
            names = set(p.endpoints)
            binary = {n for n, e in p.endpoints.items() if e.type.value == "binary"}
            rows = []
            for k, item in enumerate(sequence(d["observations"], 1, exp.settings.protocol.max_units * 10, "observations")):
                o = fields(item, ["unit_id", "values"], ["arm", "index"], "observation")
                vals = o["values"]
                if not isinstance(vals, Mapping) or not vals or len(vals) > len(names) or set(vals) - names:
                    raise ExperimentationValidationError("Observation values must be a non-empty mapping over declared endpoints")
                clean = {}
                for n, v in vals.items():
                    if v is None:       # an explicit missing outcome is data about attrition, not an error
                        continue
                    clean[n] = float(number(v, -1e300, 1e300, f"values.{n}"))
                    if n in binary and clean[n] not in (0.0, 1.0):
                        raise ExperimentationValidationError("Binary endpoint values must be 0 or 1", context={"field": n})
                rows.append({"unit_id": identifier(o["unit_id"], "unit_id"), "arm": None if o.get("arm") is None else text(o["arm"], "arm", 96), "index": integer(o.get("index", len(run.rows) + k), 0, 10 ** 9, "index"), "values": clean})
            exp.add_rows(run, rows)
            out: dict[str, Any] = {"accepted_rows": len(rows), "run": run.view()}
            if d.get("final", True) is not False:
                usage = {"units": float(len({r["unit_id"] for r in run.rows})), "runs": 1.0, "seconds": 0.0}
                fin = self._finalize(exp, run, RunStatus.COMPLETED, "import_complete", usage, now, [{"code": "evidence_imported", "evidence_kind": p.environment.kind.value}], kit.evidence.artifact_refs(d.get("artifacts")))
                self._memory.save_observations(exp, run.run_id)
                out.update(run=run.view(), manifest=fin["manifest"], provenance=fin["provenance"])
            return out
        return self._mutating("submit_observations", d, act)

    # ------------------------------------------------------------------ cancellation
    def cancel(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Cooperative cancellation: running runner dispatches stop at the next batch; unstarted runs are cancelled immediately."""
        d = fields(request, ["experiment_id"], [*_COMMON, "reason"], "request")

        def act(exp: Experiment) -> dict[str, Any]:
            now = self._clock()
            exp.cancel_event.set()
            for run in exp.runs.values():
                if run.status in (RunStatus.CREATED, RunStatus.READY):
                    run.status, run.finished_at, run.stop_reason = RunStatus.CANCELLED, now, "cancelled"
                elif run.status is RunStatus.RUNNING and not run.dispatching:
                    self._finalize(exp, run, RunStatus.CANCELLED, "cancelled", {"units": float(len({r["unit_id"] for r in run.rows})), "runs": 1.0}, now, [{"code": "cancelled"}])
            if exp.status in (ExperimentStatus.PREREGISTERED, ExperimentStatus.READY):
                exp.transition(ExperimentStatus.CANCELLED, now, str(d.get("reason", "cancelled"))[:64])
            return {"cancelled": True, "experiment": exp.view()}
        return self._mutating("cancel", d, act)

    # ------------------------------------------------------------------ evidence assessment
    @staticmethod
    def _merge(validity: dict[str, Any], extra: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not extra:
            return validity
        findings = [*validity["findings"], *extra]
        worst = max((Severity(f["severity"]) for f in findings), key=lambda s: s.rank)
        return {"findings": findings, "max_severity": worst.value, "blocking": worst is Severity.CRITICAL, "compromised": worst.rank >= Severity.MAJOR.rank,
                "counts": {s.value: sum(1 for f in findings if f["severity"] == s.value) for s in Severity}}

    def _run_for_analysis(self, exp: Experiment, run_id: str) -> Run:
        run = exp.get_run(run_id)
        if not run.status.terminal and not (run.status is RunStatus.RUNNING and not run.dispatching):
            raise ExperimentationStateError("Run has not finished", context={"status": run.status.value})
        if not run.rows:
            raise ExperimentationStateError("Run has no observations")
        return run

    def _assess(self, exp: Experiment, run: Run) -> dict[str, Any]:
        """Verification, validity, causal assessment and statistical analysis of one run (pure with respect to experiment state)."""
        kit = self._kit(exp.settings)
        p = exp.protocol_by_digest(run.protocol_digest)
        assignments = {a["unit_id"]: a for a in run.assignments}
        analysis = p.canonical["analysis"]
        extra: list[dict[str, Any]] = []
        manifest = exp.manifests.get(run.run_id)
        problems = ["run has no manifest"] if manifest is None else kit.evidence.verify_run(manifest, run, p)
        cfg = {**p.canonical["assignment"], "seed": run.seed}
        try:
            kit.randomizer.verify(p.design, run.units, cfg, run.assignment_record)
        except EvidenceIntegrityError:
            problems.append("assignment does not reproduce from its seed, algorithm and unit set")
        if problems:
            extra.append(finding("evidence_integrity", Severity.CRITICAL, "Evidence integrity verification failed", problems=problems))
        if run.status is not RunStatus.COMPLETED and run.stop_reason not in ("stopping_rule", "import_complete"):
            extra.append(finding("run_incomplete", Severity.MAJOR, "The run did not complete as preregistered", status=run.status.value, stop_reason=run.stop_reason))
        leak = kit.validity.leakage({r.run_id: (r.data_role, set(r.unit_ids)) for r in exp.runs.values()})
        extra.extend(f for f in leak if run.run_id in (f["evidence"].get("run_a"), f["evidence"].get("run_b")))
        voided = any(a.get("post_outcome_amendment") and a.get("new_digest") == p.digest for a in exp.amendments)
        primary = p.hypothesis.estimand.endpoint
        validity = kit.validity.analyze(
            design=p.design.kind, arms=p.design.arms, ratio=p.design.ratio, endpoint=primary, endpoint_type=p.endpoints[primary].type.value, assignments=assignments,
            rows=run.rows, duplicate_policy=analysis["duplicate_unit_policy"], units=run.units, protocol_digest=p.digest,
            evidence_protocol_digest=None if manifest is None else manifest.get("protocol_digest"), post_outcome_amendment=voided,
            population=p.hypothesis.estimand.population, evidence_kind=run.evidence_kind, sequential=p.stopping["kind"] != "fixed_horizon")
        validity = self._merge(validity, extra)
        mode = AnalysisMode.EXPLORATORY if voided else p.mode
        try:
            report = kit.analyzer.analyze(protocol=p.canonical, hypothesis=p.hypothesis, endpoints=p.endpoints, design_spec=p.design, rows=run.rows, assignments=assignments,
                                          validity=validity, mode=mode, evidence_kind=run.evidence_kind)
        except UnsupportedDesignError as exc:
            report = {"mode": mode.value, "evidence_kind": run.evidence_kind, "design": p.design.kind, "decision": "unsupported", "reason": str(exc)[:200], "results": [],
                      "validity": {"max_severity": validity["max_severity"], "findings": validity["findings"], "counts": validity["counts"]}, "alpha": analysis["alpha"],
                      "confidence_level": analysis["confidence_level"], "hypothesis_type": p.hypothesis.kind.value, "estimand": p.hypothesis.estimand.to_dict(),
                      "not_accepting_null": "A non-significant result is never reported as acceptance of the null hypothesis."}
        counts: dict[str, int] = {}
        for a in run.assignments:
            if a.get("arm"):
                counts[a["arm"]] = counts.get(a["arm"], 0) + 1
        causal = kit.causal.assess(evidence_kind=EvidenceKind(run.evidence_kind), design=p.design.kind, causal=p.canonical.get("causal"), assignment_verified=not problems,
                                   arm_counts=counts if p.design.kind != "paired" else {a: len(run.units) for a in p.design.arms}, estimand_scope=p.hypothesis.estimand.scope)
        report["causal"] = causal
        return {"report": report, "validity": validity, "protocol": p, "manifest": manifest, "problems": problems, "mode": mode}

    @staticmethod
    def _estimand_digest(p: ParsedProtocol) -> str:
        ep = p.endpoints[p.hypothesis.estimand.endpoint]
        return digest({"estimand": p.hypothesis.estimand.to_dict(), "unit": ep.unit, "design": p.design.kind, "arms": list(p.design.arms), "method": p.canonical["analysis"]["method"]})

    def analyze(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Verify, assess validity and causal assumptions, analyse with the preregistered plan and produce the report."""
        d = fields(request, ["experiment_id", "run_id"], list(_COMMON), "request")

        def act(exp: Experiment) -> dict[str, Any]:
            kit, now = self._kit(exp.settings), self._clock()
            run = self._run_for_analysis(exp, d["run_id"])
            if run.status is RunStatus.RUNNING:
                raise ExperimentationStateError("Finalize the run before analysing it")
            a = self._assess(exp, run)
            report, p, manifest = a["report"], a["protocol"], a["manifest"]
            aid = new_id("an")
            primary = report.get("primary")
            rec = {"id": aid, "run_id": run.run_id, "protocol_digest": p.digest, "decision": report["decision"], "mode": report["mode"], "evidence_kind": run.evidence_kind,
                   "report_digest": digest(report), "effect": None if primary is None else primary["effect"], "standard_error": None if primary is None else primary["standard_error"],
                   "estimand_digest": self._estimand_digest(p), "unit_ids_digest": None if manifest is None else manifest["unit_ids_digest"], "at": now}
            markdown = kit.analyzer.markdown(report, f"Experiment report {exp.experiment_id}")
            rman = kit.evidence.report_manifest(experiment_id=exp.experiment_id, report=json_safe(report), protocol=p, run_manifests=[manifest] if manifest else [], now=now)
            prov = kit.evidence.record(rman, label=f"report {aid}", kind="report_manifest", parents=[manifest["manifest_digest"]] if manifest else [])
            exp.analyses.append(rec)
            exp.reports[aid] = {"report": json_safe(report), "report_manifest": rman}
            if len(exp.analyses) > exp.settings.sessions.history_limit:
                oldest = exp.analyses.pop(0)
                exp.reports.pop(oldest["id"], None)
            if exp.status is not ExperimentStatus.ANALYZED:
                exp.transition(ExperimentStatus.ANALYZED, now, "analyzed")
            exp.record("analyzed", now, analysis_id=aid, decision=report["decision"])
            stored = self._memory.record_evidence(exp.tenant_id, {"kind": "analysis", "experiment_id": exp.experiment_id, "analysis": rec, "report_manifest": rman,
                                                                   "decision": report["decision"], "validity": report["validity"]["counts"]})
            return {"analysis_id": aid, "decision": report["decision"], "report": json_safe(report), "markdown": markdown, "report_manifest": rman, "provenance": prov,
                    "evidence_record": stored, "integrity_problems": a["problems"]}
        return self._mutating("analyze", d, act)

    def check_validity(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Threats to validity for one run (SRM, attrition, pseudoreplication, leakage, drift, integrity), without analysing outcomes."""
        d = fields(request, ["experiment_id", "run_id"], list(_COMMON), "request")
        with self._experiment(d, mutate=False) as exp:
            run = self._run_for_analysis(exp, d["run_id"])
            a = self._assess(exp, run)
            return {"run_id": run.run_id, "validity": a["validity"], "integrity_problems": a["problems"], "summary": self._summary(exp)}

    def assess_causal(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Causal assumption checks; plus an optional non-compliance (ITT / per-protocol / CACE) analysis from supplied compliance data."""
        d = fields(request, ["experiment_id", "run_id"], [*_COMMON, "compliance"], "request")
        with self._experiment(d, mutate=False) as exp:
            run = self._run_for_analysis(exp, d["run_id"])
            a = self._assess(exp, run)
            out: dict[str, Any] = {"run_id": run.run_id, "causal": a["report"]["causal"], "summary": self._summary(exp)}
            if "compliance" in d:
                c = fields(d["compliance"], ["received"], ["confidence"], "compliance")
                p = a["protocol"]
                if p.design.kind != "two_arm":
                    raise UnsupportedDesignError("Compliance analysis is validated for two-arm designs only")
                primary = p.hypothesis.estimand.endpoint
                by_unit = {r["unit_id"]: r["values"].get(primary) for r in run.rows}
                assigned, received, outcome = [], [], []
                for asg in run.assignments:
                    uid = asg["unit_id"]
                    if by_unit.get(uid) is None or uid not in c["received"]:
                        continue
                    assigned.append(1.0 if asg["arm"] == p.design.arms[1] else 0.0)
                    received.append(1.0 if c["received"][uid] else 0.0)
                    outcome.append(float(by_unit[uid]))
                out["compliance_analysis"] = self._kit(exp.settings).causal.compliance_analysis(assigned, received, outcome, float(c.get("confidence", p.canonical["analysis"]["confidence_level"])))
            return json_safe(out)

    def evaluate_stopping(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Replay the preregistered sequential rule on the run's data so far (the only sanctioned interim look)."""
        d = fields(request, ["experiment_id", "run_id"], list(_COMMON), "request")
        with self._experiment(d, mutate=False) as exp:
            p, kit = exp.protocol, self._kit(exp.settings)
            run = exp.get_run(d["run_id"])
            if p.stopping["kind"] == "fixed_horizon":
                return {"applicable": False, "message": "The protocol is fixed-horizon: interim looks at outcomes are not part of it and no inference is reported before the run ends.", "summary": self._summary(exp)}
            primary = p.hypothesis.estimand.endpoint
            stream = kit.analyzer.sequential_stream(p.stopping, p.hypothesis.direction, [r for r in run.rows if primary in r["values"]], p.design.arms, primary, p.canonical["analysis"]["duplicate_unit_policy"])
            return json_safe({"applicable": True, "sequential": kit.sequential.evaluate(p.stopping, stream) if stream else {"decision": "continue", "n_used": 0}, "summary": self._summary(exp)})

    # ------------------------------------------------------------------ reproduction and replication
    def reproduce(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Re-derive a stored analysis from the sealed data and compare it with the preserved report (computational reproduction only)."""
        d = fields(request, ["experiment_id", "analysis_id"], list(_COMMON), "request")

        def act(exp: Experiment) -> dict[str, Any]:
            rec = next((a for a in exp.analyses if a["id"] == d["analysis_id"]), None)
            if rec is None:
                raise ExperimentationStateError("Unknown analysis")
            run = exp.get_run(rec["run_id"])
            fresh = self._assess(exp, run)
            try:
                result = self._kit(exp.settings).replication.reproduce(exp.reports[rec["id"]]["report"], json_safe(fresh["report"]))
            except EvidenceIntegrityError:
                if not fresh["problems"]:
                    raise
                # Corrupted evidence cannot be re-derived; that is a failed reproduction, reported with its cause, not an exception.
                result = {"kind": "reproduction", "reproduced": False, "differences": [], "max_abs_difference": None,
                          "interpretation": "The sealed evidence failed verification, so the original statistics could not be re-derived."}
            result["integrity_problems"] = fresh["problems"]
            result["reproduced"] = bool(result["reproduced"] and not fresh["problems"])
            exp.record("reproduction", self._clock(), analysis_id=rec["id"], reproduced=result["reproduced"])
            return result
        return self._mutating("reproduce", d, act)

    def compare_replication(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Compare an independent replication with the original analysis (requires independence to be established)."""
        d = fields(request, ["experiment_id", "original_analysis_id", "replication_analysis_id"], list(_COMMON), "request")

        def act(exp: Experiment) -> dict[str, Any]:
            kit = self._kit(exp.settings)
            recs = {a["id"]: a for a in exp.analyses}
            o, r = recs.get(d["original_analysis_id"]), recs.get(d["replication_analysis_id"])
            if o is None or r is None or o["id"] == r["id"]:
                raise ExperimentationStateError("Two distinct analyses of this experiment are required")
            if o["effect"] is None or r["effect"] is None:
                raise UnsupportedDesignError("Sequential or unsupported analyses have no fixed-horizon estimate to compare")
            ro, rr = exp.get_run(o["run_id"]), exp.get_run(r["run_id"])
            mo, mr = exp.manifests[ro.run_id], exp.manifests[rr.run_id]
            cls = kit.replication.classify({"protocol_digest": mo["protocol_digest"], "data_digest": mo["data_digest"], "unit_ids": ro.unit_ids, "seed": ro.seed},
                                           {"protocol_digest": mr["protocol_digest"], "data_digest": mr["data_digest"], "unit_ids": rr.unit_ids, "seed": rr.seed})
            if cls["kind"] != "independent_replication":
                return {"classification": cls, "comparison": None, "message": "Not an independent replication; no comparison made."}
            cmp = kit.replication.compare(
                {"id": o["id"], "effect": o["effect"], "standard_error": o["standard_error"], "estimand_digest": o["estimand_digest"], "decision": o["decision"]},
                {"id": r["id"], "effect": r["effect"], "standard_error": r["standard_error"], "estimand_digest": r["estimand_digest"], "decision": r["decision"], "independent": True},
                confidence_level=exp.protocol.canonical["analysis"]["confidence_level"])
            stored = self._memory.record_evidence(exp.tenant_id, {"kind": "replication_comparison", "experiment_id": exp.experiment_id, "original": o["id"], "replication": r["id"], "verdict": cmp["verdict"]})
            exp.record("replication_compared", self._clock(), verdict=cmp["verdict"])
            return {"classification": cls, "comparison": cmp, "evidence_record": stored}
        return self._mutating("compare_replication", d, act)

    def synthesize_evidence(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Pool comparable, independent analyses of this experiment (fixed effect; random effects only for k >= 3), with heterogeneity."""
        d = fields(request, ["experiment_id"], [*_COMMON, "analysis_ids"], "request")
        with self._experiment(d, mutate=False) as exp:
            wanted = set(d["analysis_ids"]) if "analysis_ids" in d else None
            studies = []
            for rec in exp.analyses:
                if (wanted is not None and rec["id"] not in wanted) or rec["effect"] is None or rec["decision"] in ("invalid", "unsupported"):
                    continue
                run = exp.get_run(rec["run_id"])
                studies.append({"id": rec["id"], "effect": rec["effect"], "standard_error": rec["standard_error"], "estimand_digest": rec["estimand_digest"], "unit_ids": list(run.unit_ids)})
            out = self._kit(exp.settings).replication.synthesize(studies, confidence_level=exp.protocol.canonical["analysis"]["confidence_level"])
            out["studies"] = [{"id": s["id"], "effect": s["effect"], "standard_error": s["standard_error"]} for s in studies]
            return json_safe({**out, "summary": self._summary(exp)})

    # ------------------------------------------------------------------ reports, status, hand-off
    def get_report(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = fields(request, ["experiment_id"], [*_COMMON, "analysis_id"], "request")
        with self._experiment(d, mutate=False) as exp:
            if not exp.analyses:
                raise ExperimentationStateError("No analysis exists yet")
            rec = next((a for a in exp.analyses if a["id"] == d["analysis_id"]), None) if "analysis_id" in d else exp.analyses[-1]
            if rec is None:
                raise ExperimentationStateError("Unknown analysis")
            kit = self._kit(exp.settings)
            stored = exp.reports[rec["id"]]
            manifests = [exp.manifests[rec["run_id"]]] if rec["run_id"] in exp.manifests else []
            return {"analysis": rec, "report": stored["report"], "markdown": kit.analyzer.markdown(stored["report"], f"Experiment report {exp.experiment_id}"), "report_manifest": stored["report_manifest"],
                    "reproduction_package": kit.evidence.reproduction_package(exp.experiment_id, exp.protocol_by_digest(rec["protocol_digest"]), manifests), "summary": self._summary(exp)}

    def get_status(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = fields(request, ["experiment_id"], list(_COMMON), "request")
        with self._experiment(d, mutate=False) as exp:
            return {"experiment": exp.view(), "protocol": exp.protocol.summary(), "history": list(exp.history)[-20:], "summary": self._summary(exp)}

    def list_experiments(self, request: Mapping[str, Any]) -> dict[str, Any]:
        d = fields(request, [], ["tenant_id"], "request")
        items = self._registry.list(self._tenant(d), self._clock())
        return {"experiments": [self._summary(e) for e in items], "count": len(items)}

    def delete_experiment(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Delete a finished experiment and its stored observations (evidence records expire by their own retention)."""
        d = fields(request, ["experiment_id"], list(_COMMON), "request")
        with self._experiment(d, mutate=False) as exp:
            if exp.active_runs() or exp.status is ExperimentStatus.RUNNING:
                raise ExperimentationStateError("A running experiment cannot be deleted; cancel it first")
            run_ids = tuple(exp.runs)
            tenant, eid = exp.tenant_id, exp.experiment_id
        self._memory.delete_session(tenant, eid, run_ids)
        self._registry.remove(tenant, eid)
        return {"deleted": True, "experiment_id": eid}

    def handoff(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Send an evidence *reference* (ids, digests, decision, caveats) to Knowledge/Learning/Reasoning/Evaluation. Never promotes anything."""
        d = fields(request, ["experiment_id", "analysis_id", "recipient"], list(_COMMON), "request")

        def act(exp: Experiment) -> dict[str, Any]:
            if self._communication is None:
                raise ExperimentationDependencyError("No communication runtime is bound (fail closed)")
            recipient = one_of(d["recipient"], _HANDOFF_RECIPIENTS, "recipient")
            rec = next((a for a in exp.analyses if a["id"] == d["analysis_id"]), None)
            if rec is None:
                raise ExperimentationStateError("Unknown analysis")
            report = exp.reports[rec["id"]]["report"]
            caveats = [f["message"] for f in report["validity"]["findings"] if f["severity"] in ("major", "critical")][:8]
            if rec["evidence_kind"] in ("simulated", "offline_replay"):
                caveats.append(f"evidence kind '{rec['evidence_kind']}' is not evidence of a real-world effect")
            payload = {"type": "experiment_evidence_reference", "experiment_id": exp.experiment_id, "analysis_id": rec["id"], "protocol_digest": rec["protocol_digest"],
                       "report_digest": rec["report_digest"], "decision": rec["decision"], "mode": rec["mode"], "evidence_kind": rec["evidence_kind"], "caveats": caveats,
                       "promotion": "none", "note": "reference only; the receiving agent owns any promotion, learning or belief update"}
            from src.communication.communication_manager import DeliveryError

            try:
                mid = self._communication.send(recipient, "experiment_evidence", payload, session_id=exp.experiment_id, correlation_id=exp.correlation_id,
                                               classification=exp.settings.memory.classification)
                result = {"status": "sent", "message_id": mid}
            except DeliveryError as exc:
                result = {"status": "unknown", "message_id": exc.message_id}
            except PermissionError:
                result = {"status": "denied"}
            exp.record("handoff", self._clock(), recipient=recipient, status=result["status"])
            return {"delivery": result, "payload_digest": digest(payload)}
        return self._mutating("handoff", d, act)

    def stats(self) -> dict[str, Any]:
        return {"config_revision": self._settings.revision, "persistence": self._memory.enabled, "approvals_bound": self._approvals is not None,
                "runners": sorted(self._runners), "provenance_bound": self._provenance is not None, "communication_bound": self._communication is not None}


__all__ = ["ApprovalPort", "ExperimentationEngine", "LocalCallableRunner", "RunnerAdapter"]

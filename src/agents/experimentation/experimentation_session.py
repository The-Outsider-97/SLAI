"""Experiment lifecycle, runs, budgets and recoverable session state (tenant-scoped, revisioned, idempotent).

An :class:`Experiment` owns immutable protocol revisions, approvals, runs, the budget ledger and a bounded history.
Mutations take the experiment's lock, check the caller's expected revision (optimistic concurrency), may replay an
idempotency key, and bump the revision.  Observations are private to the experiment and are persisted in separate
records (see ``experimentation_memory``); the session snapshot carries only counts and digests.

Budget accounting is *reserve then reconcile*: the planned units, wall-clock, cost and compute of a run are reserved
before dispatch (and the dispatch is refused if any hard limit would be exceeded); on completion the actual usage
replaces the reservation.  ``None`` in a budget means "not budgeted in this dimension", never "free" -- the
configured ceilings (``runs.*``) always apply.
"""
from __future__ import annotations

__version__ = "2.5.0"

import threading

from collections import OrderedDict, deque
from collections.abc import Mapping
from threading import RLock
from typing import Any

from .experimentation_protocol import ParsedProtocol, ProtocolManager
from .experimentation_types import Budget, ExperimentationSettings, ExperimentStatus, RunStatus, TRANSITIONS
from .utils.experimentation_errors import (
    ExperimentationBudgetError, ExperimentationStateError, ExperimentationValidationError, ReplayError,
)
from .utils.experimentation_helpers import check_revision, digest, identifier, json_safe, new_id

_ROWS_PER_UNIT_CAP = 10
_DIMENSIONS = ("units", "runs", "seconds", "cost", "compute_seconds")


class Run:
    def __init__(self, *, run_id: str, kind: str, protocol_digest: str, evidence_kind: str, seed: int, parent_run_id: str | None, units: list[dict[str, Any]],
                 assignments: list[dict[str, Any]], assignment_record: dict[str, Any], now: float) -> None:
        self.run_id, self.kind, self.protocol_digest, self.evidence_kind, self.seed = run_id, kind, protocol_digest, evidence_kind, seed
        self.parent_run_id = parent_run_id
        self.units, self.assignments, self.assignment_record = units, assignments, assignment_record
        self.status = RunStatus.CREATED
        self.rows: list[dict[str, Any]] = []
        self.created_at: float = now
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.reserved: dict[str, float] = {}
        self.usage: dict[str, float] = {}
        self.error: str | None = None
        self.data_digest: str | None = None
        self.manifest_id: str | None = None
        self.stop_reason: str | None = None
        self.data_role = "confirmatory"
        self.dispatching = False                 # a bound runner is currently executing this run (not persisted)

    @property
    def unit_ids(self) -> tuple[str, ...]:
        return tuple(sorted(u["unit_id"] for u in self.units))

    def seal(self) -> str:
        """Digest of the observations: rows are canonicalised by (unit, arm, index) so ordering of arrival cannot change it."""
        ordered = sorted(self.rows, key=lambda r: (r["unit_id"], str(r.get("arm")), r.get("index", 0)))
        self.data_digest = digest({"rows": [[r["unit_id"], r.get("arm"), r.get("index", 0), sorted((k, v) for k, v in r["values"].items())] for r in ordered]})
        return self.data_digest

    def view(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "kind": self.kind, "status": self.status.value, "protocol_digest": self.protocol_digest, "evidence_kind": self.evidence_kind,
                "parent_run_id": self.parent_run_id, "data_role": self.data_role, "n_units": len(self.units), "n_rows": len(self.rows), "seed": self.seed, "reserved": dict(self.reserved),
                "usage": dict(self.usage), "data_digest": self.data_digest, "manifest_id": self.manifest_id, "stop_reason": self.stop_reason, "error": self.error,
                "assignment_digest": self.assignment_record.get("assignment_digest"), "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at}


class Experiment:
    def __init__(self, *, experiment_id: str, tenant_id: str, protocol: ParsedProtocol, settings: ExperimentationSettings, now: float, lifetime: int,
                 correlation_id: str | None = None) -> None:
        self.lock = RLock()
        self.cancel_event = threading.Event()
        self.experiment_id, self.tenant_id = experiment_id, tenant_id
        self.settings = settings
        self.created_at, self.expires_at = now, now + lifetime
        self.correlation_id = correlation_id
        self.status = ExperimentStatus.PREREGISTERED
        self.revision = 0
        self.protocols: list[ParsedProtocol] = [protocol]
        self.amendments: list[dict[str, Any]] = []
        self.approvals: dict[str, dict[str, Any]] = {}      # protocol digest -> approval record
        self.runs: OrderedDict[str, Run] = OrderedDict()
        self.ledger: dict[str, float] = {k: 0.0 for k in _DIMENSIONS}       # consumed
        self.reservations: dict[str, dict[str, float]] = {}                  # run id -> reserved
        self.analyses: list[dict[str, Any]] = []
        self.reports: dict[str, dict[str, Any]] = {}       # analysis id -> structured report (no observations)
        self.manifests: dict[str, dict[str, Any]] = {}     # run id -> run manifest
        self.history: deque[dict[str, Any]] = deque(maxlen=settings.sessions.history_limit)
        self.idempotency: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
        self.outcomes_seen = False
        self.record("preregistered", now, protocol_digest=protocol.digest)

    # ------------------------------------------------------------------ protocol
    @property
    def protocol(self) -> ParsedProtocol:
        return self.protocols[-1]

    def add_revision(self, protocol: ParsedProtocol, amendment: Mapping[str, Any], now: float) -> None:
        self.protocols.append(protocol)
        self.amendments.append(dict(amendment))
        self.record("amended", now, revision=len(self.protocols), protocol_digest=protocol.digest, post_outcome=bool(amendment.get("post_outcome_amendment")))

    def protocol_by_digest(self, protocol_digest: str) -> ParsedProtocol:
        for p in self.protocols:
            if p.digest == protocol_digest:
                return p
        raise ExperimentationStateError("Unknown protocol digest for this experiment")

    # ------------------------------------------------------------------ lifecycle
    def expire_if_due(self, now: float) -> None:
        if now >= self.expires_at and self.status not in (ExperimentStatus.ARCHIVED, ExperimentStatus.CANCELLED):
            self.cancel_event.set()
            for run in self.runs.values():
                if not run.status.terminal:
                    run.status, run.finished_at, run.stop_reason = RunStatus.CANCELLED, now, "experiment_expired"
                    self._release(run.run_id)
            self.status = ExperimentStatus.ARCHIVED
            self.record("expired", now)

    def require_active(self, now: float) -> None:
        self.expire_if_due(now)
        if self.status in (ExperimentStatus.ARCHIVED, ExperimentStatus.CANCELLED):
            raise ExperimentationStateError("Experiment is closed", context={"status": self.status.value})

    def transition(self, target: ExperimentStatus, now: float, reason: str = "") -> None:
        if target not in TRANSITIONS[self.status]:
            raise ExperimentationStateError("Illegal state transition", context={"from": self.status.value, "to": target.value})
        previous, self.status = self.status, target
        self.record("transition", now, previous=previous.value, status=target.value, reason=reason[:64])

    def bump(self) -> int:
        self.revision += 1
        return self.revision

    def record(self, event: str, now: float, **info: Any) -> None:
        self.history.append({"seq": self.revision, "event": event, "at": now, **info})

    def check_revision(self, expected: Any) -> None:
        check_revision(expected, self.revision, "experiment_revision")

    # ------------------------------------------------------------------ idempotency
    def replayed(self, key: str | None, request_digest: str) -> dict[str, Any] | None:
        if key is None or key not in self.idempotency:
            return None
        stored, result = self.idempotency[key]
        if stored != request_digest:
            raise ReplayError("Idempotency key was already used for a different request")
        return result

    def remember(self, key: str | None, request_digest: str, result: dict[str, Any]) -> None:
        if key is None:
            return
        self.idempotency[key] = (request_digest, result)
        while len(self.idempotency) > self.settings.sessions.idempotency_window:
            self.idempotency.popitem(last=False)

    # ------------------------------------------------------------------ runs
    def effective_budget(self) -> dict[str, float]:
        """Hard ceilings: the stricter of the protocol budget and the configured limits (``None`` never means unlimited)."""
        b: Budget = self.protocol.budget
        r, p = self.settings.runs, self.settings.protocol
        cap = {"units": float(p.max_units), "runs": float(r.max_runs), "seconds": float(r.run_timeout_seconds) * float(r.max_runs),
               "cost": float(r.max_cost), "compute_seconds": float(r.max_compute_seconds)}
        for dim, value in (("units", b.max_units), ("runs", b.max_runs), ("seconds", b.max_seconds), ("cost", b.max_cost), ("compute_seconds", b.max_compute_seconds)):
            if value is not None:
                cap[dim] = min(cap[dim], float(value))
        return cap

    def committed(self) -> dict[str, float]:
        out = dict(self.ledger)
        for res in self.reservations.values():
            for k, v in res.items():
                out[k] = out.get(k, 0.0) + v
        return out

    def reserve(self, run_id: str, want: Mapping[str, float]) -> dict[str, float]:
        cap, held = self.effective_budget(), self.committed()
        for dim, amount in want.items():
            if dim not in cap or amount < 0:
                raise ExperimentationValidationError("Unknown or negative budget dimension", context={"dimension": str(dim)[:32]})
            if held.get(dim, 0.0) + amount > cap[dim] + 1e-12:
                raise ExperimentationBudgetError("Budget would be exceeded", context={"dimension": dim, "limit": cap[dim]})
        self.reservations[run_id] = {k: float(v) for k, v in want.items()}
        self.runs[run_id].reserved = dict(self.reservations[run_id])
        return self.reservations[run_id]

    def _release(self, run_id: str) -> None:
        self.reservations.pop(run_id, None)

    def reconcile(self, run_id: str, actual: Mapping[str, float]) -> None:
        """Replace the reservation with measured usage (never below zero). Overruns are recorded and raise afterwards."""
        self._release(run_id)
        run = self.runs[run_id]
        run.usage = {k: float(v) for k, v in actual.items()}
        for k, v in run.usage.items():
            self.ledger[k] = self.ledger.get(k, 0.0) + max(0.0, v)
        cap = self.effective_budget()
        over = [k for k in _DIMENSIONS if self.ledger.get(k, 0.0) > cap[k] + 1e-9]
        if over:
            raise ExperimentationBudgetError("Budget exceeded by measured usage", context={"dimensions": ",".join(over)})

    def add_run(self, run: Run, now: float) -> None:
        cap = min(self.settings.runs.max_runs, int(self.effective_budget()["runs"]))
        if len(self.runs) >= cap:
            raise ExperimentationBudgetError("Run limit reached", context={"max_runs": cap})
        self.runs[run.run_id] = run
        self.record("run_created", now, run_id=run.run_id, kind=run.kind)

    def active_runs(self) -> list[Run]:
        return [r for r in self.runs.values() if r.status is RunStatus.RUNNING]

    def get_run(self, run_id: str) -> Run:
        try:
            return self.runs[identifier(run_id, "run_id")]
        except KeyError as exc:
            raise ExperimentationStateError("Unknown run for this experiment") from exc

    def add_rows(self, run: Run, rows: list[dict[str, Any]]) -> None:
        if len(run.rows) + len(rows) > max(1, len(run.units)) * _ROWS_PER_UNIT_CAP:
            raise ExperimentationBudgetError("Too many observation rows for this run")
        run.rows.extend(rows)
        self.outcomes_seen = True

    # ------------------------------------------------------------------ views and persistence
    def view(self) -> dict[str, Any]:
        return json_safe({
            "experiment_id": self.experiment_id, "status": self.status.value, "revision": self.revision, "protocol_digest": self.protocol.digest,
            "protocol_revision": len(self.protocols), "mode": self.protocol.mode.value, "approved": self.protocol.digest in self.approvals,
            "runs": [r.view() for r in self.runs.values()], "budget": {"limit": self.effective_budget(), "consumed": dict(self.ledger), "reserved_total": {
                k: sum(r.get(k, 0.0) for r in self.reservations.values()) for k in _DIMENSIONS}},
            "analyses": [{"id": a["id"], "run_id": a["run_id"], "decision": a["decision"], "protocol_digest": a["protocol_digest"]} for a in self.analyses],
            "amendments": list(self.amendments), "expires_at": self.expires_at, "config_revision": self.settings.revision, "outcomes_seen": self.outcomes_seen,
        })

    def snapshot(self) -> dict[str, Any]:
        """Session metadata only: no observations (stored separately) and no secrets."""
        return json_safe({
            "schema": "slai.experimentation.session.v1", "experiment_id": self.experiment_id, "tenant_id": self.tenant_id, "status": self.status.value,
            "revision": self.revision, "created_at": self.created_at, "expires_at": self.expires_at, "correlation_id": self.correlation_id,
            "settings_revision": self.settings.revision, "protocols": [p.canonical for p in self.protocols], "amendments": self.amendments,
            "approvals": self.approvals, "ledger": self.ledger, "outcomes_seen": self.outcomes_seen, "analyses": self.analyses, "reports": self.reports, "manifests": self.manifests,
            "runs": [{**r.view(), "units": r.units, "assignments": r.assignments, "assignment_record": r.assignment_record} for r in self.runs.values()],
            "history": list(self.history), "idempotency": {k: [d, res] for k, (d, res) in self.idempotency.items()},
        })

    @classmethod
    def restore(cls, raw: Mapping[str, Any], settings: ExperimentationSettings, manager: ProtocolManager, now: float) -> "Experiment":
        if not isinstance(raw, Mapping) or raw.get("schema") != "slai.experimentation.session.v1":
            raise ExperimentationValidationError("Unrecognised session snapshot")
        if raw.get("settings_revision") != settings.revision:
            raise ExperimentationStateError("Session was created under a different configuration revision and cannot be resumed")
        protocols = [manager.parse(p) for p in raw["protocols"]]
        if not protocols:
            raise ExperimentationValidationError("Snapshot has no protocol")
        exp = cls(experiment_id=identifier(raw["experiment_id"], "experiment_id"), tenant_id=identifier(raw["tenant_id"], "tenant_id"), protocol=protocols[0], settings=settings,
                  now=float(raw["created_at"]), lifetime=int(float(raw["expires_at"]) - float(raw["created_at"])), correlation_id=raw.get("correlation_id"))
        exp.protocols = protocols
        exp.amendments = list(raw.get("amendments", []))
        exp.approvals = dict(raw.get("approvals", {}))
        exp.status, exp.revision = ExperimentStatus(raw["status"]), int(raw["revision"])
        exp.ledger = {k: float(raw["ledger"].get(k, 0.0)) for k in _DIMENSIONS}
        exp.outcomes_seen = bool(raw.get("outcomes_seen"))
        exp.analyses = list(raw.get("analyses", []))
        exp.reports = dict(raw.get("reports", {}))
        exp.manifests = dict(raw.get("manifests", {}))
        exp.history.clear()
        exp.history.extend(raw.get("history", []))
        for k, (d, res) in raw.get("idempotency", {}).items():
            exp.idempotency[k] = (d, res)
        for item in raw.get("runs", []):
            run = Run(run_id=item["run_id"], kind=item["kind"], protocol_digest=item["protocol_digest"], evidence_kind=item["evidence_kind"], seed=int(item["seed"]),
                      parent_run_id=item.get("parent_run_id"), units=list(item["units"]), assignments=list(item["assignments"]), assignment_record=dict(item["assignment_record"]), now=item["created_at"])
            run.status = RunStatus(item["status"])
            run.data_role = item.get("data_role", "confirmatory")
            if run.status is RunStatus.RUNNING:       # a crash left it running: it cannot be resumed, only inspected
                run.status, run.error, run.stop_reason = RunStatus.FAILED, "interrupted_by_restart", "interrupted_by_restart"
            run.started_at, run.finished_at = item.get("started_at"), item.get("finished_at")
            run.usage, run.data_digest, run.manifest_id, run.stop_reason = dict(item.get("usage", {})), item.get("data_digest"), item.get("manifest_id"), item.get("stop_reason") or run.stop_reason
            exp.runs[run.run_id] = run
        return exp

    def restore_rows(self, run_id: str, rows: list[dict[str, Any]]) -> None:
        run = self.get_run(run_id)
        run.rows = list(rows)
        if run.data_digest is not None and run.seal() != run.data_digest:
            run.rows = []
            raise ExperimentationValidationError("Stored observations do not match the sealed data digest")

    @property
    def fingerprint(self) -> str:
        return digest({"experiment": self.experiment_id, "revision": self.revision, "protocol": self.protocol.digest})


class ExperimentRegistry:
    """Bounded tenant-scoped container of live experiments."""

    def __init__(self, settings: ExperimentationSettings) -> None:
        self._s = settings
        self._lock = RLock()
        self._items: dict[tuple[str, str], Experiment] = {}

    def create(self, tenant_id: str, protocol: ParsedProtocol, now: float, correlation_id: str | None = None, experiment_id: str | None = None) -> Experiment:
        tenant = identifier(tenant_id, "tenant_id")
        with self._lock:
            self._sweep(now)
            sess = self._s.sessions
            if len(self._items) >= sess.max_active:
                raise ExperimentationBudgetError("Too many active experiments")
            if sum(1 for (t, _e) in self._items if t == tenant) >= sess.max_tenant_active:
                raise ExperimentationBudgetError("Too many active experiments for this tenant")
            eid = experiment_id or new_id("exp")
            if (tenant, eid) in self._items:
                raise ExperimentationStateError("Experiment identifier already exists")
            exp = Experiment(experiment_id=eid, tenant_id=tenant, protocol=protocol, settings=self._s, now=now, lifetime=sess.max_lifetime_seconds, correlation_id=correlation_id)
            self._items[(tenant, eid)] = exp
            return exp

    def adopt(self, exp: Experiment) -> None:
        with self._lock:
            self._items[(exp.tenant_id, exp.experiment_id)] = exp

    def get(self, tenant_id: str, experiment_id: str, now: float) -> Experiment | None:
        with self._lock:
            exp = self._items.get((identifier(tenant_id, "tenant_id"), identifier(experiment_id, "experiment_id")))
        if exp is not None:
            with exp.lock:
                exp.expire_if_due(now)
        return exp

    def list(self, tenant_id: str, now: float) -> list[Experiment]:
        tenant = identifier(tenant_id, "tenant_id")
        with self._lock:
            self._sweep(now)
            return [e for (t, _id), e in self._items.items() if t == tenant]

    def remove(self, tenant_id: str, experiment_id: str) -> None:
        with self._lock:
            self._items.pop((tenant_id, experiment_id), None)

    def _sweep(self, now: float) -> None:
        for key, exp in list(self._items.items()):
            if exp.status is ExperimentStatus.ARCHIVED and now >= exp.expires_at + 3600:
                self._items.pop(key, None)


__all__ = ["Experiment", "ExperimentRegistry", "Run"]

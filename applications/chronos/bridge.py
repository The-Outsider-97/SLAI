"""Chronos's connection to the real SLAI agents (``src/agents``), built through SLAI's own ``AgentFactory`` and the shared ``applications.tools.agents.AgentHub``.

Every call into an agent is *guarded*: time-boxed, one at a time per agent (the real agents are not promised to be re-entrant) and behind a circuit breaker that
opens after repeated failures and closes again after a cool-down. While an agent is bypassed the decision uses the documented plain-Python fallback for that
stage and *reports it as such*: a stage is only ever called ``real`` when the real agent answered.

What each agent is used for
    planning       the HTN decomposition of a style (``plan_style``) into steps whose preconditions are facts about the position; a style with no feasible
                   decomposition is masked out of the learner's choices
    collaborative  a second opinion on the risk to the Strategos (``assess_risk``), bounded by a domain floor so the agent can veto a plan but never force one
    evaluation     a periodic health forecast (``predict``), in the background; and the *independent re-check* of the game's own claims (``independent_comparison``)
    prediction     a shadow forecast of the points margin two turns ahead, reconciled with what happened; advisory, it never steers a decision (see ``forecast``)
    observability  batches of decision latencies, throughput and events, in the background
The knowledge agent's governed repository is used by ``knowledge.TacticStore``; the learner by ``learner.ChronosLearner``.
"""
from __future__ import annotations

import threading
import time
import traceback
from datetime import datetime, timezone
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Callable

from ..tools.agents import AgentHub, AgentSpec
from .forecast import STEPS, Scoreboard, persistence
from .heur import STYLES

SPECS = (
    AgentSpec("planning", "Planning Agent", "planning_agent", "PlanningAgent", "Decomposes each style of play into steps and rules out styles with no feasible plan"),
    AgentSpec("collaborative", "Collaborative Agent", "collaborative_agent", "CollaborativeAgent", "Second opinion on the risk to the Strategos"),
    AgentSpec("evaluation", "Evaluation Agent", "evaluation_agent", "EvaluationAgent", "Periodic health forecast of the decision pipeline"),
    AgentSpec("observability", "Observability Agent", "observability_agent", "ObservabilityAgent", "Latency, throughput and event telemetry of the decisions"),
    AgentSpec("prediction", "Prediction Agent", "prediction_agent", "PredictionAgent", "Shadow forecast of the points margin, reconciled with what happened"),
)
STAGES = tuple(s.key for s in SPECS)
HUB = AgentHub(SPECS)                              # the shared hub (``--check`` probes it); a bridge built without one uses it
PENDING_MAX = 256                                     # telemetry waiting for the observability agent: never more than this, whatever the agent does
HEALTH_WINDOW = 60                                    # decisions the health forecast looks at
FLUSH_AT = 20                                         # a batch goes out when this many records are waiting
MARGIN_TARGET = "chronos.margin"                      # the Prediction Agent's target id for the points margin
MARGIN_LAG_STEPS = 3                                  # the agent refuses data older than a few steps and outcomes in the future: the series ends this many steps before "now",
MARGIN_STEP_SECONDS = 60.0                            # so both forecast times are already in the past and can be reconciled at once (the clock is only a carrier of order)
RECHECK_EVERY = 100                                   # reconciled forecast cases between independent re-checks of the forecasts
RISK_FLOOR = 0.55                                    # a plan is never vetoed below this chance of losing the Strategos, whatever the agent's adaptive threshold says

# HTN: style -> (step, fact it needs or None). A style is feasible when its steps' facts all hold.
HTN: dict[str, tuple[tuple[str, str | None], ...]] = {
    "core_rush": (("advance", None), ("occupy", "core_not_sealed")),
    "core_hold": (("hold", "own_on_core"),),
    "hunt": (("approach", "foe_strategos_alive"), ("strike", "foe_strategos_near")),
    "guard": (("shield", "own_strategos_alive"),),
    "contest": (("approach", "foe_on_core"), ("land", "foe_on_core")),
    "trade": (("pick", "foe_in_reach"),),
    "probe": (("feint", None),),
}


def facts_of(sit: dict[str, Any], extra: dict[str, bool]) -> dict[str, bool]:
    return {"core_not_sealed": sit["foe_core"] < 7, "own_on_core": sit["own_core"] > 0, "foe_strategos_alive": bool(sit["foe_strategos"]), "own_strategos_alive": bool(sit["own_strategos"]),
            "foe_on_core": sit["foe_core"] > 0, **extra}


class Stage:
    """One agent's state, counters and circuit breaker."""

    def __init__(self, key: str) -> None:
        self.key = key
        self.state = "pending"                      # pending -> ready | unavailable | disabled
        self.error: str | None = None
        self.cls = ""
        self.load_ms = 0.0
        self.calls = self.ok = self.failures = self.timeouts = self.skipped = self.consecutive = 0
        self.cooldown, self.open_until = 15.0, 0.0
        self.last_error: str | None = None
        self.last_trace: str | None = None
        self.lat: deque[float] = deque(maxlen=200)
        self.run_lock = threading.Lock()

    def breaker_open(self) -> bool:
        return time.monotonic() < self.open_until

    def view(self) -> dict[str, Any]:
        lat = sorted(self.lat)
        q = lambda p: round(lat[min(len(lat) - 1, int(p * len(lat)))], 2) if lat else 0.0      # noqa: E731
        return {"state": self.state, "class": self.cls, "loadMs": round(self.load_ms), "error": self.error, "calls": self.calls, "ok": self.ok, "failures": self.failures,
                "timeouts": self.timeouts, "skipped": self.skipped, "breakerOpen": self.breaker_open(), "lastError": self.last_error,
                "ladder": {"initialized": self.state == "ready", "healthy": self.state == "ready" and not self.breaker_open() and self.consecutive == 0,
                           "called": self.calls > 0, "executed": self.ok > 0}, "latencyMs": {"p50": q(0.5), "p95": q(0.95), "max": round(lat[-1], 2) if lat else 0.0}}


class StageUnavailable(RuntimeError):
    pass


class StageBusy(RuntimeError):
    pass


class StageTimeout(TimeoutError):
    pass


class SlaiBridge:
    TRIP_AFTER = 3
    MAX_COOLDOWN = 240.0

    def __init__(self, hub: AgentHub | None = None, enabled: tuple[str, ...] = STAGES, log: Callable[[str], None] | None = None) -> None:
        self.hub = hub or HUB
        self.enabled = tuple(enabled)
        self.log = log or (lambda msg: None)
        self.stages = {k: Stage(k) for k in STAGES}
        for k, st in self.stages.items():
            if k not in self.enabled:
                st.state = "disabled"
        for spec in SPECS:
            self.hub.register_factory(spec.key, self._factory(spec.key))
        self.executor = ThreadPoolExecutor(max_workers=6, thread_name_prefix="chronos-slai")
        self.dropped_background = 0
        self.registered: dict[str, Any] = {}
        self.pending: deque[dict[str, Any]] = deque()                 # transport only: bounded by PENDING_MAX, overflow is counted in ``telemetry_dropped``
        self.health: deque[bool] = deque(maxlen=HEALTH_WINDOW)        # one flag per decision (degraded or not), independent of whether telemetry was delivered
        self.telemetry_dropped = 0
        self.sent = 0
        self.last_forecast: dict[str, Any] = {}
        self.last_report: dict[str, Any] = {}
        self.verdicts = self.vetoes = self.decompositions = self.masked_total = 0
        self.scoreboard = Scoreboard()
        self.checks: dict[str, dict[str, Any]] = {}                    # profile -> the Evaluation Agent's last independent verdict (or why there is none)
        self._checked_at = 0
        self._outcomes = 0
        self.last_health: dict[str, Any] | None = None                 # the Prediction Agent's own report on its margin forecasts, refreshed every few outcomes
        self._decisions = 0

    def _factory(self, key: str) -> Callable[[Any], Any]:
        def build(module: Any) -> Any:
            from src.agents.agent_factory import AgentFactory                                    # type: ignore  (imported here: a broken factory is the agent's reason)
            return AgentFactory().create(key, shared_memory=self.hub.shared_memory())
        return build

    # ------------------------------------------------------------------------------------------------------------------ loading
    def start(self) -> "SlaiBridge":
        """Load every enabled agent now (each isolated): a failure is that agent's ``error``, never the application's."""
        for key in STAGES:
            st = self.stages[key]
            if st.state == "disabled":
                continue
            t0 = time.perf_counter()
            agent = self.hub.load(key)
            st.load_ms = (time.perf_counter() - t0) * 1000.0
            if agent is None:
                st.state, st.error = "unavailable", self.hub.reason(key)
                self.log(f"  FAIL {key:<13} {st.error}")
            else:
                st.state, st.cls = "ready", type(agent).__name__
                self.log(f"  ok   {key:<13} {st.cls} ({st.load_ms / 1000:.1f}s)")
                if key == "collaborative":
                    rc = getattr(agent, "runtime_config", None)               # GangUP's lesson: coordination must not delegate to other agents; we only ask for risk opinions
                    if rc is not None and getattr(rc, "delegate_during_coordination", False):
                        try:
                            object.__setattr__(rc, "delegate_during_coordination", False)
                        except Exception:                                      # noqa: BLE001
                            pass
        return self

    def inject(self, key: str, agent: Any) -> None:
        """Install an already-built agent (tests, or an embedding application that owns its own factory)."""
        st = self.stages[key]
        st.state, st.cls, st.error = "ready", type(agent).__name__, None
        self.hub._agents[key] = agent                                         # noqa: SLF001 - the hub has no public setter; this is the one seam for tests

    def usable(self, key: str) -> bool:
        st = self.stages[key]
        return st.state == "ready" and not st.breaker_open()

    # ------------------------------------------------------------------------------------------------------------------ guarded calls
    def _trip(self, st: Stage) -> None:
        st.consecutive += 1
        if st.consecutive >= self.TRIP_AFTER:
            st.open_until = time.monotonic() + st.cooldown
            st.cooldown = min(self.MAX_COOLDOWN, st.cooldown * 2)
            st.consecutive = 0

    def call(self, key: str, fn: Callable[[Any], Any], budget_s: float | None = None) -> Any:
        st = self.stages[key]
        if st.state != "ready":
            raise StageUnavailable(f"{key}: {st.state}")
        if st.breaker_open():
            raise StageUnavailable(f"{key}: circuit open")
        if not st.run_lock.acquire(blocking=False):
            st.skipped += 1
            raise StageBusy(f"{key}: busy (a previous call is still running)")
        t0 = time.perf_counter()
        st.calls += 1
        agent = self.hub.load(key)
        try:
            fut: Future[Any] = self.executor.submit(self._run, st, fn, agent)
        except Exception:                                                       # pragma: no cover - executor shut down
            st.run_lock.release()
            raise
        try:
            out = fut.result(timeout=budget_s)
        except FutureTimeout:
            st.timeouts += 1
            st.last_error = f"timeout after {int((budget_s or 0) * 1000)} ms"
            self._trip(st)
            raise StageTimeout(f"{key}: {st.last_error}") from None
        except Exception as exc:                                               # noqa: BLE001
            st.failures += 1
            st.last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            st.last_trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-2000:]
            self._trip(st)
            raise
        st.consecutive, st.ok, st.cooldown = 0, st.ok + 1, max(15.0, st.cooldown / 2)
        st.lat.append((time.perf_counter() - t0) * 1000.0)
        return out

    @staticmethod
    def _run(st: Stage, fn: Callable[[Any], Any], agent: Any) -> Any:
        try:
            return fn(agent)
        finally:
            st.run_lock.release()

    def background(self, key: str, fn: Callable[[Any], Any]) -> bool:
        """Fire and forget (telemetry, forecasts): never delays a decision and never queues behind a running call."""
        st = self.stages[key]
        if st.state != "ready" or st.breaker_open() or not st.run_lock.acquire(blocking=False):
            self.dropped_background += 1
            return False
        st.calls += 1
        agent = self.hub.load(key)

        def job() -> None:
            t0 = time.perf_counter()
            try:
                fn(agent)
                st.consecutive, st.ok = 0, st.ok + 1
                st.lat.append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:                                           # noqa: BLE001
                st.failures += 1
                st.last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                self._trip(st)
            finally:
                st.run_lock.release()

        try:
            self.executor.submit(job)
        except Exception:                                                       # pragma: no cover
            st.run_lock.release()
            return False
        return True

    # ------------------------------------------------------------------------------------------------------------------ planning (HTN)
    def _register(self, planner: Any) -> None:
        if self.registered:
            return
        from src.agents.planning.planning_types import Task, TaskType            # type: ignore

        for style, steps in HTN.items():
            prims = []
            for step, fact in steps:
                pre = [(lambda s, f=fact: bool(s.get(f)))] if fact else [(lambda s: True)]
                t = Task(f"ch_{style}_{step}", TaskType.PRIMITIVE, preconditions=pre, effects=[], duration=1.0)
                t.id = f"ch_{style}_{step}"
                prims.append(t)
            abstract = Task(f"ch_achieve_{style}", TaskType.ABSTRACT, methods=[prims], duration=2.0)
            abstract.id = f"ch_achieve_{style}"
            planner.register_task(abstract)
            self.registered[style] = abstract

    def _decompose(self, facts: dict[str, bool]) -> Callable[[Any], dict[str, list[str] | None]]:
        def job(planner: Any) -> dict[str, list[str] | None]:
            self._register(planner)
            planner.world_state = dict(facts)                                     # the planner memoises on its own world state: keep it equal to the facts
            out: dict[str, list[str] | None] = {}
            for style, task in self.registered.items():
                plan = planner.decompose_task(task, dict(facts))
                out[style] = [t.name.replace(f"ch_{style}_", "") for t in plan] if plan else None
            return out
        return job

    @staticmethod
    def lite_decompose(facts: dict[str, bool]) -> dict[str, list[str] | None]:
        out: dict[str, list[str] | None] = {}
        for style, steps in HTN.items():
            out[style] = [s for s, _ in steps] if all(f is None or facts.get(f) for _, f in steps) else None
        return out

    def feasible_styles(self, facts: dict[str, bool], budget_s: float) -> tuple[dict[str, list[str] | None], str]:
        """(style -> steps or None, how it was decided: ``real`` or ``lite (reason)``)."""
        try:
            res = self.call("planning", self._decompose(facts), budget_s)
            if not isinstance(res, dict) or not any(res.values()):
                raise ValueError("the HTN produced no feasible style")
            self.decompositions += 1
            return res, "real"
        except Exception as exc:                                                 # noqa: BLE001
            return self.lite_decompose(facts), f"lite ({type(exc).__name__}: {str(exc)[:80]})"

    # ------------------------------------------------------------------------------------------------------------------ risk second opinion
    def risk_opinion(self, risk: float, context: dict[str, Any], budget_s: float) -> tuple[str, str]:
        """(``proceed`` | ``veto``, how it was decided). The agent can veto; it can only do so when the domain risk is at least ``RISK_FLOOR``."""
        if risk < RISK_FLOOR:
            return "proceed", "below the domain floor"
        try:
            def assess(agent: Any) -> str:
                a = agent.assess_risk(float(risk), task_type="strategos_safety", source_agent="chronos", context=context)
                return str(getattr(a, "recommended_action", "proceed"))
            rec = self.call("collaborative", assess, budget_s)
            self.verdicts += 1
            if rec in ("human_review", "halt_and_escalate"):
                self.vetoes += 1
                return "veto", f"real ({rec})"
            return "proceed", f"real ({rec})"
        except Exception as exc:                                                 # noqa: BLE001
            return ("veto" if risk >= 0.75 else "proceed"), f"lite ({type(exc).__name__}: {str(exc)[:60]})"

    # ------------------------------------------------------------------------------------------------------------------ prediction (shadow)
    def forecast_margin(self, history: list[float]) -> dict[str, Any]:
        """Forecast the next ``STEPS`` values of a margin series. ``{"status", "model", "forecastId", "steps": [{step, point, time?, interval?}], "how"}``.

        The real agent when it answers with a forecast; the persistence baseline otherwise (status ``baseline``), and ``how`` says which and why."""
        base = {"status": "baseline", "model": "persistence", "forecastId": None, "steps": persistence(history)}
        if len(history) < 2:
            return {**base, "how": "baseline (too few turns)"}
        try:
            def predict(agent: Any) -> Any:
                last = time.time() - MARGIN_LAG_STEPS * MARGIN_STEP_SECONDS
                observations = [{"observed_at": last - (len(history) - 1 - i) * MARGIN_STEP_SECONDS, "value": float(v)} for i, v in enumerate(history)]
                return agent.predict(target={"target_id": MARGIN_TARGET, "type": "continuous", "unit": "points"}, horizon={"steps": STEPS, "step_seconds": MARGIN_STEP_SECONDS},
                                     data={"observations": observations}, model={"id": "auto"})
            out = self.call("prediction", predict, 1.0)
            data = out.get("data") if isinstance(out, dict) else None
            if not isinstance(data, dict):
                raise ValueError("no forecast in the answer")
            status, model = str(data.get("status")), str((data.get("model") or {}).get("model_id"))
            self.scoreboard.count(status, model)
            steps = []
            for f in data.get("forecasts") or []:
                point = float(f["point"])
                interval = None
                if isinstance(f.get("interval"), (list, tuple)) and len(f["interval"]) == 2:
                    interval = [float(f["interval"][0]), float(f["interval"][1])]
                elif f.get("lower") is not None and f.get("upper") is not None:
                    interval = [float(f["lower"]), float(f["upper"])]
                steps.append({"step": int(f["step"]), "point": point, "time": f.get("time"), "interval": interval})
            if status not in ("issued", "limited") or len(steps) != STEPS:
                reason = (data.get("abstention") or {}).get("reason", status)
                return {**base, "how": f"baseline (the agent abstained: {reason})"}
            return {"status": status, "model": model, "forecastId": data.get("forecast_id"), "steps": steps, "how": f"real ({status}, model {model})"}
        except Exception as exc:                                                 # noqa: BLE001
            self.scoreboard.count("baseline", None)
            return {**base, "how": f"baseline ({type(exc).__name__}: {str(exc)[:80]})"}

    def report_outcome(self, case: dict[str, Any]) -> None:
        """Tell the Prediction Agent what the margin turned out to be (best effort: the scoreboard does not depend on it)."""
        if not case.get("real") or not case.get("forecastId") or not self.usable("prediction"):
            return
        try:
            self.call("prediction", lambda agent: agent.submit_outcome(forecast_id=case["forecastId"], target_id=MARGIN_TARGET, step=int(case["step"]), observed_at=case["time"],
                                                                       value=float(case["reference"])), 1.0)
            self._outcomes += 1
            if self._outcomes % 10 == 1:
                self.refresh_health()
        except Exception:                                                        # noqa: BLE001 - already counted by the stage
            pass

    def refresh_health(self) -> None:
        if not self.usable("prediction"):
            return
        try:
            out = self.call("prediction", lambda agent: agent.get_predictive_health(target_id=MARGIN_TARGET), 1.0)
            targets = ((out or {}).get("data") or {}).get("targets") or []
            self.last_health = targets[0] if targets else None
        except Exception:                                                        # noqa: BLE001
            pass

    def maybe_recheck_forecasts(self) -> None:
        """Every ``RECHECK_EVERY`` reconciled cases, ask the Evaluation Agent to re-check the forecasts from the raw cases, in the background."""
        cases = self.scoreboard.cases
        if len(cases) - self._checked_at < RECHECK_EVERY or not self.usable("evaluation"):
            return
        self._checked_at = len(cases)
        records = [{"block": c["block"], "reference": [c["reference"]], "candidate": [c["candidate"]], "baseline": [c["baseline"]],
                    **({"interval": c["interval"]} if c.get("interval") else {})} for c in cases]
        self.background("evaluation", lambda agent: self.checks.__setitem__("forecast", self._verdict(agent, "forecast", records, None)))

    # ------------------------------------------------------------------------------------------------------------------ independent check
    @staticmethod
    def _verdict(agent: Any, profile: str, records: list[dict[str, Any]], claims: dict[str, Any] | None) -> dict[str, Any]:
        out = agent.evaluate_independently(records, profile=profile, claims=claims)
        report = out.get("report") if isinstance(out, dict) else None
        if report is None and isinstance(out, dict):
            report = (out.get("data") or {}).get("report")
        if not isinstance(report, dict):
            return {"status": "not checked", "reason": "the Evaluation Agent returned no report"}
        m = report.get("metrics", {})
        return {"status": "checked", "profile": profile, "verdict": report.get("verdict"), "cases": m.get("cases"), "games": m.get("blocks"), "errorRatio": m.get("error_ratio"),
                "errorRatioInterval": m.get("error_ratio_interval"), "coverage": m.get("coverage"), "violations": m.get("violations"),
                "gates": [{"gate": g.get("gate"), "value": g.get("value"), "limit": g.get("limit"), "passed": g.get("passed")} for g in report.get("gates", [])],
                "scope": report.get("scope"), "digest": str(report.get("data_digest", ""))[:16], "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    def independent_check(self, profile: str, records: list[dict[str, Any]], claims: dict[str, Any] | None = None, budget_s: float = 8.0) -> dict[str, Any]:
        """Have the Evaluation Agent recompute a candidate-versus-baseline comparison from raw cases. When it cannot, the answer is ``not checked`` and says why:
        the result is never recomputed locally and presented as the agent's."""
        if not self.usable("evaluation"):
            return {"status": "not checked", "reason": f"the Evaluation Agent is {self.stages['evaluation'].state}"}
        try:
            res = self.call("evaluation", lambda agent: self._verdict(agent, profile, records, claims), budget_s)
        except Exception as exc:                                                 # noqa: BLE001
            res = {"status": "not checked", "reason": f"{type(exc).__name__}: {str(exc)[:120]}"}
        self.checks[profile] = res
        return res

    # ------------------------------------------------------------------------------------------------------------------ telemetry and forecasts
    def _enqueue(self, decisions: list[dict[str, Any]]) -> None:
        """Append to the bounded transport queue; the oldest records are dropped and counted when it is full."""
        for d in decisions:
            if len(self.pending) >= PENDING_MAX:
                self.pending.popleft()
                self.telemetry_dropped += 1
            self.pending.append(d)

    def fallback_rate(self) -> float | None:
        """Share of the last ``HEALTH_WINDOW`` decisions (or all of them while fewer have been made) that used a fallback; ``None`` before any decision."""
        return None if not self.health else sum(self.health) / len(self.health)

    def record(self, decision: dict[str, Any]) -> None:
        self._decisions += 1
        self.health.append(bool(decision.get("degraded")))          # health first: sending, dropping or failing to send telemetry cannot change it
        if self._decisions % HEALTH_WINDOW == 0 and self.usable("evaluation"):
            rate, n = self.fallback_rate(), len(self.health)
            state = {"agent_performance_metrics": {"fallback_rate": rate, "decisions": n}}
            self.background("evaluation", lambda agent: self._forecast(agent, state))
        self._enqueue([decision])
        if len(self.pending) >= FLUSH_AT:
            self.flush()

    def _forecast(self, agent: Any, state: dict[str, Any]) -> Any:
        out = agent.predict(state)
        pred = (out or {}).get("prediction") or {} if isinstance(out, dict) else {}
        self.last_forecast = {"status": (out or {}).get("status") if isinstance(out, dict) else None, "confidence": (out or {}).get("confidence") if isinstance(out, dict) else None,
                              "health": (pred.get("health_forecast") or {}).get("status") if isinstance(pred, dict) else None}
        return out

    def flush(self) -> None:
        if not self.pending or not self.usable("observability"):
            return
        batch = list(self.pending)
        self.pending.clear()
        payload = {"task_name": "chronos.decide", "agent_name": "chronos.slai", "operation_name": "decide", "service": "chronos-slai",
                   "latencies": [{"subject": "chronos.decision", "duration_ms": b["ms"], "status": "ok" if not b.get("error") else "error"} for b in batch],
                   "throughput": [{"subject": "chronos.plans", "count": len(batch), "success_count": sum(1 for b in batch if not b.get("error")),
                                   "failure_count": sum(1 for b in batch if b.get("error"))}],
                   "events": [{"event_type": "chronos.decision.batch", "message": f"{len(batch)} decisions, last turn {batch[-1].get('turn')}", "severity": "info",
                               "payload": {"degradedStages": sorted({k for b in batch for k, v in b.get("stages", {}).items() if not str(v).startswith('real')})}}]}

        def job(agent: Any) -> Any:
            out = agent.perform_task(payload)
            if isinstance(out, dict):
                self.last_report = {k: out.get(k) for k in ("status", "health", "alerts", "summary") if k in out} or {"keys": sorted(out)[:8]}
            return out

        if self.background("observability", job):
            self.sent += 1
        else:                                                                         # the agent was busy: keep the batch (bounded) for the next flush
            self._enqueue(batch)

    # ------------------------------------------------------------------------------------------------------------------ reporting
    def status(self) -> dict[str, Any]:
        return {"ready": sum(1 for s in self.stages.values() if s.state == "ready"), "total": len(self.enabled), "droppedBackground": self.dropped_background,
                "agents": {k: {**s.view(), "label": next(sp.label for sp in SPECS if sp.key == k), "purpose": next(sp.purpose for sp in SPECS if sp.key == k)}
                           for k, s in self.stages.items()},
                "planning": {"decompositions": self.decompositions, "stylesMasked": self.masked_total}, "risk": {"verdicts": self.verdicts, "vetoes": self.vetoes},
                "prediction": {**self.scoreboard.summary(), "health": self.last_health}, "checks": dict(self.checks),
                "telemetry": {"batchesSent": self.sent, "pending": len(self.pending), "pendingMax": PENDING_MAX, "dropped": self.telemetry_dropped,
                              "fallbackRate": self.fallback_rate(), "healthWindow": len(self.health), "lastReport": self.last_report}, "forecast": self.last_forecast}

    def close(self) -> None:
        self.flush()
        self.executor.shutdown(wait=False, cancel_futures=True)

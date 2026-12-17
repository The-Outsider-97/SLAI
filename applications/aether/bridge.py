"""Aether's connection to the real SLAI agents (``src/agents``), built through SLAI's own ``AgentFactory`` and the shared ``applications.tools.agents.AgentHub``.

Every call into an agent is *guarded*: time-boxed, one at a time per agent (the real agents are not promised to be re-entrant) and behind a circuit breaker that
opens after repeated failures and closes again after a cool-down. While an agent is bypassed the decision uses the documented plain-Python fallback for that
stage (or does without it) and *reports it as such*: a stage is only ever called ``real`` when the real agent answered.

What each agent is used for during play
    reasoning      forward chaining over the facts of the position with the inferences of ``infer.INFERENCES``; the conclusions bias the choice of style
    planning       the HTN decomposition of each style into steps whose preconditions are facts about the position; a style with no feasible decomposition is
                   masked out of the learner's choices
    simulation     Monte Carlo playouts of the best candidate turns with Aether's transition model (``playout.PlayoutModel``)
    collaborative  a second opinion on a turn that leaves the match at risk, bounded by a domain floor so the agent can veto a turn but never force one
    learning       one outcome signal per finished match, kept in the agent's learning memory
    provenance     a tamper-evident audit record of every match that changed what the SLAI player knows
    evaluation     a periodic health forecast, in the background
    observability  batches of decision latencies, throughput and events, in the background
The knowledge agent's governed repository is used by ``knowledge.TacticStore``; the policy learner by ``learner.AetherLearner``. ``training.py`` additionally
uses the Optimization Agent (tuning the style weights) and the Experimentation Agent (what a measured result can and cannot show).
"""
from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..tools.agents import AgentHub, AgentSpec
from . import heur as H
from . import infer as I
from . import playout as P
from . import rules as R

SPECS = (
    AgentSpec("reasoning", "Reasoning Agent", "reasoning_agent", "ReasoningAgent", "Draws conclusions about threats and chances from the facts of the position"),
    AgentSpec("planning", "Planning Agent", "planning_agent", "PlanningAgent", "Decomposes each style of play into steps and rules out styles with no feasible plan"),
    AgentSpec("simulation", "Simulation Agent", "simulation_agent", "SimulationAgent", "Monte Carlo playouts of the best candidate turns"),
    AgentSpec("collaborative", "Collaborative Agent", "collaborative_agent", "CollaborativeAgent", "Second opinion on a turn that leaves the match at risk"),
    AgentSpec("learning", "Learning Agent", "learning_agent", "LearningAgent", "Keeps one outcome signal per finished match"),
    AgentSpec("provenance", "Provenance Agent", "provenance_agent", "ProvenanceAgent", "Audit record of every match that changed what the SLAI player knows"),
    AgentSpec("evaluation", "Evaluation Agent", "evaluation_agent", "EvaluationAgent", "Periodic health forecast of the decision pipeline"),
    AgentSpec("observability", "Observability Agent", "observability_agent", "ObservabilityAgent", "Latency, throughput and event telemetry of the decisions"),
)
TRAINING_SPECS = (
    AgentSpec("optimization", "Optimization Agent", "optimization_agent", "OptimizationAgent", "Tunes the style weights from measured playing results (training only)"),
    AgentSpec("experimentation", "Experimentation Agent", "experimentation_agent", "ExperimentationAgent", "Says what a measured win rate can and cannot show (training only)"),
)
STAGES = tuple(s.key for s in SPECS)
HUB = AgentHub(SPECS + TRAINING_SPECS)             # the shared hub (``--check`` probes it); a bridge built without one uses it
PENDING_MAX = 256                                  # telemetry waiting for the observability agent: never more than this, whatever the agent does
HEALTH_WINDOW = 60                                 # decisions the health forecast looks at
FLUSH_AT = 20                                      # a batch goes out when this many records are waiting
RISK_FLOOR = 0.55                                  # a turn is never vetoed below this estimated chance of losing, whatever the agent's adaptive threshold says

# HTN: style -> (step, fact it needs or None). A style is feasible when its steps' facts all hold.
HTN: dict[str, tuple[tuple[str, str | None], ...]] = {
    "balance": (("assess", None),),
    "weave": (("extend", "can_extend"), ("connect", "route_possible")),
    "sever": (("locate", "foe_has_network"), ("break", "can_disrupt")),
    "harvest": (("travel", "well_open"), ("attune", "has_resonator")),
    "anchor": (("choose", "has_resonator"), ("lock", "can_lock")),
}


def facts_of(state: R.State, side: int, sit: Mapping[str, Any]) -> dict[str, bool]:
    """The preconditions of the HTN, read off the position."""
    foe = R.other(side)
    actions = R.legal_actions(state) if state.active == side else []
    kinds = {k for k, _ in actions}
    return {
        "can_extend": bool(kinds & {"PLACE", "ROTATE", "SHIFT"}),
        "route_possible": sit["own_path"] < 40,
        "foe_has_network": bool(R.network(state.board, foe)),
        "can_disrupt": bool(kinds & {"ROTATE", "SHIFT"}),
        "well_open": sit["own_wells"] < R.WELLS_TO_WIN and any(not (state.board[c] and R.tile_lock(state.board[c])) for c in R.WELLS),
        "has_resonator": sit["own_resonators"] > 0,
        "can_lock": any(t and not R.tile_lock(t) and c not in R.WELLS for c, t in enumerate(state.board)),
    }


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

    def __init__(self, hub: AgentHub | None = None, enabled: tuple[str, ...] = STAGES, log: Callable[[str], None] | None = None, data_dir: Path | None = None) -> None:
        self.hub = hub or HUB
        self.data_dir = Path(data_dir) if data_dir else None
        self.enabled = tuple(enabled)
        self.log = log or (lambda msg: None)
        self.stages = {k: Stage(k) for k in STAGES}
        for k, st in self.stages.items():
            if k not in self.enabled:
                st.state = "disabled"
        for spec in SPECS:
            self.hub.register_factory(spec.key, self._factory(spec.key))
        self.executor = ThreadPoolExecutor(max_workers=6, thread_name_prefix="aether-slai")
        self.dropped_background = 0
        self.registered: dict[str, Any] = {}
        self.pending: deque[dict[str, Any]] = deque()                 # transport only: bounded by PENDING_MAX, overflow is counted in ``telemetry_dropped``
        self.health: deque[bool] = deque(maxlen=HEALTH_WINDOW)        # one flag per decision (degraded or not), independent of whether telemetry was delivered
        self.telemetry_dropped = 0
        self.sent = 0
        self.last_forecast: dict[str, Any] = {}
        self.last_report: dict[str, Any] = {}
        self.verdicts = self.vetoes = self.decompositions = self.masked_total = 0
        self.inferences = self.playouts = self.signals = self.audit_events = 0
        self.last_signal: dict[str, Any] = {}
        self.last_audit: dict[str, Any] = {}
        self._rules_in: set[int] = set()
        self._model_in: set[int] = set()
        self._decisions = 0

    def _factory(self, key: str) -> Callable[[Any], Any]:
        def build(module: Any) -> Any:
            from src.agents.agent_factory import AgentFactory                                    # type: ignore  (imported here: a broken factory is the agent's reason)
            options: dict[str, Any] = {}
            if key == "provenance" and self.data_dir is not None:
                # keep Aether's lineage beside Aether's data instead of in the SLAI checkout's shared store
                options["config"] = {"store_path": str(self.data_dir / "learning" / "provenance_store.json")}
            return AgentFactory().create(key, shared_memory=self.hub.shared_memory(), **options)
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
                    rc = getattr(agent, "runtime_config", None)     # coordination must not delegate to other agents; we only ask for risk opinions
                    if rc is not None and getattr(rc, "delegate_during_coordination", False):
                        try:
                            object.__setattr__(rc, "delegate_during_coordination", False)
                        except Exception:                           # noqa: BLE001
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
                t = Task(f"ae_{style}_{step}", TaskType.PRIMITIVE, preconditions=pre, effects=[], duration=1.0)
                t.id = f"ae_{style}_{step}"
                prims.append(t)
            abstract = Task(f"ae_achieve_{style}", TaskType.ABSTRACT, methods=[prims], duration=2.0)
            abstract.id = f"ae_achieve_{style}"
            planner.register_task(abstract)
            self.registered[style] = abstract

    def _decompose(self, facts: dict[str, bool]) -> Callable[[Any], dict[str, list[str] | None]]:
        def job(planner: Any) -> dict[str, list[str] | None]:
            self._register(planner)
            planner.world_state = dict(facts)                                     # the planner memoises on its own world state: keep it equal to the facts
            out: dict[str, list[str] | None] = {}
            for style, task in self.registered.items():
                plan = planner.decompose_task(task, dict(facts))
                out[style] = [t.name.replace(f"ae_{style}_", "") for t in plan] if plan else None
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
            if not isinstance(res, dict) or not res.get("balance"):
                raise ValueError("the HTN produced no decomposition for the style that is always possible")
            self.decompositions += 1
            return res, "real"
        except Exception as exc:                                                 # noqa: BLE001
            return self.lite_decompose(facts), f"lite ({type(exc).__name__}: {str(exc)[:80]})"

    # ------------------------------------------------------------------------------------------------------------------ reasoning
    def conclusions(self, observed: Mapping[I.Fact, float], budget_s: float) -> tuple[dict[I.Fact, float], str]:
        """(inferred facts with confidence, how they were inferred)."""
        def job(agent: Any) -> dict[I.Fact, float]:
            if id(agent) not in self._rules_in:
                engine = getattr(agent, "rule_engine", None)
                # These inferences are fixed statements about the game. The engine's default of re-weighting a rule by how often it fires would make a rare
                # but decisive one ("their link is close") fade away, so adjustment and random rule order are switched off for this application's instance.
                for setting, value in (("auto_weight_adjustment", False), ("exploration_rate", 0.0)):
                    if engine is not None and hasattr(engine, setting):
                        setattr(engine, setting, value)
                for name, premises, conclusion, weight in I.INFERENCES:
                    agent.add_rule(I.inference_rule(premises, conclusion, weight), f"aether_{name}", 1.0)
                self._rules_in.add(id(agent))
            agent.load_knowledge({})                                              # this position only: nothing carries over from the last one
            for fact, confidence in observed.items():
                agent.add_fact(fact, confidence, publish=False)
            added = agent.forward_chaining_report(max_iterations=4).added
            wanted = {conclusion for _, _, conclusion, _ in I.INFERENCES}
            return {tuple(f): float(c) for f, c in dict(added).items() if tuple(f) in wanted}
        try:
            out = self.call("reasoning", job, budget_s)
            self.inferences += len(out)
            return out, "real"
        except Exception as exc:                                                 # noqa: BLE001
            return I.derive(observed), f"lite ({type(exc).__name__}: {str(exc)[:80]})"

    # ------------------------------------------------------------------------------------------------------------------ simulation
    def playout_values(self, states: Sequence[R.State], player: int, samples: int, horizon: int, seed: int, budget_s: float) -> tuple[list[dict[str, float] | None], str]:
        """Per state ``{"value", "lossShare", "samples"}`` (or ``None`` when the time ran out first), and how it went. Every state is played with the same
        seed, so that they are compared under the same luck."""
        results: list[dict[str, float] | None] = [None] * len(states)
        deadline = time.perf_counter() + budget_s * 0.85

        def job(agent: Any) -> int:
            from src.agents.simulation.simulation_types import SimulationMode, SimulationRequest     # type: ignore
            if id(agent) not in self._model_in:
                agent.register_model(P.PlayoutModel(), replace=True)
                self._model_in.add(id(agent))
            done = 0
            for index, state in enumerate(states):
                if index and time.perf_counter() > deadline:
                    break
                if state.winner:
                    v = P.position_value(state, player)
                    results[index] = {"value": v, "lossShare": float(v < 0), "samples": 0}
                    done += 1
                    continue
                request = SimulationRequest(initial_state=state, actions=[None] * horizon, mode=SimulationMode.STOCHASTIC, seed=seed)
                answer = agent.simulate({"operation": "monte_carlo", "model_id": P.MODEL_ID, "simulation": request,
                                         "options": {"sample_count": samples, "seed": seed}})
                ends = [r.trajectory.terminal_state for r in answer.results]
                if not ends:
                    raise ValueError("the simulation returned no trajectories")
                values = [P.position_value(e, player) for e in ends]
                lost = sum(1 for e in ends if e.winner and e.winner not in (player, R.DRAW))
                results[index] = {"value": sum(values) / len(values), "lossShare": lost / len(ends), "samples": len(ends)}
                done += 1
            return done

        try:
            done = self.call("simulation", job, budget_s)
            self.playouts += sum(int(r["samples"]) for r in results if r)
            return results, f"real ({done} of {len(states)} turns, {samples} playouts of {horizon} turns each)"
        except Exception as exc:                                                 # noqa: BLE001
            return [None] * len(states), f"off ({type(exc).__name__}: {str(exc)[:80]})"

    # ------------------------------------------------------------------------------------------------------------------ risk second opinion
    def risk_opinion(self, risk: float, context: dict[str, Any], budget_s: float) -> tuple[str, str]:
        """(``proceed`` | ``veto``, how it was decided). The agent can veto; it can only do so when the domain risk is at least ``RISK_FLOOR``."""
        if risk < RISK_FLOOR:
            return "proceed", "below the domain floor"
        try:
            def assess(agent: Any) -> str:
                a = agent.assess_risk(float(risk), task_type="aether_turn_risk", source_agent="aether", context=context)
                return str(getattr(a, "recommended_action", "proceed"))
            rec = self.call("collaborative", assess, budget_s)
            self.verdicts += 1
            if rec in ("human_review", "halt_and_escalate"):
                self.vetoes += 1
                return "veto", f"real ({rec})"
            return "proceed", f"real ({rec})"
        except Exception as exc:                                                 # noqa: BLE001
            return ("veto" if risk >= 0.75 else "proceed"), f"lite ({type(exc).__name__}: {str(exc)[:60]})"

    # ------------------------------------------------------------------------------------------------------------------ after a match
    def outcome_signal(self, signal: dict[str, Any], checkpoint: Path | None = None, budget_s: float = 5.0) -> str:
        """One outcome signal for SLAI's Learning Agent: ``recorded`` | ``duplicate`` | ``off (reason)``. With ``checkpoint`` its memory is saved there."""
        def job(agent: Any) -> str:
            answer = agent.perform_task({"mode": "observe", "signal": signal})
            status = str(((answer or {}).get("learning") or {}).get("status") or (answer or {}).get("status"))
            memory = getattr(getattr(agent, "learning_factory", None), "learning_memory", None)
            if checkpoint is not None and memory is not None and status == "recorded":
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                memory.save_checkpoint(str(checkpoint))
            return status
        try:
            status = self.call("learning", job, budget_s)
            self.signals += 1
            self.last_signal = {"signal": signal.get("signal_id"), "status": status}
            return status
        except Exception as exc:                                                 # noqa: BLE001
            self.last_signal = {"signal": signal.get("signal_id"), "status": "off", "error": str(exc)[:160]}
            return f"off ({type(exc).__name__}: {str(exc)[:80]})"

    def restore_signals(self, checkpoint: Path) -> None:
        """Bring the Learning Agent's saved memory back, if there is one."""
        if not checkpoint.is_file() or not self.usable("learning"):
            return

        def job(agent: Any) -> None:
            memory = getattr(getattr(agent, "learning_factory", None), "learning_memory", None)
            if memory is not None:
                memory.load_checkpoint(str(checkpoint))
        try:
            self.call("learning", job, 10.0)
        except Exception as exc:                                                 # noqa: BLE001
            self.log(f"  the Learning Agent's saved memory could not be loaded: {exc}")

    def audit(self, ledger_path: Path, *, event_id: str, kind: str, subject: dict[str, Any], payload: dict[str, Any], budget_s: float = 5.0) -> str:
        """Append one event to the application's tamper-evident ledger through the Provenance Agent: ``recorded`` or ``off (reason)``."""
        def job(agent: Any) -> str:
            ledger = agent.audit_ledger(ledger_path)
            agent.record_audit_event(ledger, event_id=event_id, kind=kind, actor={"id": "aether", "type": "system"}, subject=subject, payload=payload)
            return "recorded"
        try:
            status = self.call("provenance", job, budget_s)
            self.audit_events += 1
            self.last_audit = {"event": event_id, "kind": kind, "status": status}
            return status
        except Exception as exc:                                                 # noqa: BLE001
            self.last_audit = {"event": event_id, "kind": kind, "status": "off", "error": str(exc)[:160]}
            return f"off ({type(exc).__name__}: {str(exc)[:80]})"

    def verify_audit(self, ledger_path: Path, budget_s: float = 10.0) -> dict[str, Any]:
        try:
            return dict(self.call("provenance", lambda agent: agent.verify_audit(agent.audit_ledger(ledger_path)), budget_s))
        except Exception as exc:                                                 # noqa: BLE001
            return {"ok": None, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}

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
        payload = {"task_name": "aether.decide", "agent_name": "aether.slai", "operation_name": "decide", "service": "aether-slai",
                   "latencies": [{"subject": "aether.decision", "duration_ms": b["ms"], "status": "ok" if not b.get("error") else "error"} for b in batch],
                   "throughput": [{"subject": "aether.turns", "count": len(batch), "success_count": sum(1 for b in batch if not b.get("error")),
                                   "failure_count": sum(1 for b in batch if b.get("error"))}],
                   "events": [{"event_type": "aether.decision.batch", "message": f"{len(batch)} decisions, last turn {batch[-1].get('turn')}", "severity": "info",
                               "payload": {"degradedStages": sorted({k for b in batch for k, v in b.get("stages", {}).items() if not str(v).startswith(('real', 'not needed'))})}}]}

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
                "reasoning": {"conclusions": self.inferences}, "simulation": {"playouts": self.playouts},
                "signals": {"sent": self.signals, "last": self.last_signal}, "audit": {"events": self.audit_events, "last": self.last_audit},
                "telemetry": {"batchesSent": self.sent, "pending": len(self.pending), "pendingMax": PENDING_MAX, "dropped": self.telemetry_dropped,
                              "fallbackRate": self.fallback_rate(), "healthWindow": len(self.health), "lastReport": self.last_report}, "forecast": self.last_forecast}

    def close(self) -> None:
        self.flush()
        self.executor.shutdown(wait=False, cancel_futures=True)

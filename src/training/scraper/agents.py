"""Agent collaboration for the scraper, with typed hand-offs and deterministic fallbacks.

Agents wired to their real, inspected interfaces (through ``AgentFactory`` + ``SharedMemory``):
Planning (advisory source ordering), Reasoning (topic evidence), Quality (``evaluate_batch``),
Knowledge (``add_document``) and Provenance (``register_source`` / ``register_artifact``).
Every call is fail-open: an agent error or absence never blocks collection; the deterministic
rule then decides and the report states which path was used (``AgentHub.report``).
Downloaded text is *data*: only titles/short excerpts go into structured fields, never into
instructions or prompts.
"""
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

LOGGER = logging.getLogger("slai.scraper.agents")

TOPICS = {
    "history": ("history", "war", "empire", "century", "revolution", "king", "treaty", "dynasty"),
    "science": ("theory", "experiment", "physics", "chemistry", "biology", "equation", "cells", "energy"),
    "literature": ("novel", "poem", "chapter", "story", "tale", "verse", "drama"),
    "law_government": ("law", "act", "section", "court", "government", "regulation", "constitution"),
    "mathematics": ("theorem", "proof", "lemma", "algebra", "geometry", "integral"),
    "technology": ("software", "algorithm", "network", "computer", "engineering", "machine"),
    "philosophy": ("philosophy", "ethics", "reason", "metaphysics", "logic", "virtue"),
}


REJECT_VERDICTS = frozenset({"reject", "rejected", "fail", "failed", "block", "blocked", "deny", "denied"})


@dataclass(frozen=True)
class QualityHandoff:
    """Typed input for the Quality agent (an excerpt only; the full text never leaves the pipeline)."""
    doc_key: str
    title: str
    excerpt: str
    source: str
    topic: str
    word_count: int
    deterministic_score: float


@dataclass(frozen=True)
class QualityDecision:
    accepted: bool
    via: str  # "agent" | "deterministic"
    detail: str = ""


class AgentHub:
    def __init__(self, enabled: bool = True, *, factory=None, memory=None, quality_blocking: bool = False):
        self.enabled = bool(enabled)
        self.quality_blocking = bool(quality_blocking)
        self.quality_samples: list[str] = []
        self.judged = 0
        self.rejected_by_agent = 0
        self.verdicts: dict[str, int] = {}
        self._order_at = 0.0
        self._order_cache: list[str] = []
        self.used: dict[str, int] = {}
        self.fallbacks: dict[str, int] = {}
        self.errors: dict[str, str] = {}
        self.planning = self.reasoning = self.quality = self.knowledge = self.provenance = None
        self.factory, self.memory = factory, memory
        self._planning_off_until = 0.0
        self._Task = self._TaskType = self._Resource = None
        if self.enabled:
            self._start()

    # -- start-up -------------------------------------------------------------------------
    def _start(self) -> None:
        try:
            if self.factory is None:
                from src.agents.agent_factory import AgentFactory
                from src.agents.collaborative.shared_memory import SharedMemory
                self.memory = self.memory or SharedMemory()
                self.factory = AgentFactory()
        except Exception as exc:  # noqa: BLE001
            self._fail("factory", exc)
            self.enabled = False
            return
        specs = {
            "planning": {"plan_history_window": 64, "execution_history_window": 64},
            "reasoning": None,
            "quality": {"enabled": True, "auto_route_via_workflow": False},
            "knowledge": {"source": "slai_scraper_v24", "directory_path": "", "retrieval_mode": "tfidf",
                          "bias_detection_enabled": False, "use_ontology_expansion": False},
            "provenance": None,
        }
        required = {"planning": ("generate_plan",), "reasoning": ("add_fact", "forward_chaining"),
                    "quality": ("evaluate_batch",), "knowledge": ("add_document",),
                    "provenance": ("register_source", "register_artifact")}
        for name, cfg in specs.items():
            try:
                kwargs = {"shared_memory": self.memory}
                if cfg is not None:
                    kwargs["config"] = cfg
                agent = self.factory.create(name, **kwargs)
                missing = [m for m in required[name] if not callable(getattr(agent, m, None))]
                if missing:
                    raise RuntimeError(f"missing methods {missing}")
                setattr(self, name, agent)
            except Exception as exc:  # noqa: BLE001
                self._fail(name, exc)
        try:
            from src.agents.planning.planning_types import ResourceProfile, Task, TaskType
            self._Task, self._TaskType, self._Resource = Task, TaskType, ResourceProfile
        except Exception as exc:  # noqa: BLE001
            self._fail("planning_types", exc)
            self.planning = None
        if self.reasoning is not None:
            try:
                self.reasoning.add_rule(self._topic_rule, rule_name="slai_scraper_v24_topic", weight=1.0)
            except Exception as exc:  # noqa: BLE001
                self._fail("reasoning", exc)
                self.reasoning = None

    @staticmethod
    def _topic_rule(facts: Mapping[Any, float]) -> Mapping[Any, float]:
        out: dict = {}
        for fact, conf in list(facts.items()):
            if isinstance(fact, tuple) and len(fact) == 3 and fact[0] == "scraper_candidate" and fact[1] == "topic_signal":
                key = ("scraper_candidate", "selected_topic", fact[2])
                out[key] = max(float(conf), out.get(key, 0.0))
        return out

    def _fail(self, name: str, exc: BaseException) -> None:
        self.errors[name] = f"{type(exc).__name__}: {exc}"[:300]
        LOGGER.warning("agent %s unavailable, deterministic fallback: %s", name, self.errors[name])

    def _use(self, name: str) -> None:
        self.used[name] = self.used.get(name, 0) + 1

    def _fallback(self, name: str) -> None:
        self.fallbacks[name] = self.fallbacks.get(name, 0) + 1

    # -- Planning: advisory ordering of source names ----------------------------------------
    def order_sources(self, names: Sequence[str]) -> list[str]:
        names = list(names)
        if self.planning is None or len(names) < 2 or time.monotonic() < self._planning_off_until:
            self._fallback("planning")
            return names
        now = time.monotonic()
        if self._order_cache and set(self._order_cache) == set(names) and now - self._order_at < 600:
            return list(self._order_cache)  # planning is slow (seconds) and advisory: reuse for 10 minutes
        try:
            deadline = time.time() + 3600
            tasks = [self._Task(name=f"src_{i}", id=f"src_{i}", task_type=self._TaskType.PRIMITIVE, preconditions=[],
                                effects=[], resource_requirements=self._Resource(gpu=0, ram=0.02), duration=10,
                                deadline=deadline, dependencies=[]) for i, _ in enumerate(names)]
            goal = self._Task(name="slai_scraper_v24_batch", task_type=self._TaskType.ABSTRACT, methods=[tasks],
                              resource_requirements=self._Resource(gpu=0, ram=0), duration=10 * len(tasks), deadline=deadline)
            plan = self.planning.generate_plan(goal)
            mapping = {f"src_{i}": n for i, n in enumerate(names)}
            ordered = [mapping[t.id] for t in (plan or []) if getattr(t, "id", None) in mapping]
            if len(ordered) == len(names):
                self._use("planning")
                self._order_cache, self._order_at = ordered, time.monotonic()
                return ordered
            self._planning_off_until = time.monotonic() + 900  # empty/invalid plan: stop asking for 15 minutes
        except Exception as exc:  # noqa: BLE001
            self._fail("planning", exc)
            self._planning_off_until = time.monotonic() + 900
        self._fallback("planning")
        return names

    # -- Reasoning: topic evidence ---------------------------------------------------------
    def topic(self, title: str, text: str, use_agent: bool = True) -> str:
        blob = f"{title}\n{text[:12000]}".casefold()
        scored = []
        for domain, signals in TOPICS.items():
            hits = sum(blob.count(s) for s in signals)
            if hits:
                scored.append((domain, min(1.0, 0.30 + hits / 40.0)))
        if not scored:
            return "general"
        scored.sort(key=lambda x: (-x[1], x[0]))
        if self.reasoning is None or not use_agent:
            if self.reasoning is None:
                self._fallback("reasoning")
            return scored[0][0]
        subject = "scraper_candidate"
        try:
            self.reasoning.forget_by_subject(subject)
            for domain, conf in scored[:4]:
                self.reasoning.add_fact((subject, "topic_signal", domain), confidence=conf, publish=False)
            self.reasoning.forward_chaining(max_iterations=2)
            result = {d: float(self.reasoning.knowledge_base.get((subject, "selected_topic", d), 0.0)) for d, _ in scored}
            self.reasoning.forget_by_subject(subject)
            best = max(result, key=result.get)
            self._use("reasoning")
            return best if result[best] > 0 else scored[0][0]
        except Exception as exc:  # noqa: BLE001
            self._fail("reasoning", exc)
            self.reasoning = None
            return scored[0][0]

    # -- Quality ---------------------------------------------------------------------------
    def judge(self, h: QualityHandoff) -> QualityDecision:
        base = QualityDecision(True, "deterministic", "deterministic gates passed")
        if self.quality is None:
            self._fallback("quality")
            return base
        try:
            record = {"id": h.doc_key, "title": h.title, "text": h.excerpt, "source_type": h.source,
                      "topic": h.topic, "word_count": h.word_count}
            schema = {"required_fields": list(record), "fields": {
                "id": {"type": "str", "required": True}, "title": {"type": "str", "required": True},
                "text": {"type": "str", "required": True}, "source_type": {"type": "str", "required": True},
                "topic": {"type": "str", "required": True}, "word_count": {"type": "int", "required": True}}}
            res = self.quality.evaluate_batch([record], dataset_id="lantra_general_corpus", source_id=h.source,
                                              batch_id=hashlib.sha256(h.doc_key.encode()).hexdigest()[:16],
                                              schema=schema, context={"use_case": "language_model_training_corpus"})
            if not isinstance(res, Mapping):
                raise TypeError("QualityAgent returned a non-mapping")
            verdict = str(res.get("verdict", res.get("decision", "unknown"))).casefold()
            self.verdicts[verdict] = self.verdicts.get(verdict, 0) + 1
            # Advisory: only an explicit rejection stops a document. The agent scores single-record batches
            # with dataset-level checks, so "review"/"warn"/unknown verdicts must not discard good text;
            # the deterministic gates (language, quality, safety, dedup, licence) already decided.
            if len(self.quality_samples) < 3:
                self.quality_samples.append(str(dict(res))[:700])
            explicit_reject = verdict in REJECT_VERDICTS
            self.judged += 1
            self.rejected_by_agent += int(explicit_reject)
            ok = not (explicit_reject and self.quality_blocking and not self.quality_miscalibrated)
            self._use("quality")
            return QualityDecision(ok, "agent", verdict if ok else f"{verdict} (blocking)")
        except Exception as exc:  # noqa: BLE001
            self._fail("quality", exc)
            self.quality = None
            return base

    @property
    def quality_miscalibrated(self) -> bool:
        """Circuit breaker: an agent that rejects (almost) everything it sees carries no information.

        After 20 judgements with >= 95% explicit rejections its verdicts are treated as advisory again,
        even when ``quality_blocking`` is on, and the report says so.
        """
        return self.judged >= 20 and self.rejected_by_agent / self.judged >= 0.95

    # -- Knowledge + Provenance (after a successful commit) ----------------------------------
    def record_accepted(self, *, doc_key: str, title: str, topic: str, source: str, license_url: str,
                        digest: str, excerpt: str, index_knowledge: bool = True) -> None:
        if not index_knowledge:
            pass
        elif self.knowledge is not None:
            try:
                self.knowledge.add_document(excerpt, doc_id=doc_key, metadata={"title": title, "topic": topic, "source": source,
                                                                          "visibility": "public"})  # the legacy index only accepts explicitly public data
                self._use("knowledge")
            except Exception as exc:  # noqa: BLE001
                self._fail("knowledge", exc)
                self.knowledge = None
        else:
            self._fallback("knowledge")
        if self.provenance is not None:
            try:
                self.provenance.register_source(source, {"name": source, "kind": "corpus_source"})
                self.provenance.register_artifact(doc_key, artifact_type="sldc_document", label=title, source_id=source,
                                                  digest=digest, metadata={"license_url": license_url})
                self._use("provenance")
            except Exception as exc:  # noqa: BLE001
                self._fail("provenance", exc)
                self.provenance = None
        else:
            self._fallback("provenance")

    def report(self) -> dict:
        return {"enabled": self.enabled, "quality_blocking": self.quality_blocking, "quality_miscalibrated": self.quality_miscalibrated, "quality_verdicts": dict(self.verdicts), "quality_report_samples": list(self.quality_samples), "used": dict(self.used), "deterministic_fallback": dict(self.fallbacks),
                "unavailable": dict(self.errors)}

    def close(self) -> None:
        f = self.factory
        if f is not None and self.enabled:
            try:
                for name in reversed(list(f.get_active_agent_types())):
                    f.release(name)
            except Exception:  # noqa: BLE001
                pass
        close = getattr(self.memory, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass

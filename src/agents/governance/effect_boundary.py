"""Authorisation at the side-effect boundary, with evidence of what is actually covered (GOV-P0-03).

Planning-time authorisation is necessary but not sufficient: the legal question is whether *this effect* (a subprocess, an
outbound request, a file export, a dispatched command) is covered by an authorisation that is **still valid right now**.

Pieces
------
``governed_scope``      ambient (contextvar) scope opened by ``BaseAgent.execute`` once the gate has decided. Nested agent calls,
                        delegations and effects *inherit* it: they check the lease, they do not re-run the policy engine, so a
                        multi-agent workflow is evaluated once per distinct request, not once per hop.
``EffectBoundary``      ``guard(kind, target, ...)`` is called at the real choke points. Inside a scope it verifies the lease
                        (``AuthorizationRevoked`` when facts changed - the TOCTOU defence) and that the effect stays inside the
                        authorised destination/recipients. Outside a scope, low-risk internal kinds pass; governed kinds are
                        refused in ``enforce`` mode and recorded as ``would_block`` in ``observe`` mode.
``GovernanceCommandAuthority``
                        composes with the existing ``CommandGateway`` authority (identity/permissions stay with it): the
                        gateway's own decision is a precondition, governance adds the regulatory check. No parallel gateway.
coverage reports        ``scan_effect_sites`` is *static* evidence (which call sites are wrapped); ``EffectBoundary.coverage`` is
                        *runtime* evidence (which boundaries actually fired, in which scope, with what outcome). They are never
                        merged into one number.

Stdlib only.
"""

from __future__ import annotations

import ast
import contextvars
import dataclasses
import ipaddress
import logging

from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from .processing_context import Decision, GovernanceDenied, ProcessingContext, ProcessingDecision, RuleResult, new_id
from .reassessment import AuthorizationRevoked, Lease, ReassessmentEngine

__all__ = [
    "EFFECT_KINDS", "EffectBoundary", "EffectPermit", "GovernanceCommandAuthority", "GovernedScope", "current_scope",
    "governed_scope", "guard_effect", "install_effect_boundary", "installed_effect_boundary", "scan_effect_sites",
]

logger = logging.getLogger(__name__)

#: kind -> (governed?, description). Ungoverned kinds are internal, reversible and carry no external disclosure.
EFFECT_KINDS: Dict[str, Tuple[bool, str]] = {
    "compute_internal": (False, "in-process computation"),
    "read_internal": (False, "read of process-local state"),
    "subprocess": (True, "spawning a process"),
    "network_outbound": (True, "outbound network request"),
    "file_write": (True, "writing outside process memory"),
    "export": (True, "export / disclosure of data"),
    "command": (True, "dispatch of a gateway command"),
    "model_training": (True, "training or fine-tuning"),
    "tool": (True, "invoking an external tool or application"),
}


@dataclasses.dataclass
class GovernedScope:
    agent: str
    decision: ProcessingDecision
    ctx: Optional[ProcessingContext]
    auth_id: Optional[str]
    parent: Optional["GovernedScope"] = None
    depth: int = 0
    children: Dict[str, ProcessingDecision] = dataclasses.field(default_factory=dict)
    taken_over: bool = False  # redeemed in a worker process from a grant (AgentGate.taken_over)


_scope: "contextvars.ContextVar[Optional[GovernedScope]]" = contextvars.ContextVar("slai_governed_scope", default=None)


def current_scope() -> Optional[GovernedScope]:
    return _scope.get()


@contextmanager
def governed_scope(agent: str, decision: Optional[ProcessingDecision], ctx: Optional[ProcessingContext] = None) -> Iterator[Optional[GovernedScope]]:
    """Open the ambient scope for an executing agent. A no-op while no decision exists (gate not installed / mode off)."""
    if decision is None or not decision.allowed:
        # No decision (gate off) or a non-permitting one under observe mode: nothing was authorised, so no scope is opened.
        yield None
        return
    parent = _scope.get()
    scope = GovernedScope(agent, decision, ctx, decision.authorization_id, parent, (parent.depth + 1) if parent else 0)
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


@dataclasses.dataclass(frozen=True)
class EffectPermit:
    kind: str
    target: str
    auth_id: Optional[str]
    mode: str
    outcome: str  # scoped | low_risk | would_block | unguarded_mode_off


#: Kinds that can take personal data out of the process: these must say where it goes (production and other enforcing modes).
DISCLOSURE_KINDS = frozenset({"network_outbound", "export"})


def _host_of(target: str) -> str:
    """Host name in an effect target (``https://host:443/x``, ``host:443``, ``smtp:host:25`` or a plain name)."""
    text = str(target).strip()
    if text.lower().startswith("smtp:"):
        text = text[5:]
    if "://" not in text:
        text = "//" + text
    try:
        return (urlsplit(text).hostname or "").rstrip(".").lower()
    except ValueError:
        return ""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class EffectBoundary:
    """See the module docstring. What the boundary trusts, in order: the tracked lease (the request as it was authorised), the
    deployment's ``endpoints`` table, and only then what the call site says. A caller can make a check stricter, never weaker:
    the context in the ambient scope is replaced by the one in the lease, and ``personal=False`` is ignored when the lease says
    otherwise.

    ``endpoints``: ``{host: {"country": "NL", "recipient": "processor-a"}}`` - where a host is and whose it is, from configuration.
    ``recorder``: receives every refusal (and, once per kind and target, every effect that observation mode let through)."""

    def __init__(self, reassessment: Optional[ReassessmentEngine], *, mode_provider: Callable[[], str] = lambda: "observe",
                 eea: Iterable[str] = (), conditions: Any = None, endpoints: Optional[Mapping[str, Mapping[str, Any]]] = None,
                 recorder: Optional[Callable[[ProcessingDecision], None]] = None):
        self._reassessment = reassessment
        self._conditions = conditions  # ConditionManager: RUNTIME conditions are re-verified on every governed effect
        self._mode = mode_provider
        self._eea = frozenset(eea)
        self._endpoints = {_host_of(host): dict(entry) for host, entry in (endpoints or {}).items()}
        self._recorder = recorder
        #: class name -> factory key, set by the agent gate: a request may name its agent either way.
        self.agent_aliases: Mapping[str, str] = {}
        self._lock = RLock()
        self._cov: Dict[str, Dict[str, int]] = {}
        self._targets: Dict[str, set] = {}
        self._observed: set = set()

    # ------------------------------------------------------------------ guard
    def guard(self, kind: str, target: str, *, destination_country: Optional[str] = None, recipients: Sequence[str] = (),
              personal: Optional[bool] = None, scope: Optional[GovernedScope] = None,
              require_tracked: bool = False) -> EffectPermit:
        if kind not in EFFECT_KINDS:
            raise ValueError(f"unknown effect kind {kind!r}; known: {sorted(EFFECT_KINDS)}")
        governed = EFFECT_KINDS[kind][0]
        scope = scope or _scope.get()
        mode = self._mode()
        enforce = mode == "enforce"
        self._count(kind, target, "observed")
        if require_tracked and (scope is None or not scope.auth_id or self._reassessment is None or not enforce):
            self._refuse(kind, target, "GOV-FX-01", "tracked_enforcement_required", scope, "denied")
        if scope is None:
            if not governed:
                self._count(kind, target, "low_risk")
                return EffectPermit(kind, target, None, mode, "low_risk")
            if enforce:
                self._refuse(kind, target, "GOV-FX-01", "effect_outside_any_governed_scope", None, "denied")
            self._count(kind, target, "unscoped_would_block")
            if mode == "observe":
                self._record_observed(kind, target)
            return EffectPermit(kind, target, None, mode, "would_block" if mode == "observe" else "unguarded_mode_off")
        # Scoped: inherit the authorisation, but prove it still holds *now* and that this effect stays inside it.
        context = scope.ctx
        if scope.auth_id and self._reassessment is not None:
            try:
                lease = self._reassessment.check(scope.auth_id)
            except AuthorizationRevoked as exc:
                self._count(kind, target, "denied_lease")
                self._record(self._deny(kind, target, "GOV-FX-01", f"authorisation_{exc.state}", scope))
                raise
            reason = self._not_bound(scope, lease, require_tracked, recipients)
            if reason:
                self._refuse(kind, target, "GOV-FX-02", reason, scope, "denied_scope")
            if context is not None and context is not lease.ctx and context.fingerprint() != lease.fingerprint:
                self._count(kind, target, "context_replaced")
            context = lease.ctx
        elif governed and enforce:
            # Nothing can prove that this authorisation exists or still holds.
            self._count(kind, target, "denied_lease")
            self._record(self._deny(kind, target, "GOV-FX-01", "authorisation_not_tracked", scope))
            raise AuthorizationRevoked("-", "missing", "scope carries no tracked authorisation")
        if governed and self._conditions is not None and scope.auth_id and mode != "off":
            try:
                self._conditions.runtime_gate(scope.auth_id, kind, target)
            except GovernanceDenied as exc:
                self._count(kind, target, "denied_condition")
                if enforce:
                    self._record(exc.decision)
                    raise
        if governed and context is not None:
            reason = self._outside_authorised_scope(context, kind, target, destination_country, recipients, personal, enforce)
            if reason:
                self._refuse(kind, target, "GOV-FX-02", reason, scope, "denied_scope")
        self._count(kind, target, "scoped")
        return EffectPermit(kind, target, scope.auth_id, mode, "scoped")

    def _not_bound(self, scope: GovernedScope, lease: Lease, tracked: bool, recipients: Sequence[str]) -> Optional[str]:
        """Is this scope the one the lease was issued for?"""
        if scope.decision.request_id != lease.request_id or scope.decision.context_fingerprint != lease.fingerprint:
            return "effect_outside_tracked_context"
        named = lease.ctx.agent_id
        if named is None:
            if tracked:
                return "effect_outside_tracked_context"
            with self._lock:  # the request named no agent: the first one to act on it is the only one that may
                named = lease.bound_agent = lease.bound_agent or scope.agent
        if self._agent(named) != self._agent(scope.agent):
            return "authorisation_belongs_to_another_agent"
        if tracked and not set(map(str, recipients)) <= set(lease.ctx.recipients):
            return "effect_outside_tracked_context"
        return None

    def _agent(self, name: str) -> str:
        return self.agent_aliases.get(name, name)

    def _outside_authorised_scope(self, ctx: ProcessingContext, kind: str, target: str, destination: Optional[str],
                                  recipients: Sequence[str], personal: Optional[bool], enforce: bool) -> Optional[str]:
        from .processing_context import PERSONAL_DATA_CLASSES

        is_personal = personal is True or ctx.effective_data_class in PERSONAL_DATA_CLASSES
        if personal is False and is_personal:
            self._count(kind, target, "personal_claim_ignored")
        dest = (destination or "").strip().upper()
        recipients = [str(r) for r in recipients]
        host = _host_of(target) if kind in DISCLOSURE_KINDS else ""
        known = self._endpoints.get(host)
        if known:
            country, owner = str(known.get("country") or "").strip().upper(), known.get("recipient")
            if country and dest and dest != country:
                return "effect_destination_contradicts_registered_endpoint"
            dest = country or dest
            if owner and str(owner) not in recipients:
                recipients.append(str(owner))
        if not is_personal:
            return None
        if dest:
            authorised = (ctx.destination_country or "").strip().upper()
            if authorised and dest != authorised:
                return "effect_destination_differs_from_authorised_destination"
            if not authorised and dest not in self._eea:
                return "effect_destination_outside_eea_not_authorised"
        if recipients and not set(recipients) <= set(ctx.recipients):
            return "effect_recipient_not_authorised"
        if kind in DISCLOSURE_KINDS and not dest and not recipients and not _is_loopback(host):
            if enforce:
                return "effect_destination_not_declared"
            self._count(kind, target, "undeclared_destination_would_block")
        return None

    # ------------------------------------------------------------------ refusals and their record
    def _deny(self, kind: str, target: str, rule: str, reason: str, scope: Optional[GovernedScope] = None) -> ProcessingDecision:
        return ProcessingDecision(scope.decision.request_id if scope else new_id("gov_req"), Decision.BLOCK,
                                  (RuleResult(rule, Decision.BLOCK, f"{reason}:{kind}", ("GDPR Art. 25", "GDPR Art. 32")),),
                                  scope.decision.policy_version if scope else "", scope.decision.context_fingerprint if scope else "")

    def _refuse(self, kind: str, target: str, rule: str, reason: str, scope: Optional[GovernedScope], counter: str) -> None:
        self._count(kind, target, counter)
        decision = self._deny(kind, target, rule, reason, scope)
        self._record(decision)
        raise GovernanceDenied(decision)

    def _record(self, decision: ProcessingDecision) -> None:
        if self._recorder is None:
            return
        try:
            self._recorder(decision)
        except Exception as exc:  # the refusal stands, recorded or not
            logger.error("An effect-boundary decision could not be recorded: %s", type(exc).__name__)

    def _record_observed(self, kind: str, target: str) -> None:
        """Observation is only a posture if it leaves a trace: one durable entry per kind and target in this process."""
        with self._lock:
            if (kind, target) in self._observed or len(self._observed) >= 1000:
                return
            self._observed.add((kind, target))
        logger.warning("Governance (observe): %s effect outside any governed scope would be blocked", kind)
        self._record(self._deny(kind, target, "GOV-FX-01", "observed_not_blocked_effect_outside_any_governed_scope"))

    def _count(self, kind: str, target: str, what: str) -> None:
        with self._lock:
            row = self._cov.setdefault(kind, {})
            row[what] = row.get(what, 0) + 1
            targets = self._targets.setdefault(kind, set())
            if len(targets) < 200:
                targets.add(target)

    def coverage(self) -> Dict[str, Any]:
        """RUNTIME evidence: what the boundary actually saw in this process (counters reset on restart)."""
        with self._lock:
            kinds = {k: {**v, "targets": sorted(self._targets.get(k, ()))} for k, v in sorted(self._cov.items())}
        return {"basis": "runtime observation in this process; says nothing about code paths that never ran", "mode": self._mode(), "kinds": kinds}


# ---------------------------------------------------------------------- composition with the existing CommandGateway
class GovernanceCommandAuthority:
    """``Authority`` for ``CommandGateway`` that *wraps* the deployment's own authority.

    The inner authority still resolves identity and permissions (deny by default). Governance then checks the lease of the
    ambient scope and the effect's regulatory fit. A denial from either side is a denial; governance can only restrict.
    """

    def __init__(self, inner: Any, boundary: EffectBoundary, *, kind_for: Callable[[Any], str] = lambda capability: "command"):
        if not callable(getattr(inner, "authorize", None)):
            raise TypeError("inner authority must expose authorize(request_context, command, capability)")
        self._inner, self._boundary, self._kind_for = inner, boundary, kind_for

    def authorize(self, request_context: Any, command: Any, capability: Any) -> Any:
        decision = self._inner.authorize(request_context, command, capability)
        if not getattr(decision, "allowed", False):
            return decision
        effect = getattr(capability, "effect", "external")
        kind = "read_internal" if effect == "read" else self._kind_for(capability)
        try:
            self._boundary.guard(kind, str(getattr(command, "operation", "command")))
        except (GovernanceDenied, AuthorizationRevoked) as exc:
            return type(decision)(False, getattr(decision, "principal_id", ""), f"governance:{type(exc).__name__}")
        return decision


# ---------------------------------------------------------------------- process-wide installation (like the agent gate)
_lock = RLock()
_boundary: Optional[EffectBoundary] = None


def install_effect_boundary(boundary: Optional[EffectBoundary]) -> None:
    global _boundary
    with _lock:
        _boundary = boundary


def installed_effect_boundary() -> Optional[EffectBoundary]:
    with _lock:
        return _boundary


def guard_effect(kind: str, target: str, **kwargs: Any) -> Optional[EffectPermit]:
    """Call at a real side-effect site, immediately before acting. Without an installed boundary it is a no-op under the observation
    profile; under the production profile a governed effect is refused, because nothing can say that it is authorised."""
    boundary = installed_effect_boundary()
    if boundary is not None:
        return boundary.guard(kind, target, **kwargs)
    from .enforcement_profile import production_active

    if production_active():
        return EffectBoundary(None, mode_provider=lambda: "enforce").guard(kind, target, **kwargs)
    return None


# ---------------------------------------------------------------------- STATIC evidence
_SITE_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "subprocess": ("subprocess.run", "subprocess.Popen", "subprocess.check_output", "subprocess.check_call", "subprocess.call", "os.system"),
    "network_outbound": ("requests.get", "requests.post", "requests.put", "requests.delete", "requests.request", "urlopen",
                         "urllib.request.urlopen", "httpx.get", "httpx.post"),
}


def _dotted(node: ast.AST) -> str:
    parts: List[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def scan_effect_sites(root: Path, *, skip: Sequence[str] = ("governance", "tests", "__pycache__", "venv")) -> Dict[str, Any]:
    """STATIC evidence: every subprocess / outbound-network call site under ``root`` and whether the enclosing function also
    calls ``guard_effect`` (or composes ``GovernanceCommandAuthority``). It proves a guard is *written*, not that it *ran*;
    pair it with ``EffectBoundary.coverage()`` for runtime evidence."""
    sites: List[Dict[str, Any]] = []
    root = Path(root)
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if any(part in skip for part in rel.parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
            guarded = any(_dotted(c.func).endswith("guard_effect") for c in calls)
            for call in calls:
                name = _dotted(call.func)
                for kind, patterns in _SITE_PATTERNS.items():
                    if any(name == p or name.endswith("." + p) for p in patterns):
                        sites.append({"file": rel.as_posix(), "function": fn.name, "line": call.lineno, "kind": kind, "call": name, "guarded": guarded})
    # a function nested in another function is walked twice; keep one record per call site
    unique = {(s["file"], s["line"], s["call"]): s for s in sites}
    ordered = sorted(unique.values(), key=lambda s: (s["file"], s["line"]))
    unguarded = [s for s in ordered if not s["guarded"]]
    return {
        "basis": "static analysis of call sites; evidence that a guard is written next to the effect, not proof it executes",
        "sites": ordered,
        "summary": {"sites": len(ordered), "guarded": len(ordered) - len(unguarded), "unguarded": len(unguarded)},
        "unguarded": unguarded,
    }

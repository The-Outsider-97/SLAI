"""``GovernanceCore``: the stdlib-only composition of every mandatory governance component.

Agents, applications and tests that need a regulatory decision use this class
(directly or via ``GovernanceAgent``). It deliberately has no dependency on
``BaseAgent``/torch so enforcement keeps working when optional analytics (or
other agents) are unavailable - that is the "degraded but still enforcing" rule.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import time

from pathlib import Path
from threading import RLock
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

from .classification_evidence import ClassificationAuthority, ClassificationError
from .compliance_engine import ComplianceEngine, DeploymentProfile
from .human_oversight import OversightManager
from .incident_registry import IncidentKind, IncidentRegistry
from .lawful_basis import ConsentProvider, RestrictionProvider
from .effect_boundary import EffectBoundary
from .enforcement_profile import Posture, resolve_posture
from .policy_engine import EEA, PolicyEngine, TransferPolicy
from .conditions import ConditionManager
from .reassessment import ChangeBus, Lease, ReassessmentEngine, ReassessmentReport
from .policy_registry import CapabilityRegistry, PolicyRegistry
from .processing_context import (
    Confidentiality,
    DataClass,
    Decision,
    GovernanceDenied,
    Operation,
    ProcessingContext,
    ProcessingDecision,
    fingerprint,
)
from .processing_registry import ProcessingRegistry
from .regulatory_context import AuthorizationGrant, GrantAuthority, GrantError, derive_key
from .incident_bridge import IncidentIntake
from .learning_governance import LearningDeletionAdapter, LearningRegistry
from .privacy_dashboard import PrivacyDashboard
from .privacy_ledger import PrivacyLedger
from .subject_rights import SubjectRights
from .transparency import TransparencyMarker
from .regulatory_evidence import EvidenceStore
from .regulatory_reporting import RegulatoryReporter
from .adaptive import AdaptiveGovernance
from .coordination import Coordinator
from .risk_classification import ProfileRegistry, RiskTier
from .utils.identity import IdentityAuthority
from .utils.store import open_db

__all__ = ["GovernanceCore", "MASTER_KEY_ENV", "MASTER_KEY_FILE_ENV"]

MASTER_KEY_ENV = "SLAI_GOVERNANCE_MASTER_KEY"
MASTER_KEY_FILE_ENV = "SLAI_GOVERNANCE_MASTER_KEY_FILE"

_instances: Dict[str, "GovernanceCore"] = {}
_instances_lock = RLock()


def load_master_key(env: Optional[Mapping[str, str]] = None) -> Optional[bytes]:
    """Key comes from the environment or a key file; it is never generated or stored here."""
    env = os.environ if env is None else env
    raw = env.get(MASTER_KEY_ENV)
    if not raw and env.get(MASTER_KEY_FILE_ENV):
        try:
            raw = Path(env[MASTER_KEY_FILE_ENV]).read_text(encoding="utf-8").strip()
        except OSError:
            raw = None
    if not raw:
        return None
    try:
        key: Optional[bytes] = base64.b64decode(raw, validate=True)
    except ValueError:
        key = None
    if key is None or len(key) < 32:
        # Not base64, or base64 that decodes to < 32 bytes (a 40-character alphanumeric passphrase is "valid base64" yet
        # decodes to 30 bytes): use the text itself rather than silently reporting "no key".
        key = raw.encode("utf-8")
    return key if len(key) >= 32 else None


class GovernanceCore:
    def __init__(
        self,
        state_dir: Union[str, Path],
        *,
        master_key: Optional[bytes] = None,
        config: Optional[Mapping[str, Any]] = None,
        consent: Optional[ConsentProvider] = None,
        restrictions: Optional[RestrictionProvider] = None,
        release_gate: Optional[Callable[[str], bool]] = None,
        clock: Callable[[], float] = time.time,
    ):
        cfg = dict(config or {})
        self.config = cfg
        self.state_dir = Path(state_dir).resolve()
        self._clock = clock
        key = master_key if master_key is not None else load_master_key()
        self.key_configured = bool(key and len(key) >= 32)

        self.identity = IdentityAuthority(derive_key(key, "identity") if self.key_configured else None)
        self.classification = ClassificationAuthority(
            derive_key(key, "classification") if self.key_configured else None,
            path=self.state_dir / "classification.db",
            min_confidence=float(cfg.get("classification_min_confidence", 0.85)),
            ttl=float(cfg.get("classification_ttl_seconds", 900.0)),
            attestation_roles=cfg.get("classification_attestation_roles", ("dpo", "governance_admin", "classification_authority")),
            clock=clock,
        )
        self.policies = PolicyRegistry()
        self.capabilities = CapabilityRegistry()
        self.profiles = ProfileRegistry(
            path=self.state_dir / "profiles.db", key=derive_key(key, "profiles") if self.key_configured else None, authority=self.identity,
            authorised_roles=cfg.get("profile_admin_roles", ("ai_governance_officer", "dpo", "governance_admin")),
            require_authorization=True, clock=clock)
        self.activities = ProcessingRegistry(self.state_dir / "processing.db")
        self.oversight = OversightManager(
            self.state_dir / "oversight.db",
            qualified_roles=cfg.get("qualified_roles", ("oversight_reviewer", "dpo", "governance_admin")),
            emergency_roles=cfg.get("emergency_roles", ("safety_officer", "governance_admin")),
            min_review_seconds=float(cfg.get("min_review_seconds", 5.0)),
            max_approval_ttl=float(cfg.get("max_approval_ttl_seconds", 3600.0)),
            authority=self.identity,
        )
        self.oversight.set_environment_binding(self._environment_binding)
        # Approvals persisted under another binding version cannot be proven to match any request: revoke + log them.
        self.migration_report = {"approvals_invalidated": self.oversight.invalidate_incompatible(now=clock()),
                                 "profiles_recovered": dict(self.profiles.recovery)}
        self.grants = GrantAuthority(
            self.policies,
            master_key=key if self.key_configured else None,
            path=self.state_dir / "grants.db",
            max_ttl=float(cfg.get("grant_ttl_seconds", 900.0)),
            max_delegation_depth=int(cfg.get("max_delegation_depth", 2)),
        )
        self.evidence = EvidenceStore(self.identity, path=self.state_dir / "evidence.db", master_key=key if self.key_configured else None)
        self.incidents = IncidentRegistry(
            self.state_dir / "incidents.db", authorised_roles=cfg.get("authorised_reporter_roles", ("dpo", "authorised_reporter"))
        )
        self.incident_intake = IncidentIntake(self.incidents)
        self.compliance = ComplianceEngine(
            self.evidence, independent_producers=cfg.get("independent_evidence_producers", ("verification_agent", "ci_pipeline"))
        )
        self.reporter = RegulatoryReporter()
        self.conditions = ConditionManager(
            path=self.state_dir / "conditions.db", authority=self.identity, evidence=self.evidence, activities=self.activities,
            clock=clock, terminate=lambda auth_id, reason: self.reassessment.terminate(auth_id, reason))
        self.engine = PolicyEngine(
            policies=self.policies, activities=self.activities, capabilities=self.capabilities, profiles=self.profiles,
            oversight=self.oversight, identity=self.identity, consent=consent, restrictions=restrictions,
            transfers=TransferPolicy(), release_gate=release_gate, clock=clock, classification=self.classification,
            conditions=self.conditions,
        )
        self.coordinator = Coordinator(
            epoch=lambda: self.changes.epoch, policy_version=self.policies.active_version,
            high_risk=lambda c: bool((cl := self.profiles.classification(c.ai_system_id)) and cl.tier is RiskTier.HIGH_RISK), clock=clock)
        acfg = dict(cfg.get("adaptive") or {})
        self.adaptive = AdaptiveGovernance(
            path=self.state_dir / "adaptive.db", key=derive_key(key, "adaptive") if self.key_configured else None, authority=self.identity,
            mode=str(acfg.pop("mode", "shadow")), clock=clock,
            bucket_of=None, **{k: v for k, v in acfg.items() if k in (
                "min_samples", "min_sources", "max_per_source", "max_per_source_per_hour", "escalate_threshold", "min_validation",
                "max_false_positive_rate", "max_escalation_rate", "drift_tolerance", "min_live_outcomes")})
        self.engine.add_rule(self.adaptive.rule)  # advisory only: can emit REVIEW_REQUIRED, never relax anything
        self.ledger = PrivacyLedger(
            self.state_dir / "privacy.db",
            tombstone_salt=derive_key(key, "tombstone") if self.key_configured else b"unconfigured-" + b"x" * 19,
        )
        self.learning = LearningRegistry(
            self.state_dir / "learning.db",
            digest_salt=derive_key(key, "learning-digest") if self.key_configured else b"unconfigured-" + b"y" * 19,
        )
        self.rights = SubjectRights(self.state_dir / "rights.db", processing_info=self._processing_information)
        self.dashboard = PrivacyDashboard(self.identity, self.ledger, self.rights, self.activities)
        self.transparency = TransparencyMarker(derive_key(key, "transparency") if self.key_configured else None)
        # Erasure must reach the learning pipeline: it opens model impacts that block completion until remediated.
        self.ledger.register_adapter(LearningDeletionAdapter(self.learning))
        # The durable ledger is the default authority for consent/restriction state (audit 4.2);
        # an explicitly supplied provider still wins (tests, migration).
        if consent is None:
            consent = self.ledger.provider()
        if restrictions is None:
            restrictions = self.ledger.provider()
        self.engine.consent, self.engine.restrictions = consent, restrictions
        self._consent = consent
        self._restrictions = restrictions
        # ---- runtime reassessment and side-effect boundary (one shared change bus; no second source of truth)
        self.posture: Posture = resolve_posture(cfg)
        self._enforcement_mode = self.posture.gate_mode
        self.changes = ChangeBus()
        self.reassessment = ReassessmentEngine(
            self.engine.evaluate, path=self.state_dir / "reassessment.db", backs_approval=self.oversight.backs,
            lease_ttl=float(cfg.get("lease_ttl_seconds", 300.0)), max_leases=int(cfg.get("max_active_leases", 20000)), clock=clock,
            on_foreign_change=self.changes.bump)
        self.changes.subscribe(self.reassessment.notify)
        self.effects = EffectBoundary(self.reassessment, mode_provider=lambda: self.enforcement_mode, eea=EEA, conditions=self.conditions,
                                      endpoints=cfg.get("effect_endpoints"), recorder=self._record)
        for source in (self.ledger, self.oversight, self.grants, self.policies, self.profiles, self.activities, self.classification, self.incidents,
                       self.conditions):
            source.on_change = self.changes.publish
        self._decisions = open_db(self.state_dir / "decisions.db")
        self._decisions.execute(
            "CREATE TABLE IF NOT EXISTS decisions (seq INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL, "
            "fingerprint TEXT NOT NULL, decision TEXT NOT NULL, rules TEXT NOT NULL, policy_version TEXT NOT NULL, at REAL NOT NULL)"
        )
        self._migrate_decisions()
        self._lock = RLock()
        self._closed = False
        # A ruleset change since the profiles were last classified is applied now, as a new recorded version (and a change event).
        self.migration_report["profiles_reclassified"] = self.reclassify_profiles() if self.key_configured else []

    # ------------------------------------------------------------------ enforcement posture
    @property
    def enforcement_mode(self) -> str:
        """``off`` | ``observe`` | ``enforce``: one value for the agent gate and the effect boundary."""
        return self._enforcement_mode

    @enforcement_mode.setter
    def enforcement_mode(self, value: str) -> None:
        if self.posture.production and value != "enforce":
            raise PermissionError("the production profile does not allow enforcement to be weakened at run time")
        self._enforcement_mode = value

    def adopt_posture(self, posture: Posture) -> None:
        """A core shared by several agents takes the strictest posture any of them was started with."""
        if posture.production or not self.posture.production:
            self.posture = posture
            self._enforcement_mode = posture.gate_mode

    @property
    def closed(self) -> bool:
        return self._closed

    def _migrate_decisions(self) -> None:
        """Schema 2 records why (rule reasons), not only which rules. Checked inside the write transaction: processes share the file."""
        self._decisions.execute("BEGIN IMMEDIATE")
        try:
            if "reasons" not in {row[1] for row in self._decisions.execute("PRAGMA table_info(decisions)")}:
                self._decisions.execute("ALTER TABLE decisions ADD COLUMN reasons TEXT")
        except BaseException:
            self._decisions.execute("ROLLBACK")
            raise
        self._decisions.execute("COMMIT")

    def _system_admin(self) -> Any:
        """Short-lived internal identity for actions governance itself performs (bootstrap, ruleset re-classification)."""
        return self.identity.verify(self.identity.issue("governance:system", None, actor_type="service", roles=("governance_admin",), ttl_seconds=60.0))

    def bootstrap_profiles(self, entries: Any) -> Dict[str, Any]:
        """Seed regulatory profiles from deployment configuration. Idempotent: unchanged content creates no new version."""
        from .risk_classification import _profile_from_json

        entries = list(entries or ())
        if not entries:
            return {"registered": [], "errors": []}
        if not self.key_configured:
            # Without a signing key no profile can be registered. The gate still starts, and health reports the missing key.
            return {"registered": [], "errors": ["identity_signing_key_not_configured"]}
        admin, registered, errors = self._system_admin(), [], []
        for entry in entries:
            try:
                profile = _profile_from_json(json.dumps(dict(entry)))
                self.profiles.register(profile, admin, "configuration bootstrap")
                registered.append(profile.system_id)
            except Exception as exc:
                errors.append(f"{(entry or {}).get('system_id', '?') if isinstance(entry, Mapping) else '?'}:{type(exc).__name__}")
        return {"registered": registered, "errors": errors}

    def reclassify_profiles(self) -> list:
        """After a ruleset (RULESET_VERSION) change: re-run classification and record a new version where the outcome changed."""
        return self.profiles.reclassify(self._system_admin(), "ruleset_change")

    def _environment_binding(self, ctx: ProcessingContext) -> Dict[str, Any]:
        """Regulatory facts an approval is conditional on: the policy set and the registered profile of the AI system."""
        return {"policy_version": self.policies.active_version(), "profile": self.profiles.binding(ctx.ai_system_id)}

    # ------------------------------------------------------------------ singleton access
    @classmethod
    def shared(cls, state_dir: Union[str, Path], **kwargs: Any) -> "GovernanceCore":
        """One core per state directory per process: no duplicate initialisation or divergent state."""
        key = str(Path(state_dir).resolve())
        with _instances_lock:
            inst = _instances.get(key)
            if inst is None:
                inst = _instances[key] = cls(state_dir, **kwargs)
            return inst

    @classmethod
    def reset_shared(cls) -> None:
        """Close shared cores at shutdown/reset; callers must first quiesce their users."""
        with _instances_lock:
            errors = []
            for instance in list(_instances.values()):
                try:
                    instance.close()
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise RuntimeError("Failed to close one or more shared governance cores") from errors[0]

    # ------------------------------------------------------------------ providers (wired by the privacy ledger)
    def attach_providers(self, *, consent: Optional[ConsentProvider] = None, restrictions: Optional[RestrictionProvider] = None) -> None:
        if consent is not None:
            self.engine.consent = self._consent = consent
        if restrictions is not None:
            self.engine.restrictions = self._restrictions = restrictions

    # ------------------------------------------------------------------ decisions
    def review_queue(self, *, now: Optional[float] = None) -> list:
        """Open human reviews in priority order (advisory ordering only; see ``decision_intel``)."""
        from .decision_intel import rank
        t = self._clock() if now is None else now
        return rank(self.oversight.pending(now=t), now=t)

    def decision_analytics(self) -> Dict[str, Any]:
        from .decision_intel import analytics
        return analytics(self)

    def record_outcome(self, ctx: ProcessingContext, label: str, recorder: Any, *, evidence_ref: str, requester: Optional[str] = None) -> bool:
        """Record a verified post-hoc label for a request (did it warrant human review?). See ``adaptive``."""
        return self.adaptive.record_outcome(self.engine.resolve(ctx), label, recorder, evidence_ref=evidence_ref, requester=requester)

    def authorize_coordinated(self, ctx: ProcessingContext, invoke: Any, *, payload: Any = None, requester: Optional[str] = None) -> ProcessingDecision:
        """Authorise ``ctx`` after consulting only the specialists whose findings could still change the outcome.

        ``invoke(name, action, request) -> report`` is the governed call into the specialist agent. A preliminary
        evaluation decides *whether* anyone needs to be asked (a refused request asks nobody); the findings then join
        the real evaluation, where they can only restrict. The engine runs twice for coordinated requests by design.
        """
        resolved = self.engine.resolve(ctx)
        preliminary = self.engine.evaluate(ctx)
        try:
            outcome = self.coordinator.coordinate(resolved, preliminary.decision, invoke, payload=payload, requester=requester)
        except Exception as exc:  # coordination failure must never relax anything
            return self.authorize(ctx, precondition_failure=("GOV-COORD-03", f"coordination_error:{type(exc).__name__}"))
        return self.authorize(ctx, coordination=outcome)

    def authorize(self, ctx: ProcessingContext, *, precondition_failure: Optional[tuple[str, str]] = None, coordination: Any = None) -> ProcessingDecision:
        """Evaluate and record the final decision; consume approval only after all preconditions pass.

        A caller at a trusted execution boundary may supply a failed precondition
        (rule id, reason). It can only make a decision more restrictive.
        """
        since = self.reassessment.position()  # before any fact is read: see ReassessmentEngine.confirm
        extra: tuple = ()
        if coordination is not None:
            from .processing_context import RuleResult
            if coordination.request_fingerprint != self.engine.resolve(ctx).fingerprint():
                extra = (RuleResult("GOV-COORD-05", Decision.BLOCK, "coordination_evidence_not_bound_to_this_request", ("AI Act Art. 14",)),)
            else:
                extra = tuple(coordination.results)
        decision = self.engine.evaluate(ctx, extra)
        if precondition_failure is not None:
            decision = self._deny(ctx, decision, *precondition_failure)
        if decision.allowed:
            # Single-use classification evidence is consumed only for an operation that can proceed, and atomically:
            # a replayed token loses the race and the request is quarantined instead of silently reusing it.
            evidence_id = decision.classification_evidence_id
            if evidence_id and not self.classification.consume(evidence_id, now=self._clock()):
                decision = self._deny(ctx, decision, "GOV-CLS-02", "classification_evidence_replayed_or_superseded", quarantine=True)
        if decision.allowed:
            for control in decision.conditions:
                if control.startswith("consume_approval:"):
                    try:
                        self.oversight.consume(control.split(":", 1)[1], ctx, now=self._clock())
                    except Exception:
                        decision = self._deny(ctx, decision, "GOV-HO-14", "approval_consumption_failed")
        self._record(decision)
        if decision.allowed:
            consumed = next((c.split(":", 1)[1] for c in decision.conditions if c.startswith("consume_approval:")), None)
            lease = self.reassessment.track(self.engine.resolve(ctx), decision, consumed_approval=consumed)
            if not self.reassessment.confirm(lease, since):
                decision = self._deny(ctx, decision, "GOV-RVK-16", "authorisation_revoked_while_being_decided")
                self._record(decision)
                return decision
            decision = dataclasses.replace(decision, authorization_id=lease.auth_id)
            self.conditions.bind(ctx, decision, lease.auth_id, now=self._clock())
        return decision

    def notify_change(self, kind: str, key: str, detail: str = "") -> ReassessmentReport:
        """Announce a material change that no component announces by itself (key formats: see ``reassessment.dependency_keys``)."""
        self.changes.bump()
        return self.reassessment.notify(kind, key, detail)

    def authorization(self, decision: ProcessingDecision) -> Optional[Lease]:
        """The live lease behind an allowed decision; call ``.check()`` immediately before the side effect."""
        return self.reassessment.get(decision.authorization_id)

    def enforce(self, ctx: ProcessingContext, *, accept_modifications: bool = False) -> ProcessingDecision:
        decision = self.authorize(ctx)
        if decision.allowed or (accept_modifications and decision.requires_modification):
            return decision
        raise GovernanceDenied(decision)

    def issue_grant(self, ctx: ProcessingContext, decision: ProcessingDecision, **kwargs: Any) -> str:
        if ctx.identity is None:
            raise GrantError("identity_required")
        activity = self.activities.get(ctx.activity_id)
        ctx = self.engine.resolve(ctx)
        return self.grants.issue(
            ctx, decision, principal_id=ctx.identity.principal_id,
            lawful_basis=activity.basis.value if activity else None,
            special_category_condition=(activity.art9_condition.value if activity and activity.art9_condition else None),
            environment_digest=fingerprint(self._environment_binding(ctx)), now=self._clock(), **kwargs,
        )

    def verify_grant(self, token: Optional[str], ctx: Optional[ProcessingContext] = None) -> AuthorizationGrant:
        grant = self.grants.verify(token, ctx=self.engine.resolve(ctx) if ctx is not None else None, now=self._clock())
        if ctx is not None and grant.environment_digest != fingerprint(self._environment_binding(ctx)):
            raise GrantError("environment_changed", "policy set or regulatory profile changed since issuance; re-authorise")
        return grant

    # ------------------------------------------------------------------ work handed to another process
    _TRANSPORT = ("purpose", "activity_id", "subject_ids", "tenant_id", "resource", "capability", "destination_country", "recipients",
                  "ai_system_id", "ai_practices", "automated_decision", "significant_effect", "subject_is_child", "approval_id",
                  "application_id", "agent_id", "controller_id", "processor_id", "provenance_ref", "classification_evidence",
                  "data_digest", "request_id", "requested_at")

    def hand_over(self, auth_id: str, *, ttl: Optional[float] = None) -> Dict[str, Any]:
        """The authorisation behind a live lease, in a form one worker process can redeem once (see ``take_over``)."""
        lease = self.reassessment.check(auth_id)
        ctx = lease.ctx
        token = self.issue_grant(ctx, lease.decision, ttl=ttl)
        request = {name: getattr(ctx, name) for name in self._TRANSPORT}
        request.update(operation=ctx.operation.value, data_class=ctx.data_class.value, confidentiality=ctx.confidentiality.value,
                       attributes=dict(ctx.attributes), identity_token=ctx.identity.token if ctx.identity is not None else None)
        return {"grant": token, "request": request}

    def take_over(self, handed: Any) -> tuple[ProcessingDecision, ProcessingContext]:
        """Redeem ``hand_over`` output in this process. The signature, the exact request, single use, expiry and revocation are
        checked, and the request is evaluated again against the shared state: a grant alone is never enough to act."""
        if not isinstance(handed, Mapping) or not isinstance(handed.get("request"), Mapping):
            raise GrantError("missing", "no authorisation was handed over")
        raw = dict(handed["request"])
        try:
            token = raw.pop("identity_token", None)
            identity = self.identity.verify(token, expected_tenant=raw.get("tenant_id")) if token else None
            fields = {name: raw[name] for name in self._TRANSPORT if name in raw}
            for name in ("subject_ids", "recipients", "ai_practices"):
                fields[name] = tuple(fields.get(name) or ())
            ctx = ProcessingContext(operation=Operation(raw["operation"]), data_class=DataClass(raw["data_class"]),
                                    confidentiality=Confidentiality(raw["confidentiality"]), identity=identity,
                                    attributes=dict(raw.get("attributes") or {}), **fields)
        except PermissionError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise GrantError("malformed", "the handed-over request cannot be read") from exc
        grant = self.grants.redeem(handed.get("grant"), self.engine.resolve(ctx), now=self._clock())
        if grant.environment_digest != fingerprint(self._environment_binding(ctx)):
            raise GrantError("environment_changed", "policy set or regulatory profile changed since issuance; re-authorise")
        ctx = dataclasses.replace(ctx, grant_id=grant.grant_id)
        resolved = self.engine.resolve(ctx)
        granted = ProcessingDecision(ctx.request_id, Decision.ALLOW, (), grant.policy_version, resolved.fingerprint(), self._clock())
        lease = self.reassessment.track(resolved, granted, consumed_approval=ctx.approval_id)
        lease.expires_at = min(lease.expires_at, grant.authorization_expiry)
        if not self.reassessment.revalidate(lease, "taken_over_by_worker"):
            refused = self._deny(ctx, granted, "GOV-RVK-16", "handed_over_authorisation_no_longer_holds")
            self._record(refused)
            raise GovernanceDenied(refused)
        attached = tuple(f"approved_condition:{c}" for c in self.oversight.approved_conditions(ctx.approval_id)) if ctx.approval_id else ()
        decision = dataclasses.replace(lease.decision, conditions=tuple(dict.fromkeys(lease.decision.conditions + attached)),
                                       authorization_id=lease.auth_id)
        self._record(decision)
        self.conditions.bind(ctx, decision, lease.auth_id, now=self._clock())
        return decision, resolved

    # ------------------------------------------------------------------ health
    def missing_authorities(self) -> List[str]:
        """The parts without which no protected request can be decided. Cheap: no log or chain is read (``health`` does that)."""
        return [name for name, present in (
            ("identity_authority", self.identity.available), ("grant_authority", self.grants.available),
            ("classification_authority", self.classification.available and self.classification.classifier_attached),
            ("consent_provider", self._consent is not None), ("restriction_provider", self._restrictions is not None),
            ("mandatory_policies", bool(self.policies.list()))) if not present]

    def health(self) -> Dict[str, Any]:
        """Truthful readiness: 'ready' only if every mandatory dependency is operational.

        Enforcement itself never degrades to permissive; a missing dependency
        instead makes the affected requests QUARANTINE/BLOCK.
        """
        chain_ok, bad = self.evidence.verify_chain() if self.evidence.available else (False, None)
        components = {
            "identity_authority": self.identity.available,
            "grant_authority": self.grants.available,
            "classification_authority": self.classification.available,
            "evidence_signing": self.evidence.available,
            "evidence_chain_intact": chain_ok,
            "consent_provider": self._consent is not None,
            "restriction_provider": self._restrictions is not None,
            "mandatory_policies": len(self.policies.list()),
            "condition_log_intact": self.conditions.verify_log(),
            "profile_registry_intact": self.profiles.verify(),
            "adaptive_log_intact": self.adaptive.verify(),
        }
        problems = [k for k, v in components.items() if v is False]
        return {
            "enforcing": True,  # structurally non-optional
            "enforcement_profile": self.posture.report(),
            "ready": not problems,
            "status": "ready" if not problems else "degraded_enforcing",
            "problems": problems,
            "policy_version": self.policies.active_version(),
            "components": components,
            "conditions": self.conditions.summary(),
            "adaptive": self.adaptive.status(),
            "first_bad_evidence_seq": bad,
        }

    def _processing_information(self, tenant_id: str) -> Dict[str, Any]:
        """Art. 15(1)(a)-(h) information drawn from the Art. 30 register (no internal evidence fields)."""
        acts = self.activities.export_ropa()
        return {
            "purposes": sorted({p for a in acts for p in a["purposes"]}),
            "categories_of_data": sorted({str(c) for a in acts for c in a["data_categories"]}),
            "recipients": sorted({r for a in acts for r in a["recipients"]}),
            "retention_days": {a["activity_id"]: a["retention_days"] for a in acts},
            "rights": ["access", "rectification", "erasure", "restriction", "portability", "objection", "withdraw_consent", "complain_to_supervisory_authority"],
        }

    def close(self) -> None:
        """Release every owned SQLite connection; safe to call again after a successful close.

        Shutdown requires callers to stop in-flight governance work first.
        Never silently swallow a database close failure.
        """
        with _instances_lock, self._lock:
            if self._closed:
                return
            errors = []
            for part in (self.rights, self.ledger, self.learning, self.incidents, self.evidence, self.grants,
                         self.oversight, self.activities, self.classification, self.reassessment, self.conditions, self.profiles, self.adaptive, self._decisions):
                try:
                    part.close()
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise RuntimeError("Failed to close one or more governance stores") from errors[0]
            self._closed = True
            key = str(self.state_dir)
            if _instances.get(key) is self:
                del _instances[key]

    # ------------------------------------------------------------------ internals
    def _deny(self, ctx, decision: ProcessingDecision, rule_id: str, reason: str, *, quarantine: bool = False) -> ProcessingDecision:
        from .processing_context import RuleResult
        outcome = Decision.QUARANTINE if quarantine else Decision.BLOCK
        results = decision.results + (RuleResult(rule_id, outcome, reason),)
        from .policy_resolution import resolve as resolve_decision
        try:
            resolution = resolve_decision(outcome, results).to_dict()
        except Exception as exc:
            resolution = {"error": type(exc).__name__}
        return ProcessingDecision(decision.request_id, outcome, results, decision.policy_version, decision.context_fingerprint, self._clock(),
                                  classification_status=decision.classification_status, effective_data_class=decision.effective_data_class,
                                  classification_evidence_id=decision.classification_evidence_id, resolution=resolution)

    def _record(self, d: ProcessingDecision) -> None:
        from .utils.diagnostics import redact_text

        # Reasons are codes, but a few carry a value the caller chose (a practice tag): redact and bound them.
        reasons = [f"{r.rule_id}:{redact_text(str(r.reason))[:160]}" for r in d.blocking_rules]
        with self._lock:
            self._decisions.execute(
                "INSERT INTO decisions(request_id, fingerprint, decision, rules, policy_version, at, reasons) VALUES (?,?,?,?,?,?,?)",
                (d.request_id, d.context_fingerprint, d.decision.value, json.dumps([r.rule_id for r in d.results]), d.policy_version, d.decided_at,
                 json.dumps(reasons)),
            )

    def decision_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        rows = self._decisions.execute(
            "SELECT request_id, fingerprint, decision, rules, policy_version, at, reasons FROM decisions ORDER BY seq DESC LIMIT ?", (limit,)
        ).fetchall()
        return [{"request_id": r[0], "fingerprint": r[1], "decision": r[2], "rules": json.loads(r[3]), "policy_version": r[4], "at": r[5],
                 "reasons": json.loads(r[6]) if r[6] else []} for r in rows]

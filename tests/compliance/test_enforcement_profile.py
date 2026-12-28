"""GOV-030/031: one enforcement posture, and an authorisation that only covers what was authorised, for as long as it holds.

Every test uses the production classes and a real SQLite state directory. Where an effect is at stake the test performs a real one
(a file is written) right after the guard, and looks at the disk: a refused decision alone would not show that nothing happened."""
from __future__ import annotations

import dataclasses
import sqlite3
import subprocess
import sys
import textwrap
import threading
import unittest

from pathlib import Path

from src.agents.governance import enforcement_profile as profile
from src.agents.governance.agent_gate import AgentGate, governed_execution, install_gate, ungoverned_executions
from src.agents.governance.core import GovernanceCore
from src.agents.governance.delegation_guard import DelegationDenied, check_delegable, install_authorizer
from src.agents.governance.effect_boundary import governed_scope, guard_effect, install_effect_boundary
from src.agents.governance.policy_registry import Capability
from src.agents.governance.processing_context import DataClass, GovernanceDenied, LawfulBasis, Operation, ProcessingContext
from src.agents.governance.reassessment import AuthorizationRevoked, LeaseState
from src.agents.governance.regulatory_context import GrantError
from tests.compliance._fixtures import KEY, GovernanceTestCase

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION = {"enforcement_profile": "production"}


class PostureTests(unittest.TestCase):
    def test_the_shipped_settings_are_recording_and_stay_what_they_are(self):
        p = profile.resolve_posture({"enforcement_profile": "observation", "agent_gate": {"mode": "observe"}}, env={})
        self.assertEqual((p.gate_mode, p.enforce_capability_registry, p.require_for_agent_creation), ("observe", "audit", False))
        self.assertFalse(p.production)

    def test_production_overrides_every_weaker_setting_and_names_it(self):
        p = profile.resolve_posture({**PRODUCTION, "agent_gate": {"mode": "off"}, "enforce_capability_registry": False, "auto_start": False}, env={})
        self.assertEqual((p.gate_mode, p.enforce_capability_registry, p.require_for_agent_creation, p.auto_start), ("enforce", True, True, True))
        self.assertEqual(set(p.overridden), {"agent_gate.mode", "enforce_capability_registry", "require_for_agent_creation", "auto_start"})

    def test_the_environment_can_tighten_but_never_relax(self):
        self.assertTrue(profile.resolve_posture({}, env={profile.PROFILE_ENV: "production"}).production)
        self.assertTrue(profile.resolve_posture(PRODUCTION, env={profile.PROFILE_ENV: "observation"}).production)

    def test_a_typing_error_means_production(self):
        for cfg, env in (({"enforcement_profile": "prod"}, {}), ({}, {profile.PROFILE_ENV: "enforced"}), ({"enforcement_profile": True}, {})):
            self.assertTrue(profile.resolve_posture(cfg, env=env).production, (cfg, env))


class _HooksCase(GovernanceTestCase):
    """Restores the process-wide hooks, also under plain unittest (CI)."""

    def setUp(self):
        super().setUp()
        before = profile._active
        self.addCleanup(setattr, profile, "_active", before)
        for uninstall in (install_gate, install_authorizer, install_effect_boundary):
            self.addCleanup(uninstall, None)
            uninstall(None)
        self.out = Path(self._tmp.name) / "effect.txt"

    def write(self, **guard):
        """A real governed side effect."""
        self.core.effects.guard("export", str(self.out), **{"destination_country": "NL", **guard})
        self.out.write_text("exported", encoding="utf-8")

    def assertNothingWritten(self):
        self.assertFalse(self.out.exists(), "the refused effect took place")


class NothingInstalledTests(_HooksCase):
    def test_production_refuses_execution_delegation_and_effects(self):
        profile._active = profile.resolve_posture(PRODUCTION, env={})
        ran = []
        with self.assertRaises(GovernanceDenied):
            with governed_execution("reader", {}):
                ran.append("execution")
        with self.assertRaises(GovernanceDenied):
            guard_effect("subprocess", "ls")
            ran.append("effect")
        with self.assertRaises(DelegationDenied):
            check_delegable(_Agent(), target_name="reader", action="execute")
        self.assertEqual(ran, [])
        self.assertEqual(guard_effect("read_internal", "cfg").outcome, "low_risk")

    def test_observation_lets_it_run_and_counts_it(self):
        profile._active = profile.resolve_posture({}, env={})
        before = ungoverned_executions().get("ungoverned-reader", 0)
        with governed_execution("ungoverned-reader", {}):
            pass
        self.assertEqual(ungoverned_executions()["ungoverned-reader"], before + 1)

    def test_production_cannot_be_left_or_weakened(self):
        profile._active = None
        profile.activate(profile.resolve_posture(PRODUCTION, env={}))
        self.assertTrue(profile.activate(profile.resolve_posture({}, env={})).production)
        self.core.adopt_posture(profile.active_posture())
        gate = AgentGate(self.core, mode="enforce")
        for target, name in ((gate, "mode"), (self.core, "enforcement_mode")):
            for value in ("observe", "off"):
                with self.assertRaises(PermissionError):
                    setattr(target, name, value)
        with self.assertRaises(PermissionError):
            AgentGate(self.core, mode="observe")
        self.assertEqual((gate.mode, self.core.enforcement_mode), ("enforce", "enforce"))

    def test_a_closed_governance_state_stops_execution(self):
        profile._active = profile.resolve_posture(PRODUCTION, env={})
        install_gate(AgentGate(self.core, mode="enforce"))
        self.core.close()
        with self.assertRaises(GovernanceDenied):
            with governed_execution("reader", {}):
                self.fail("ran without governance")


class _Agent:
    def execute(self, task):
        return task


class CreationTests(_HooksCase):
    def setUp(self):
        super().setUp()
        self.core.capabilities.register(Capability("reader.execute", "reader", "execute", frozenset({DataClass.NON_PERSONAL})))

    def test_only_agents_with_a_registered_capability_are_created(self):
        gate = AgentGate(self.core, mode="enforce")
        gate.authorize_creation("reader")
        with self.assertRaises(GovernanceDenied):
            gate.authorize_creation("unknown")
        self.assertEqual(self.core.decision_log(1)[0]["reasons"], ["GOV-CAP-13:agent_has_no_registered_capability"])

    def test_an_emergency_stop_also_stops_creation(self):
        officer = self.human("officer", roles=("safety_officer",))
        self.core.oversight.activate_emergency("global", officer, "test of the emergency stop")
        with self.assertRaises(GovernanceDenied):
            AgentGate(self.core, mode="enforce").authorize_creation("reader")

    def test_observation_records_the_finding_and_creates(self):
        gate = AgentGate(self.core)
        gate.authorize_creation("unknown")
        self.assertEqual(gate.status()["stats"]["creations_would_be_refused"], 1)


class BindingTests(_HooksCase):
    def setUp(self):
        super().setUp()
        self.register(basis=LawfulBasis.CONTRACT)
        self.core.enforcement_mode = "enforce"
        self.request = self.ctx(agent_id="agent-a")
        self.decision = self.core.authorize(self.request)
        self.assertTrue(self.decision.allowed, self.decision)

    def test_the_authorised_effect_happens(self):
        with governed_scope("agent-a", self.decision, self.request):
            self.write()
        self.assertTrue(self.out.exists())

    def refused(self, scope, **guard):
        with scope, self.assertRaises((GovernanceDenied, AuthorizationRevoked)):
            self.write(**guard)
        self.assertNothingWritten()
        self.assertTrue(self.core.decision_log(1)[0]["reasons"][0].startswith("GOV-FX-0"), self.core.decision_log(1))

    def test_a_substituted_context_authorises_nothing(self):
        wider = dataclasses.replace(self.request, destination_country="US", recipients=("rogue",))
        self.refused(governed_scope("agent-a", self.decision, wider), destination_country="US")
        self.refused(governed_scope("agent-a", self.decision, wider), recipients=("rogue",))
        harmless = dataclasses.replace(self.request, data_class=DataClass.NON_PERSONAL)
        self.refused(governed_scope("agent-a", self.decision, harmless), destination_country="US")

    def test_calling_personal_data_harmless_changes_nothing(self):
        self.refused(governed_scope("agent-a", self.decision, self.request), destination_country="US", personal=False)
        self.assertEqual(self.core.effects.coverage()["kinds"]["export"]["personal_claim_ignored"], 1)

    def test_another_agent_cannot_use_the_authorisation(self):
        self.refused(governed_scope("agent-b", self.decision, self.request))

    def test_a_request_that_named_no_agent_belongs_to_the_first_that_uses_it(self):
        request = self.ctx()
        decision = self.core.authorize(request)
        with governed_scope("agent-a", decision, request):
            self.core.effects.guard("file_write", "x")
        self.refused(governed_scope("agent-b", decision, request))

    def test_a_decision_with_a_borrowed_lease_is_refused(self):
        other = self.ctx(agent_id="agent-a", purpose="advertising")
        blocked = self.core.authorize(other)
        self.assertFalse(blocked.allowed)
        forged = dataclasses.replace(self.decision, request_id=blocked.request_id, context_fingerprint=blocked.context_fingerprint)
        self.refused(governed_scope("agent-a", forged, other))

    def test_missing_destination_is_refused_unless_configuration_knows_the_host(self):
        self.refused(governed_scope("agent-a", self.decision, self.request), destination_country=None)
        fx = self.core.effects
        fx._endpoints = {"hooks.example.org": {"country": "NL"}, "us.example.org": {"country": "US"}, "rogue.example.org": {"country": "NL", "recipient": "rogue"}}
        with governed_scope("agent-a", self.decision, self.request):
            self.assertEqual(fx.guard("network_outbound", "hooks.example.org:443").outcome, "scoped")
            self.assertEqual(fx.guard("network_outbound", "127.0.0.1:8080").outcome, "scoped")
            for target, claim in (("us.example.org", None), ("us.example.org", "NL"), ("rogue.example.org", None), ("elsewhere.example.org", None)):
                with self.assertRaises(GovernanceDenied, msg=(target, claim)):
                    fx.guard("network_outbound", target, destination_country=claim)

    def test_an_expired_authorisation_and_one_that_is_finished(self):
        lease = self.core.authorization(self.decision)
        lease.expires_at = 0
        self.refused(governed_scope("agent-a", self.decision, self.request))
        request = self.ctx(agent_id="agent-a")
        decision = self.core.authorize(request)
        self.core.reassessment.complete(decision.authorization_id)
        self.refused(governed_scope("agent-a", decision, request))

    def test_evidence_must_cover_the_data_the_agent_receives(self):
        self.core.capabilities.register(Capability("reader.execute", "reader", "execute", frozenset({DataClass.NON_PERSONAL})))
        data, who = {"value": 42}, self.ident()
        cls = self.core.classification
        ctx = ProcessingContext(Operation.EXECUTE, "analysis", data_class=DataClass.NON_PERSONAL, identity=who, tenant_id="tenant-a",
                                classification_evidence=cls.classify(data, purpose="analysis", tenant_id="tenant-a", identity=who, single_use=False),
                                data_digest=cls.digest(data))
        gate = AgentGate(self.core, mode="enforce")
        self.assertTrue(gate.before("reader", {**data, "governance_context": ctx}).allowed)
        with self.assertRaises(GovernanceDenied):
            gate.before("reader", {**data, "name": "Jan Jansen", "governance_context": ctx})


class RevocationTests(_HooksCase):
    def setUp(self):
        super().setUp()
        self.register(basis=LawfulBasis.CONSENT)
        self.core.attach_providers(consent=self.core.ledger.provider(), restrictions=self.core.ledger.provider())
        self.core.ledger.record_consent("tenant-a", "subj-1", "document_editing", explicit=False, notice_version="v1", evidence_ref="e1")
        self.core.enforcement_mode = "enforce"

    def withdraw(self, core=None):
        (core or self.core).ledger.withdraw_consent("tenant-a", "subj-1", "document_editing", evidence_ref="w1")

    def test_a_withdrawal_while_the_decision_is_made_is_not_lost(self):
        track = self.core.reassessment.track

        def withdrawn_first(*args, **kwargs):
            self.withdraw()  # after the facts were read, before the lease exists
            return track(*args, **kwargs)

        self.core.reassessment.track = withdrawn_first
        decision = self.core.authorize(self.ctx())
        self.assertFalse(decision.allowed)
        self.assertIsNone(decision.authorization_id)
        self.assertEqual(self.core.decision_log(1)[0]["reasons"][-1], "GOV-RVK-16:authorisation_revoked_while_being_decided")

    def test_an_unrelated_change_while_the_decision_is_made_does_not_matter(self):
        track = self.core.reassessment.track

        def unrelated(*args, **kwargs):
            self.core.notify_change("restriction", "subject:tenant-a:somebody-else")
            return track(*args, **kwargs)

        self.core.reassessment.track = unrelated
        self.assertTrue(self.core.authorize(self.ctx()).allowed)
        self.assertEqual(self.core.reassessment.stats["evaluations"], 0)

    def test_an_older_evaluation_never_revives_a_cancelled_authorisation(self):
        decision = self.core.authorize(self.ctx())
        evaluate, calls = self.core.reassessment._evaluate, []

        def overtaken(ctx):
            result = evaluate(ctx)  # favourable: consent still stands
            calls.append(1)
            if len(calls) == 1:
                t = threading.Thread(target=self.withdraw)
                t.start()
                t.join()
            return result

        self.core.reassessment._evaluate = overtaken
        report = self.core.notify_change("policy_changed", "policy")
        self.assertEqual(report.cancelled, (decision.authorization_id,))
        self.assertEqual(self.core.authorization(decision).state, LeaseState.CANCELLED)

    def test_finishing_during_a_reassessment_stays_finished(self):
        decision = self.core.authorize(self.ctx())
        evaluate = self.core.reassessment._evaluate
        self.core.reassessment._evaluate = lambda ctx: (self.core.reassessment.complete(decision.authorization_id), evaluate(ctx))[1]
        self.core.notify_change("policy_changed", "policy")
        self.assertEqual(self.core.authorization(decision).state, LeaseState.COMPLETED)

    def test_no_effect_starts_after_a_concurrent_withdrawal_returned(self):
        """Eight writers against one withdrawal, 15 rounds: every file must have been authorised before the withdrawal returned."""
        authorised = 0
        for round_no in range(15):
            self.core.ledger.record_consent("tenant-a", "subj-1", "document_editing", explicit=False, notice_version="v1", evidence_ref=f"r{round_no}")
            request = self.ctx(agent_id="agent-a", resource=f"r{round_no}")
            decision = self.core.authorize(request)
            revoked, late, done = threading.Event(), [], []
            start = threading.Barrier(9)

            def writer(n):
                with governed_scope("agent-a", decision, request):
                    start.wait()
                    for i in range(200):
                        after = revoked.is_set()  # read before the check: if set, the withdrawal had already returned
                        try:
                            self.core.effects.guard("file_write", "x")
                        except AuthorizationRevoked:
                            return
                        (late if after else done).append((n, i))

            threads = [threading.Thread(target=writer, args=(n,)) for n in range(8)]
            [t.start() for t in threads]
            start.wait()
            self.withdraw()
            revoked.set()
            [t.join() for t in threads]
            self.assertEqual(late, [], f"round {round_no}")
            authorised += len(done)
        self.assertGreater(authorised, 0, "no effect ran before a withdrawal, so nothing was compared")

    def run_process(self, body):
        code = f"import sys; sys.path.insert(0, {str(ROOT)!r})\nfrom tests.compliance._fixtures import KEY\n" \
               f"from src.agents.governance.core import GovernanceCore\ncore = GovernanceCore({self._tmp.name!r}, master_key=KEY)\n" \
               + textwrap.dedent(body) + "\ncore.close()\n"
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return done.stdout.strip()

    WITHDRAW = 'core.ledger.withdraw_consent("tenant-a", "subj-1", "document_editing", evidence_ref="w1")'

    def test_a_withdrawal_in_another_process_stops_the_effect_here(self):
        request = self.ctx(agent_id="agent-a")
        decision = self.core.authorize(request)
        self.run_process(self.WITHDRAW)
        with governed_scope("agent-a", decision, request), self.assertRaises(AuthorizationRevoked):
            self.write()
        self.assertNothingWritten()
        self.assertTrue(self.core.reassessment.verify_log())

    def test_the_shared_change_list_names_no_data_subject(self):
        self.withdraw()
        db = sqlite3.connect(Path(self._tmp.name) / "reassessment.db")
        rows = db.execute("SELECT kind, key_digest FROM changes").fetchall()
        db.close()
        self.assertTrue(rows)
        self.assertNotIn("subj-1", str(rows))

    def test_two_processes_append_to_one_intact_log(self):
        for i in range(5):
            self.core.authorize(self.ctx(resource=f"mine-{i}"))
        body = """
            import sys, time
            from tests.compliance.test_enforcement_profile import other_process_context
            for i in range(5):
                core.authorize(other_process_context(core, i))
            print("ready", flush=True); sys.stdin.readline()
            for i in range(20):
                core.notify_change("policy_changed", "policy")
        """
        code = f"import sys; sys.path.insert(0, {str(ROOT)!r})\nfrom tests.compliance._fixtures import KEY\n" \
               f"from src.agents.governance.core import GovernanceCore\ncore = GovernanceCore({self._tmp.name!r}, master_key=KEY)\n" + textwrap.dedent(body) + "\ncore.close()\n"
        other = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT)
        try:
            self.assertEqual(other.stdout.readline().strip(), "ready")
            other.stdin.write("go\n")
            other.stdin.flush()
            for _ in range(20):
                self.core.notify_change("policy_changed", "policy")
            _, err = other.communicate(timeout=120)
        finally:
            other.kill()
        self.assertEqual(other.returncode, 0, err[-2000:])
        self.core.reassessment.sync()
        self.assertTrue(self.core.reassessment.verify_log())

    # ------------------------------------------------------------------ handing work to another process
    def test_a_handed_over_authorisation_works_once_in_another_process(self):
        import json
        decision = self.core.authorize(self.ctx(agent_id="agent-a"))
        handed = self.core.hand_over(decision.authorization_id)
        take = f"""
            import json
            try:
                decision, ctx = core.take_over(json.loads({json.dumps(handed)!r}))
                core.reassessment.check(decision.authorization_id)
                print("accepted", ctx.agent_id)
            except PermissionError as exc:
                print("refused", getattr(exc, "code", ""))
        """
        self.assertEqual(self.run_process(take), "accepted agent-a")
        self.assertEqual(self.run_process(take), "refused already_redeemed_or_revoked")

    def refused_handover(self, handed, code):
        with self.assertRaises(GrantError) as cm:
            self.core.take_over(handed)
        self.assertEqual(cm.exception.code, code)

    def test_a_changed_forged_or_missing_handover_is_refused(self):
        def fresh():
            return self.core.hand_over(self.core.authorize(self.ctx(agent_id="agent-a")).authorization_id)

        handed = fresh()
        self.refused_handover({**handed, "request": {**handed["request"], "destination_country": "US"}}, "context_mismatch")
        self.refused_handover({**handed, "request": {**handed["request"], "agent_id": "agent-b"}}, "agent_mismatch")
        self.refused_handover({**handed, "grant": handed["grant"][:-2] + "xx"}, "forged")
        self.refused_handover(None, "missing")
        self.refused_handover({"grant": handed["grant"], "request": {}}, "malformed")
        self.core.take_over(handed)  # untouched, it is still good

    def test_a_handover_is_refused_once_consent_is_gone(self):
        handed = self.core.hand_over(self.core.authorize(self.ctx(agent_id="agent-a")).authorization_id)
        self.withdraw()
        with self.assertRaises(PermissionError):
            self.core.take_over(handed)


def other_process_context(core, i):
    who = core.identity.verify(core.identity.issue(f"svc-{i}", "tenant-a", actor_type="service", ttl_seconds=600))
    return ProcessingContext(Operation.PROCESS, "document_editing", data_class=DataClass.PERSONAL, activity_id="act-1",
                             subject_ids=("subj-1",), tenant_id="tenant-a", identity=who, resource=f"other-{i}")


class MigrationTests(unittest.TestCase):
    def test_state_written_by_the_previous_version_is_upgraded_in_place(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            db = sqlite3.connect(Path(tmp) / "decisions.db")
            db.execute("CREATE TABLE decisions (seq INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL, fingerprint TEXT NOT NULL, "
                       "decision TEXT NOT NULL, rules TEXT NOT NULL, policy_version TEXT NOT NULL, at REAL NOT NULL)")
            db.execute("INSERT INTO decisions(request_id, fingerprint, decision, rules, policy_version, at) VALUES ('old','f','ALLOW','[]','v',1)")
            db.commit()
            db.close()
            db = sqlite3.connect(Path(tmp) / "grants.db")
            db.execute("CREATE TABLE grants (grant_id TEXT PRIMARY KEY, principal_id TEXT NOT NULL, tenant_id TEXT, activity TEXT, subjects TEXT NOT NULL, "
                       "parent_id TEXT, expires_at REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0, revoke_reason TEXT)")
            db.commit()
            db.close()
            for _ in range(2):  # the second start finds the work done
                core = GovernanceCore(tmp, master_key=KEY)
                try:
                    self.assertEqual(core.decision_log(1)[0]["request_id"], "old")
                    self.assertEqual(core.decision_log(1)[0]["reasons"], [])
                    self.assertIn("redeemed_at", {r[1] for r in core.grants._db.execute("PRAGMA table_info(grants)")})
                finally:
                    core.close()


if __name__ == "__main__":
    unittest.main()

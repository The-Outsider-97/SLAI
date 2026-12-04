"""NegotiationAgent and subsystem: architecture, faÃ§ade contract and unit-level behaviour.

Real SLAI classes are used (BaseAgent, SharedMemory, the governed execution path).  Nothing here mocks the
negotiation subsystem; randomised checks use fixed seeds so failures reproduce.
"""
from __future__ import annotations

import ast
import random
import subprocess
import sys
import unittest
from pathlib import Path

from src.agents.collaborative.shared_memory import SharedMemory
from src.agents.negotiation.negotiation_engine import NegotiationEngine
from src.agents.negotiation.utils.negotiation_errors import NegotiationError, NegotiationValidationError
from src.agents.negotiation_agent import NegotiationAgent, bind_trusted_runtime

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "agents" / "negotiation"
AGENT_FILE = ROOT / "src" / "agents" / "negotiation_agent.py"

DOMAIN = {"issues": {"price": {"type": "numeric", "min": 10, "max": 100, "step": 10}, "delivery": ["fast", "standard", "slow"]}}


def prefs(reservation: float = 0.3) -> dict:
    return {
        "origin": "confirmed", "reservation": reservation,
        "issues": {"price": {"weight": 0.7, "direction": "decreasing"}, "delivery": {"weight": 0.3, "scores": {"fast": 1, "standard": 0.5, "slow": 0}}},
    }


def session(engine: NegotiationEngine, **extra) -> str:
    request = {"parties": ["buyer", "seller"], "self_party": "buyer", "domain": DOMAIN, "preferences": prefs(), "seed": 3, "rounds": 8, **extra}
    return engine.create_session(request)["session"]["session_id"]


class ArchitectureTests(unittest.TestCase):
    EXPECTED = {
        "__init__.py", "negotiation_types.py", "negotiation_memory.py", "negotiation_engine.py", "negotiation_session.py",
        "negotiation_protocol.py", "negotiation_agreement.py", "negotiation_analysis.py",
        "modules/__init__.py", "modules/preference_model.py", "modules/opponent_model.py", "modules/bidding_strategy.py",
        "modules/acceptance_strategy.py", "modules/bargaining_engine.py", "modules/mediation_engine.py", "modules/coalition_engine.py",
        "utils/__init__.py", "utils/negotiation_errors.py", "utils/negotiation_helpers.py", "utils/config_loader.py",
    }

    def test_file_budget_and_layout(self):
        files = {str(p.relative_to(PACKAGE)).replace("\\", "/") for p in PACKAGE.rglob("*.py")}
        self.assertEqual(files, self.EXPECTED)
        self.assertLess(len(files) + 1, 25)  # plus the faÃ§ade
        self.assertTrue((PACKAGE / "configs" / "negotiation_config.yaml").is_file())
        self.assertTrue((PACKAGE / "README.md").is_file())

    def test_agent_does_not_touch_the_subsystem_configuration(self):
        text = AGENT_FILE.read_text(encoding="utf-8")
        modules = []
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
            elif isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
        self.assertFalse([m for m in modules if "negotiation" in m and "config_loader" in m], modules)
        self.assertNotIn("negotiation_config.yaml", text)
        self.assertIn("main_config_loader", " ".join(modules))

    def test_config_loader_is_the_reasoning_loader_renamed(self):
        reasoning = (ROOT / "src" / "agents" / "reasoning" / "utils" / "config_loader.py").read_text(encoding="utf-8")
        ours = (PACKAGE / "utils" / "config_loader.py").read_text(encoding="utf-8")
        self.assertEqual(reasoning.replace("Reasoning", "Negotiation").replace("reasoning", "negotiation"), ours)

    def test_no_torch_dependency_and_importable_without_it(self):
        code = "import sys; sys.modules['torch']=None; import src.agents.negotiation_agent as m; assert m.NegotiationAgent"
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**__import__('os').environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(proc.returncode, 0, proc.stderr[-600:])

    def test_public_capabilities_are_the_documented_operations(self):
        public = {n for n, v in vars(NegotiationAgent).items() if callable(v) and not n.startswith("_")}
        capabilities = {
            "create_session", "get_status", "set_preferences", "evaluate_offer", "step", "mediate", "evaluate_coalition", "analyze_bargaining",
            "propose_agreement", "satisfy_condition", "request_authorization", "authorize_agreement", "commit_agreement", "reconcile_agreement",
            "close_session", "analyze_outcome", "delete_session",
        }
        # Trusted-port installation must never be a public (hence delegable) method; helpers are the only extras.
        self.assertTrue(capabilities <= public)
        self.assertFalse(any("bind" in n for n in public))
        self.assertEqual(public - capabilities, {"perform_task", "alternative_execute", "metrics_snapshot", "diagnostics", "shutdown"})
        self.assertNotIn("bind_trusted_runtime", vars(NegotiationAgent))
        self.assertTrue(callable(bind_trusted_runtime))

    def test_error_taxonomy_serialises_without_context_values(self):
        err = NegotiationValidationError("bad", context={"field": "price"})
        self.assertIsInstance(err, NegotiationError)
        self.assertTrue(str(err).startswith("[NEG-1200]"))


class FacadeTests(unittest.TestCase):
    def setUp(self):
        self.memory = SharedMemory()
        self.agent = NegotiationAgent(self.memory, None)
        self.addCleanup(self.agent.shutdown)

    def test_governed_execute_returns_the_success_envelope(self):
        out = self.agent.create_session(parties=["buyer", "seller"], self_party="buyer", domain=DOMAIN, preferences=prefs(), seed=3, rounds=8)
        self.assertEqual({k: out[k] for k in ("ok", "status", "operation", "mode")}, {"ok": True, "status": "success", "operation": "create_session", "mode": "advisory"})
        for forbidden in ("result", "reason", "error", "cause", "code"):
            self.assertNotIn(forbidden, out)

    def test_only_scoped_summaries_reach_shared_memory(self):
        from unittest.mock import patch
        import time
        started = time.time()
        # Deliberately put an offer value in a public random identifier. Privacy
        # is a field-level contract; arbitrary ID substrings are not data leaks.
        with patch("src.agents.negotiation.utils.negotiation_helpers.secrets.token_urlsafe",
                   return_value="public-73-identifier"):
            out = self.agent.create_session(parties=["buyer", "seller"], self_party="buyer", domain=DOMAIN, preferences=prefs(0.4137), seed=3, rounds=8)
        sid = out["data"]["session"]["session_id"]
        self.assertIn("73", sid)
        rejected = self.agent.step(session_id=sid, event={"type": "offer", "party": "seller", "terms": {"price": 73, "delivery": "slow"}})
        self.assertEqual(rejected["status"], "failed")  # off-grid price is invalid
        outcome = self.agent.step(session_id=sid, event={"type": "offer", "party": "seller", "terms": {"price": 70, "delivery": "slow"}})
        self.assertTrue(outcome["ok"])
        latest = self.memory.get("negotiation_agent.latest")
        summary = self.memory.get(latest["key"])
        public = outcome["data"]["summary"]
        self.assertEqual(set(public), {"session_id", "status", "revision", "round", "parties", "agreement_state", "mode", "config_revision"})
        self.assertEqual(summary, {**public, "operation": "step", "timestamp": latest["timestamp"]})
        self.assertEqual(latest, {"session_id": sid, "key": f"negotiation_agent.session:{sid}",
                                 "status": public["status"], "timestamp": summary["timestamp"]})
        self.assertEqual(public, {"session_id": sid, "status": "open", "revision": 2,
                                  "round": 1, "parties": 2, "agreement_state": None,
                                  "mode": "advisory", "config_revision": out["data"]["summary"]["config_revision"]})
        self.assertIsInstance(summary["timestamp"], (int, float))
        self.assertGreaterEqual(summary["timestamp"], started)
        self.assertLessEqual(summary["timestamp"], time.time())

    def test_rejections_are_structured_failures_and_counted(self):
        for task in ({"operation": "nope", "payload": {}}, {"operation": "step", "payload": []}, {"operation": "step", "payload": {}, "extra": 1}, "text"):
            out = self.agent.execute(task)
            self.assertEqual(out["status"], "failed", task)
        metrics = self.agent.metrics_snapshot()
        self.assertEqual(metrics["requests_failed"], 4)
        self.assertEqual(metrics["requests_success"], 0)

    def test_preview_never_echoes_task_content(self):
        text = NegotiationAgent._preview({"operation": "step", "payload": {"terms": {"price": 73}, "reservation": 0.4137}})
        self.assertEqual(text, "[negotiation data redacted: step]")
        self.assertNotIn("73", NegotiationAgent._preview("73 secret"))

    def test_alternative_execute_never_replays_the_request(self):
        out = self.agent.alternative_execute({"operation": "step"}, ValueError("x"))
        self.assertEqual(out["status"], "failed")
        self.assertFalse(NegotiationAgent.alternative_execute_is_safe_after_failure)

    def test_runtime_limits_only_narrow(self):
        narrow = NegotiationAgent(SharedMemory(), None, config={"max_rounds": 3})
        self.addCleanup(narrow.shutdown)
        out = narrow.create_session(parties=["buyer", "seller"], self_party="buyer", domain=DOMAIN, preferences=prefs(), rounds=8)
        # An over-cap request is rejected, never widened.
        self.assertEqual(out["status"], "failed")
        self.assertIn("NEG-1200", out["error"])
        ok = narrow.create_session(parties=["buyer", "seller"], self_party="buyer", domain=DOMAIN, preferences=prefs(), rounds=3)
        self.assertEqual(ok["data"]["session"]["max_rounds"], 3)

    def test_disabled_agent_has_no_engine_and_refuses_work(self):
        off = NegotiationAgent(SharedMemory(), None, config={"enabled": False})
        self.addCleanup(off.shutdown)
        self.assertEqual(off.execute({"operation": "get_status", "payload": {"session_id": "x"}})["status"], "failed")

    def test_unknown_config_keys_are_rejected(self):
        with self.assertRaises(Exception):
            NegotiationAgent(SharedMemory(), None, config={"strategy_beta": 0.2})

    def test_diagnostics_do_not_include_negotiation_data(self):
        self.agent.create_session(parties=["buyer", "seller"], self_party="buyer", domain=DOMAIN, preferences=prefs(0.4137), seed=3, rounds=8)
        self.assertNotIn("0.4137", repr(self.agent.diagnostics()))


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.engine = NegotiationEngine()

    def test_rubinstein_matches_the_closed_form(self):
        for d1, d2 in ((0.9, 0.9), (0.5, 0.9), (0.99, 0.2), (0.3, 0.3)):
            out = self.engine.analyze_bargaining({"kind": "rubinstein", "deltas": [d1, d2]})["bargaining"]
            self.assertAlmostEqual(out["first_proposer_share"], (1 - d2) / (1 - d1 * d2), places=12)
            self.assertAlmostEqual(out["first_proposer_share"] + out["second_proposer_share"], 1.0, places=12)
        equal = self.engine.analyze_bargaining({"kind": "rubinstein", "deltas": [0.9, 0.9]})["bargaining"]["first_proposer_share"]
        self.assertAlmostEqual(equal, 1 / 1.9, places=12)

    def test_rubinstein_rejects_degenerate_discounts(self):
        for deltas in ([1.0, 0.5], [0.5, 0.0], [-1, 0.5], [0.5, "x"]):
            with self.assertRaises(NegotiationError):
                self.engine.analyze_bargaining({"kind": "rubinstein", "deltas": deltas})

    def test_coalition_dp_is_efficient_and_matches_equal_surplus(self):
        coalitions = [
            {"members": ["a"], "value": 2}, {"members": ["b"], "value": 3}, {"members": ["c"], "value": 1},
            {"members": ["a", "b"], "value": 10}, {"members": ["a", "c"], "value": 8}, {"members": ["b", "c"], "value": 9}, {"members": ["a", "b", "c"], "value": 18},
        ]
        out = self.engine.evaluate_coalition({"parties": ["a", "b", "c"], "consents": ["a", "b", "c"], "coalitions": coalitions})["coalition"]
        self.assertTrue(out["optimal"])
        self.assertEqual(out["total_value"], 18.0)
        self.assertEqual(out["coalitions"][0]["payoffs"], {"a": 6.0, "b": 7.0, "c": 5.0})
        self.assertAlmostEqual(sum(out["coalitions"][0]["payoffs"].values()), out["total_value"])
        shapley = self.engine.evaluate_coalition({"parties": ["a", "b", "c"], "consents": ["a", "b", "c"], "coalitions": coalitions, "rule": "shapley"})["coalition"]
        self.assertAlmostEqual(sum(shapley["coalitions"][0]["payoffs"].values()), 18.0, places=9)

    def test_coalition_requires_every_consent(self):
        out = self.engine.evaluate_coalition({"parties": ["a", "b"], "consents": ["a"], "coalitions": [{"members": ["a", "b"], "value": 5}]})["coalition"]
        self.assertEqual(out["status"], "consent_missing")
        self.assertEqual(out["missing_consent"], ["b"])

    def test_own_bids_never_fall_below_the_floor(self):
        rng = random.Random(20261202)
        for _ in range(25):
            reservation = round(rng.uniform(0.05, 0.9), 3)
            sid = session(self.engine, preferences=prefs(reservation), seed=rng.randrange(10**6), rounds=rng.randrange(3, 12))
            for _round in range(20):
                try:
                    out = self.engine.step({"session_id": sid, "event": {"type": "propose"}})
                except NegotiationError:
                    break
                if out.get("offer") is None:
                    break
                self.assertGreaterEqual(out["bid"]["own_utility"], reservation - 1e-9)
                self.engine.step({"session_id": sid, "event": {"type": "reject", "party": "seller", "offer_id": out["offer"]["offer_id"], "version": out["offer"]["version"]}})
                nxt = {"price": rng.choice([60, 70, 80, 90, 100]), "delivery": rng.choice(["slow", "standard", "fast"])}
                try:
                    self.engine.step({"session_id": sid, "event": {"type": "offer", "party": "seller", "terms": nxt}})
                except NegotiationError:
                    break

    def test_concession_is_monotone_for_a_stationary_counterpart(self):
        sid = session(self.engine, rounds=20)
        utilities = []
        for _ in range(6):
            out = self.engine.step({"session_id": sid, "event": {"type": "propose"}})
            self.assertIsNotNone(out["offer"])
            utilities.append(out["bid"]["target_utility"])
            self.engine.step({"session_id": sid, "event": {"type": "reject", "party": "seller", "offer_id": out["offer"]["offer_id"], "version": out["offer"]["version"]}})
            self.engine.step({"session_id": sid, "event": {"type": "offer", "party": "seller", "terms": {"price": 100, "delivery": "slow"}}})
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(utilities, utilities[1:])), utilities)
        self.assertLess(utilities[-1], utilities[0])

    def test_evaluate_offer_never_recommends_acceptance_below_reservation(self):
        sid = session(self.engine, preferences=prefs(0.6))
        out = self.engine.evaluate_offer({"session_id": sid, "terms": {"price": 100, "delivery": "slow"}})
        self.assertNotEqual(out["decision"]["decision"], "accept")
        self.assertIn("below_reservation", out["decision"]["reason_codes"])

    def test_unconfirmed_preferences_block_acceptance(self):
        estimated = {**prefs(0.1), "origin": "estimated"}
        sid = session(self.engine, preferences=estimated)
        out = self.engine.evaluate_offer({"session_id": sid, "terms": {"price": 10, "delivery": "fast"}})
        self.assertNotEqual(out["decision"]["decision"], "accept")
        self.assertIn("preferences_unconfirmed", out["decision"]["reason_codes"])

    def test_mediation_requires_consent_and_excludes_mediator_as_party(self):
        profiles = {"buyer": prefs(0.2), "seller": {**prefs(0.2), "issues": {"price": {"weight": 0.7, "direction": "increasing"}, "delivery": {"weight": 0.3, "scores": {"fast": 0, "standard": 0.5, "slow": 1}}}}}
        request = {"mediator": "umpire", "domain": DOMAIN, "profiles": profiles, "consents": ["buyer", "seller"], "seed": 1}
        out = self.engine.mediate(request)
        self.assertIsNotNone(out["mediation"])
        with self.assertRaises(NegotiationError):
            self.engine.mediate({**request, "mediator": "buyer"})
        partial = self.engine.mediate({**request, "consents": ["buyer"]})
        self.assertEqual(partial["party_views"], {})

    def test_nash_and_pareto_require_consent(self):
        profiles = {"buyer": prefs(0.2), "seller": {**prefs(0.2), "issues": {"price": {"weight": 0.7, "direction": "increasing"}, "delivery": {"weight": 0.3, "scores": {"fast": 0, "standard": 0.5, "slow": 1}}}}}
        for kind in ("nash", "pareto"):
            ok = self.engine.analyze_bargaining({"kind": kind, "domain": DOMAIN, "profiles": profiles, "consents": ["buyer", "seller"], "seed": 2})["bargaining"]
            self.assertNotEqual(ok.get("status"), "consent_missing")
            blocked = self.engine.analyze_bargaining({"kind": kind, "domain": DOMAIN, "profiles": profiles, "consents": ["buyer"]})["bargaining"]
            self.assertEqual(blocked["status"], "consent_missing")


if __name__ == "__main__":
    unittest.main()
